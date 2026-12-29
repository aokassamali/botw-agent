"""The last walking step guards Link even if a route or a raw control is wrong."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from botw.fake_game import fake_config
from botw.game import Game
from botw.players.actions import Controls
from botw.record import Recorder, load_run
from botw.skills import go_to, interact, run
from botw.skills.base import Context, Skill
from botw.skills.navigation import Route
from botw.state import StateObserver


def scene(root, start, boxes, **options):
    wall = dict(start=start, floor=start[1] - 80, boxes=boxes, coast=True, **options)
    return Game(fake_config(root, step=30, extra_env={"BOTW_FAKE_WALL": json.dumps(wall, separators=(",", ":"))}))


def bank(root, edge, drop=80):
    boxes = [[-80, -80, -50, edge, 0, 50]]
    if drop < 80:
        boxes.append([edge, -80, -50, 80, -drop, 50])
    return scene(root, (0, 0, 0), boxes)


def test_sprint_on_a_slope_beside_eight_unit_steps(tmp_path):
    # On the south side of the route the hillside drops eight units at
    # a time, starting a single unit from the walking line.
    raster = dict(x0=-10, z0=-10, spacing=0.5,
                  heights=[[i / 50 - 8 * ((j >= 2) + (j >= 5)) for i in range(-20, 61)]
                           for j in range(-20, 21)])
    trace = []
    with scene(tmp_path, (0, 0, 0), [], ledge_floor=raster) as game, Recorder(tmp_path, {}) as log:
        skill = go_to(18, 0, arrival=1.5)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=120, recorder=log)
        assert result.success and not game.journey.walking.edges
    assert all(not t["narrow"] and not t["clearance_refusals"] and not t["slowed_frames"] for t in trace)
    steps = load_run(log.run_dir)["steps"]
    assert steps[0]["velocity"][0] / 30 == pytest.approx(0.404)
    assert all(abs(s["position"][2]) < 0.01 for s in steps)


@pytest.mark.parametrize("drop", [8, 15, 20])
def test_sprint_toward_an_ordinary_descent_is_unmodified(tmp_path, drop):
    with bank(tmp_path, 2, drop) as game:
        skill = Controls(stick=90, buttons=["b"], hold_frames=4, frames=4)
        trace = []
        skill.trace = trace.append
        result = run(game, skill, budget_frames=4)
        assert result.success and not trace
        assert result.snapshot.link.position[0] == pytest.approx(4 * 0.404)


@pytest.mark.parametrize("frame,max_steps", [
    (574, 8), (614, 9),  # Sidestep, then pass the same object without turning back.
    (726, 13),           # The northern exit passes tangentially to a new enemy.
    (818, 16),           # Even from the hollow, the way east is open.
    (3834, 14),          # Old peaks on the goal mound used to force 26 steps.
])
def test_tower_site_walking_grids(tmp_path, frame, max_steps):
    # Eval 11 merged low/high fine grids, active subgoal, enemies and
    # in-grid spike history. Replay the fine search with that subgoal.
    fixture = Path(__file__).parent / "fixtures" / "tower-site.json"
    row = json.loads(fixture.read_text())[str(frame)]
    start = tuple(row["origin"])
    raster = dict(x0=start[0] - 40, z0=start[2] - 40, spacing=2.5, heights=row["heights"])
    # The recording gives the silhouette only. A post with a wider top
    # reproduces the 12 by 10 samples seen from above.
    objects = [[-853.7, 201.9, 1820.8, -853.3, 206.5, 1821.2],
               [-854.7, 206, 1819.91, -852.3, 206.5, 1821.91]]
    trace = []
    with scene(tmp_path, start, [], ledge_floor=raster, objects=objects) as game:
        game.step(0)
        route = Route(game, -568.7, 1697.4, arrival=5, trace=trace.append, measure_turns=True)
        via = tuple(row["via"]) if row["via"] else None
        route.via, route.through, route.scan_at = via, True, frame + 60
        route.spikes = set(map(tuple, row["spikes"]))
        if frame <= 818:
            obj = route.walking.check(game, (-856, 202.6, 1821), (-850, 1821))
            assert (obj["size"]["width"], obj["size"]["depth"]) == (2.4, 2)
            assert obj["avoidance_radius"] == 1.2
        path = route.path(start, frame, enemies=row["enemies"])
    assert route.via == via and not route.rejected
    assert not trace[0]["narrow"] and len(trace[0]["grids"]) == 2
    assert 0 < len(path) <= max_steps
    assert math.dist(path[-1][::2], via or route.goal) < 1.8
    if frame <= 726:
        assert path[0][0] >= start[0] and path[0][2] < start[2]
    if frame == 726:
        assert path[0][0] == start[0]
        assert min(math.dist(p[::2], row["enemies"][0]) for p in path) > 8.3


def test_raw_sprint_orders_slow_then_stop_at_cliff(tmp_path):
    trace = []
    with bank(tmp_path, 10, drop=25) as game, Recorder(tmp_path, {}) as log:
        game.data("set god_mode false")
        skill = Controls(stick=90, buttons=["b"], hold_frames=100, frames=100)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=110, recorder=log)
        assert result.reason == "no route" and result.info["why"] == "unsafe drop ahead"
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12
        assert 7 < result.snapshot.link.position[0] < 10
    rows = load_run(log.run_dir)["steps"]
    assert rows[0]["position"][0] == pytest.approx(4 * 0.404)
    assert all(r["mode"] == "ground" for r in rows)
    near = [r for r in rows if r["position"][0] >= 4]
    assert near and all(not r["sprinting"] for r in near)
    assert all(r["velocity"][0] / 30 == pytest.approx(0.277) for r in near[:-1])
    assert "release b" in rows[-1]["action"]
    assert trace[-1]["outcome"] == "braked at drop"
    assert trace[-1]["drop"] == pytest.approx(25)
    assert trace[-1]["measured_speed"] == pytest.approx(0.277)
    assert trace[-1]["slowed_frames"] == sum(t["frames"] for t in trace[:-1]) > 0


@pytest.mark.parametrize("phase", [{}, {"timber": True}, {"ledge": True}])
def test_non_sprint_keeps_the_measured_stick_beside_a_cliff_but_brakes_into_it(tmp_path, phase):
    for stick, brake in [("0 0.6", False), ("-0.6 0", True)]:
        with bank(tmp_path, 0.65, drop=25) as game:
            game.step(0)
            ctx = Context(game, 80, StateObserver(), None, Skill())
            ctx.snapshot = ctx._read(game.state())
            status = ctx.advance(2, f"stick l {stick} 2", "release b", **phase)
            assert status.done == brake
            assert game.pos()["x"] == pytest.approx(0)
            assert game.pos()["z"] == pytest.approx(0 if brake else 2 * 0.110)
            assert ctx.slowed_frames == 0


def test_low_rock_before_drop_does_not_count_as_a_wall(tmp_path):
    boxes = [[-80, -80, -50, 1.2, 0, 50], [1.05, 0, -2, 1.15, 0.6, 2]]
    with scene(tmp_path, (0, 0, 0), boxes) as game:
        skill = Controls(stick=90, buttons=["b"], hold_frames=4, frames=4)
        result = run(game, skill, budget_frames=4)
        assert result.reason == "no route" and result.snapshot.link.position == (0, 0, 0)


@pytest.mark.parametrize("ignores_edge", [False, True])
def test_unchecked_sprint_plan_is_braked_and_edge_marked(tmp_path, ignores_edge):
    # A deliberately bad fallback would take eight sprint frames off the bank.
    # The walker must brake even when the route marks every cell safe.
    plans = []

    def bad_plan(route, position, frame, **kw):
        plans.append(route.walking.edges.copy())
        return [(12, 0, 0)] if ignores_edge or not route.walking.edges else []

    trace = []
    with bank(tmp_path, 3.8, drop=25) as game, patch.object(Route, "path", bad_plan):
        game.data("set god_mode false")
        skill = go_to(20, 0)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=150)
        assert result.reason == "no route" and result.info["why"] == "unsafe drop ahead"
        assert result.snapshot.link.position == (0, 0, 0) and result.snapshot.link.life == 12
        assert plans == [{}, game.journey.walking.edges] and len(plans[-1]) == 1
    brakes = [t for t in trace if t.get("outcome") == "braked at drop"]
    assert len(brakes) == (2 if ignores_edge else 1)
    assert brakes[0]["lookahead"] == pytest.approx(8 * 0.404 + 0.60 + 0.3)
    assert brakes[0]["speed"] == 0.404 and brakes[0]["measured_speed"] == 0
    mark = next(t for t in trace if t.get("outcome") == "remembered edge")
    assert mark["drop"] == pytest.approx(25)
    assert plans[-1] == {mark["edge"]: mark["drop"]}


def test_velocity_brake_replans_from_stopped_feet_away_from_drop(tmp_path):
    # The plan leads west, but Link is moving east at the first hold.
    game = scene(tmp_path, (0, 0, 0), [[-80, -80, -50, 7, 0, 50]],
                 shoves=[[-1, 6.75, 8, 0.56, 0]])
    trace = []
    with game, Recorder(tmp_path, {}) as log:
        game.data("set god_mode false")
        skill = go_to(-15, 0)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=160, recorder=log)
    assert result.success and result.info["brakes"] == 1
    brake, = [t for t in trace if t.get("outcome") == "braked at drop"]
    plan = next(t for t in trace if "path" in t and t["frame"] > brake["frame"])
    assert plan["path"][0][0] < plan["position"][0] < brake["position"][0]
    rows = load_run(log.run_dir)["steps"]
    assert all(s["mode"] == "ground" and s["life"] == 12 for s in rows)
    assert rows[2]["position"] == pytest.approx(plan["position"])
    assert rows[2]["velocity"] == pytest.approx((0, 0, 0))
    assert rows[3]["frames"] == 2 and -0.08 <= rows[3]["velocity"][0] / 30 < 0


@pytest.mark.parametrize("bad_plans", [2, 5])
def test_brake_replans_away_from_drop_but_limits_bad_plans_per_call(tmp_path, bad_plans):
    plans = []
    trace = []

    def plan(route, position, frame, **kw):
        plans.append(position)
        return [(12, 0, 0)] if len(plans) <= bad_plans else [(-15, 0, 0)]

    with bank(tmp_path, 3.8, drop=25) as game, patch.object(Route, "path", plan):
        game.data("set god_mode false")
        skill = go_to(-15, 0)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=150)
    assert result.info["brakes"] == bad_plans and result.snapshot.link.life == 12
    assert all(p == (0, 0, 0) for p in plans[:bad_plans])
    if bad_plans == 5:
        assert result.reason == "no route" and result.info["why"] == "unsafe drop ahead"
        assert result.info["distance"] == pytest.approx(15 + result.snapshot.link.position[0])
        # The approach can now advance at a plain run before the fifth
        # bad plan. Edge distance is measured from the braking position.
        brake = next(t for t in reversed(trace) if t.get("outcome") == "braked at drop")
        assert 3.8 <= brake["edge"][0] < 4.31
        assert result.info["edge_distance"] == pytest.approx(brake["edge"][0] - brake["position"][0])
    else:
        assert result.success


@pytest.mark.parametrize("strength,speed,coast,lookahead", [
    (0.4, 0.079, 0.13, 0.746), (0.6, 0.110, 0.16, 0.900), (0.8, 0.186, 0.30, 1.344),
    (1, 0.277, 0.48, 1.888), (1, 0.404, 0.60, 2.516),
])
def test_measured_velocity_still_governs_after_stick_turn(tmp_path, strength, speed, coast, lookahead):
    # Start the turn with measured eastward motion. The new stick points
    # along the cliff and its own forward probes all have floor.
    with bank(tmp_path, 4 * speed + lookahead - 0.006) as game:
        game.step(0)
        ctx = Context(game, 80, StateObserver(), None, Skill())
        game.stick("l", -strength, 0, 4)
        if speed == 0.404:
            game.press("b", 4)
        game.step(4)
        ctx.snapshot = ctx._read(game.state())
        assert ctx.link.velocity[0] == pytest.approx(speed * 30)
        start = ctx.link.position
        status = ctx.advance(4, "stick l 0 1 4", "press b 4")
        assert status.done and status.info["lookahead"] == pytest.approx(lookahead)
        assert status.info["distance"] == pytest.approx(lookahead)
        assert not game.data("input")["b"]
        game.step(2)
        assert game.pos()["x"] == pytest.approx(start[0] + coast)
        assert game.pos()["z"] == pytest.approx(start[2])


GOAL = -1029.9, 1806.0
FIRST = -999.833, 242.235, 1849.303
DETOUR = [(-994.104, 239.978, 1850.659), (-994.104, 239.683, 1853.159),
          (-994.104, 239.779, 1855.659), (-996.604, 240.809, 1855.659)]


def cliff(x):
    # Approximate the unsampled lip between the last deck and low north
    # cells. At the missed turn it lies 1.3 units north of the waypoint.
    return min(1862, 1849.35 + 0.62 * (x + 994.104))


def cave(root, start, *, shoulder=False):
    def height(x, z):
        if z < cliff(x):
            if shoulder and z >= cliff(x) - 0.9:
                return 235.3  # Within six at the lip, deep drop one cell north.
            return None
        return round(241 - (max(-1009, x) + 997) * (0.44 if x < -997 else 0.37), 2)

    field = dict(x0=-1010, z0=1835, spacing=0.5,
                 heights=[[height(i / 2, j / 2) for i in range(-2020, -1899)]
                          for j in range(3670, 3751)])
    # The two object-only contacts from the failing trace. The deck
    # continues west to the goal once clear of this section of cliff.
    boxes = [[-1080, 140, 1780, -1009.8, 246.28, 1900]]
    objects = [[-999.35, 242, 1849.9, -999.15, 243.22, 1850.1],
               [-996.1, 240.5, 1853.15, -995.9, 242.61, 1853.35]]
    return scene(root, start, boxes, ledge_floor=field, objects=objects)


@pytest.mark.parametrize("shoulder", [False, True])
def test_cave_detour_checks_turn_clearance_even_for_substituted_path(tmp_path, shoulder):
    start = -996.604, 240.8, 1850.659
    with cave(tmp_path, start, shoulder=shoulder) as game:
        game.step(0)
        route = Route(game, *GOAL, measure_turns=True)
        with patch.object(route, "_path", return_value=DETOUR):
            path = route.path(start, 240)
        assert route.near_edge(start, path) and not route.margins[DETOUR[0]]


@pytest.mark.parametrize("start,initial", [
    ((-952.8, 224.7, 1868.9), None),
    ((-996.954, 241.003, 1849.922), [FIRST]),
    ((-996.604, 240.909, 1850.659), DETOUR),
])
def test_cave_exit_passes_thin_object_without_sprinting_at_the_lip(tmp_path, start, initial):
    original = Route._path
    trace = []

    def replay(route, position, frame, enemies, scan):
        # Reproduce the aim in force at frame 232 or the missed turn
        # at 240. All subsequent planning is live.
        if initial and not trace:
            return initial.copy()
        return original(route, position, frame, enemies, scan)

    with cave(tmp_path, start) as game, Recorder(tmp_path, {}) as log, patch.object(Route, "_path", replay):
        game.data("set god_mode false")
        skill = go_to(*GOAL, arrival=5)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=2200, recorder=log)
        assert result.success and result.snapshot.link.life == 12, (result.reason, result.info)
    if initial == [FIRST]:
        contact = next(t for t in trace if "object" in t)
        assert contact["object"]["size"]["width"] == pytest.approx(0.2)
        plan = next(t for t in trace if t.get("objects"))
        assert not plan["obstacles"] and plan["path"][0][0] < start[0]
    elif initial == DETOUR:
        assert DETOUR[0] in trace[0]["narrow"]
    for row in load_run(log.run_dir)["steps"]:
        assert row["mode"] == "ground"
        x, _, z = row["position"]
        dx, _, dz = row["velocity"]
        speed = math.hypot(dx, dz) / 30
        if speed > 0.08:
            a, b = x + 3 * dx / (30 * speed), z + 3 * dz / (30 * speed)
            assert a <= -1009.8 or b >= cliff(a), (x, z, a, b)


def test_interact_axe_sprint_turn_at_lookout_stays_on_the_upper_bank(tmp_path):
    # Approximate the bend at the lookout. The path starts east and
    # turns through 120 degrees towards a bank 27 units lower.
    start = (-992, 236, 1855)
    lip_x, lip_z = -982, 1853
    raster = dict(x0=-1002, z0=1840, spacing=0.5, heights=[
        [236 - (i - 20) / 16 - (27 if i >= 40 and j < 26 else 0) for i in range(80)]
        for j in range(60)])
    axe = ("Weapon_Lsword_032", -978, 208, 1793)
    trace = []

    def turn(route, position, frame, **kw):
        # Even a bad plan which misses the height break must be safe.
        return [(-976, 235, 1855), (-980, 235, 1847)] if position[0] < -977 else [(-980, 235, 1847)]

    with scene(tmp_path, start, [], ledge_floor=raster, actors=[axe]) as game, Recorder(tmp_path, {}) as log, \
            patch.object(Route, "path", turn):
        game.data("set god_mode false")
        skill = interact(1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=400, recorder=log)
        assert result.reason == "no route" and result.info["why"] == "unsafe drop ahead", result.info
        assert result.info["life_before"] == result.info["life_after"] == 12 and result.info["life_lost"] == 0
    rows = load_run(log.run_dir)["steps"]
    assert rows[0]["sprinting"] and any(t.get("outcome") == "braked at drop" for t in trace)
    assert all(r["mode"] == "ground" and r["position"][1] >= 233 for r in rows)
    for row in rows:
        x, _, z = row["position"]
        if math.hypot(max(0, lip_x - x), max(0, z - lip_z)) <= 6:
            assert not row["sprinting"] and math.hypot(*row["velocity"][::2]) / 30 <= 0.278


def test_interact_reports_health_loss_during_approach(tmp_path):
    class Hit(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if snapshot.link.position[0] >= 3 and snapshot.link.life == 12:
                game.data("life 5")
            return snapshot

    with scene(tmp_path, (0, 0, 0), [[-90, -80, -90, 90, 0, 90]],
               actors=[("Weapon_Lsword_032", 40, 0, 0)]) as game:
        result = run(game, interact(1), budget_frames=50, observer=Hit())
    assert result.reason == "budget"
    assert (result.info["life_before"], result.info["life_after"], result.info["life_lost"]) == (12, 5, 7)

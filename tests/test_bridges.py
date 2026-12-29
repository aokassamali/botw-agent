"""Cross a lethal ravine on movable timber which the walking grid cannot see."""

import json
import math
from unittest.mock import patch

import pytest

from water_fixture import mapped_land

from botw import walk
from botw.fake_game import fake_config
from botw.fake_skills import AXE
from botw.game import Game
from botw.players.host import Session
from botw.record import Recorder, load_run
from botw.skills import attack, go_to, run
from botw.skills.bridges import Axis, observe
from botw.skills.footing import PROBE_LENGTH
from botw.state import StateObserver

pytestmark = pytest.mark.usefixtures("mapped_land")


PINE = "Obj_TreeConiferous_A_03"
BANKS = [[-3.5, -60, -100, 100, 0, 100], [-100, -60, -100, -18, 0, 100]]
GOAL = -27, 4, 0


def ravine(root, start=(7, 0, -1), *, actors=((PINE, 0, 0, 0),), banks=BANKS, **options):
    wall = dict(start=start, floor=-60, boxes=banks, actors=actors, settle_frames=120, **options)
    return Game(fake_config(root, step=30, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)}))


def cut(game):
    game.data("set god_mode false")
    game.data(f"give {AXE}")
    result = run(game, attack(1), budget_frames=300)
    assert result.success and result.info["fell"]
    return result.info["trunk"]


# Bounds in the measured ridge frame. The z components below are from
# the endpoints of the surveyed timber, which can differ from fell_toward.
STUMPS = [
    # run, dz, along min/max, side min/max, top above bank
    (90, -0.078, -1.90, -0.90, -0.91, 0.09, 1.05),
    (111, 0.105, -2.17, -1.17, -0.73, 0.27, 1.10),
    (128, 0.107, -1.91, -0.91, -0.61, 0.39, 1.00),
    (113, -0.122, -1.22, -0.22, -0.83, 0.17, 1.25),
    (133, -0.105, -1.25, -0.25, -0.85, 0.15, 1.05),
    (144, -0.098, -1.63, -0.26, -1.19, 0.06, 1.90),
    (127, -0.133, -1.68, -0.30, -0.60, 0.90, 1.35),
]


def measured_mount(tmp_path, dz, near, far, left, right, height, **options):
    line = Axis(-1, 0, -math.sqrt(1 - dz**2), dz)
    x, z = line.point(-0.8)
    u, v = line.point((near + far) / 2, (left + right) / 2)
    actors = [(PINE + "_Trunk", x, 0.72, z), (PINE + "_Stump", u, 0, v)]
    a, b = line.point(-2.7, -0.44)
    return line, ravine(tmp_path, (a, 0, b), actors=actors, trunk_direction=(line.dx, line.dz),
                        coast=True, trunk_length=20, stump_size=(far-near, right-left, height), **options)


@pytest.mark.parametrize("number,dz,near,far,left,right,height", STUMPS)
def test_mount_over_measured_stump(tmp_path, number, dz, near, far, left, right, height):
    axis, game = measured_mount(tmp_path, dz, near, far, left, right, height)
    trace = []
    with game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300, recorder=log)
        events = [t for t in trace if "bridge" in t]
        assert result.success and result.info["crossed"], (result.info, events[-2:])
        assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"
    attempts = [t for t in events if t["outcome"] == "at stump"]
    assert [t["attempt"] for t in attempts] == [1], (number, attempts)
    crossing = events[0]
    assert crossing["stump_bounds"] == pytest.approx((near, far, left, right), abs=0.15)
    assert crossing["joined"] == (far > -0.6)
    planned = attempts[0]["planned_side"]
    assert left + 0.2 < planned < right - 0.2
    assert crossing["cut_edges"][0][0] < planned < crossing["cut_edges"][0][1]
    assert planned == pytest.approx((left + right) / 2, abs=0.2)
    steps = load_run(log.run_dir)["steps"]
    path = [(axis.local(*r["position"][::2]), r["position"][1]) for r in steps if r["mode"] == "ground"]
    top = [side for (s, side), h in path if near < s < far and abs(h - height) < 0.01]
    assert top and all(left + 0.2 < side < right - 0.2 for side in top)
    assert max(abs(side) for (s, side), _ in path if 2 < s < 4) < 0.15
    if crossing["joined"]:
        assert sum("press x 2" in r["action"] for r in steps) == 1
        assert all(h >= 1 for (s, _), h in path if far < s < 0.5)


def test_overlapping_stump_and_cut_take_one_jump(tmp_path):
    _, game = measured_mount(tmp_path, -0.148, -1.1, 0.13, -0.85, 0.15, 1.25)
    trace = []
    with game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300, recorder=log)
        assert result.success and result.snapshot.link.life == 12
    assert next(t for t in trace if t.get("outcome") == "crossing")["joined"]
    assert sum("press x 2" in r["action"] for r in load_run(log.run_dir)["steps"]) == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_side_mount_past_an_unreachable_stump(tmp_path, sign):
    # The stump's safe centre and the cut don't overlap, on either bearing.
    axis, game = measured_mount(tmp_path, 0.1, -1.3, -0.2, sign-0.5, sign+0.5, 1.3)
    trace = []
    with game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300, recorder=log)
        assert result.success and result.snapshot.link.life == 12, (result.info, trace[-3:])
    plan, = [t for t in trace if t.get("outcome") == "side mount"]
    assert sign * plan["planned_side"] < -0.6
    assert any(t.get("outcome") == "on cut from side" for t in trace)
    rows = load_run(log.run_dir)["steps"]
    jump, = [i for i, r in enumerate(rows) if "press x 2" in r["action"]]
    along, side = axis.local(*rows[jump-1]["position"][::2])
    assert along > 0 and sign * side < -0.6 and rows[jump-1]["position"][1] == 0
    assert all(r["position"][1] == 0 for r in rows[:jump])


def test_refuse_side_mount_without_bank(tmp_path):
    # A ledge just long enough to support the end cannot support a side approach.
    banks = [[-1.5, -60, -100, 100, 0, 100], BANKS[1]]
    _, game = measured_mount(tmp_path, 0, -1.3, -0.2, 0.5, 1.5, 1.1, banks=banks)
    with game:
        game.data("set god_mode false")
        result = run(game, go_to(target=1), budget_frames=300)
        assert result.reason == "no route" and "no clear bank" in result.info["why"]
        assert result.snapshot.link.position[0] > 0 and result.snapshot.link.life == 12


def test_turn_before_reaching_the_stump_is_not_a_slip(tmp_path):
    # A moving start on run 127's wide stump needs a turn on the bank.
    case = next(row for row in STUMPS if row[0] == 127)
    axis, game = measured_mount(tmp_path, *case[1:], walk_inertia=0.65)
    trace = []
    with game:
        game.data("set god_mode false")
        game.step(0)
        walk.steer_toward(game, *axis.point(0, -0.44), frames=4, strength=0.6)
        game.step(4)
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.success and result.snapshot.link.life == 12
    turn, = [t for t in trace if t.get("outcome") == "run-up"]
    assert turn["mount_attempts"] == 0 and turn["slip"] == 0
    assert turn["planned_side"] == turn["next_planned_side"]
    landing, = [t for t in trace if t.get("outcome") == "at stump"]
    assert landing["attempt"] == 1
    assert landing["side"] == pytest.approx(turn["planned_side"], abs=0.1)


def test_slip_changes_stump_crossing_point(tmp_path):
    # Force a landing at the positive edge of the stump. The slide is
    # generated by the stump itself, after the approach input has stopped.
    _, game = measured_mount(tmp_path, 0, -1.25, -0.25, -0.5, 0.5, 1.05,
                             shoves=[[-0.3, -0.08, 2, 0, -0.19]])
    trace = []
    with game:
        game.data("set god_mode false")
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.success and result.snapshot.link.life == 12
    miss, = [t for t in trace if t.get("outcome") == "run-up" and t["mount_attempts"]]
    assert miss["slip"] > 0.5 and miss["planned_side"] == 0
    assert -0.3 < miss["next_planned_side"] < -0.1
    retry, = [t for t in trace if t.get("outcome") == "approach" and t["attempt"] == 2]
    assert retry["planned_side"] == miss["next_planned_side"]
    assert retry["run_up"] == pytest.approx(4, abs=0.2)


@pytest.mark.parametrize("dz", [-0.16, -0.10, 0, 0.10, 0.16])
@pytest.mark.parametrize("delay", [0, 4, 8])
def test_oblique_mount_with_close_stump_and_moving_walk_in(tmp_path, dz, delay):
    # Run 113. The stump is only 0.72 behind the cut and 0.33 off the axis.
    # A long bend around it would aim outside the timber during the first hop.
    line = Axis(0, 0, -math.sqrt(1 - dz * dz), dz)
    x, z = line.point(-0.8)
    u, v = line.point(-0.72, -0.33)
    actors = [(PINE + "_Trunk", x, 0.7, z), (PINE + "_Stump", u, 0, v)]
    a, b = line.point(-3.6, -0.38)
    with ravine(tmp_path, (a, 0, b), actors=actors, trunk_direction=(line.dx, dz),
                walk_inertia=0.65, trunk_length=20) as game:
        game.data("set god_mode false")
        assert game.watermap.available and game.watermap.wet(96, 0, 96)
        assert game.watermap.wet(a, 0, b) is None
        game.step(0)
        if delay:
            # Change both the timing and the entry stance, not just the clock.
            walk.steer_toward(game, *line.point(0, -0.38), frames=delay, strength=0.6)
            game.step(delay)
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.success and result.info["crossed"], (result.info, trace[-3:])
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12
        assert result.snapshot.link.position[0] < -18
        ridge = next(iter(game.trunks.values())).ridge
        assert ridge.axis().dz == pytest.approx(dz, abs=0.01)
        survey, = [t for t in trace if t.get("outcome") == "crossing"]
        assert survey["planned_side"] == pytest.approx(-0.33, abs=0.1)
        assert survey["joined"] and abs(survey["stump_at"] + 0.72) < 0.2
        approach, = [t for t in trace if t.get("outcome") == "approach"]
        assert approach["attempt"] == 1 and approach["run_up"] == pytest.approx(4, abs=0.2)
        assert abs(approach["side"]) < 0.2 and approach["facing_degrees"] < 5
        assert not any(t.get("outcome") in ("fell", "back to bank") for t in trace)


def test_hurt_on_fallen_trunk_stops_at_first_ground_reading(tmp_path):
    class Hit(StateObserver):
        def read(self, game, **options):
            snapshot = super().read(game, **options)
            if snapshot.link.position[0] < -8 and snapshot.link.life == 12:
                game.data("life 8")
            return snapshot

    with ravine(tmp_path) as game:
        cut(game)
        skill = go_to(*GOAL)
        trace = []
        skill.trace = trace.append
        result = run(game, skill, budget_frames=700, observer=Hit())
        assert result.reason == "no route" and result.info["why"] == "hurt"
        assert result.info["hits"] == [dict(frame=result.frames, quarters=4)]
        assert trace[-1]["phase"] == "trunk" and result.snapshot.link.mode == "ground"


@pytest.mark.parametrize("tree_z", [0, 0.55])
def test_obstacle_at_far_tip_hands_back_on_ground(tmp_path, tree_z):
    # A tree squarely in the way is visible to the exit probes. With an
    # offset trunk Link's hands can grab it before a centre ray hits.
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0),
              (PINE, -21.2, 1, tree_z)]
    with ravine(tmp_path, (1.6, 0, 0), actors=actors, trunk_direction=(-1, 0),
                unlisted_trees=True) as game:
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.success and result.info["crossed"], (result.info, trace[-3:])
        assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"
        assert -20.5 < result.snapshot.link.position[0] < -18
        checks = [t for t in trace if t.get("outcome") == "far bank check"]
        assert checks[-1]["landed"] and checks[-1]["floor"] == pytest.approx([0] * 4, abs=1e-6)
        grips = [t for t in trace if t.get("outcome") == "unexpected grip on crossing"]
        assert len(grips) == (1 if tree_z else 0)


def test_cut_keeps_the_approach_line_when_the_last_step_overshoots(tmp_path):
    start = (3.33, 0, 0.378)
    with ravine(tmp_path, start, walk_inertia=0.82) as game, Recorder(tmp_path, {"step": 30}) as log:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=150, recorder=log)
        assert result.success and result.info["swings"] == 3
        direction = tuple(-v / math.hypot(*start[::2]) for v in start[::2])
        assert result.info["fell_toward"] == pytest.approx(direction)
    rows = load_run(log.run_dir)["steps"]
    distances = [math.hypot(*r["position"][::2]) for r in rows]
    assert any(a > 2 and b < 1.8 for a, b in zip(distances, distances[1:]))
    assert distances == sorted(distances, reverse=True)
    assert 1.7 <= distances[-1] <= 2.1
    for r in rows:
        x, _, z = r["position"]
        assert abs(x * direction[1] - z * direction[0]) < 0.001
        assert math.dist(r["facing_b"], direction) < 0.01


def test_cut_recovers_the_chosen_line_after_a_sideways_step(tmp_path):
    with ravine(tmp_path, (7, 0, 0)) as game:
        aim = walk.steer_toward
        pushed = False

        def slip(game, x, z, **options):
            nonlocal pushed
            if not pushed:
                pushed = True
                x, z = 7, 2  # Carry Link sideways about 0.75 before he can re-aim.
            aim(game, x, z, **options)

        with patch.object(walk, "steer_toward", side_effect=slip):
            cut(game)
        assert pushed and abs(game.pos()["z"]) < 0.1
        game.step(200)
        log, = [a for a in game.nearby(20)["actors"] if a["kind"] == "trunk"]
        assert log["x"] < -0.65 and abs(log["z"]) < 0.04


def test_stump_is_separate_and_link_steps_down_between_jumps(tmp_path):
    # The stump reaches x=-0.5. Here a full unit separates it from the
    # cut end, enough to step down to the bank between the two jumps.
    actors = [(PINE + "_Stump", 0, 0, 0), (PINE + "_Trunk", -0.7, 0.7, 0)]
    with ravine(tmp_path, (1.7, 0, 0), actors=actors, trunk_direction=(-1, 0),
                walk_inertia=0.6) as game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        game.step(0)
        rays = [((x, 2, 0), (x, -2, 0)) for x in (-0.25, -0.65, -1.7)]
        assert game.rays(rays) == [0.5] * 3
        stump, bank, timber = [2 - 4 * t for t in game.rays(rays, objects=True)]
        assert stump == 1.05 and bank == 0 and timber > 1.2
        result = run(game, go_to(target=2), budget_frames=300, recorder=log)
        assert result.success and result.snapshot.link.life == 12
        record, = game.journey.trunks.values()
        assert record.ridge.start[0] == pytest.approx(-1.5, abs=0.125)
        assert record.ridge.length == pytest.approx(19, abs=0.25)
    rows = load_run(log.run_dir)["steps"]
    first, second = [i for i, r in enumerate(rows) if "press x 2" in r["action"]]
    steps = [r["position"] for r in rows[first:second] if r["mode"] == "ground"]
    assert steps[0][1] == pytest.approx(1.05)
    assert -1.5 < steps[-1][0] < -1.2 and steps[-1][1] == 0


@pytest.mark.parametrize("side", [0.4, -0.4])
def test_mount_with_overshoot_joins_the_line_from_behind_the_stump(tmp_path, side):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    with ravine(tmp_path, (1.6, 0, side), actors=actors, trunk_direction=(-1, 0),
                walk_inertia=0.82) as game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        steer = walk.steer_toward
        strides = []

        def record(game, x, z, **options):
            p = game.pos()
            strides.append((p["x"], p["z"], x, z, options["frames"], options["strength"]))
            steer(game, x, z, **options)

        with patch.object(walk, "steer_toward", record):
            result = run(game, go_to(target=1), budget_frames=300, recorder=log)
        assert result.success and result.snapshot.link.life == 12
    # No initial sideways walk to a precise staging point. On the return
    # leg keep pursuing the line continuously through both jumps.
    assert strides[0][0:2] == pytest.approx((1.6, side)) and strides[0][2] >= 2.5
    turn = next(i for i, (x, _, aim, *_) in enumerate(strides) if aim < x)
    # Turn just behind the staging point, four units from the cut at -1.5.
    assert strides[turn][0] == pytest.approx(2.5 + 0.25, abs=0.25)
    for x, _, aim, z, frames, strength in strides[turn:]:
        assert (x - aim, z, frames, strength) == pytest.approx((3, 0, 2, 0.6), abs=0.01)
    rows = load_run(log.run_dir)["steps"]
    jumps = [i for i, row in enumerate(rows) if "press x 2" in row["action"]]
    assert len(jumps) == 2
    for i in jumps:
        assert abs(rows[i-1]["position"][2]) < 0.3
        assert rows[i-1]["facing_b"][0] < -math.cos(math.radians(30))


def test_plain_bank_is_safe_even_inside_measured_endpoints(tmp_path):
    with ravine(tmp_path) as game:
        trunk = cut(game)
        rays = game.rays
        probes = []

        def bare_strip(segments, objects=False):
            hits = rays(segments, objects=objects)
            if objects and len(segments) == 2:
                for i, (start, end) in enumerate(segments):
                    if -3.2 < start[0] < -2.4:
                        probes.append(start)
                        hits[i], = rays([(start, end)])
            return hits

        with patch.object(game, "rays", side_effect=bare_strip):
            result = run(game, go_to(target=trunk["id"]), budget_frames=300)
        assert probes and result.success and result.info["crossed"]


@pytest.mark.parametrize("budget", [900, 300])
def test_cut_cross_and_carry_on(tmp_path, budget):
    with ravine(tmp_path) as game, Recorder(tmp_path, {"step": 30}) as log:
        trunk = cut(game)
        trace = []
        skill = go_to(*GOAL)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=budget, recorder=log)
        assert result.info["crossed"]
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12
        if budget == 300:
            assert result.reason == "budget" and 300 < result.frames < 500
            assert result.info["rest"][0] < -18
            result = run(game, go_to(*GOAL), budget_frames=budget, recorder=log)
        assert result.success and result.info["distance"] <= 3
        timber, = game.journey.trunks.values()
        assert math.dist(timber.position, trunk["position"]) > 0.25
        assert timber.ridge.bridge and timber.ridge.length == pytest.approx(19, abs=0.25)
        assert [r["outcome"] for r in trace if "bridge" in r] == ["crossing", "at stump", "crossed"]
        assert game.ground(33, 1, down=80).height_at(-11, 1.5) == pytest.approx(-60)
        ray = ((-11, 4, 1.5), (-11, -4, 1.5))
        assert game.rays([ray]) == [None]
        assert game.rays([ray], objects=True)[0] < 0.5
    rows = load_run(log.run_dir)["steps"]
    assert sum("press x 2" in row["action"] for row in rows) == 2
    span = [r for r in rows if -18 < r["position"][0] < -3.5]
    assert len(span) > 50
    for row in span:
        x, y, z = row["position"]
        assert row["mode"] == "ground" and 1 <= y <= 1.3
        assert abs(z + x / 7) < 0.2


@pytest.mark.parametrize("short", [False, True])
def test_no_crossing_on_same_bank_or_short_trunk(tmp_path, short):
    start = (7, 0, -1) if short else (0, 0, 7)
    with ravine(tmp_path, start, trunk_length=12 if short else 19) as game:
        trunk = cut(game)
        for skill in (go_to(*GOAL), go_to(target=trunk["id"])):
            before = game.pos()
            result = run(game, skill, budget_frames=500)
            assert result.reason == "no route" and "trunk" in result.info["why"]
            assert result.snapshot.link.mode == "ground" and result.snapshot.link.position[1] == 0
            assert result.snapshot.link.position[0] > -3.5 and result.snapshot.link.life == 12
            assert result.snapshot.link.position == pytest.approx(tuple(before[k] for k in "xyz"))
        timber, = game.trunks.values()
        assert timber.ridge and not timber.ridge.bridge
        assert bool(timber.ridge.gap) == short
        assert timber.ridge.supported != short


def test_host_cross_from_far_bank_with_no_cut_history(tmp_path):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    with ravine(tmp_path, (-27, 0, 4), actors=actors, trunk_direction=(-1, 0.14)) as game:
        game.data("set god_mode false")
        session = Session(game, tmp_path, {"step": 30})
        session.start()
        try:
            before = game.state()["game_frame"]
            text = session.observe()["text"]
            assert "fallen trunk" in text and "units long, ends" in text and "across a gap" in text
            assert " E and " in text and game.state()["game_frame"] == before
            result = session.act("go_to", {"target": 1}, 10)
            assert result["success"] and result["info"]["crossed"]
            x, y, z = session.snapshot.link.position
            assert x > -3.5 and y == 0 and session.snapshot.link.mode == "ground"
        finally:
            session.close("test")


@pytest.mark.parametrize("growing", [False, True])
def test_steer_forward_on_run_up_and_only_brake_for_growing_error(tmp_path, growing):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    # Shove after the step has been checked. A bad stick command alone
    # would now be stopped before it could send Link off the timber.
    shoves = [[1, 2, 2, 0, 0.188], [-12, -7, 2, 0, 0.188]]
    if growing:
        shoves.append([-12, -7, 2, 0, 0.047])
    with ravine(tmp_path, (1.6, 0, 0), actors=actors, trunk_direction=(-1, 0), shoves=shoves) as game:
        game.data("set god_mode false")
        aim = walk.steer_toward
        strides = []

        def drift(game, x, z, **options):
            p = game.pos()
            strides.append((p["x"], p["z"], p["x"] - x, options["strength"]))
            aim(game, x, z, **options)

        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        with patch.object(walk, "steer_toward", side_effect=drift):
            result = run(game, skill, budget_frames=300)
        assert result.success and result.snapshot.link.life == 12
        assert strides[1][1] > 0.3 and strides[1][2] == pytest.approx(-1)
        inbound = [(ahead, speed) for x, z, ahead, speed in strides if x > 0 and ahead > 0]
        assert inbound and all(step == pytest.approx((3, 0.6)) for step in inbound)
        corrections = [(ahead, speed) for x, z, ahead, speed in strides if x < -7 and z > 0.3]
        assert corrections and all(0 < ahead < 3 and 0 < speed < 0.6 for ahead, speed in corrections)
        events = [r for r in trace if "bridge" in r]
        expected = ["crossing", "run-up", "approach", "at stump", "correcting"]
        assert [r["outcome"] for r in events] == expected + (["braking"] if growing else []) + ["crossed"]
        assert events[2]["run_up"] == pytest.approx(4, abs=0.2) and events[4]["position"][0] < -7


@pytest.mark.parametrize("side,aim", [(0.26, 1.41), (0.35, 0.15)])
def test_mount_accepts_small_errors_at_the_stump(tmp_path, side, aim):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    with ravine(tmp_path, (1, 0, side), actors=actors, trunk_direction=(-1, 0)) as game:
        game.step(0)
        # Either close but turned 21 degrees, or still converging with
        # the 0.35 side error and 4 degree heading of run 48.
        walk.steer_toward(game, -2, aim, frames=1, strength=0.1)
        game.step(1)
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.success and result.snapshot.link.life == 12
        assert [t["outcome"] for t in trace if "bridge" in t] == ["crossing", "at stump", "crossed"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_cross_offset_stump_and_meet_the_line_on_the_log(tmp_path, sign):
    # The stump grazes the line as in run 53. Mirror it so only the
    # measured footprint can tell us where to cross its top.
    actors = [(PINE + "_Trunk", 0.05, 0.7, 0), (PINE + "_Stump", 0, 0, sign * 0.49)]
    with ravine(tmp_path, (1.95, 0, sign * 0.5), actors=actors, trunk_direction=(-1, 0),
                walk_inertia=0.82) as game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300, recorder=log)
        assert result.success and result.snapshot.link.life == 12
        ridge = next(iter(game.trunks.values())).ridge
    start, = [t for t in trace if t.get("outcome") == "crossing"]
    stump, = [t for t in trace if t.get("outcome") == "at stump"]
    near, far, left, right = start["stump_bounds"]
    assert far - near == pytest.approx(1) and right - left == pytest.approx(1)
    assert stump["attempt"] == 1 and 0.25 < -sign * stump["side"] < 0.55
    assert stump["side"] == pytest.approx(start["offset"], abs=0.1)
    rows = load_run(log.run_dir)["steps"]
    axis = ridge.axis()
    path = [axis.local(*row["position"][::2]) for row in rows]
    assert all(left + 0.2 < side < right - 0.2 for s, side in path if near <= s <= far)
    assert max(abs(side) for s, side in path if 2 <= s <= 3) < 0.15


@pytest.mark.parametrize("width,beside", [(1.2, False), (0.6, True)])
def test_run_53_drift_at_the_stump_uses_the_measured_cut_width(tmp_path, width, beside):
    # Begin at the repeated refusal with 0.38 units still to converge.
    # The same position cannot lead safely onto a much narrower log.
    actors = [(PINE + "_Trunk", 0.05, 0.7, 0), (PINE + "_Stump", 0, 0, 0.49)]
    with ravine(tmp_path, (-0.42, 0, -0.54), actors=actors, trunk_direction=(-1, 0), trunk_width=width) as game:
        game.data("set god_mode false")
        game.step(0)
        walk.steer_toward(game, -3, -0.31, frames=1, strength=0.1)
        game.step(1)
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.success and result.snapshot.link.life == 12
    start = next(t for t in trace if t.get("outcome") == "crossing")
    stump = next(t for t in trace if t.get("outcome") in ("at stump", "side mount"))
    assert stump["side"] == pytest.approx(0.54, abs=0.01)
    assert stump["along"] == pytest.approx(-0.38, abs=0.01)
    assert start["cut_edges"][0] == pytest.approx((-width / 2, width / 2), abs=1 / 16)
    assert any(t.get("outcome") == "on cut from side" for t in trace) == beside
    assert not any(t.get("outcome") in ("fell", "back to bank") for t in trace)


@pytest.mark.parametrize("strength", [0.1, 1])
def test_stump_departure_needs_both_heading_and_position(tmp_path, strength):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    steer = walk.steer_toward
    pushed = False

    def deflect(game, x, z, **options):
        # Turn Link sideways on the stump. The small shove leaves him
        # within the position tolerance but facing across the trunk.
        nonlocal pushed
        p = game.pos()
        if not pushed and p["y"] == pytest.approx(1.05):
            x, z = p["x"], p["z"] + 2
            options["strength"] = strength
            pushed = True
        steer(game, x, z, **options)

    with ravine(tmp_path, (1.6, 0, 0), actors=actors, trunk_direction=(-1, 0)) as game, \
            Recorder(tmp_path, {"step": 30}) as log, patch.object(walk, "steer_toward", deflect):
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300, recorder=log)
        assert result.success and pushed and result.snapshot.link.life == 12
        correction = next(t for t in trace if t.get("outcome") == "run-up" and t["mount_attempts"] == 1)
        assert (abs(correction["side"]) < 0.25) == (strength == 0.1)
        assert correction["facing_degrees"] == pytest.approx(90, abs=1)
        retry = next(t for t in trace if t.get("outcome") == "approach" and t["attempt"] == 2)
        assert retry["run_up"] == pytest.approx(4, abs=0.2)
        assert retry["planned_side"] * correction["slip"] < 0
    rows = load_run(log.run_dir)["steps"]
    off = next(i for i, r in enumerate(rows) if r["position"][0] < -0.5)
    mount = max(i for i, r in enumerate(rows) if "press x 2" in r["action"])
    for r in (rows[off - 1], rows[mount - 1]):
        assert abs(r["position"][2]) < 0.25 and r["facing_b"][0] < -0.97


@pytest.mark.parametrize("failures", [2, 3])
def test_mount_counts_whole_approaches_and_stops_on_the_bank(tmp_path, failures):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    steer = walk.steer_toward
    pushes = 0

    def deflect(game, x, z, **options):
        nonlocal pushes
        p = game.pos()
        if pushes < failures and p["y"] == pytest.approx(1.05) and x < p["x"]:
            pushes += 1
            x, z = p["x"], p["z"] + (2 if pushes % 2 else -2)
            options["strength"] = 1
        steer(game, x, z, **options)

    with ravine(tmp_path, (1.6, 0, 0.4), actors=actors, trunk_direction=(-1, 0)) as game, \
            patch.object(walk, "steer_toward", deflect):
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert pushes == failures
        approaches = [t for t in trace if t.get("outcome") == "approach"]
        assert [t["attempt"] for t in approaches] == [1, 2, 3]
        assert [t["position"][0] for t in approaches] == pytest.approx([2.5] * 3, abs=0.25)
        assert [t["run_up"] for t in approaches] == pytest.approx([4] * 3, abs=0.2)
        assert all(abs(t["side"]) < 0.2 and t["facing_degrees"] < 5 for t in approaches)
        misses = [t for t in trace if t.get("outcome") == "run-up"]
        assert [t["next_run_up"] for t in misses] == [4] * 3
        for miss, retry in zip(misses[1:], approaches[1:]):
            assert retry["planned_side"] == miss["next_planned_side"]
            assert (retry["planned_side"] - miss["planned_side"]) * miss["slip"] < 0
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12
        if failures == 2:
            assert result.success and result.info["crossed"]
        else:
            assert result.reason == "no route" and result.snapshot.link.position[0] > -0.5
            assert "3 approaches" in result.info["why"] and result.info["mount_attempts"] == 3
            assert "next_run_up" not in result.info
            assert abs(result.info["slip"]) > 0.3 and result.info["along"] < 0
            assert result.info["facing_degrees"] == pytest.approx(90)


def test_large_side_error_at_cut_end_backs_onto_bank_and_remounts(tmp_path):
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    steer = walk.steer_toward
    pushes = 0

    def drift(game, x, z, **options):
        nonlocal pushes
        p = game.pos()
        if pushes < 2 and -2.55 < p["x"] < -2.1:
            pushes += 1
            x, z = p["x"], p["z"] + 2
            options["strength"] = 0.75
        steer(game, x, z, **options)

    with ravine(tmp_path, (1.6, 0, 0), actors=actors, trunk_direction=(-1, 0)) as game, \
            Recorder(tmp_path, {"step": 30}) as log, patch.object(walk, "steer_toward", drift):
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=100, recorder=log)
        assert result.success and result.snapshot.link.life == 12
        retreat = next(t for t in trace if t.get("outcome") == "back to bank")
        # Start recovering on the first shove, before side reaches 0.56.
        assert abs(retreat["side"]) == pytest.approx(0.282, abs=0.01) and 0 < retreat["along"] < 2
        assert abs(retreat["predicted_side"]) > 0.5
        assert not any(t.get("outcome") in ("braking", "fell") for t in trace)
    rows = load_run(log.run_dir)["steps"]
    # Retreating from the cut involves stepping down, hopping back over
    # the stump, and making a fresh approach four units behind the cut.
    _, mount, back, stump, retry = [i for i, r in enumerate(rows) if "press x 2" in r["action"]]
    assert max(r["position"][0] for r in rows[back:stump]) >= 2.5
    assert any(r["position"][1] > 1.2 for r in rows[mount:retry])
    assert -1.5 < rows[retry - 1]["position"][0] < -0.5 and rows[retry - 1]["position"][1] == 0
    assert rows[retry - 1]["facing_b"][0] < -0.97


def test_rollback_checks_actual_footing_and_recovers_after_a_brake(tmp_path):
    # Run 119. Arrive moving along at 0.21 and across at 0.12 per frame.
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    with ravine(tmp_path, (1.6, 0, 0), actors=actors, trunk_direction=(-1, 0), coast=True,
                shoves=[[-2, -1.6, 2, -0.21, -0.12]]) as game:
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        raycast = game.rays
        hole = None

        def temporary_hole(segments, objects=False):
            nonlocal hole
            hits = raycast(segments, objects=objects)
            if (hole is None and objects and any(t.get("outcome") == "back to bank" for t in trace)
                    and segments[0][0][1] - segments[0][1][1] == PROBE_LENGTH):
                # Remove the first half-unit of the actual requested stride.
                # Both ideal centre-line samples are still supported.
                hole = segments[0][0]
                hits[0] = None
            return hits

        with patch.object(game, "rays", temporary_hole):
            result = run(game, skill, budget_frames=300)
        assert result.success and result.snapshot.link.life == 12
        retreat, = [t for t in trace if t.get("outcome") == "back to bank"]
        assert 0 < retreat["side"] < 0.3 and retreat["predicted_side"] > 0.5
        brake, = [t for t in trace if t.get("outcome") == "braked at drop"]
        assert brake["edge"][::2] == pytest.approx(hole[::2])
        assert hole[0] > brake["position"][0] and abs(hole[2]) < abs(brake["position"][2])
        assert any(t.get("outcome") == "approach" and t["attempt"] == 2 for t in trace)


@pytest.mark.parametrize("duration", [80, 900])
def test_ravine_return_reports_life_lost_even_if_demo_outlasts_budget(tmp_path, duration):
    recovery = dict(position=(2, 0, 1), frames=duration)
    with ravine(tmp_path, ravine_return=recovery, shoves=[[-11, -8, 4, 0, 0.188]]) as game:
        trunk = cut(game)
        skill = go_to(target=trunk["id"])
        trace = []
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert not result.success and result.reason == "no route" and result.info["why"] == "hurt"
        assert result.info["outcome"] == "fell"
        assert result.info["events"] == ["Demo048_0"] and result.info["returned_to_rim"]
        assert result.info["fall"] == "fell into the ravine and was put back on the rim, lost 1 heart"
        assert result.info["life_before"] == 12 and result.info["life_after"] == 8
        assert result.info["life_lost"] == 4 and result.snapshot.link.position == (2, 0, 1)
        assert sum(t.get("outcome") == "fell" for t in trace) == 1
        assert (result.frames == 800) == (duration == 900)


@pytest.mark.parametrize("persistent", [False, True])
def test_lateral_drift_is_corrected_and_a_fall_is_recorded(tmp_path, persistent):
    # Two frames displace him 0.38 from centre, four carry him off.
    shoves = [[-11, -8, 4 if persistent else 2, 0, 0.188]]
    with ravine(tmp_path, shoves=shoves) as game:
        trunk = cut(game)
        trace = []
        skill = go_to(target=trunk["id"])
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        events = [r for r in trace if "bridge" in r]
        assert events[1]["outcome"] == "at stump" and abs(events[1]["side"]) < 0.1
        assert events[2]["outcome"] == "correcting" and abs(events[2]["side"]) > 0.3
        if persistent:
            assert result.reason == "died" and result.info["outcome"] == "fell"
            assert events[-1]["outcome"] == "fell" and events[-1]["last_standing"][1] > 0
            assert not game.trunks
        else:
            assert result.success and result.snapshot.link.life == 12
            assert events[-1]["outcome"] == "crossed"


def test_trunk_remembered_without_its_actor(tmp_path):
    class Unloaded(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            snapshot.things = ()
            return snapshot

    with ravine(tmp_path) as game:
        cut(game)
        game.step(200)
        state = StateObserver().read(game)
        timber, = observe(game, state.link, state.things).values()
        assert timber.survey(game, state.link.game_frame).bridge
        result = run(game, go_to(*GOAL), budget_frames=600, observer=Unloaded())
        assert result.success and result.info["crossed"]


@pytest.mark.parametrize("missing", [0, 1])
def test_check_each_stride_before_leaving_bank(tmp_path, missing):
    with ravine(tmp_path) as game:
        trunk = cut(game)
        rays = game.rays
        stopped_at = None

        def hole(segments, objects=False):
            nonlocal stopped_at
            hits = rays(segments, objects=objects)
            if objects and len(segments) == 2 and segments[1][0][0] < -3.5:
                # A new hole appears after the initial survey. Remove
                # either the half-unit probe or the full-unit probe.
                # The track can still be curving in from an offset stump.
                axis = next(iter(game.trunks.values())).ridge.axis()
                a, b = [axis.local(*start[::2])[0] for start, _ in segments]
                assert b - a == pytest.approx(0.5)
                stopped_at = game.pos()
                hits[missing] = None
            return hits

        with patch.object(game, "rays", side_effect=hole):
            result = run(game, go_to(target=trunk["id"]), budget_frames=300)
        assert result.reason == "no route" and "footing" in result.info["why"]
        assert result.snapshot.link.position == tuple(stopped_at[k] for k in "xyz")
        assert stopped_at["x"] > -3.5 and result.snapshot.link.mode == "ground"


def test_settling_wait_can_span_calls(tmp_path):
    with ravine(tmp_path) as game:
        trunk = cut(game)
        before = game.pos()
        first = run(game, go_to(target=trunk["id"]), budget_frames=80)
        assert first.reason == "budget" and first.frames == 80
        assert first.snapshot.link.position == tuple(before[k] for k in "xyz")
        last = run(game, go_to(target=trunk["id"]), budget_frames=300)
        assert last.success and last.info["crossed"] and last.frames > 300
        assert last.snapshot.link.position[0] < -18 and last.snapshot.link.mode == "ground"


def test_same_bank_walk_and_goal_just_past_far_tip(tmp_path):
    # A complete ground route exists around the north end of this shorter
    # ravine. A same-bank walk still uses it, a goal across uses the log.
    actors = [(PINE + "_Trunk", -0.7, 0.7, 0), (PINE + "_Stump", 0, 0, 0)]
    wall = dict(start=(5, 0, 15), floor=-60, boxes=BANKS + [[-18, -60, -100, -3.5, 0, -12]],
                actors=actors, trunk_direction=(-1, 0))
    with Game(fake_config(tmp_path, step=30, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)})) as game:
        game.data("set god_mode false")
        with patch.object(game, "rays", wraps=game.rays) as rays:
            walk_result = run(game, go_to(4, 0, 0), budget_frames=200)
            assert walk_result.success and "crossed" not in walk_result.info
            # Ordinary travel checks for upright objects, without remeasuring the log.
            assert all(a[1] == b[1] for call in rays.call_args_list if call.kwargs.get("objects")
                       for a, b in call.args[0])
        result = run(game, go_to(-21, 0, 0), budget_frames=100)
        assert result.frames > 100 and result.success and result.info["crossed"]
        assert result.info["distance"] < 1 and result.snapshot.link.position[1] == 0

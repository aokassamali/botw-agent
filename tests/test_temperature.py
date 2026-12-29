"""Cold exposure and navigation through the same held socket used on the port."""

import json
import math
from dataclasses import replace
from itertools import groupby

import pytest

from botw.fake_game import fake_config
from botw.fake_skills import SOUTH_COLD
from botw.game import Game, Ground
from botw.players.observation import describe
from botw.record import Recorder, load_run
from botw.skills import run
from botw.skills.eval import WAYPOINTS, waypoint_limit
from botw.skills.hazards import Hazards
from botw.skills.planner import MAX_DROP
from botw.skills.scripted import CLIMB_LET_GO, GoTo
from botw.state import LinkState, Snapshot, StateObserver, Thing


def scene(root, region, **env):
    return Game(fake_config(root, extra_env=dict(BOTW_FAKE_SCENE="flat", BOTW_FAKE_NO_ENEMY="1",
                                                 BOTW_FAKE_COLD_REGIONS=json.dumps([region]), **env)))


def test_damage_counts_frames_across_strides_and_resets(tmp_path):
    with scene(tmp_path, (2.7, -10, 10, 10)) as game:
        game.step(0)
        observer = StateObserver()

        def check(life, temp, zone, label):
            snapshot = observer.read(game)
            link = snapshot.link
            assert (link.life, link.temperature, link.zone) == (life, temp, zone)
            text = describe(snapshot, game.pouch(), None, 3000, [], False)
            assert f"Air temperature: {temp} ({label})" in text.splitlines()

        check(12, 15.4, 0, "comfortable")
        # The tenth frame of the push is the first cold frame.
        game.stick("l", -1, 0, 10)
        game.step(10)
        check(12, 14.8, 3, "comfortable")
        game.step(16)
        check(12, 5.2, 3, "comfortable")
        game.step(190)
        check(12, -2.0, 3, "cold")
        game.step(1)
        check(10, -2.0, 3, "cold")
        game.step(199)
        assert game.state()["life"] == 10
        game.step(1)
        assert game.state()["life"] == 8
        for duration in (150, 207):
            game.stick("l", 1, 0, 1)
            game.step(8)
            check(8, 2.8, 0, "cold")
            game.step(22)
            check(8, 15.4, 0, "comfortable")
            game.stick("l", -1, 0, 1)
            game.step(duration)
            check(8, -2.0, 3, "cold")
        game.step(1)
        assert game.state()["life"] == 6


@pytest.mark.parametrize("hour,target", [(1, -4), (5, -3.5), (12, -2), (23, -4)])
def test_cold_target_depends_on_hour(tmp_path, hour, target):
    with scene(tmp_path, (1, -10, 20, 10), SAVAGEWIND_TEST_TIME=str(hour)) as game:
        game.step(0)
        game.stick("l", -1, 0, 8)
        game.step(8)
        assert game.state()["temp"] == 12.4
        game.step(32)
        assert game.state()["temp"] == target


def journey(game, root, goal, budget, **options):
    scans = []
    skill = GoTo(*goal, **options)
    skill.trace = scans.append
    with game, Recorder(root, {}) as log:
        result = run(game, skill, budget_frames=budget, recorder=log)
    rows = load_run(log.run_dir)["steps"]
    assert all(row["life"] == 12 for row in rows)
    return result, rows, scans


def check_probes(rows):
    groups = [(zone, list(group)) for zone, group in groupby(rows, lambda row: row["zone"])]
    assert groups[0][0] == groups[-1][0] == 0
    for i, (zone, cold) in enumerate(groups):
        if zone == 3:
            assert sum(r["frames"] for r in cold) <= 120
            warm = groups[i + 1][1]
            assert sum(r["frames"] for r in warm if "stick l 0 0" in r["action"]) == 40
    return len(groups) // 2


@pytest.mark.parametrize("name,flat_camp", [
    ("Owa Daim shrine", False), ("Owa Daim shrine", True),
    ("Keh Namut shrine", False), ("Korok rock", False),
])
def test_plateau_cold_edge(tmp_path, name, flat_camp):
    env = {"BOTW_FAKE_SCENE": "plateau-open"}
    if name == "Owa Daim shrine":
        # The western journeys also encounter the snow north of z=1960.
        env["BOTW_FAKE_COLD_REGIONS"] = json.dumps(SOUTH_COLD)
    if flat_camp:
        env["BOTW_FAKE_FLAT_CAMP"] = "1"
    game = Game(fake_config(tmp_path, extra_env=env))
    goal = next(row[1:] for row in WAYPOINTS if row[0] == name)
    start = (-952.8, 224.7, 1868.9)
    budget = int(waypoint_limit(start, *goal) * game.config.step)
    result, rows, scans = journey(game, tmp_path, goal, budget, arrival=5)
    link = result.snapshot.link
    assert scans[0]["position"] == start
    assert all(s["destination"] == goal[:2] for s in scans)
    assert link.mode == "ground" and link.zone == 0 and not link.cold
    first = next(i for i, row in enumerate(rows) if row["zone"] == 3)
    assert rows[first]["temperature"] > 5
    if name == "Owa Daim shrine":
        assert result.success and result.info["distance"] <= 5
        assert {(-952, 1955), (-949, 1950), (-958, 1955)} <= set(scans[0]["enemies"])
        contacts = sum(zone == 3 for zone, _ in groupby(rows, lambda r: r["zone"]))
        assert contacts == scans[-1]["cold_visits"] < 12
        if flat_camp:
            assert any(r["enemy_distance"] is not None and r["enemy_distance"] <= 30 and r["sprinting"]
                       for r in rows)
        else:
            assert contacts >= 3
            x, _, z = rows[first]["position"]
            assert x <= -990 and 1960 <= z < 2040
        climb = next(i for i, r in enumerate(rows) if r["zone"] == 3 and r["mode"] == "climb")
        assert CLIMB_LET_GO in rows[climb + 1]["action"]
        assert any(r["position"][0] > -915 and 2040 <= r["position"][2] <= 2100 for r in rows)
    else:
        assert result.reason == "hazard" and result.frames < 100 * game.config.step
        assert 1 <= check_probes(rows) <= 12
        assert rows[first]["mode"] == "air"
        back = next(r for r in rows[first:] if r["zone"] == 0)
        assert back["game_frame"] - rows[first]["game_frame"] <= 32


def test_uncontrollable_slide_remains_one_contact_until_warm(tmp_path, monkeypatch):
    game = Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_SCENE": "plateau-open"}))
    stick = game.stick
    attempts = []

    def no_air_control(side, x, y, frames=None):
        # With yaw zero, left on the stick points back east. Ignore it only
        # until landing, even if the controller tries to brake the slide.
        if side == "l" and x < 0 and game.pos()["air"]:
            attempts.append(game.state()["game_frame"])
            return stick(side, 0, 0, frames)
        return stick(side, x, y, frames)

    monkeypatch.setattr(game, "stick", no_air_control)
    result, rows, scans = journey(game, tmp_path, WAYPOINTS[-1][1:], 5000, arrival=5)
    first = next(row for row in rows if row["zone"] == 3)
    assert attempts[0] == first["game_frame"]
    back = next(r for r in rows if r["game_frame"] > attempts[0] and r["zone"] == 0)
    assert back["game_frame"] - attempts[0] > 120
    assert any(scan["cold_visits"] == len(scan["cold_marks"]) == 1 for scan in scans)
    assert result.reason == "hazard" and result.snapshot.link.mode == "ground"
    assert result.snapshot.link.zone == 0 and not result.snapshot.link.cold


def test_descent_before_release_and_no_timeout_on_the_wall(tmp_path):
    class Wall(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            link = snapshot.link
            if kwargs.get("reset"):
                self.start = link.game_frame
            elapsed = link.game_frame - self.start
            # The last warm sample was already on the wall. Even after the
            # reading rises, the retreat is incomplete until Link lands.
            wall = {8: (MAX_DROP + 1, 15.3), 16: (MAX_DROP + 2, 11.4), 20: (MAX_DROP, 13.8)}
            if elapsed in wall:
                y, temp = wall[elapsed]
                snapshot.link = replace(link, mode="climb", position=(0, y, elapsed / 4), temperature=temp)
            elif elapsed == 24:
                snapshot.link = replace(link, mode="air")
            return snapshot

    with scene(tmp_path, (200, 0, 300, 10)) as game, Recorder(tmp_path, {}) as log:
        result = run(game, GoTo(0, 100), budget_frames=16, observer=Wall(), recorder=log)
    rows = load_run(log.run_dir)["steps"]
    assert "stick l 0 -1 4" in rows[2]["action"] and CLIMB_LET_GO not in rows[2]["action"]
    assert CLIMB_LET_GO in rows[3]["action"]
    assert result.reason == "budget" and result.frames == 28
    assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12


def test_late_slide_keeps_one_fixed_mark_and_waits_for_warm_ground():
    hazards = Hazards((200, 0), 20)
    air = hazards.air

    def read(frame, x, temp, mode):
        link = LinkState((x, 0, 0), frame, life=12, temperature=temp, mode=mode)
        hazards.update(Snapshot(link, (0, 0, 1)), 200 - x)

    read(0, 0, 15.77, "ground")
    read(8, 2, 11.4, "air")
    assert air.returning and air.backtrack((2, 0)) == (0, 0)
    grid = Ground(-50, 0, 0, 33, 8, [[0] * 33 for _ in range(33)])
    before = hazards.blocked(grid)
    read(32, 10, -2.0, "air")
    read(120, 14, None, "air")
    assert before == hazards.blocked(grid)
    assert air.stride(120, 4) == 4 and air.backtrack((14, 0)) == (0, 0)
    read(144, -1, 0.26, "air")
    assert air.returning and not air.failed and air.wait_until is None
    read(148, -2, 2.66, "ground")
    assert not air.returning and air.wait_until is not None
    read(152, -2, 4.06, "ground")
    read(160, -2, 8.86, "ground")
    read(188, -2, 15.77, "ground")
    assert air.visits == len(air.marks) == 1
    assert not air.failed and hazards.destination == hazards.goal and air.wait_until is None


def test_warm_height_drift_and_early_graze():
    hazards = Hazards((-925, 2312), 20)
    for frame, y, z, temp in [(0, 218, 2035, 17.4), (80, 258, 2037, 16.2),
                               (88, 258.4, 2039.3, 11.4), (96, 258, 2037, 16.2)]:
        link = LinkState((-957.2, y, z), frame, life=12, temperature=temp)
        hazards.update(Snapshot(link, (0, 0, 1)), 280)
        assert hazards.air.returning == (frame == 88)
    assert hazards.air.visits == 1 and hazards.air.wait_until is not None


def test_short_oblique_climb_marks_only_the_contact_and_keeps_the_goal():
    hazards = Hazards((-925, 2312), 20)
    for frame, pos, temp, mode in [(0, (-975, 258, 2039), 16.2, "ground"),
                                   (8, (-977.7, 263.6, 2043.4), 11.4, "climb"),
                                   (16, (-974, 258, 2037), 16.2, "ground"),
                                   (56, (-974, 258, 2037), 16.2, "ground")]:
        link = LinkState(pos, frame, life=12, mode=mode, temperature=temp)
        hazards.update(Snapshot(link, (0, 0, 1)), 280)
    assert hazards.destination == hazards.goal
    assert list(hazards.air.marks[0].discs()) == [((-977.7, 2043.4), 20)]


@pytest.mark.parametrize("approach,project", [
    ([(-8, 0), (-0.3, 0)], True),
    ([(-9, 0), (-0.3, -0.1)], True),  # The last short step alone points the wrong way.
    ([(-7.9, 0), (-2, 0)], False),
    ([(-8, -1), (-1, -1)], False),   # Exactly 45 degrees.
    ([(-9, -0.3), (0, -0.3)], False),
    ([(0, 0), (-5, 0)], False),
])
def test_contact_discs_use_travel_before_the_last_stride(approach, project):
    hazards = Hazards((400, 0), 20)
    for frame, (x, z) in enumerate(approach):
        link = LinkState((x, 0, z), frame, temperature=15)
        hazards.update(Snapshot(link, (0, 0, 1)), 400)
    sample(hazards, 8, 0, cold=True)
    discs = [((0, 0), 20)]
    if project:
        discs.extend([((25, 0), 28), ((60, 0), 36)])
    assert list(hazards.air.marks[0].discs()) == discs
    for spacing in (2.5, 8):
        grid = Ground(-30, 0, 0, 33, spacing, [])
        expected = {(i, j) for i in range(33) for j in range(33)
                    if any(math.dist(grid.point(i, j), point) <= r for point, r in discs)}
        assert hazards.blocked(grid) == expected
        inside = hazards.blocked(replace(grid, x=0))
        dx, dz = (1, 0) if approach[-1][0] else (0, 1)
        assert (16, 16) not in inside and (16 + dx, 16 + dz) in inside
        assert (16 - dx, 16 - dz) not in inside


def test_long_bulge_replans_round_the_warm_side(tmp_path):
    # The first turn in this symmetric approach leads west into more cold.
    game = scene(tmp_path, (-500, 30, 40, 280), BOTW_FAKE_TEMP_LAG="10")
    result, rows, scans = journey(game, tmp_path, (0, 340), 4000)
    assert result.success and not result.snapshot.link.cold
    assert 1 <= check_probes(rows) <= 6
    assert max(r["position"][0] for r in rows) > 40
    first = next(i for i, row in enumerate(rows) if row["temperature"] < 14.4)
    mark = scans[-1]["cold_marks"][0]
    assert mark["warm"] == pytest.approx(rows[first - 1]["position"][::2])
    assert mark["cold"] == pytest.approx(rows[first]["position"][::2])


def test_deep_cold_turns_back_alive(tmp_path):
    game = scene(tmp_path, (20, -500, 500, 500))
    result, rows, _ = journey(game, tmp_path, (120, 0), 2500)
    assert result.reason == "hazard" and not result.success
    assert not result.snapshot.link.cold and result.snapshot.link.position[0] < 20
    assert 1 <= check_probes(rows) <= 12


def test_goal_surrounded_by_cold_ends_before_circling_again(tmp_path):
    game = scene(tmp_path, (20, -50, 140, 50), BOTW_FAKE_TEMP_LAG="6")
    result, rows, _ = journey(game, tmp_path, (80, 0), 3500)
    assert result.reason == "hazard" and not result.snapshot.link.cold
    assert check_probes(rows) <= 12


def test_no_route_after_mark_ends_on_warm_ground(tmp_path, monkeypatch):
    game = scene(tmp_path, (20, -500, 500, 500))
    ground = game.ground

    def corridor(*args, **kwargs):
        grid = ground(*args, **kwargs)
        for j in range(grid.n):
            if j != grid.n // 2:
                grid.heights[j] = [None] * grid.n
        return grid

    monkeypatch.setattr(game, "ground", corridor)
    result, rows, scans = journey(game, tmp_path, (200, 0), 500)
    assert result.reason == "hazard" and check_probes(rows) == 1
    assert not scans[-1]["path"] and scans[-1]["cold_marks"]
    assert result.snapshot.link.mode == "ground" and not result.snapshot.link.cold


def test_budget_ending_during_a_dash_still_reaches_warm_ground(tmp_path):
    result, rows, _ = journey(scene(tmp_path, (20, -500, 500, 500)), tmp_path, (60, 0), 80)
    assert result.frames > 80 and result.reason == "budget"
    assert any(r["zone"] == 3 for r in rows)
    assert result.snapshot.link.zone == 0 and not result.snapshot.link.cold


@pytest.mark.parametrize("east,goal", [(28, 120), (500, 60)])
def test_dash_through_thin_strip_or_to_close_goal(tmp_path, east, goal):
    game = scene(tmp_path, (20, -500, east, 500))
    result, rows, scans = journey(game, tmp_path, (goal, 0), 600)
    assert result.success and result.snapshot.link.cold == (east == 500)
    cold_frames = sum(r["frames"] for r in rows if r["zone"] == 3)
    assert 0 < cold_frames <= 150
    if east == 500:
        assert cold_frames > 120
    assert all(b["position"][0] > a["position"][0] for a, b in zip(rows, rows[1:]))
    assert all(not s["cold_marks"] for s in scans)


def test_damage_and_budget_do_not_end_a_cold_retreat(tmp_path, monkeypatch):
    with scene(tmp_path, (0, -100, 100, 100)) as game:
        stick = game.stick

        def stuck_until_hit(side, x, y, frames=None):
            if game.state()["life"] == 12:
                x = y = 0
            return stick(side, x, y, frames)

        monkeypatch.setattr(game, "stick", stuck_until_hit)
        result = run(game, GoTo(120, 0), budget_frames=100)
    assert result.frames > 100 and result.reason == "budget"
    link = result.snapshot.link
    assert link.life == 10 and link.mode == "ground" and link.zone == 0 and not link.cold


@pytest.mark.parametrize("goal,reason", [(42.3, "success"), (43, "hazard")])
def test_dash_limit_from_the_edge(tmp_path, goal, reason):
    # Start on the cold side of the line, with no previous warm sample.
    with scene(tmp_path, (0, -100, 100, 100)) as game:
        result = run(game, GoTo(goal, 0, arrival=0.05), budget_frames=1500)
    assert result.reason == reason and result.snapshot.link.life == 12
    if result.success:
        assert result.frames == 150
    else:
        assert result.snapshot.link.zone == 0 and not result.snapshot.link.cold


def test_unpatched_port_still_uses_damage_ticks(tmp_path):
    with scene(tmp_path, (20, -500, 500, 500), BOTW_FAKE_NO_TEMPERATURE="1") as game:
        result = run(game, GoTo(100, 0), budget_frames=600)
        assert result.success and result.snapshot.link.life == 10
        assert result.snapshot.link.temperature is result.snapshot.link.zone is None
        assert "Air temperature" not in describe(result.snapshot, game.pouch(), None, 3000, [], False)


def test_warm_damage_is_not_a_cold_tick():
    hazards = Hazards((200, 0), 20)
    for frame, life in [(0, 12), (208, 10)]:
        link = LinkState((0, 0, 0), frame, life=life, temperature=15)
        assert not hazards.update(Snapshot(link, (0, 0, 1)), 200)
    assert not hazards.active and not hazards.ticks


def sample(hazards, frame, x, cold=False):
    link = LinkState((x, 0, 0), frame, life=12, temperature=-3.5 if cold else 15.4)
    hazards.update(Snapshot(link, (0, 0, 1)), hazards.goal[0] - x)


def test_known_warm_exit_allows_longer_dash_to_distant_goal():
    hazards = Hazards((200, 0), 20)
    sample(hazards, 0, 36)
    sample(hazards, 200, 0)
    sample(hazards, 208, 2, cold=True)
    assert hazards.destination == (36, 0)
    sample(hazards, 244, 12, cold=True)
    sample(hazards, 324, 34, cold=True)
    assert hazards.hurry and not hazards.air.returning
    sample(hazards, 332, 36)
    assert hazards.destination == hazards.goal and not hazards.air.marks and not hazards.hurry


def test_visit_limit_counts_contacts_instead_of_cold_frames():
    hazards = Hazards((400, 0), 20)
    for visit in range(12):
        x = 20 * visit  # Keep improving, so only the absolute limit applies.
        start = visit * 128
        sample(hazards, start, x)
        sample(hazards, start + 8, x + 2, cold=True)
        sample(hazards, start + 44, x + 12, cold=True)
        assert hazards.air.returning and not hazards.air.failed
        sample(hazards, start + 88, x)
        sample(hazards, start + 128, x)
        assert hazards.air.failed == (visit == 11)


@pytest.mark.parametrize("gain", [14.9, 15])
def test_progress_uses_best_warm_position_across_four_contacts(gain):
    hazards = Hazards((200, 0), 20)
    for visit in range(4):
        frame = 100 * visit
        if visit == 2:
            sample(hazards, frame - 8, gain)  # Back away before touching cold again.
        sample(hazards, frame, 0)
        sample(hazards, frame + 8, 2, cold=True)
        sample(hazards, frame + 40, 40, cold=True)  # Cold progress doesn't count.
        assert not hazards.air.failed
        sample(hazards, frame + 56, 0)
        sample(hazards, frame + 96, 0)
        assert hazards.air.failed == (visit == 3 and gain < 15)


@pytest.mark.parametrize("goal,second,failed", [(22, (2, 0), True), (22, (0, 2), False), (22.1, (2, 0), False)])
def test_near_goal_needs_another_direct_contact_and_failed_dash(goal, second, failed):
    hazards = Hazards((goal, 0), 20)
    for start, (x, z) in [(0, (2, 0)), (100, second)]:
        sample(hazards, start, 0)
        for elapsed in (8, 40):
            link = LinkState((x, 0, z), start + elapsed, temperature=-2)
            hazards.update(Snapshot(link, (0, 0, 1)), goal - x)
            assert not hazards.air.failed
            assert hazards.air.returning == (elapsed == 40)
        sample(hazards, start + 48, 0)
        sample(hazards, start + 88, 0)
        assert hazards.air.failed == (start == 100 and failed)


@pytest.mark.parametrize("delay", [0, 16])
def test_nearby_enemy_skips_or_interrupts_warm_wait(delay):
    hazards = Hazards((200, 0), 20)
    sample(hazards, 0, 0)
    sample(hazards, 8, 2, cold=True)
    if delay:
        sample(hazards, 16, 0)
        assert hazards.air.wait_until == 56
    link = LinkState((0, 0, 0), 16 + delay, life=12, temperature=15.4)
    enemy = Thing("enemy", "Enemy_Test", 1, (0, 0, 30), 30, 13)
    assert hazards.update(Snapshot(link, (0, 0, 1), [enemy]), 200)
    assert hazards.air.wait_until is None and not hazards.hurry
    assert hazards.air.marks and hazards.destination == hazards.goal


def test_enemy_detour_and_sprint_on_the_first_replan_with_marks(tmp_path):
    class Camp(StateObserver):
        seen = False

        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            # Too tired for a flat sprint but still able to sprint past enemies.
            snapshot.link = replace(snapshot.link, stamina=250)
            self.seen |= snapshot.link.zone == 3
            if self.seen:
                x, _, z = snapshot.link.position
                offset = (20 - x, 0, -25 - z)
                snapshot.things = (Thing("enemy", "Enemy_Test", 1, offset, math.hypot(*offset), 13),)
            return snapshot

    with scene(tmp_path, (20, -10, 60, 10)) as game, Recorder(tmp_path, {}) as log:
        result = run(game, GoTo(130, 0), budget_frames=1200, observer=Camp(), recorder=log)
    rows = load_run(log.run_dir)["steps"]
    first = next(i for i, r in enumerate(rows) if r["zone"] == 3)
    back = next(i for i, r in enumerate(rows) if i > first and r["zone"] == 0)
    assert result.success and result.snapshot.link.life == 12
    assert rows[back + 1]["moving"] and rows[back + 1]["sprinting"]
    assert min(r["enemy_distance"] for r in rows[first:]) >= 18
    assert any(r["position"][2] > 20 for r in rows[back:])

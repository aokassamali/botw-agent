"""Geometry, decisions and frame-by-frame outcomes for go_to on rock faces."""

import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from water_fixture import mapped_land

from botw import walk
from botw.fake_game import fake_config
from botw.game import Game, GameError, Ground
from botw.record import Recorder, load_run
from botw.skills import run
from botw.skills.base import Context
from botw.skills.navigation import Journey, Route, WalkingMemory
from botw.skills.planner import pitch_reach
from botw.skills.scripted import GoTo, Wait
from botw.skills.wall import Landing, Wall
from botw.state import StateObserver, Thing

pytestmark = pytest.mark.usefixtures("mapped_land")


# The wall underneath the measured rests is synthetic. The cap overhangs
# them all. The last box is completely inside the buttress in front of it.
LEDGES = [
    [-923.5, 190, 2320.6, -916.5, 207.5, 2324.4],
    [-923.5, 190, 2319.4, -919.6, 230.1, 2323.3],
    [-923.5, 190, 2308.6, -915, 248.2, 2312],
    [-923.5, 190, 2303, -915, 258.7, 2307],
]
ROCK = [
    [-1000, 190, 2200, -923.5, 273, 2400],
    # Above the traverse the face leans out behind rests 3 and 4.
    [-923.5, 232, 2300, -918.6, 273, 2313],
    [-1000, 270, 2200, -914, 273, 2400],
    [-923.5, 190, 2325, -917.5, 273, 2331],
    [-922, 200, 2327, -919, 255, 2329],
]
GOAL = (-925, 2312, 274.2)


def uneven_face():
    # Piecewise slopes, including an outward lean above the third bump.
    # Behind the fourth rest at z 2304 the wall stays recessed up to
    # y 262. Farther south, around z 2310, it already leans out at 250.
    contour = [(190, -916), (196, -917.7), (201, -918.1), (208, -920),
               (214, -921), (220, -920), (222, -920.8), (232, -920.7),
               (240, -919), (250, -918), (258, -917.6), (262, -917.3), (266, -914), (273.3, -914)]
    rock = [[-970, y0, 2290, x1, y1, 2340, (x1-x0)/(y1-y0), 0, 0]
            for (y0, x0), (y1, x1) in zip(contour, contour[1:])]
    return rock + [
        [-925, 250, 2307, -914.5, 258, 2316, 0.44, 0, 0],
        [-925, 258, 2307, -913.4, 266, 2316, 0.1375, 0, 0],
        [-925, 266, 2307, -913.4, 273.3, 2316],
        [-925, 190, 2312, -911.4, 194.2, 2316],  # a walkable step at the foot
        [-925, 201, 2319.8, -916.3, 207.3, 2324.6, 0.45, -0.32, 0.1],
        [-925, 224, 2314.5, -916.8, 230.6, 2322, 0.65, -0.22, -0.09],
        [-925, 241, 2308.6, -915, 248.2, 2312.6, 0.65, 0.05, -0.03],
        [-925, 253, 2302.5, -914.9, 258.2, 2306.4, 0.6, -0.12, 0.14],
        [-922, 200, 2327, -919, 255, 2329],  # buried
    ]


def scene(tmp_path, *, start=(-909, 190, 2320), floor=190, boxes=None, **options):
    wall = dict(start=start, floor=floor, boxes=ROCK + LEDGES if boxes is None else boxes, **options)
    return Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)}))


def journey(tmp_path, game, goal=GOAL, observer=None, budget=4000, god_mode=False):
    trace = []
    skill = GoTo(*goal)
    skill.trace = trace.append
    with game, Recorder(tmp_path, {}) as log:
        if god_mode:
            game.data("set god_mode true")
        result = run(game, skill, budget_frames=budget, observer=observer, recorder=log)
    json.dumps(trace, allow_nan=False)
    return result, load_run(log.run_dir)["steps"], trace


def test_rays_at_hold_and_buried_surface(tmp_path):
    with scene(tmp_path) as game:
        with pytest.raises(GameError, match="step 0"):
            game.rays([((0, 0, 0), (1, 2, 3))])
        held = game.step(0)
        low = game.ground(33, 1, up=68, down=1)
        high = game.ground(33, 1, up=100, down=1)
        assert low.height_at(-920, 2328) == 255 and high.height_at(-920, 2328) == 273
        assert low.height_at(-921, 2321) == 230.1 and high.height_at(-921, 2321) == 273
        segments = [((-920, 258, 2328), (-920, 248, 2328)),  # inside
                    ((-910, 256, 2328), (-920, 256, 2328)),  # hits outer face first
                    ((-910, 231, 2321), (-921, 231, 2321)),  # open
                    ((-910, 280, 2321), (-920, 270, 2321))]
        fractions = game.rays(segments * 64)
        assert fractions == pytest.approx([0.3, 0.75, None, 0.7] * 64)
        data = game.data("rays 1 -909 200 2320 -909 180 2320")
        assert data == {"hits": [0.5], "micros": data["micros"]} and data["micros"] >= 0
        assert game.step(0) == held


def test_bad_segments_and_invalid_replies(tmp_path):
    with scene(tmp_path) as game:
        game.step(0)
        for args in ("", " 0", " 257", " 1 1 2", " 1 1 2 3 4 5 nan", " 1 1 2 3 4 5 6 7"):
            with pytest.raises(GameError, match="Usage: rays"):
                game.data("rays" + args)
        segment = (1, 2, 3, 4, 5, 6)
        for segments in ([], [segment] * 257, [segment[:5]], [(1, 2, 3, 4, 5, math.inf)], [((1, 2), (3, 4))]):
            with pytest.raises(ValueError):
                game.rays(segments)
        for hits in (None, [], [1.1], [False], [math.nan], ["0.5"]):
            with patch.object(game, "data", return_value={"hits": hits}), pytest.raises(GameError):
                game.rays([segment])


def assert_only_ground_jumps(steps):
    previous = "ground"
    airborne = 0
    for row in steps:
        if any(cmd.startswith("press x ") for cmd in row["action"]):
            assert previous == "ground" and not airborne
            airborne = 12
        if row["mode"] == "air":
            assert airborne >= row["frames"]
            airborne -= row["frames"]
        else:
            assert row["mode"] in ("ground", "climb")
            airborne = 0
        previous = row["mode"]


def test_measured_wall_in_five_pitches(tmp_path):
    result, steps, trace = journey(tmp_path, scene(tmp_path, stamina=100))
    assert result.success and result.snapshot.link.mode == "ground"
    assert result.info["distance"] <= 3 and result.snapshot.link.position[1] == 273
    assert_only_ground_jumps(steps)
    assert min(r["stamina"] for r in steps) > 0 and min(r["life"] for r in steps) == 12
    pitches = [r for r in trace if "chain" in r]
    assert [r["pitch"]["end"][1] for r in pitches] == [207.5, 230.1, 248.2, 258.7, 273]
    assert max(r["pitch"]["travel"] for r in pitches) <= 850 / 35
    assert len(pitches[0]["chain"]) >= 2
    assert sum(r.get("outcome") == "landed" for r in trace) == 5
    buried = [p for row in trace for p in row.get("ledges", []) if p["position"][1] == 255]
    assert buried and all(not p["confirmed"] and p["reason"] == "closed to outside" for p in buried)
    entries = [before["stamina"] for before, after in zip(steps, steps[1:])
               if before["mode"] == "ground" and after["mode"] in ("climb", "air")]
    assert entries == [1000] * 5
    diagonal = [r for r in steps if r["mode"] == "climb" and 231 <= r["position"][1] <= 248]
    assert diagonal[0]["position"][2] - diagonal[-1]["position"][2] > 9
    assert any(float(cmd.split()[2]) > 0.5 for r in diagonal for cmd in r["action"] if cmd.startswith("stick l "))


@pytest.mark.parametrize("distance", [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])
def test_five_pitches_close_the_measured_gap_before_every_jump(tmp_path, distance):
    # Recess each face by twice the desired distance. The scan puts
    # the rest in the middle of each shelf under the overhanging cap.
    boxes = [[6 + i * 2 * distance, 0, -8, 80, 15 * (i + 1), 8] for i in range(5)]
    boxes.append([5, 72, -8, 80, 75, 8])
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=boxes,
                 lip_offset=distance, attach_frames=1000)
    # At this walking speed even the nearest shelf is still out of
    # FakeGame's grab range after the old two-frame lead.
    game.config.extra_env["BOTW_FAKE_STEP_SPEED_SCALE"] = "0.38"
    result, steps, trace = journey(tmp_path, game, (17, 0, 75))
    assert result.success and result.snapshot.link.life == 12
    assert_only_ground_jumps(steps)
    assert [r["position"][1] for r in trace if r.get("outcome") == "landed"] == [15, 30, 45, 60, 75]
    jumps = [r for r in trace if r.get("outcome") == "ledge jump"]
    assert len(jumps) == 4
    for jump in jumps:
        distances = jump["lead_distances"]
        assert distances[0] == pytest.approx(distance)
        assert 2 < jump["lead_frames"] == len(distances) - 1 <= 14
        assert min(distances[:-1]) > 0.7
        assert distances[-1] == jump["rock_distance"] <= 0.7
    assert len([r for r in trace if r.get("outcome") == "grip held"]) == 5


def test_uneven_wall_with_tilted_ledges_and_a_leaning_rim(tmp_path):
    game = scene(tmp_path, start=(-906.9, 190, 2319.9), boxes=uneven_face())
    result, steps, trace = journey(tmp_path, game)
    assert result.success and min(s["stamina"] for s in steps) > 0
    assert_only_ground_jumps(steps)
    assert all(s["life"] == 12 for s in steps)
    paths = [r["chain"] for r in trace if "chain" in r]
    assert [c[0]["position"][1] for c in paths] == pytest.approx([207.5, 230, 248, 258.5, 273.3], abs=0.6)
    assert all(p["patch_size"] >= 1 for c in paths for p in c)
    assert 2321 <= paths[0][0]["position"][2] <= 2323
    assert any("stick l " in a and float(a.split()[2]) > 0.25 for s in steps
               if s["mode"] == "climb" and 231 < s["position"][1] < 247 for a in s["action"])
    assert all(p["position"][1] != 194.2 for c in paths for p in c)


def test_300_frame_calls_resume_each_pitch_and_finish_on_the_ground(tmp_path):
    def wall():
        return scene(tmp_path, start=(-906.9, 190, 2319.9), boxes=uneven_face())

    with wall() as game:
        long = run(game, GoTo(*GOAL), budget_frames=14000)
    assert long.success
    trace = []
    calls = []
    with wall() as game, Recorder(tmp_path, {}) as log:
        for i in range(10):
            # A small refinement of a coordinate goal keeps the same journey.
            skill = GoTo(GOAL[0] + i % 2, *GOAL[1:])
            skill.trace = trace.append
            result = run(game, skill, budget_frames=300, recorder=log)
            calls.append(result)
            assert result.snapshot.link.mode == "ground"
            if i == 0:
                memory = game.journey
                face = memory.climber.wall
            assert game.journey is memory and memory.climber.walls == [face]
            assert memory.climber.route is None
            if result.success:
                break
            assert result.reason == "budget" and 300 <= result.frames <= 1000
            assert result.info["rest"] == result.snapshot.link.position
            if memory.climber.chain:
                assert len(memory.climber.trail) == i + 1
                assert result.info["next_pitch"]["end"] == face.centre(memory.climber.chain[0])
            else:
                assert result.info["next_pitch"] is None
    assert calls[-1].success and sum(r.frames for r in calls) <= 1.25 * long.frames
    assert [r.info["rest"][1] for r in calls[:-1]] == pytest.approx([207.5, 230, 248, 258.5, 273.3], abs=0.6)
    landed = [r["pitch"] for r in trace if r.get("outcome") == "landed"]
    assert len(landed) == 5 and [r.info["next_pitch"] for r in calls[:-2]] == landed[1:]
    steps = load_run(log.run_dir)["steps"]
    assert_only_ground_jumps(steps)
    assert all(s["stamina"] > 0 and s["life"] == 12 for s in steps)
    assert sum(s["frames"] for s in steps) == sum(r.frames for r in calls)


@pytest.mark.parametrize("frames,rest", [(80, 0), (200, 0), (375, 18)])
def test_unrecorded_wall_contact_finds_nearest_rest(tmp_path, frames, rest):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 80, 38, 30], [6, 35, -30, 80, 38, 30], [7, 0, -2, 10, 18, 2]])
    trace = []
    skill = GoTo(18, 0, 38)
    skill.trace = trace.append
    with game, Recorder(tmp_path, {}) as log:
        game.step(0)
        game.stick("l", -1, 0, 25)
        game.step(25)
        game.stick("l", 0, 1, frames)
        game.step(frames)
        assert game.journey is None
        result = run(game, skill, budget_frames=15, recorder=log)
        assert not game.journey.climber.trail  # The contact in mid-air is never a foothold.
    assert trace[0]["recovery"][1] == rest
    assert result.reason == "budget" and 15 < result.frames <= 715
    assert result.snapshot.link.mode == "ground" and result.info["rest"][1] == rest
    assert all(s["mode"] != "air" and s["life"] == 12 for s in load_run(log.run_dir)["steps"])


def test_unrecorded_contact_just_below_the_rim_does_not_plan_a_descent(tmp_path):
    with scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[[1, 0, -30, 80, 18, 30]]) as game:
        game.step(0)
        game.stick("l", -1, 0, 4)
        game.step(4)
        game.stick("l", 0, 1, 400)
        game.step(400)
        result = run(game, GoTo(18, 0, 18), budget_frames=15)
        assert result.reason == "budget" and result.info["rest"][1] == 18
        assert result.info["next_pitch"] is None
        assert run(game, GoTo(18, 0, 18), budget_frames=100).success


def test_short_wall_finishes_the_only_pitch_after_budget(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[[6, 0, -30, 80, 24.27, 30]])
    result, steps, _ = journey(tmp_path, game, (18, 0, 24.27), budget=24)
    assert result.reason == "budget" and 24 < result.frames <= 724
    assert result.info["rest"][1] == 24.27 and result.info["next_pitch"] is None
    assert result.snapshot.link.mode == "ground" and all(s["mode"] != "air" for s in steps)


def test_descent_uses_the_recorded_trail_across_budgets(tmp_path):
    with scene(tmp_path, boxes=ROCK + [LEDGES[0], LEDGES[1], LEDGES[3]]) as game:
        for y in (207.5, 230.1, 207.5, 190):
            result = run(game, GoTo(*GOAL), budget_frames=300)
            assert result.reason == "budget" and result.info["rest"][1] == y
            assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12
        assert result.info["next_pitch"] is None
        failed = run(game, GoTo(*GOAL), budget_frames=300)
        assert failed.reason == "no route" and failed.frames == 0


def narrow_start(tmp_path):
    return scene(tmp_path, start=(9, 18, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -40, 100, 55, 40], [6, 52, -40, 100, 55, 40],
        [8, 0, -1.3, 10, 18, 1.3], [7, 20, 9, 10, 36, 12]])


def test_attach_here_then_traverse_on_wall(tmp_path):
    result, steps, trace = journey(tmp_path, narrow_start(tmp_path), (19, 0, 55), budget=300)
    pitch = next(r for r in trace if "chain" in r)
    assert pitch["attach"][2] == 0 and pitch["pitch"]["end"][2] >= 9
    assert next(r for r in steps if r["mode"] == "climb")["position"][2] == pytest.approx(0)
    assert result.info["rest"][1] == 36 and result.info["rest"][2] > 9
    assert result.reason == "budget"
    assert_only_ground_jumps(steps)


def jump_shelf(tmp_path, width=5, distance=0.15, **options):
    return scene(tmp_path, start=(10 - distance, 60, 0), floor=0, inward=(1, 0), attach_frames=1000,
                 boxes=[[10, 0, -30, 80, 80, 30], [6, 76, -30, 80, 80, 30],
                        [7, 55, -width, 10, 60, width]], **options)


@pytest.mark.parametrize("distance,mode", [(0.8, "climb"), (0.81, "air"), (1.3, "air")])
def test_fake_grab_range_is_fixed_at_the_press(tmp_path, distance, mode):
    with jump_shelf(tmp_path, distance=distance) as game:
        game.step(0)
        walk.steer_toward(game, 10, 0, frames=12, strength=0.8)
        game.press("x", 1)
        game.step(8)
        assert StateObserver().read(game).link.mode == mode
        if mode == "air":
            game.step(4)
            assert StateObserver().read(game).link.mode == "ground"


@pytest.mark.parametrize("defect,expected", [
    ("miss", "landed again"), ("shed", "shed by rock"), ("ignored", "stayed grounded"),
])
def test_jump_retries_from_a_different_standing_spot(tmp_path, defect, expected):
    options = dict(ignored_jumps=1) if defect == "ignored" else dict(bad_grips=[[60, -0.25, 0.25, defect]])
    trace = []
    distance = 1.1 if defect == "shed" else 0.15
    with jump_shelf(tmp_path, distance=distance, **options) as game, Recorder(tmp_path, {}) as log:
        skill = GoTo(18, 0, 80)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=1200, recorder=log)
        assert result.success and result.snapshot.link.life == 12
        first, second = [r for r in trace if "result" in r and "spot" in r]
        assert [first["result"], second["result"]] == [expected, "held"]
        assert first["spot"] == pytest.approx((10 - distance, 60, 0))
        assert 0.4 <= abs(first["spot"][2] - second["spot"][2]) <= 0.6
        assert first["pressed"] == (defect != "shed")
        assert second["pressed"] and second["rock_distance"] <= 0.7
        if defect != "shed":
            assert second["takeoff"] == pytest.approx(second["spot"], abs=0.01)
            assert first["lead_frames"] == second["lead_frames"] == 0
        wall = game.journey.climber.walls[0]
        assert wall.jump_spots == {first["spot"]: False, second["spot"]: True}
        rest = wall.preferred_rest(replace(wall.local(first["spot"]), patch_size=2))
        assert wall.centre(rest) == pytest.approx(second["spot"])
    rows = load_run(log.run_dir)["steps"]
    assert_only_ground_jumps(rows)
    assert sum("press x 1" in r["action"] for r in rows) == (1 if defect == "shed" else 2)
    if defect == "shed":
        assert first["velocity"][0] < 0
    else:
        assert first["airborne"] == (defect == "miss")


def test_ledge_jump_remeasures_and_limits_distinct_attempts_across_calls(tmp_path):
    trace = []
    with jump_shelf(tmp_path, jump_misses=4) as game, Recorder(tmp_path, {}) as log:
        skill = GoTo(18, 0, 80)
        skill.trace = trace.append
        first = run(game, skill, budget_frames=13, recorder=log)
        assert first.reason == "budget" and first.snapshot.link.position == pytest.approx((9.85, 60, 0))
        second = run(game, skill, budget_frames=300, recorder=log)
        assert second.snapshot.link.life == 12 and second.snapshot.link.mode == "ground"
        assert second.reason == "no route" and "4 failed jumps" in second.info["why"]
        assert run(game, GoTo(18, 0, 80), budget_frames=300).frames == 0
    jumps = [r for r in trace if r.get("outcome") == "ledge jump"]
    assert [r["attempt"] for r in jumps] == [1, 2, 3, 4]
    assert [r["rock_distance"] for r in jumps] == pytest.approx([0.15] * 4)
    assert len({p["spot"] for p in jumps}) >= 3
    assert all(0.4 <= abs(a["spot"][2] - b["spot"][2]) <= 0.6 for a, b in zip(jumps, jumps[1:]))
    assert [r["result"] for r in second.info["jumps"]] == ["landed again"] * 4
    assert_only_ground_jumps(load_run(log.run_dir)["steps"])


def test_shed_on_the_last_budget_frame_never_presses_at_the_old_spot(tmp_path):
    with jump_shelf(tmp_path, distance=1.1, bad_grips=[[60, -0.25, 0.25, "shed"]]) as game:
        first = run(game, GoTo(18, 0, 80), budget_frames=1)
        assert first.reason == "budget"
        attempt, = game.journey.climber.jumps
        assert attempt["result"] == "shed by rock" and not attempt["pressed"]
        trace = []
        skill = GoTo(18, 0, 80)
        skill.trace = trace.append
        assert run(game, skill, budget_frames=1000).success
        jump, = [t for t in trace if t.get("outcome") == "ledge jump"]
        assert 0.4 <= abs(jump["takeoff"][2]) <= 0.6


def test_do_not_shift_closer_to_a_drop_even_when_both_sides_have_floor(tmp_path):
    game = jump_shelf(tmp_path, width=1, jump_misses=1)
    result, rows, trace = journey(tmp_path, game, (18, 0, 80))
    assert result.reason == "no route" and "no safe shift" in result.info["why"]
    assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"
    assert all(r["position"][2] == pytest.approx(0) for r in rows)
    assert len([t for t in trace if t.get("outcome") == "ledge jump"]) == 1


def test_no_walking_to_an_out_of_range_grip_on_a_ledge(tmp_path):
    start = (7.4, 60, 0)
    result, steps, trace = journey(tmp_path, exposed_shelf(tmp_path, start=start), (18, 0, 80))
    assert result.reason == "no route" and "no safe grip within 2.5" in result.info["why"]
    assert not steps and result.snapshot.link.position == start


@pytest.mark.parametrize("reason,frames", [("lost rock before jump", 1), ("rock receding", 2)])
def test_chest_ray_loses_contact_during_push_shifts_before_pressing(tmp_path, reason, frames):
    measure = Wall.grip_distance

    def moving_face(wall, position, dx, dz):
        # The face recedes even though velocity is still pointing inward.
        x, _, z = position
        if abs(z) < 0.1 and x > 9:
            return None if frames == 1 else 1 + (x - 9)
        return measure(wall, position, dx, dz)

    with patch.object(Wall, "grip_distance", moving_face):
        result, rows, trace = journey(tmp_path, jump_shelf(tmp_path, distance=1), (18, 0, 80))
    assert result.success
    first, second = [r for r in trace if "result" in r and "spot" in r]
    assert first["result"] == reason and first["lead_frames"] == frames and not first["pressed"]
    assert second["result"] == "held" and abs(second["spot"][2]) >= 0.4
    assert sum("press x 1" in r["action"] for r in rows) == 1


@pytest.mark.parametrize("stalled,shift", [(12, False), (13, True)])
def test_last_lead_frame_can_get_in_range_otherwise_shift(tmp_path, stalled, shift):
    # Two moving frames bring the rock within reach.
    game = jump_shelf(tmp_path, distance=1, shoves=[[8.99, 9.01, stalled, 0, 0]])
    result, rows, trace = journey(tmp_path, game, (18, 0, 80))
    assert result.success
    first, *more = [r for r in trace if "result" in r and "spot" in r]
    assert first["lead_frames"] == 14 and first["pressed"] != shift
    assert bool(more) == shift
    if shift:
        assert "after 14 frames" in first["result"] and abs(more[0]["spot"][2]) >= 0.4
    assert sum("press x 1" in r["action"] for r in rows) == 1


def test_journey_forgets_on_change_of_destination_or_distance(tmp_path):
    with scene(tmp_path, boxes=[], start=(0, 0, 0), floor=0, actors=[["FldObj_Terminal_A_01", 30, 0, 0]]) as game:
        def begin(**kwargs):
            assert run(game, GoTo(**kwargs), budget_frames=1).reason == "budget"
            return game.journey

        actor = begin(target=1)
        assert begin(target=1) is actor
        first = begin(x=30, z=0, y=0)
        assert first is not actor and begin(x=31, z=1) is first
        second = begin(x=30, z=0, y=20)
        assert second is not first
        game.stick("l", 0, 1, 50)
        game.step(50)
        assert begin(x=30, z=0, y=20) is not second


def test_death_during_another_action_forgets_the_journey(tmp_path):
    game = scene(tmp_path)
    game.config.extra_env["BOTW_FAKE_DIE_AFTER_FRAMES"] = "12"
    with game:
        assert run(game, GoTo(*GOAL), budget_frames=1).reason == "budget"
        assert game.journey.climber.wall is not None
        assert run(game, Wait(16), budget_frames=16).reason == "died"
        assert game.journey is None


def test_rim_prefers_straight_above_to_a_wider_distant_patch():
    wall = Wall(None, 0, 0, 0, 1, 273.3, pitch_reach(1000))
    close, wide = Landing(1, 273.3, 0, 1), Landing(6, 273.3, 0, 3)
    wall.landings.update([close, wide])
    with patch.object(wall, "connected", return_value=True):
        assert wall.choose(Landing(0, 258.3, 0)) == (close,)


@pytest.mark.parametrize("removed", [1, 2])
def test_missing_rest_descends_one_pitch_at_a_time(tmp_path, removed):
    boxes = ROCK + [b for i, b in enumerate(LEDGES) if i != removed]
    result, steps, trace = journey(tmp_path, scene(tmp_path, boxes=boxes))
    assert result.reason == "no route" and "too tall" in result.info["wall"] and "ledge" in result.info["wall"]
    assert result.info["why"] == result.info["wall"] and result.info["height"] == pytest.approx(84.2)
    assert result.snapshot.link.position[1] == 190 and result.snapshot.link.mode == "ground"
    assert_only_ground_jumps(steps)
    assert all(r["life"] == 12 and r["stamina"] > 0 for r in steps)
    landed = [r["position"][1] for r in trace if r.get("outcome") == "landed"]
    assert landed == ([207.5, 190] if removed == 1 else [207.5, 230.1, 207.5, 190])
    assert trace[-1]["outcome"] == "no route" and trace[-1]["blocked_at"][1] == landed[removed - 1]
    assert any(p["reason"] == "beyond pitch reach" for p in trace[-1]["disconnected"])
    assert not any("press b" in cmd for r in steps for cmd in r["action"])


def test_starts_halfway_up_and_finds_its_own_descent(tmp_path):
    game = scene(tmp_path, start=(-917.15, 207.5, 2322), boxes=ROCK + [LEDGES[0]])
    result, steps, trace = journey(tmp_path, game)
    assert result.reason == "no route" and result.snapshot.link.position[1] == 190
    assert all(r["mode"] != "air" for r in steps)
    assert [r["outcome"] for r in trace[-3:]] == ["landed", "at rest", "no route"]


def test_single_pitch_uses_the_ordinary_route(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), stamina=150, boxes=[[6, 0, -50, 100, 20, 50]])
    with patch.object(Wall, "scan", side_effect=AssertionError("unexpected wall scan")):
        result, rows, _ = journey(tmp_path, game, (16, 0, 20), budget=900)
    assert result.success and result.snapshot.link.position[1] == 20
    assert sum(r["mode"] == "climb" for r in rows) >= 65
    assert all(r["stamina"] > 0 and r["mode"] != "air" for r in rows)
    entries = [a["stamina"] for a, b in zip(rows, rows[1:]) if a["mode"] == "ground" and b["mode"] == "climb"]
    assert entries == [1000]


@pytest.mark.parametrize("end", [35, 45])
def test_walk_around_gully_on_deck(tmp_path, end):
    # The two steps down are each legal. A 12-unit climb is the only
    # exit to the east. The detour can extend beyond the first fine scan.
    game = scene(tmp_path, start=(0, 192, 0), floor=180, inward=(1, 0), boxes=[
        [-120, 180, -120, 6, 192, 120], [6, 180, -120, 9, 186, 120],
        [15, 180, -120, 120, 192, 120], [6, 180, end, 15, 192, 120]])
    result, steps, trace = journey(tmp_path, game, (90, 0, 192), budget=900)
    assert result.success
    assert all(s["position"][1] == 192 and s["mode"] == "ground" for s in steps)
    assert max(s["position"][2] for s in steps) >= end
    assert all(h == 192 for _, h, _ in trace[0]["path"])


@pytest.mark.parametrize("start", [(-571.7, 182.6, 1708.8), (-578.0, 178.8, 1705.3)])
def test_walk_over_tower_site_mound(tmp_path, start):
    # Combined low and high scans around the mound at frame 2152.
    # Interpolate the 2.5-unit survey for FakeGame's individual footfalls.
    grid = Ground(-571.7, 182.6, 1703.8, 9, 2.5, [
        [176.5, 179.2, 179.6, 179.8, 178.2, 177.6, 177.7, 177.6, 177.6],
        [175.4, 176.3, 176.6, 177.0, 178.2, 177.7, 177.6, 177.6, 177.6],
        [175.6, 176.2, 176.4, 177.0, 178.2, 177.7, 177.6, 177.6, 177.7],
        [175.8, 176.4, 176.6, 177.4, 178.0, 178.4, 179.3, 178.4, 179.2],
        [176.5, 177.2, 178.0, 182.1, 176.6, 176.4, 177.6, 177.6, 184.0],
        [177.3, 178.1, 180.3, 183.0, 184.2, 177.2, 177.1, 177.0, 178.2],
        [177.7, 178.7, 180.5, 181.7, 182.6, 183.6, 184.3, 177.0, 176.8],
        [177.7, 179.4, 179.5, 180.5, 181.1, 181.7, 182.4, 183.4, 176.5],
        [177.6, 179.1, 179.3, 178.9, 179.1, 179.4, 180.0, 180.7, 181.7],
    ])
    heights = [[round(grid.height_at(grid.x + i / 4, grid.z + j / 4), 2)
                for i in range(-40, 41)] for j in range(-40, 41)]
    mound = dict(x0=grid.x - 10, z0=grid.z - 10, spacing=0.25, heights=heights)
    goal = (-568.7, 1697.4)
    with scene(tmp_path, start=start, floor=177.6, boxes=[], ledge_floor=mound, run_physics=True,
               actors=[("Enemy_Bokoblin_Junior", -595.85, 176, 1702.59)]) as game:
        game.step(0)
        route = Route(game, *goal, arrival=5)
        Journey.resume(route, None, start)
        # Even the old record from the failed run must leave this approach usable.
        route.walking.drops.append(((-571.39, 183.88, 1707.01), (-578.4, 177.63, 1704.48),
                                    "no progress after drop"))
        game.journey.pause(start)
        result = run(game, GoTo(*goal, arrival=5), budget_frames=300)
    assert result.success and result.info["distance"] <= 5
    assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"


@pytest.mark.parametrize("wall_y", [258.03, 273.3])
def test_run_46_measured_pillar_top(tmp_path, wall_y):
    # Use the recorded walking grid for the first decision, and the
    # independent one-unit survey for collision, rays and later plans.
    lines = (Path(__file__).parent / "fixtures" / "top-map.txt").read_text().splitlines()
    heights = [[None if h == "." else float(h) for h in row.split()[1:]] for row in lines[2:-1]]
    raster = dict(x0=-930, z0=2298, spacing=1, heights=heights)
    start = (-917.94751, 273.3049, 2305.53149)
    game = scene(tmp_path, start=start, floor=189.9, boxes=[], ledge_floor=raster, run_physics=True)
    ground = game.ground

    def recorded(n, spacing=1, **kwargs):
        grid = ground(n, spacing, **kwargs)
        if n == 33 and spacing == 2.5 and abs(grid.x - start[0]) < 0.01:
            # Central nine cells each way in the original plan.
            rows = [
                [273.681, 273.327, 219.224, 214.09, None, None, None, None, None],
                [273.553, 273.213, 273.305, 216.66, None, None, None, None, None],
                [273.15, 272.965, 273.305, 273.305, None, None, None, None, None],
                [273.016, 272.553, 272.715, 273.224, 265.945, 257.957, None, None, None],
                [273.008, 272.744, 272.483, 272.983, 273.305, 273.305, None, None, None],
                [272.91, 273.568, 272.803, 272.787, 273.117, 273.305, None, None, None],
                [273.893, 274.169, 274.151, 272.961, 273.054, 273.305, None, None, None],
                [273.927, 274.182, 274.169, 273.437, 273.042, 273.305, None, None, None],
                [275.067, 274.169, 274.281, 274.221, 273.305, 273.305, None, None, None],
            ]
            for j, row in enumerate(rows, 12):
                grid.heights[j][12:21] = row
        return grid

    trace = []
    with game, Recorder(tmp_path, {}) as log, patch.object(game, "ground", recorded):
        game.data("set god_mode false")
        game.step(0)
        route = Route(game, *GOAL[:2], arrival=5, goal_y=GOAL[2])
        Journey.resume(route, None, start)
        route.block_wall((-915.6386, wall_y, 2303.2285), (-0.993, -0.118))
        game.journey.pause(start)
        skill = GoTo(*GOAL, arrival=5)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300, recorder=log)
    assert result.success and result.snapshot.link.life == 12
    steps = load_run(log.run_dir)["steps"]
    assert all(s["mode"] == "ground" for s in steps)
    if wall_y < 260:
        assert trace[0]["path"][0][0] < start[0]
        for x, _, z in [start, *(s["position"] for s in steps)]:
            # Distance to the nearest square of the raster below the rim.
            assert min(math.hypot(max(0, abs(x + 930 - i) - 0.5), max(0, abs(z - 2298 - j) - 0.5))
                       for j, row in enumerate(heights) for i, h in enumerate(row)
                       if h is None or h < 267) >= 1.5
    else:
        # Force the same narrow exit by failing the wall on this floor.
        assert trace[0]["path"][0] in trace[0]["narrow"]
        assert trace[0]["path"][0][0] > start[0]
        assert all(s["frames"] <= 2 and "release b" in s["action"]
                   for s in steps if s["position"][2] <= 2308)


def test_walk_prefers_room_to_turn_over_a_shortcut_along_the_edge(tmp_path):
    # The missing floor between two rows never shows up in the fine grid.
    game = scene(tmp_path, start=(0, 0, 0), floor=-80, boxes=[
        [-40, -80, -20, 40, 0, 0.4], [-40, -80, 2.1, 40, 0, 20],
        [-40, -80, 0, 3, 0, 3], [15, -80, 0, 40, 0, 3]])
    result, steps, trace = journey(tmp_path, game, (20, 0, 0), budget=200)
    assert result.success
    assert (5, 0, 0) in trace[0]["narrow"]
    refused = next(r for r in trace[0]["clearance_refusals"] if r["cell"] == (5, 0, 0))
    assert not refused["retained"] and refused["drop"] == pytest.approx(80)
    assert refused["target"] == (20, 0) and refused["via"] is None
    assert all(z < -1.1 for x, _, z in trace[0]["path"] if 4 < x < 14)
    assert all(s["mode"] == "ground" for s in steps)


def test_unclimbable_wall_on_the_way_is_a_detour(tmp_path):
    # A small step in front of a tall block triggers the wall scan. There
    # are no ledges, but the wide grid can see past either end of the block.
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [3, 0, -6, 25, 45, 6], [1, 0, -50, 2.99, 5, 50],
        [3, 0, 6.01, 40, 5, 50], [3, 0, -50, 40, 5, -6.01]])
    result, steps, trace = journey(tmp_path, game, (60, 0, 0), budget=800)
    assert result.success
    assert [r.get("outcome") for r in trace[1:3]] == ["no reachable ledge", "wall detour"]
    assert trace[3]["failed_walls"] and abs(trace[3]["via_after"][1]) > 6
    assert max(r["position"][1] for r in steps) <= 5


def test_short_final_step_goes_back_to_the_walking_planner(tmp_path):
    # Link mantles onto the near shelf five units before the intended rim.
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [12, 0, -35, 100, 43, 35], [6, 42, -35, 100, 43, 35],
        [7, 0, -3, 12, 19, 3], [9, 0, -2, 12, 38, 2]])
    result, steps, trace = journey(tmp_path, game, (20, 0, 43))
    assert result.success and result.snapshot.link.position[1] == 43
    assert_only_ground_jumps(steps)
    assert any(r["position"][1] == 38 and "path" in r for r in trace)
    assert all(r["position"][1] < 38 for r in trace if "pitch" in r and "outcome" not in r)


def test_empty_centre_during_fall_advances_until_landing(tmp_path):
    game = scene(tmp_path, start=(0, 80, 0), floor=0, inward=(1, 0), boxes=[[6, 0, -50, 100, 83, 50]])
    result, rows, trace = journey(tmp_path, game, (18, 0, 83), budget=200, god_mode=True)
    assert result.reason == "no route" and result.frames > 50
    assert rows[0]["mode"] == "air" and result.snapshot.link.mode == "ground"
    assert trace[0]["phase"] == "air"
    assert next(t for t in trace if "path" in t)["position"][1] == 0
    assert not any(r["mode"] == "climb" for r in rows)


@pytest.mark.parametrize("during_approach", [False, True])
def test_stationary_air_counts_as_ground_after_twenty_frames(tmp_path, during_approach):
    class Teleported(StateObserver):
        first = None

        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            link = snapshot.link
            if self.first is None:
                self.first = link.position
            if link.mode == "ground" and link.position[1] == 0 and (
                    not during_approach or self.first != link.position):
                snapshot.link = replace(link, mode="air")
            return snapshot

    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30], [7, 0, -2, 10, 18, 2]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38), observer=Teleported())
    assert result.success
    assert sum(s["frames"] for s in steps if s["mode"] == "air" and "stick l 0 0" in s["action"]) == 20
    assert trace[0]["frame"] == (0 if during_approach else 20)


def test_missed_mount_on_floor_scans_again_from_the_new_position(tmp_path):
    class BriefAttachment(StateObserver):
        reads = 0

        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            self.reads += 1
            if self.reads == 2:
                snapshot.link = replace(snapshot.link, mode="climb")
            return snapshot

    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30],
        [7, 0, -2, 10, 20, 2], [7, 0, 6, 10, 18, 10]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38), observer=BriefAttachment())
    assert result.success
    assert_only_ground_jumps(steps)
    pitches = [r for r in trace if "chain" in r]
    assert [r["pitch"]["end"][1] for r in pitches] == [20, 20, 38]
    footing, = [r for r in trace if r.get("outcome") == "new footing"]
    assert footing["position"] == pitches[1]["position"] != pitches[0]["position"]
    assert footing["position"][1] == 0 and pitches[1]["ledges"]
    assert not any(r.get("outcome") == "missed" for r in trace)


def test_wheel_exhaustion_drops_link_and_only_ground_refills(tmp_path):
    with scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[[1, 0, -50, 20, 60, 50]]) as game:
        game.step(0)
        game.stick("l", -1, 0, 4)
        game.step(4)
        before = game.pos()
        game.stick("l", 1, 1, 100)
        game.step(100)
        after = game.pos()
        assert math.hypot(after["y"] - before["y"], after["z"] - before["z"]) == pytest.approx(3.6)
        assert after["stamina"] == before["stamina"] - 125
        game.step(20)
        assert game.pos()["stamina"] == after["stamina"]
        game.stick("l", 0, 1, 700)
        game.step(700)
        assert game.pos()["stamina"] == 0
        game.step(10)
        assert game.pos()["y"] < 27 and game.pos()["stamina"] == 0
        game.step(50)
        assert game.pos()["y"] == 0 and game.pos()["stamina"] > 0


def test_visible_chain_beats_higher_dead_end():
    wall = Wall(None, 0, 0, 0, 1, 56, pitch_reach(1000))
    start = Landing(0, 0, 0)
    dead_end = Landing(9, 22, 0)
    chain = Landing(-12, 16, 0), Landing(-23, 35, 0), Landing(-23, 56, 0)
    wall.landings.update([dead_end, *chain])
    with patch.object(wall, "connected", return_value=True):
        assert wall.choose(start) == chain
        wall.failed[start, chain[0]] = "gap in wall face"
        assert wall.choose(start) == (dead_end,)


def test_aim_for_middle_of_large_patch_within_one_level():
    wall = Wall(None, 0, 0, 0, 1, 40, pitch_reach(1000))
    start = Landing(0, 0, 0)
    wall.landings.add(Landing(0, 20.4, 0, 1))
    wall.landings.update(Landing(s, 20, 0, 2) for s in (2, 3, 4))
    with patch.object(wall, "connected", return_value=True):
        assert wall.choose(start) == (Landing(3, 20, 0),)


def test_reach_includes_the_full_diagonal_and_stops_at_the_rim():
    reach = pitch_reach(1000)
    assert reach == pytest.approx(850 / 35)
    wall = Wall(None, 0, 0, 0, 1, 37, reach)
    start = Landing(0, 0, 0)
    side = math.sqrt(reach ** 2 - 18 ** 2)
    rest = Landing(side, 18, 0, 1)
    rim = Landing(side, 37, 0, 2)
    wall.landings.update([rest, rim, Landing(side + 0.01, 18, 0, 3), Landing(side - 6, 38, 0, 2)])
    with patch.object(wall, "connected", return_value=True):
        assert wall.choose(start) == (rest, rim)


def test_shallow_one_unit_patch_is_enough(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30], [9.15, 0, -0.8, 10, 18, 0.8]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38))
    assert result.success and result.snapshot.link.life == 12
    assert_only_ground_jumps(steps)
    jump, = [r for r in trace if r.get("outcome") == "ledge jump"]
    assert jump["lead_frames"] == 0 and jump["rock_distance"] <= 0.7
    landing = next(r["chain"][0] for r in trace if "chain" in r)
    assert landing["patch_size"] == 1
    assert landing["position"] == pytest.approx((9.575, 18, 0))


def test_no_route_explains_confirmed_but_disconnected_landings(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -40, 100, 4, 40], [10, 12, -40, 100, 38, 40],
        [7, 14, -2, 10, 19, 2], [6, 35, -40, 100, 38, 40]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38))
    assert result.reason == "no route" and not steps
    reasons = {(p["position"][1], p["reason"]) for r in trace for p in r.get("disconnected", [])}
    assert (19, "gap in wall face") in reasons and (38, "beyond pitch reach") in reasons


def test_other_approach_on_a_southward_climb(tmp_path):
    # The initial one-unit scan cannot see the only rest. The walking grid can.
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(0, 1), boxes=[
        [-50, 0, 10, 50, 38, 100], [-50, 35, 6, 50, 38, 100], [20, 0, 7, 26, 18, 10]])
    result, steps, trace = journey(tmp_path, game, (0, 18, 38))
    assert result.success and result.snapshot.link.life == 12
    assert next(r for r in steps if r["mode"] == "climb")["position"][0] >= 20
    assert [r["position"][1] for r in trace if r.get("outcome") == "landed"] == [18, 38]


def test_narrow_low_and_enclosed_patches_do_not_start_a_pitch(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -60, 100, 60, 60], [5, 55, -60, 100, 60, 60],
        [6, 0, -6.2, 10, 19, -5.8],  # too narrow even for the smaller patch
        [6, 0, 0, 10, 15, 5], [6, 16.5, 0, 10, 60, 5],  # low ceiling
        [11, 0, 6, 15, 17, 10]])  # inside
    result, steps, trace = journey(tmp_path, game, (20, 0, 60))
    assert result.reason == "no route" and not steps
    reasons = {p["reason"] for r in trace for p in r.get("ledges", []) if not p["confirmed"]}
    assert {"closed to outside", "no level footing", "insufficient headroom"} <= reasons


def test_stamina_shortfall_reverses_to_the_last_footing(tmp_path):
    class Slip(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            link = snapshot.link
            if link.mode == "climb" and link.position[1] >= 195:
                snapshot.link = replace(link, stamina=350)
            return snapshot

    result, rows, trace = journey(tmp_path, scene(tmp_path), observer=Slip())
    assert result.reason == "no route" and result.snapshot.link.position[1] == 190
    assert all(r["mode"] != "air" and r["stamina"] > 0 for r in rows)
    recovery, = [r for r in trace if r.get("outcome") == "low stamina"]
    assert recovery["recovery"][1] == 190
    assert any(cmd.startswith("stick l ") and float(cmd.split()[3]) < 0
               for r in rows if r["mode"] == "climb" for cmd in r["action"])


def test_no_second_stamina_reserve_while_already_climbing(tmp_path):
    class ExtraCost(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            link = snapshot.link
            if link.mode == "climb" and link.position[1] < 18:
                snapshot.link = replace(link, stamina=link.stamina - 300)
            return snapshot

    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30], [7, 0, -2, 10, 18, 2]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38), observer=ExtraCost())
    assert result.success and 0 < min(s["stamina"] for s in steps) < 100
    assert not any("recovery" in r for r in trace)


def test_forced_fall_does_not_retry_the_pitch(tmp_path):
    class KnockedOff(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if snapshot.link.mode == "climb" and snapshot.link.position[1] > 196:
                game.press("b", 1)
            return snapshot

    result, rows, trace = journey(tmp_path, scene(tmp_path), observer=KnockedOff())
    assert result.reason == "no route" and result.snapshot.link.mode == "ground"
    assert result.snapshot.link.position[1] == 190 and any(r["mode"] == "air" for r in rows)
    assert sum("chain" in r for r in trace) == 1
    assert sum(r.get("outcome") == "fell" for r in trace) == 1


def test_fall_from_short_wall_replans_away_from_contact(tmp_path):
    class KnockedOffOnce(StateObserver):
        fell = False

        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if not self.fell and snapshot.link.mode == "climb" and snapshot.link.position[1] > 6:
                game.press("b", 1)
                self.fell = True
            return snapshot

    # The shelf ends just shy of the rock. Losing contact lands Link
    # on the lower floor, one unit below where he first grabbed it.
    game = scene(tmp_path, start=(0, 1, 0), floor=0, inward=(1, 0), boxes=[
        [-10, 0, -50, 5.84, 1, 50], [6, 0, -50, 100, 20, 50]])
    result, rows, trace = journey(tmp_path, game, (16, 0, 20), observer=KnockedOffOnce())
    assert result.success
    fall, = [r for r in trace if r.get("outcome") == "fell"]
    assert fall["last_standing"][1] == 1 and fall["position"][1] == 0
    first, second = [b["position"][2] for a, b in zip(rows, rows[1:])
                     if a["mode"] == "ground" and b["mode"] == "climb" and b["position"][0] > 5]
    assert abs(first - second) > 5


def test_diagonal_rest_beyond_the_grid_on_an_eastward_climb(tmp_path):
    # The only rest is more than 16 units to the right. Its lip is deliberately
    # just beyond the precision used on the wire.
    game = scene(tmp_path, start=(8, 15, 0), floor=0, inward=(1, 0), boxes=[
        [10.4, 0, -60, 100, 48, 60], [6, 46, -60, 100, 48, 60],
        [7, 0, -2, 13, 15, 2], [8.10000000001, 0, 17, 13, 27, 21]])
    result, steps, trace = journey(tmp_path, game, (20, 0, 48))
    assert result.success and min(r["stamina"] for r in steps) > 0
    ledge, top = [r["position"] for r in trace if r.get("outcome") == "landed"]
    assert ledge[1] == 27 and ledge[2] > 17 and top[1] == 48


def exposed_shelf(tmp_path, *, start=(8.5, 40, 4), lip_offset=0.15, **options):
    # The upper rest has a 60-unit drop to the left, right and behind.
    return scene(tmp_path, start=start, floor=0, inward=(1, 0), lip_offset=lip_offset, boxes=[
        [10, 0, -30, 80, 80, 30], [6, 76, -30, 80, 80, 30],
        [7, 55, -1.45, 13, 60, 1.45], [7, 30, 3, 13, 40, 6]], **options)


@pytest.mark.parametrize("budget", [4000, 300])
def test_walk_in_from_lip_to_confirmed_patch_before_rest_or_next_pitch(tmp_path, budget):
    trace = []
    with exposed_shelf(tmp_path) as game, Recorder(tmp_path, {}) as log:
        game.data("set god_mode false")
        for _ in range(4):
            skill = GoTo(18, 0, 80)
            skill.trace = trace.append
            result = run(game, skill, budget_frames=budget, recorder=log)
            assert result.snapshot.link.mode == "ground" and result.snapshot.link.life == 12
            if result.success:
                break
            assert result.reason == "budget"
            if result.info["rest"][1] == 60:
                assert math.dist(result.info["rest"], (8.5, 60, 0)) <= 1
    assert result.success
    landed = next(r for r in trace if r.get("outcome") == "landed")
    assert landed["position"][0] == pytest.approx(7.15)
    next_pitch = next(r for r in trace if "chain" in r and r["position"][1] == 60)
    assert math.dist(next_pitch["position"], (8.5, 60, 0)) <= 1
    assert_only_ground_jumps(load_run(log.run_dir)["steps"])


@pytest.mark.parametrize("offset", [0.6, 1.35])
def test_old_patch_radius_never_substitutes_for_moving_to_rest(tmp_path, offset):
    trace = []
    skill = GoTo(18, 0, 80)
    skill.trace = trace.append
    with exposed_shelf(tmp_path, lip_offset=1.5 - offset) as game:
        result = run(game, skill, budget_frames=300)
        landed = next(r for r in trace if r.get("outcome") == "landed")
        assert math.dist(landed["position"], (8.5, 60, 0)) == pytest.approx(offset, abs=0.002)
        assert result.reason == "budget" and result.frames > landed["frame"]
        assert math.dist(result.info["rest"], landed["pitch"]["end"]) <= 0.25
        assert result.info["next_pitch"]["start"] == pytest.approx(result.info["rest"])
        assert result.info["next_pitch"]["end"][1] == 80
        assert run(game, GoTo(18, 0, 80), budget_frames=1200).success


def test_unsupported_lip_with_no_safe_step_reports_missing_floor(tmp_path):
    class HeelsOverEdge(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            link = snapshot.link
            if link.mode == "ground" and link.position[1] == 60:
                # Even the first half-unit probe towards the patch misses.
                snapshot.link = replace(link, position=(6.5, 60, 1.1))
            return snapshot

    with exposed_shelf(tmp_path) as game:
        result = run(game, GoTo(18, 0, 80), budget_frames=300, observer=HeelsOverEdge())
    assert result.reason == "no route"
    assert result.info["why"] == "not on confirmed floor and cannot reach it safely"


def test_attach_rejects_unsafe_heading_and_tries_rock_beside_link(tmp_path):
    game = exposed_shelf(tmp_path, start=(9.2, 60, 1.1))
    with game:
        game.step(0)
        wall = Wall(game, 6, 0, 1, 0, 80, pitch_reach(1000))
        assert not wall.supported((9.2, 60, 1.1), 0, 1, 60)  # Both probes over the drop.
        assert not wall.supported((9.2, 60, 0.7), 0, 1, 60)  # Only the far probe misses.
        assert wall.supported((9.2, 60, 1.1), 1, 0, 60)
        # Present the unsafe direction first. No stick input may point over the edge.
        with patch.object(Wall, "grip", return_value=[(0, 1), (1, 0)]):
            result = run(game, GoTo(18, 0, 80), budget_frames=300)
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.position[1] == 80


def test_fatal_fall_while_walking_to_attach_reports_last_footing(tmp_path):
    start = (8.5, 60, 1.35)
    trace = []
    skill = GoTo(18, 0, 80)
    skill.trace = trace.append

    # An external shove after the walking guard has checked the intended step.
    with exposed_shelf(tmp_path, start=start, shoves=[[8, 9, 1, 0, 0.25]]) as game:
        game.data("set god_mode false")
        result = run(game, skill, budget_frames=300)
    assert result.reason == "died"
    fall, = [r for r in trace if r.get("outcome") == "fell"]
    assert fall["last_standing"] == pytest.approx(start)
    assert not any(r.get("outcome") == "low stamina" for r in trace)


@pytest.mark.parametrize("cover,reason", [
    ([6, 19.3, -4, 7, 19.7, 4], "head blocked from outside"),
    ([8, 20.6, -4, 10, 25, 4], "floor probe not in open air"),
    ([7, 16, -4, 10, 18.75, 4], "floor hidden from open air"),
])
def test_waist_high_opening_does_not_prove_a_ledge(tmp_path, cover, reason):
    with scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
            [10, 0, -20, 80, 50, 20], [7, 0, -4, 10, 18, 4], cover]) as game:
        game.step(0)
        # All three pass the former waist, low vertical and centre headroom checks.
        waist, down, up = game.rays([((0, 18.8, 0), (8.5, 18.8, 0)),
                                     ((8.5, 18.7, 0), (8.5, 17.3, 0)),
                                     ((8.5, 18.02, 0), (8.5, 20, 0))])
        assert waist is None and down == pytest.approx(0.5) and up is None
        wall = Wall(game, 0, 0, 1, 0, 50, pitch_reach(1000))
        (candidate, rejection), = wall._check({(0, 18): 8})
        assert candidate.y == 18 and rejection == reason


@pytest.mark.parametrize("enemy_x,life", [(0, 12), (7, 12), (0, 0)])
def test_living_enemy_blocks_start_and_interrupts_approach(tmp_path, enemy_x, life):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 80, 38, 30], [6, 35, -30, 80, 38, 30], [7, 0, -2, 13, 18, 2]],
        actors=[("Enemy_Bokoblin_Junior", enemy_x, 0, 19.5, life)])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38))
    if life:
        assert result.reason == "no route" and result.info["why"] == "enemy nearby"
        assert (result.frames > 0) == bool(enemy_x)
        assert all(s["mode"] == "ground" for s in steps)
        assert not any(r.get("outcome") == "landed" for r in trace)
    else:
        assert result.success


def test_traverse_on_wall_instead_of_approaching_patrol_below_ledge(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -40, 80, 38, 40], [6, 35, -40, 80, 38, 40], [7, 0, 9, 13, 18, 12]],
        actors=[("Enemy_Bokoblin_Junior", 7, 0, 29, 12)])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38), budget=300)
    choice = next(r for r in trace if r.get("outcome") == "avoid enemy at wall")
    assert choice["clearance"] > 25 and choice["original_clearance"] <= 20
    assert next(r for r in steps if r["mode"] == "climb")["position"][2] == pytest.approx(0)
    assert result.info["rest"][1] == 18 and result.info["rest"][2] >= 9


def test_enemy_arriving_during_a_grab_stops_the_attempt(tmp_path):
    class Patrol(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if not kwargs.get("reset"):
                snapshot.things = (Thing("enemy", "Enemy_Bokoblin_Junior", 1, (0, 0, 20), 20, 3),)
            return snapshot

    # Begin at the measured rest, already within reach of the wall.
    game = scene(tmp_path, start=(9, 60, 0), floor=0, inward=(1, 0), boxes=[
        [10, 0, -30, 80, 80, 30], [6, 76, -30, 80, 80, 30], [8, 55, -2, 10, 60, 2]])
    with patch.object(walk, "steer_toward") as steer:
        result, steps, trace = journey(tmp_path, game, (18, 0, 80), observer=Patrol())
    assert result.reason == "no route" and result.info["why"] == "enemy nearby"
    assert result.frames == 1 and steer.call_count == 1 and steps[0]["mode"] == "ground"
    assert [r.get("outcome") for r in trace[-2:]] == ["pushing into rock", "enemy nearby"]


def test_steady_push_against_solid_rock_above_a_guarded_shelf(tmp_path):
    start = (9.7, 60, 0)
    game = scene(tmp_path, start=start, floor=0, inward=(1, 0), attach_frames=12, boxes=[
        [10, 0, -30, 80, 80, 30], [6, 76, -30, 80, 80, 30], [7, 55, -2, 10, 60, 2]])
    with game, Recorder(tmp_path, {}) as log:
        game.step(0)
        wall = Wall(game, 6, 0, 1, 0, 80, pitch_reach(1000))
        # Both vertical probes start inside the solid wall and miss the shelf.
        assert game.rays([((x, 61, 0), (x, 59, 0)) for x in (10.2, 10.7)]) == [None, None]
        assert wall.supported(start, 1, 0, 60)
        assert not wall.supported((9.7, 60, 1.8), 0, 1, 60)
        # A small change in which facet is nearest must not interrupt a grab.
        normal, diagonal = (1, 0), (math.sqrt(0.75), 0.5)
        def facets(here):
            return [normal, diagonal] if game.step_status()["game_frame"] % 2 else [diagonal, normal]
        with patch.object(Wall, "grip", side_effect=facets):
            result = run(game, GoTo(18, 0, 80), budget_frames=300, recorder=log)
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.position[1] == 80
    rows = load_run(log.run_dir)["steps"]
    first = next(i for i, row in enumerate(rows) if row["mode"] == "climb")
    assert first == 3 and all(r["position"][0] == pytest.approx(9.85) for r in rows[:first+1])
    assert [i for i, row in enumerate(rows) if "press x 1" in row["action"]] == [0]
    assert_only_ground_jumps(rows)


@pytest.mark.parametrize("gain", [0.6, 0, -0.5])
def test_air_over_a_step_is_not_a_failed_wall(tmp_path, gain):
    class StepUp(StateObserver):
        # A brief hop, three climbing holds, then two airborne holds as
        # Link crosses the lip. Decide from the ground height, not the peak.
        modes = iter([("air", -0.1), ("climb", 0), ("climb", 0.4), ("climb", 1),
                      ("air", 1.3), ("air", 1)])

        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            x, y, z = snapshot.link.position
            if x >= 3 and (step := next(self.modes, None)):
                mode, rise = step
                snapshot.link = replace(snapshot.link, mode=mode, position=(x, y - gain + rise, z))
            return snapshot

    with scene(tmp_path, start=(0, 0, 0), floor=0, boxes=[]) as game:
        trace = []
        skill = GoTo(25, 0)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=400, observer=StepUp())
        assert result.success and not game.journey.failed_walls
        assert not any(row.get("outcome") == "fell" for row in trace)


def test_run_13_settles_then_moves_from_low_rim_to_the_planned_landing(tmp_path):
    # The exposed nose at 229.90 rises 0.37 to the scanned shelf. Approximate
    # the slope by steps shallow enough to walk without another grab.
    boxes = [[-980, 207.4, 2280, -919.9, 250, 2350], [-980, 246, 2280, -914, 250, 2350],
             [-920, 207.4, 2316, -916.7, 229.90, 2321]]
    boxes.extend([-920, 207.4, 2316, -917.25 - 0.25 * i, 229.90 + 0.0925 * (i + 1), 2321]
                 for i in range(4))
    game = scene(tmp_path, start=(-910, 207.4, 2318.4), floor=207.4, boxes=boxes, lip_offset=0.15)
    with patch.object(game, "ray_batch", side_effect=AssertionError("unexpected floor survey")), \
            patch.object(Wall, "supported", autospec=True, side_effect=Wall.supported) as guard:
        result, steps, trace = journey(tmp_path, game, (-925, 2318.4, 250), budget=300)
    landed = next(t for t in trace if t.get("outcome") == "landed")
    planned = landed["pitch"]["end"]
    assert planned == pytest.approx((-918.3, 230.27, 2318.4))
    assert landed["position"] == pytest.approx((-916.85, 229.90, 2318.4))
    i = next(i for i, s in enumerate(steps) if s["position"][1] == 229.90)
    assert steps[i + 1]["frames"] == 1 and "stick l 0 0" in steps[i + 1]["action"]
    assert steps[i + 2]["position"][0] < steps[i]["position"][0]
    assert guard.call_count == len(steps) - i - 2
    assert all(call.args[-1] == planned[1] for call in guard.call_args_list)
    assert all(s["mode"] == "ground" and s["life"] == 12 for s in steps[i:])
    assert result.reason == "budget" and result.info["rest"][1] == planned[1]
    assert math.dist(result.info["rest"], planned) <= 0.25
    assert result.info["next_pitch"]["start"] == result.info["rest"]


def resume_top_out(game, start, landing, goal=(-925, 2304, 273.3), *, patch_size=3, inward=(-1, 0)):
    """The measured floors start at ground contact. Seed the incoming pitch only."""
    game.data("set god_mode false")
    game.step(0)
    skill = GoTo(*goal)
    route = Route(game, *goal[:2], goal_y=goal[2])
    climber = Journey.resume(route, None, start)
    wall = Wall(game, start[0], start[2], *inward, goal[2], pitch_reach(1000))
    climber._begin(wall)
    source = wall.local((start[0], start[1] - 12, start[2]))
    target = replace(wall.local(landing), patch_size=patch_size)
    climber._pitch(Context(game, 1, StateObserver(), None, skill), source, target)
    climber.attached = True
    game.journey.pause(start)
    return skill


def measured(tmp_path, number, start, *, diagonal=False, **options):
    # The recorded rays give the walking floor. The back wall and rim
    # complete this small section of the scene for the next grip.
    floors = json.loads((Path(__file__).parent / "fixtures" / "ledge-floors.json").read_text())
    wall = ([-980, 190, 2290, -931.08, 273.3, 2320, 0, 1, 0] if diagonal else
            [-990, 190, 2250, -918.25, 273.3, 2360])
    return scene(tmp_path, start=start, ledge_floor=floors[f"ledge {number}"], boxes=[
        wall, [-990, 268, 2250, -913.4, 273.3, 2360]], **options)


def test_run_153_retries_away_from_the_tip_of_the_measured_ledge(tmp_path):
    start = (-915.74, 258.20, 2304.35)
    # The first approach ends in a half-unit strip with no hold.
    # The southeast alternative would put the feet closer to the lip.
    game = measured(tmp_path, 4, start, diagonal=True, attach_frames=1000,
                    bad_grips=[[258.2, -2304.95, -2304.45, "miss"]])
    result, steps, trace = journey(tmp_path, game)
    assert result.success and result.snapshot.link.life == 12
    first, second = [r for r in trace if r.get("outcome") == "ledge jump"]
    assert first["spot"] == pytest.approx(start)
    assert 0.4 <= math.dist(first["spot"], second["spot"]) <= 0.6
    assert second["spot"][0] < start[0] and second["spot"][2] < start[2]
    assert [r["result"] for r in trace if "result" in r and "spot" in r] == ["landed again", "held"]
    assert_only_ground_jumps(steps)


def test_diagonal_grip_and_new_rim_before_retreating_from_the_fourth_ledge(tmp_path):
    start = (-915.92, 258.07, 2303.15)
    goal = (-925, 2312, 274.2)
    # x = -917 + 0.8 * (z - 2303.15) at the contact. The initial scan
    # from the foot found a shoulder at 266.4 and a west-facing normal.
    boxes = [[-980, 190, 2290, -917 - 0.8 * 13.15, 273.3, 2320, 0, 0.8, 0],
             [-980, 268, 2290, -913.4, 273.3, 2320], [-922, 240, 2301, -914.5, 258.07, 2306]]
    trace = []
    with scene(tmp_path, start=start, boxes=boxes) as game, Recorder(tmp_path, {}) as log:
        skill = resume_top_out(game, start, start, goal)
        skill.trace = trace.append
        game.journey.climber.wall.top = 266.436
        result = run(game, skill, budget_frames=300, recorder=log)
    normal = (-1 / math.hypot(1, 0.8), 0.8 / math.hypot(1, 0.8))
    scan = next(t for t in trace if t.get("outcome") == "measured local face")
    assert scan["inward"] == pytest.approx(normal, abs=0.01) and scan["top"] == 273.3
    push = next(t for t in trace if t.get("outcome") == "pushing into rock")
    assert push["direction"] == pytest.approx(normal, abs=0.01)
    assert result.snapshot.link.position[1] == 273.3 and result.snapshot.link.life == 12
    assert_only_ground_jumps(load_run(log.run_dir)["steps"])


def test_run_58_jump_from_rest_over_low_rock_at_diagonal_face(tmp_path):
    start = (-915.54, 258.18, 2304.52)
    # Chest hit at 0.72 on the diagonal. A low stone stops the feet
    # before they reach it. The shelf ends one unit to the east.
    boxes = [[-980, 190, 2290, -931.08, 273.3, 2320, 0, 1, 0],
             [-980, 268, 2290, -913.4, 273.3, 2320], [-922, 240, 2301, -914.5, 258.18, 2306],
             [-918, 258.18, 2303, -915.8, 258.65, 2306]]
    game = scene(tmp_path, start=start, boxes=boxes, attach_frames=1000)
    # Drag along the stone. The measured jump at this bearing moved
    # about 0.6 units on the ground before Link caught the wall.
    game.config.extra_env["BOTW_FAKE_STEP_SPEED_SCALE"] = "0.36"
    with game, Recorder(tmp_path, {}) as log:
        skill = resume_top_out(game, start, start)
        trace = []
        skill.trace = trace.append
        # One neutral hold, one step into reach, then cut at takeoff.
        result = run(game, skill, budget_frames=3, recorder=log)
        assert result.reason == "budget" and result.info["rest"][1] == 273.3
        assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"
    rows = load_run(log.run_dir)["steps"]
    assert_only_ground_jumps(rows)
    assert "stick l 0 0" in rows[0]["action"]
    assert [i for i, r in enumerate(rows) if "press x 1" in r["action"]] == [2]
    assert 5 <= next(i for i, r in enumerate(rows) if r["mode"] == "climb") <= 9
    push, = [r for r in trace if r.get("outcome") == "pushing into rock"]
    assert push["direction"] == pytest.approx((-math.sqrt(0.5), math.sqrt(0.5)), abs=0.01)
    assert not any(r.get("outcome") in ("could not attach", "fell") for r in trace)


def test_descent_cannot_walk_out_onto_a_sloping_lip(tmp_path):
    start = (-9, 60, 0)
    boxes = [[-30, 0, -10, -4, 48, 10], [-30, 0, -10, -6, 59.65, 10],
             [-30, 0, -10, -8.7, 60, 10], [-30, 0, -10, -10, 100, 10]]
    with scene(tmp_path, start=start, floor=0, boxes=boxes) as game:
        skill = resume_top_out(game, start, start, (-16, 0, 100))
        climber = game.journey.climber
        climber.source = climber.wall.local((-5, 48, 0))
        assert climber.wall.supported(start, 1, 0, 60)
        trace = []
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.reason == "no route" and result.frames == 1
        assert any(t.get("outcome") == "unsafe descent" for t in trace)
        assert result.snapshot.link.position == start and result.snapshot.link.life == 12


def test_passed_landing_rests_on_the_measured_floor_without_turning_back(tmp_path):
    tip = (-915.24, 258.24, 2305.24)
    planned = (-915.78, 258.178, 2304.15)
    past = (-915.58, 2303.48)
    game = measured(tmp_path, 4, tip)
    # Reproduce the carry in run 19 with the two measured positions on
    # successive holds. The floor under the second position is real data.
    game.config.extra_env["BOTW_FAKE_STEP_SPEED_SCALE"] = str(math.dist(tip[::2], past) * 1.5 * game.config.step / 8.46)
    steer = walk.steer_toward

    def carry(game, x, z, *, frames, strength):
        steer(game, *past, frames=frames)

    with game, patch.object(walk, "steer_toward", side_effect=carry) as motion:
        skill = resume_top_out(game, tip, planned, patch_size=2)
        result = run(game, skill, budget_frames=1)
        assert result.reason == "budget" and result.frames == 2 and motion.call_count == 1
        assert result.info["rest"] == pytest.approx((-915.58, 258.063, 2303.48), abs=0.001)
        assert result.info["next_pitch"]["start"] == result.info["rest"]
        assert result.info["next_pitch"]["end"][1] == 273.3


@pytest.mark.parametrize("distance,patch_size,level,rest", [
    (0.70, 1, 258.18, True), (1.2, 3, 258.18, True),
    (1.2, 2, 258.18, False), (0.70, 2, 258.42, False),
])
def test_stalled_centring_requires_patch_radius_and_floor_height(tmp_path, distance, patch_size, level, rest):
    start = (-915.58, 258.063, 2303.48)
    game = measured(tmp_path, 4, start)
    game.config.extra_env["BOTW_FAKE_STEP_SPEED_SCALE"] = "0"
    with game:
        skill = resume_top_out(game, start, (start[0] - distance, level, start[2]), patch_size=patch_size)
        result = run(game, skill, budget_frames=1)
        assert result.frames == 31 and result.snapshot.link.life == 12
        if rest:
            assert result.reason == "budget" and result.info["rest"] == pytest.approx(start, abs=0.001)
            assert result.info["next_pitch"]["start"] == result.info["rest"]
        else:
            assert result.reason == "no route" and result.info["why"] == "no progress toward ledge centre"


def test_walk_to_centre_slows_through_the_last_unit(tmp_path):
    tip = (-915.25, 258.24, 2305.24)
    planned = (-916.05, 258.158, 2303.556)
    with measured(tmp_path, 4, tip) as game, patch.object(walk, "steer_toward", wraps=walk.steer_toward) as steer:
        result = run(game, resume_top_out(game, tip, planned), budget_frames=1)
        strengths = [c.kwargs["strength"] for c in steer.call_args_list]
        assert strengths == sorted(strengths, reverse=True)
        assert strengths[0] == 0.8 and strengths[-1] < 0.25 and len(set(strengths)) >= 5
        assert math.dist(result.info["rest"][::2], planned[::2]) <= 0.12


@pytest.mark.parametrize("tip", [
    (-915.25, 258.24, 2305.24), (-915.12, 258.26, 2305.44),
    (-915.43, 258.19, 2304.82), (-915.72, 258.25, 2304.94),
])
def test_measured_lip_moves_to_the_planned_landing_before_grabbing(tmp_path, tip):
    planned = (-916.05, 258.158, 2303.556)
    trace = []
    with measured(tmp_path, 4, tip) as game, Recorder(tmp_path, {}) as log:
        skill = resume_top_out(game, tip, planned)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=1, recorder=log)
        assert result.reason == "budget" and math.dist(result.info["rest"], planned) <= 0.25
        assert result.info["next_pitch"]["end"][1] == 273.3
        assert run(game, skill, budget_frames=900, recorder=log).success
    landed, rest = [r for r in trace if r.get("outcome") != "slowed at drop"][:2]
    assert landed["outcome"] == "landed" and landed["frame"] == 0
    assert rest["outcome"] == "at rest" and rest["position"] == result.info["rest"]
    push = next(r for r in trace if r.get("outcome") == "pushing into rock")
    assert push["position"][2] < 2305
    rows = load_run(log.run_dir)["steps"]
    assert "stick l 0 0" in rows[0]["action"] and rows[0]["position"] == pytest.approx(tip)
    assert math.dist(rows[1]["position"], planned) < math.dist(tip, planned)
    assert_only_ground_jumps(rows)
    assert all(row["life"] == 12 for row in rows)


@pytest.mark.parametrize("speed,frames,reason", [
    (0.12, None, None),  # still closing on the target after the old 40-step limit
    (0, 30, "no progress toward ledge centre"),
    (0.01, 240, "could not reach ledge centre in 240 frames"),
])
def test_measured_ledge_three_centring_progress_and_limits(tmp_path, speed, frames, reason):
    tip = (-915.53, 248.18, 2312.32)
    planned = (-916.44, 248.101, 2310.78)
    game = measured(tmp_path, 3, tip)
    game.config.extra_env["BOTW_FAKE_STEP_SPEED_SCALE"] = str(speed)
    with game:
        skill = resume_top_out(game, tip, planned)
        trace = []
        skill.trace = trace.append
        result = run(game, skill, budget_frames=1)
    assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"
    if reason:
        assert result.frames == frames + 1 and result.reason == "no route"
        assert result.info["why"] == reason and result.info["landing"] == pytest.approx(planned)
        assert trace[-1]["outcome"] == "could not reach centre"
    else:
        assert result.reason == "budget" and 40 < result.frames <= 240
        assert math.dist(result.info["rest"], planned) <= 0.25
        rest = next(r for r in trace if r.get("outcome") == "at rest")
        assert rest["center_frames"] == result.frames - 1


def test_disconnected_rest_stays_still(tmp_path):
    start = (7.5, 60, 0)
    game = scene(tmp_path, start=start, floor=0, inward=(1, 0), boxes=[
        [11, 0, -30, 80, 80, 30], [6, 76, -30, 80, 80, 30],
        [7, 55, -1, 7.75, 60, 1], [8.5, 55, -2, 11, 60, 2]])
    with game:
        skill = resume_top_out(game, start, (9.5, 60, 0), goal=(18, 0, 80))
        result = run(game, skill, budget_frames=300)
    assert result.reason == "no route" and result.info["why"] == "no safe step to ledge centre"
    assert result.frames == 1 and result.snapshot.link.position == start


def test_mantle_carry_on_a_two_unit_shelf_settles_before_centring(tmp_path):
    class LateFacing(StateObserver):
        # Suppress the first stationary facing reading after the drift.
        missed = False

        def read(self, game, **kwargs):
            view = super().read(game, **kwargs)
            if not self.missed and view.link.position[1] == 22 and not any(view.link.velocity):
                self.missed = True
                view.link = replace(view.link, facing_b=None)
            return view

    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), mantle_carry=(0, 0.45), attach_frames=1000, boxes=[
        [8, 0, -30, 80, 42, 30], [5, 39, -30, 80, 42, 30], [6, 0, -1, 8, 22, 1]])
    observer = LateFacing()
    result, steps, trace = journey(tmp_path, game, (18, 0, 42), observer=observer)
    assert result.success, result.info
    assert observer.missed
    assert all(s["life"] == 12 for s in steps)
    assert [t["position"][1] for t in trace if t.get("outcome") == "landed"] == [22, 42]
    i = next(i for i, s in enumerate(steps) if s["mode"] == "ground" and s["position"][1] == 22)
    coast = steps[i + 1:i + 9]
    assert all("stick l 0 0" in s["action"] and s["mode"] == "ground" for s in coast)
    assert coast[-1]["position"][2] - steps[i]["position"][2] == pytest.approx(0.45)
    assert coast[-1]["position"] == coast[-2]["position"] == coast[-3]["position"]
    assert any("press x 1" in s["action"] for s in steps[i + 9:])
    assert not any(t.get("outcome") == "fell" for t in trace)


@pytest.mark.parametrize("x,within_reach", [(8.25, True), (7.35, False)])
def test_brake_during_centring_rechecks_the_stopped_position(tmp_path, x, within_reach):
    start = (x, 60, 0)
    # A sideways shove on the first step after settling sends him towards
    # the exposed side. The same shelf has rock straight ahead.
    with exposed_shelf(tmp_path, start=start, shoves=[[x - 0.05, x + 0.05, 1, 0, 0.85]],
                       attach_frames=1000) as game, Recorder(tmp_path, {}) as log:
        skill = resume_top_out(game, start, (9.2, 60, 0), (18, 0, 80), inward=(1, 0))
        trace = []
        skill.trace = trace.append
        result = run(game, skill, budget_frames=1200, recorder=log)
    assert result.success and result.info["brakes"] == 1, result.info
    brake, = [t for t in trace if t.get("outcome") == "braked at drop"]
    push, = [t for t in trace if t.get("outcome") == "pushing into rock"]
    if within_reach:
        grip, = [t for t in trace if t.get("outcome") == "grip after brake"]
        assert brake["position"] == grip["position"] == push["pitch"]["start"] == pytest.approx((x, 60, 0.85))
        assert brake["frame"] < grip["frame"]
    else:
        assert not any(t.get("outcome") == "grip after brake" for t in trace)
        assert math.dist(push["pitch"]["start"], (9.2, 60, 0)) <= 0.25
    assert all(s["life"] == 12 for s in load_run(log.run_dir)["steps"])


@pytest.mark.parametrize("tip,planned", [
    ((-915.256, 258.240, 2305.246), (-915.922, 258.188, 2304.003)),  # run 73
    ((-915.117, 258.173, 2305.013), (-915.967, 258.159, 2303.693)),  # run 75
])
def test_eastward_drift_on_measured_fourth_ledge_recovers_across_calls(tmp_path, tip, planned):
    # Approximate the drift even *after* the neutral hold, so the guard
    # has to recover. The rock above the measured floor runs diagonally.
    with measured(tmp_path, 4, tip, diagonal=True, attach_frames=1000,
                  shoves=[[-915.4, -914.75, 4, 0.079, -0.097]]) as game:
        skill = resume_top_out(game, tip, planned, patch_size=2)
        trace = []
        skill.trace = trace.append
        first = run(game, skill, budget_frames=300)
        assert first.reason == "budget" and first.info["rest"][1] == 273.3
        assert 0 < first.info["brakes"] < 5
        assert any(t.get("outcome") == "ledge jump" for t in trace)
        assert not any(t.get("outcome") == "fell" for t in trace)
        last = run(game, GoTo(-925, 2304, 273.3), budget_frames=300)
        assert last.success and last.info["brakes"] == 0 and last.snapshot.link.life == 12


def test_rubble_below_the_nominal_mount_uses_the_current_footing(tmp_path):
    # A narrow stone at the foot leaves the nominal point 0.4 out from
    # the face almost a unit below Link. The wall is already within reach.
    start = (8.85, 0.95, 0)
    game = scene(tmp_path, start=start, floor=0, inward=(1, 0), attach_frames=1000, boxes=[
        [12, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30],
        [9, 0, -1.5, 12, 18, 1.5], [8.75, 0, -1.4, 9, 0.95, 1.4]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38), budget=300)
    assert result.reason == "budget" and result.info["rest"][1] == 18, result.info
    grip, = [t for t in trace if t.get("outcome") == "base grip from current footing"]
    assert grip["rock_distance"] == pytest.approx(0.15)
    jump, = [t for t in trace if t.get("outcome") == "base jump"]
    assert jump["takeoff"] == pytest.approx(start)
    assert [i for i, s in enumerate(steps) if "press x 1" in s["action"]] == [60]
    assert result.info["brakes"] == 0 and all(s["life"] == 12 for s in steps)


def test_step_on_rubble_does_not_blacklist_the_only_ledge(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [12, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30],
        [9, 0, -1.5, 12, 18, 1.5], [6, 0, -4, 9, 3.3, 4]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38))
    assert result.success and all(s["life"] == 12 for s in steps)
    assert [r["pitch"]["end"][1] for r in trace if "chain" in r] == [18, 18, 38]
    assert next(r["position"][1] for r in trace if r.get("outcome") == "new footing") == 3.3
    assert not any(r.get("outcome") == "missed" for r in trace)


def unseen_tree(tmp_path, x=6):
    return scene(tmp_path, start=(0, 0, 0), floor=0, boxes=[], unlisted_trees=True,
                 actors=[("Obj_TreeConiferous_A_03", x, 0, 0)])


def test_unlisted_pine_between_grid_cells_is_avoided_across_calls(tmp_path):
    with unseen_tree(tmp_path) as game, Recorder(tmp_path, {}) as log:
        game.step(0)
        assert game.nearby(10)["actors"] == []
        segment = ((6, 10, 0), (6, 0, 0))
        assert game.rays([segment]) == [1]
        assert game.rays([segment], objects=True) == pytest.approx([0.04])
        first = run(game, GoTo(16, 0), budget_frames=4, recorder=log)
        assert first.reason == "budget"
        memory = game.journey.walking
        assert memory.objects
        result = run(game, GoTo(16, 0), budget_frames=300, recorder=log)
        assert result.success and game.journey.walking is memory
    steps = load_run(log.run_dir)["steps"]
    assert all(s["mode"] == "ground" for s in steps)
    assert min(math.dist(s["position"][::2], (6, 0)) for s in steps) >= 1.2


def test_second_object_on_the_detour_gets_its_own_replan(tmp_path):
    # The ordinary detour now takes the clear diagonal to (2.5, -2.5).
    actors = [("Obj_TreeConiferous_A_03", x, 0, z) for x, z in [(4, 0), (2, -2)]]
    game = scene(tmp_path, start=(0, 0, 0), floor=0, boxes=[], actors=actors, unlisted_trees=True)
    result, steps, trace = journey(tmp_path, game, (16, 0, 0), budget=300)
    assert result.success
    detours = [t for t in trace if t.get("outcome") == "object detour"]
    assert len(detours) >= 2 and detours[0]["frame"] == detours[1]["frame"] == 0
    assert detours[0]["object"]["position"] != detours[1]["object"]["position"]
    assert all(s["mode"] == "ground" for s in steps)


def test_unavoidable_pine_reports_which_object_stopped_the_walk(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=-80, boxes=[[-20, -80, -1, 20, 0, 1]],
                 actors=[("Obj_TreeConiferous_A_03", 2.5, 0, 0)], unlisted_trees=True)
    result, steps, trace = journey(tmp_path, game, (16, 0, 0), budget=300)
    assert not steps and result.reason == "no route" and result.info["why"] == "object blocking the path"
    obj = result.info["object"]
    assert obj == next(t["object"] for t in trace if t.get("outcome") == "object detour")
    assert obj["position"] == pytest.approx((2.5, 0, 0), abs=0.15)
    assert obj["size"] == pytest.approx(dict(width=0.5, depth=0.5, height=9.6), abs=0.15)
    assert "chest" in obj["detected_by"] and "down" in obj["detected_by"]


def test_unexpected_grip_releases_immediately_and_replans_from_memory(tmp_path):
    with unseen_tree(tmp_path, x=3) as game, Recorder(tmp_path, {}) as log:
        # The walking sweep misses the pine. The ray at the grip can still see it.
        rays = game.rays
        def blind_sweep(segments, *, objects=False):
            return rays(segments, objects=objects and len(segments) == 1)

        with patch.object(game, "rays", side_effect=blind_sweep):
            first = run(game, GoTo(7, 0, arrival=1), budget_frames=8, recorder=log)
            assert first.reason == "budget" and first.snapshot.link.mode == "ground"
            assert game.journey.walking.last_grab is not None
            result = run(game, GoTo(7, 0, arrival=1), budget_frames=300, recorder=log)
            assert result.success
    rows = load_run(log.run_dir)["steps"]
    grip, = [i for i, s in enumerate(rows) if s["mode"] == "climb"]
    assert "press b 3" in rows[grip + 1]["action"]
    assert rows[grip + 2]["position"][0] < rows[grip]["position"][0]
    assert first.frames < 25


def test_grip_needs_clear_plain_ray_for_the_whole_unit(tmp_path):
    # Link faces a pine. The object ray reaches the bark before the
    # plain ray reaches the rock, but both are within a unit.
    with scene(tmp_path, start=(0, 0, 0), floor=0, boxes=[[0.95, 0, -1, 5, 10, 1]],
               actors=[("Obj_TreeConiferous_A_03", 1, 0, 0)]) as game:
        game.step(0)
        link = replace(StateObserver().read(game).link, mode="climb", facing_b=(1, 0))
        memory = WalkingMemory()
        assert not memory.gripping_object(game, link)
        assert memory.gripping_object(game, replace(link, position=(-0.2, 0, 0)))
        assert not memory.gripping_object(game, replace(link, position=(-0.5, 0, 0)))
        assert not memory.gripping_object(game, replace(link, position=(-0.2, 0, 0), facing_b=(0, 1)))


def test_walking_sweep_verifies_a_grazing_hit_on_the_owa_face(tmp_path):
    start = (-975, 249, 2025.75)
    with scene(tmp_path, start=start, floor=249, boxes=[[-1000, 249, 2020, -977, 262, 2030]]) as game:
        game.step(0)
        rays = game.rays

        def grazing(segments, *, objects=False):
            hits = rays(segments, objects=objects)
            if not objects and segments[0][0][1] == segments[0][1][1]:
                hits[len(hits) // 2] = None  # Only the horizontal plain sweep missed this edge.
            return hits

        memory = WalkingMemory()
        with patch.object(game, "rays", side_effect=grazing):
            assert not memory.check(game, start, (-980, 2025.75))
        assert not memory.objects


@pytest.mark.parametrize("floor,rise,runout", [
    (207.2, 3.6, 0), (246, 8, 6), (249, 4.5, 4), (248.4, 10, 0), (249, 13, 0),
], ids=["Ja-Baij-step", "Owa-hillside", "Owa-slope", "Keh-Namut-face", "Owa-face"])
def test_unplanned_terrain_grip_is_climbed(tmp_path, floor, rise, runout):
    top = floor + rise
    front = 2 + runout
    box = [front, floor, -40, 80, top, 40]
    if runout:
        box.extend([runout / rise, 0, 0])
    game = scene(tmp_path, start=(0, floor, 0), floor=floor, inward=(1, 0), boxes=[box])
    # The last walking grid missed the steep part. Keep the collision, grip
    # and ray geometry intact, including where the hillside recedes at chest height.
    ground = game.ground

    def gentle_grid(*args, **kwargs):
        grid = ground(*args, **kwargs)
        if grid.x < 2 and grid.n == 33:
            return replace(grid, heights=[[floor + 0.2 * max(0, grid.point(i, j)[0] - grid.x)
                                           for i in range(grid.n)] for j in range(grid.n)])
        return grid

    with patch.object(game, "ground", side_effect=gentle_grid):
        result, steps, trace = journey(tmp_path, game, (front + 6, 0, top), budget=700)
    assert any(s["mode"] == "climb" for s in steps)
    assert not any(r.get("outcome") == "unexpected climb" for r in trace)
    assert not any(r.get("objects") for r in trace)
    assert result.success and result.snapshot.link.position[1] == pytest.approx(top)


def test_long_walk_replans_after_a_stalled_terrain_grip(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0),
                 boxes=[[395, 0, -100, 600, 3.6, 100]])
    ask = game.ask_many
    blocked = True

    def jam_first_grip(commands, **kwargs):
        # No gain and no release on B at the first grip. Once he backs down,
        # going up the face elsewhere works normally.
        nonlocal blocked
        if blocked and commands[0] in ("stick l 0 1 8", "press b 3"):
            commands = ["stick l 0 0 8", *commands[1:]]
        elif commands[0] == "stick l 0 -1 8":
            blocked = False
        return ask(commands, **kwargs)

    with patch.object(game, "ask_many", side_effect=jam_first_grip):
        result, steps, trace = journey(tmp_path, game, (510, 0, 3.6), budget=2800)
    assert not blocked and result.success
    assert [r["action"] for r in trace if r.get("outcome") == "climb stalled"] == ["let go", "climb down"]
    assert steps[-1]["mode"] == "ground" and steps[-1]["position"][0] >= 507
    assert any(r.get("failed_walls") and r["path"] for r in trace)
    assert not any(r.get("objects") for r in trace)


def test_no_progress_counts_only_ground_strides_across_a_grip(tmp_path):
    class Grip(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if kwargs.get("reset"):
                self.start = snapshot.link.game_frame
            if 160 <= snapshot.link.game_frame - self.start < 256:
                snapshot.link = replace(snapshot.link, mode="climb")
            return snapshot

    steer = walk.steer_toward

    def away(game, x, z, **options):
        steer(game, 300, 0, **options)

    with scene(tmp_path, start=(0, 0, 0), floor=0, boxes=[]) as game, patch.object(walk, "steer_toward", away):
        result = run(game, GoTo(-30, 0), budget_frames=900, observer=Grip())
    assert result.reason == "no route" and result.info["why"] == "no progress"
    assert result.info["best_distance"] == 30
    assert 600 <= result.frames - 96 < 608


def test_small_ground_gain_resets_the_journey_clock(tmp_path):
    with scene(tmp_path, start=(0, 0, 0), floor=0, boxes=[]) as game:
        steer = walk.steer_toward

        def slow(game, x, z, **options):
            steer(game, x, z, frames=options["frames"], strength=0.1)

        with patch.object(walk, "steer_toward", slow):
            result = run(game, GoTo(30, 0), budget_frames=4)
        progress = game.journey.progress
        assert 0 < 30 - progress.best < 0.25
        assert progress.best == pytest.approx(result.info["distance"]) and progress.idle == 0


def test_room_only_breaks_ties_between_comparable_pitches():
    wall = Wall(None, 0, 0, 0, 1, 40, pitch_reach(1000))
    start = Landing(0, 0, 0)
    near = Landing(2, 19, 0, 1)
    wide = Landing(-2, 19, 0, 2)
    far = Landing(12, 19, 0, 3)
    high = Landing(4, 21, 0, 1)
    wall.landings.update([near, wide, far])
    with patch.object(wall, "connected", return_value=True):
        assert wall.choose(start) == (wide,)
        wall.landings.remove(wide)
        assert wall.choose(start) == (near,)
        wall.landings.add(high)
        assert wall.choose(start) == (high,)


def test_timed_out_push_on_rubble_jumps_before_changing_footing(tmp_path):
    # The push in run 66 spent its first 50 frames in the previous call.
    start = (8.85, 3.3, 0)
    game = scene(tmp_path, start=start, floor=0, inward=(1, 0), attach_frames=1000, boxes=[
        [12, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30],
        [9, 0, -1.5, 12, 18, 1.5], [6, 0, -4, 9, 3.3, 4]])
    trace = []
    with game, Recorder(tmp_path, {}) as log:
        game.data("set god_mode false")
        first = run(game, GoTo(18, 0, 38), budget_frames=50, recorder=log)
        assert first.reason == "budget" and first.snapshot.link.position == pytest.approx(start)
        skill = GoTo(18, 0, 38)
        skill.trace = trace.append
        second = run(game, skill, budget_frames=300, recorder=log)
        assert second.reason == "budget" and second.info["rest"][1] == 18
        assert second.snapshot.link.life == 12 and not game.journey.climber.wall.failed_mounts
    jump, = [t for t in trace if t.get("outcome") == "base jump"]
    assert jump["takeoff"] == pytest.approx(start) and jump["rock_distance"] == pytest.approx(0.15)
    assert jump["direction"] == pytest.approx((1, 0))
    rows = load_run(log.run_dir)["steps"]
    assert [i for i, r in enumerate(rows) if "press x 1" in r["action"]] == [60]
    assert_only_ground_jumps(rows)


@pytest.mark.parametrize("distance", [None, 0.71])
def test_base_push_without_close_chest_contact_cannot_jump(tmp_path, distance):
    game = scene(tmp_path, start=(8.85, 0, 0), floor=0, inward=(1, 0), attach_frames=1000, boxes=[
        [12, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30], [9, 0, -1.5, 12, 18, 1.5]])
    with patch.object(Wall, "grip_distance", return_value=distance) as grip:
        result, steps, trace = journey(tmp_path, game, (18, 0, 38))
    assert result.reason == "no route"
    assert not any("press x 1" in r["action"] for r in steps)
    attempts = [r for r in trace if r.get("outcome") == "could not attach"]
    assert grip.call_count == len(attempts) and 2 <= len(attempts) <= 4
    assert [r["rock_distance"] for r in trace if r.get("outcome") == "base jump withheld"] == [distance] * len(attempts)


def test_run_145_bad_foot_contact_does_not_discard_the_ledge(tmp_path):
    # Both of the old contacts, less than a unit apart, would miss here.
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [12, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30], [9, 0, -1.5, 12, 18, 1.5]],
        attach_frames=1000, bad_grips=[[0, -1, 1, "miss"]])
    result, steps, trace = journey(tmp_path, game, (18, 0, 38))
    assert result.success and result.snapshot.link.life == 12
    first, second = [t for t in trace if t.get("outcome") == "base jump"]
    assert first["pitch"]["end"] == second["pitch"]["end"]
    assert abs(first["takeoff"][2] - second["takeoff"][2]) > 1
    assert not any(t.get("outcome") in ("missed", "fell") for t in trace)
    assert_only_ground_jumps(steps)


def test_missed_grabs_must_be_from_distinct_footing_and_name_the_ledge(tmp_path):
    game = scene(tmp_path, start=(0, 0, 0), floor=0, inward=(1, 0), boxes=[
        [12, 0, -30, 100, 38, 30], [6, 35, -30, 100, 38, 30],
        [9, 0, -1.5, 12, 18, 1.5]], attach_frames=1000, jump_misses=4)
    trace = []
    with game:
        skill = GoTo(18, 0, 38)
        skill.trace = trace.append
        first = run(game, skill, budget_frames=90)
        wall = game.journey.climber.wall
        assert first.reason == "budget" and not wall.missed
        failed = run(game, skill, budget_frames=300)
        assert failed.reason == "no route" and "ledge at y 18" in failed.info["why"]
        attempts = [t["outcome"] for t in trace if t.get("outcome") in ("base jump", "could not attach")]
        assert attempts == ["base jump", "could not attach"] * len(wall.failed_mounts)
        assert wall.missed and 3 <= len(wall.failed_mounts) <= 4
        sides = sorted(p.side for p in wall.failed_mounts)
        assert all(b - a >= 0.5 for a, b in zip(sides, sides[1:]))


def test_grab_with_rock_ahead_and_drop_beside_the_push(tmp_path):
    start = (9.25, 60, 1.0)
    with exposed_shelf(tmp_path, start=start) as game:
        game.step(0)
        # Three quarters to the side is empty, but the push itself meets
        # rock. The first input must go straight into that rock.
        assert game.rays([((9.25, 61, 1.75), (9.25, 59, 1.75))]) == [None]
        trace = []
        skill = GoTo(18, 0, 80)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        push = next(r for r in trace if r.get("outcome") == "pushing into rock")
        # The trace records the hold after the first single-frame push.
        assert push["frame"] == 1 and push["direction"] == pytest.approx((1, 0))
        assert result.snapshot.link.position[1] == 80 and result.snapshot.link.life == 12


def test_budget_cut_during_the_guarded_approach_resumes_the_same_pitch(tmp_path):
    start = (8.5, 60, 0)
    with exposed_shelf(tmp_path, start=start) as game:
        first = run(game, GoTo(18, 0, 80), budget_frames=2)
        assert first.reason == "budget" and first.frames == 2
        assert first.info["rest"] == first.snapshot.link.position and first.info["rest"][0] > start[0]
        assert first.info["next_pitch"]["end"][1] == 80
        assert run(game, GoTo(18, 0, 80), budget_frames=900).success

"""Stationary Guardians see through an opening unless a ruin blocks the offset ray."""

import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from botw import walk
from botw.fake_game import fake_config
from botw.fake_skills import AXE
from botw.game import Game, GameConfig, GameError
from botw.players.host import Session
from botw.record import Recorder, load_run
from botw.skills import fight, go_to, run, wait
from botw.skills.guardian_map import Region
from botw.skills.guardians import RUN_SPEED, GuardianWatch, RunLine, _travel_frames
from botw.skills.navigation import Route
from botw.state import LinkState, Snapshot, StateObserver, Thing


MOSS = "Enemy_Guardian_A_Fixed_Moss"
GUARD = (MOSS, 0, 0, -20)


def scene(root, *, opening=3, detour=False, start=(-15, 0, 0), actors=(GUARD,), speed=1, drop=14, **options):
    # The opening halfway to the path gives a six-unit patch of sight on z=0.
    # A narrow causeway rules out going around. In the detour scene a third
    # wall casts a shadow behind the opening on a much larger piece of ground.
    # A 14-unit bank rules out a detour but still allows a sprint.
    boxes = [] if detour else [[-100, -70, -3, 100, 0, 3]]
    if opening is not None:
        boxes.extend([[-100, 0, -10, -opening / 2, 6, -9.9], [opening / 2, 0, -10, 100, 6, -9.9]])
    if detour:
        boxes.append([-5, 0, 2, 5, 6, 3])
    wall = dict(start=start, floor=0 if detour else -drop, boxes=boxes, actors=actors, **options)
    return Game(fake_config(root, step=30, extra_env=dict(BOTW_FAKE_WALL=json.dumps(wall),
                                                         BOTW_FAKE_STEP_SPEED_SCALE=str(speed))))


def journey(root, game, *, goal=15, arrival=1, budget=450):
    game.data("set god_mode false")
    trace = []
    skill = go_to(goal, 0, 0, arrival=arrival)
    skill.trace = trace.append
    with Recorder(root, {"step": 30}) as log:
        result = run(game, skill, budget_frames=budget, recorder=log)
    return result, load_run(log.run_dir)["steps"], trace


def test_shell_offset_cover_range_and_lethal_sight(tmp_path):
    with scene(tmp_path, start=(0, 0, 0)) as game:
        game.data("set god_mode false")
        game.step(0)
        end = (0, 1, 0)
        assert game.rays([((0, 2, -20), end), ((0, 3.9, -19), end)]) == [0, None]
        assert run(game, wait(99), budget_frames=99).success
        assert run(game, wait(1), budget_frames=1).reason == "died"
    with scene(tmp_path) as game:
        game.data("set god_mode false")
        assert run(game, wait(110), budget_frames=110).success  # behind the wall
    with scene(tmp_path, opening=None, start=(60, 0, 0)) as game:
        game.data("set god_mode false")
        assert run(game, wait(110), budget_frames=110).success  # outside firing range


def test_choose_hidden_detour_and_never_cut_the_corner(tmp_path):
    with scene(tmp_path, detour=True) as game:
        result, rows, trace = journey(tmp_path, game)
        assert result.success and result.snapshot.link.life == 12
        assert result.info["guardian_sight_frames"] == 0
        assert max(r["position"][2] for r in rows) > 3
        assert all(r["position"][2] > 3 for r in rows if abs(r["position"][0]) < 3)
        assert not any(t.get("outcome") == "run to cover" for t in trace)
        assert trace[0]["enemies"] == [] and (0, 0) in trace[0]["exposed"]


def test_running_carries_through_turns_and_emptying_a_wheel_causes_a_crawl(tmp_path):
    with scene(tmp_path, start=(20, 0, 0), opening=None, detour=True, actors=(), run_physics=True) as game:
        game.step(0)

        def move(right, up, frames):
            game.stick("l", right, up, frames)
            game.step(frames)
            return game.pos()

        straight = move(-1, 0, 10)
        assert straight["x"] == pytest.approx(22.77)
        turn = move(0, 1, 8)
        assert turn["x"] - straight["x"] == pytest.approx(1.3, abs=0.05)
        reverse = move(0, -1, 4)
        assert turn["z"] - reverse["z"] == pytest.approx(0.277)
        game.press("b", 67)
        dash = move(0, -1, 66)
        assert reverse["z"] - dash["z"] == pytest.approx(26.4)
        assert dash["stamina"] == 10
        empty = move(0, -1, 1)
        assert empty["stamina"] == 0
        assert empty["z"] - move(0, -1, 10)["z"] == pytest.approx(0.8)


def test_live_crossing_projection_skips_a_missed_waypoint():
    line = RunLine((-485.49, 2016.15), [(-484, z) for z in range(2014, 2000, -2)] + [(-482, 2000)])
    line.project((-483.58, 2009.99))
    assert line.remaining()[0] == (-484, 2008)
    assert line.point(line.along + 3) == pytest.approx((-484, 2006.99))
    line.project((-484, 2011))  # A bump backwards must not revive the old waypoint.
    assert line.remaining()[0] == (-484, 2008)


def test_shadow_at_the_endpoint_does_not_brake_past_zero():
    start = (-485.4435729980469, 177.8, 2016.26123046875)
    path = [(-484, 177.7, z) for z in range(2014, 2000, -2)] + [(-482, 177.7, 2000)]
    line = RunLine(start[::2], [p[::2] for p in path])
    watch = GuardianWatch(None, (-456, 1990), 180)
    with patch.object(watch, "_check", side_effect=lambda pts: set(range(2, len(pts) - 1))):
        watch._exposure(start, path)
    assert watch.exits == [line.length]
    # The former quarter-unit sum reached 17.511161966934928 on this line.
    runout = line.length - 17.511161966934928
    assert runout < 0
    assert _travel_frames(10, RUN_SPEED, runout) == _travel_frames(10, RUN_SPEED, 0)
    assert _travel_frames(0, 0, runout) == 0
    assert _travel_frames(1, 0) == math.inf
    assert _travel_frames(1, 1e-320) == math.inf


def test_timing_error_returns_to_cover_with_a_result(tmp_path):
    with scene(tmp_path, opening=7) as game, patch.object(GuardianWatch, "_exposure", side_effect=OverflowError):
        result, _, _ = journey(tmp_path, game)
        assert result.reason == "no route" and "unable to estimate" in result.info["why"]
        assert result.info["guardian_sight_frames"] == 0
    with scene(tmp_path, opening=7) as game, patch("botw.skills.guardians._travel_frames",
                                                  side_effect=ZeroDivisionError):
        result, _, trace = journey(tmp_path, game, budget=36)
        assert result.reason == "budget"
        assert result.info["guardian_crossing"]["reason"] == "unable to estimate time to cover"
        assert any(t.get("outcome") == "in cover" for t in trace)
        assert run(game, wait(110), budget_frames=110).success


def test_pursuit_keeps_going_when_link_passes_to_one_side(tmp_path):
    steer = walk.steer_toward
    aims = []

    def drift(game, x, z, **options):
        pos = game.pos()
        if -6 < pos["x"] < 5:
            aims.append((pos["x"], pos["z"], x, z))
        steer(game, x, z + (1.1 if -7 < pos["x"] < 0 else 0), **options)

    with scene(tmp_path, opening=7) as game, patch.object(walk, "steer_toward", drift):
        result, rows, trace = journey(tmp_path, game)
        assert result.success and result.info["guardian_sight_frames"] < 60
        assert max(side for _, side, _, _ in aims) > 0.7
        assert all(x - px == pytest.approx(3) and z == 0 for px, _, x, z in aims)
        assert not any(t.get("outcome") == "retreat from Guardian" for t in trace)
        assert not any(r["sprinting"] for r in rows)


def test_short_retreat_brakes_and_reaches_deep_shadow_even_across_budget(tmp_path):
    steer = walk.steer_toward
    returning = []

    def slow_patch(game, x, z, **options):
        px = game.pos()["x"]
        if x > px > -6.25:
            options["strength"] *= 0.32  # loses speed two units from the last cover
        elif x < px:
            returning.append((px - x, options["strength"]))
        steer(game, x, z, **options)

    with scene(tmp_path, opening=7) as game, patch.object(walk, "steer_toward", slow_patch):
        result, rows, trace = journey(tmp_path, game, budget=45)
        assert result.reason == "budget" and result.snapshot.link.life == 12
        _, retreat, back = [t for t in trace if "outcome" in t]
        assert retreat["outcome"] == "retreat from Guardian" and back["outcome"] == "in cover"
        assert retreat["frame"] < 45 < back["frame"] == result.frames
        assert back["position"][0] < -8.4 and back["margin"] >= 1.5
        assert 1.5 < returning[0][0] < 2 and all(s < 1 for _, s in returning)
        assert not any(r["sprinting"] for r in rows)
        assert result.info["guardian_crossing"]["sight_frames"] == result.info["guardian_sight_frames"] < 32
        assert run(game, wait(110), budget_frames=110).success


def test_slowdown_past_halfway_takes_the_nearer_forward_shadow(tmp_path):
    steer = walk.steer_toward

    def slow_finish(game, x, z, **options):
        if game.pos()["x"] > 2:
            options["strength"] *= 0.4
        steer(game, x, z, **options)

    with scene(tmp_path, opening=7) as game, patch.object(walk, "steer_toward", slow_finish):
        result, rows, trace = journey(tmp_path, game, budget=95)
        assert result.reason == "budget" and 75 <= result.info["guardian_sight_frames"] <= 80
        assert result.snapshot.link.position[0] > 8
        assert [t["outcome"] for t in trace if "outcome" in t] == ["run to cover", "in cover"]
        last_open = [r for r in rows if 5 < r["position"][0] < 6.9][-6:]
        assert len(last_open) == 6 and all(r["frames"] == 1 and not r["sprinting"] for r in last_open)
        assert run(game, wait(110), budget_frames=110).success


def test_impassable_return_reports_outbound_progress_without_running_down_the_clock(tmp_path):
    steer = walk.steer_toward

    def pinned(game, x, z, **options):
        if game.pos()["x"] > -5:
            options["strength"] = 0
        steer(game, x, z, **options)

    with scene(tmp_path, opening=7) as game, patch.object(walk, "steer_toward", pinned):
        result, _, trace = journey(tmp_path, game)
        retreat = next(t for t in trace if t.get("outcome") == "retreat from Guardian")
        assert result.reason == "no route" and result.snapshot.link.life == 12
        failed = result.info["guardian_crossing"]
        assert failed["reason"] == "unable to reach cover"
        assert failed["along"] == pytest.approx(retreat["along"], abs=0.01)
        assert 0 < failed["sight_frames"] == result.info["guardian_sight_frames"] < 40


@pytest.mark.parametrize("budget", [50, 450])
def test_early_demo_returns_to_nearer_entry_without_losing_the_route(tmp_path, budget):
    game = scene(tmp_path, opening=7)
    game.config.extra_env.update(BOTW_FAKE_DIALOGUE_AFTER_FRAMES="48", BOTW_FAKE_DIALOGUE_WAIT="132")
    with game:
        result, rows, trace = journey(tmp_path, game, budget=budget)
        assert result.reason == ("budget" if budget == 50 else "success")
        assert result.interaction_frames >= 170
        assert any(r["event"] and abs(r["position"][0]) < 7 for r in rows)
        start, resume, back, *rest = [t for t in trace if "outcome" in t]
        assert start["outcome"] == "run to cover" and back["outcome"] == "in cover"
        assert resume["guardian_sight_frames"] == 0 and resume["direction"] == "back"
        assert resume["back_frames"] < resume["ahead_frames"]
        assert back["position"][0] < -6.9 and back["guardian_sight_frames"] < 30
        if budget == 50:
            assert not rest and result.info["guardian_sight_frames"] < 30
        else:
            assert [t["outcome"] for t in rest] == ["run to cover", "in cover"]
            assert 50 <= result.info["guardian_sight_frames"] <= 56
        assert not game.journey.sight.failed and game.journey.sight.searches == 1
        assert "guardian_crossing" not in result.info
        assert run(game, wait(110), budget_frames=110).success


@pytest.mark.parametrize("named,budget", [(True, 60), (True, 300), (False, 300)])
def test_wake_up_in_the_gap_resumes_forward_with_fresh_sight_and_speed(tmp_path, named, budget):
    with scene(tmp_path, opening=7, guardian_demo=dict(at=(-1.6, 0), named=named)) as game:
        result, rows, trace = journey(tmp_path, game, budget=budget)
        assert result.reason == ("budget" if budget == 60 else "success")
        assert result.info.get("events", []) == (["Demo333_0"] if named else [])
        assert result.interaction_frames == 110
        assert sum(r["frames"] for r in rows if r["event"] or r["loading"]) == 110
        start, resume, end = [t for t in trace if "outcome" in t]
        assert start["outcome"] == "run to cover" and end["outcome"] == "in cover"
        assert resume["outcome"] == "resumed after interruption"
        assert resume["direction"] == "forward" and resume["ahead_frames"] < resume["back_frames"]
        assert resume["along"] == pytest.approx(6.8, abs=0.3)
        assert resume["guardian_sight_frames"] == 0
        assert 30 <= result.info["guardian_sight_frames"] <= 40
        assert result.snapshot.link.position[0] > 6.9 and result.snapshot.link.life == 12
        memory = game.journey.sight
        assert memory.searches == 1 and not memory.failed_attempts and not memory.failed
        assert "guardian_crossing" not in result.info
        # The return trip goes through the same trigger in the same world.
        again, _, _ = journey(tmp_path, game, goal=-15)
        assert again.success and again.interaction_frames == 0


def test_first_shot_is_160_active_frames_after_the_wake_up(tmp_path):
    with scene(tmp_path, start=(0, 0, 0), guardian_demo=dict(at=(0, 0))) as game:
        game.data("set god_mode false")
        game.step(1)
        assert game.state()["event"] == "Demo333_0"
        game.stick("l", -1, 0, 110)
        game.step(109)
        with pytest.raises(GameError, match="No world loaded"):
            game.camera()
        game.step(1)
        assert not game.state()["event"] and game.pos()["x"] == 0
        game.step(159)
        assert game.state()["life"] == 12
        game.step(1)
        assert game.state()["life"] == 0


@pytest.mark.parametrize("strength", [0, 0.02])
def test_first_holds_after_control_returns_are_not_a_blocked_run(tmp_path, strength):
    steer = walk.steer_toward
    delayed = 0

    def hesitate(game, x, z, **options):
        nonlocal delayed
        if -2 < game.pos()["x"] < -1.4 and delayed < 4:
            # Live control returned four frames before Link accelerated.
            # His projection advanced 0.022 units during those four frames.
            options["strength"] = strength
            delayed += options["frames"]
        steer(game, x, z, **options)

    with scene(tmp_path, opening=7, guardian_demo=dict(at=(-1.6, 0))) as game, \
            patch.object(walk, "steer_toward", hesitate):
        result, _, trace = journey(tmp_path, game, budget=300)
        assert delayed == 4 and result.success
        assert not game.journey.sight.failed_attempts
        assert [t["outcome"] for t in trace if "outcome" in t] == [
            "run to cover", "resumed after interruption", "in cover"]
        resume = next(t for t in trace if t.get("outcome") == "resumed after interruption")
        assert resume["direction"] == "forward" and resume["ahead_frames"] < resume["back_frames"]
        assert 0 < result.info["guardian_sight_frames"] <= 80


def test_missing_state_after_a_step_is_not_a_second_step(tmp_path):
    with scene(tmp_path) as game:
        batch = game.ask_many
        start = game.step(0)["game_frame"]
        failed = False

        def missing_state(commands, **options):
            nonlocal failed
            replies = batch(commands, **options)
            if not failed and commands[-1] == "state" and commands[-2].startswith("step "):
                failed = True
                raise GameError("'state' failed: No world loaded")
            return replies

        with patch.object(game, "ask_many", missing_state):
            result = run(game, wait(20), budget_frames=16)
        assert result.reason == "budget" and not result.snapshot.link.loading
        assert result.frames == 16 + result.interaction_frames == game.state()["game_frame"] - start
        assert result.interaction_frames == 8


def test_world_read_pause_is_bounded_and_other_read_errors_propagate(tmp_path):
    with scene(tmp_path, opening=7, guardian_demo=dict(at=(0, 0), named=False, frames=500)) as game:
        result, _, _ = journey(tmp_path, game, budget=750)
        assert result.reason == "no route" and "No world loaded" in result.info["why"]
        assert result.interaction_frames == 360 and not game.journey.sight.failed_attempts
    with scene(tmp_path) as game, patch.object(StateObserver, "read", side_effect=GameError("Invalid JSON")):
        with pytest.raises(GameError, match="Invalid JSON"):
            run(game, wait(1), budget_frames=5)


def test_four_slits_are_crossed_from_margin_instead_of_four_edge_pokes(tmp_path):
    # Four slits between the regional samples, then a planned six-unit gap.
    boxes = [[-100, -70, -1.8, 100, 0, 1.8]]
    left = -100
    for x in (-17, -13, -9, -5):
        boxes.append([left, 0, -10, x / 2 - 0.21, 6, -9.97])
        left = x / 2 + 0.21
    boxes.extend([[left, 0, -10, -1.5, 6, -9.97], [1.5, 0, -10, 100, 6, -9.97]])
    wall = dict(start=(-20, 0, 0), floor=-14, boxes=boxes, actors=[GUARD])
    with Game(fake_config(tmp_path, step=30, extra_env=dict(BOTW_FAKE_WALL=json.dumps(wall)))) as game:
        result, _, trace = journey(tmp_path, game)
        assert result.success and result.snapshot.link.life == 12
        retreats = [t for t in trace if t.get("outcome") == "retreat from Guardian"]
        assert len(retreats) == 1 and 0 < retreats[0]["length"] < 0.5
        deeper, rest, fresh = [t for t in trace if "outcome" in t][1:4]
        assert deeper["outcome"] == "move deeper into cover" and deeper["length"] > 1.5
        assert rest["outcome"] == "in cover" and rest["position"][0] < -18.7
        assert fresh["outcome"] == "Guardian resurvey" and fresh["position"] == rest["position"]
        dash, = [t for t in trace if t.get("outcome") == "run to cover"]
        assert dash["guardian_sight_frames"] == 0 and dash["length"] > 22
        assert 9 < dash["exposure"] < 11  # four narrow slits and a six-unit opening
        memory = game.journey.sight
        assert memory.searches > 1 and not memory.failed_attempts and not memory.failed
        assert "guardian_crossing" not in result.info


def test_brief_pokes_get_fresh_surveys_and_a_full_sight_reset(tmp_path):
    check = GuardianWatch._check
    flashes = 0

    def shadow_edge(watch, points):
        # Simulate the live flicker at the edge of a single covered cell.
        nonlocal flashes
        seen = check(watch, points)
        if len(points) == 2 and -14.8 < points[0][0] < -4 and not watch.line and flashes < 6:
            seen[0] = [GUARD[1:]]
            flashes += 1
        return seen

    with scene(tmp_path) as game, patch.object(GuardianWatch, "_check", shadow_edge):
        result, _, trace = journey(tmp_path, game)
        recoveries = [t for t in trace if t.get("outcome") == "move deeper into cover"]
        assert result.success and flashes == len(recoveries) == 6
        assert all(t["guardian_sight_frames"] == 0 for t in trace if t.get("outcome") == "run to cover")
        assert game.journey.sight.searches >= 7 and not game.journey.sight.failed_attempts


@pytest.mark.parametrize("opens_after", [90, None])
def test_live_shadow_edge_remeasures_from_depth_across_action_cuts(tmp_path, opens_after):
    # Link steps 0.17 into a slit that falls between the regional samples.
    # His last invisible position is much too close to be a steering target.
    boxes = [[-100, -70, -1.8, 100, 0, 1.8], [-100, 0, -10, -8.71, 6, -9.97],
             [-8.29, 0, -10, -1.5, 6, -9.97], [1.5, 0, -10, 100, 6, -9.97]]
    wall = dict(start=(-17.55, 0, 0), floor=-14, boxes=boxes, actors=[GUARD],
                guardian_turn=dict(radius=0.15, period=95))
    env = dict(BOTW_FAKE_WALL=json.dumps(wall), BOTW_FAKE_STEP_SPEED_SCALE="0.5")
    search = Region.search
    steer = walk.steer_toward
    held = 0

    def pinned_turn(game, x, z, **options):
        nonlocal held
        if opens_after and x < game.pos()["x"] and held < 16:
            # The old "unable to reach cover" test fired at this point.
            held += options["frames"]
            options["strength"] = 0
        steer(game, x, z, **options)

    def blocked(region, *args, **kwargs):
        # Keep the onward route closed during the first few fresh surveys.
        m = game.journey.sight
        if m.recovering and (opens_after is None or m.waited < opens_after):
            return (), math.inf
        return search(region, *args, **kwargs)

    with Game(fake_config(tmp_path, step=30, extra_env=env)) as game, patch.object(Region, "search", blocked), \
            patch.object(walk, "steer_toward", pinned_turn):
        game.data("set god_mode false")
        trace = []
        maximum = 0
        for budget in (65, 300, 500):
            skill = go_to(15, 0, 0, arrival=1)
            skill.trace = trace.append
            result = run(game, skill, budget_frames=budget)
            maximum = max(maximum, result.info["guardian_sight_frames"])
            assert result.snapshot.link.life == 12
            if budget == 65:
                assert result.reason == "budget" and result.snapshot.link.position[0] < -18.8
            if result.reason != "budget":
                break
        retreat, = [t for t in trace if t.get("outcome") == "retreat from Guardian"]
        assert retreat["length"] == pytest.approx(0.17, abs=0.01)
        surveys = [t for t in trace if t.get("outcome") == "Guardian resurvey"]
        assert [t["waited"] for t in surveys] == list(range(0, (opens_after or 600) + 1, 30))
        assert all(t["position"][0] < -18.8 for t in surveys)
        assert all(a["eyes"] != b["eyes"] and a["facing_estimates"] != b["facing_estimates"]
                   for a, b in zip(surveys, surveys[1:]))
        assert all(t["guardian_sight_frames"] == 0 for t in surveys[1:])
        assert not game.journey.sight.failed_attempts
        if opens_after is None:
            assert result.reason == "no route" and "600 frames in cover" in result.info["why"]
        else:
            assert held == 16 and any(t.get("outcome") == "change bearing into cover" for t in trace)
            assert result.success and 40 < maximum <= 80


@pytest.mark.parametrize("stamina,reason", [(1200, "no route"), (1600, "success")])
def test_long_crossing_needs_a_funded_sprint_with_a_quarter_left(tmp_path, stamina, reason):
    with scene(tmp_path, opening=13.5, stamina=stamina) as game:
        result, rows, trace = journey(tmp_path, game)
        assert result.reason == reason and result.info["guardian_sight_frames"] <= 80
        if result.success:
            start = next(t for t in trace if t.get("outcome") == "run to cover")
            assert start["sprint"] and start["exposure"] > 0.277 * 80
            assert any(r["sprinting"] for r in rows)
            assert min(r["stamina"] for r in rows) >= stamina / 4
        else:
            assert result.frames == 0 and result.snapshot.link.life == 12


@pytest.mark.parametrize("start,budget", [(-15, 450), (-15, 55), (-13, 450), (-19, 450), (-30, 450)])
def test_run_between_covers_even_when_the_budget_ends_in_sight(tmp_path, start, budget):
    with scene(tmp_path, start=(start, 0, 0), stamina=50) as game:
        result, rows, trace = journey(tmp_path, game, budget=budget)
        assert result.reason == ("success" if budget == 450 else "budget")
        assert 21 <= result.info["guardian_sight_frames"] <= 26
        assert result.snapshot.link.life == 12 and result.snapshot.link.position[0] >= 3
        if budget == 55:
            assert result.frames > budget
        assert run(game, wait(110), budget_frames=110).success
        assert [t["outcome"] for t in trace if "outcome" in t] == ["run to cover", "in cover"]
        exposed = [r for r in rows if abs(r["position"][0]) < 3]
        assert exposed and all(not r["sprinting"] and r["mode"] == "ground" and r["frames"] <= 2
                               for r in exposed)
        assert all(b["position"][0] > a["position"][0] for a, b in zip(exposed, exposed[1:]))


def test_too_much_open_ground_refused_before_leaving_cover(tmp_path):
    with scene(tmp_path, opening=13) as game:
        result, _, _ = journey(tmp_path, game)
        assert result.reason == "no route" and "Guardian" in result.info["why"]
        assert result.info["guardian_sight_frames"] == 0 and result.snapshot.link.life == 12
        assert run(game, wait(110), budget_frames=110).success


def test_check_between_cell_centres_before_committing_to_a_long_run(tmp_path):
    # The grid underestimates a 23-unit opening. The live check rejects it
    # and the shorter crossing nearer the ruins still works at a run.
    with scene(tmp_path, opening=11.5, start=(-16, 0, 0)) as game:
        result, _, trace = journey(tmp_path, game)
        assert result.success and 50 < result.info["guardian_sight_frames"] <= 80
        checks = [t for t in trace if t.get("outcome") == "no cover within sight limit"]
        assert checks and checks[0]["guardian_sight_frames"] == 0
        assert not any(t.get("outcome") == "retreat from Guardian" for t in trace)


def test_starting_exposed_immediately_runs_for_cover(tmp_path):
    with scene(tmp_path, start=(0, 0, 0), stamina=0) as game:
        result, rows, trace = journey(tmp_path, game, budget=5)
        # The far side of the sight slit starts just shy of x=3.
        assert result.reason == "budget" and result.snapshot.link.position[0] > 2.97
        assert trace[1]["outcome"] == "run to cover" and trace[1]["frame"] == 0
        assert not any(r["sprinting"] for r in rows)
        assert 30 < result.info["guardian_sight_frames"] <= result.frames <= 50
        assert run(game, wait(110), budget_frames=110).success


@pytest.mark.parametrize("goal,arrival,reason", [(-1, 3, "success"), (0, 1, "no route")])
def test_seen_target_requires_hidden_footing_inside_arrival(tmp_path, goal, arrival, reason):
    with scene(tmp_path) as game:
        result, _, _ = journey(tmp_path, game, goal=goal, arrival=arrival)
        assert result.reason == reason and "target is in Guardian sight" in result.info["why"]
        assert result.info["guardian_sight_frames"] == 0
        if result.success:
            assert result.info["distance"] <= arrival and result.snapshot.link.position[0] <= -3
        assert run(game, wait(110), budget_frames=110).success


def test_second_guardian_can_see_the_otherwise_hidden_goal(tmp_path):
    # Viewed through the same opening, this Guardian sees the far end
    # of the path. Cover from the first one alone is insufficient.
    with scene(tmp_path, actors=[GUARD, (MOSS, -15, 0, -20)]) as game:
        result, _, trace = journey(tmp_path, game)
        assert len(trace[0]["guardians"]) == 2 and (14, 0) in trace[0]["exposed"]
        assert result.reason == "no route" and "target is in Guardian sight" in result.info["why"]
        assert result.info["guardian_sight_frames"] == 0


def test_socket_map_is_one_batch_with_ordered_protocol_sized_commands(tmp_path):
    game = Game(GameConfig(root=tmp_path, control_stdio=False))
    rays = [((0, 2, 0), (i, 1, 0)) for i in range(513)]
    replies = [dict(hits=[None] * 256), dict(hits=[0.5] * 256), dict(hits=[0.97])]
    with patch.object(game, "ask_many", return_value=replies) as send:
        assert game.ray_batch(rays) == [None] * 256 + [0.5] * 256 + [0.97]
    send.assert_called_once()
    commands, = send.call_args.args
    assert [line.split()[:2] for line in commands] == [["rays", "256"], ["rays", "256"], ["rays", "1"]]


@pytest.mark.parametrize("speed,reason", [(0.23, "no route"), (0.28, "success")])
def test_slow_run_retraces_to_cover_and_blocks_failed_stretch(tmp_path, speed, reason):
    with scene(tmp_path, speed=speed) as game:
        result, rows, trace = journey(tmp_path, game, budget=750)
        assert result.reason == reason
        assert 0 < result.info["guardian_sight_frames"] <= 80 and result.snapshot.link.life == 12
        retreat = next(row for row in trace if row.get("outcome") == "retreat from Guardian")
        back = next(row for row in trace if row.get("outcome") == "in cover")
        assert retreat["ahead_frames"] > 80 > retreat["back_frames"]
        assert not any(r["sprinting"] for r in rows)
        assert back["position"][0] < -4.45 and abs(back["position"][2]) < 0.1
        assert any(row.get("failed_runs") and row["frame"] >= back["frame"] for row in trace)
        if result.success:
            # At 28% speed only the narrower crossing next to the ruins works.
            assert all(r["position"][2] < -1.5 for r in rows if abs(r["position"][0]) < 1)
        else:
            assert "Guardian" in result.info["why"] and max(r["position"][0] for r in rows) < 0
            crossing = result.info["guardian_crossing"]
            assert 0 < crossing["along"] < crossing["length"]
            assert f"{crossing['sight_frames']} frames in sight" in result.info["why"]
            assert f"{crossing['along']:.1f} of {crossing['length']:.1f} units" in result.info["why"]
        assert game.journey.sight.failed and run(game, wait(110), budget_frames=110).success


def test_cannon_eye_and_one_map_across_replans(tmp_path):
    cannon = (1.2, 4.08, -19.1)
    actors = [GUARD, ("GuardianBeamCannon", *cannon), (MOSS, 20, 0, -20),
              ("Enemy_Other_Guardian", 10, 0, -10), (MOSS, 0, 0, 15, 0), (MOSS, -15, 0, -75)]
    with scene(tmp_path, actors=actors, detour=True) as game:
        game.step(0)
        route = Route(game, 15, 0, goal_y=0)
        observer = StateObserver(radius=100)
        with patch.object(game, "ray_batch", wraps=game.ray_batch) as batch:
            for step in (0, 6, 24):
                if step:
                    game.stick("l", -1, 0, step)
                    game.step(step)
                snapshot = observer.read(game)
                route.observe(snapshot, [])
                route.path(snapshot.link.position, snapshot.link.game_frame)
                assert batch.call_count == 3  # terrain, then one map per body
        assert route.watch.guards == {(0, 0, -20): cannon, (20, 0, -20): (20, 3.9, -20)}
        for call, eye in zip(batch.call_args_list[1:], route.watch.guards.values()):
            rays, = call.args
            for start, _ in rays:
                assert start[1] == eye[1]
                assert math.dist(start[::2], eye[::2]) == pytest.approx(1)


def test_first_guardian_sighting_surveys_the_whole_group_once(tmp_path):
    # At the first 100-unit sighting the last body is still 156 units
    # away. The actors had not loaded at journey start.
    bodies = [(0, 0, -64), (42, 0, -64), (66, 0, -64)]
    cannons = [(x + 1, 4, z + 0.5) for x, _, z in bodies]
    actors = [(MOSS, *body) for body in bodies] + [("GuardianBeamCannon", *eye) for eye in cannons]
    with scene(tmp_path, start=(-110, 0, 0), actors=actors, opening=None, detour=True) as game:
        nearby = game.nearby
        scans = []

        def streaming(radius, limit):
            scans.append((game.pos()["x"], radius, limit))
            return {"actors": []} if len(scans) == 1 else nearby(radius, limit)

        with patch.object(game, "nearby", streaming), patch.object(Region, "build", wraps=Region.build) as build:
            for _ in range(4):
                result = run(game, go_to(60, 0), budget_frames=200)
                assert game.journey.sight.guardians == dict(zip(bodies, cannons))
                assert build.call_count == 1
                if result.success:
                    break
            assert result.success and len(scans) == 2
            assert -78 < scans[-1][0] < -72 and scans[-1][1] >= 150 and scans[-1][2] == 256


def test_guardian_is_never_the_implicit_fight_target(tmp_path):
    with scene(tmp_path, start=(0, 0, -18), opening=None) as game:
        game.data(f"give {AXE}")
        result = run(game, fight(), budget_frames=20)
        assert result.reason == "no target" and result.frames == 0
        session = Session(game, tmp_path, {"step": 30})
        session.start()
        try:
            assert MOSS in session.observe()["text"]
            assert session.act("fight", {}, 1)["reason"] == "no target"
        finally:
            session.close("test")
    with scene(tmp_path, actors=[GUARD, ("Enemy_Bokoblin_Junior", 16, 0, 0)]) as game:
        game.data(f"give {AXE}")
        assert run(game, fight(), budget_frames=4).info["enemy"] == 2


def court(root, opening=7, start=-50, **options):
    # A narrow causeway enters the walled court. The gap half way to the
    # causeway exposes twice its width. The raised east court is in shadow.
    boxes = [[-120, -70, -1.5, 80, 0, 1.5], [-90, 0, -10, -opening / 2, 7, -9.9],
             [opening / 2, 0, -10, 90, 7, -9.9], [16, 0, -1.5, 80, 5, 1.5]]
    wall = dict(start=(start, 0, 0), floor=-14, boxes=boxes, actors=[GUARD], inward=(1, 0), **options)
    return Game(fake_config(root, step=30, extra_env=dict(BOTW_FAKE_WALL=json.dumps(wall))))


@pytest.mark.parametrize("delay", range(0, 41, 2))
def test_turning_guardian_at_delayed_court_starts(tmp_path, delay):
    with court(tmp_path, guardian_turn=dict(radius=0.85, period=91)) as game:
        game.data("set god_mode false")
        game.step(0)
        if delay:
            game.step(delay)
        trace = []
        skill = go_to(40, 0, 5, arrival=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=1500)
        assert result.success, (result.reason, result.info)
        assert result.snapshot.link.life == 12 and 0 < result.info["guardian_sight_frames"] <= 80
        runs = [r for r in trace if r.get("outcome") == "run to cover"]
        assert runs and runs[-1]["eyes"] != trace[0]["eyes"]
        for r in trace:
            if r.get("outcome") == "in cover":
                assert r["margin"] >= 1.5


def test_fresh_run_finds_rest_beside_a_chain_on_the_shadow_boundary(tmp_path):
    # As at the far end of the Ja Baij crossing, the first hidden cell
    # and the next one along the wall are both too close to the edge.
    with scene(tmp_path, opening=7, start=(-10, 0, 0)) as game:
        game.step(0)
        link = StateObserver(radius=100).read(game).link
        watch = GuardianWatch(game, (8, 2), 0)
        watch._scan(link.position, 100)
        m = watch.memory
        m.region = Region.build(game, link.position, watch.goal, 0, watch.guards)
        m.chain = tuple((x, 0, 0) for x in range(-8, 10, 2)) + ((8, 0, 2),)
        watch.exposed_points = m.region.seen.keys()
        assert not any(watch.sheltered(p) for p in m.chain)
        ctx = SimpleNamespace(link=link, walking_water=lambda: None, game=game, skill=SimpleNamespace(trace=None))
        path = watch._survey_leg(ctx)
        assert path[:-1] == m.chain[:-1] and path[-1][0] >= 8.4
        assert watch.sheltered(path[-1])
        assert watch.start(ctx, path, surveyed=True)
        assert m.chain[watch.exit_index] == (8, 0, 2)


def test_guardian_crossing_near_a_cliff_allows_a_run_but_cannot_rely_on_a_sprint(tmp_path):
    with scene(tmp_path, drop=70) as game:
        result, rows, trace = journey(tmp_path, game)
        assert result.success and any(t.get("outcome") == "run to cover" for t in trace)
        assert not any(row["sprinting"] for row in rows)
    with scene(tmp_path, drop=70, opening=13.5, stamina=1600) as game:
        result, rows, trace = journey(tmp_path, game)
        assert result.reason == "no route" and result.snapshot.link.life == 12
        assert not any(row["sprinting"] for row in rows)
        assert any(t.get("outcome") == "unsafe run near an edge" for t in trace)


@pytest.mark.parametrize("budget", [180, 230, 300, 1500])
def test_committed_chain_across_fourteen_units_and_up_a_hidden_wall(tmp_path, budget):
    trace = []
    with court(tmp_path) as game, Recorder(tmp_path, {"step": 30}) as log:
        game.data("set god_mode false")
        with patch.object(Region, "build", wraps=Region.build) as build:
            for i in range(5):
                skill = go_to(40, 0, 5, arrival=1)
                skill.trace = trace.append
                result = run(game, skill, budget_frames=budget, recorder=log)
                memory = game.journey.sight
                if i == 0:
                    chain = memory.chain
                    if budget == 230:
                        assert result.frames > budget and 8.4 < result.snapshot.link.position[0] < 9
                assert build.call_count == memory.searches == 1 and memory.chain is chain
                assert result.snapshot.link.life == 12 and result.snapshot.link.mode == "ground"
                if result.success:
                    break
                assert result.reason == "budget"
            assert result.success and (i >= 1 if budget < 1500 else i == 0)
    rows = load_run(log.run_dir)["steps"]
    assert any(r["mode"] == "climb" and r["position"][0] > 15 for r in rows)
    assert not any(r["sprinting"] for r in rows)
    assert [t["outcome"] for t in trace if "outcome" in t] == ["run to cover", "in cover"]
    assert 50 <= max(t.get("guardian_sight_frames", 0) for t in trace) <= 56
    indices = [t["chain_index"] for t in trace if "chain_index" in t]
    assert indices == sorted(indices)


@pytest.mark.parametrize("start", [-50, -110])
def test_no_regional_chain_reports_shortest_crossing_before_moving(tmp_path, start):
    # The far start requires looking along the route beyond the normal snapshot.
    with court(tmp_path, opening=14, start=start) as game:
        game.data("set god_mode false")
        result = run(game, go_to(40, 0, 5), budget_frames=300)
        assert result.reason == "no route" and result.frames == 0
        assert result.info["why"] == "Guardian sight: shortest crossing needs 94 frames in the open, limit 80"
        assert result.snapshot.link.position == (start, 0, 0) and result.snapshot.link.life == 12


def test_sight_only_resets_after_forty_hidden_frames(tmp_path):
    with scene(tmp_path) as game:
        game.step(0)
        watch = GuardianWatch(game, (15, 0), 0)

        def measure(frame, x):
            link = LinkState((x, 0, 0), frame)
            enemy = Thing("enemy", MOSS, 1, (-x, 0, -20), 20, 500)
            watch.observe(Snapshot(link, (1, 0, 0), (enemy,)))
            return watch.frames

        assert measure(0, 0) == 0 and measure(30, 0) == 30
        assert watch.guards == {(0, 0, -20): (0, 3.9, -20)}  # no cannon in this snapshot
        measure(31, -10)
        assert measure(70, -10) > 0
        assert measure(71, 0) > 30
        measure(72, -10)
        assert measure(112, -10) == 0


@pytest.mark.parametrize("budget,actors", [(300, ()), (7400, ()), (300, (GUARD,))])
def test_pacing_stops_even_across_action_budgets(tmp_path, budget, actors):
    steer = walk.steer_toward

    def pacing(game, x, z, **options):
        side = 1 if game.step_status()["game_frame"] % 128 < 64 else -1
        steer(game, -15, side * 20, **options)

    with scene(tmp_path, actors=actors, detour=True) as game, patch.object(walk, "steer_toward", pacing):
        total = 0
        for _ in range(3):
            result = run(game, go_to(15, 0), budget_frames=budget)
            total += result.frames
            if result.reason != "budget":
                break
        assert result.reason == "no route" and result.info["why"] == "no progress"
        assert result.info["best_distance"] == pytest.approx(30) and 600 <= total < 608

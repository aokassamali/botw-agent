"""Cross-feature regressions for journeys, damage and waypoint attempts."""

import json
import math
from unittest.mock import Mock, patch

import pytest

from botw.fake_game import fake_config
from botw.fake_skills import AXE, ENEMY
from botw.game import Game, Ground
from botw.skills import run
from botw.skills import eval as evaluation
from botw.skills.hazards import ColdExposure
from botw.skills.navigation import Journey, Route
from botw.skills.scripted import GoTo
from botw.state import LinkState, Snapshot, StateObserver


def scene(root, start=(0, 0, 0), floor=0, boxes=(), actors=()):
    wall = dict(start=start, floor=floor, boxes=boxes, actors=actors, inward=(1, 0))
    return Game(fake_config(root, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)}))


def traced(game, *goal, budget=800, **options):
    records = []
    skill = GoTo(*goal)
    skill.trace = records.append
    result = run(game, skill, budget_frames=budget, **options)
    json.dumps(records, allow_nan=False)
    return result, records


def test_east_path_can_descend_from_the_rock_in_the_hollow(tmp_path):
    top = (-823.26, 204.39, 1846.17)
    foot = (-822.91, 196.05, 1846.72)
    goal = (-800, 1800)
    boxes = [[-824.4, 193.5, 1845, -822.2, 204.39, 1847.3],
             [-824.4, 193.5, 1842, -822.2, 195.41, 1845]]
    actors = [(ENEMY, -839, 193.5, 1812)]
    with scene(tmp_path, top, 193.5, boxes, actors) as game:
        game.step(0)
        # Resume on top with the grip that established the memory in the live trace.
        route = Route(game, *goal)
        Journey.resume(route, None, top)
        route.walking.footing(foot, "climb", 0, goal)
        game.journey.pause(top)
        result, records = traced(game, *goal)
        assert result.success and result.snapshot.link.life == 12
        first = records[0]
        assert first["relaxed"] == ["climbed out"]
        assert len(first["grids"]) == 3
        assert first["path"][0][1] == pytest.approx(195.41)
        assert first["via_after"][1] < top[2]
        assert game.journey.walking.drops


def corridor():
    game = Mock()
    game.config.step = 20

    def scan(n, spacing, **kw):
        heights = [[None] * n for _ in range(n)]
        heights[n // 2] = [0] * n
        return Ground(0, 0, 0, n, spacing, heights)

    game.ground.side_effect = scan
    return Route(game, 38, 0, arrival=1)


def test_preferences_relax_in_order_without_mutating_memories_or_rescanning():
    route = corridor()
    route.walking.drops = [((0, 8, 0), (0, 0, 0), "no progress after drop")]
    route.obstacles[2.5, 0] = 90
    route.walking.mark((2, 0))
    route.block_wall((0, 0, 0), (1, 0))
    route.walking.edges[2, 0, 0] = 24
    route.rejected[8, 0] = 90
    path = route.path((0, 0, 0), 0, enemies=[(15, 10)])
    assert path[-1] == (37.5, 0, 0)
    assert route.relaxed == ["no progress after drop", "obstacles", "objects", "failed walls",
                             "remembered edges", "rejected vias", "enemy avoidance"]
    assert route.walking.objects and route.failed_walls and route.walking.edges
    assert route.game.ground.call_count == 3
    assert all(math.dist(point[::2], (15, 10)) >= 8 for point in path)


def test_older_wall_memory_goes_before_a_newer_stall():
    route = corridor()
    route.block_wall((0, 0, 0), (1, 0))
    assert route.path((0, 0, 0), 0)
    assert route.relaxed == ["failed walls"]
    route.obstacles[2.5, 0] = 90
    assert route.path((0, 0, 0), 1)
    assert route.relaxed == ["failed walls", "obstacles"]


@pytest.mark.parametrize("drop,allowed", [(12, True), (20, True), (20.01, False), (None, False)])
def test_last_search_still_requires_a_safe_floor(drop, allowed):
    route = corridor()
    scan = route.game.ground.side_effect

    def bank(*args, **kwargs):
        grid = scan(*args, **kwargs)
        grid.heights[16][17:] = [None if drop is None else -drop] * 16
        return grid

    route.game.ground.side_effect = bank
    path = route.path((0, 0, 0), 0)
    assert bool(path) == allowed


@pytest.mark.parametrize("height", [12, 20])
def test_only_exit_to_a_known_floor_keeps_full_life(tmp_path, height):
    with scene(tmp_path, (0, height, 0), boxes=[[-2, 0, -2, 2, height, 2]]) as game:
        game.data("set god_mode false")
        result, trace = traced(game, 20, 0)
        assert result.success and result.snapshot.link.life == 12
        assert "descent checks" in trace[0]["relaxed"]


def test_no_route_retraces_approach_once_and_scans_again(tmp_path):
    with scene(tmp_path) as game:
        scan = game.ground
        blocked = None
        cleared = False

        def blind(*args, **kwargs):
            nonlocal blocked, cleared
            grid = scan(*args, **kwargs)
            if blocked is None and grid.x > 10:
                blocked = grid.x
            if blocked is not None and blocked - grid.x > 9:
                cleared = True
            if blocked is not None and not cleared:
                grid.heights = [[None] * grid.n for _ in range(grid.n)]
            return grid

        with patch.object(game, "ground", blind):
            result, records = traced(game, 36, 0)
        assert cleared and result.success
        assert sum(r.get("outcome") == "back off and replan" for r in records) == 1


def winter(root, boundary):
    regions = [[boundary, -100, 500, 100]]
    return Game(fake_config(root, extra_env=dict(BOTW_FAKE_SCENE="flat", BOTW_FAKE_NO_ENEMY="1",
                                                 BOTW_FAKE_COLD_REGIONS=json.dumps(regions))))


def test_reprice_a_long_cold_visit_and_keep_the_last_four_quarters():
    exposure = ColdExposure(since=0)
    link = LinkState((0, 0, 0), 100, life=6, temperature=-2)
    assert exposure.affordable(link, 70)
    assert not exposure.affordable(link, 120)
    link = LinkState((0, 0, 0), 100, life=8, temperature=-2)
    assert exposure.affordable(link, 120)


def test_missing_event_temperature_does_not_turn_a_hit_into_a_cold_tick():
    exposure = ColdExposure()
    warm = LinkState((0, 0, 0), 0, life=12, temperature=14)
    event = LinkState((0, 0, 0), 8, life=10, event="Demo048_0")
    exposure.observe(Snapshot(warm, (1, 0, 0)))
    assert exposure.observe(Snapshot(event, (1, 0, 0)), warm, 2) == 0


def test_low_life_refuses_even_a_dashing_finish_in_the_cold(tmp_path):
    with winter(tmp_path, 20) as game:
        game.step(0)
        game.data("life 4")
        game.step(1)
        result, _ = traced(game, 48, 0)
        assert result.reason == "hazard" and result.info["why"] == "too cold to continue"
        assert result.snapshot.link.position[0] < 20 and not result.snapshot.link.cold
        assert result.snapshot.link.life == 4 and result.info["cold_damage"] == 0


def test_damage_on_a_slow_cold_exit_uses_the_reserve_and_survives_calls(tmp_path):
    with winter(tmp_path, 0) as game:
        game.step(0)
        game.data("life 6")
        game.step(1)
        stick = game.stick

        def stuck(side, x, y, frames=None):
            if game.state()["life"] == 6:
                x = y = 0
            return stick(side, x, y, frames)

        with patch.object(game, "stick", stuck):
            result, records = traced(game, 120, 0)
        assert result.reason == "hazard" and result.info["why"] == "too cold to continue"
        assert result.snapshot.link.life == 4 and not result.snapshot.link.cold
        assert result.info["cold_damage"] == 2 and any(r.get("cold_hit") == 2 for r in records)
        again = run(game, GoTo(120, 0), budget_frames=100)
        assert again.info["cold_damage"] == 2
        assert again.snapshot.link.life == 4 and not again.snapshot.link.cold
        # The next approach skirts the old contact instead of probing
        # the same cold point with only the reserve left.
        assert abs(again.snapshot.link.position[2]) >= 20


def test_brief_graze_of_warm_ground_does_not_reset_the_clock(tmp_path):
    with winter(tmp_path, 0) as game:
        game.step(0)
        game.step(200)
        game.stick("l", 1, 0, 1)
        game.step(10)
        game.stick("l", -1, 0, 1)
        game.step(8)
        assert game.state()["life"] == 10


def test_immobilized_cold_retreat_cannot_spend_the_last_heart(tmp_path):
    with winter(tmp_path, 0) as game:
        game.step(0)
        game.data("life 6")
        game.step(1)
        with patch.object(game, "stick", return_value=None):
            result, records = traced(game, 120, 0, budget=40)
    assert result.reason == "hazard" and result.info["why"] == "too cold to continue"
    assert result.info["cold_exit_blocked"] and result.info["cold_damage"] == 2
    assert result.snapshot.link.life == 4 and result.snapshot.link.cold
    assert any(r.get("phase") == "cold retreat" for r in records)


class Hit(StateObserver):
    def __init__(self, at):
        super().__init__()
        self.at = at

    def read(self, game, **options):
        snapshot = super().read(game, **options)
        if self.at and self.at(snapshot.link):
            self.at = None
            game.data("life 8")
        return snapshot


def test_hit_on_the_ground_stops_even_on_the_last_stride(tmp_path):
    with scene(tmp_path, actors=[(ENEMY, -9, 0, 0), (ENEMY, -3, 0, 0, 0)]) as game:
        result, _ = traced(game, 40, 0, budget=8, observer=Hit(lambda link: True))
    assert result.frames == 8 and result.reason == "no route"
    info = result.info
    assert info["why"] == "hurt" and info["hits"] == [dict(frame=8, quarters=4)]
    assert (info["life_before"], info["life_after"], info["life_lost"]) == (12, 8, 4)
    assert info["enemies"] == [dict(id=1, distance=next(t.distance for t in result.snapshot.things if t.id == 1))]
    assert info["cold_damage"] == 0


@pytest.mark.parametrize("pitch", [False, True])
@pytest.mark.parametrize("hit_at,expected", [(3, 0), (14, 18)])
def test_hit_on_a_wall_exits_at_nearer_end(tmp_path, hit_at, expected, pitch):
    boxes = ([[10, 0, -40, 100, 38, 40], [6, 0, -4, 12, 18, 4]] if pitch
             else [[6, 0, -40, 100, 18, 40]])
    goal = (18, 0, 38) if pitch else (30, 0, 18)
    with scene(tmp_path, boxes=boxes) as game:
        result, trace = traced(game, *goal, budget=120 if pitch else 800, observer=Hit(
            lambda link: link.mode == "climb" and link.position[1] >= hit_at))
        if pitch:
            again, _ = traced(game, *goal, budget=2000)
            assert again.success
    assert result.reason == "no route" and result.info["why"] == "hurt"
    assert result.snapshot.link.mode == "ground" and result.snapshot.link.position[1] == expected
    assert result.snapshot.link.position[0] < 8
    assert result.info["life_lost"] == 4
    assert any(r.get("phase") == ("pitch" if pitch else "climb") and r.get("lost") == 4 for r in trace)
    frames = [r["action_frame"] for r in trace] + [result.frames]
    assert max(b - a for a, b in zip(frames, frames[1:])) <= 68


def test_hurt_during_guardian_crossing_stops_at_first_ground_reading(tmp_path):
    boxes = [[-100, -70, -3, 100, 0, 3],
             [-100, 0, -10, -1.5, 6, -9.9], [1.5, 0, -10, 100, 6, -9.9]]
    actors = [("Enemy_Guardian_A_Fixed_Moss", 0, 0, -20)]
    with scene(tmp_path, (-15, 0, 0), -70, boxes, actors) as game:
        result, trace = traced(game, 15, 0, 0, observer=Hit(lambda link: link.position[0] > -2))
    assert result.reason == "no route" and result.info["why"] == "hurt"
    assert result.info["hits"] == [dict(frame=result.frames, quarters=4)]
    assert trace[-1]["phase"] == "Guardian crossing"


@pytest.mark.parametrize("fight,limit,life,reason", [
    (True, 600, 10, "success"), (False, 600, 10, "no route"),
    (True, 600, 4, "low life"), (True, 40, 10, "budget"),
])
def test_waypoint_shares_one_limit_across_real_skills(tmp_path, fight, limit, life, reason):
    config = fake_config(tmp_path, extra_env={"BOTW_FAKE_SCENE": "skills"})
    with Game(config) as game:
        game.step(0)
        game.data(f"give {AXE}")
        game.data(f"life {life}")
        calls = []

        def attempt(game, skill, **options):
            assert options["budget_frames"] == limit - sum(n for _, n in calls)
            result = run(game, skill, **options)
            calls.append((skill.name, result.active_frames))
            return result

        with patch.object(evaluation, "run", attempt):
            result, spent, count = evaluation._waypoint(game, (26, 0, None), limit, None,
                                                         StateObserver(), None, fight)
        assert result.reason == reason
        assert count == int(fight) and spent == sum(n for _, n in calls) <= limit
        if result.success:
            assert [name for name, _ in calls] == ["go_to", "fight", "go_to"]
        if reason == "budget":
            assert spent == limit


def test_no_fights_cli(tmp_path):
    with patch.object(evaluation, "evaluate", return_value=None) as evaluate:
        assert evaluation.main(["--fake", "--root", str(tmp_path), "--no-fights", "--only", "waypoints"]) == 0
        assert evaluate.call_args.kwargs["fight"] is False

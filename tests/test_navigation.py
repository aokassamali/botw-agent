"""Synthetic scans for the two route searches and the memory shared across scans."""

import math
from unittest.mock import Mock

import pytest

from botw.game import Ground
from botw.skills.guardian_map import Region
from botw.skills.hazards import Hazards
from botw.skills.navigation import MAX_SPIKES, Journey, Route, Swim
from botw.skills.planner import plan, plan_coarse
from botw.state import LinkState, Snapshot


def flat(spacing=2.5, x=0, height=0):
    return Ground(x, height, 0, 33, spacing, [[height] * 33 for _ in range(33)])


def route_to(x, *, arrival=3):
    game = Mock()
    game.config.step = 20
    game.ground.side_effect = lambda n, spacing, **kwargs: flat(spacing)
    return Route(game, x, 0, arrival=arrival)


@pytest.mark.parametrize("height", [4.7, 6, 8, 9, 9.5])
def test_drop_from_stranded_start(height):
    grid = flat()
    grid.heights[16][16] = height
    assert bool(plan(grid, 5, 0)) == (height <= 9)
    # The coarse search always uses three spacings, even when stranded.
    assert bool(plan_coarse(grid, 5, 0)) == (height <= 7.5)


def test_escape_drop_only_on_first_step_without_another_exit():
    grid = Ground(0, 0, 0, 7, 1, [[None] * 7 for _ in range(7)])
    grid.heights[3][2:] = [0, 0, -6, -13, -13]
    assert plan(grid, 3, 0) == [(1, -6, 0)]  # six is legal, the next seven is not
    grid.heights[3][4] = -7
    assert plan(grid, 3, 0) == []  # a safe step to the left prevents the shortcut
    assert plan(grid, 3, 0, blocked={(2, 3)})[-1] == (3, -13, 0)


def test_drop_to_open_ground_is_usable_but_a_wall_beyond_the_local_scan_is_not():
    route = route_to(90)

    def scan(n, spacing, **kwargs):
        grid = flat(spacing)
        for j, row in enumerate(grid.heights):
            for i in range(n):
                x, _ = grid.point(i, j)
                if 13 <= x < end:
                    row[i] = -6 if x <= 17 else -12
        return grid

    route.game.ground.side_effect = scan
    end = 120
    assert route.path((0, 0, 0), 0)[-1][1] == -12
    end = 48
    path = route.path((0, 0, 0), 80)
    assert all(y == 0 for _, y, _ in path)


def test_climbing_out_rules_out_repeating_the_descent_on_the_next_call():
    route = route_to(20)
    game = route.game
    game.journey = None
    lip, foot = (0, 0, 0), (5, -6, 0)
    Journey.resume(route, None, foot)
    memory = route.walking
    for frame, point, mode in [(0, foot, "ground"), (4, foot, "climb"), (165, (1, -0.1, 0), "air")]:
        assert not memory.footing(point, mode, frame, route.goal)
    assert memory.footing(lip, "ground", 173, route.goal)
    game.journey.pause(lip)
    route = Route(game, 20, 0)
    Journey.resume(route, None, lip)
    assert route.walking.drops == [(lip, foot, "climbed out")]
    for spacing in (2.5, 8):
        grid = flat(spacing)
        for row in grid.heights:
            row[17:] = [-6] * 16
        assert (17, 16) in route.walking.low_ground(grid)
        assert (16, 16) not in route.walking.low_ground(grid)
    grid = flat()
    for row in grid.heights:
        row[18:] = [-6] * 15
    game.ground.return_value = grid
    game.ground.side_effect = None
    path = route.path(lip, 0)
    assert path[-1] == (20, -6, 0)
    entries = [b for a, b in zip([lip, *path], path) if a[1] > b[1]]
    assert len(entries) == 1 and math.dist(entries[0][::2], foot[::2]) > 10


def test_ramp_can_enter_the_same_floor_as_a_failed_drop():
    route = route_to(30, arrival=1)
    grid = flat()
    grid.heights = [[None] * grid.n for _ in range(grid.n)]
    grid.heights[16][16:] = [0, 0] + [-6] * 15
    for j in range(17, 21):
        grid.heights[j][16] = -1.5 * (j - 16)
        grid.heights[j][18] = -6
    grid.heights[20][17] = -6
    route.game.ground.side_effect = [grid, grid]
    lip, foot = (0, 0, 0), (5, -6, 0)
    route.walking.drops = [(lip, foot, "climbed out")]
    path = route.path(lip, 0)
    assert path[-1] == (30, -6, 0) and foot in path
    assert all(abs(a[1] - b[1]) <= 1.5 for a, b in zip([lip, *path], path))


def test_drop_without_ground_progress_is_marked_at_the_original_lip_after_200_frames():
    route = route_to(20)
    memory = route.walking
    lip, bottom = (0, 0, 0), (-3, -12, 0)
    for frame, point, mode in [(80, lip, "ground"), (84, (1, -3, 0), "ground"),
                               (90, (2, -7, 0), "air"), (114, bottom, "ground"), (289, bottom, "ground")]:
        assert not memory.footing(point, mode, frame, route.goal)
    assert memory.footing(bottom, "ground", 290, route.goal)
    assert memory.drops == [(lip, bottom, "no progress after drop")]
    assert not memory.footing(bottom, "ground", 500, route.goal)


def test_tower_site_steps_and_a_brief_grip_do_not_close_the_floor():
    memory = route_to(-568.7).walking
    goal = (-568.7, 1697.4)
    # A total 6.25 down, but the individual drops and grip are small.
    readings = [
        (0, (-571.39, 183.88, 1707.01), "ground"),
        (12, (-574.2, 181.7, 1708.8), "ground"),
        (24, (-576.7, 180.3, 1706.3), "ground"),
        (28, (-577.0, 179.7, 1705.8), "air"),
        (40, (-578.40, 177.63, 1704.48), "ground"),
        (44, (-578.4, 177.7, 1704.5), "climb"),
        (72, (-578.0, 178.8, 1705.3), "air"),
        (80, (-577.6, 179.9, 1708.6), "ground"),
        (256, (-574.6, 181.2, 1709.4), "ground"),
    ]
    for frame, position, mode in readings:
        assert not memory.footing(position, mode, frame, goal)
    assert not memory.drops and not memory.pending_drop


def test_drop_progress_follows_the_route_even_when_a_detour_leads_away():
    route = route_to(20)
    memory = route.walking
    lip, bottom = (0, 0, 0), (-3, -8, 0)
    path = [bottom, (-3, -8, 10), (20, -8, 10)]
    memory.footing(lip, "ground", 0, route.goal)
    memory.footing((-1, -4, 0), "air", 8, route.goal, path)
    path.clear()  # The walker discards the previous plan in the air.
    for frame in (24, 240):
        assert not memory.footing(bottom, "ground", frame, route.goal)
    assert not memory.drops and not memory.pending_drop


def test_drop_to_within_arrival_counts_even_when_the_exact_goal_cell_is_blocked():
    route = route_to(12, arrival=5)
    grid = flat()
    for row in grid.heights:
        row[18:] = [-6, -6] + [None] * 13
    route.game.ground.side_effect = [grid, grid]
    path = route.path((0, 0, 0), 0)
    assert path[-1] == (7.5, -6, 0)


def test_a_walkable_slope_and_short_steps_are_reversible_without_a_known_exit():
    route = route_to(20, arrival=1)
    grid = flat()
    for row in grid.heights:
        row[17:] = [-1.5, -4.5, -6, -7.5] + [None] * 12
    route.game.ground.side_effect = lambda n, spacing, **kw: grid if spacing == 2.5 else flat(8)
    route.walking.drops = [((0, 0, 0), (7.5, -6, 0), "climbed out")]
    # The current samples have a ramp beside the old grip, even though
    # the rest of the way to the destination is not yet visible.
    path = route.path((0, 0, 0), 0)
    assert path[-1] == (10, -7.5, 0)


def test_large_drop_and_delayed_life_change_are_a_landing():
    hazards = Hazards((200, 0), 20)
    for frame, y, life in [(0, 7, 12), (8, 0, 12), (16, 0, 10)]:
        link = LinkState((0, y, 0), frame, life=life)
        assert not hazards.update(Snapshot(link, (1, 0, 0)), 200)
    assert not hazards.active


def test_spikes_survive_a_shifted_scan_and_exclude_missing_neighbours():
    route = route_to(21)
    first = flat()
    for i in (12, 20):
        first.heights[16][i] = 2
        first.heights[15][i - 1:i + 1] = [None, None]
    first.heights[15][13] = None  # only five lower neighbours on the left
    second = flat(x=1)
    route.game.ground.side_effect = [first, first, second, second]
    route.path((0, 0, 0), 0)
    assert route.spikes == {(10, 0)}
    path = route.path((1, 0, 0), 32)
    assert path[-1] == (21, 0, 0) and (11, 0, 0) not in path
    assert any(z for x, y, z in path)

    # A remembered spike underneath Link must even allow a sub-cell step.
    route.game.ground.side_effect = [flat(x=20), flat(x=20)]
    route.spikes.add((20, 0))
    assert route.path((20, 0, 0), 64) == [(21, 0, 0)]


def test_subcell_scan_shifts_deduplicate_and_bound_spikes(monkeypatch):
    route = route_to(21)
    for i in range(8):
        grid = flat(x=i / 20)
        grid.heights[16][20] = 3
        route.game.ground.side_effect = [grid, grid]
        route.path((grid.x, 0, 0), i)
    assert route.spikes == {(10, 0)}
    monkeypatch.setattr("botw.skills.navigation._spikes",
                        lambda grid: ((x, z) for x in range(-40, 41) for z in range(10, 20)))
    route.game.ground.side_effect = [flat(), flat()]
    route.path((0, 0, 0), 32)
    assert len(route.spikes) == MAX_SPIKES and (10, 0) in route.spikes


def test_local_scan_missing_end_of_covered_leg_keeps_the_surveyed_chain():
    route = route_to(20)
    memory = route.watch.memory
    memory.guardians[(0, 0, -20)] = (0, 3.9, -20)
    memory.region = Region((0, 0, 20, 0), {(x, 0): 0 for x in range(0, 21, 2)}, {})
    grid = flat()
    for row in grid.heights:
        row[19:] = [None] * 14  # The local scan can see only the first five units.
    route.game.ground.side_effect = [grid, grid]
    assert route.path((0, 0, 0), 0) == [(2, 0, 0)]
    assert memory.searches == 1 and memory.chain[-1] == (18, 0, 0)
    assert not memory.failed


@pytest.mark.parametrize("spacing,search", [(2.5, plan), (8, plan_coarse)])
def test_one_swim_floods_basin_and_allows_shortest_exit(spacing, search):
    grid = flat(spacing, height=2.5)
    basin = {(i, j) for i in range(16, 23) for j in range(13, 20)}
    for i, j in basin:
        grid.heights[j][i] = 0
    swim = Swim(1.5, {grid.point(20, 16)})
    flooded = swim.flooded(grid)
    assert flooded == basin
    # Link is on the flooded western rim. Step out immediately, skirt the pond.
    goal = 10 * spacing
    path = search(grid, goal, 0, flooded=flooded)
    assert path[-1] == (goal, 2.5, 0)
    assert all(y == 2.5 for x, y, z in path)
    # From a dry centre there is no permission to enter, even on a one-cell path.
    grid.heights = [[None] * 33 for _ in range(33)]
    grid.heights[16][16:27] = [2.5] + [0] * 9 + [2.5]
    assert search(grid, goal, 0, flooded=swim.flooded(grid)) == []


def test_swims_have_separate_surfaces_and_flood_diagonally_from_any_seed():
    route = route_to(35)
    route.shore = (0, 0, 0)
    route.swim((5, 0.5, 0))
    route.swim((7.5, 2, 0))
    route.swim((10, 1.5, 0))
    route.observe(Snapshot(LinkState((0, 0, 0), 24), (0, 0, 1)), [])
    route.swim((-5, 0.5, 0))
    assert [s.surface for s in route.swims] == [2, 0.5]
    assert route.last_swim == (-5, 0)
    grid = flat(height=3)
    grid.heights[16][18] = None  # a seed stays wet even on a missing ray
    grid.heights[17][17] = 1.59
    grid.heights[18][16] = 1.6  # exactly W - 0.4 is dry
    grid.heights[16][13] = 1
    assert route._terrain(grid, [])["flooded"] == {(18, 16), (19, 16), (20, 16), (17, 17), (14, 16)}
    assert Swim(4, {(40.1, 0)}).flooded(grid) == set()  # outside but rounds to the edge


def test_route_blocks_water_in_both_searches():
    route = route_to(100)
    route.swims.append(Swim(1.5, {(20, 0)}))

    def scan(n, spacing, **kwargs):
        grid = flat(spacing, height=2.5)
        for j, row in enumerate(grid.heights):
            for i in range(n):
                x, z = grid.point(i, j)
                if 10 <= x <= 32 and abs(z) <= 17:
                    row[i] = 0
        return grid

    route.game.ground.side_effect = scan
    path = route.path((0, 2.5, 0), 0)
    assert abs(route.via[1]) > 17
    assert path and all(y == 2.5 for x, y, z in path)


@pytest.mark.parametrize("goal,enemy", [(40, 18), (100, 32)])
def test_enemy_detour_on_fine_and_coarse_scans(goal, enemy):
    route = route_to(goal, arrival=1)
    path = route.path((0, 0, 0), 0, enemies=[(enemy, 0)])
    assert path and min(math.hypot(x - enemy, z) for x, _, z in path + route.beyond) >= 18
    assert max(abs(z) for x, _, z in path) >= 18
    if goal == 40:
        assert path[-1] == (40, 0, 0)
        assert all(z == 0 for x, _, z in route.path((0, 0, 0), 32))  # enemy moved away
    else:
        assert abs(route.via[1]) >= 18


def test_enemy_disc_still_protects_goal_and_allows_escape_from_inside():
    route = route_to(40, arrival=5)
    grid = flat()
    assert (32, 16) in route._terrain(grid, [(39, 0)])["discs"]
    path = route.path((0, 0, 0), 0, enemies=[(39, 0)])
    assert path and all(math.hypot(x - 39, z) >= 8 for x, _, z in path)
    inside = route._terrain(grid, [(5, 0)])["discs"]
    assert (17, 16) in inside and (15, 16) not in inside


def test_moving_enemy_on_cached_waypoint_forces_an_early_coarse_scan():
    route = route_to(100)
    route.path((0, 0, 0), 0)
    assert route.via == (40, 0)
    path = route.path((0, 0, 0), 32, enemies=[(40, 0)])
    assert route.via != (40, 0) and not route.rejected
    assert min(math.hypot(x - 40, z) for x, y, z in path + route.beyond) >= 18


def test_enemy_avoidance_can_be_switched_off():
    route = route_to(100)
    route.avoid_enemies = False
    path = route.path((0, 0, 0), 0, enemies=[(20, 0), (60, 0)])
    assert (20, 0, 0) in path and all(z == 0 for x, y, z in path + route.beyond)


@pytest.mark.parametrize("enemy", [20, 25])  # blocked at the first step or partway down the passage
def test_enemies_in_only_passage_keep_eight_units_even_on_last_retry(enemy):
    route = route_to(40, arrival=1)

    def corridor(n, spacing, **kwargs):
        grid = flat(spacing)
        for j in range(n):
            if j != 16:
                grid.heights[j] = [None] * n
        return grid

    route.game.ground.side_effect = corridor
    path = route.path((0, 0, 0), 0, enemies=[(enemy, 0)])
    assert path and all(x <= enemy - 8 for x, y, z in path)
    assert route.game.ground.call_count == 3  # fine pair and wide, shared by all retries


def test_repeated_walk_failure_changes_the_next_calls_path():
    route = route_to(20)
    game = route.game
    game.journey = None
    start = (0, 0, 0)
    for _ in range(2):
        route = Route(game, 20, 0)
        Journey.resume(route, None, start)
        step = route.path(start, 0)[0]
        assert step == (2.5, 0, 0)
        route.stalled(32, step)
        game.journey.pause(start)
    route = Route(game, 20, 0)
    Journey.resume(route, None, start)
    assert route.path(start, 0)[0][2] != 0

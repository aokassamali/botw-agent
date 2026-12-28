"""Synthetic scans for the two route searches and the memory shared across scans."""

import math
from unittest.mock import Mock

import pytest

from botw.game import Ground
from botw.skills.hazards import Hazards
from botw.skills.navigation import Route, Swim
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


def test_enemy_disc_shrinks_at_goal_and_allows_escape_from_inside():
    route = route_to(40, arrival=5)
    grid = flat()
    assert not route._terrain(grid, [(39, 0)])["discs"]
    assert route.path((0, 0, 0), 0, enemies=[(39, 0)])[-1] == (40, 0, 0)
    # At distance 11 from the goal, the disc radius is exactly 11 - 5 - 1.
    discs = route._terrain(grid, [(29, 0)])["discs"]
    assert (29, 16) in discs and (30, 16) not in discs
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
def test_enemies_in_only_passage_get_a_retry_without_another_scan(enemy):
    route = route_to(40, arrival=1)
    grid = flat()
    for j in range(grid.n):
        if j != 16:
            grid.heights[j] = [None] * grid.n
    route.game.ground.side_effect = [grid, grid]
    path = route.path((0, 0, 0), 0, enemies=[(enemy, 0)])
    assert (enemy, 0, 0) in path and path[-1] == (40, 0, 0)
    assert route.game.ground.call_count == 2

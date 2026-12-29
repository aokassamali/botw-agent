"""Local A* for a square of vertical ray hits. All distances are in world units."""

import heapq
import math

from ..game import Ground
from .footing import DANGER_DROP


# Route choices for descents and the cost of climbing back out.
# The independent fall-damage threshold lives in footing.py.
MAX_DROP = 6.0
CHECK_DROP = 5.0
ESCAPE_DROP = 9.0
STAMINA_PER_UNIT = 35
WALK_GRADE = 0.6
DIRECTIONS = [(i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def pitch_reach(stamina):
    return 0.85 * stamina / STAMINA_PER_UNIT


def low_flats(grid):
    """Possible pond edges. Look for a flat local bottom beside a bank over 1.5 units high."""
    cells = set()
    for j, row in enumerate(grid.heights):
        for i, h in enumerate(row):
            if h is None:
                continue
            neighbours = [grid.heights[j + dj][i + di] for di, dj, _ in DIRECTIONS
                          if 0 <= i + di < grid.n and 0 <= j + dj < grid.n]
            levels = [v - h for v in neighbours if v is not None]
            if levels and min(levels) >= -0.35 and sum(v > 1.5 for v in levels) >= 2:
                cells.add((i, j))
    return cells


def hits_object(start, end, objects):
    """Test the entire edge. A thin trunk can lie between two free grid cells."""
    x, z = start
    a, b = end
    dx, dz = a - x, b - z
    for (u, v), radius in objects:
        t = ((u - x) * dx + (v - z) * dz) / (dx * dx + dz * dz)
        if t > 0 and math.hypot(x + min(1, t) * dx - u, z + min(1, t) * dz - v) < radius:
            return True
    return False


def plan(grid: Ground, x, z, *, blocked=(), max_stamina=1000, avoid=(),
         flooded=(), objects=(), sight=(), sight_limit=0, arrival=0, goal_y=None,
         failed_drops=(), old_spikes=(), relax_descent=False) -> list[tuple[float, float, float]]:
    """Return world (x,y,z) waypoints after the centre, or [] if no cell makes progress.

    Aim at the nearest point on this grid. When obstructed, prefer the closest
    reachable edge for a distant goal. A path may have multiple distinct climbs.
    Keep the amount already climbed in the search state, since a cheaper arrival
    halfway up a wall may have insufficient stamina to finish it.
    """
    return _search(grid, x, z, blocked, max_stamina, avoid, flooded, coarse=False, objects=objects,
                   sight=sight, sight_limit=sight_limit, arrival=arrival, goal_y=goal_y,
                   failed_drops=failed_drops, old_spikes=old_spikes, relax_descent=relax_descent)


def plan_coarse(grid: Ground, x, z, *, blocked=(), max_stamina=1000, avoid=(),
                flooded=(), failed_drops=()) -> list[tuple[float, float, float]]:
    """Find a broad corridor. Widely spaced rays hide walkable slopes and ledges.

    Treat changes of more than three times the ray spacing as walls. Penalise
    steep edges in either direction. The fine search checks the actual steps.
    """
    return _search(grid, x, z, blocked, max_stamina, avoid, flooded, coarse=True, failed_drops=failed_drops)


def subgoal(grid, path):
    """Pick the last point before the coarse path first leaves the fine scan's radius."""
    chosen = None
    for x, _, z in path:
        if math.hypot(x - grid.x, z - grid.z) > 40:
            break
        chosen = x, z
    return chosen


def climb_ahead(origin, path):
    """Distance to the next climb and its entire rise, even if it ends beyond the lookahead."""
    x, y, z = origin
    distance = rise = 0
    for px, py, pz in path:
        length = math.hypot(px - x, pz - z)
        if py - y > WALK_GRADE * length:
            rise += py - y
        elif rise:
            break
        else:
            distance += length
        x, y, z = px, py, pz
    return (distance, rise) if rise else (math.inf, 0)


def _search(grid, x, z, blocked, max_stamina, avoid, flooded, *, coarse, objects=(),
            sight=(), sight_limit=0, arrival=0, goal_y=None, failed_drops=(), old_spikes=(), relax_descent=False):
    n, s, mid = grid.n, grid.spacing, grid.n // 2
    max_drop = DANGER_DROP if relax_descent else MAX_DROP
    if coarse:
        max_drop = min(3 * s, DANGER_DROP)
    max_climb = pitch_reach(max_stamina)
    max_rise = min(max_climb, 3 * s) if coarse else max_climb
    heights = grid.heights
    if heights[mid][mid] is None:
        return []
    forbidden = set(blocked)
    if (mid, mid) not in flooded:
        forbidden.update(flooded)
    tx, tz = (x - grid.x) / s + mid, (z - grid.z) / s + mid
    outside = not grid.contains(x, z)
    goal = tuple(max(0, min(n - 1, round(v))) for v in (tx, tz))

    def distance(i, j):
        return s * math.hypot(i - tx, j - tz)

    def valid(i, j, y, drop=max_drop):
        h = heights[j][i]
        return ((i, j) not in forbidden and h is not None
                and -drop <= h - y <= max_rise)

    def can_step(i, j, di, dj, drop):
        a, b = i + di, j + dj
        y = heights[j][i]
        if not (0 <= a < n and 0 <= b < n and valid(a, b, y, drop)):
            return False
        if objects and hits_object(grid.point(i, j), grid.point(a, b), objects):
            return False
        # Check both halves of a diagonal. Only the edges from the start may
        # use the larger drop when stranded on top of a small object.
        if not (di and dj):
            return True
        if not (valid(a, j, y, drop) and valid(i, b, y, drop)
                and valid(a, b, heights[j][a]) and valid(a, b, heights[b][i])):
            return False
        # Do not hide a drop in a diagonal between two high cells. Walk
        # around the corner, or include the low step explicitly in the path.
        return coarse or min(y, heights[b][a]) - min(heights[j][a], heights[b][i]) <= CHECK_DROP

    # A shorter exposure can take a different exit from the same cell.
    # Keep its length until we reach cover, just as climbs need their rise.
    start = (mid, mid, 0, 0, 0)
    first_drop = max_drop
    if not coarse and not any(can_step(mid, mid, di, dj, max_drop) for di, dj, _ in DIRECTIONS):
        first_drop = ESCAPE_DROP
    cost, parent = {start: 0}, {}
    best = edge = start
    pending = [(distance(mid, mid), 0, start)]
    while pending:
        _, g, node = heapq.heappop(pending)
        if g != cost[node]:
            continue
        i, j, climbed, exposed, descended = node
        d = distance(i, j)
        y = heights[j][i]
        seen = (i, j) in sight
        if not seen:
            if (i, j) == goal or (arrival and d <= arrival and (goal_y is None or abs(y - goal_y) <= arrival)):
                best = node
                break
            if d < distance(*best[:2]) or best[:2] in sight:
                best = node
            if outside and (i in (0, n - 1) or j in (0, n - 1)) and d < distance(*edge[:2]):
                edge = node
        drop = first_drop if node == start else max_drop
        for di, dj, length in DIRECTIONS:
            if not can_step(i, j, di, dj, drop):
                continue
            a, b = i + di, j + dj
            rise = heights[b][a] - y
            walk = length * s
            climb = climbed + rise if rise > WALK_GRADE * walk else 0
            if climb > max_climb:
                continue
            # A ramp can lead to the same floor as a failed drop. Reject
            # only a descent that would take a sustained climb to reverse.
            descent = 0
            if failed_drops and -rise > WALK_GRADE * walk:
                descent = descended - rise
                if descent > CHECK_DROP and (a, b) in failed_drops:
                    continue
            run = 0
            if sight:
                visible = (a, b) in sight
                if seen or visible:
                    # Charge half an edge at each boundary. No stops to
                    # climb, jump or recover stamina between covers.
                    run = exposed + (walk if seen and visible else walk / 2)
                    if run > sight_limit or abs(rise) > WALK_GRADE * walk:
                        continue
                elif di and dj and ((a, j) in sight or (i, b) in sight):
                    continue  # Do not cut an exposed corner between hidden cells.
                if not visible:
                    run = 0
            nxt = (a, b, climb, run, descent)
            steep = abs(rise) > WALK_GRADE * walk if coarse else climb > 0
            score = g + walk + abs(rise) * (10 if steep else 0.6)
            if (a, b) in old_spikes:
                score += 2 * s  # Prefer a sidestep past a possible thin object.
            if run:
                score += 100_000  # Prefer a route entirely in cover.
            # A moving grid can put the centre in water even after regaining
            # footing. Leave in the fewest wet steps, then stay on dry ground.
            if flooded and (a, b) in flooded:
                score += 1_000_000
            # Prefer any dry route over entering a possible pond, even a long detour.
            if avoid and ((a, b) in avoid or (di and dj and ((a, j) in avoid or (i, b) in avoid))):
                score += 1_000_000
            if score < cost.get(nxt, math.inf):
                cost[nxt], parent[nxt] = score, node
                heapq.heappush(pending, (score + distance(a, b), score, nxt))
    else:
        if edge != start:
            best = edge

    path = []
    while best != start:
        i, j = best[:2]
        px, pz = grid.point(i, j)
        path.append((px, heights[j][i], pz))
        best = parent[best]
    return path[::-1]

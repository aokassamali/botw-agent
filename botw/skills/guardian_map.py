"""World-aligned terrain and sight for a committed route between covers."""

import heapq
import math
from dataclasses import dataclass

from .planner import DIRECTIONS, WALK_GRADE


CELL = 2
SPAN = 160
RANGE = 60
MAX_STEP = 6


def cell(point):
    return tuple(CELL * round(v / CELL) for v in point)


def sight(game, guardians, points):
    """Return the bodies seeing each point. Start one unit out from the cannon."""
    seen = {}
    for body, eye in guardians.items():
        keys, probes = [], []
        for key, point in points.items():
            if math.dist(body, point) > RANGE:
                continue
            x, y, z = point
            dx, dz = x - eye[0], z - eye[2]
            length = math.hypot(dx, dz)
            if length <= 1:
                seen.setdefault(key, []).append(body)
                continue
            start = eye[0] + dx / length, eye[1], eye[2] + dz / length
            keys.append(key)
            probes.append((start, (x, y + 1, z)))
        if probes:
            hits = game.rays(probes) if len(probes) <= 256 else game.ray_batch(probes)
            for key, hit in zip(keys, hits):
                if hit is None or hit >= 0.97:
                    seen.setdefault(key, []).append(body)
    return seen


def _bounds(start, goal, bodies):
    # Centre a clipped window on the journey, retaining both ends whenever
    # possible. For a longer walk, leave room for the next window ahead.
    lo = min(start, goal, min(bodies) - RANGE)
    hi = max(start, goal, max(bodies) + RANGE)
    lo, hi = CELL * math.floor(lo / CELL), CELL * math.ceil(hi / CELL)
    if hi - lo > SPAN:
        centre = CELL * round((start + goal) / (2 * CELL))
        half = SPAN // 2
        centre = min(math.floor(start / CELL) * CELL + half - CELL,
                     max(math.ceil(start / CELL) * CELL - half + CELL, centre))
        lo, hi = centre - half, centre + half
    return lo, hi


@dataclass
class Region:
    bounds: tuple
    heights: dict
    seen: dict

    @classmethod
    def build(cls, game, position, goal, goal_y, guardians):
        x, y, z = position
        x0, x1 = _bounds(x, goal[0], [g[0] for g in guardians])
        z0, z1 = _bounds(z, goal[1], [g[2] for g in guardians])
        levels = [y, *[g[1] for g in guardians]]
        if goal_y is not None:
            levels.append(goal_y)
        high, low = max(levels) + 60, min(levels) - 60
        keys = [(a, b) for b in range(z0, z1 + 1, CELL) for a in range(x0, x1 + 1, CELL)]
        rays = [((a, high, b), (a, low, b)) for a, b in keys]
        heights = {p: high - hit * (high - low) for p, hit in zip(keys, game.ray_batch(rays)) if hit is not None}
        points = {p: (p[0], h, p[1]) for p, h in heights.items()}
        return cls((x0, z0, x1, z1), heights, sight(game, guardians, points))

    def contains(self, point):
        x0, z0, x1, z1 = self.bounds
        x, z = point
        return x0 <= x <= x1 and z0 <= z <= z1

    def point(self, p):
        return p[0], self.heights[p], p[1]

    def neighbours(self, p, blocked):
        x, z = p
        h = self.heights[p]
        for di, dj, units in DIRECTIONS:
            q = a, b = x + di * CELL, z + dj * CELL
            if q not in self.heights or q in blocked:
                continue
            rise = self.heights[q] - h
            length = units * CELL
            slope = abs(rise) > WALK_GRADE * length
            if abs(rise) > MAX_STEP or (slope and (p in self.seen or q in self.seen)):
                continue
            if di and dj:
                # Don't shortcut across a missing corner or the end of a high wall.
                if any(r in blocked or r not in self.heights or abs(self.heights[r] - h) > MAX_STEP
                       for r in ((x, b), (a, z))):
                    continue
            # A boundary lies approximately halfway between the two samples.
            exposed = length * ((p in self.seen) + (q in self.seen)) / 2
            yield q, exposed, length + abs(rise) * (1 if slope else 0.6)

    def search(self, start, goals, blocked, limit, *, shortest=False):
        """Minimise total exposure, then travel. On failure minimise the longest single crossing.

        At the same point in the open keep a costlier prefix if it has spent
        less time since cover. At hidden cells Link can wait for the reset.
        """
        if start not in self.heights or not goals:
            return (), math.inf
        origin = start, 0
        queue = [(0, 0, origin)]
        parents = {}
        labels = {start: {0: (0, 0)}}
        while queue:
            cost, travel, node = heapq.heappop(queue)
            p, run = node
            if labels[p].get(run) != (cost, travel):
                continue
            if p in goals and p not in self.seen:
                path = []
                while node != origin:
                    path.append(self.point(node[0]))
                    node = parents[node]
                return tuple(reversed(path)), cost
            for q, visible, distance in self.neighbours(p, blocked):
                length = run + visible
                if length > limit:
                    continue
                score = (max(cost, length) if shortest else cost + visible, travel + distance)
                remaining = length if q in self.seen else 0
                options = labels.setdefault(q, {})
                if any(r <= remaining and old <= score for r, old in options.items()):
                    continue
                for r in list(options):
                    if r >= remaining and options[r] >= score:
                        del options[r]
                options[remaining] = score
                nxt = q, remaining
                parents[nxt] = node
                heapq.heappush(queue, (*score, nxt))
        return (), math.inf

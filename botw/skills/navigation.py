"""Route memory for one navigation skill. Both searches operate on fresh, Link-centred grids."""

import math
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import chain

from .hazards import Hazards, _discs
from .planner import DIRECTIONS, low_flats, plan, plan_coarse, subgoal


FINE = 2.5
COARSE = 8
ENEMY_RADIUS = 18


def _fine_grid(scan):
    """Prefer the floor under roofs and branches. Higher terrain still needs the tall scan."""
    tall = scan(33, FINE, up=30, down=60)
    low = scan(33, FINE, up=2.5, down=60)
    heights = [[lo if lo is not None else hi for lo, hi in zip(low_row, tall_row)]
               for low_row, tall_row in zip(low.heights, tall.heights)]
    return replace(tall, heights=heights, micros=tall.micros + low.micros)


def _indices(grid, points):
    """Project world-space exclusions onto a grid whose centre changes at each scan."""
    mid = grid.n // 2
    return {(round((x - grid.x) / grid.spacing) + mid, round((z - grid.z) / grid.spacing) + mid)
            for x, z in points}


def _spikes(grid):
    """Thin objects can disappear between the rays of a later scan."""
    heights = grid.heights
    for j in range(1, grid.n - 1):
        for i in range(1, grid.n - 1):
            h = heights[j][i]
            if h is None:
                continue
            lower = 0
            for di, dj, _ in DIRECTIONS:
                neighbour = heights[j + dj][i + di]
                if neighbour is not None and h - neighbour >= 2:
                    lower += 1
            if lower >= 6:
                yield grid.point(i, j)


@dataclass
class Swim:
    surface: float
    points: set = field(default_factory=set)

    def flooded(self, grid):
        """Flood from every observed point at the highest surface of this swim."""
        wet = _indices(grid, (p for p in self.points if grid.contains(*p)))
        pending = deque(wet)
        while pending:
            i, j = pending.popleft()
            for di, dj, _ in DIRECTIONS:
                a, b = i + di, j + dj
                if not (0 <= a < grid.n and 0 <= b < grid.n) or (a, b) in wet:
                    continue
                h = grid.heights[b][a]
                if h is not None and h < self.surface - 0.4:
                    wet.add((a, b))
                    pending.append((a, b))
        return wet


def _plan(search, grid, target, *, blocked, discs, **options):
    """Allow a narrow passage past an enemy if there is no way around it."""
    def reaches(path):
        x, _, z = path[-1]
        return max(abs(x - target[0]), abs(z - target[1])) <= grid.spacing / 2

    path = search(grid, *target, blocked=blocked | discs, **options)
    # The search can also return a prefix ending just short of an impassable disc.
    if discs and (not path or (grid.contains(*target) and not reaches(path))):
        retry = search(grid, *target, blocked=blocked, **options)
        if not path or (retry and reaches(retry)):
            return retry
    return path


class Route:
    def __init__(self, game, x, z, *, arrival=3, avoid_enemies=True, trace=None):
        self.game = game
        self.goal = x, z
        self.arrival = arrival
        self.avoid_enemies = avoid_enemies
        self.trace = trace
        self.hazards = Hazards(self.goal, game.config.step)
        self.max_stamina = 1000
        self.shore = None
        self.last_swim = None
        self.swims = []
        self.current_swim = None
        self.spikes = set()
        self.obstacles = {}
        self.rejected = {}
        self.via = None
        self.scan_at = 0
        self.start_distance = 0
        self.beyond = []

    def observe(self, snapshot, path):
        """Estimate remaining distance along both plans, then straight beyond the last scan."""
        position = snapshot.link.position
        if snapshot.link.mode != "swim":
            self.current_swim = None
        length = 0
        for point in chain(path, self.beyond if self.via else ()):
            length += math.dist(position, point)
            position = point
        length += math.dist((position[0], position[2]), self.goal)
        if self.hazards.update(snapshot, length):
            self.via = None
            return True
        return False

    def _ponds(self, grid):
        if not self.hazards.active:
            return set()
        return low_flats(grid) - _indices(grid, self.hazards.dry)

    def _terrain(self, grid, enemies):
        wet = set()
        for swim in self.swims:
            wet.update(swim.flooded(grid))
        discs = set()
        if self.avoid_enemies:
            for enemy in enemies:
                radius = min(ENEMY_RADIUS, math.dist(enemy, self.goal) - self.arrival - 1)
                if radius > 0:
                    discs.update(_discs(grid, [enemy], radius))
        return dict(flooded=wet, discs=discs, max_stamina=self.max_stamina, avoid=self._ponds(grid))

    def swim(self, position):
        """Remember the surface and swim back toward the last dry foothold."""
        x, y, z = position
        self.via = None
        self.last_swim = x, z
        if self.current_swim is None:
            self.current_swim = Swim(y)
            self.swims.append(self.current_swim)
        self.current_swim.surface = max(y, self.current_swim.surface)
        self.current_swim.points.add(self.last_swim)
        if self.hazards.freezing and self.hazards.last_ground:
            return self.hazards.last_ground
        if self.shore:
            sx, sy, sz = self.shore
            # A long fall may have started on an inaccessible cliff.
            if 0.05 < math.hypot(sx - x, sz - z) <= 15 and sy - y <= 6:
                return sx, sz

        # Rays go through water. The closest hit at surface height or higher is a
        # candidate bank when we started in water or fell too far to retrace the step.
        grid = self.game.ground(33, FINE, up=30, down=60)
        wet = _indices(grid, (p for swim in self.swims for p in swim.points))
        candidates = []
        for j, row in enumerate(grid.heights):
            for i, height in enumerate(row):
                if height is None or height < y or (i, j) in wet:
                    continue
                sx, sz = grid.point(i, j)
                candidates.append((math.hypot(sx - x, sz - z), sx, height, sz))
        if candidates:
            _, sx, sy, sz = min(candidates)
            self.shore = sx, sy, sz
            return sx, sz
        if self.shore:
            return self.shore[0], self.shore[2]
        return x, z + FINE

    def reject(self, frame):
        if self.via:
            self.rejected[self.via] = frame + 10 * self.game.config.step
            self.via = None

    def stalled(self, frame, point, duration=150):
        x, _, z = point
        self.obstacles[x, z] = frame + duration
        self.reject(frame)

    def path(self, position, frame, *, enemies=()):
        if self.trace is None:
            return self._path(position, frame, enemies, self.game.ground)

        grids = []
        via = self.via

        def scan(n, spacing, *, up, down):
            grid = self.game.ground(n, spacing, up=up, down=down)
            args = dict(n=n, spacing=spacing, up=up, down=down)
            grids.append(dict(args=args, **vars(grid)))
            return grid

        path = self._path(position, frame, enemies, scan)
        self.trace(dict(position=position, frame=frame, goal=self.goal, destination=self.hazards.destination,
                        via_before=via, via_after=self.via, arrival=self.arrival, spikes=sorted(self.spikes),
                        rejected=sorted(self.rejected.items()), obstacles=sorted(self.obstacles.items()),
                        swim=[dict(surface=s.surface, points=sorted(s.points)) for s in self.swims],
                        last_swim=self.last_swim, cold=sorted(self.hazards.cold), ice=sorted(self.hazards.ice),
                        cold_ticks=list(self.hazards.ticks), hurry=self.hazards.hurry, max_stamina=self.max_stamina,
                        enemies=enemies, avoid_enemies=self.avoid_enemies, path=path, grids=grids))
        return path

    def _path(self, position, frame, enemies, scan):
        """Choose a nearby aim point, then check it at walking resolution.

        Reconsider distant routes every three game seconds. A failed local approach
        can try another corridor immediately using the same pair of scans.
        """
        x, y, z = position
        here = x, z
        goal = self.hazards.destination
        distance = math.dist(here, goal)
        self.obstacles = {p: end for p, end in self.obstacles.items() if end > frame}
        self.rejected = {p: end for p, end in self.rejected.items() if end > frame}
        fine = _fine_grid(scan)
        terrain = self._terrain(fine, enemies)
        mid = fine.n // 2
        self.spikes.update(_spikes(fine))
        blocked = _indices(fine, self.spikes)
        blocked.discard((mid, mid))
        blocked.update(_indices(fine, self.obstacles))
        blocked.update(self.hazards.blocked(fine))

        if self.via:
            left = math.dist(here, self.via)
            # An enemy can move onto a cached subgoal. Pick a new one before
            # considering a passage through the disc. The terrain is still usable.
            occupied = terrain["discs"] and _indices(fine, [self.via]) & terrain["discs"]
            if occupied or left <= 4 or (distance <= 40 and not self.rejected):
                self.via = None
            elif frame >= self.scan_at:
                if left >= self.start_distance - 0.5:
                    self.reject(frame)
                self.via = None

        wide = None
        direct = distance <= 40 and not self.rejected
        fallback = []
        for _ in range(4):
            if not direct and self.via is None:
                if wide is None:
                    wide = scan(33, COARSE, up=120, down=200)
                    wide_terrain = self._terrain(wide, enemies)
                avoid = _indices(wide, self.rejected) | self.hazards.blocked(wide)
                path = _plan(plan_coarse, wide, goal, blocked=avoid, **wide_terrain)
                self.via = subgoal(wide, path)
                if self.via is None:
                    # Coarse cells can hide a usable narrow passage.
                    direct = True
                else:
                    index = next(i for i, (a, _, b) in enumerate(path) if (a, b) == self.via)
                    self.beyond = path[index + 1:]
                    self.scan_at = frame + 3 * self.game.config.step
                    self.start_distance = math.dist(here, self.via)

            target = self.via or goal
            path = _plan(plan, fine, target, blocked=blocked, **terrain)
            if path:
                a, _, b = path[-1]
                if math.dist((a, b), target) <= FINE / math.sqrt(2) + 0.01:
                    return path
                if not fallback:
                    fallback = path
            elif (fine.heights[mid][mid] is not None and (mid, mid) not in blocked
                  and max(abs(x - target[0]), abs(z - target[1])) <= FINE / 2):
                return [(target[0], y, target[1])]
            if direct and (distance < 10 or wide is not None):
                break
            self.reject(frame)
            direct = False
        return fallback

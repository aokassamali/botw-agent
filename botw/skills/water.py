"""Match water in the installed terrain to actual ray heights on a route."""

import math
from dataclasses import dataclass

from ..watermap import basin_floor, installed, kind_name, unsafe
from .footing import DANGER_DROP, SLOW_DISTANCE, WATER_MARGIN, dangerous_drops


class Basins:
    """Confirm a file falls signature against connected, measured basin floor."""

    def __init__(self, source, ground, origin, spacing, *, game=None):
        self.source = source
        self.ground = ground
        self.origin = origin
        self.spacing = spacing
        self.game = game
        self.extra = None
        self.components = {}
        self.blocks = {}

    def _component(self, level, start):
        # Connectivity is evidence only. It never assigns a water level
        # to another cell. Each one needs its own downhill file signature.
        labels = self.components.setdefault(level, {})
        if start not in labels and basin_floor(level, self.ground.get(start)):
            todo = [start]
            labels[start] = start
            while todo:
                a, b = todo.pop()
                for p in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if p not in labels and basin_floor(level, self.ground.get(p)):
                        labels[p] = start
                        todo.append(p)
        return labels.get(start)

    def _joined(self, x, z, surface, cx, cz, step):
        level, kind = surface
        a, b = self.origin
        s = self.spacing
        key = round((x - a) / s), round((z - b) / s)
        component = self._component(level, key)
        if component is None:
            return False
        block = surface, cx, cz, step
        if block not in self.blocks:
            # A flat file patch and a steep falloff also occur on dry
            # hillsides. Only measured deep water can seed a correction.
            seeds = self.blocks[block] = set()
            for j in range(math.ceil((cz - step - b) / s), math.floor((cz + step - b) / s) + 1):
                for i in range(math.ceil((cx - step - a) / s), math.floor((cx + step - a) / s) + 1):
                    y = self.ground.get((i, j))
                    if basin_floor(level, y):
                        raw = self.source.wet(a + i * s, y, b + j * s)
                        if raw and raw[1] == kind and raw[0] - y >= 1:
                            seeds.add(self._component(level, (i, j)))
        return component in self.blocks[block]

    def wet(self, x, y, z):
        for surface, cx, cz, step in self.source.falls(x, z, y):
            # A player's 9x9 snapshot may not reach the still block. Only
            # near a possible falls, extend the ground measurement, not
            # the range of water reported in the observation.
            survey = self
            if self.game:
                if self.extra is None:
                    self.extra = Basins.from_grid(self.source, self.game.ground(33, 2, up=30, down=90))
                survey = self.extra
            if survey._joined(x, z, surface, cx, cz, step):
                return surface
        return self.source.wet(x, y, z)

    @classmethod
    def from_grid(cls, source, grid, offset=0, *, game=None):
        ground = {(i, j): h + offset for j, row in enumerate(grid.heights)
                  for i, h in enumerate(row) if h is not None}
        return cls(source, ground, grid.point(0, 0), grid.spacing, game=game)


class WaterGrid:
    """Water over one measured ground grid, including individual stride rays."""

    def __init__(self, source, grid, offset=0, *, game=None):
        self.grid = grid
        if isinstance(source, WaterGrid):
            source = source.source
        self.source = source
        self.basins = Basins.from_grid(source, grid, offset, game=game)
        self.ground = self.basins.ground
        self.levels = {}
        self.corrected = set()
        for cell, h in self.ground.items():
            x, z = grid.point(*cell)
            if surface := self.wet(x, h, z):
                self.levels[cell] = surface
                if surface != source.wet(x, h, z):
                    self.corrected.add(cell)

    def wet(self, x, y, z):
        return self.basins.wet(x, y, z)


@dataclass
class WaterMemory:
    nearest_dry: tuple | None = None
    edge: dict | None = None

    def note(self, kind, edge_distance):
        if self.edge is None or edge_distance < self.edge["edge_distance"]:
            self.edge = dict(kind=kind, edge_distance=round(edge_distance, 2))


class RouteWater:
    """Per-hold masks. Only the closest approach and dry footing survive between calls."""

    def __init__(self, game, goal):
        self.map = installed(game)
        self.game = game
        self.goal = goal
        self.memory = WaterMemory()
        self.link = None
        self.begin()

    def begin(self):
        self.floor = self.map
        self.grids = {}
        self.checked = {}
        self.intercept = False
        self.blocking = False
        self.samples = []

    def observe(self, link):
        old = self.link
        self.link = link
        if self.floor and link.mode == "ground" and not self.floor.wet(*link.position):
            best = self.memory.nearest_dry
            if not best or math.dist(link.position[::2], self.goal) < math.dist(best[::2], self.goal):
                self.memory.nearest_dry = link.position
        return bool(self.map and old and unsafe(0, old) != unsafe(0, link))

    def mask(self, grid):
        """Never pass the hard mask through the pond or relaxation preferences."""
        if id(grid) in self.grids:
            return self.grids[id(grid)]
        survey = WaterGrid(self.map, grid)
        if not self.grids:
            self.floor = survey  # Use the fine scan for the between-cell and stride probes.
        wet = set(survey.levels)
        hard = {p for p, (_, kind) in survey.levels.items() if unsafe(kind, self.link)}
        dx, dz = self.goal[0] - grid.x, self.goal[1] - grid.z
        length2 = dx * dx + dz * dz
        for cell, (level, kind) in survey.levels.items():
            x, z = grid.point(*cell)
            self.samples.append(dict(cell=cell, spacing=grid.spacing, position=(x, survey.ground[cell], z),
                                     kind=kind_name(kind), surface=round(level, 3), hard=cell in hard,
                                     source="falls" if cell in survey.corrected else "file"))
            # A lake off in a corner of the wide scan needn't show up
            # in the result. Record intercepts of the intended route.
            u, v = x - grid.x, z - grid.z
            t = min(1, max(0, (u * dx + v * dz) / length2)) if length2 else 0
            if math.hypot(u - t * dx, v - t * dz) <= grid.spacing / math.sqrt(2) + WATER_MARGIN:
                self.memory.note(kind_name(kind), math.hypot(u, v))
                self.intercept |= cell in hard
        self.grids[id(grid)] = wet, hard
        return wet, hard

    def separates_goal(self, grid, arrival):
        """Attribute a failed plan to water only if it separates the dry footprints.

        The swimmer can return to shore but doesn't commit to a swim to
        an unverified bank. Ignore every other obstacle for this test.
        """
        if not self.map or not grid.contains(*self.goal):
            return False
        wet, _ = self.mask(grid)
        if not wet:
            return False
        mid = grid.n // 2
        start = mid, mid
        if start in wet:
            return False
        pending = [start]
        dry = {start}
        tolerance = max(arrival, grid.spacing / math.sqrt(2))
        while pending:
            i, j = pending.pop()
            if math.dist(grid.point(i, j), self.goal) <= tolerance:
                return False
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if (0 <= a < grid.n and 0 <= b < grid.n and
                        (a, b) not in wet and (a, b) not in dry):
                    dry.add((a, b))
                    pending.append((a, b))
        return True

    def near(self, position):
        return any(p["hard"] and math.dist(p["position"][::2], position[::2]) <= SLOW_DISTANCE + WATER_MARGIN
                   for p in self.samples)

    def centre(self, grid, path):
        """The only row on a dry strip can be a metre off its centre.

        Measure both shoulders across each such cell. Stay on this floor
        and within this planner cell. The full edge test still runs next.
        """
        _, hard = self.mask(grid)
        sections, rays = [], []
        mid = grid.n // 2
        offsets = range(-16, 17)
        for k, (x, y, z) in enumerate(path):
            i = mid + round((x - grid.x) / grid.spacing)
            j = mid + round((z - grid.z) / grid.spacing)
            for dx, dz in ((1, 0), (0, 1)):
                if not all(any((i + dx*d, j + dz*d) in hard for d in side) for side in ((-2, -1), (1, 2))):
                    continue
                sections.append((k, dx, dz))
                for d in offsets:
                    a, b = x + dx*d/4, z + dz*d/4
                    rays.append(((a, y + 1, b), (a, y - 1, b)))
                break
        shifts = {}
        hits = iter(self.game.ray_batch(rays))
        for k, dx, dz in sections:
            x, y, z = path[k]
            row = {d: next(hits) for d in offsets}
            gaps = set()
            for d, hit in row.items():
                if hit is None or self.floor.wet(x + dx*d/4, y + 1 - 2*hit, z + dz*d/4):
                    gaps.add(d)
            left = max((d for d in gaps if d < 0), default=None)
            right = min((d for d in gaps if d > 0), default=None)
            if left is None or right is None or 0 in gaps:
                continue
            d = round((left + right) / 2)
            if d and abs(d / 4) < grid.spacing / 2:
                shifts[k] = dx * d / 4, dz * d / 4
        # Start and finish the turn on the bank. Aiming diagonally at
        # the first dry cell can clip the water at the inside corner.
        for k, (dx, dz) in list(shifts.items()):
            for j in (k - 1, k + 1):
                if 0 <= j < len(path) and (path[j][0] - path[k][0]) * dx + (path[j][2] - path[k][2]) * dz == 0:
                    shifts.setdefault(j, (dx, dz))
        result = path.copy()
        rays = []
        for k, (dx, dz) in shifts.items():
            x, y, z = path[k]
            rays.append(((x + dx, y + 0.5, z + dz), (x + dx, y - 0.5, z + dz)))
        for k, (a, _), hit in zip(shifts, rays, self.game.ray_batch(rays)):
            if hit is None:
                return path
            result[k] = a[0], a[1] - hit, a[2]
        return result

    def check(self, position, path):
        """Test each proposed edge including the strips between the walking grid's cells."""
        if not self.map or not path:
            return set()
        samples, owners = [], []
        bad = set()
        for a, b in zip([position, *path], path):
            key = (a, b)
            if key in self.checked:
                if not self.checked[key]:
                    bad.add(b)
                continue
            self.checked[key] = True
            length = math.dist(a[::2], b[::2])
            count = max(1, math.ceil(length))
            for i in range(1, count + 1):
                p = tuple(u + (v - u) * i / count for u, v in zip(a, b))
                x, y, z = p
                level = self.map.surface(x, z)
                # A floor more than 20 units down is already a cliff.
                if (not self.samples and (not level or level[0] < y - DANGER_DROP)
                        and not next(self.map.falls(x, z), None)):
                    continue
                for dx, dz in CLEARANCE:
                    samples.append((p, x + dx, z + dz))
                    owners.append(key)
        if samples:
            wet = {}
            dangerous_drops(self.game.ray_batch, samples, water=self.floor, link=self.link, wet=wet)
            for index, kind in wet.items():
                key = owners[index]
                self.checked[key] = False
                bad.add(key[1])
                _, x, z = samples[index]
                self.memory.note(kind_name(kind), math.dist(position[::2], (x, z)))
                self.intercept = True
        return bad


CLEARANCE = [(0, 0)] + [(WATER_MARGIN * math.cos(i * math.pi / 4), WATER_MARGIN * math.sin(i * math.pi / 4))
                         for i in range(8)]

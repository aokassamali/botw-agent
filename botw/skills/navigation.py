"""Journey memory and per-call routes over fresh, Link-centred grids."""

import math
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import chain

from ..game import GameError, GameGone, GameTimeout
from .climbing import Climber
from .footing import DANGER_DROP, dangerous_drops
from .guardian_map import cell
from .guardians import GuardianWatch, SightMemory
from .hazards import ColdExposure, Hazards, _discs
from .planner import (CHECK_DROP, DIRECTIONS, MAX_DROP, WALK_GRADE, hits_object, low_flats,
                      plan, plan_coarse, subgoal)
from .water import RouteWater, WaterGrid, WaterMemory


FINE = 2.5
COARSE = 8
ENEMY_RADIUS = 18
MIN_ENEMY_RADIUS = 8
MAX_SPIKES = 256
PACING_LIMIT = 600
DROP_FRAMES = 200
TURN_MARGIN = 1.5
# Check inside the turn, its perimeter, and the next row of the fine
# grid. A shallow shoulder can hide a cliff immediately beyond a turn.
TURN_PROBES = [(r * math.cos(i * math.tau / n), r * math.sin(i * math.tau / n))
               for n, r in ((8, 0.75), (16, TURN_MARGIN)) for i in range(n)]
SHOULDER_PROBES = [(FINE * dx, FINE * dz) for dx, dz, _ in DIRECTIONS]


@dataclass
class TravelProgress:
    """Count ground travel without a new best, even across action budgets."""

    best: float = math.inf
    idle: int = 0
    landing: tuple | None = None
    remaining: float = math.inf
    cold_edges: list = field(default_factory=list)

    def update(self, distance, ground_frames, position, mode, advanced, climber, air):
        self.idle += ground_frames
        if mode == "ground" and distance < self.best:
            self.best = distance
            advanced = True
        # Credit progress on a committed traverse or descent. Grabbing
        # unplanned terrain alone neither resets nor runs down the clock.
        if mode == "climb" and climber.target:
            landing = climber.wall.centre(climber.target)
            if landing != self.landing:
                self.landing, self.remaining = landing, math.inf
            left = climber.wall.local(position).travel(climber.target)
            if left < self.remaining - 0.25:
                self.remaining = left
                advanced = True
        # A deliberate detour along a cold boundary has its own bounded
        # sequence of probes. Credit a safe return from a new part only.
        if air.marks and not air.entry and air.wait_until is None:
            edge = air.marks[-1].cold
            if all(math.dist(p, edge) > 6 for p in self.cold_edges):
                self.cold_edges.append(edge)
                advanced = True
        if advanced:
            self.idle = 0
        return self.idle >= PACING_LIMIT


@dataclass
class Drop:
    """Freeze the planned walk at takeoff. A fall clears the live waypoints."""

    lip: tuple
    frame: int
    route: tuple
    bottom: tuple | None = None

    def advanced(self, position):
        """Distance saved along the route, allowing for the walk back to the line."""
        x, z = position[::2]
        a, b = self.lip[::2]
        along = saved = 0
        nearest = math.inf
        for u, v in self.route:
            dx, dz = u - a, v - b
            length = math.hypot(dx, dz)
            if length:
                step = min(length, max(0, ((x - a) * dx + (z - b) * dz) / length))
                side = math.hypot(x - a - dx * step / length, z - b - dz * step / length)
                if side < nearest:
                    nearest, saved = side, along + step - side
                along += length
            a, b = u, v
        return saved > 0


@dataclass
class WalkingMemory:
    """World-space preferences survive the moving grids and action budgets."""

    objects: dict = field(default_factory=dict)
    measurements: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)  # (x, feet height, z) -> fall or None for no ground
    last_stall: tuple | None = None
    last_grab: tuple | None = None
    climb_stalls: list = field(default_factory=list)
    supported: bool = True
    drops: list = field(default_factory=list)
    lip: tuple | None = None
    last_ground: tuple | None = None
    pending_drop: Drop | None = None
    climb_foot: tuple | None = None
    release_y: float | None = None
    trail: deque = field(default_factory=lambda: deque(maxlen=48))
    preference_order: list = field(default_factory=list)

    def footing(self, position, mode, frame, goal, path=(), beyond=()):
        """Only a real grip or a sustained fall can establish a hard-to-reverse drop."""
        if mode not in ("air", "ground", "climb"):
            self.lip = self.last_ground = self.pending_drop = self.climb_foot = None
            self.release_y = None
            return False
        y = position[1]
        if mode == "climb":
            if self.climb_foot is None or y < self.climb_foot[1]:
                self.climb_foot = position
            self.release_y = None
            return False
        if self.climb_foot and self.release_y is None:
            self.release_y = y  # The last climbing stride can end in air.
        if mode == "air":
            if self.lip and not self.climb_foot and not self.pending_drop:
                line = tuple(p[::2] for p in chain(path, beyond)) + (goal,)
                self.pending_drop = Drop(self.lip, frame, line)
            return False

        changed = False
        if not self.trail or math.dist(position, self.trail[-1]) >= 0.75:
            self.trail.append(position)
        drop = self.pending_drop
        if self.climb_foot and min(y, self.release_y) - self.climb_foot[1] > CHECK_DROP:
            self.drops.append((position, self.climb_foot, "climbed out"))
            self.pending_drop = None
            changed = True
        elif drop:
            if drop.bottom is None:
                # A succession of short steps down a slope is reversible.
                # Count only the height lost in one airborne interval.
                if self.last_ground[1] - y > CHECK_DROP:
                    drop.bottom = position
            if drop.bottom is None or drop.advanced(position):
                self.pending_drop = None
            elif frame - drop.frame >= DROP_FRAMES:
                self.drops.append((drop.lip, drop.bottom, "no progress after drop"))
                self.pending_drop = None
                changed = True
        self.climb_foot = self.release_y = None
        self.last_ground = position
        if not self.lip or y >= self.lip[1] - 0.3 or math.dist(self.lip[::2], position[::2]) > COARSE:
            self.lip = position
        return changed

    def low_ground(self, grid, goal=None, arrival=0, relaxed=()):
        """Avoid another descent here, without fencing off the walk from the bottom."""
        cells = set()
        for lip, bottom, reason in self.drops:
            if reason in relaxed:
                continue
            if grid.y - bottom[1] <= CHECK_DROP:
                continue
            if goal and min(math.dist(p[::2], goal) for p in (lip, bottom)) <= 10 + arrival:
                continue
            for i, j in _discs(grid, [lip[::2], bottom[::2]], 10, shrink=False):
                h = grid.heights[j][i]
                if h is not None and h < lip[1] - CHECK_DROP:
                    cells.add((i, j))
        return cells

    @staticmethod
    def _cell(point):
        return tuple(round(v * 4) / 4 for v in point)

    def mark(self, point, radius=1.2, *, detected_by="repeated walking stall", size=None, height=None):
        key = self._cell(point)
        self.objects[key] = max(radius, self.objects.get(key, 0))
        self.measurements[key] = dict(position=(key[0], height, key[1]), size=size,
                                      avoidance_radius=self.objects[key], detected_by=detected_by)

    def grab(self, feet, direction):
        repeat = self.last_grab is not None and math.dist(feet, self.last_grab) < 2
        self.last_grab = feet
        self.mark(tuple(a + d for a, d in zip(feet, direction)), 3 if repeat else 2,
                  detected_by="object-only chest ray during a grab")
        return repeat

    def _contacts(self, game, rays):
        if not self.supported:
            return ()
        try:
            objects = game.rays(rays, objects=True)
            if any(hit is not None for hit in objects):
                return zip(objects, game.rays(rays))
        except (GameGone, GameTimeout):
            raise
        except GameError:
            self.supported = False  # Old control builds lack object layers.
        return ()

    def _extra_hits(self, game, rays):
        for (start, end), (hit, solid) in zip(rays, self._contacts(game, rays)):
            if hit is not None and (solid is None or hit < solid - 0.001):
                yield tuple(a + hit * (b - a) for a, b in zip(start, end))

    def gripping_object(self, game, link):
        """Release only when the grip ray hits an object and misses terrain entirely."""
        if not link.facing_b:
            return False
        x, y, z = link.position
        dx, dz = link.facing_b  # Unit forward vector at the grip, independent of the walking aim.
        ray = (x, y + 1.1, z), (x + dx, y + 1.1, z + dz)
        return any(hit is not None and solid is None for hit, solid in self._contacts(game, [ray]))

    def _measure_object(self, game, contact, y):
        """Estimate the footprint around one confirmed hit, including the far side."""
        x, top, z = contact
        # A compact patch of down rays distinguishes the two sides of
        # one trunk from separate obstacles seen on successive headings.
        cells = [(i, j) for j in range(-7, 8) for i in range(-7, 8)]
        rays = [((x + i/5, y + 30, z + j/5), (x + i/5, y - 6, z + j/5)) for i, j in cells]
        surface = {}
        for cell, (hit, floor) in zip(cells, self._contacts(game, rays)):
            if hit is not None and (floor is None or hit < floor - 0.001) and hit * 36 < 29:
                surface[cell] = y + 30 - 36 * hit, y + 30 - 36 * floor if floor is not None else y
        # Keep only the component containing the chest contact.
        todo = [(0, 0)]
        footprint = {(0, 0)}
        surface.setdefault((0, 0), (top, y))
        while todo:
            i, j = todo.pop()
            for p in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
                if p in surface and p not in footprint:
                    footprint.add(p)
                    todo.append(p)
        xs, zs = zip(*footprint)
        centre = x + (min(xs) + max(xs)) / 10, z + (min(zs) + max(zs)) / 10
        width, depth = (max(xs) - min(xs) + 1) / 5, (max(zs) - min(zs) + 1) / 5
        base = surface[0, 0][1]
        size = dict(width=width, depth=depth, height=max(surface[p][0] for p in footprint) - base)
        # The down rays bound the whole silhouette, including overhangs.
        # Use its radius with the usual minimum room for a thin trunk.
        self.mark(centre, max(1.2, width / 2, depth / 2), height=base, size=size,
                  detected_by="object-only chest and down rays")

    def _measured(self, point):
        for (a, b), record in self.measurements.items():
            size = record["size"]
            if (size and abs(point[0] - a) <= size["width"] / 2 + 0.2
                    and abs(point[1] - b) <= size["depth"] / 2 + 0.2):
                return True
        return False

    def check(self, game, position, aim, *, ignored=()):
        """Probe a chest-high corridor. Keep only contacts in front of the plain geometry."""
        x, y, z = position
        length = math.dist((x, z), aim)
        dx, dz = (aim[0] - x) / length, (aim[1] - z) / length
        if self.supported:
            rays = []
            for i in range(-5, 6):
                a, b = x - dz * i / 4, z + dx * i / 4
                rays.append(((a, y + 1.5, b), (a + dx * 6, y + 1.5, b + dz * 6)))
            # A grazing hit at the edge of a cliff can disagree with the
            # plain sweep. Verify new obstacles from above, just inside the
            # contact. On open ground this costs no additional ray batches.
            columns = []
            for a, _, b in self._extra_hits(game, rays):
                if (ignored and abs((a - x) * dz - (b - z) * dx) < 0.01
                        and math.dist((a, b), (x, z)) <= length):
                    # Relax the guessed footprint, never walk straight
                    # through a trunk verified on this very stride.
                    for p in ignored:
                        if math.dist(p, (a, b)) <= self.objects[p]:
                            return self.measurements[p]
                a, b = a + 0.05 * dx, b + 0.05 * dz
                if not self._measured((a, b)):
                    columns.append(((a, y + 30, b), (a, y + 1, b)))
            if columns:
                for point in self._extra_hits(game, columns):
                    if not self._measured(point[::2]):
                        self._measure_object(game, point, y)
        for p, r in self.objects.items():
            if p not in ignored and hits_object((x, z), aim, [(p, r)]):
                return self.measurements[p]


@dataclass
class Journey:
    """One destination per game. Keep learned terrain, never a skill, trace callback or budget."""

    target: int | str | None
    destination: tuple
    position: tuple
    climber: Climber
    max_stamina: float = 1000
    failed_walls: dict = field(default_factory=dict)
    trunks: dict = field(default_factory=dict)
    sight: SightMemory = field(default_factory=SightMemory)
    progress: TravelProgress = field(default_factory=TravelProgress)
    walking: WalkingMemory = field(default_factory=WalkingMemory)
    exposure: ColdExposure = field(default_factory=ColdExposure)
    water: WaterMemory = field(default_factory=WaterMemory)

    def matches(self, target, destination, position):
        if math.dist(position, self.position) > 6:
            return False
        if self.target is not None or target is not None:
            return self.target == target
        # Height can be omitted on either call.
        return math.hypot(*(a - b for a, b in zip(self.destination, destination)
                            if a is not None and b is not None)) <= 3

    @classmethod
    def resume(cls, route, target, position):
        destination = (route.goal[0], route.goal_y, route.goal[1])
        journey = route.game.journey
        if not journey or not journey.matches(target, destination, position):
            journey = cls(target, destination, position, Climber(route), trunks=route.game.trunks)
            route.game.journey = journey
        route.failed_walls = journey.failed_walls
        route.walking = journey.walking
        route.hazards.air.exposure = journey.exposure
        route.water.memory = journey.water
        route.watch.memory = journey.sight
        route.watch.survey(position)
        route.max_stamina = journey.max_stamina
        journey.climber.route = route
        return journey.climber

    def pause(self, position):
        self.position = position
        self.max_stamina = self.climber.route.max_stamina
        self.climber.route = None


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


def _spikes(grid, wet=()):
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
                # A continuous dry causeway can be only one cell across.
                # Its submerged neighbours aren't evidence of a thin object.
                if neighbour is not None and h - neighbour >= 2 and (i + di, j + dj) not in wet:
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


def _descents(position, path):
    """Find the pitches a return walk would have to climb, using the planner's grade."""
    lip = previous = position
    for i, point in enumerate(path):
        run = math.dist(previous[::2], point[::2])
        if previous[1] - point[1] <= WALK_GRADE * run:
            lip = point
        elif lip[1] - point[1] > CHECK_DROP:
            yield lip, i
        previous = point


def _plan(search, grid, target, *, blocked, discs, **options):
    # Relax the two grids together. A retry here used to silently discard
    # the entire enemy mask before the ordinary detours had been tried.
    return search(grid, *target, blocked=blocked | discs, **options)


def _leads_on(grid, path, goal):
    """A search can return a dead-end prefix. Require the goal or a nearer edge."""
    if not path:
        return False
    x, _, z = path[-1]
    if grid.contains(*goal):
        return max(abs(x - goal[0]), abs(z - goal[1])) <= grid.spacing / 2
    return (max(abs(x - grid.x), abs(z - grid.z)) >= grid.n // 2 * grid.spacing - 0.01
            and math.dist((x, z), goal) < math.dist((grid.x, grid.z), goal))


def _arrives(point, goal, arrival, goal_y):
    return (math.dist(point[::2], goal) <= arrival
            and (goal_y is None or abs(point[1] - goal_y) <= arrival))


def _trapped_drop(position, path, beyond, through, goal, arrival, goal_y):
    """A walk to the destination itself is an exit, even on a partial grid path."""
    for lip, i in _descents(position, path):
        prev = path[i]
        if _arrives(prev, goal, arrival, goal_y):
            return None
        rise = distance = 0
        for p in chain(path[i+1:], beyond):
            length = math.dist(prev[::2], p[::2])
            distance += length
            if through and distance > 40:
                break
            step = p[1] - prev[1]
            rise = rise + step if step > WALK_GRADE * length else 0
            if rise > CHECK_DROP:
                return lip
            if _arrives(p, goal, arrival, goal_y):
                return None
            prev = p
        if not through:
            return lip
    return None


def _deck(fine, blocked, level):
    """Find the near bank. Two adjacent wide rays can straddle a whole gully."""
    mid = fine.n // 2
    todo = [(mid, mid)]
    reached = set(todo)
    while todo:
        i, j = todo.pop()
        y = fine.heights[j][i]
        for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            if not (0 <= a < fine.n and 0 <= b < fine.n) or (a, b) in reached or (a, b) in blocked:
                continue
            h = fine.heights[b][a]
            if h is None or abs(h - y) > MAX_DROP:
                continue
            if h < level - CHECK_DROP and math.hypot(a - mid, b - mid) * fine.spacing <= 3 * COARSE:
                continue
            reached.add((a, b))
            todo.append((a, b))
    return {(i, j) for j in range(fine.n) for i in range(fine.n)} - reached


def _off_deck(wide, fine, excluded):
    """Project an unreachable fine bank onto the wide search, including hidden floors."""
    blocked = set()
    for j in range(wide.n):
        for i in range(wide.n):
            point = wide.point(i, j)
            if fine.contains(*point):
                (a, b), = _indices(fine, [point])
                h = wide.heights[j][i]
                if (a, b) in excluded or h is None or abs(fine.heights[b][a] - h) > MAX_DROP:
                    blocked.add((i, j))
    return blocked


class Route:
    def __init__(self, game, x, z, *, arrival=3, goal_y=None, avoid_enemies=True, trace=None, measure_turns=False):
        self.game = game
        self.goal = x, z
        self.arrival = arrival
        self.goal_y = goal_y
        self.avoid_enemies = avoid_enemies
        self.trace = trace
        self.hazards = Hazards(self.goal, game.config.step, arrival)
        self.water = RouteWater(game, self.goal)
        self.watch = GuardianWatch(game, self.goal, goal_y)
        self.max_stamina = 1000
        self.shore = None
        self.last_swim = None
        self.swims = []
        self.current_swim = None
        self.spikes = set()
        self.obstacles = {}
        self.walking = WalkingMemory()
        self.rejected = {}
        self.via = None
        self.scan_at = 0
        self.start_distance = 0
        self.beyond = []
        self.through = False
        self.fine = self.wide = None
        self.failed_walls = {}
        self.measure_turns = measure_turns
        self.margins = {}
        self.shoulders = {}
        self.turn_drops = {}
        self.clearance_refusals = []
        self.via_refusals = []
        self.relaxed = []
        self.ignored_objects = set()

    def _probe(self, rays):
        return self.game.rays(rays) if len(rays) <= 256 else self.game.ray_batch(rays)

    def backoff(self, position):
        """Retrace at most ten units of the actual approach. Never reverse a cliff or climb."""
        path = []
        length = 0
        a = position
        for b in reversed(self.walking.trail):
            step = math.dist(a[::2], b[::2])
            if step < 0.1:
                continue
            if step > 5 or abs(b[1] - a[1]) > 1 + WALK_GRADE * step:
                break
            length += step
            if length >= 10:
                t = 1 - (length - 10) / step
                path.append(tuple(u + t * (v - u) for u, v in zip(a, b)))
                break
            path.append(b)
            a = b
        if not path:
            return []
        # A fall, swim or trunk crossing can leave a discontinuity in
        # the trail. Recheck the intervening floor before following it.
        samples = []
        for a, b in zip([position, *path], path):
            count = math.ceil(math.dist(a[::2], b[::2]) * 2)
            for i in range(1, count + 1):
                x, y, z = (u + (v - u) * i / count for u, v in zip(a, b))
                samples.append(((x, y + 1.25, z), (x, y - 1.25, z)))
        if None in self._probe(samples):
            return []
        if self.water.check(position, path):
            return []
        return path

    def _measure_turns(self, position, path):
        """Probe only proposed walking waypoints. A grid hit says nothing about room to turn."""
        if not self.measure_turns or not path:
            return set()
        # The walker replans after a climb. The rim above Link has a
        # drop behind it by definition, but he is approaching from below.
        for i, (a, b) in enumerate(zip([position, *path], path)):
            if b[1] - a[1] > MAX_DROP:
                path = path[:i]
                break
        points = [p for p in (position, *path) if p not in self.margins]
        if points:
            offsets = TURN_PROBES + SHOULDER_PROBES
            n = len(offsets)
            samples = [(p, p[0] + dx, p[2] + dz) for p in points for dx, dz in offsets]
            try:
                drops = dangerous_drops(self._probe, samples)
            except (GameGone, GameTimeout):
                raise
            except GameError:
                # Old ports cannot prove that a turn at speed is safe.
                drops = dict.fromkeys(range(0, len(samples), n))
            for i, drop in drops.items():
                p, x, z = samples[i]
                table = self.turn_drops if i % n < len(TURN_PROBES) else self.shoulders
                table.setdefault(p, dict(sample=(x, z), drop=drop))
            for p in points:
                self.margins[p] = p not in self.turn_drops
        # On a straight causeway 1.5 either side is enough. At a bend
        # beside a deep drop one cell away, allow for missing the turn
        # and hooking back towards it from beyond the nominal waypoint.
        for a, b, c in zip([position, *path], path, path[1:]):
            if b in self.shoulders:
                u, v = b[0] - a[0], b[2] - a[2]
                w, h = c[0] - b[0], c[2] - b[2]
                if u*w + v*h < 0.8 * math.hypot(u, v) * math.hypot(w, h):
                    self.margins[b] = False
                    self.turn_drops.setdefault(b, self.shoulders[b])
        return {p for p in path if not self.margins[p]}

    def near_edge(self, position, path):
        # Brake before reaching a narrow turn. Keep walking until Link
        # has moved clear of it, even after that waypoint was consumed.
        return (any(not self.margins.get(p, True) for p in path[:3])
                or any(not safe and math.dist(p[::2], position[::2]) < TURN_MARGIN
                       for p, safe in self.margins.items()))

    def _walking_path(self, position, target, blocked, terrain):
        fine = self.fine

        def walkable():
            nonlocal blocked
            for _ in range(5):
                path = _plan(plan, fine, target, blocked=blocked, **terrain)
                bad = self.water.check(position, path)
                if not bad:
                    return path
                if not self.watch.guards:
                    centred = self.water.centre(fine, path)
                    if (not self.water.check(position, centred)
                            and not any(hits_object(a[::2], b[::2], terrain["objects"])
                                        for a, b in zip([position, *centred], centred))):
                        return centred
                blocked = blocked | _indices(fine, (p[::2] for p in bad))
            return []

        path = walkable()
        # A newly sampled alternative can itself graze the lip. If the
        # only connection is narrow, keep it and lower the walking speed.
        narrow = self._measure_turns(position, path)
        best, count = path, len(narrow)
        for _ in range(3):
            if not narrow:
                break
            cells = [p for p in path[:-1] if p in narrow]
            avoid = _indices(fine, (p[::2] for p in cells))
            if not avoid:
                break
            if self.trace:
                self.clearance_refusals.extend(dict(cell=p, target=target, via=self.via, **self.turn_drops[p])
                                               for p in cells)
            blocked = blocked | avoid
            other = walkable()
            if not other or math.dist(other[-1][::2], target) > math.dist(path[-1][::2], target) + 0.01:
                break
            path = other
            narrow = self._measure_turns(position, path)
            if len(narrow) < count:
                best, count = path, len(narrow)
        return best

    def observe(self, snapshot, path, *, interaction_frames=0, interrupted_at=None):
        """Estimate remaining distance along both plans, then straight beyond the last scan."""
        position = snapshot.link.position
        if snapshot.link.mode != "swim":
            self.current_swim = None
        length = 0
        for point in chain(path, self.beyond if self.via else ()):
            length += math.dist(position, point)
            position = point
        length += math.dist((position[0], position[2]), self.goal)
        self.watch.capacity = self.max_stamina
        water_changed = self.water.observe(snapshot.link)
        guards_changed = self.watch.observe(snapshot, interaction_frames, interrupted_at)
        if self.hazards.update(snapshot, length) or guards_changed or water_changed:
            self.via = None
            return True
        return False

    def _ponds(self, grid):
        if self.water.map or not (self.hazards.avoid_ponds or self._cold_ponds()):
            return set()
        dry = _indices(grid, self.hazards.dry)
        ponds = low_flats(grid) - dry
        if self._cold_ponds():
            # The low-flat test finds individual bank cells. An uneven
            # bottom can leave a one-cell opening at the end of the bank.
            for i, j in list(ponds):
                for di, dj, _ in DIRECTIONS:
                    a, b = i + di, j + dj
                    if 0 <= a < grid.n and 0 <= b < grid.n and (a, b) not in dry:
                        h = grid.heights[b][a]
                        if h is not None and h < grid.heights[j][i] + 1.5:
                            ponds.add((a, b))
        return ponds

    def _cold_ponds(self):
        h = self.hazards
        return bool(h.air.exposure.damage or h.air.entry or h.cold or (h.previous and h.previous.cold))

    def _terrain(self, grid, enemies):
        ponds = self._ponds(grid)
        if self.water.map:
            wet, hard = self.water.mask(grid)
            discs = hard.copy()
        else:
            wet = set()
            for swim in self.swims:
                wet.update(swim.flooded(grid))
            discs = ponds.copy() if self._cold_ponds() else set()
        if self.avoid_enemies:
            for enemy in enemies:
                radius = MIN_ENEMY_RADIUS if "enemy avoidance" in self.relaxed else ENEMY_RADIUS
                # Inside a disc, allow a tangential escape. The first grid
                # step can end centimetres closer even on the way out.
                here = math.dist(enemy, (grid.x, grid.z))
                if here < radius and grid.spacing == FINE:
                    radius = here - 0.1
                if radius > 0:
                    discs.update(_discs(grid, [enemy], radius))
        return dict(flooded=wet, failed_drops=self.walking.low_ground(
                        grid, self.hazards.destination, self.arrival, self.relaxed),
                    discs=discs, max_stamina=self.max_stamina, avoid=ponds)

    def swim(self, position):
        """Remember the surface and swim back toward the last dry foothold."""
        x, y, z = position
        self.via = None
        self.last_swim = x, z
        if not self.water.map:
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
        if self.water.map:
            wet.update(WaterGrid(self.water.floor, grid).levels)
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

    def reject(self, frame, reason="stalled"):
        if self.via:
            if self.trace:
                self.via_refusals.append(dict(via=self.via, frame=frame, reason=reason))
            self.rejected[self.via] = frame + 10 * self.game.config.step
            self.via = None

    def stalled(self, frame, point):
        x, _, z = point
        if self.walking.last_stall and math.dist(self.walking.last_stall, (x, z)) < FINE:
            self.walking.mark((x, z), FINE)
        self.walking.last_stall = x, z
        self.obstacles[x, z] = frame + 150
        self.reject(frame)

    def stalled_climb(self, frame, link, contact):
        """Return whether to climb down. A failed grip belongs to this face only."""
        x, _, z = link.position
        if any(math.dist((x, z), p) <= 5 for p in self.walking.climb_stalls):
            self.block_wall(*contact)
            return True
        self.walking.climb_stalls.append((x, z))
        if link.facing_b:
            dx, dz = link.facing_b
            self.obstacles[x + 2 * dx, z + 2 * dz] = frame + 300
            self.reject(frame)
        return False

    def block_wall(self, position, facing):
        """Exclude the wall just ahead, even if Link lands directly underneath the contact."""
        self.failed_walls[tuple(position)] = facing
        self.via = None

    def failed_faces(self, level):
        """An approach can fail under a perfectly walkable rim or another shelf."""
        for (x, y, z), facing in self.failed_walls.items():
            if abs(y - level) <= 3:
                yield (x, z), facing

    def detour_wall(self, position, facing, frame, enemies):
        """From the foot, look for a different corridor past the failed face."""
        self.block_wall(position, facing)
        self.relaxed = []
        wide = self.game.ground(33, COARSE, up=120, down=200)
        # The face just tested has no landing. Keep it out of this detour
        # even when discounting older failures on other parts of the wall.
        fixed = self.hazards.blocked(wide) | self._wall_cells(wide, [(position[::2], facing)])
        for stage in chain([None], self._preferences(position, enemies, wide_only=True)):
            if stage:
                self.relaxed.append(stage)
            avoid = fixed | self._failed_climbs(wide)
            if "rejected vias" not in self.relaxed:
                avoid.update(_indices(wide, self.rejected))
            path = _plan(plan_coarse, wide, self.goal, blocked=avoid, **self._terrain(wide, enemies))
            if not _leads_on(wide, path, self.goal):
                continue
            if (wide.contains(*self.goal) and self.goal_y is not None
                    and abs(path[-1][1] - self.goal_y) > max(6, self.arrival)):
                continue  # The coarse cell is under the destination.
            self._waypoint(wide, path, frame)
            if self.via is not None:
                return True
        return False

    def _waypoint(self, wide, path, frame):
        self.via = subgoal(wide, path)
        if self.via is not None:
            self.through = _leads_on(wide, path, self.hazards.destination)
            index = next(i for i, (a, _, b) in enumerate(path) if (a, b) == self.via)
            self.beyond = path[index + 1:]
            self.scan_at = frame + 3 * self.game.config.step
            self.start_distance = math.dist((wide.x, wide.z), self.via)

    def _failed_climbs(self, grid):
        if "failed walls" in self.relaxed:
            return set()
        return self._wall_cells(grid, self.failed_faces(grid.y))

    @staticmethod
    def _wall_cells(grid, faces):
        blocked = set()
        for (x, z), (fx, fz) in faces:
            for i, j in _discs(grid, [(x, z)], max(6, 1.5 * grid.spacing), shrink=False):
                a, b = grid.point(i, j)
                if (a - x) * fx + (b - z) * fz > 0.25:
                    blocked.add((i, j))
        return blocked

    def _arrival_cell(self, fine, blocked):
        """The target can round to Link's own cell at the foot of a short climb."""
        options = []
        for j, row in enumerate(fine.heights):
            for i, h in enumerate(row):
                if h is None or abs(h - self.goal_y) > self.arrival or (i, j) in blocked:
                    continue
                point = fine.point(i, j)
                distance = math.dist(point, self.goal)
                if distance <= self.arrival:
                    options.append((distance, point))
        return min(options)[1] if options else self.goal

    def path(self, position, frame, *, enemies=()):
        self.water.begin()
        self.margins.clear()
        self.shoulders.clear()
        self.turn_drops.clear()
        self.clearance_refusals.clear()
        grids = []
        via = self.via

        def scan(n, spacing, *, up, down):
            grid = self.game.ground(n, spacing, up=up, down=down)
            args = dict(n=n, spacing=spacing, up=up, down=down)
            grids.append(dict(args=args, **vars(grid)))
            return grid

        # A retry changes masks, never the terrain sampled at this hold.
        if not self.trace:
            scan = self.game.ground
        fine = self.fine = _fine_grid(scan)
        self.wide = None
        self.obstacles = {p: end for p, end in self.obstacles.items() if end > frame}
        self.rejected = {p: end for p, end in self.rejected.items() if end > frame}
        self.peaks = set(_spikes(fine, self.water.mask(fine)[0]) if self.water.map else _spikes(fine))
        self.spikes.update((round(a), round(b)) for a, b in self.peaks)
        self.spikes = set(sorted((p for p in self.spikes if math.dist(p, position[::2]) <= 60),
                                 key=lambda p: math.dist(p, position[::2]))[:MAX_SPIKES])
        self.relaxed = []
        self.ignored_objects = set()
        stages = iter(self._preferences(position, enemies))
        rejected = self.rejected.copy()
        while True:
            path = self._path(position, frame, enemies, scan)
            if self.water.check(position, path):
                path = []
            if path or self.watch.memory.failure:
                break
            stage = next(stages, None)
            if stage is None:
                break
            # A via which failed *because* of a mask gets a fair trial
            # without it. Retain older rejections until their own turn.
            self.rejected = rejected.copy()
            self.relaxed.append(stage)
            self.via = None
        if not path and self.hazards.destination == self.goal:
            self.water.blocking = self.water.separates_goal(fine, self.arrival)
        if "objects" in self.relaxed:
            # A fresh object on this stride still merits a replan.
            self.ignored_objects = set(self.walking.objects)
        # Check the actual result, including substituted end points,
        # Guardian legs and fallbacks. Already measured cells are cached.
        self._measure_turns(position, path)
        if self.trace is None:
            return path
        air = self.hazards.air
        self.trace(dict(position=position, frame=frame, goal=self.goal, destination=self.hazards.destination,
                        via_before=via, via_after=self.via, arrival=self.arrival, spikes=sorted(self.spikes),
                        relaxed=self.relaxed.copy(),
                        rejected=sorted(self.rejected.items()), obstacles=sorted(self.obstacles.items()),
                        failed_walls=sorted(self.failed_walls.items()), drops=self.walking.drops.copy(),
                        objects=sorted(self.walking.objects.items()),
                        edges=[dict(position=p, drop=d) for p, d in self.walking.edges.items()],
                        narrow=[p for p, safe in self.margins.items() if not safe],
                        clearance_refusals=[dict(r, retained=r["cell"] in path) for r in self.clearance_refusals],
                        via_refusals=self.via_refusals.copy(),
                        water=self.water.samples,
                        swim=[dict(surface=s.surface, points=sorted(s.points)) for s in self.swims],
                        last_swim=self.last_swim, ice=sorted(self.hazards.ice),
                        temperature=self.hazards.previous.temperature if self.hazards.previous else None,
                        cold=sorted(self.hazards.cold | {m.cold for m in air.marks}),
                        cold_entry=vars(air.entry) if air.entry else None,
                        cold_marks=[vars(mark) for mark in air.marks], cold_visits=air.visits, dash=air.dash,
                        cold_ticks=list(self.hazards.ticks), hurry=self.hazards.hurry, max_stamina=self.max_stamina,
                        enemies=enemies, avoid_enemies=self.avoid_enemies, path=path.copy(), grids=grids,
                        guardians=list(self.watch.guards), eyes=list(self.watch.guards.values()),
                        facing_estimates=self.watch.facings,
                        exposed=sorted(p for p in self.watch.exposed_points if math.dist(p, position[::2]) <= 40),
                        guardian_chain=self.watch.memory.chain, chain_index=self.watch.memory.index,
                        searches=self.watch.memory.searches,
                        failed_attempts=self.watch.memory.failed_attempts,
                        failed_runs=sorted(self.watch.memory.failed)))
        self.via_refusals.clear()
        return path

    def _preferences(self, position, enemies, *, wide_only=False):
        """Old journey evidence first, temporary route refusals next, enemy buffer last."""
        # Record the first scan where a class was present. For ties, try
        # dropping an inferred mark before a measured edge.
        active = [reason for _, _, reason in self.walking.drops]
        if not wide_only:
            if self.spikes:
                active.append("spikes")
            if self.obstacles:
                active.append("obstacles")
            if any(self.fine.contains(*p) for p in self.walking.objects):
                active.append("objects")
        if any(self.failed_faces(position[1])):
            active.append("failed walls")
        if not wide_only and self.walking.edges:
            active.append("remembered edges")
        order = self.walking.preference_order
        order.extend(k for k in active if k not in order)
        stages = [k for k in order if k in active]
        if self.rejected:
            stages.append("rejected vias")
        if self.avoid_enemies and enemies:
            stages.append("enemy avoidance")
        # Try the best escape found with the usual descent rules first.
        # The final attempt permits a known floor up to the safety limit.
        if not wide_only:
            stages.append("descent checks")
        return stages

    def _path(self, position, frame, enemies, scan):
        """Choose a nearby aim point, then check it at walking resolution.

        Reconsider distant routes every three game seconds. A failed local approach
        can try another corridor immediately using the same pair of scans.
        """
        x, y, z = position
        here = x, z
        goal = self.hazards.destination
        distance = math.dist(here, goal)
        fine = self.fine
        relaxed = self.relaxed
        rejected = set() if "rejected vias" in relaxed else set(self.rejected)
        terrain = self._terrain(fine, enemies)
        if (goal == self.goal and terrain["flooded"] and fine.contains(*goal)
                and _indices(fine, [goal]) <= terrain["flooded"]):
            # A path ending on the bank cannot finish a walk to an
            # underwater goal. This test is only for the actual goal.
            # A temporary warm foothold still needs a local escape plan.
            nearby = _discs(fine, [goal], self.arrival + FINE / math.sqrt(2), shrink=False)
            if nearby <= terrain["flooded"]:
                return []
        terrain["relax_descent"] = "descent checks" in relaxed
        terrain["objects"] = [] if "objects" in relaxed else [
            (p, r) for p, r in self.walking.objects.items() if fine.contains(*p)]
        if "remembered edges" not in relaxed:
            terrain["objects"].extend(((a, b), 0.75) for (a, h, b), drop in self.walking.edges.items()
                                      if abs(y - h) <= FINE and fine.contains(a, b)
                                      and (drop is None or drop + y - h > DANGER_DROP))
        mid = fine.n // 2
        # On a moving grid a steep hillside can produce a different set
        # of peaks each scan. Only the current ones are impassable. Keep
        # a preference to avoid older ones, without fencing off the hill.
        blocked = set()
        if "spikes" not in relaxed:
            blocked = _indices(fine, self.peaks)
            terrain["old_spikes"] = _indices(fine, self.spikes) - blocked
        blocked.discard((mid, mid))
        if "obstacles" not in relaxed:
            blocked.update(_indices(fine, self.obstacles))
        blocked.update(self.hazards.blocked(fine))
        blocked.update(self._failed_climbs(fine))
        watch = self.watch
        wide = None
        if watch.guards and goal == self.goal:
            return self._covered_path(position, fine, blocked, terrain)
        if (goal == self.goal and distance <= self.arrival and self.goal_y is not None
                and abs(y - self.goal_y) > self.arrival):
            goal = self._arrival_cell(fine, blocked)
            self.via = None

        if self.via:
            left = math.dist(here, self.via)
            # An enemy can move onto a cached subgoal. Pick a new one before
            # considering a passage through the disc. The terrain is still usable.
            occupied = terrain["discs"] and _indices(fine, [self.via]) & terrain["discs"]
            if occupied or left <= 4 or (distance <= 40 and not rejected):
                self.via = None
            elif frame >= self.scan_at:
                if left >= self.start_distance - 0.5:
                    rejected.add(self.via)
                    self.reject(frame, "no progress toward via")
                self.via = None

        direct = distance <= 40 and not rejected
        fallback = []
        excluded = set()
        for _ in range(4):
            if not direct and self.via is None:
                if wide is None:
                    wide = self.wide = self.wide or scan(33, COARSE, up=120, down=200)
                    wide_terrain = self._terrain(wide, enemies)
                avoid = _indices(wide, rejected) | self.hazards.blocked(wide)
                avoid.update(self._failed_climbs(wide))
                if excluded:
                    avoid.update(_off_deck(wide, fine, excluded))
                path = _plan(plan_coarse, wide, goal, blocked=avoid, **wide_terrain)
                self._waypoint(wide, path, frame)
                if self.via is None:
                    # Coarse cells can hide a usable narrow passage.
                    direct = True

            target = self.via or goal
            path = self._walking_path(position, target, blocked, terrain)
            if path:
                through = _leads_on(fine, path, target) and (not self.via or self.through)
                goal_y = self.goal_y if goal == self.goal else None
                lip = _trapped_drop(position, path, self.beyond if self.via else (), through,
                                    goal, self.arrival, goal_y)
                if lip and terrain["relax_descent"] and lip in path:
                    # Approach a questionable descent on the bank. Ask
                    # again with fresh scans before actually taking it.
                    return path[:path.index(lip) + 1]
                if lip and not terrain["relax_descent"]:
                    if direct and not through and wide is None:
                        # A local dead end may have a walkable continuation
                        # outside the fine scan. Ask before excluding the bank.
                        direct = False
                        continue
                    excluded = _deck(fine, blocked | terrain["flooded"], min(y, lip[1]))
                    blocked.update(excluded)
                    self.via = None
                    fallback = []
                    direct = distance <= 40
                    continue
                a, _, b = path[-1]
                if (math.dist((a, b), target) <= FINE / math.sqrt(2) + 0.01
                        or _arrives(path[-1], goal, self.arrival, goal_y)):
                    return path
                if not fallback:
                    fallback = path
            elif (not watch.visible and not watch.target_seen
                  and fine.heights[mid][mid] is not None and (mid, mid) not in blocked
                  and max(abs(x - target[0]), abs(z - target[1])) <= FINE / 2):
                return [(target[0], y, target[1])]
            if direct and (distance < 10 or wide is not None):
                break
            if self.via:
                rejected.add(self.via)
            self.reject(frame, "no local path to via")
            direct = False
        return fallback

    def _covered_path(self, position, fine, blocked, terrain):
        """Follow the committed leg instead of choosing a moving coarse subgoal."""
        watch = self.watch
        while True:
            leg = watch.leg(position, self.arrival)
            if not leg or watch.visible or leg[0][::2] in watch.exposed_points:
                return leg
            point = leg[-1]
            goal = point[::2]
            # Adjacent waypoints include the real top of a short wall, which
            # can disappear between the moving local grid's samples.
            if math.dist(position[::2], goal) <= 3.5:
                return leg
            avoid = _indices(fine, watch.memory.failed)
            avoid.update((i, j) for j in range(fine.n) for i in range(fine.n)
                         if cell(fine.point(i, j)) in watch.exposed_points)
            local = self._walking_path(position, goal, blocked | avoid, terrain)
            if local and math.dist(local[-1][::2], goal) <= 2:
                # End each local plan at the actual waypoint, including
                # the last piece of cover before an exposed crossing.
                return [*local[:-1], point]
            # A shifted scan can miss the far end of a narrow corridor.
            # Try the next surveyed step before declaring the leg blocked.
            m = watch.memory
            if m.index < len(m.chain) and math.dist(position[::2], m.chain[m.index][::2]) <= 3.5:
                return [m.chain[m.index]]
            if "descent checks" not in self.relaxed:
                return []
            watch.block(goal)

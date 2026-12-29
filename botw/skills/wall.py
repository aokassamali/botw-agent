"""Look below an overhang from open air. Coordinates on a face are right, up and depth."""

import math
from dataclasses import dataclass, field
from functools import lru_cache

from ..watermap import installed
from .planner import pitch_reach
from .water import WaterGrid


OUTSIDE = -6
INSIDE = 16
LEVEL = 0.6
MIN_RISE = 6
MIN_DEPTH = 0.8
PROBE_HEIGHT = 3  # One unit above the headroom check, to expose an inward slope under a lip.
FAN = [(math.cos(i * math.tau / 48), math.sin(i * math.tau / 48)) for i in range(48)]
FAN_REACH = 3
JUMP_REACH = 2.5


def _cast(game, segments):
    batch = []
    for segment in segments:
        batch.append(segment)
        if len(batch) == 256:
            yield from game.rays(batch)
            batch.clear()
    if batch:
        yield from game.rays(batch)


@dataclass(frozen=True)
class Landing:
    side: float
    y: float
    depth: float
    patch_size: float = field(default=0, compare=False)

    def travel(self, other):
        # Stick diagonals cover both axes at once. Normal motion follows the contour of the rock.
        return math.hypot(self.side - other.side, self.y - other.y)


def wall_ahead(route, position, goal_y, path, approach, rise):
    """Cheap gate using only the grids the walking planner already paid for."""
    x, y, z = position
    goal = route.hazards.destination
    reach = pitch_reach(route.max_stamina)
    distance = math.dist((x, z), goal)
    high_goal = goal_y is not None and goal_y - y > reach
    # A low scan on a shelf may show the same height continuing into the rock.
    # Look for a drop behind, including on a start one pitch below the rim.
    if goal_y is not None and goal_y - y > 6 and distance <= 20:
        if high_goal and (not path or path[-1][1] < goal_y - 6):
            return True
        m = route.fine.n // 2
        if any(h is None or y - h > 6 for row in route.fine.heights[m-2:m+3]
               for h in row[m-2:m+3]):
            return True
    if path and approach > 6 and math.dist((path[-1][0], path[-1][2]), goal) < 3:
        return False
    if path and approach > 6 and math.dist((path[-1][0], path[-1][2]), (x, z)) > 9:
        return False  # Follow the walkable detour.
    if high_goal and approach <= 6 and rise > 4:
        return True
    for grid in (route.fine, route.wide):
        if grid is None:
            continue
        m = grid.n // 2
        r = math.ceil(8 / grid.spacing)
        for j in range(m-r, m+r+1):
            for i in range(m-r, m+r+1):
                h = grid.heights[j][i]
                if (h is None or h - y > reach) and math.dist(grid.point(i, j), goal) < distance:
                    return True
    return False


def find_wall(game, position, goal, reach, goal_y, *, attached=False):
    """Estimate the inward normal from the rim on the high scan, even when Link is under it."""
    x, y, z = position
    grid = game.ground(33, 1, up=200, down=60)
    threshold = min(reach, max(6, goal_y - y - 3)) if goal_y is not None else reach
    if attached:
        threshold = 0.05  # A hanging start can be just below the rim.
    high = {(i, j) for j, row in enumerate(grid.heights) for i, h in enumerate(row)
            if h is not None and h - y > threshold}
    edges = []
    for i, j in high:
        px, pz = grid.point(i, j)
        distance = math.hypot(px - x, pz - z)
        if distance > 11 or all((i + di, j + dj) in high for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            continue
        # Average over a few cells to smooth a staircase on an oblique face.
        dx = dz = 0
        for a in range(-3, 4):
            for b in range(-3, 4):
                if (i+a, j+b) in high:
                    dx += a
                    dz += b
        size = math.hypot(dx, dz)
        if size < 8:
            continue
        fx, fz = dx / size, dz / size
        if (goal[0] - px) * fx + (goal[1] - pz) * fz < -1:
            continue
        score = distance + 0.25 * math.dist((px, pz), goal)
        edges.append((score, px, pz, fx, fz, grid.heights[j][i]))
    if not edges:
        return None
    _, px, pz, fx, fz, top = min(edges)
    wall = Wall(game, px, pz, fx, fz, top, reach)
    if wall.water:
        wall.water = WaterGrid(wall.water, grid)
    return wall


class Wall:
    def __init__(self, game, x, z, fx, fz, top, reach):
        self.game = game
        self.water = installed(game)
        self.x, self.z = x, z
        self.fx, self.fz = fx, fz
        self.top = top
        self.reach = reach
        self.landings = set()
        self.failed = {}
        self.missed = []
        self.failed_mounts = []
        self.attempts = []
        # World positions survive a re-scan with a different face normal.
        self.jump_spots = {}

    def point(self, side, y, depth):
        return (self.x + self.fx * depth - self.fz * side, y,
                self.z + self.fz * depth + self.fx * side)

    def local(self, point):
        x, y, z = point
        x, z = x - self.x, z - self.z
        return Landing(z * self.fx - x * self.fz, y, x * self.fx + z * self.fz)

    def centre(self, landing):
        return self.point(landing.side, landing.y, landing.depth)

    def describe(self, p):
        return dict(position=self.centre(p), patch_size=p.patch_size)

    def across(self, side, y, end=INSIDE):
        return self.point(side, y, OUTSIDE), self.point(side, y, end)

    def fronts(self, samples):
        for hit in _cast(self.game, (self.across(side, y) for side, y in samples)):
            yield None if hit is None else OUTSIDE + (INSIDE - OUTSIDE) * hit

    def _samples(self, here, wider, minimum):
        """Every two units of headroom get a ray start. Keep the outermost sample of each strip."""
        samples = {}
        ceiling = min(self.top, here.y + (self.reach if wider else 2 * self.reach))
        starts = range(2, min(201, math.ceil(ceiling - here.y) + 4), 2)
        grids = [wider] if wider else (self.game.ground(33, 1, up=up, down=1) for up in starts)
        for grid in grids:
            for j, row in enumerate(grid.heights):
                for i, h in enumerate(row):
                    if h is None or h < here.y + minimum or h > ceiling + LEVEL:
                        continue
                    x, z = grid.point(i, j)
                    p = self.local((x, h, z))
                    if OUTSIDE + 1 < p.depth < INSIDE:
                        key = round(p.side), round(h, 1)
                        samples[key] = min(samples.get(key, INSIDE), p.depth)
        return samples

    def _sides(self, here):
        """A diagonal can reach beyond the 16-unit half-width of a ground scan.

        Look for the front receding, then measure the shelf
        height with a short downward ray. This also works under a roof.
        """
        columns = []
        for k in range(16, math.ceil(self.reach)):
            height = min(self.top - here.y, math.sqrt(self.reach ** 2 - k ** 2))
            for s in (round(here.side) - k, round(here.side) + k):
                columns.extend((s, here.y + j) for j in range(MIN_RISE - 1, math.ceil(height) + 2))
        steps = []
        previous = None
        for (s, h), d in zip(columns, self.fronts(columns)):
            if previous and previous[0] == s and (d is None or d - previous[1] >= MIN_DEPTH):
                steps.append((s, h, previous[1] + MIN_DEPTH / 2))
            previous = (s, d) if d is not None else None
        probes = ((self.point(s, h+0.5, d), self.point(s, h-1.5, d)) for s, h, d in steps)
        return {(s, round(h + 0.5 - 2 * hit, 1)): d for (s, h, d), hit in zip(steps, _cast(self.game, probes))
                if hit is not None}

    def _check(self, samples):
        """Reject closed faces cheaply, then measure the exposed floor from its centre."""
        results = []
        possible = []
        # Compare the first contact just below the shelf with the first at
        # waist height. Both rays enter from the same side in open air.
        faces = self.fronts((s, h + dy) for s, h in samples for dy in (-0.45, 0.8))
        for (s, h), depth in samples.items():
            lip, back = next(faces), next(faces)
            if depth == OUTSIDE:
                # A descent to the floor ends on the near side of the rock.
                lip = None if back is None else back - 2.1
            if lip is None:
                results.append((Landing(s, h, depth), "no wall below"))
            elif back is not None and back < max(lip + MIN_DEPTH, depth) - 1e-5:
                results.append((Landing(s, h, depth), "closed to outside"))
            else:
                # Aim halfway into a bump. On the rim stay near the edge.
                width = back - lip if back is not None else math.inf
                middle = min(2, width / 2) if back is not None else 1.1
                possible.append((Landing(s, h, lip + middle), width))

        def probes(p, width, radius):
            # Rotate the cross on a shallow shelf so all four points still
            # lie half a unit from the centre without touching the back wall.
            a, b = (radius, 0) if width > 1 else (radius / math.sqrt(2),) * 2
            for ds, dd in ((a, b), (-a, -b), (-b, a), (b, -a)):
                yield down(p, ds, dd)

        def down(p, ds, dd):
            return (self.point(p.side + ds, p.y + 0.7, p.depth + dd),
                    self.point(p.side + ds, p.y - 0.7, p.depth + dd))

        hits = _cast(self.game, (ray for p, w in possible for ray in (down(p, 0, 0), *probes(p, w, 0.5))))
        level = []
        for p, width in possible:
            patch = [next(hits) for _ in range(5)]
            if None in patch or (max(patch) - min(patch)) * 1.4 > LEVEL:
                results.append((p, "no level footing"))
            else:
                level.append((Landing(p.side, round(p.y + 0.7 - patch[0] * 1.4, 3), p.depth), width, patch))

        # Check head clearance over the actual centre height only. Extra
        # floor probes rank roomy patches, never disqualify a usable 1x1.
        def clearance(p, width):
            # The measured floor can differ from the original grid sample.
            # Check access at the actual waist height of the chosen centre.
            yield self.across(p.side, p.y + 0.8, p.depth)
            yield self.point(p.side, p.y + 0.02, p.depth), self.point(p.side, p.y + 2, p.depth)
            # Start outside the exposed lip. A vertical ray alone can begin
            # behind a one-sided face and report an interior surface.
            lip = p.depth - (min(2, width / 2) if math.isfinite(width) else 1.1)
            outside = lip - 1.5
            yield self.across(p.side, p.y + 1.5, outside)
            yield self.point(p.side, p.y + 1.5, outside), self.point(p.side, p.y + 1.5, p.depth)
            # Independently prove that each of the five support rays starts
            # in air, then remeasure the floor from those exposed origins.
            for start, end in (down(p, 0, 0), *probes(p, width, 0.5)):
                q = self.local(start)
                height = p.y + PROBE_HEIGHT
                yield self.across(q.side, height, q.depth)
                yield (start[0], height, start[2]), end
            for radius in (1, 1.5):
                if width >= 2 * radius:
                    yield from probes(p, width, radius)

        hits = _cast(self.game, (ray for p, w, _ in level for ray in clearance(p, w)))
        for p, width, patch in level:
            blocked, ceiling = next(hits), next(hits)
            outside, head = next(hits), next(hits)
            support = [(next(hits), next(hits)) for _ in range(5)]
            heights = [(patch[0] - v) * 1.4 for v in patch]
            size = 1
            for span in (2, 3):
                if width < span:
                    break
                ring = [next(hits) for _ in range(4)]
                if None in ring or size != span - 1:
                    continue
                heights.extend(0.7 - h * 1.4 for h in ring)
                if max(heights) - min(heights) <= LEVEL:
                    size = span
            reason = None
            if blocked is not None:
                reason = "closed to outside"
            elif ceiling is not None:
                reason = "insufficient headroom"
            elif outside is not None or head is not None:
                reason = "head blocked from outside"
            elif any(block is not None or hit is None for block, hit in support):
                reason = "floor probe not in open air"
            elif any(abs(PROBE_HEIGHT - hit * (PROBE_HEIGHT + 0.7) - relative) > 0.02
                     for (_, hit), relative in zip(support, heights)):
                reason = "floor hidden from open air"
            elif self.water and self.water.wet(*self.centre(p)):
                reason = "under water"
            results.append((Landing(p.side, p.y, p.depth, size), reason))
        return results

    def scan(self, here, *, wider=None, minimum=MIN_RISE):
        samples = self._samples(here, wider, minimum)
        if wider is None:
            samples.update(self._sides(here))
        results = [(p, reason) for p, reason in self._check(samples) if p.y - here.y >= minimum]
        self.landings.update(p for p, reason in results if reason is None)
        return [dict(**self.describe(p), confirmed=reason is None, reason=reason or "open, level and clear")
                for p, reason in results]

    def connected(self, a, b, *, attached=False):
        """An open line parallel to the pitch and exposed rock all the way between its ends."""
        outside = (self.point(a.side, a.y+1, OUTSIDE), self.point(b.side, b.y+1, OUTSIDE))
        path, start = self.game.rays([outside, self.across(a.side, a.y+1, a.depth)])
        n = max(1, math.ceil(a.travel(b) / 2))
        if path is not None:
            reason = "outside line blocked"
        elif not attached and start is not None:
            reason = "start blocked from outside"
        elif None in self.fronts((a.side + (b.side - a.side) * (i + 0.5) / n,
                                   a.y + (b.y - a.y) * (i + 0.5) / n) for i in range(n)):
            reason = "gap in wall face"
        else:
            return True
        self.failed[a, b] = reason
        return False

    def at_base(self, here):
        lip, = self.fronts([(here.side, here.y - 0.4)])
        # A missed front, or a lip just behind Link's heels, is not proof
        # of safe ground. Require an actual floor on the outward side.
        d = (here.depth if lip is None else min(here.depth, lip)) - 1
        floor, = self.game.rays([(self.point(here.side, here.y + 0.7, d),
                                  self.point(here.side, here.y - MIN_RISE, d))])
        return floor is not None

    def failed_mount(self, here, side):
        # A push can finish beside the intended footing, especially on rubble.
        return (any(abs(p.y - here.y) <= LEVEL and abs(p.side - side) < 0.5 for p in self.failed_mounts)
                or any(p and abs(p.y - here.y) <= LEVEL and abs(p.side - side) < 0.5 for _, p in self.attempts))

    def mount(self, here, side):
        """Check the whole walk to the rock, including the last step across a shelf."""
        if self.failed_mount(here, side):
            return None
        depth, = self.fronts([(side, here.y + 0.8)])
        if depth is None:
            return None
        foot = Landing(side, here.y, depth - 0.4)
        return foot if self._walkable(here, foot) else None

    def _walkable(self, here, foot):
        n = max(1, math.ceil(math.hypot(here.side - foot.side, here.depth - foot.depth)))
        probes = [(self.point(here.side, here.y + 1, here.depth), self.point(foot.side, here.y + 1, foot.depth))]
        for i in range(1, n + 1):
            s = here.side + (foot.side - here.side) * i / n
            d = here.depth + (foot.depth - here.depth) * i / n
            probes.append((self.point(s, here.y + 0.7, d), self.point(s, here.y - 0.7, d)))
        obstacle, *supports = _cast(self.game, probes)
        return obstacle is None and None not in supports

    def other_mounts(self, here, target):
        """Enter a different stretch of the base, preferably towards the landing."""
        sign = 1 if target.side >= here.side else -1
        for distance in (2.5, 2, 3, 1.5, 3.5, 4, 1, 0.6):
            for ds in (sign * distance, -sign * distance):
                side = here.side + ds
                if self.failed_mount(here, side):
                    continue
                depth, = self.fronts([(side, here.y + 0.8)])
                if depth is None:
                    continue
                foot = Landing(side, here.y, depth - 0.4)
                if foot.travel(target) > self.reach or not self.connected(foot, target):
                    continue
                # Approach parallel to the wall before pushing in. A bulge
                # can block a straight walk from the old contact to the new.
                for back in (0.8, 0):
                    via = Landing(side, here.y, foot.depth - back)
                    if self._walkable(here, via) and (not back or self._walkable(via, foot)):
                        yield via, foot
                        break

    def _fan(self, here):
        """Measure the local face, which may turn well away from the distant rim."""
        x, y, z = self.centre(here)
        start = (x, y + 1.1, z)
        rays = [(start, (x + FAN_REACH * dx, start[1], z + FAN_REACH * dz)) for dx, dz in FAN]
        hits = [math.inf if hit is None else hit * FAN_REACH for hit in self.game.rays(rays)]
        nearest = min(hits)
        if not math.isfinite(nearest):
            return None, []
        i = hits.index(nearest)
        normal = FAN[i]
        # Estimate the tangent from hits either side of the nearest one.
        # Never fit across a break in the rock or around a sharp corner.
        for width in (2, 1):
            a, b = i - width, (i + width) % len(FAN)
            if max(hits[a], hits[b]) > nearest + 0.25:
                continue
            dx, dz = (v * hits[b] - u * hits[a] for u, v in zip(FAN[a], FAN[b]))
            size = math.hypot(dx, dz)
            if size > 0.01 and dz * normal[0] - dx * normal[1] > 0.9 * size:
                normal = dz / size, -dx / size
                break
        return normal, sorted(zip(hits, FAN))

    def local_face(self, here):
        return self._fan(here)[0]

    def grip(self, here):
        normal, hits = self._fan(here)
        choices = []
        for hit, direction in hits:
            if hit > JUMP_REACH:
                break
            dx, dz = direction
            if not choices and dx * normal[0] + dz * normal[1] > 0.94:
                choices.append(normal)
            choices.append(direction)
        # At the tip of a shelf, the short side of a rib can be closer
        # than the wall. Prefer hits facing into the pitch within 60°.
        return sorted(choices, key=lambda d: d[0] * self.fx + d[1] * self.fz < 0.5)

    def grip_distance(self, position, dx, dz):
        """Check the actual bearing, including a normal fitted between two fan rays."""
        x, y, z = position
        chest = x, y + 1.1, z
        hit, = self.game.rays([(chest, (x + JUMP_REACH * dx, chest[1], z + JUMP_REACH * dz))])
        return None if hit is None else hit * JUMP_REACH

    def floor_under(self, position, level):
        """A rest needs actual floor at the feet, even when rock would stop a step."""
        x, y, z = position
        hit, = self.game.rays([((x, y + LEVEL, z), (x, y - LEVEL, z))])
        return hit is not None and abs(y + LEVEL - 2 * LEVEL * hit - level) <= 0.3

    def drop_clearance(self, position, level):
        """Distance to missing ledge floor within three units, excluding solid wall."""
        x, y, z = position
        bearings = FAN[::3]
        sides = self.game.rays([((x, y + h, z), (x + 3 * dx, y + h, z + 3 * dz))
                                for dx, dz in bearings for h in (0.5, 1.1)])
        barriers = [3 * max(knee, chest) if knee is not None and chest is not None else math.inf
                    for knee, chest in zip(sides[::2], sides[1::2])]
        probes = [(d, x + dx * d, z + dz * d) for d in (i / 8 for i in range(1, 25))
                  for (dx, dz), wall in zip(bearings, barriers) if d < wall]
        hits = _cast(self.game, (((u, level + 1, v), (u, level - 1, v)) for _, u, v in probes))
        return next((d for (d, _, _), hit in zip(probes, hits) if hit is None), 3.0)

    def safe_shift(self, start, end, level, clearance):
        """Check a short sideways walk on the same shelf before moving the feet."""
        x, _, z = start
        dx, dz = end[0] - x, end[2] - z
        n = max(1, math.ceil(math.hypot(dx, dz) / 0.125))
        points = [(x + dx * i / n, z + dz * i / n) for i in range(1, n + 1)]
        rays = (((u, level + 0.6, v), (u, level - 0.6, v)) for u, v in points)
        if any(hit is None or abs(0.6 - 1.2 * hit) > 0.3 for hit in _cast(self.game, rays)):
            return False
        # A return through the original rest can traverse a longer stretch.
        return all(self.drop_clearance((u, level, v), level) >= clearance for u, v in points[::-2])

    def preferred_rest(self, planned):
        """Reuse a successful standing spot only on the same confirmed patch."""
        point = self.centre(planned)
        good = [p for p, held in self.jump_spots.items() if held and abs(p[1] - planned.y) <= 0.3
                and math.dist(point, p) <= max(1, planned.patch_size / 2)]
        for p in sorted(good, key=lambda p: math.dist(point, p)):
            if self.safe_shift(point, p, planned.y, self.drop_clearance(point, planned.y)):
                q = self.local(p)
                return Landing(q.side, planned.y, q.depth, planned.patch_size)
        return planned

    def supported(self, position, dx, dz, level, *, descending=False):
        """A drop before the rock is unsafe. A probe inside the rock needs no floor."""
        x, y, z = position
        steps = (0.5, 1.0)
        rays = [((x, y + h, z), (x + dx, y + h, z + dz)) for h in (0.5, 1.1)]
        rays.extend(((x + d * dx, level + 1, z + d * dz),
                     (x + d * dx, level - 1, z + d * dz)) for d in steps)
        knee, chest, *floor = self.game.rays(rays)
        if descending:
            # Outward steps must stop on the shelf itself. The sloping
            # last strip and a rib deflecting a push are not safe footing.
            return all(hit is not None and abs(1 - 2 * hit) <= 0.3 for hit in floor)
        # The horizontal rays are one unit long, so fractions are distances.
        rock = min((hit for hit in (knee, chest) if hit is not None), default=math.inf)
        return all(hit is not None or rock <= d for d, hit in zip(steps, floor))

    def lower(self, here, *, minimum=MIN_RISE):
        """On a mid-wall start there may be no trail. Look under the current shelf for a way down."""
        samples = {}
        top = here.y - min(1, minimum)
        columns = [(round(here.side) + s, d) for s in range(-16, 17) for d in range(OUTSIDE, INSIDE)]
        segments = ((self.point(s, top, d), self.point(s, top - self.reach, d)) for s, d in columns)
        for (s, d), hit in zip(columns, _cast(self.game, segments)):
            if hit is not None:
                y = round(top - hit * self.reach, 1)
                if minimum <= here.y - y <= self.reach:
                    samples.setdefault((s, y), d)
        # The floor extends into the open half-space. Its landing is at the base of the face.
        candidates = self._check(samples)
        for p, reason in candidates:
            if reason is None:
                self.landings.add(p)
        return candidates

    def missed_pitch(self, a, b):
        # A miss can put Link on a slightly different part of the same floor.
        return any(abs(a.y - start.y) < MIN_RISE and b.travel(end) < 3 for start, end in self.missed)

    def disconnected(self, here):
        """Explain the confirmed options left above a failed approach."""
        options = []
        for p in sorted(self.landings, key=lambda p: (p.y, p.side)):
            if p.y <= here.y + LEVEL:
                continue
            if self.missed_pitch(here, p):
                reason = "previously missed"
            elif p.y - here.y < MIN_RISE:
                reason = "walking step"
            elif here.travel(p) > self.reach:
                reason = "beyond pitch reach"
            else:
                reason = next((why for (a, b), why in self.failed.items()
                               if b == p and abs(a.y - here.y) <= LEVEL), "no supported approach to wall")
            options.append(dict(**self.describe(p), travel=here.travel(p), reason=reason))
        return options

    def _room(self, p):
        """How far can we miss on either side without leaving the standable strip?"""
        sides = {q.side for q in self.landings if abs(q.y - p.y) <= LEVEL}
        room = 0
        while p.side - room - 1 in sides and p.side + room + 1 in sides:
            room += 1
        return room

    def choose(self, here, *, from_grip=False):
        """Search the ascending graph. Test the preferred chain, then remove unverified edges."""
        room = lru_cache(None)(self._room)

        @lru_cache(None)
        def best(a):
            if a.y >= self.top - LEVEL:
                return ()
            options = []
            for b in self.landings:
                if b.y < a.y + MIN_RISE or a.travel(b) > self.reach:
                    continue
                failure = self.failed.get((a, b))
                if failure and not (from_grip and a == here and failure == "start blocked from outside"):
                    continue
                if self.missed_pitch(a, b):
                    continue
                options.append((b, *best(b)))
            if not options:
                return ()
            # Treat small undulations on a ledge as the same height. Use
            # the same tolerance for ties in travel across that surface.
            highest = max(c[-1].y for c in options)
            options = [c for c in options if c[-1].y >= min(highest, self.top) - LEVEL]
            # Past the rim, extra height is walking terrain. Prefer a
            # nearby exit over a longer traverse to a high point inland.
            gain = min(self.top, max(c[0].y for c in options))
            if gain >= self.top - LEVEL:
                return min((c for c in options if c[0].y >= self.top - LEVEL),
                           key=lambda c: (abs(c[0].side - a.side), a.travel(c[0]), -c[0].patch_size))
            options = [c for c in options if c[0].y >= gain - LEVEL]
            shortest = min(a.travel(c[0]) for c in options)
            return max((c for c in options if a.travel(c[0]) <= shortest + LEVEL),
                       key=lambda c: (c[0].patch_size, room(c[0]), -a.travel(c[0]), c[0].side))

        while chain := best(here):
            for a, b in zip((here, *chain), chain):
                # A confirmed grip at the current feet needs no approach
                # through rubble behind Link. Still check the whole face.
                if not self.connected(a, b, attached=from_grip and a == here):
                    best.cache_clear()
                    break
            else:
                return chain
        return ()

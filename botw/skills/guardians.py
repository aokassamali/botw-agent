"""Map stationary Guardians once, then follow a chain of covered walks and short runs."""

import math
from bisect import bisect_right
from dataclasses import dataclass, field

from .. import walk
from .base import Status
from .footing import OUTER_RADIUS, RING, dangerous_drops
from .guardian_map import CELL, MARGIN, Region, cell, shelter_near, shelters, sight
from .planner import WALK_GRADE


WATCH_RADIUS = 70
# At the first 100-unit sighting on the approach to a group, another
# cannon can be just beyond 150 units (156.5 in the evaluation).
GROUP_RADIUS = 160
SIGHT_LIMIT = 80
BREAK_FRAMES = 40
STRIDE = 2
CROSSING_OVERRUN = 600  # Includes time spent in an automatic event.
MAX_REPLANS = 3
SURVEY_INTERVAL = 30
MAX_WAIT = 600
# Steady flat-ground motion measured in units per control frame at the ruins.
RUN_SPEED = 0.277
# The measured 6.1-unit retrace took 44 frames including the turn and
# braking at the last known foothold. Use that pace after losing control.
RETRACE_SPEED = 0.14
SPRINT_SPEED = 0.40
SPRINT_COST = 15
RESERVE = 0.25
LOOKAHEAD = 3
REVERSAL = 4
MIN_SEGMENT = 0.001


class RunLine:
    """A directed polyline with a monotone distance along it, in world units."""

    def __init__(self, start, path):
        self.points = [start]
        self.marks = [0.0]
        self.along = 0.0
        for point in path:
            length = math.dist(self.points[-1], point)
            if length > MIN_SEGMENT:
                self.marks.append(self.marks[-1] + length)
                self.points.append(point)

    @property
    def length(self):
        return self.marks[-1]

    def project(self, here):
        # A turn may cut the corner between two segments. Use the closest
        # forward projection, including when we passed a sample to one side.
        x, z = here
        best = math.inf
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            if self.marks[i + 1] < self.along:
                continue
            length = self.marks[i + 1] - self.marks[i]
            dx, dz = (b[0] - a[0]) / length, (b[1] - a[1]) / length
            d = min(length, max(0, (x - a[0]) * dx + (z - a[1]) * dz))
            error = math.hypot(a[0] + d * dx - x, a[1] + d * dz - z)
            if error < best:
                best = error
                self.along = max(self.along, self.marks[i] + d)

    def point(self, along):
        i = bisect_right(self.marks, along)
        if i >= len(self.points):
            return self.points[-1]
        t = (along - self.marks[i - 1]) / (self.marks[i] - self.marks[i - 1])
        return tuple(a + t * (b - a) for a, b in zip(self.points[i - 1], self.points[i]))

    def remaining(self):
        return self.points[min(len(self.points) - 1, bisect_right(self.marks, self.along)):]


def approach_strength(distance, stride):
    """Brake near a cover point, including a target closer than one input hold."""
    return min(1, max(0.35, distance / 2), distance / (RUN_SPEED * stride))


def _travel_frames(distance, speed, runout=0):
    """Include the slower final approach if the shadow starts close to the end."""
    if distance <= 0:
        return 0
    if not math.isfinite(distance) or not math.isfinite(speed) or speed <= 0:
        return math.inf
    # A shadow at the endpoint has no runout. Don't integrate past the
    # endpoint into a zero stick input, even with sampling roundoff.
    runout = max(0, runout)
    braking = min(distance, max(0, 2 - runout))
    frames = (distance - braking) / speed
    # Integrate the stick rule over just the last two units. Sprint is
    # released there, even if the rest of the crossing was a sprint.
    for i in range(math.ceil(4 * braking)):
        remaining = braking - i / 4
        strength = approach_strength(runout + remaining, STRIDE)
        frames += min(0.25, remaining) / strength / min(speed, RUN_SPEED)
    return math.ceil(frames) if math.isfinite(frames) else math.inf


def _near_route(body, position, goal):
    x, _, z = position
    dx, dz = goal[0] - x, goal[1] - z
    length = dx * dx + dz * dz
    t = ((body[0] - x) * dx + (body[2] - z) * dz) / length if length else 0
    t = max(0, min(1, t))
    return math.hypot(body[0] - x - t * dx, body[2] - z - t * dz) <= WATCH_RADIUS


@dataclass
class SightMemory:
    guardians: dict = field(default_factory=dict)
    surveyed: bool = False
    group_scanned: bool = False
    region: Region | None = None
    chain: tuple = ()
    index: int = 0
    searches: int = 0
    failed_attempts: int = 0
    failed: set = field(default_factory=set)
    recovering: bool = False
    waited: int = 0
    next_survey: int = 0
    failure: str = ""
    failed_crossing: dict | None = None
    frames: int = 0
    hidden: int = BREAK_FRAMES

    def invalidate(self):
        self.region = None
        self.chain = ()
        self.index = self.searches = self.failed_attempts = 0
        self.failure = ""
        self.failed.clear()
        self.failed_crossing = None


class GuardianWatch:
    def __init__(self, game, goal, goal_y):
        self.game = game
        self.goal = goal
        self.goal_y = goal_y
        self.capacity = 1000
        self.memory = SightMemory()
        self.visible = self.target_seen = False
        self.frame = None
        self.interrupted_at = None
        self.resuming = False
        self.seeking = False
        self.maximum = 0
        self.cover = None
        self.trail = []
        self.line = None
        self.sprinting = False
        self.refill = False
        self.returning = False
        self.exposed_points = set()
        self.advanced = False

    @property
    def guards(self):
        return self.memory.guardians

    @property
    def frames(self):
        return self.memory.frames

    def _actors(self, position, actors, *, group=False):
        bodies, eyes = {}, []
        for name, point, life in actors:
            if name == "GuardianBeamCannon":
                eyes.append(point)
            elif name.startswith("Enemy_Guardian"):
                bodies[point] = life
        for body, life in bodies.items():
            if life is not None and life <= 0:
                self.guards.pop(body, None)
            elif group or body in self.guards or _near_route(body, position, self.goal):
                # The cannon is about four units above its owner. Match in XZ.
                nearby = [e for e in eyes if math.dist(body[::2], e[::2]) <= 3]
                self.guards[body] = min(nearby, key=lambda e: math.dist(e[::2], body[::2]),
                                        default=self.guards.get(body, (body[0], body[1] + 3.9, body[2])))

    @property
    def facings(self):
        # nearby supplies positions, not the actor's yaw. This bearing is
        # useful in a trace, but never assume a blind side behind the head.
        directions = []
        for body, eye in self.guards.items():
            dx, dz = eye[0] - body[0], eye[2] - body[2]
            d = math.hypot(dx, dz)
            directions.append((dx / d, dz / d) if d else None)
        return directions

    def _scan(self, position, radius, *, group=False):
        actors = self.game.nearby(radius, 256)["actors"]
        self._actors(position, ((a["name"], tuple(round(a[k], 2) for k in "xyz"), a.get("life"))
                                for a in actors if a["name"].startswith("Enemy_Guardian")
                                or a["name"] == "GuardianBeamCannon"), group=group)

    def survey(self, position):
        """The ordinary snapshot only reaches 100 units. Look along a long route once."""
        if self.memory.surveyed:
            return
        self.memory.surveyed = True
        radius = math.dist(position[::2], self.goal) + WATCH_RADIUS + 4
        if radius > 100:
            self._scan(position, min(1000, radius))

    def _check(self, points):
        return sight(self.game, self.guards, dict(enumerate(points)))

    def observe(self, snapshot, interaction_frames=0, interrupted_at=None):
        link = snapshot.link
        # Ordinary interactions freeze the active clock. A Demo or loss of
        # the world also restarts targeting at the first controllable hold.
        now = link.game_frame - interaction_frames
        resumed = interrupted_at is not None and interrupted_at != self.interrupted_at
        self.interrupted_at = interrupted_at
        if now == self.frame and not resumed:
            return False
        self.advanced = False
        before = set(self.guards)
        self._actors(link.position, ((t.name, tuple(round(a + b, 2) for a, b in zip(link.position, t.position)),
                                      t.life) for t in snapshot.things if t.guardian or t.name == "GuardianBeamCannon"))
        memory = self.memory
        # The initial journey survey can precede actor loading. Expand
        # the first sighting before the regional search commits to a side.
        if memory.surveyed and self.guards and not memory.group_scanned:
            self._scan(link.position, GROUP_RADIUS, group=True)
            memory.group_scanned = True
        here = link.position[::2]
        changed = before != self.guards.keys() or (memory.region is not None and not memory.region.contains(here))
        if changed:
            memory.invalidate()
            self.exposed_points = set()
        seen = ()
        if self.guards:
            y = self.goal_y
            if y is None and memory.region:
                y = memory.region.heights.get(cell(self.goal))
            seen = self._check([link.position, (self.goal[0], link.position[1] if y is None else y, self.goal[1])])
        was_visible = self.visible
        self.visible, self.target_seen = 0 in seen, 1 in seen
        elapsed = now - self.frame if self.frame is not None else 0
        if resumed:
            memory.frames, memory.hidden = 0, BREAK_FRAMES
            elapsed = 0
            self.resuming = self.line is not None
        if self.visible or was_visible:
            memory.frames += elapsed
            self.maximum = max(self.maximum, memory.frames)
        if self.visible:
            memory.hidden = 0
            if not self.returning:
                self.trail.append(here)
        else:
            if not was_visible:
                memory.hidden = min(BREAK_FRAMES, memory.hidden + elapsed)
                if memory.hidden >= BREAK_FRAMES:
                    memory.frames = 0
            if link.mode == "ground":
                self.cover = here
                self.trail.clear()
        self.frame = now
        if not self.line and link.mode == "ground" and not self.visible:
            self._advance(link.position)
        return changed

    def _advance(self, position, tolerance=0.85):
        m = self.memory
        # A mantle or a local detour can skip a sample. Credit any covered
        # point reached on this leg, never one beyond an uncompleted run.
        for i in range(m.index, min(len(m.chain), m.index + 5)):
            p = m.chain[i]
            if p[::2] in m.region.seen:
                break
            if math.dist(position[::2], p[::2]) <= tolerance and abs(position[1] - p[1]) <= 1:
                m.index = i + 1
                self.advanced = True

    def reason(self):
        reason = self.memory.failure or "no route from cover to cover past the Guardian"
        failed = self.memory.failed_crossing
        if failed:
            reason += (f", {failed['reason']} after {failed['along']:.1f} of {failed['length']:.1f} units"
                       f", {failed['sight_frames']} frames in sight")
        return "target is in Guardian sight, " + reason if self.target_seen else reason

    def _goals(self, region, arrival):
        heights = region.heights
        if not region.contains(self.goal):
            # Longer journeys walk out through a covered edge, triggering
            # the next window only once Link actually leaves this one.
            x0, z0, x1, z1 = region.bounds
            edge = [p for p in heights if p not in region.seen and
                    (p[0] in (x0, x1) or p[1] in (z0, z1))]
            return {p: None for p in sorted(edge, key=lambda p: math.dist(p, self.goal))[:5]}
        goals = {p: None for p, h in heights.items() if p not in region.seen
                 and math.dist(p, self.goal) <= arrival
                 and (self.goal_y is None or abs(h - self.goal_y) <= arrival)}
        if goals:
            return goals
        # An arrival circle can contain a shadow narrower than a cell.
        points = {}
        for fraction in (0, 0.95, 0.5):
            for i in range(16 if fraction else 1):
                a = math.tau * i / 16
                x = self.goal[0] + arrival * fraction * math.cos(a)
                z = self.goal[1] + arrival * fraction * math.sin(a)
                h = heights.get(cell((x, z)))
                if h is not None and (self.goal_y is None or abs(h - self.goal_y) <= arrival):
                    points[x, z] = x, h, z
        seen = sight(self.game, self.guards, points)
        for key, point in points.items():
            if key in seen:
                continue
            for p in _nearby(key):
                if p in heights and p not in region.seen and abs(heights[p] - point[1]) <= 1:
                    goals.setdefault(p, point)
        return goals

    def _search(self, position, arrival):
        m = self.memory
        region = m.region
        m.searches += 1
        here = position[::2]
        start = min((p for p in _nearby(here) if p in region.heights and
                     abs(region.heights[p] - position[1]) <= 1 and (self.visible or p not in region.seen)),
                    key=lambda p: math.dist(p, here), default=None)
        goals = self._goals(region, arrival)
        blocked = m.failed | {p for g in self.guards for p in _nearby(g[::2]) if math.dist(g[::2], p) <= 2}
        sprint_frames = math.floor(self.capacity * (1 - RESERVE) / SPRINT_COST)
        limit = max(RUN_SPEED * SIGHT_LIMIT, SPRINT_SPEED * min(SIGHT_LIMIT, sprint_frames))
        path, _ = region.search(start, goals, blocked, limit)
        if not path and start not in goals:
            _, shortest = region.search(start, goals, blocked, math.inf, shortest=True)
            if math.isfinite(shortest):
                speed = SPRINT_SPEED if shortest <= SPRINT_SPEED * sprint_frames else RUN_SPEED
                m.failure = (f"Guardian sight: shortest crossing needs {math.ceil(shortest / speed)} "
                             f"frames in the open, limit {SIGHT_LIMIT}")
            else:
                m.failure = "no safe approach from cover past the Guardian"
            return
        end = path[-1][::2] if path else start
        if goals[end]:
            path += (goals[end],)
        elif not region.contains(self.goal):
            dx, dz = self.goal[0] - end[0], self.goal[1] - end[1]
            d = math.hypot(dx, dz)
            path += ((end[0] + 3 * dx / d, region.heights[end], end[1] + 3 * dz / d),)
        if not self.visible and (math.dist(start, here) > 1.45 or (path and path[0][::2] in region.seen)):
            path = (region.point(start), *path)
        m.chain = path or (region.point(start),)
        m.index = 0
        self._advance(position)

    def leg(self, position, arrival):
        """Give local steering one straight covered leg, a climb, or a run to the first shadow."""
        m = self.memory
        if m.region is None:
            m.region = Region.build(self.game, position, self.goal, self.goal_y, self.guards)
        region = m.region
        self.exposed_points = region.seen.keys()
        if not m.chain and not m.failure:
            self._search(position, arrival)
        if m.failure:
            return []
        if m.index >= len(m.chain):
            # The centre of the last cell can lie exactly on the arrival
            # circle. Give the braking controller a point inside it.
            if not self.target_seen and math.dist(m.chain[-1][::2], self.goal) <= arrival:
                return [(self.goal[0], m.chain[-1][1], self.goal[1])]
            return [m.chain[-1]]
        path = m.chain[m.index:]
        if self.visible or path[0][::2] in region.seen:
            for i, p in enumerate(path):
                if p[::2] not in region.seen:
                    return list(path[:i + 1])
            return []
        # Stop at turns, height changes, and the last covered cell before a run.
        last = path[0]
        prev = m.chain[m.index - 1] if m.index else position
        direction = last[0] - prev[0], last[2] - prev[2]
        if abs(last[1] - position[1]) <= 1:
            for p in path[1:5]:
                delta = p[0] - last[0], p[2] - last[2]
                if (p[::2] in region.seen or direction != delta
                        or abs(p[1] - last[1]) > WALK_GRADE * math.hypot(*delta)):
                    break
                last, direction = p, delta
        return [last]

    def block(self, point, *, crossing=False):
        m = self.memory
        if crossing:
            m.failed_attempts += 1
            if m.failed_attempts > MAX_REPLANS:
                m.failure = "Guardian route blocked after repeated attempts"
        elif cell(point) in m.failed:
            # A local planner cannot make progress by excluding the same
            # cell repeatedly without advancing a frame.
            m.failure = "no safe approach from cover past the Guardian"
        m.failed.add(cell(point))
        m.chain = ()
        m.index = 0

    def needs_run(self, position, path):
        if self.visible or (path and path[0][::2] in self.exposed_points):
            return True
        m = self.memory
        if len(path) != 1 or m.index >= len(m.chain) or path[0] != m.chain[m.index]:
            return False
        # Two diagonal cells can both be hidden on opposite sides of a
        # narrow slit. Check the intervening ground before walking into it.
        p = path[0]
        a, b = cell(position[::2])
        if (a, p[2]) not in self.exposed_points and (p[0], b) not in self.exposed_points:
            return False
        if abs(p[1] - position[1]) > WALK_GRADE * math.dist(position[::2], p[::2]):
            return False
        return bool(self._check([tuple(x + t * (y - x) for x, y in zip(position, p))
                                 for t in (0.25, 0.5, 0.75)]))

    def _trace(self, ctx, outcome, **fields):
        if ctx.skill.trace:
            line = self.line
            ctx.skill.trace(dict(frame=ctx.frames, active_frame=ctx.frames - ctx.interaction_frames,
                                 position=ctx.link.position, outcome=outcome, guardian_sight_frames=self.frames,
                                 guardians=list(self.guards), eyes=list(self.guards.values()),
                                 facing_estimates=self.facings, cover=self.cover, dash=line.remaining() if line else [],
                                 along=line.along if line else 0, length=line.length if line else 0,
                                 sprint=self.sprinting, **fields))

    def _exposure(self, start, path):
        """Sample the actual shadow boundaries, including the approach from off-grid."""
        points, lengths = [start], [0]
        for end in path:
            length = math.dist(start[::2], end[::2])
            if length <= MIN_SEGMENT:
                continue
            # Sum whole segments exactly as RunLine does. In particular
            # the last sample must coincide with the endpoint.
            base = lengths[-1]
            steps = math.ceil(length / 0.25)
            for i in range(1, steps + 1):
                points.append(tuple(a + (b - a) * i / steps for a, b in zip(start, end)))
                lengths.append(base + length * (i / steps))
            start = end
        seen = self._check(points)
        self.exits = [lengths[i] for i in range(1, len(points)) if i - 1 in seen and i not in seen]
        if not seen:
            self.far_side = max(0, lengths[-1] - 0.6)
            return 0
        if len(points) - 1 in seen:
            return math.inf
        # Distinguish the far shadow from the approach and from a brief
        # break between two slits. Arrival itself is a live sight test.
        last_entry = max(i for i in seen if i - 1 not in seen)
        self.far_side = (lengths[last_entry] + lengths[max(seen)]) / 2
        # Charge the boundary intervals conservatively. A narrow gap
        # between shadows doesn't make the whole approach visible.
        return sum(b - a for j, (a, b) in enumerate(zip(lengths, lengths[1:]))
                   if j in seen or j + 1 in seen)

    def _record_failure(self, reason):
        line = self.line
        if self.returning and self.memory.failed_crossing:
            # Keep the outbound distance even if the return itself is blocked.
            self.memory.failed_crossing.update(reason=reason, sight_frames=self.frames)
            return
        if line.along or not self.memory.failed_crossing:
            self.memory.failed_crossing = dict(reason=reason, sight_frames=self.frames,
                                               along=round(line.along, 2), length=round(line.length, 2))

    def start(self, ctx, path, *, surveyed=False):
        """Prefer a plain run. A sprint must fund the entire line, including both ends."""
        self.refill = False
        for i, point in enumerate(path):
            if (surveyed and i < len(path) - 1) or point[::2] in self.exposed_points:
                continue
            run = path[:i + 1]
            try:
                exposure = self._exposure(ctx.link.position, run)
                line = RunLine(ctx.link.position[::2], [p[::2] for p in run])
                required = math.ceil(line.length / SPRINT_SPEED) * SPRINT_COST / (1 - RESERVE)
            except (ArithmeticError, ValueError):
                self.memory.failure = "unable to estimate time to Guardian cover"
                self._trace(ctx, self.memory.failure)
                return False
            if not math.isfinite(exposure) and not self.visible:
                # The head turned since the map was made. Don't blacklist
                # a route because its endpoint temporarily lost cover.
                if not surveyed:
                    self.regroup(ctx)
                    return True
                return False
            available = SIGHT_LIMIT - self.frames
            sprint = exposure > available * RUN_SPEED
            # Budget the same speed the walking guard will actually allow.
            # A plain run needs turning clearance. Only sprinting needs
            # six units from a cliff. Hard water still slows both speeds.
            if not self.visible:
                water = ctx.walking_water()
                radii = (1.5, 3, 4.5, OUTER_RADIUS) if sprint or water else (1.5,)
                points = [ctx.link.position, *run]
                samples = [(p, p[0] + dx * r, p[2] + dz * r)
                           for r in radii for p in points for dx, dz in RING]
                wet = {}
                drops = dangerous_drops(ctx.game.ray_batch, samples, water=water, link=ctx.link, wet=wet)
                if wet or any(sprint or i < len(points) * len(RING) for i in drops):
                    if not surveyed:
                        self.block(path[0][::2])
                    self._trace(ctx, "unsafe run near an edge")
                    return False
            if sprint and (line.length < 4 or exposure > available * SPRINT_SPEED or required > self.capacity
                           or ctx.link.stamina is None or (self.visible and ctx.link.stamina < required)):
                if surveyed:
                    return False
                self.line = line
                self.block(path[0][::2])
                self._record_failure("no cover within sight limit")
                self._trace(ctx, "no cover within sight limit")
                self.line = None
                return False
            if sprint and ctx.link.stamina < required:
                self.refill = True
                return False
            self.line = line
            self.sprinting = sprint
            self.reserve = (ctx.link.stamina or 0) * RESERVE
            self.exit_index = self.memory.index + len(run)
            if surveyed:
                # An extra rest beside the route or in the middle of a
                # segment doesn't consume the next regional waypoint.
                chain = self.memory.chain
                if self.exit_index > len(chain) or chain[self.exit_index - 1] != run[-1]:
                    self.exit_index -= 1
                self.far_side = max(self.far_side, line.length - 0.5)
            self.turning = not self.visible and ctx.link.facing_b and self._sharp_turn(ctx.link)
            if self.turning and not surveyed and not self.sheltered(ctx.link.position):
                self.line = None
                self.regroup(ctx)
                return True
            self.started = self.frame
            self.samples = [(self.frame, 0)]
            self._trace(ctx, "run to cover", exposure=exposure)
            return True
        return False

    def _sharp_turn(self, link):
        """Shed momentum in cover before turning onto a different bearing."""
        dx, dz = (b - a for a, b in zip(link.position[::2], self.line.point(LOOKAHEAD)))
        fx, fz = link.facing_b
        return fx * dx + fz * dz < 0.7 * math.hypot(dx, dz)

    def _retreat(self, ctx, reason, **timing):
        here = ctx.link.position[::2]
        unexpected = self.line is None
        if unexpected:
            # An unexpected glimpse between covered samples is not an
            # attempt at the planned run. Measure this incursion separately
            # from the cumulative sight clock (40 hidden frames to reset).
            self.line = RunLine(self.cover, self.trail)
            self.line.project(here)
        clipped = unexpected or math.dist(self.line.points[0], here) < 1
        if not clipped:
            self._record_failure(reason)
            self.block(here, crossing=True)
            self.memory.failed.update(cell(p) for p in self.line.remaining()[:-1])
        self._trace(ctx, "retreat from Guardian", reason=reason, **timing)
        self._turn_back(here)
        if clipped:
            self.regroup(ctx)

    def _turn_back(self, here):
        self.sprinting = self.turning = False
        self.line = RunLine(here, [*reversed(self.trail[:-1]), self.cover])
        self.returning = True
        self.seeking = False
        self.started = self.frame
        self.samples = [(self.frame, 0)]
        self.exits = [self.line.length]

    def sheltered(self, position):
        return bool(shelters(self.game, self.guards, {0: position}))

    def _deeper(self, ctx, direction, *, avoid=None):
        """Keep moving until the whole margin is in shadow, including on retreats."""
        target = shelter_near(self.game, self.guards, ctx.link.position, direction,
                              ctx.walking_water(), visible=self.visible, avoid=avoid)
        if target is None:
            return False
        self.seeking = True
        self.sprinting = self.turning = False
        self.line = RunLine(ctx.link.position[::2], [target[::2]])
        self.started = self.frame
        self.samples = [(self.frame, 0)]
        self.exits = [self.line.length]
        return True

    def regroup(self, ctx):
        """A clipped run needs room to turn and a new survey."""
        m = self.memory
        if not m.recovering:
            m.waited = 0
        m.recovering, m.next_survey = True, m.waited
        m.chain, m.index = (), 0
        x, _, z = ctx.link.position
        a, b = self.cover or (x, z)
        if (x, z) == (a, b):
            a, b = 2 * x - self.goal[0], 2 * z - self.goal[1]
        if self._deeper(ctx, (a - x, b - z)):
            self.returning = True
            self._trace(ctx, "move deeper into cover", margin=MARGIN)

    def _survey_leg(self, ctx):
        """Pass shallow grid samples in one motion, including slits between cells."""
        m = self.memory
        path = m.chain[m.index:]
        waypoints = {}
        midpoints = {}
        last, distance = ctx.link.position, 0
        for i, point in enumerate(path):
            step = math.dist(last[::2], point[::2])
            if abs(point[1] - last[1]) > WALK_GRADE * step:
                break
            distance += step
            if distance > 34:
                break
            if point[::2] not in m.region.seen and distance >= 4:
                waypoints[i] = point
                if distance - step / 2 >= 4:
                    midpoints[i] = tuple((u + v) / 2 for u, v in zip(last, point))
            last = point
        # A launch spot can fit between two 2-unit grid samples. Check
        # those centres too, without inventing a floor across a gap.
        hits = self.game.rays([((x, y + 1, z), (x, y - 1, z))
                               for x, y, z in midpoints.values()]) if midpoints else ()
        water = ctx.walking_water()
        candidates = {(i, 1): p for i, p in waypoints.items()}
        for (i, (x, y, z)), hit in zip(midpoints.items(), hits):
            if hit is not None and abs(1 - 2 * hit) <= 0.5:
                p = x, y + 1 - 2 * hit, z
                if not water or not water.wet(*p):
                    candidates[i, 0] = p  # midpoint precedes its waypoint
        deep = shelters(self.game, self.guards, candidates)
        if deep:
            end = min(deep)
            return (*path[:end[0]], candidates[end])
        # A chain can follow the edge of a long shadow. Look for a short,
        # continuously hidden extension to the side on measured ground.
        for i, p in waypoints.items():
            if self._check([p]):
                continue
            prev = path[i - 1] if i else ctx.link.position
            direction = p[0] - prev[0], p[2] - prev[2]
            rest = shelter_near(self.game, self.guards, p, direction, water, visible=False)
            if rest and math.dist(p, rest) <= 3.5 and math.dist(ctx.link.position, rest) >= 2.5:
                return (*path[:i + 1], rest)
        # A wall climb or the goal itself may precede the next run.
        if not candidates and (not path or path[0][::2] not in m.region.seen):
            return ()
        return None

    def recover(self, ctx, arrival):
        """Wait only well inside cover. Keep the wait bound across action cuts."""
        m = self.memory
        position = ctx.link.position
        if not ctx.remaining:
            return Status(True, False, "budget")
        if m.waited >= m.next_survey:
            self._scan(position, GROUP_RADIUS, group=True)
            m.next_survey = m.waited + SURVEY_INTERVAL
            if not self.guards:
                m.recovering = False
                return None
            if m.region is None:
                m.region = Region.build(self.game, position, self.goal, self.goal_y, self.guards)
            else:
                m.region.refresh(self.game, self.guards)
            self.exposed_points = m.region.seen.keys()
            m.chain, m.index, m.failure = (), 0, ""
            self._search(position, arrival)
            self._trace(ctx, "Guardian resurvey", waited=m.waited, reason=m.failure,
                        guardian_chain=m.chain, searches=m.searches)
        if not self.sheltered(position):
            self.regroup(ctx)
            if self.line:
                return None
            return Status(True, False, "no route", dict(why="no room to wait in Guardian cover"))
        if m.chain and m.hidden >= BREAK_FRAMES:
            run = self._survey_leg(ctx)
            if run is not None and (not run or self.start(ctx, run, surveyed=True)):
                m.recovering = False
                return None
            m.chain, m.index = (), 0  # Try again on the next survey.
        if m.waited >= MAX_WAIT:
            m.failure = f"no clear Guardian crossing after {MAX_WAIT} frames in cover"
            return Status(True, False, "no route", dict(why=self.reason()))
        n = min(STRIDE, m.next_survey - m.waited, MAX_WAIT - m.waited, ctx.remaining)
        m.waited += n
        return ctx.advance(n, "stick l 0 0", "release b")

    def _distances(self, here):
        line = self.line
        exit_at = next((d for d in self.exits if d > line.along), line.length)
        ahead = math.hypot(math.dist(here, line.point(line.along)), exit_at - line.along)
        back = (sum(math.dist(a, b) for a, b in zip([self.cover, *self.trail], self.trail))
                if not self.returning and self.cover else math.inf)
        return ahead, line.length - exit_at, back

    def _resume(self, ctx, here):
        """Start a fresh motion estimate. A cutscene is not a failed crossing."""
        self.resuming = self.turning = False
        self.started = self.frame
        self.samples = [(self.frame, self.line.along)]
        if not self.visible or self.returning:
            return
        ahead, _, back = self._distances(here)
        # Estimate time to break sight. On the next stride the live speed
        # check below also budgets for braking and the remaining stamina.
        forward = math.ceil(ahead / (SPRINT_SPEED if self.sprinting else RUN_SPEED))
        reverse = max(REVERSAL, math.ceil(back / RETRACE_SPEED)) if math.isfinite(back) else None
        turn = reverse is not None and reverse < forward
        self._trace(ctx, "resumed after interruption", direction="back" if turn else "forward",
                    ahead_frames=forward, back_frames=reverse)
        if turn:
            self._turn_back(here)

    def _escape_stride(self, ctx, here):
        """Change course before losing the escape. Check every frame on a tight approach."""
        if self.memory.recovering and self.frames >= SIGHT_LIMIT:
            return 0
        line = self.line
        if not self.samples or self.samples[-1][0] != self.frame:
            self.samples.append((self.frame, line.along))
        while len(self.samples) > 2 and self.frame - self.samples[1][0] >= 8:
            self.samples.pop(0)
        frame, along = self.samples[0]
        pace = SPRINT_SPEED if self.sprinting else RUN_SPEED
        if self.frame - self.started < 8 and line.along - along < 0.1:
            # Tiny changes of position as control returns are not running
            # speed. Charge sight throughout, and still detect a real stall
            # after the first eight frames.
            self.samples = [(self.frame, line.along)]
        elif self.frame > frame:
            # Net progress, so circling or running into a barrier counts as a stall.
            pace = min(pace, (line.along - along) / (self.frame - frame))
        ahead, runout, back = self._distances(here)
        forward = self.frames + _travel_frames(ahead, pace, runout)
        if self.returning or self.cover is None:
            # If even the escape is physically blocked, report it instead
            # of spending the whole sight window pushing against a wall.
            if self.frame - self.started >= 16 and self.frame - frame >= 8 and pace <= 0:
                if self.memory.recovering and self.frames < SIGHT_LIMIT:
                    # At a shadow boundary a turn can carry us beyond the
                    # short return segment. Get a new bearing from the feet.
                    dx, dz = (b - a for a, b in zip(here, line.points[-1]))
                    if self._deeper(ctx, (dx, dz), avoid=(dx, dz)):
                        self._trace(ctx, "change bearing into cover")
                    return min(STRIDE, SIGHT_LIMIT - self.frames)
                return 0
            # The only confirmed escape is already ahead.
            return 1 if forward + STRIDE >= SIGHT_LIMIT else STRIDE
        reverse = self.frames + REVERSAL + _travel_frames(back, min(RUN_SPEED, pace))
        # After one more hold we have to undo that hold too. Turn before
        # losing the escape, or as soon as a sustained slowdown rules out
        # finishing. Past the midpoint keep going into the nearer shadow.
        blocked = self.frame - frame >= 8 and line.along - along < 0.1
        last_chance = min(forward, reverse + 2 * STRIDE) >= SIGHT_LIMIT
        if (back <= ahead or blocked) and (last_chance or (self.frames >= 8 and forward > SIGHT_LIMIT)):
            self._retreat(ctx, "too slow to reach cover",
                          ahead_frames=forward if math.isfinite(forward) else None,
                          back_frames=reverse if math.isfinite(reverse) else None)
            return 1 if reverse + STRIDE >= SIGHT_LIMIT else STRIDE
        return 1 if forward + STRIDE >= SIGHT_LIMIT else STRIDE

    def tick(self, ctx):
        """Track progress on the line every two frames, including the return journey."""
        here = ctx.link.position[::2]
        if self.line is None:
            self._retreat(ctx, "entered sight between covers")
        self.line.project(here)
        arrived = (not self.visible and ctx.link.mode == "ground"
                   and (self.returning or self.seeking or self.line.along >= self.far_side))
        # Finish the move into the surveyed pocket before waiting. Stopping
        # on the first safe reading can lose the margin on the next head turn.
        reached = not self.seeking or self.line.length - self.line.along <= 0.2
        if arrived and reached and self.sheltered(ctx.link.position):
            self._trace(ctx, "in cover", margin=MARGIN)
            if self.returning:
                if self.memory.failed_crossing:
                    self.memory.failed_crossing["sight_frames"] = self.frames
            elif self.memory.chain:
                self.memory.index = self.exit_index
                self.memory.failed_crossing = None
                self.advanced = True
            self.line = None
            self.seeking = self.resuming = self.returning = self.sprinting = False
            ctx.crossing_deadline = None
            return None

        if arrived and reached:
            a, b = self.line.points[-2:] if self.line.length else (here, self.goal)
            self._deeper(ctx, (b[0] - a[0], b[1] - a[1]))

        try:
            if self.resuming:
                self._resume(ctx, here)
            n = self._escape_stride(ctx, here) if self.visible else STRIDE
        except (ArithmeticError, ValueError):
            # If timing cannot be estimated, follow the recorded steps
            # back to cover. Never abandon a skill tick with the stick held.
            if not self.returning and self.cover is not None:
                self._retreat(ctx, "unable to estimate time to cover")
            n = STRIDE if self.returning and self.frame - self.started < SIGHT_LIMIT else 0
        if not n or (not self.visible and self.frame - self.started >= 2 * SIGHT_LIMIT):
            self._record_failure("unable to reach cover")
            return Status(True, False, "no route", dict(why=self.reason()))

        # A crossing already in motion must survive an action cut or a
        # dialogue interruption. The movement watchdog uses active frames.
        if ctx.crossing_deadline is None and (ctx.remaining or self.visible):
            ctx.crossing_deadline = ctx.budget + CROSSING_OVERRUN
        if self.turning and not self.visible:
            self.turning = False
            self.samples.clear()
            return ctx.advance(STRIDE, "stick l 0 0", "release b")
        line = self.line
        aim = line.point(line.along + LOOKAHEAD)
        distance = math.dist(here, aim)
        strength = approach_strength(distance, n)
        if self.sprinting and ((ctx.link.stamina or 0) - n * SPRINT_COST < self.reserve or distance < 2):
            self.sprinting = False
        walk.steer_toward(ctx.game, *aim, frames=n, strength=strength)
        return ctx.advance(n, f"press b {n}" if self.sprinting else "release b")


def _nearby(point):
    x, z = cell(point)
    return ((x + dx, z + dz) for dx in (-CELL, 0, CELL) for dz in (-CELL, 0, CELL)
            if math.dist(point, (x + dx, z + dz)) <= CELL * math.sqrt(2))

"""Per-journey temperature, damage history and areas to avoid in world coordinates."""

import math
from collections import deque
from dataclasses import dataclass, field

from .planner import MAX_DROP


COLD_PERIOD = 200
COLD_HIT = 2
COLD_RESERVE = 4
COLD_RESET = 20
# Allow for about 30 frames of thermometer lag plus a walking stride.
COLD_LAG = 40
TICK_RADIUS = 30
COLD_RADIUS = 20
ICE_RADIUS = 6
RUN_SPEED = 8.46 / 1.5  # Timed smoke-test average in units per second, for cold approaches.
DASH_LIMIT = 150
DASH_CHECK = 32
TEMP_DROP = 1.0
HEIGHT_DRIFT = 0.03
WARM_FRAMES = 40
MAX_VISITS = 12
PROGRESS_CONTACTS = 4
MIN_PROGRESS = 15
ENTRY_DISTANCE = 8


@dataclass
class ColdExposure:
    """A thermometer can lag entry by about 30 frames. Keep the clock across calls."""

    damage: int = 0
    since: int | None = None
    warm_since: int | None = None
    landed: int = -100
    initial_cold: bool = False
    thermometer: bool = False
    contacts: list = field(default_factory=list)

    def observe(self, snapshot, previous=None, lost=0):
        """Return the loss attributable to the cold, in quarter hearts."""
        link = snapshot.link
        frame = link.game_frame
        self.thermometer |= link.temperature is not None
        falling_temp = (previous and link.temperature is not None and previous.temperature is not None
                        and previous.temperature - link.temperature > TEMP_DROP)
        if link.cold or falling_temp:
            if self.since is None:
                self.since = previous.game_frame if previous else frame
                self.initial_cold = previous is None
            self.warm_since = None
        elif link.temperature is not None:
            if self.warm_since is None:
                self.warm_since = frame
            if frame - self.warm_since >= COLD_RESET:
                self.since = None
        if previous and link.mode == "ground" and (previous.mode == "air" or
                                                   previous.position[1] - link.position[1] > MAX_DROP):
            self.landed = frame
        if (lost != COLD_HIT or frame - self.landed <= 8 or link.mode == "swim"
                or any(t.kind == "enemy" and t.distance <= 20 and t.life != 0 for t in snapshot.things)):
            return 0
        # Old builds have no thermometer. Only infer their characteristic
        # two-quarter tick in the absence of another likely source.
        if self.thermometer:
            if not link.cold or self.since is None:
                return 0
            if not self.initial_cold and frame - self.since < COLD_PERIOD - COLD_LAG:
                return 0
        self.damage += lost
        self.since = frame
        self.initial_cold = False
        return lost

    def affordable(self, link, frames):
        # Price a visit in whole ticks, including the way out and the
        # warm interval needed to reset the clock. Always allow for one
        # tick on first contact, since temperature is only known at Link.
        elapsed = 0 if self.since is None else link.game_frame - self.since
        ticks = max(1, math.ceil((elapsed + frames + COLD_RESET) / COLD_PERIOD))
        return link.life is None or link.life >= COLD_RESERVE + COLD_HIT * ticks

    def exit_blocked(self, link):
        # A retreat can outlast the action budget. If control is blocked
        # even after turning around, do not keep steering until death.
        return (link.life is not None and link.life < COLD_RESERVE + COLD_HIT
                and self.since is not None and link.cold
                and link.game_frame - self.since >= COLD_PERIOD - COLD_LAG)


def _outside(goal, centre, towards, clearance):
    """Extend a short retreat through the last safe point to clear the exclusion zone."""
    dx, dz = towards[0] - centre[0], towards[1] - centre[1]
    length = math.hypot(dx, dz)
    if length >= clearance:
        return towards
    if length < 0.01:
        dx, dz = centre[0] - goal[0], centre[1] - goal[1]
        length = math.hypot(dx, dz)
    if length < 0.01:
        return None
    return centre[0] + dx * clearance / length, centre[1] + dz * clearance / length


def _discs(grid, centres, radius, *, shrink=True):
    """By default shrink a disc around its centre to let Link walk back out."""
    cells = set()
    mid = grid.n // 2
    size = grid.spacing
    for x, z in centres:
        d = math.hypot(x - grid.x, z - grid.z)
        r = min(radius, d - 0.01) if shrink else radius
        if r <= 0 or d > radius + math.sqrt(2) * mid * size:
            continue
        ci = mid + round((x - grid.x) / size)
        cj = mid + round((z - grid.z) / size)
        margin = math.ceil(r / size)
        for j in range(max(0, cj - margin), min(grid.n, cj + margin + 1)):
            for i in range(max(0, ci - margin), min(grid.n, ci + margin + 1)):
                px, pz = grid.point(i, j)
                if math.hypot(x - px, z - pz) <= r:
                    cells.add((i, j))
    return cells


def _bearing(history, here):
    """Use the last eight units of travel only if all headings agree within 45 degrees."""
    headings = []
    distance = 0
    last = here
    for _, point in reversed(history):
        dx, dz = last[0] - point[0], last[1] - point[1]
        length = math.hypot(dx, dz)
        if length < 0.01:
            continue
        if any(dx * x + dz * z <= abs(dx * z - dz * x) for x, z in headings):
            return None
        headings.append((dx, dz))
        distance += length
        if distance >= ENTRY_DISTANCE:
            d = math.dist(here, point)
            return (here[0] - point[0]) / d, (here[1] - point[1]) / d
        last = point
    return None


@dataclass(frozen=True)
class ColdMark:
    warm: tuple[float, float]
    cold: tuple[float, float]
    bearing: tuple[float, float] | None = None

    @property
    def last_step(self):
        # Retrace the last step even when it was too short to project a bearing.
        length = math.dist(self.warm, self.cold)
        return tuple((c - w) / length for w, c in zip(self.warm, self.cold))

    def discs(self):
        yield self.cold, COLD_RADIUS
        if self.bearing:
            x, z = self.cold
            dx, dz = self.bearing
            for depth, radius in ((25, 28), (60, 36)):
                yield (x + dx * depth, z + dz * depth), radius


class ColdSense:
    """Dash to a reachable exit or get back onto warm ground before replanning."""

    def __init__(self, goal, step, arrival):
        self.goal = goal
        self.speed = RUN_SPEED / step
        self.arrival = arrival
        self.warm = set()
        self.last_warm = None
        self.footing = None
        self.reading = None
        self.marks = []
        self.visits = 0
        self.entry = None
        self.returning = False
        self.leaving = False
        self.dash = None
        self.wait_until = None
        self.best = math.inf
        self.progress = deque(maxlen=PROGRESS_CONTACTS)
        self.failed = False
        self.exposure = ColdExposure()
        self.reserve_stop = False
        self.can_enter = True

    def blocked(self, grid):
        # Keep known boundaries across short calls when even a single
        # cold tick would spend the reserve. Healing reopens the route.
        marks = self.marks if self.can_enter else self.exposure.contacts
        if not marks or self.dash:
            return set()
        here = grid.x, grid.z
        in_reach = math.dist(here, self.goal) <= self.speed * DASH_LIMIT
        mid = grid.n // 2
        cells = set()
        for mark in marks:
            # A close contact alone doesn't rule out a direct, dashable finish.
            if in_reach and self.can_enter and math.dist(mark.cold, self.goal) <= COLD_RADIUS:
                continue
            for centre, radius in mark.discs():
                disc = _discs(grid, [centre], radius, shrink=False)
                if math.dist(here, centre) <= radius:
                    # Inside an estimate keep the warm side open. Shrinking
                    # to a short last step could erase the entire disc.
                    dx, dz = mark.bearing or mark.last_step
                    disc = {(i, j) for i, j in disc if (i - mid) * dx + (j - mid) * dz > 0.01}
                cells.update(disc)
        return cells

    def _dash_target(self, here):
        # The coarse plan can overshoot the goal by half a cell. Check
        # progress on the new local plan before committing to the full run.
        reach = self.speed * DASH_LIMIT
        if math.dist(here, self.goal) <= reach:
            return self.goal
        # Only commit to a longer crossing if we have actually seen warm
        # ground ahead on this line. Ground rays carry no temperature.
        dx, dz = self.entry.last_step
        x, z = here
        return min(((a, b) for a, b in self.warm
                    if (a - x) * dx + (b - z) * dz > 0
                    and abs((a - x) * dz - (b - z) * dx) <= 2
                    and math.hypot(a - x, b - z) <= reach),
                   key=lambda p: math.dist(here, p), default=None)

    def _enter(self, link, here, history):
        frame = link.game_frame
        self.visits += 1
        start, warm = self.last_warm or (frame, here)
        # Keep an earlier bearing for a stationary contact (e.g. on a wall)
        # and for a thermometer that began falling just before the last hold.
        self.safe = next((p for t, p in reversed(history) if t < start and math.dist(p, here) > 2),
                         _outside(self.goal, here, here, 4) or (here[0] - 4, here[1]))
        if math.dist(warm, here) < 0.01:
            warm = self.safe
        self.entry = ColdMark(warm, here, _bearing(history, here))
        if not any(math.dist(mark.cold, here) < 1 for mark in self.exposure.contacts):
            self.exposure.contacts.append(self.entry)
        # Only a repeat on a direct approach from warm ground counts. A
        # successful dash still takes precedence over this stopping rule.
        self.retry_goal = False
        if self.footing and any(math.dist(m.cold, self.goal) <= COLD_RADIUS for m in self.marks):
            x, _, z = self.footing
            dx, dz = here[0] - x, here[1] - z
            gx, gz = self.goal[0] - x, self.goal[1] - z
            self.retry_goal = dx * gx + dz * gz > abs(dx * gz - dz * gx)
        self.dash = self._dash_target(here)
        # On a first, level approach already at a sprint, allow the current
        # dash to cross a thin strip. Recheck its range after just 32 frames.
        if (self.visits == 1 and not self.dash and link.sprinting and self.footing
                and abs(link.position[1] - self.footing[1]) < 0.1):
            self.dash = self.goal
        self.turn_at = frame + DASH_CHECK
        self.stop_at = frame + DASH_LIMIT

    def turn_back(self):
        """Abandon a blocked or slow dash. A warm route failure needs no retreat."""
        if self.entry and not self.returning:
            self.marks.append(self.entry)
            self.returning = True
            self.dash = None
        return self.returning

    def _warm(self, frame, nearby_enemy):
        if self.entry is None and self.wait_until is None:
            return False
        self.entry = self.dash = None
        if self.returning:
            self.wait_until = frame + WARM_FRAMES
            self.returning = False
        if self.wait_until is not None:
            if frame < self.wait_until and not nearby_enemy:
                return False
            self.wait_until = None
            self.failed = self.retry_goal or self.reserve_stop
        # Count each completed contact once, including a dash across to warmth.
        self.progress.append(self.best)
        stalled = len(self.progress) == PROGRESS_CONTACTS and self.progress[0] - self.best < MIN_PROGRESS
        self.failed |= self.visits >= MAX_VISITS or stalled
        return True

    def _can_finish(self, frame, here, remaining):
        elapsed = DASH_LIMIT - (self.stop_at - frame)
        pace = math.dist(here, self.entry.cold) / max(1, elapsed)
        left = remaining - self.arrival if self.dash == self.goal else math.dist(here, self.dash)
        return left <= min(self.speed, pace) * (self.stop_at - frame)

    def _warm_side(self, link):
        """The absolute reading lags the boundary in both directions."""
        temp, y = link.temperature, link.position[1]
        old, height = self.reading or (temp, y)
        self.reading = temp, y
        if old - temp > TEMP_DROP + HEIGHT_DRIFT * max(0, y - height):
            self.leaving = False
            return False
        rising = temp > old + 0.1
        if self.entry:
            # Remember a reversal in midair even if the reading has already
            # levelled off by the time Link touches down.
            self.leaving = rising or (self.leaving and not link.cold)
            return self.leaving
        return rising or not link.cold

    def update(self, link, remaining, history, nearby_enemy=False):
        frame = link.game_frame
        self.can_enter = self.exposure.affordable(link, 0)
        x, _, z = link.position
        here = x, z
        warm = link.temperature is not None and self._warm_side(link)
        if warm and not link.cold:
            self.best = min(self.best, math.dist(here, self.goal))
        if self.wait_until is not None and (link.mode != "ground" or not warm or link.cold):
            # A momentary landing on a slope need not hold. Resume the same
            # retreat if warmth isn't confirmed by the end of the wait.
            if (link.mode == "ground" and not nearby_enemy and frame < self.wait_until
                    and (warm or link.temperature is None)):
                return False
            self.wait_until = None
            self.entry = self.marks[-1]
            self.returning = True
            return True
        if warm and (not link.cold or self.can_enter) and (not self.entry or link.mode == "ground"):
            if not link.cold:
                self.last_warm = frame, here
                if link.mode == "ground":
                    self.footing = link.position
                    self.warm.add(here)
            elif self.dash:
                # A thin crossing can be warming up at the 32-frame check.
                # Keep running until the lagging reading catches up.
                self.turn_at = math.inf
                return False
            elif nearby_enemy:
                return False
            return self._warm(frame, nearby_enemy)
        new = self.entry is None
        if new:
            self.leaving = False
            self._enter(link, here, history)
        # A slow climb or a blocked exit can outlast the original dash
        # estimate. Reprice the visit on every hold, including retreats.
        escape = math.dist(here, self.entry.warm) / self.speed
        if link.mode == "climb" and self.footing:
            escape += abs(link.position[1] - self.footing[1]) / 0.036
        duration = max(escape, self.stop_at - frame if self.dash else 0)
        if not self.exposure.affordable(link, duration):
            self.reserve_stop = True
        if self.returning:
            return False
        if self.reserve_stop:
            return self.turn_back()
        if not self.dash or self.visits >= MAX_VISITS or link.mode != "ground":
            self.turn_back()
        elif frame >= self.stop_at:
            if self.dash != self.goal or math.dist(here, self.goal) > self.arrival:
                self.turn_back()
        elif frame >= self.turn_at:
            if self._can_finish(frame, here, remaining):
                self.turn_at = math.inf
            else:
                self.turn_back()
        if self.dash and self.dash != self.goal and math.dist(here, self.dash) <= 2:
            self.dash = self.goal
            self.turn_at = math.inf
            return True
        return new or self.returning

    def stride(self, frame, n):
        if not self.dash:
            return n
        return min(n, min(self.turn_at, self.stop_at) - frame)

    def backtrack(self, here):
        # Never reverse back into the cold after sliding past a sample.
        dx, dz = self.entry.last_step
        for target in (self.entry.warm, self.safe):
            if (math.dist(here, target) > 1.2
                    and (here[0] - target[0]) * dx + (here[1] - target[1]) * dz > 0):
                return target
        return here[0] - 4 * dx, here[1] - 4 * dz


class Hazards:
    def __init__(self, goal, step, arrival=3):
        self.goal = goal
        self.step = step
        self.previous = None
        self.history = deque()
        self.dry = set()
        self.last_ground = None
        self.peak = None
        self.landed = -math.inf
        self.swim = set()
        self.freezing = False
        self.ice = set()
        self.escape = None
        self.ticks = []
        self.origin = None
        self.last_tick = -math.inf
        self.cold = set()
        self.air = ColdSense(goal, step, arrival)
        self.retreat = None
        self.hurry = False
        self.nearby_enemy = False

    @property
    def avoid_ponds(self):
        return bool(self.hurry or self.cold or self.ice)

    @property
    def active(self):
        return self.avoid_ponds or bool(self.air.marks)

    @property
    def destination(self):
        return self.escape or self.air.dash or self.retreat or self.goal

    def blocked(self, grid):
        return _discs(grid, self.ice, ICE_RADIUS) | _discs(grid, self.cold, TICK_RADIUS) | self.air.blocked(grid)

    def unsafe_goal(self):
        return (any(math.dist(self.goal, p) <= TICK_RADIUS for p in self.cold)
                or any(math.dist(self.goal, p) <= ICE_RADIUS for p in self.ice))

    def _damage(self, snapshot):
        link, old = snapshot.link, self.previous
        y = link.position[1]
        if old is None:
            self.peak = y
            return False
        self.peak = max(self.peak, y)
        landed = old.mode == "air" and link.mode == "ground" and old.position[1] > y
        if link.mode != "swim" and (self.peak - y > MAX_DROP or landed):
            self.landed = link.game_frame
        if link.mode != "air":
            self.peak = y
        if old.life is None or link.life is None or old.life <= link.life:
            return False
        if any(t.ordinary_enemy and t.life != 0 and t.distance <= 15 for t in snapshot.things):
            return False
        # The life reading can follow the landing by one stride.
        return link.mode == "swim" or link.game_frame - self.landed > 8

    def update(self, snapshot, remaining):
        """Return whether to discard the current path and steer toward a new destination."""
        link = snapshot.link
        frame = link.game_frame
        x, _, z = link.position
        here = x, z
        damaged = self._damage(snapshot)
        self.previous = link
        self.history.append((frame, here))
        while len(self.history) > 1 and self.history[1][0] <= frame - COLD_PERIOD:
            self.history.popleft()

        changed = False
        self.nearby_enemy = any(t.ordinary_enemy and t.life != 0 and t.distance <= 30 for t in snapshot.things)
        # A missing sample during a visit is no evidence of warmth.
        sensed = link.temperature is not None or self.air.entry is not None or self.air.wait_until is not None
        if sensed:
            changed = self.air.update(link, remaining, self.history, self.nearby_enemy)
            self.hurry = self.air.entry is not None
            if self.ticks or self.cold or self.retreat:
                # A live thermometer supersedes a damage-based guess.
                self.ticks.clear()
                self.cold.clear()
                self.retreat = None
                changed = True

        if link.mode == "swim":
            self.swim.add(here)
            self.freezing |= damaged
            if self.freezing:
                self.ice.update(self.swim)
            return True

        if self.freezing and link.mode == "ground":
            # Keep heading inland until there is room to route around the ice.
            nearest = min(self.ice, key=lambda p: math.dist(here, p))
            self.escape = _outside(self.goal, nearest, here, ICE_RADIUS + 3)
            self.freezing = False
            changed = True
        if link.mode == "ground":
            self.last_ground = here
            self.dry.add(here)
            self.swim.clear()
        if self.escape and math.dist(here, self.escape) <= 2:
            self.escape = None
            changed = True
        if sensed:
            return changed

        # Without patch 0010, infer cold air from unexplained damage ticks.
        if self.retreat and math.dist(here, self.retreat) <= 3:
            self.retreat = None
            self.ticks.clear()
            changed = True

        if self.hurry and frame - self.last_tick > COLD_PERIOD + 16:
            self.ticks.clear()
            self.hurry = False
            changed = True
        if not damaged:
            return changed

        if not self.ticks:
            self.origin = self.history[0][1]
        self.ticks.append(here)
        self.last_tick = frame
        ticks_left = max(0, (link.life - COLD_RESERVE) // COLD_HIT)
        self.hurry = self.retreat is None and remaining / 5 * self.step <= ticks_left * COLD_PERIOD
        if not self.hurry:
            self.cold.update(self.ticks)
            self.retreat = _outside(self.goal, here, self.origin, TICK_RADIUS + 6)
        return True

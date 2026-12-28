"""Per-journey damage history and areas to avoid in world coordinates."""

import math
from collections import deque

from .planner import MAX_DROP


COLD_PERIOD = 200
COLD_RADIUS = 30
ICE_RADIUS = 6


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


def _discs(grid, centres, radius):
    """Block cells in each disc on a new scan. From inside, allow movement back out."""
    cells = set()
    mid = grid.n // 2
    size = grid.spacing
    for x, z in centres:
        d = math.hypot(x - grid.x, z - grid.z)
        r = min(radius, d - 0.01)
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


class Hazards:
    def __init__(self, goal, step):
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
        self.retreat = None
        self.hurry = False

    @property
    def active(self):
        return bool(self.hurry or self.cold or self.ice)

    @property
    def destination(self):
        return self.escape or self.retreat or self.goal

    def blocked(self, grid):
        return _discs(grid, self.ice, ICE_RADIUS) | _discs(grid, self.cold, COLD_RADIUS)

    def unsafe_goal(self):
        return (any(math.dist(self.goal, p) <= COLD_RADIUS for p in self.cold)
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
        if any(t.kind == "enemy" and t.distance <= 15 for t in snapshot.things):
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

        if link.mode == "swim":
            self.swim.add(here)
            self.freezing |= damaged
            if self.freezing:
                self.ice.update(self.swim)
            return True

        changed = False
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
        # At two quarter-hearts per tick, reserve one full tick on arrival.
        ticks_left = max(0, link.life // 2 - 1)
        self.hurry = self.retreat is None and remaining / 5 * self.step <= ticks_left * COLD_PERIOD
        if not self.hurry:
            self.cold.update(self.ticks)
            self.retreat = _outside(self.goal, here, self.origin, COLD_RADIUS + 6)
        return True

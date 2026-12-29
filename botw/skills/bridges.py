"""Find a fallen tree's ridge in object rays and cross it between two verified banks."""

import math
from dataclasses import dataclass, replace

from .. import walk
from ..game import GameError, GameGone, GameTimeout
from .base import Status
from .footing import DANGER_DROP
from .planner import MAX_DROP


SETTLE_FRAMES = 200
CROSSING_OVERRUN = 500
RUN_UP = 4.0
MAX_APPROACHES = 3
STUMP_MARGIN = 0.25  # Beyond the rounded outer 0.2 of the stump.
CUT_MARGIN = 0.125
CUT_SIDE_LIMIT = 0.5  # Retreat beyond this in the first two units of timber.
RAVINE_RETURN = "Demo048_0"


@dataclass(frozen=True)
class Axis:
    x: float
    z: float
    dx: float
    dz: float

    def point(self, along, side=0):
        return self.x + along * self.dx - side * self.dz, self.z + along * self.dz + side * self.dx

    def local(self, x, z):
        x, z = x - self.x, z - self.z
        return x * self.dx + z * self.dz, z * self.dx - x * self.dz


@dataclass(frozen=True)
class Ridge:
    start: tuple
    end: tuple
    heights: tuple  # Samples along the fitted line, including both tips.
    gap: tuple | None  # First and last unsupported samples, measured from start.
    supported: bool

    @property
    def length(self):
        return math.dist(self.start[::2], self.end[::2])

    @property
    def bridge(self):
        return self.supported and self.gap is not None

    def axis(self, reverse=False):
        a, b = (self.end, self.start) if reverse else (self.start, self.end)
        return Axis(a[0], a[2], (b[0] - a[0]) / self.length, (b[2] - a[2]) / self.length)


def _down(game, points, y, *, objects=False):
    """Keep the scan local in height, so roofs are skipped and a deep drop reads as missing."""
    heights = []
    for i in range(0, len(points), 256):
        rays = [((x, y + 3, z), (x, y - 4, z)) for x, z in points[i:i + 256]]
        heights.extend(None if t is None else y + 3 - 7 * t for t in game.rays(rays, objects=objects))
    return heights


def _ridge_heights(game, points, y, stump=None):
    tops = _down(game, points, y, objects=True)
    floors = _down(game, points, y)
    # Object rays also hit the stump. The patch of bare bank separating
    # it from the cut end can fit entirely between two rows of the scan.
    return [h if h is not None and abs(h - y) <= 1.8 and (f is None or h > f + 0.15)
            and (stump is None or math.dist(p, stump[::2]) > 0.75) else None
            for p, h, f in zip(points, tops, floors)]


@dataclass(frozen=True)
class Mount:
    # Bounds in the crossing's (along, side) frame. Keep both edges:
    # the fitted line need not bisect the cut end.
    edges: tuple
    stump: tuple | None
    offset: float | None  # None if the only possible mount is from the bank alongside.

    def width_at(self, along):
        return self.edges[max(0, min(len(self.edges) - 1, int(along * 4)))]

    @property
    def joined(self):
        return self.stump is not None and self.stump[1] > -0.6

    def crossing_point(self, desired):
        """The feet must clear both the rounded stump edges and the lip of the cut."""
        if not self.stump:
            return 0
        _, _, left, right = self.stump
        lo = max(-CUT_SIDE_LIMIT, left + STUMP_MARGIN, max(a for a, _ in self.edges[:2]) + CUT_MARGIN)
        hi = min(CUT_SIDE_LIMIT, right - STUMP_MARGIN, min(b for _, b in self.edges[:2]) - CUT_MARGIN)
        if lo <= hi:
            return min(hi, max(lo, desired))

    def track(self, along):
        """Cross the flat part of the stump and blend back onto the first two units of log."""
        if not self.offset:
            return 0
        near, far, _, _ = self.stump
        start = max(-RUN_UP, near - 2)
        merge = 0 if self.joined else far
        return self.offset * max(0, min(1, (along - start) / max(0.5, near - start),
                                         (2 - along) / (2 - merge)))


def _measure_mount(game, axis, y, stump):
    """Resolve the cut end and the stump separately, without the ridge scan's exclusion circle."""
    # Eight strips across the first two units. Count only contiguous top
    # hits touching the centre line, so nearby scenery can't widen the log.
    points = [axis.point((i + 0.5) / 4, j / 16) for i in range(8) for j in range(-15, 16)]
    tops = _ridge_heights(game, points, y)
    edges = []
    for start in range(0, len(tops), 31):
        row = [h is not None and abs(h - y) <= 0.65 for h in tops[start:start + 31]]
        if not row[15]:
            return None
        lo = hi = 15
        while lo and row[lo - 1]:
            lo -= 1
        while hi < 30 and row[hi + 1]:
            hi += 1
        edges.append(((lo - 15) / 16, (hi - 15) / 16))

    mount = Mount(tuple(edges), None, 0)
    if stump:
        s, side = axis.local(*stump[::2])
        # Stop short of the timber. The last ridge sample can be up to
        # 1/8 unit inside the true cut face.
        cells = [(s + i / 8, side + j / 8) for i in range(-8, 9) if s + i / 8 < -0.125
                 for j in range(-8, 9)]
        hits = _ridge_heights(game, [axis.point(*p) for p in cells], y)
        patch = [p for p, h in zip(cells, hits) if h is not None]
        if patch:
            alongs, sides = zip(*patch)
            mount = replace(mount, stump=(min(alongs), max(alongs), min(sides), max(sides)))
            middle = (min(sides) + max(sides)) / 2
            if abs(middle) < 1 / 16:  # Within half a sample of the axis.
                middle = 0
            return replace(mount, offset=mount.crossing_point(middle))
    return mount


def _direction(game, position):
    # The actor is near the cut end. Fit the bearing from two rings, even
    # when we never saw the cut or the trunk has rotated since it fell.
    x, y, z = position
    angles = [math.tau * i / 128 for i in range(128)]
    points = [(x + r * math.cos(a), z + r * math.sin(a)) for r in (3, 7) for a in angles]
    heights = _ridge_heights(game, points, y)
    weights = [(h is not None) + 2 * (k is not None) for h, k in zip(heights, heights[128:])]
    peak = max(range(128), key=lambda i: sum(weights[(i + j) % 128] for j in range(-3, 4)))
    sector = [(peak + j) % 128 for j in range(-9, 10)]
    hits = [angles[i] for i in sector for _ in range(weights[i])]
    if hits:
        return math.atan2(sum(map(math.sin, hits)), sum(map(math.cos, hits)))


def _measure(game, position, stump=None):
    x, y, z = position
    angle = _direction(game, position)
    if angle is None:
        return None
    axis = Axis(x, z, math.cos(angle), math.sin(angle))
    # Sample across the ridge every quarter unit. Use both edges, since
    # the highest single hit can jump between facets of the same trunk.
    steps = [i / 2 for i in range(-4, 65)]
    offsets = [i / 4 for i in range(-8, 9)]
    heights = iter(_ridge_heights(game, [axis.point(s, t) for s in steps for t in offsets], y, stump))
    rows = []
    longest = []
    for s in steps:
        strip = [t for t in offsets if next(heights) is not None]
        if len(strip) < 2 or strip[-1] - strip[0] > 2 or strip[-1] - strip[0] > len(strip) / 4:
            rows = []
            continue
        rows.append((s, (strip[0] + strip[-1]) / 2))
        if len(rows) > len(longest):
            longest = rows
    if len(longest) < 5 or longest[0][0] > 2.5:
        return None
    # Least squares removes both lateral offset at the actor and angular
    # error, which becomes dangerous at the far end even for a small yaw.
    mid = sum(s for s, _ in longest) / len(longest)
    side = sum(t for _, t in longest) / len(longest)
    slope = sum((s - mid) * (t - side) for s, t in longest) / sum((s - mid)**2 for s, _ in longest)
    if any(abs(t - side - slope * (s - mid)) > 0.3 for s, t in longest):
        return None  # A straight line would leave the middle of the measured ridge.
    angle += math.atan(slope)
    axis = Axis(*axis.point(mid, side), math.cos(angle), math.sin(angle))
    # Refine each tip along the fitted centre. Keep the last actual hit,
    # then check the entire walking line for holes between the two ends.
    half = (longest[-1][0] - mid) * math.hypot(1, slope)
    distances = [half + i / 8 for i in range(-4, 7)]
    ends = []
    for sign in (-1, 1):
        points = [axis.point(sign * d) for d in distances]
        tops = _ridge_heights(game, points, y, stump)
        # Walk outwards from the ridge so we cannot skip a seam of
        # bare ground and pick a different object's top as the tip.
        tip = None
        for (a, b), h in zip(points, tops):
            if h is None:
                break
            tip = a, h, b
        if tip is None:
            return None
        ends.append(tip)
    a, b = ends
    length = math.dist(a[::2], b[::2])
    count = math.ceil(length * 2)
    points = [(a[0] + (b[0] - a[0]) * i / count, a[2] + (b[2] - a[2]) * i / count)
              for i in range(count + 1)]
    floors = _down(game, points, y)
    tops = _down(game, points, y, objects=True)
    if any(h is None or abs(h - y) > 1.8 or (f is not None and h <= f + 0.15)
           for h, f in zip(tops, floors)):
        return None
    supported = all(floors[i] is not None and tops[i] - floors[i] <= 1.5 for i in (0, -1))
    deep = [i * length / count for i, (f, h) in enumerate(zip(floors, tops)) if f is None or h - f > 3]
    gap = (deep[0], deep[-1]) if deep else None
    return Ridge(a, b, tuple(tops), gap, supported)


@dataclass
class Trunk:
    position: tuple
    moved_at: int
    cut_at: int | None = None
    stump: tuple | None = None
    ridge: Ridge | None = None
    measured_at: int | None = None

    def settled(self, frame):
        # A new cut can pause before tumbling. Also require several unchanged
        # position readings after the slide, including when the cut was unseen.
        return frame - self.moved_at >= 32 and (self.cut_at is None or frame - self.cut_at >= SETTLE_FRAMES)

    def survey(self, game, frame, *, refresh=False):
        if (refresh or self.measured_at is None or
                (frame > self.measured_at and (not self.settled(self.measured_at) or self.ridge is None))):
            try:
                self.ridge = _measure(game, self.position, self.stump)
            except (GameGone, GameTimeout):
                raise
            except GameError:  # Older builds do not accept rays objects.
                self.ridge = None
            self.measured_at = frame
        return self.ridge


def remember_cut(game, frame, position, stump):
    game.trunks[position] = Trunk(position, frame, cut_at=frame, stump=stump)


def observe(game, link, things):
    """Match current readings by position. The returned ids last for this hold only."""
    def world(thing):
        return tuple(a + b for a, b in zip(link.position, thing.position))

    stumps = [world(t) for t in things if t.kind == "stump"]
    found = {}
    unmatched = set(game.trunks)
    for thing in things:
        if thing.kind != "trunk":
            continue
        pos = world(thing)
        key = min(unmatched, key=lambda p: math.dist(p, pos), default=None)
        if key is None or math.dist(key, pos) > 1.8:
            record = game.trunks[pos] = Trunk(pos, link.game_frame)
        else:
            unmatched.remove(key)
            record = game.trunks[key]
            if math.dist(pos, record.position) > 0.025:
                del game.trunks[key]
                record.position = pos
                record.moved_at = link.game_frame
                record.measured_at = record.ridge = None
                game.trunks[pos] = record
        if stumps:
            stump = min(stumps, key=lambda p: math.dist(p, pos))
            if math.dist(stump, pos) <= 2 and (record.stump is None or math.dist(stump, record.stump) > 0.025):
                record.stump = stump
                record.measured_at = record.ridge = None
        found[thing.id] = record
    return found


def _refuse(why, **details):
    return Status(True, False, "no route", dict(why=why, **details))


def select(ctx, route, path, requested):
    """Return an oriented crossing, a refusal, or None to keep the ground route."""
    observe(ctx.game, ctx.link, ctx.snapshot.things)
    trunks = ctx.game.journey.trunks
    if not trunks:
        return None
    here = ctx.link.position[::2]
    goal = route.goal
    distance = math.dist(here, goal)
    # A local ground plan can end at the rim with only a partial path.
    # Don't mistake an unrelated log for a reason to abandon a real detour.
    partial = not path or (not route.via and math.dist(path[-1][::2], goal) > 2)
    if route.via and not route.beyond and math.dist(route.via, goal) > 6:
        partial = True
    samples = [route.fine.height_at(*(a + (b - a) * i / distance for a, b in zip(here, goal)))
               for i in range(1, min(40, math.ceil(distance)))]
    drop = any(h is None or h < ctx.link.position[1] - 5 for h in samples)
    if not requested and not drop and not partial:
        return None

    records = [requested] if requested else [
        t for t in trunks.values() if math.dist(ctx.link.position, t.position) <= 100]
    if not records:
        return None
    # A player observation can inspect a moving log without advancing time.
    # Navigation waits for a fresh, stable reading before relying on it.
    since = ctx.frames
    while any(not t.settled(ctx.link.game_frame) for t in records):
        if ctx.frames - since >= 320:
            return _refuse("fallen trunk still moving")
        yield ctx.advance(12, "stick l 0 0", "release b")
        observe(ctx.game, ctx.link, ctx.snapshot.things)
    choices = []
    water_blocked = False
    for trunk in records:
        ridge = trunk.survey(ctx.game, ctx.link.game_frame)
        if not ridge or not ridge.bridge:
            continue
        a, b = ridge.gap
        along, _ = ridge.axis().local(*here)
        reverse = along > (a + b) / 2
        if not requested:
            target, _ = ridge.axis().local(*goal)
            if (reverse and target > a) or (not reverse and target < b):
                continue
        crossing = Crossing(trunk, reverse)
        if not crossing.run_up(ctx.game, ctx.link.position):
            continue
        # A narrow log doesn't provide the required shore clearance
        # over lethal water. Check the entire span before mounting.
        if route.water.check(crossing.start, [crossing.end]):
            water_blocked = True
            continue
        cost = math.dist(here, crossing.stage) + math.dist(crossing.end[::2], goal)
        choices.append((cost, crossing))
    if choices:
        return min(choices, key=lambda pair: pair[0])[1]
    if water_blocked and (requested or partial):
        return _refuse("water", water=route.water.memory.edge, nearest_dry=route.water.memory.nearest_dry)
    local = any(math.dist(t.position, ctx.link.position) < 24 for t in records)
    if requested or (partial and drop and distance <= 40 and local):
        return _refuse("no fallen trunk spans the gap")
    return None


class Crossing:
    """Mount from either bank. Only the stretch from the run-up to dry land can overrun a budget."""

    def __init__(self, trunk, reverse):
        self.trunk = trunk
        self.reverse = reverse
        ridge = trunk.ridge
        self.axis = ridge.axis(reverse)
        self.start, self.end = (ridge.end, ridge.start) if reverse else (ridge.start, ridge.end)
        self.length = ridge.length
        self.heights = ridge.heights[::-1] if reverse else ridge.heights
        self.mount_at = 0  # At the far end the trunk itself is the first obstacle.
        self.jump_at = None
        if not reverse and (trunk.stump is not None or trunk.cut_at is not None):
            # Measure the first jump from the stump. If it has unloaded, use
            # the observed 0.7-unit offset of the settled trunk actor.
            if trunk.stump is not None:
                self.mount_at = self.axis.local(*trunk.stump[::2])[0]
            else:
                self.mount_at = self.axis.local(*trunk.position[::2])[0] - 0.7
            self.jump_at = self.mount_at - 0.8
        self.run_from = -RUN_UP
        self.far_bank = self.length - ridge.gap[0] if reverse else ridge.gap[1]
        self.stage = self.axis.point(self.run_from)
        self.last_standing = None

    def trace(self, ctx, outcome, **details):
        if ctx.skill.trace:
            ctx.skill.trace(dict(frame=ctx.frames, position=ctx.link.position, bridge=[self.start, self.end],
                                 mode=ctx.link.mode, velocity=ctx.link.velocity, facing=ctx.link.facing_b,
                                 outcome=outcome, **details))

    def run_up(self, game, position):
        # Inside the approach corridor let pursuit take over immediately.
        # Walking to an exact staging point here can turn Link sideways.
        s, side = self.axis.local(*position[::2])
        if self.run_from <= s < 0 and abs(side) <= 1.5:
            self.stage = position[::2]
        # Check the dismount before committing to a bridge. The footpath
        # must continue beyond the tip as well as underneath it.
        points = [self.stage, self.axis.point(self.length + 0.5), self.axis.point(self.length + 1)]
        self.bank, *exit_floors = _down(game, points, self.start[1])
        return (self.bank is not None and abs(self.bank - self.start[1]) <= 1.8
                and all(h is not None and abs(h - self.end[1]) <= 1.8 for h in exit_floors))

    def fell(self, ctx):
        if ctx.info.get("outcome") != "fell":
            ctx.info["outcome"] = "fell"
            self.trace(ctx, "fell", last_standing=self.last_standing)

    def finish(self, ctx, status):
        # The automatic return can outlast the crossing allowance. In that
        # case the runner finishes without resuming the falling loop below.
        returned = RAVINE_RETURN in ctx.events[self.event_start:]
        if ctx.link.dead or returned:
            self.fell(ctx)
        if ctx.info.get("outcome") != "fell":
            return
        why = "fell into the ravine"
        if returned:
            why += " and was put back on the rim"
        ctx.info["returned_to_rim"] = returned
        if self.life_before is not None and ctx.link.life is not None:
            lost = max(0, self.life_before - ctx.link.life)
            if lost:
                why += f", lost {lost / 4:g} {'heart' if lost == 4 else 'hearts'}"
        if not ctx.link.dead:
            status.reason = "fell"
        status.info["why"] = why

    def supported(self, game, along, direction=1, side=0):
        # Bare bank is safe even inside the fitted endpoints, especially
        # on the step down from the stump before mounting the cut end.
        steps = (along + 0.5 * direction, along + direction)
        if direction < 0:
            # Probe the line from the actual feet back to the centre,
            # not a parallel strip of timber that we aren't standing on.
            points = [self.axis.point(s, side * max(0, 1 - (along - s) / 0.6)) for s in steps]
        else:
            points = [self.axis.point(s, self.mount.track(s)) for s in steps]
        floors = _down(game, points, self.start[1])
        tops = _down(game, points, self.start[1], objects=True)
        for s, h, f in zip(steps, tops, floors):
            # The top can taper abruptly just before the far bank.
            index = round(max(0, min(1, s / self.length)) * (len(self.heights) - 1))
            y = self.heights[index]
            floor = f is not None and -0.5 <= y - f <= 1.8
            timber = h is not None and abs(h - y) <= 0.65 and (f is None or h > f + 0.15)
            if not (floor or timber):
                return False
        return True

    def _heading_error(self, link):
        facing = link.facing_b or link.facing
        if facing:
            dot = facing[0] * self.axis.dx + facing[1] * self.axis.dz
            return math.degrees(math.acos(max(-1, min(1, dot))))

    def _missed_approach(self, ctx, s, side, blocked, attempts):
        link = ctx.link
        lo, hi = self.mount.width_at(s)
        # A landing can slide out across the cut faster than a walking
        # stride. Allow two frames of input plus two of carry before the
        # next safe stop. This check includes the airborne part of a jump.
        vx, _, vz = link.velocity
        lateral = (vz * self.axis.dx - vx * self.axis.dz) / ctx.game.config.step
        predicted = side + 4 * lateral if side * lateral > 0 else side
        sliding = 0 <= s <= 2 and (abs(predicted) > CUT_SIDE_LIMIT or not lo <= predicted <= hi)
        on_bank = s < 0 or (s <= 0.3 and link.position[1] < self.start[1] - 0.5)
        if not sliding and (link.mode != "ground" or not on_bank or s < self.mount_at - 3):
            return None
        angle = self._heading_error(link)
        # Align the run-up on the bank. Once alongside the stump allow
        # convergence into the measured opening, up to a 1-in-2 slope.
        entry = self.jump_at - 0.5 if self.jump_at is not None else -1.2
        if s < entry:
            off_line = abs(side - self.mount.track(s)) >= 0.2
        else:
            off_line = max(lo - side, side - hi) > max(0, -s * 0.5)
        if sliding or off_line or (angle is not None and angle > 30) or blocked > 55:
            return dict(mount_attempts=attempts, along=s, side=side, facing_degrees=angle, edges=(lo, hi),
                        predicted_side=predicted)

    def _on_far_bank(self, ctx, along, blocked, released):
        """Stop short of a tree or rock beyond the cut, on verified far-bank ground."""
        if along >= self.length + 0.25:
            return True
        if along < max(self.far_bank + 0.5, self.length - 1.5):
            return False
        x, y, z = ctx.link.position
        dx, dz = self.axis.dx, self.axis.dz
        ahead = [((x, y + h, z), (x + dx * 1.5, y + h, z + dz * 1.5)) for h in (0.5, 1.1)]
        objects = ctx.game.rays(ahead, objects=True)
        if not released and blocked < 4 and all(t is None for t in objects):
            return False
        # The last part of a log rests *on* the bank. Check plain ground
        # at the feet, behind, and to both sides before handing back.
        bank = Axis(x, z, dx, dz)
        points = [bank.point(s, t) for s, t in ((0, 0), (-1, 0), (0, 1), (0, -1))]
        floors = _down(ctx.game, points, y)
        landed = all(h is not None and -0.5 <= y - h <= 1.8 for h in floors)
        self.trace(ctx, "far bank check", along=along, floor=floors, plain=ctx.game.rays(ahead),
                   objects=objects, blocked_frames=blocked, landed=landed)
        return landed

    def _release_grip(self, ctx, along):
        """A world-space pursuit input becomes wall-relative on contact."""
        x, y, z = ctx.link.position
        floor, = ctx.game.rays([((x, y + 0.25, z), (x, y - DANGER_DROP, z))])
        drop = None if floor is None else floor * (DANGER_DROP + 0.25) - 0.25
        self.trace(ctx, "unexpected grip on crossing", along=along, floor_drop=drop)
        if drop is not None and drop <= MAX_DROP:
            return ctx.advance(3, "stick l 0 0", "press b 3")
        # Above a known bank, descend until release is safe. Hanging
        # over a void, keep going up to mantle instead of letting go.
        return ctx.advance(4, f"stick l 0 {1 if drop is None else -1} 4", "release b")

    def _mount_failed(self, ctx, miss):
        self.trace(ctx, "mount failed", **miss)
        why = (f"could not mount the fallen trunk after {miss['mount_attempts']} approaches "
               f"(along {miss['along']:.2f}, side {miss['side']:+.2f}")
        if miss["facing_degrees"] is not None:
            why += f", facing error {miss['facing_degrees']:.0f} degrees"
        return _refuse(why + ")", **miss)

    def _stride(self, ctx, aim, strength, jump, side=0):
        walk.steer_toward(ctx.game, *self.axis.point(aim, side), frames=2, strength=strength)
        commands = ("release b", "press x 2") if jump else ("release b",)
        # After braking for an unexpected sideways slide, measure the
        # line again from the stopped position before steering back.
        return ctx.advance(2, *commands, timber=True, replan=True)

    def _side_path(self, ctx):
        """Find a clear strip of bank past the stump, beside the measured cut."""
        near, far, left, right = self.mount.stump
        start = self.axis.local(*ctx.link.position[::2])
        # Try the side away from the stump first. Require actual bank
        # underneath the entire turn and jump, even underneath the log.
        for sign in sorted((-1, 1), key=lambda d: d * (left + right)):
            edge = max(sign * (hi if sign > 0 else lo) for lo, hi in self.mount.edges)
            outside = sign * (edge + 0.45)
            if left - 0.3 < outside < right + 0.3:
                continue
            for along in (0.875, 0.5, 1.25):
                if along < far + 0.4:
                    continue
                path = [(near - 0.6, outside), (along, outside)]
                samples = []
                a, b = start
                for u, v in path:
                    n = max(1, math.ceil(math.hypot(u-a, v-b) / 0.25))
                    samples.extend(self.axis.point(a+(u-a)*i/n, b+(v-b)*i/n) for i in range(1, n+1))
                    a, b = u, v
                tops = _down(ctx.game, samples, self.bank, objects=True)
                samples.extend(self.axis.point(along + d, t) for d in (0, 0.5, 1)
                               for t in (outside, outside / 2, 0))
                floors = _down(ctx.game, samples, self.bank)
                if (all(h is not None and abs(h - self.bank) <= 0.5 for h in floors)
                        and all(h is not None and h <= f + 0.2 for h, f in zip(tops, floors))):
                    return path

    def _side_mount(self, ctx, attempt):
        path = self._side_path(ctx)
        s, side = self.axis.local(*ctx.link.position[::2])
        self.trace(ctx, "side mount", attempt=attempt, path=path, along=s, side=side,
                   planned_side=path[-1][1] if path else None)
        if not path:
            return _refuse("no clear bank beside the fallen trunk")
        for aim, offset in path:
            best = math.inf
            since = ctx.frames
            while True:
                s, side = self.axis.local(*ctx.link.position[::2])
                distance = math.hypot(aim-s, offset-side)
                if distance < 0.2:
                    break
                if distance < best - 0.05:
                    since, best = ctx.frames, distance
                if ctx.frames - since > 20 or ctx.link.mode != "ground":
                    return _refuse("blocked beside the fallen trunk")
                yield self._stride(ctx, aim, min(0.55, distance), False, offset)
            # Shed the carry before the two right-angle turns on the bank.
            yield ctx.advance(6, "stick l 0 0", "release b")

        since = ctx.frames
        while ctx.frames - since < 40:
            s, side = self.axis.local(*ctx.link.position[::2])
            ground = ctx.link.mode == "ground"
            lo, hi = self.mount.width_at(s)
            if (ground and lo < side < hi and abs(side) <= CUT_SIDE_LIMIT
                    and abs(ctx.link.position[1] - self.start[1]) < 0.65):
                self.trace(ctx, "on cut from side", attempt=attempt, along=s, side=side)
                return None
            if abs(side) < 0.3:
                yield self._stride(ctx, s + 1, 0.35, False)
            else:
                yield self._stride(ctx, aim + 0.25, 0.55, ground and ctx.frames == since)
        return _refuse("could not mount the fallen trunk from the side")

    def cross(self, ctx):
        self.life_before = ctx.link.life
        self.event_start = len(ctx.events)
        # Re-check the full line after the approach. An actor can unload,
        # roll or rotate in place while walking up to a remembered bridge.
        observe(ctx.game, ctx.link, ctx.snapshot.things)
        frame = ctx.link.game_frame
        ridge = self.trunk.survey(ctx.game, frame, refresh=self.trunk.measured_at != frame)
        if not ridge or not ridge.bridge or not self.trunk.settled(frame):
            return _refuse("fallen trunk moved or is missing")
        if max(math.dist(self.start, ridge.end if self.reverse else ridge.start),
               math.dist(self.end, ridge.start if self.reverse else ridge.end)) > 0.2:
            return _refuse("fallen trunk moved or is missing")
        if not ctx.remaining:
            return Status(True, False, "budget")
        self.mount = _measure_mount(ctx.game, self.axis, self.start[1], None if self.reverse else self.trunk.stump)
        if self.mount is None:
            return _refuse("could not verify the width of the fallen trunk")
        if self.mount.stump:
            near, far, _, _ = self.mount.stump
            self.mount_at = (near + far) / 2
            # For a narrow seam take off close to the leading edge and
            # carry the same stride across both tops.
            self.jump_at = near - (0.15 if self.mount.joined else 0.3)
        ctx.crossing_deadline = ctx.budget + CROSSING_OVERRUN
        self.trace(ctx, "crossing", stump_at=self.mount_at if self.jump_at is not None else None,
                   stump_bounds=self.mount.stump, offset=self.mount.offset, cut_edges=self.mount.edges,
                   planned_side=self.mount.offset, joined=self.mount.joined)
        first_jump = False
        passed_stump = False
        last_progress = ctx.frames
        best = -math.inf
        previous_error = None
        approaches = 0
        run_from = self.run_from
        retreat = None
        turning = False
        released = False
        brakes = ctx.brakes
        while ctx.frames < ctx.crossing_deadline:
            x, y, z = ctx.link.position
            s, side = self.axis.local(x, z)
            ground = ctx.link.mode == "ground"
            if RAVINE_RETURN in ctx.events[self.event_start:] or y < min(self.start[1], self.end[1]) - 2:
                self.fell(ctx)
                while ctx.link.mode == "air" and RAVINE_RETURN not in ctx.events[self.event_start:]:
                    yield ctx.advance(4, "stick l 0 0")
                return Status(True, False, "fell")
            if ctx.link.mode == "climb":
                released = True
                yield self._release_grip(ctx, s)
                continue
            if released and not ground:
                yield ctx.advance(2, "stick l 0 0", "release b")
                continue
            if ground:
                self.last_standing = ctx.link.position
                if self._on_far_bank(ctx, s, ctx.frames - last_progress, released):
                    self.trace(ctx, "crossed")
                    ctx.info.update(crossed=True)
                    ctx.crossing_deadline = None
                    return None
                released = False
            if brakes != ctx.brakes:
                # Let go until the carry has died away, then remeasure
                # from the new position before resuming either direction.
                brakes = ctx.brakes
                yield ctx.advance(4, "stick l 0 0", "release b", "release x")
                continue
            if retreat and ground:
                # Turn just *behind* the staging point. Count an approach
                # only when we cross it on the axis, facing the cut end.
                if s > run_from + 0.2:
                    turning = False
                elif s <= run_from - 0.25 and abs(side) < 0.2:
                    turning = True
                angle = self._heading_error(ctx.link)
                if (turning and abs(s - run_from) <= 0.2 and abs(side) < 0.2
                        and angle is not None and angle < 5):
                    retreat = None
                    turning = first_jump = passed_stump = False
                    approaches += 1
                    best = -math.inf
                    self.trace(ctx, "approach", attempt=approaches, side=side, along=s,
                               run_up=-s, facing_degrees=angle, offset=self.mount.offset,
                               planned_side=self.mount.offset)
            progress = -s if retreat else s
            if progress > best + 0.08:
                best, last_progress = progress, ctx.frames
            blocked = ctx.frames - last_progress
            if not retreat:
                if self.mount.offset is None:
                    failure = yield from self._side_mount(ctx, max(1, approaches))
                    if failure:
                        return failure
                    first_jump = passed_stump = True
                    self.mount = replace(self.mount, stump=None, offset=0)
                    best, last_progress = -math.inf, ctx.frames
                    continue
                if not passed_stump and self.jump_at is not None and s >= self.mount_at:
                    self.trace(ctx, "at stump", along=s, side=side, attempt=max(1, approaches),
                               planned_side=self.mount.offset, slip=side-self.mount.offset)
                    passed_stump = True
                retreat = self._missed_approach(ctx, s, side, blocked, approaches)
                if retreat:
                    planned = self.mount.offset
                    # An alignment turn on the bank says nothing about
                    # how far landing on the stump will deflect us.
                    at_mount = first_jump or s >= (self.mount.stump[0] if self.mount.stump else self.mount_at)
                    slip = side - self.mount.track(s) if at_mount else 0
                    retreat.update(planned_side=planned, slip=slip)
                    if approaches < MAX_APPROACHES:
                        if approaches and at_mount and self.mount.stump:
                            # Compensate for the displacement at the failed
                            # mount. Don't repeat a line already at its limit.
                            new = self.mount.crossing_point(planned - slip)
                            if new == planned:
                                new = None
                            self.mount = replace(self.mount, offset=new)
                        retreat["next_planned_side"] = self.mount.offset
                        retreat["next_run_up"] = -run_from
                    if s >= 0:
                        self.trace(ctx, "back to bank", **retreat)
                    elif approaches < MAX_APPROACHES:
                        self.trace(ctx, "run-up", **retreat)
                    previous_error = None
                    best, last_progress, blocked = -s, ctx.frames, 0
                    if s >= 0:
                        yield ctx.advance(2, "stick l 0 0", "release b", "release x")
                        continue
                elif not approaches and (not self.mount.stump or first_jump or s >= self.jump_at):
                    # An initial turn away from the stump costs no attempt.
                    approaches = 1
            if retreat and approaches >= MAX_APPROACHES and ground and s < 0:
                return self._mount_failed(ctx, retreat)
            if blocked > 55:
                if ctx.link.mode == "air":
                    yield ctx.advance(2, "stick l 0 0", "release b")
                    continue
                self.trace(ctx, "blocked", along=s, side=side, retreat=bool(retreat), turning=turning)
                return _refuse("blocked on the fallen trunk", along=s, side=side)
            if not self.supported(ctx.game, s, -1 if retreat and not turning else 1, side):
                self.trace(ctx, "lost support")
                return _refuse("no continuous footing on the fallen trunk")
            if retreat:
                if turning:
                    yield self._stride(ctx, s + 3, 0.6, False)
                    continue
                # Leave the cut end first, then return to the start of the
                # run. The stump can block the way back from the bare strip.
                aim = s - 0.6 if s >= 0 else min(run_from, s - 1)
                strength = 0.45 if s >= 0 else 0.6
                jump = ground and self.jump_at is not None and s > self.mount_at and blocked >= 6
                yield self._stride(ctx, aim, strength, jump)
                continue

            # Use shorter pursuit through the stump so we don't cut
            # across its edge. The intended offset isn't lateral drift.
            bend = self.mount.offset and s < 2
            aim, strength = s + (0.75 if bend else 3), 0.6
            error = abs(side - self.mount.track(s))
            if 0 <= s <= self.length and error > 0.3:
                if previous_error is None:
                    self.trace(ctx, "correcting", side=side)
                elif error > previous_error + 0.01 and ground:
                    self.trace(ctx, "braking", side=side)
                    previous_error = error
                    yield ctx.advance(2, "stick l 0 0", "release b")
                    continue
                previous_error = error
                aim, strength = s + 1, 0.35
            else:
                previous_error = None
            jump = False
            # Jump onto the stump first. At either end, a blocked
            # step up onto the trunk needs a separate short press.
            if ground and self.jump_at is not None and not first_jump:
                # Collision with a wide stump can halt us just before the mark.
                if s >= self.jump_at or (blocked >= 6 and s >= self.jump_at - 0.5):
                    jump = first_jump = True
            elif ground and -1.2 <= s <= 0.3 and blocked >= 6 and not self.mount.joined:
                jump = True
            yield self._stride(ctx, aim, strength, jump, self.mount.track(aim) if bend else 0)
        self.trace(ctx, "crossing timed out")
        return _refuse("blocked on the fallen trunk")

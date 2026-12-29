"""Synthetic rock faces for the offline control server.

BOTW_FAKE_WALL is JSON with start [x,y,z], floor y, inward [dx,dz] (a cardinal
direction into the wall), boxes [[xmin,ymin,zmin,xmax,ymax,zmax], ...] and
optional actors [[name,x,y,z], ...]. Actor ids start at 1 in this order.
trunk_length and trunk_width control cut and pre-placed logs. trunk_direction is
for logs already on the ground. settle_frames lets a freshly cut log slide into place.
stump_size is length along the log, width across it and height above the bank.
ledge_floor is a measured height raster with x0,z0,spacing,heights (rows by z).
Ground jumps can only catch rock within 0.8 on the frame X is pressed.
jump_misses counts ground jumps onto the rock that fail to find a grip.
ignored_jumps counts ground presses against the rock that never leave the ground.
bad_grips lists [floor height, side min, side max, "miss" or "shed"] in the wall's
rightward coordinate. Rock in those strips looks solid to rays but cannot be held.
unlisted_trees hides the scenery pines from nearby while retaining object collision.
objects supplies additional boxes seen only by object rays.
run_physics defaults on for Guardian scenes. It models the measured speeds,
steering carry, sprint fatigue and the slow recovery after exhausting the wheel.
guardian_turn moves the cannon around the body with the given radius and period in frames.
coast adds the measured stick response and six frames of travel after release.
mantle_carry is a one-off horizontal coast [dx,dz] on the first top-out.
lakes are [xmin,zmin,xmax,zmax,surface,kind] rectangles, invisible to ground and rays.
shoves supplies external motion after input, [xmin,xmax,frames,dx,dz] in world units per frame.
walk_inertia is the fraction of walking velocity carried into the next frame.
ravine_return optionally supplies a rim position and event duration after a deep fall.
For an uneven face, append [dx/dy, dx/dz, dy/dz] to a box's six coordinates.
These shear the box about its upper edge at zmin.
Box surfaces can overlap. As with low ground scans, a ray starting inside a
box misses that box but can still see a buried surface.
"""

import math

from .game import actor_kind


def _entry(start, end, box):
    """First entering face of an axis-aligned box (slab intersection)."""
    near, far = -math.inf, 1
    for a, b, lo, hi in zip(start, end, box, box[3:]):
        if a == b:
            if not lo <= a <= hi:
                return None
        else:
            u, v = (lo - a) / (b - a), (hi - a) / (b - a)
            near, far = max(near, min(u, v)), min(far, max(u, v))
            if far < near:
                return None
    return near if near >= 0 else None


class _Stump:
    """The cut face in the same along/across frame as the associated log."""

    def __init__(self, position, direction, size):
        self.x, self.y, self.z = position
        self.dx, self.dz = direction
        length, width, self.height = size
        self.half = width / 2
        self.bounds = (-length/2, 0, -self.half, length/2, self.height, self.half)

    def local(self, p):
        x, y, z = p[0] - self.x, p[1] - self.y, p[2] - self.z
        return x*self.dx + z*self.dz, y, z*self.dx - x*self.dz

    def hit(self, start, end):
        return _entry(self.local(start), self.local(end), self.bounds)


class _Slab:
    """A leaning block with a diagonal front edge and a tilted top."""

    def __init__(self, box):
        self.bounds = box[:6]
        self.lean, self.diagonal, self.grade = box[6:]

    def local(self, x, y, z):
        dz = z - self.bounds[2]
        y -= self.grade * dz
        return x - self.lean * (y - self.bounds[4]) - self.diagonal * dz, y, z

    def hit(self, start, end):
        return _entry(self.local(*start), self.local(*end), self.bounds)

    def column(self, x, z):
        # Intersect a vertical line with the same block used for arbitrary rays.
        x0, y0, z0, x1, y1, z1 = self.bounds
        if not z0 <= z <= z1:
            return None
        x -= self.diagonal * (z - z0)
        if self.lean:
            a = y1 + (x - x0) / self.lean
            b = y1 + (x - x1) / self.lean
            y0, y1 = max(y0, min(a, b)), min(y1, max(a, b))
            if y0 > y1:
                return None
        elif not x0 <= x <= x1:
            return None
        offset = self.grade * (z - z0)
        return y0 + offset, y1 + offset


def height_hit(start, end, height):
    """First entry into a plain height field, including the sides of steps."""
    x, y, z = start
    dx, dy, dz = (b - a for a, b in zip(start, end))
    if not dx and not dz:
        h = height(x, z)
        return (h - y) / dy if dy < 0 and y >= h >= y + dy else None

    def above(t):
        return y + t * dy > height(x + t * dx, z + t * dz)

    # A one-unit probe can clip a single 0.25 cell of the measured rock
    # rib. Include the midpoint even if the segment rounds just above one.
    count = min(4096, 2 * math.ceil(math.hypot(dx, dz) * 4))
    outside = above(0)
    for i in range(1, count + 1):
        previous, outside = outside, above(i / count)
        if previous and not outside:
            lo, hi = (i - 1) / count, i / count
            for _ in range(24):
                mid = (lo + hi) / 2
                if above(mid):
                    lo = mid
                else:
                    hi = mid
            return hi
    return None


class Wall:
    def __init__(self, game, *, start, floor, boxes, inward=(-1, 0), stamina=1000, actors=(), lip_offset=0.65,
                 attach_frames=1, jump_misses=0, ignored_jumps=0, bad_grips=(),
                 trunk_length=19, trunk_width=1.2, trunk_direction=(1, 0), stump_size=(1, 1, 1.05),
                 settle_frames=0, walk_inertia=0,
                 ledge_floor=None, unlisted_trees=False, run_physics=None, guardian_demo=None, ravine_return=None,
                 objects=(), coast=False, shoves=(), mantle_carry=None, lakes=(), guardian_turn=None):
        self.game = game
        self.floor = floor
        self.ledge_floor = ledge_floor
        self.unlisted_trees = unlisted_trees
        self.objects = objects
        self.shoves = shoves
        self.coast = coast or bool(mantle_carry)
        self.mantle_carry = mantle_carry
        self.lakes = lakes
        self.boxes = [b for b in boxes if len(b) == 6]
        self.slabs = [_Slab(b) for b in boxes if len(b) != 6]
        self.lip_offset = lip_offset
        self.attach_frames = attach_frames
        self.jump_misses = jump_misses
        self.ignored_jumps = ignored_jumps
        self.bad_grips = bad_grips
        self.actors = []
        self.guardians = []
        self.guardian_demo = guardian_demo
        self.guardian_turn = guardian_turn
        self.turn_frame = 0
        self.cannons = {}
        self.ravine_return = ravine_return
        self.demo_played = False
        self.demo_left = 0
        self.demo_event = ""
        for name, x, y, z, *life in actors:
            hp = life[0] if life else (12 if name.startswith("Enemy_") else None)
            if name.startswith("Enemy_Guardian"):
                self.guardians.append(len(self.actors))
                if not life:
                    hp = 500
            self.actors.append((name, x, y, z, hp))
        self.run_physics = self.coast or (bool(self.guardians) if run_physics is None else run_physics)
        self.eyes = {}
        for i in self.guardians:
            _, x, y, z, _ = self.actors[i]
            for name, height in (("GuardianBeamCannon", 3.9), ("GuardianWeakPoint", 0.74)):
                parts = [(a, h, b) for key, a, h, b, _ in self.actors
                         if key == name and math.hypot(a - x, b - z) <= 3]
                if not parts:
                    parts.append((x, y + height, z))
                    self.actors.append((name, *parts[0], None))
                if name == "GuardianBeamCannon":
                    self.eyes[i] = min(parts, key=lambda p: math.hypot(p[0] - x, p[2] - z))
                    self.cannons[i] = next(j for j, actor in enumerate(self.actors)
                                           if actor[0] == name and actor[1:4] == self.eyes[i])
        self.ids = list(range(1, len(self.actors) + 1))
        self.next_id = len(self.ids) + 1
        self.trunk_length = trunk_length
        self.trunk_width = trunk_width
        self.logs = {i: tuple(v / math.hypot(*trunk_direction) for v in trunk_direction)
                     for i, actor in enumerate(self.actors) if actor_kind(actor[0]) == "trunk"}
        self.stump_size = stump_size
        direction = next(iter(self.logs.values()), (1, 0))
        self.stumps = {i: _Stump(actor[1:4], direction, stump_size)
                       for i, actor in enumerate(self.actors) if actor_kind(actor[0]) == "stump"}
        self.settle_frames = settle_frames
        self.walk_inertia = walk_inertia
        self.settling = {}
        self.cuts = {}
        self.inward = tuple(inward)
        self.right = -inward[1], inward[0]
        game.x, game.y, game.z = start
        self.reset(stamina)

    def reset(self, stamina=1000):
        self.wet_frames = 0
        self.exposure = {i: 0 for i in self.guardians}
        self.hidden = {i: 40 for i in self.guardians}
        self.stamina = stamina
        self.capacity = max(1000, stamina)
        self.crawl = 30 if stamina <= 0 else 0
        self.heading = None
        self.roll = (0, 0)
        self.roll_frames = 0
        self.reversing = 0
        self.push = None
        self.push_frames = 0
        self.climbing = False
        self.jumping = False
        self.slip = None
        self.jump_wall = False
        self.swing_start = -100
        self.tree_contact = False
        self.walked = False
        self.motion = (0, 0)
        self.cut = None
        h = self.ground(self.game.x, self.game.z, self.game.y + 0.1)
        self.falling = h is None or abs(h - self.game.y) > (0.3 if self.ledge_floor else 0)
        self.speed = 0
        self.fall_from = self.game.y

    def _surface(self, x, z):
        f = self.ledge_floor
        if f:
            i = round((x - f["x0"]) / f["spacing"])
            j = round((z - f["z0"]) / f["spacing"])
            rows = f["heights"]
            if 0 <= j < len(rows) and 0 <= i < len(rows[j]) and rows[j][i] is not None:
                return rows[j][i]
        return self.floor

    def ground(self, x, z, top):
        surface = self._surface(x, z)
        floor = surface if surface <= top else None
        h = None
        for x0, y0, z0, x1, y1, z1 in self.boxes:
            if x0 <= x <= x1 and z0 <= z <= z1:
                if y0 <= self.floor < y1:
                    floor = None
                if y1 <= top and (h is None or y1 > h):
                    h = y1
        for slab in self.slabs:
            bounds = slab.column(x, z)
            if bounds is None:
                continue
            y0, y1 = bounds
            if y0 <= self.floor < y1:
                floor = None
            if y1 <= top and (h is None or y1 > h):
                h = y1
        return h if h is not None else floor

    def nearby(self):
        for i, actor in enumerate(self.actors):
            if actor_kind(actor[0]) == "tree" and (self.unlisted_trees or math.dist(
                    (self.game.x, self.game.y, self.game.z), actor[1:4]) > 10):
                continue
            yield self.ids[i], actor

    def hit(self, start, end, *, objects=False):
        hits = [_entry(start, end, b) for b in self.boxes]
        hits.extend(slab.hit(start, end) for slab in self.slabs)
        if not self.game.no_enemy:
            for i in self.guardians:
                _, x, y, z, _ = self.actors[i]
                if math.hypot(start[0] - x, start[2] - z) < 2 and y <= start[1] <= y + 3:
                    return 0.0  # Rays fired from the actor itself hit its shell.
                hits.append(_entry(start, end, (x-2, y, z-2, x+2, y+3, z+2)))
        if objects:
            hits.extend(_entry(start, end, b) for b in self.objects)
            for i, (name, x, y, z, _) in enumerate(self.actors):
                kind = actor_kind(name)
                if kind == "stump":
                    hits.append(self.stumps[i].hit(start, end))
                if kind == "tree":
                    width, height = (0.25, 9.6) if self.unlisted_trees else (0.4, 16)
                    hits.append(_entry(start, end, (x-width, y, z-width, x+width, y+height, z+width)))
                if kind == "trunk":
                    fx, fz = self.logs[i]
                    def local(point):
                        a, b, c = point
                        along = (a-x)*fx + (c-z)*fz - 0.8
                        return along, b-y + 0.25 * along / self.trunk_length, (c-z)*fx - (a-x)*fz
                    half = self.trunk_width / 2
                    hits.append(_entry(local(start), local(end), (0, -0.6, -half, self.trunk_length, 0.55, half)))
        if self.ledge_floor:
            hits.append(height_hit(start, end, self._surface))
        elif start[1] >= self.floor >= end[1] and start[1] > end[1]:
            t = (start[1] - self.floor) / (start[1] - end[1])
            x, _, z = (a + t * (b - a) for a, b in zip(start, end))
            if self.ground(x, z, self.floor) is not None:
                hits.append(t)
        return min((t for t in hits if t is not None), default=None)

    def watch_link(self):
        """An optional once-only wake-up scene freezes Link and the shot clock."""
        g = self.game
        if self.guardian_turn:
            # The cannon and the actual origin of sight turn together, even
            # during neutral input before a trial starts.
            self.turn_frame += 1
            angle = math.tau * self.turn_frame / self.guardian_turn["period"]
            radius = self.guardian_turn["radius"]
            for i, part in self.cannons.items():
                _, x, _, z, _ = self.actors[i]
                eye = x + radius * math.cos(angle), self.eyes[i][1], z + radius * math.sin(angle)
                self.eyes[i] = eye
                self.actors[part] = ("GuardianBeamCannon", *eye, None)
        if self.guardian_demo and not self.demo_played:
            if math.dist((g.x, g.z), self.guardian_demo["at"]) <= 0.3:
                self.demo_played = True
                self.demo_left = self.guardian_demo.get("frames", 110)
                self.demo_event = "Demo333_0" if self.guardian_demo.get("named", True) else ""
                self.heading = None
                self.reversing = 0
            return
        for i in self.guardians:
            _, x, y, z, life = self.actors[i]
            seen = not g.no_enemy and life != 0 and math.dist((x, y, z), (g.x, g.y, g.z)) <= 60
            a, h, b = self.eyes[i]
            distance = math.hypot(g.x - a, g.z - b)
            if seen and distance > 1:
                start = a + (g.x - a) / distance, h, b + (g.z - b) / distance
                hit = self.hit(start, (g.x, g.y + 1, g.z))
                seen = hit is None or hit >= 0.97
            if seen:
                self.exposure[i] += 1
                self.hidden[i] = 0
            else:
                self.hidden[i] += 1
                if self.hidden[i] >= 40:
                    self.exposure[i] = 0
            if self.exposure[i] >= (160 if self.demo_played else 100) and g.settings.get("god_mode") != "true":
                g.life = 0

    def _front(self, y, side, *, ahead_of=-math.inf):
        """Depth of the exposed face along the inward axis at this height and lateral position."""
        depth = math.inf
        for x0, y0, z0, x1, y1, z1 in self.boxes:
            if y0 <= y < y1:
                a, b = self._local(x0, z0), self._local(x1, z1)
                if min(a[1], b[1]) <= side <= max(a[1], b[1]) and min(a[0], b[0]) >= ahead_of:
                    depth = min(depth, a[0], b[0])
        if self.slabs:
            fx, fz = self.inward
            start = -10000 * fx - side * fz, y, -10000 * fz + side * fx
            end = 10000 * fx - side * fz, y, 10000 * fz + side * fx
            for slab in self.slabs:
                hit = slab.hit(start, end)
                if hit is not None and 20000 * hit - 10000 >= ahead_of:
                    depth = min(depth, 20000 * hit - 10000)
        return depth

    def _local(self, x, z):
        return (x * self.inward[0] + z * self.inward[1],
                x * self.right[0] + z * self.right[1])

    def _place(self, depth, side):
        g = self.game
        g.x = depth * self.inward[0] + side * self.right[0]
        g.z = depth * self.inward[1] + side * self.right[1]

    def _fall(self):
        self.climbing, self.falling = False, True
        self.speed = 0
        self.fall_from = self.game.y

    def swing_air(self):
        return 8 <= self.game.game_frame - self.swing_start < 40

    def _chop(self):
        g = self.game
        hand = next((w for w in g.practice.page("weapons") if w["equipped"]), None)
        if not hand:
            return
        if self.walked:  # Simulate the common miss on the first swing after walking.
            self.walked = False
            return
        for i, (name, x, y, z, _) in enumerate(self.actors):
            if actor_kind(name) != "tree" or abs(y - g.y) > 2:
                continue
            dx, dz = x - g.x, z - g.z
            length = math.hypot(dx, dz)
            if not 0 < length <= 2.15 or dx * g.facing[0] + dz * g.facing[1] < 0.95 * length:
                continue
            hand["value"] -= 100
            if hand["value"] <= 0:
                g.practice.items.remove(hand)
            self.cuts[i] = self.cuts.get(i, 0) + 1
            if self.cuts[i] == 2:
                self.cut = i, (dx / length, dz / length)
            return

    def _replace_tree(self):
        i, (fx, fz) = self.cut
        name, x, y, z, _ = self.actors[i]
        offset, height = (0.2, 0) if self.settle_frames else (1, 0.7)
        self.actors[i] = (name + "_Trunk", x + offset * fx, y + height, z + offset * fz, None)
        self.logs[i] = fx, fz
        if self.settle_frames:
            self.settling[i] = self.game.game_frame, x, y, z
        self.ids[i] = self.next_id
        self.stumps[len(self.actors)] = _Stump((x, y, z), (fx, fz), self.stump_size)
        self.actors.append((name + "_Stump", x, y, z, None))
        self.ids.append(self.next_id + 1)
        self.next_id += 2
        self.cut = None

    def _settle_logs(self):
        for i, (frame, x, y, z) in list(self.settling.items()):
            t = min(1, (self.game.game_frame - frame) / self.settle_frames)
            fx, fz = self.logs[i]
            d = 0.2 + 0.5 * t
            self.actors[i] = (self.actors[i][0], x + fx * d, y + 0.7 * t, z + fz * d, None)
            if t == 1:
                del self.settling[i]

    def _near_log(self, x, y, z):
        for i, (fx, fz) in self.logs.items():
            _, a, b, c, _ = self.actors[i]
            along = (x - a) * fx + (z - c) * fz
            side = (z - c) * fx - (x - a) * fz
            if -2 <= along <= self.trunk_length + 2 and abs(side) <= 1.5 and abs(b - y) < 3:
                return True
        return False

    def _walk_log(self, x, z):
        """Use the same solids for foot contact and object rays. A cut end blocks a walking step."""
        g = self.game
        if not self.jumping and g.jump_start == g.game_frame - 1:
            self.jumping, self.takeoff = True, g.y
        top = g.y + 2
        hit = self.hit((x, top, z), (x, top - 5, z), objects=True)
        floor = top - 5 * hit if hit is not None else -math.inf
        if self.jumping:
            t = (g.game_frame - g.jump_start) / 10
            h = self.takeoff + 7.6 * t * (1 - t)
            if t < 0.5 and floor > h:
                g.y = h
                return
            if t < 1 and h > floor:
                g.x, g.y, g.z = x, h, z
                return
            self.jumping = False
        elif floor > g.y + 0.5:
            return
        for stump in self.stumps.values():
            along, _, side = stump.local((x, floor, z))
            if (not self.slip and abs(floor - (stump.y + stump.height)) < 1e-6
                    and abs(along) <= stump.bounds[3] and stump.half - 0.2 <= abs(side) <= stump.half):
                # On the rounded edge, slide to the bank on that side.
                speed = math.copysign((stump.half - abs(side) + 0.6) / 8, side)
                self.slip = 8, -stump.dz * speed, stump.dx * speed
            if (not self.slip and floor < g.y - 0.5 and abs(g.y - stump.y - stump.height) < 1e-6
                    and 0 < along - stump.bounds[3] < 0.6 and abs(side) < stump.half):
                # Feet can straddle a narrow seam. The rays still see
                # the bare strip, but a stride reaches the next solid.
                for i, (fx, fz) in self.logs.items():
                    _, a, _, b, _ = self.actors[i]
                    gap = 0.8 - (x-a)*fx - (z-b)*fz
                    if (0 < gap < 0.6 and along - stump.bounds[3] + gap < 0.6
                            and abs((z-b)*fx - (x-a)*fz) < self.trunk_width / 2):
                        floor = g.y
        g.x, g.z = x, z
        if floor < g.y - 2:
            self._fall()
        else:
            g.y = floor

    def _bad_grip(self, y, side):
        return next((kind for level, low, high, kind in self.bad_grips
                     if abs(level - y) <= 0.6 and low <= side <= high), None)

    def _jump_to_rock(self, x, z):
        """A ground jump clears the low rib. Hands reach the face after four frames."""
        g = self.game
        if not self.jump_wall:
            self.jump_wall = self.jumping = True
            self.takeoff = g.y
            # Check the chest ray before this frame's motion. Getting
            # close later in the arc cannot rescue a jump from too far out.
            dx, dz = x - g.x, z - g.z
            length = math.hypot(dx, dz)
            chest = g.x, g.y + 1.1, g.z
            reach = 0.8 / length if length else 0
            end = g.x + reach * dx, chest[1], g.z + reach * dz
            self.bad_takeoff = (self.hit(chest, end) is None
                                or self._bad_grip(g.y, self._local(g.x, g.z)[1]) is not None)
            self.push = None
        elapsed = g.game_frame - g.jump_start
        t = elapsed / 12
        g.y = self.takeoff + 4 * t * (1 - t)
        depth, side = self._local(x, z)
        wall = self._front(self.takeoff + 1.1, side)
        if self.slabs and depth > wall - 0.15:
            # Stop the jump at contact with an angled face. Clamping just
            # depth would slide a perpendicular jump sideways along the rock.
            old_depth, old_side = self._local(g.x, g.z)
            gap = self._front(self.takeoff + 1.1, old_side) - 0.15 - old_depth
            if math.isfinite(gap):
                fraction = max(0, gap) / (max(0, gap) + depth - (wall - 0.15))
                side = old_side + fraction * (side - old_side)
                wall = self._front(self.takeoff + 1.1, side)
        self._place(min(depth, wall - 0.15), side)
        if 4 <= elapsed <= 8 and wall - depth <= 0.35 and not self.jump_misses and not self.bad_takeoff:
            self._place(wall - 0.15, side)
            self.climbing, g.facing = True, self.inward
            self.jump_wall = self.jumping = False
        elif elapsed >= 12:
            self.jump_wall = self.jumping = False
            self.jump_misses = max(0, self.jump_misses - 1)
            floor = self.ground(g.x, g.z, self.takeoff + 0.5)
            if floor is None or floor < self.takeoff - 0.5:
                self._fall()
            else:
                g.y = floor

    def _climb(self, side, right, up):
        g = self.game
        if "b" in g.buttons:
            self._fall()
            return
        length = math.hypot(right, up)
        if not length:
            return
        jump = g.jump_start == g.game_frame - 1
        self.stamina = max(0, self.stamina - (310 if jump else 1.25))
        if self.stamina == 0:
            self._fall()
            return
        step = (3 if jump else 0.036) / length
        side += right * step
        y = g.y + up * step
        # Use the previous contact, since the shelf height itself can
        # change during a sideways step.
        before = self._local(g.x, g.z)[0] + 0.15
        after = self._front(y, side)
        if up < 0 and y <= self.floor + 1e-6:
            g.y, self.climbing = self.floor, False
            self._place(before - 0.65, side)
        elif (up > 0 and after - before >= 0.5) or (up < 0 and before - after >= 0.5):
            # Follow a leaning face. Only a sudden setback exposes a ledge.
            self._place(min(before, after) + self.lip_offset, side)
            floor = self.ground(g.x, g.z, max(y, g.y))
            if floor is not None and abs(floor - y) <= step + 0.1:
                g.y, self.climbing = floor, False
                if up > 0 and self.mantle_carry:
                    self.roll, self.mantle_carry = self.mantle_carry, None
                    self.roll_frames = 6
                    self.heading = math.atan2(self.roll[1], self.roll[0])
            elif math.isfinite(after):  # Traversed the side of a bump.
                g.y = y
                self._place(after - 0.15, side)
            else:
                self._fall()
        elif math.isfinite(after):
            g.y = y
            self._place(after - 0.15, side)
        else:
            self._fall()

    def _run(self, dx, dz):
        """Turn 90 degrees over eight frames, carrying 1.27 units along the old heading."""
        strength = min(1, math.hypot(dx, dz))
        distance = 0
        if self.crawl:
            self.crawl -= 1
            speed = 0.08
        elif strength and self.stamina > 0 and "b" in self.game.buttons:
            self.stamina = max(0, self.stamina - 15)
            if not self.stamina:
                self.crawl = 30
            speed = 0.404 if self.coast else 0.40
            distance = 0.60
        else:
            self.stamina = min(self.capacity, self.stamina + 10)
            speed = 0.277
            if self.coast:
                # Independent control points from the stopping trials.
                a, b, c = 0, 0, 0
                for s, v, d in ((0.4, 0.079, 0.13), (0.6, 0.110, 0.16), (0.8, 0.186, 0.30), (1, 0.277, 0.48)):
                    if strength <= s:
                        t = (strength - a) / (s - a)
                        speed, distance = b + t * (v - b), c + t * (d - c)
                        break
                    a, b, c = s, v, d
        if not strength:
            self.heading = None
            self.reversing = 0
            if self.roll_frames:
                # A linear deceleration over six frames (weights 6..1).
                weight = self.roll_frames / 21
                self.roll_frames -= 1
                return self.roll[0] * weight, self.roll[1] * weight
            return 0, 0
        angle = math.atan2(dz, dx)
        if self.heading is None:
            self.heading = angle
        delta = math.remainder(angle - self.heading, math.tau)
        if not self.reversing and abs(delta) > 3 * math.pi / 4:
            self.reversing = 4
        if self.reversing:
            # Brake and reverse over four frames, without a sweeping turn.
            self.reversing -= 1
            t = self.reversing / 4
            x = t * math.cos(self.heading) + (1 - t) * math.cos(angle)
            z = t * math.sin(self.heading) + (1 - t) * math.sin(angle)
            if not self.reversing:
                self.heading = angle
        else:
            self.heading += max(-math.pi / 16, min(math.pi / 16, delta))
            x, z = math.cos(self.heading), math.sin(self.heading)
        if self.coast:
            self.roll = x * distance, z * distance
            self.roll_frames = 6
        else:
            speed *= strength
        return x * speed, z * speed

    def check_water(self):
        g = self.game
        for x0, z0, x1, z1, surface, kind in self.lakes:
            if x0 <= g.x <= x1 and z0 <= g.z <= z1 and g.y < surface - 0.4:
                self.wet_frames += 1
                if kind in (2, 3, 4) and self.wet_frames % 8 == 0 and g.settings.get("god_mode") != "true":
                    g.life = max(0, g.life - 2)
                return
        self.wet_frames = 0

    def frame(self, dx, dz, right, up):
        g = self.game
        if self.settling:
            self._settle_logs()
        depth, side = self._local(g.x, g.z)
        if self.falling:
            self.speed += 0.04
            h = self.ground(g.x, g.z, g.y)
            if self.ravine_return and self.fall_from - g.y > 10:
                g.x, g.y, g.z = self.ravine_return["position"]
                if g.settings.get("god_mode") != "true":
                    g.life = max(0, g.life - 4)
                self.falling = False
                self.motion = (0, 0)
                self.demo_event = "Demo048_0"
                self.demo_left = self.ravine_return["frames"]
                return
            if h is None or g.y - self.speed > h:
                g.y -= self.speed
            else:
                g.y, self.falling = h, False
                # Walk-offs to a known floor up through 20 cost no life.
                # A ravine with an automatic rescue uses its own event above.
                if self.fall_from - h > 20 and g.settings.get("god_mode") != "true":
                    g.life = 0 if self.fall_from - h > 40 else max(0, g.life - 4)
            return
        if self.climbing:
            self.heading = None
            self.roll_frames = 0
            if self.tree_contact:
                if "b" in g.buttons or self.stamina <= 0:
                    self.tree_contact = False
                    self._fall()
                elif up:
                    self.stamina = max(0, self.stamina - 1.25)
                    g.y += 0.036 * abs(up)
            else:
                self._climb(side, right, up)
            return
        if self.cut and g.game_frame - self.swing_start >= 40:
            self._replace_tree()
        if "y" in g.buttons and g.game_frame - self.swing_start > 40:
            self.swing_start = g.game_frame - 1
        elapsed = g.game_frame - self.swing_start
        if elapsed == 8:
            self._chop()
        if elapsed < 40:
            self.motion = (0, 0)
            return
        if self.run_physics:
            dx, dz = self._run(dx, dz)
        else:
            self.stamina = min(self.capacity, self.stamina + 10)
        if "a" in g.buttons and g.y > self.floor:
            lip = self._front(g.y - 0.1, side)
            if 0 <= depth - lip <= 1.3:
                g.y -= 0.1
                self._place(lip - 0.15, side)
                self.climbing, g.facing = True, self.inward
                return
        if self.walk_inertia:
            # Releasing or reversing the stick does not cancel a running step.
            k = self.walk_inertia
            dx = k * self.motion[0] + (1 - k) * dx
            dz = k * self.motion[1] + (1 - k) * dz
            if math.hypot(dx, dz) < 0.01:
                dx = dz = 0
            self.motion = dx, dz
        if not (dx or dz) and not self.jumping and not self.slip:
            self.push = None
            return
        speed = (1 if self.run_physics else 8.46 / (1.5 * g.step)) * g.step_speed_scale
        x, z = g.x + dx * speed, g.z + dz * speed
        if self.slip:
            frames, sx, sz = self.slip
            x, z = g.x + sx, g.z + sz
            self.slip = (frames - 1, sx, sz) if frames > 1 else None
        for shove in self.shoves:
            lo, hi, frames, sx, sz = shove
            if frames and lo < g.x < hi:
                shove[2] -= 1
                x, z = g.x + sx, g.z + sz
                break
        for i, (name, tx, ty, tz, _) in enumerate(self.actors):
            if actor_kind(name) != "tree":
                continue
            old = math.dist((g.x, g.y, g.z), (tx, ty, tz))
            new = math.dist((x, g.y, z), (tx, ty, tz))
            if old <= 10 < new:
                self.ids[i] = self.next_id
                self.next_id += 1
            # The thinner scenery pine has a smaller collision radius. A
            # gripping Link faces the bark within reach of his hands.
            if new < old and new <= (1.2 if self.unlisted_trees else 1.4):
                g.x, g.z = x, z
                length = math.hypot(tx - x, tz - z)
                if length:
                    g.facing = (tx - x) / length, (tz - z) / length
                self.motion = (0, 0)
                self.climbing = self.tree_contact = True
                return
        self.walked = True
        if self.jump_wall or (g.jump_start == g.game_frame - 1 and (g.y > self.floor + 5 or self.push is not None)
                              and not self._near_log(x, g.y, z)
                              and 0 <= self._front(g.y + 1.1, side) - depth <= 3):
            if self.ignored_jumps:
                self.ignored_jumps -= 1
                g.jump_start = None
                return
            self._jump_to_rock(x, z)
            return
        if self.jumping or self._near_log(x, g.y, z):
            if dx or dz:
                g.facing = dx / math.hypot(dx, dz), dz / math.hypot(dx, dz)
            self._walk_log(x, z)
            return
        d, r = self._local(x, z)
        # Ruins can have several walls along the same heading. Walking
        # past the end of one must not snap Link back to its far side.
        wall = self._front(g.y + 0.1, r, ahead_of=depth)
        defect = self._bad_grip(g.y, r) if self.bad_grips else None
        if defect == "shed" and d > depth + 1e-6 and wall - depth <= 1.2:
            # A low projection can deflect the push before chest contact.
            self._place(depth - 0.016, r)
            return
        if d >= wall - 0.15 and d > depth + 1e-6:
            self._place(wall - 0.15, r)
            if self.push is None or math.dist(self.push, (dx, dz)) > 0.1:
                self.push = dx, dz
                self.push_frames = 0
            self.push_frames += 1
            if not defect and self.push_frames >= self.attach_frames:
                self.climbing, g.facing = True, self.inward
                self.push = None
        else:
            self.push = None
            if self.ledge_floor and self._surface(x, z) > g.y + 0.3:
                # A collision with the diagonal rib deflects a push along it.
                tangent = (dx + dz) * 0.5
                x, z = g.x + tangent * speed, g.z + tangent * speed
                if self._surface(x, z) > g.y + 0.3:
                    return
            g.x, g.z = x, z
            g.facing = dx / math.hypot(dx, dz), dz / math.hypot(dx, dz)
            tolerance = 0.3 + 1e-6 if self.ledge_floor else 0.1
            floor = self.ground(x, z, g.y + tolerance)
            if floor is None or abs(floor - g.y) > tolerance:
                self._fall()
            else:
                g.y = floor

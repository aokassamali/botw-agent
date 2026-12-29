"""A pitch at a time, sharing the navigation loop's holds, hazards and budget."""

import math
from dataclasses import replace

from .. import walk
from .base import Status
from .planner import STAMINA_PER_UNIT, pitch_reach
from .wall import JUMP_REACH, LEVEL, MIN_RISE, Wall, find_wall, wall_ahead


ATTACH_FRAMES = 60  # Walking into a wall at the base only.
TAKEOFF_DISTANCE = 0.7
LEAD_LIMIT = 14  # Guarded steps to get within reach on a ledge.
JUMP_LIMIT = 20  # Frames from X, independent of how long it took to get close.
JUMP_TRIES = 4
CENTER_FRAMES = 240
CENTER_STALL = 30
PITCH_OVERRUN = 700
CLIMB_SPEED = 0.036


def enemy_nearby(ctx):
    return any(t.ordinary_enemy and (t.life is None or t.life > 0) and t.distance <= 20
               for t in ctx.snapshot.things)


class Climber:
    def __init__(self, route):
        self.route = route
        self.wall = None
        self.walls = []
        self.trail = []
        self.target = None
        self.chain = ()
        self.joining = False
        self.attached = False
        self.base = False
        self.returning = False
        self.falling = False
        self.blocked_at = None
        self.center = self.rest = None
        self.exit_wall = False
        self.settle_since = self.brake_edge = None
        self.last_standing = None
        self.last_y = self.air_y = None
        self.jumps = []
        self.rechecked = False

    def _begin(self, wall):
        # Keep the original local coordinates of any remembered contacts.
        for known in self.walls:
            if (abs(known.top - wall.top) <= LEVEL and math.hypot(known.x - wall.x, known.z - wall.z) <= 6
                    and known.fx * wall.fx + known.fz * wall.fz > 0.95):
                known.reach = wall.reach
                wall = known
                break
        else:
            self.walls.append(wall)
        self.wall = wall
        self.route.via = None
        self.trail.clear()
        self.target = None
        self.chain = ()
        self.blocked_at = None
        self.center = self.rest = None
        self.exit_wall = False
        self.settle_since = self.brake_edge = None
        self.last_standing = None
        self.last_y = self.air_y = None
        self.jumps = []
        self.rechecked = False
        self.attached = self.returning = self.falling = self.joining = False

    def consider(self, ctx, goal_y, path, approach, rise):
        position = ctx.link.position
        if not wall_ahead(self.route, position, goal_y, path, approach, rise):
            return False
        wall = find_wall(ctx.game, position, self.route.goal, pitch_reach(self.route.max_stamina), goal_y)
        if not wall:
            return False
        # The same face can still be in the scan while walking away from it.
        if any(math.dist(position[::2], foot) <= 6 and wall.fx * dx + wall.fz * dz > 0.8
               for foot, (dx, dz) in self.route.failed_faces(position[1])):
            return False
        self._begin(wall)
        return True

    def seek_rest(self, ctx):
        """An unrecorded contact is never a foothold. Find the nearest real one on either side."""
        x, y, z = ctx.link.position
        reach = pitch_reach(self.route.max_stamina)
        wall = find_wall(ctx.game, ctx.link.position, self.route.goal, reach, self.route.goal_y, attached=True)
        if wall is None:
            if not ctx.link.facing_b:
                self.wall = None
                return
            wall = Wall(ctx.game, x, z, *ctx.link.facing_b, y + reach, reach)
        self._begin(wall)
        wall = self.wall
        here = wall.local(ctx.link.position)
        ledges = wall.scan(here, minimum=0.05)
        ledges.extend(dict(**wall.describe(p), confirmed=not reason, reason=reason or "clear")
                      for p, reason in wall.lower(here, minimum=0.05))
        for p in sorted(wall.landings, key=lambda p: (here.travel(p), p.y)):
            if here.travel(p) > reach:
                break
            if wall.connected(here, p, attached=True):
                self._pitch(ctx, here, p, ledges=ledges, recovery=wall.centre(p))
                self.joining = self.recovering = True
                return
        self._trace(ctx, ledges=ledges, outcome="no visible rest, climbing down")
        self.wall = None

    def _trace(self, ctx, **fields):
        if self.route.trace:
            self.route.trace(dict(frame=ctx.frames, position=ctx.link.position, goal=self.route.goal,
                                  stamina=ctx.link.stamina, top=self.wall.top, reach=self.wall.reach,
                                  inward=(self.wall.fx, self.wall.fz), **fields))

    def _stop(self, ctx, here):
        # After a retreat the useful diagnostic is the gap higher up,
        # not the distance from the floor to every ledge on the wall.
        if self.route.trace:
            blocked = self.blocked_at or here
            self._trace(ctx, outcome="no route", blocked_at=self.wall.centre(blocked),
                        relaxed=self.route.relaxed.copy(),
                        disconnected=self.wall.disconnected(blocked))
        why = "wall too tall, no reachable ledge found"
        if self.wall.attempts:
            p, _ = self.wall.attempts[-1]
            why = f"no safe attach for ledge at y {p.y:.1f}"
        elif self.wall.missed:
            _, p = self.wall.missed[-1]
            why += f" (missed ledge at y {p.y:.1f})"
        return Status(True, False, "no route", {"wall": why})

    def _pitch(self, ctx, source, target, *, chain=(), **fields):
        self.source, self.target = source, target
        self.chain = chain or (target,)
        self.attached = self.recovering = False
        self.vertical = 1 if target.y > source.y else -1
        self.progress = ctx.link.game_frame
        self.attach_frames = 0
        self.highest = source.y
        self.grip_direction = None
        self.base_direction = None
        self.base_via = None
        self.shift = self.grip_spot = self.rest_clearance = None
        self.jumps = []
        self.jump_frame = None
        self.closest = math.inf
        self.pitch = dict(start=self.wall.centre(source), end=self.wall.centre(target), travel=source.travel(target))
        if chain:
            fields.update(chain=[self.wall.describe(p) for p in chain], attach=self.wall.centre(self.foot))
        self._trace(ctx, pitch=self.pitch, **fields)

    def _quieter_mount(self, ctx, here, foot, target):
        """Allow a traverse on rock instead of lining up beside a patrol."""
        wall = self.wall
        x, _, z = ctx.link.position
        enemies = [(x + t.position[0], z + t.position[2]) for t in ctx.snapshot.things
                   if t.ordinary_enemy and t.life != 0]
        if not enemies:
            return foot

        def clearance(point):
            a, _, b = wall.centre(point)
            dx, dz = a - x, b - z
            length2 = max(0.001, dx * dx + dz * dz)
            nearest = math.inf
            for u, v in enemies:
                t = max(0, min(1, ((u - x) * dx + (v - z) * dz) / length2))
                nearest = min(nearest, math.hypot(x + t * dx - u, z + t * dz - v))
            return nearest

        # Leave five units beyond the live 20-unit handoff for a moving
        # enemy. Try the shortest walk first, keeping the confirmed pitch.
        original = best = clearance(foot)
        if best >= 25:
            return foot
        chosen = foot
        count = math.ceil(abs(foot.side - here.side))
        for i in range(count):
            side = here.side + (foot.side - here.side) * i / count
            p = wall.mount(here, side)
            if (p and p.travel(target) <= wall.reach and not wall.missed_pitch(p, target)
                    and clearance(p) > best and wall.connected(p, target)):
                chosen, best = p, clearance(p)
                if best >= 25:
                    break
        if chosen != foot:
            self._trace(ctx, outcome="avoid enemy at wall", original=wall.centre(foot),
                        attach=wall.centre(chosen), clearance=best, original_clearance=original)
        return chosen

    def _ascent(self, ctx, here, ledges, base):
        wall = self.wall
        direct = None
        # No walking approach on a ledge. Test the grip at the feet
        # after choosing the pitch, even if the far scan suggests another mount.
        foot = wall.mount(here, here.side) if base else here
        chain = wall.choose(here) if foot else ()
        if base and not chain:
            if self.route.fine:
                ledges.extend(wall.scan(here, wider=self.route.fine))
            # Pay for lateral travel on the ground when a direct pitch would be too long.
            for p in sorted(wall.landings, key=here.travel):
                if not MIN_RISE <= p.y - here.y <= wall.reach or wall.missed_pitch(here, p):
                    continue
                foot = wall.mount(here, p.side)
                if foot:
                    chain = wall.choose(foot)
                    if chain:
                        break
            # On uneven rubble the hypothetical walk-up point can have
            # no floor at Link's height even with the face at arm's length.
            # Use the real footing for the push, never a walk over the gap.
            if not chain and not wall.failed_mount(here, here.side):
                direct = self._grip(here, here.y, inward=True)
                if direct:
                    chain = wall.choose(here, from_grip=True)
                    if chain:
                        foot = here
        if not chain:
            if base and not foot:
                # Keep an explanation even when no walkable approach was
                # found and we never pressed into the rock.
                options = [p for p in wall.landings if MIN_RISE <= p.y - here.y <= wall.reach]
                if options:
                    wall.attempts.append((min(options, key=here.travel), None))
            return False
        if base and not direct:
            # Only line up on the floor. On a shelf do the traverse on the rock.
            aligned = wall.mount(here, chain[0].side)
            if aligned and wall.connected(aligned, chain[0]):
                foot = aligned
            if self.route.avoid_enemies:
                foot = self._quieter_mount(ctx, here, foot, chain[0])
        self.base = base
        self.foot = foot
        self._pitch(ctx, foot if base else here, chain[0], ledges=ledges, chain=chain)
        if direct:
            self.base_direction = direct
            self._trace(ctx, outcome="base grip from current footing", direction=direct,
                        rock_distance=wall.grip_distance(ctx.link.position, *direct))
        return True

    def _rescan(self, ctx, here):
        """Before retreating, look for the rim again from this shelf and local face."""
        self.rechecked = True
        old = self.wall
        position = ctx.link.position
        normal = old.local_face(here)
        fresh = find_wall(ctx.game, position, self.route.goal, old.reach, self.route.goal_y)
        if fresh is None and normal is None:
            return False
        # A high scan from the base can have selected a shoulder below
        # the rim. Its height also capped every subsequent ledge scan.
        top = max(old.top, fresh.top) if fresh else old.top
        normal = normal or (fresh.fx, fresh.fz)
        wall = Wall(ctx.game, position[0], position[2], *normal, top, old.reach)
        wall.water = old.water

        def convert(p):
            return replace(wall.local(old.centre(p)), patch_size=p.patch_size)

        wall.failed_mounts = [convert(p) for p in old.failed_mounts]
        wall.missed = [(convert(a), convert(b)) for a, b in old.missed]
        wall.attempts = [(convert(p), convert(q) if q else None) for p, q in old.attempts]
        wall.jump_spots = old.jump_spots
        local = wall.local(position)
        ledges = wall.scan(local)
        self.wall = wall
        self._trace(ctx, outcome="measured local face", previous_top=old.top, previous_inward=(old.fx, old.fz))
        if not self._ascent(ctx, local, ledges, False):
            self._trace(ctx, outcome="no local ascent", ledges=ledges)
            self.wall = old
            return False
        self.walls.append(wall)
        self.trail = [convert(p) for p in self.trail]
        if self.rest:
            self.rest = convert(self.rest)
        return True

    def _choose(self, ctx, here):
        wall = self.wall
        while self.trail and self.trail[-1].y >= here.y - LEVEL:
            self.trail.pop()
        base = not self.trail and wall.at_base(here)
        if not self.returning:
            ledges = wall.scan(here)
            if self._ascent(ctx, here, ledges, base):
                return True
            if not base and not self.rechecked and self._rescan(ctx, here):
                return True
            self._trace(ctx, ledges=ledges, outcome="no reachable ledge")
            self.blocked_at = here
            self.returning = True
        if base:
            return False

        # Prefer the actual footholds. A journey starting halfway up has no such history.
        if self.trail:
            lower = [self.trail[-1]]
        else:
            results = wall.lower(here)
            self._trace(ctx, ledges=[dict(**wall.describe(p), confirmed=not reason, reason=reason or "clear")
                                     for p, reason in results])
            lower = sorted((p for p, reason in results if not reason), key=here.travel)
        for p in lower:
            if here.travel(p) <= wall.reach and wall.connected(here, p):
                self._pitch(ctx, here, p)
                return True
        return False

    def _finish(self, ctx, here):
        self.jumps = []
        self.rechecked = False
        target = self.target
        self.target = None
        self.chain = ()
        self.attached = False
        at_rim = here.y >= self.wall.top - LEVEL
        landed = at_rim or (abs(here.y - target.y) <= LEVEL and abs(here.side - target.side) <= 2
                            and abs(here.depth - target.depth) <= 2)
        # A mantle over rubble during the approach is a change of footing.
        # Do not blacklist the only landing above a short step at the base.
        rubble = (not landed and self.vertical > 0 and not self.joining and self.base
                  and abs(here.y - self.source.y) < MIN_RISE
                  and self.highest - self.source.y < MIN_RISE and self.wall.at_base(here))
        self._trace(ctx, pitch=self.pitch, outcome="landed" if landed else "new footing" if rubble else "missed",
                    velocity=ctx.link.velocity, facing=ctx.link.facing_b, camera=ctx.snapshot.camera)
        if not landed and not rubble:
            self.wall.missed.append((self.source, target))
        joining, self.joining = self.joining, False
        at_base = joining and self.wall.at_base(here)
        self.exit_wall = self.wall.top - here.y < MIN_RISE or at_base
        if not joining and here.y >= self.source.y + MIN_RISE - LEVEL:
            self.trail.append(self.source)
        # The rim can be lower than the shelf. Keep the original target
        # and its height, but release the mantle input before walking.
        self.rest = None
        self.brake_edge = None
        if landed and target.patch_size and not at_base:
            self.center = target if self.exit_wall else self.wall.preferred_rest(target)
            self.settle_since = ctx.link.game_frame
            self.center_from = here
            self.center_frames = self.center_progress = 0
            self.center_best = math.inf

    def _advance(self, ctx, frames, *commands, jump=False):
        since = ctx.link.game_frame
        step = ctx.advance(frames, *commands, centering=self.center is not None, grip=jump, ledge=True, replan=True)
        if step.info.get("brake"):
            self.settle_since = since
            self.brake_edge = step.info["edge"]
            # A cancelled press doesn't count. A jump already sent can
            # still read ground for a frame, so keep its in-air bearing.
            if self.jump_frame is None:
                self.attach_frames = 0
                self.grip_direction = None
        return step

    def _walk(self, ctx, x, z, *, strength=1, jump=False):
        """All ledge motion, including the push onto rock, is a single guarded frame."""
        px, _, pz = ctx.link.position
        distance = math.hypot(x - px, z - pz)
        if distance < 0.001:
            return None
        dx, dz = (x - px) / distance, (z - pz) / distance
        level = (self.center or self.rest or self.source).y
        descending = self.target is not None and self.vertical < 0
        if not self.wall.supported(ctx.link.position, dx, dz, level, descending=descending):
            return None
        walk.steer_toward(ctx.game, x, z, frames=1, strength=strength)
        commands = ("press x 1",) if jump else ()
        return self._advance(ctx, 1, "release b", *commands, jump=jump)

    def _at_rest(self, ctx, distance):
        self.rest, self.center = self.center, None
        self._trace(ctx, outcome="at rest", landing=self.wall.describe(self.rest),
                    center_frames=self.center_frames, distance=distance)

    def _center(self, ctx, here):
        target = self.center
        depth, side = target.depth - here.depth, target.side - here.side
        distance = math.hypot(depth, side)
        if distance < self.center_best:
            self.center_best = distance
            self.center_progress = self.center_frames
        stalled = self.center_frames - self.center_progress >= CENTER_STALL
        # Crossing the perpendicular through the planned spot means we
        # passed it. Don't turn back towards the lip to chase the last step.
        start = self.center_from
        passed = depth * (target.depth - start.depth) + side * (target.side - start.side) <= 0
        near = distance <= max(1.0, target.patch_size / 2)
        if distance <= 0.12 or ((stalled or passed) and near and self.wall.floor_under(ctx.link.position, target.y)):
            return self._at_rest(ctx, distance)
        if stalled:
            why = "no progress toward ledge centre"
        elif self.center_frames >= CENTER_FRAMES:
            why = f"could not reach ledge centre in {CENTER_FRAMES} frames"
        else:
            x, _, z = self.wall.centre(target)
            px, _, pz = ctx.link.position
            # The farther probe can overrun a narrow patch. Try a diagonal
            # that still approaches the centre before stopping in place.
            bearing = math.atan2(z - pz, x - px)
            strength = max(0.18, 0.8 * min(1, distance))
            for turn in (0, math.pi / 4, -math.pi / 4):
                dx, dz = math.cos(bearing + turn), math.sin(bearing + turn)
                if self.brake_edge:
                    if self._toward_drop(ctx.link.position, dx, dz):
                        continue
                    strength = min(0.4, strength)
                step = self._walk(ctx, px + dx, pz + dz, strength=strength)
                if step is not None:
                    self.center_frames += 1
                    if not step.info.get("brake"):
                        self.brake_edge = None
                    return step
            floor = self.wall.floor_under(ctx.link.position, target.y)
            if near and floor:
                return self._at_rest(ctx, distance)
            why = "no safe step to ledge centre" if floor else "not on confirmed floor and cannot reach it safely"
        self._trace(ctx, outcome="could not reach centre", landing=self.wall.describe(target),
                    center_frames=self.center_frames, distance=distance, why=why)
        return Status(True, False, "no route", {"why": why, "landing": self.wall.centre(target)})

    def _jump_stop(self, ctx, why):
        why = f"ledge at y {self.source.y:.1f}, {why}"
        self._trace(ctx, outcome="no route", pitch=self.pitch, why=why, jumps=self.jumps)
        return Status(True, False, "no route", {"wall": why, "jumps": list(self.jumps)})

    def _failed_jumps(self, ctx):
        presses = [j for j in self.jumps if j["pressed"]]
        skipped = [j["result"] for j in self.jumps if not j["pressed"]]
        details = [f"{len(skipped)} pushes without a jump ({', '.join(skipped)})"] if skipped else []
        if presses:
            distances = ", ".join(f"{j['rock_distance']:.2f}" for j in presses)
            details.append(f"{len(presses)} failed jumps of up to {JUMP_LIMIT} frames (rock distances {distances})")
        return self._jump_stop(ctx, ", ".join(details))

    def _toward_drop(self, position, dx, dz):
        if not self.brake_edge:
            return False
        x, _, z = position
        a, _, b = self.brake_edge
        return dx * (a - x) + dz * (b - z) > 0

    def _grip(self, here, level, *, inward=False):
        position = self.wall.centre(here)
        for dx, dz in self.wall.grip(here):
            if inward and dx * self.wall.fx + dz * self.wall.fz < 0.5:
                continue
            if (not self._toward_drop(position, dx, dz)
                    and self.wall.grip_distance(position, dx, dz) is not None
                    and self.wall.supported(position, dx, dz, level)):
                return dx, dz

    def _other_spot(self, ctx, level):
        """Try a half-unit along the local face, on either side of a known stance."""
        wall = self.wall
        if self.rest_clearance is None:
            self.rest_clearance = wall.drop_clearance(self.jumps[0]["spot"], level)
        previous = self.jumps[-1]["spot"]
        choices = []
        # If one side runs out of floor, try the other side of the original
        # rest. Only revisit an older miss after trying three distinct spots.
        for jump in reversed(self.jumps):
            x, _, z = jump["spot"]
            dx, dz = jump["direction"]
            for offset in (0.5, -0.5):
                point = x - dz * offset, level, z + dx * offset
                if math.dist(point[::2], previous[::2]) < 0.4:
                    continue
                known = next((held for p, held in reversed(wall.jump_spots.items())
                              if abs(p[1] - level) <= LEVEL and math.dist(p[::2], point[::2]) < 0.35), None)
                if known is False and len(self.jumps) < 3:
                    continue
                choices.append(((known is False, known is None), point))
        for _, point in sorted(choices, key=lambda choice: choice[0]):
            local = wall.local(point)
            if (local.travel(self.target) <= wall.reach
                    and wall.safe_shift(ctx.link.position, point, level, self.rest_clearance)
                    and self._grip(local, level)
                    and wall.connected(local, self.target, attached=True)):
                return point

    def _reposition(self, ctx, level):
        if self.shift is None:
            self.shift = self._other_spot(ctx, level)
            if self.shift is None:
                return self._jump_stop(ctx, "no safe shift along the ledge")
            self.shift_frames = 0
            self._trace(ctx, outcome="shift along ledge", spot=self.shift, clearance=self.rest_clearance,
                        attempt=len(self.jumps) + 1)
        x, _, z = self.shift
        distance = math.dist(ctx.link.position[::2], (x, z))
        if distance > 0.075:
            if self.shift_frames < 45:
                step = self._walk(ctx, x, z, strength=min(0.35, max(0.16, distance)))
                if step is not None:
                    self.shift_frames += 1
                    return step
            return self._jump_stop(ctx, "could not reach safe jump spot")
        if math.hypot(*ctx.link.velocity) / ctx.game.config.step > 0.001:
            self.settle_since = ctx.link.game_frame
            return ctx.advance(1, "stick l 0 0", "release b")
        if (not self.wall.floor_under(ctx.link.position, level)
                or self.wall.drop_clearance(ctx.link.position, level) < self.rest_clearance):
            return self._jump_stop(ctx, "no safe footing at jump spot")
        self.shift = None

    def _ledge_jump(self, ctx, here):
        level = (self.rest or self.source).y
        if self.grip_direction is None:
            if len(self.jumps) >= JUMP_TRIES:
                return self._failed_jumps(ctx)
            if self.jumps:
                step = self._reposition(ctx, level)
                if step is not None:
                    return step
            elif math.hypot(*ctx.link.velocity) / ctx.game.config.step > 0.001 or (not ctx.frames and ctx.link.moving):
                self.settle_since = ctx.link.game_frame
                return ctx.advance(1, "stick l 0 0", "release b")
            self.grip_direction = self._grip(here, level)
            if not self.grip_direction:
                return self._jump_stop(ctx, f"no safe grip within {JUMP_REACH} units")
            self.grip_spot = ctx.link.position
            self.grip_distances = []
            self.brake_edge = None
        return self._grip_step(ctx, here)

    def _abandon_push(self, ctx, why, *, step=None):
        self.jumps.append(dict(spot=self.grip_spot, direction=self.grip_direction, pressed=False,
                               velocity=ctx.link.velocity, lead_frames=self.attach_frames,
                               lead_distances=self.grip_distances))
        return self._retry(ctx, why, self.attach_frames, step=step)

    def _being_shed(self, ctx):
        vx, _, vz = ctx.link.velocity
        dx, dz = self.grip_direction
        return (vx * dx + vz * dz) / ctx.game.config.step < -0.002

    def _grip_step(self, ctx, here):
        """Measure along the locked bearing before each step, including the frame of X."""
        dx, dz = self.grip_direction
        x, _, z = ctx.link.position
        distance = self.wall.grip_distance(ctx.link.position, dx, dz)
        press = distance is not None and distance <= TAKEOFF_DISTANCE
        if self.base:
            # The base already had a full push. Try another entrance if
            # it left us too far out or moving away from the face.
            if not press or self._being_shed(ctx):
                self._trace(ctx, outcome="base jump withheld", direction=self.grip_direction,
                            rock_distance=distance, velocity=ctx.link.velocity, pitch=self.pitch)
                return None
        else:
            distances = self.grip_distances
            distances.append(distance)
            if distance is None:
                return self._abandon_push(ctx, "lost rock before jump")
            if len(distances) >= 3 and distances[-3] < distances[-2] < distance:
                return self._abandon_push(ctx, "rock receding")
            if not press and self.attach_frames >= LEAD_LIMIT:
                return self._abandon_push(ctx, f"still {distance:.2f} from rock after {LEAD_LIMIT} frames")
        takeoff = ctx.link.game_frame
        step = self._walk(ctx, x + dx, z + dz, strength=0.8, jump=press)
        if step is None:
            return None if self.base else self._jump_stop(ctx, "unsafe step to wall")
        if step.info.get("brake"):
            return step
        self.attach_frames += 1
        if self.attach_frames == 1:
            self._trace(ctx, outcome="pushing into rock", direction=self.grip_direction, pitch=self.pitch,
                        attempt=len(self.jumps) + 1, rock_distance=distance)
        if press:
            self.jump_frame = takeoff
            self.left_ground = ctx.link.mode in ("air", "glide")
            ctx.pitch_deadline = ctx.budget + PITCH_OVERRUN
            spot = self.wall.centre(here) if self.base else self.grip_spot
            self.jumps.append(dict(spot=spot, takeoff=self.wall.centre(here), direction=self.grip_direction, pressed=True,
                                   rock_distance=distance, lead_frames=self.attach_frames - 1,
                                   lead_distances=[distance] if self.base else self.grip_distances,
                                   mode_after_press=ctx.link.mode))
            self._trace(ctx, outcome="base jump" if self.base else "ledge jump", pitch=self.pitch,
                        attempt=len(self.jumps), **self.jumps[-1])
        elif ctx.link.mode == "ground":
            # Check each push immediately. At a budget boundary the next
            # call's first observation has lost this velocity.
            if self._being_shed(ctx):
                return self._abandon_push(ctx, "shed by rock", step=step)
        return step

    def _record_grip(self, ctx, result, elapsed):
        attempt = self.jumps[-1]
        attempt.update(result=result, frames=elapsed)
        self.wall.jump_spots[attempt["spot"]] = result == "held"
        outcome = "jump missed" if self.base else "could not attach"
        self._trace(ctx, outcome="grip held" if result == "held" else outcome, pitch=self.pitch,
                    attempt=len(self.jumps), **attempt)

    def _retry(self, ctx, result, elapsed, *, step=None):
        self._record_grip(ctx, result, elapsed)
        self.jump_frame = self.grip_direction = self.grip_spot = None
        if self.base:
            # A new push needs a different piece of the base.
            return None
        self.attach_frames = 0
        if len(self.jumps) >= JUMP_TRIES:
            return self._failed_jumps(ctx)
        self.settle_since = ctx.link.game_frame
        if step is not None:
            return step  # The next tick's wait_for_stop supplies neutral.
        return ctx.advance(1, "stick l 0 0", "release b", "release x")

    def _await_grip(self, ctx, mode):
        """Keep the bearing in flight, never walk on after landing from a missed jump."""
        airborne = mode in ("air", "glide")
        self.left_ground |= airborne
        elapsed = ctx.link.game_frame - self.jump_frame
        if not airborne and (self.left_ground or elapsed >= JUMP_LIMIT):
            self.jumps[-1]["airborne"] = self.left_ground
            return self._retry(ctx, "landed again" if self.left_ground else "stayed grounded", elapsed)
        if airborne and elapsed < JUMP_LIMIT:
            dx, dz = self.grip_direction
            x, _, z = ctx.link.position
            walk.steer_toward(ctx.game, x + dx, z + dz, frames=1, strength=0.8)
            return ctx.advance(1, "release b")
        # The press can take a few frames to show up. Don't let a delayed
        # or grounded X turn into a long walk along a narrow ledge.
        return ctx.advance(1, "stick l 0 0")

    def _other_base(self, ctx, here):
        x, _, z = ctx.link.position
        enemies = [(x + t.position[0], z + t.position[2]) for t in ctx.snapshot.things
                   if t.ordinary_enemy and t.life != 0]
        best, margin = None, 20
        for via, foot in self.wall.other_mounts(here, self.target):
            clearance = min((math.dist(e, self.wall.centre(p)[::2]) for e in enemies for p in (via, foot)),
                            default=math.inf)
            if clearance >= 25:
                return via, foot
            if clearance > margin:
                best, margin = (via, foot), clearance
        return best

    def _mount(self, ctx, here):
        if not ctx.remaining:
            return Status(True, False, "budget")
        if ctx.link.stamina is None:
            return self._stop(ctx, here)
        if ctx.link.stamina < self.route.max_stamina:
            return ctx.advance(8, "stick l 0 0", "release b")
        if self.vertical > 0 and not self.base:
            return self._ledge_jump(ctx, here)
        if self.attach_frames >= ATTACH_FRAMES:
            if self.vertical < 0:
                self._trace(ctx, pitch=self.pitch, outcome="could not attach")
                return self._stop(ctx, here)
            if self.grip_direction is not None:
                # The steady push already supplied the jump's lead-in.
                step = self._grip_step(ctx, here)
                if step is not None:
                    return step
            # Two failed pushes on one protrusion do not disprove the landing.
            wall = self.wall
            wall.attempts.append((self.target, here))
            wall.failed_mounts.append(self.foot)
            count = sum(p.travel(self.target) < 3 and q is not None and abs(q.y - here.y) < MIN_RISE
                        for p, q in wall.attempts)
            other = self._other_base(ctx, here) if count < JUMP_TRIES else None
            self._trace(ctx, pitch=self.pitch, outcome="could not attach", attach=wall.centre(self.foot),
                        attempt=count, retry=wall.centre(other[1]) if other else None,
                        via=wall.centre(other[0]) if other else None)
            if other is None:
                if count >= 2:
                    wall.missed.append((self.source, self.target))
                self.target = None
                self.chain = ()
                return ctx.advance(1, "stick l 0 0")
            self.base_via, self.foot = other
            self.source = self.foot
            self.pitch = dict(start=wall.centre(self.source), end=wall.centre(self.target),
                              travel=self.source.travel(self.target))
            self.base_direction = self.grip_direction = None
            self.attach_frames = 0
            self.closest = math.inf
        if self.base_via is not None:
            x, _, z = self.wall.centre(self.base_via)
            distance = math.dist(ctx.link.position[::2], (x, z))
            if distance > 0.25:
                self.attach_frames += 2
                walk.steer_toward(ctx.game, x, z, frames=2, strength=min(0.65, distance))
                return self._advance(ctx, 2, "release b")
            self.base_via = None
            self.attach_frames = 0
        if self.target.y < here.y:
            # Never walk off to reach a lower landing. Verify both the
            # shelf underfoot and the rock to catch below the edge.
            level = (self.rest or self.source).y
            lip, below = self.wall.fronts([(here.side, level - h) for h in (0.4, 1.5)])
            if (lip is None or below is None or here.depth < lip or abs(lip - below) > 1
                    or not self.wall.floor_under(ctx.link.position, level)):
                self._trace(ctx, outcome="unsafe descent", pitch=self.pitch, lip=lip, below=below)
                return self._stop(ctx, here)
            self.attach_frames += 1
            if here.depth - lip <= 1.25:
                # Remove the outward input before asking for Climb Down.
                # Check for contact every frame, including during the press.
                tap = ("press a 3",) if self.attach_frames % 8 == 2 else ()
                return ctx.advance(1, "stick l 0 0", "release b", *tap)
            x, _, z = self.wall.point(here.side, here.y, lip)
            step = self._walk(ctx, x, z, strength=0.3)
            if step is None:
                self._trace(ctx, outcome="unsafe descent", pitch=self.pitch, lip=lip, below=below)
                return self._stop(ctx, here)
            return step
        # Walking input is still camera-relative. Push into the rock without X or B.
        remaining = math.hypot(self.foot.side - here.side, self.foot.depth - here.depth)
        n = min(ctx.remaining, 4 if remaining > 1.5 else 1)
        # A long walk along the base is not time spent pushing on the face.
        if remaining > 1.5 and remaining < self.closest - 0.3:
            self.attach_frames = 0
            self.closest = remaining
        self.attach_frames += n
        x, _, z = self.wall.point(self.foot.side, here.y, max(self.foot.depth + 0.4, here.depth + 0.4))
        px, _, pz = ctx.link.position
        if self.base_direction:
            x, z = px + self.base_direction[0], pz + self.base_direction[1]
        length = math.hypot(x - px, z - pz)
        self.grip_direction = (x - px) / length, (z - pz) / length
        walk.steer_toward(ctx.game, x, z, frames=n)
        return self._advance(ctx, n, "release b")

    def _recover(self, ctx, here, reason):
        wall = self.wall
        available = {self.source, *self.trail, *wall.landings}
        for p in sorted(available, key=here.travel):
            if p == self.target and reason in ("low stamina", "pitch deadline", "hurt"):
                # Already steering at the nearest rest. A turn would spend even more.
                return
            if p == self.target or here.travel(p) > wall.reach:
                continue
            if p == self.source or p in self.trail or wall.connected(here, p):
                self._trace(ctx, pitch=self.pitch, outcome=reason, recovery=wall.centre(p))
                if reason != "hurt":
                    wall.missed.append((self.source, self.target))
                self.target = p
                self.chain = (p,)
                self.vertical = 1 if p.y > here.y else -1
                self.pitch = dict(start=ctx.link.position, end=wall.centre(p), travel=here.travel(p))
                self.recovering = True
                self.closest = math.inf
                return

    def interrupted(self, ctx):
        """Finish only the shorter leg to a known rest after taking damage."""
        here = self.wall.local(ctx.link.position)
        if not self.recovering:
            self._recover(ctx, here, "hurt")
            self.recovering = True
        return self._steer(ctx, here)

    def _steer(self, ctx, here):
        if not self.attached:
            self.closest = math.inf
        self.highest = max(self.highest, here.y)
        self.attached = True
        distance = here.travel(self.target)
        if distance < self.closest - 0.3:
            self.closest, self.progress = distance, ctx.link.game_frame
        missed = (here.y - self.target.y) * self.vertical > LEVEL
        if not self.recovering:
            if missed or ctx.link.game_frame - self.progress > 80:
                self._recover(ctx, here, "missed" if missed else "stalled")
            elif ctx.link.stamina is not None and ctx.link.stamina < distance * STAMINA_PER_UNIT:
                self._recover(ctx, here, "low stamina")
            elif ctx.pitch_deadline is not None and distance > (ctx.pitch_deadline - ctx.frames) * CLIMB_SPEED:
                self._recover(ctx, here, "pitch deadline")

        # The third rotation column is Link's forward axis. Its right is (-fz, fx).
        # Ignore normal displacement, including a lip jutting toward the camera.
        fx, fz = ctx.link.facing_b or (self.wall.fx, self.wall.fz)
        tx, _, tz = self.wall.centre(self.target)
        x, _, z = ctx.link.position
        side = (tz - z) * fx - (tx - x) * fz
        dy = self.target.y - here.y
        scale = max(0.5, abs(dy), abs(side))
        stick = side / scale
        vertical = self.vertical * max(0.5, abs(dy)) / scale
        n = 1 if abs(dy) < 1 else 6
        return ctx.advance(n, f"stick l {stick} {vertical} {n}")

    def observe_fall(self, ctx):
        """Detect a drop even if a later hold has already caught lower rock or reported death."""
        y = ctx.link.position[1]
        if ctx.link.mode in ("air", "glide") and self.air_y is None:
            self.air_y = self.last_y
        dropped = any(h is not None and h - y > 1 for h in (self.last_y, self.air_y))
        self.last_y = y
        if not dropped or self.falling:
            return
        # A short step down through rubble at the foot can include air.
        # Preserve the pitch until contact, unless we actually climbed away.
        if (self.target and not self.joining and self.base and self.vertical > 0 and not ctx.link.dead
                and abs(y - self.source.y) < MIN_RISE and self.highest - self.source.y < MIN_RISE):
            return
        self.falling = True
        self._trace(ctx, outcome="fell", last_standing=self.last_standing, mode=ctx.link.mode,
                    pitch=self.pitch if self.target else None)
        if self.target and self.attached:
            self.wall.missed.append((self.source, self.target))
        if self.last_standing:
            self.route.block_wall(self.last_standing, (self.wall.fx, self.wall.fz))
        self.target = self.center = self.rest = None
        self.settle_since = self.brake_edge = None
        self.chain = ()
        self.attached = self.returning = self.joining = False

    def land(self, ctx):
        """Finish ground contact before the walker can wait or choose a new heading."""
        self.observe_fall(ctx)
        if self.falling:
            return None
        self.air_y = None
        self.last_standing = ctx.link.position
        here = self.wall.local(ctx.link.position)
        if self.attached:
            self._finish(ctx, here)
        if self.center:
            # A long climb can consume almost the whole pitch overrun.
            # Keep the remaining centring allowance across neutral holds.
            allowance = CENTER_FRAMES - self.center_frames + int(self.settle_since is not None)
            ctx.pitch_deadline = max(ctx.pitch_deadline or 0, ctx.frames + allowance)
        if self.settle_since is not None:
            step = ctx.wait_for_stop(self.settle_since, centering=self.center is not None)
            if step:
                return step
            self.settle_since = None
            if self.brake_edge:
                if self.center and not self.exit_wall and not self.returning:
                    grip = self._grip(here, here.y)
                    if grip:
                        # We can start the next pitch without moving along
                        # the lip. Recheck this grip after the stamina wait.
                        self._trace(ctx, outcome="grip after brake", direction=grip, edge=self.brake_edge,
                                    landing=self.wall.describe(self.center))
                        self.center = None
                        self.rest = here
                elif self.target and self.base and self.jump_frame is None:
                    self.target = None
                    self.chain = ()
        if self.center:
            step = self._center(ctx, here)
            if step is not None:
                return step
        if self.exit_wall:
            self.wall = None
        return None

    def tick(self, ctx, mode, frame):
        """Return None to resume walking, or one bounded step / a safe failure."""
        here = self.wall.local(ctx.link.position)
        self.observe_fall(ctx)
        if self.target and self.jump_frame is not None and mode != "climb":
            step = self._await_grip(ctx, mode)
            if step is not None:
                return step
        if mode in ("air", "glide"):
            return ctx.advance(4, "stick l 0 0")
        self.air_y = None
        if mode == "climb":
            if self.jump_frame is not None:
                self._record_grip(ctx, "held", ctx.link.game_frame - self.jump_frame)
            elif self.target and not self.attached and self.grip_spot is not None:
                # The lead alone made contact. Never send X once on rock.
                self.jumps.append(dict(spot=self.grip_spot, direction=self.grip_direction, pressed=False,
                                       lead_frames=self.attach_frames, lead_distances=self.grip_distances))
                self._record_grip(ctx, "held", self.attach_frames)
            self.jump_frame = None
            if self.falling or self.target is None:
                self.seek_rest(ctx)
                if self.wall is None:
                    return ctx.advance(4, "stick l 0 -1 4")
                here = self.wall.local(ctx.link.position)
            if self.target:
                return self._steer(ctx, here)
        self.falling = False
        self.last_standing = ctx.link.position
        if (self.target and not self.attached and self.vertical > 0 and self.base
                and 1 < abs(here.y - self.source.y) < MIN_RISE and self.wall.at_base(here)):
            # Walked onto a different piece of rubble without a grip.
            self._trace(ctx, pitch=self.pitch, outcome="new footing")
            self.target = None
            self.chain = ()
        if enemy_nearby(ctx):
            self._trace(ctx, outcome="enemy nearby")
            return Status(True, False, "no route", {"why": "enemy nearby"})
        if self.target is None and not self._choose(ctx, here):
            if ctx.pitch_deadline is not None and not ctx.remaining:
                return Status(True, False, "budget")
            if mode == "ground" and not self.trail and self.wall.at_base(here):
                x, _, z = ctx.link.position
                enemies = [(x + t.position[0], z + t.position[2]) for t in ctx.snapshot.things
                           if t.ordinary_enemy and t.life != 0]
                if self.route.detour_wall(ctx.link.position, (self.wall.fx, self.wall.fz), frame, enemies):
                    self._trace(ctx, outcome="wall detour", via=self.route.via, relaxed=self.route.relaxed.copy())
                    self.wall = None
                    return None
            return self._stop(ctx, here)
        return self._mount(ctx, self.wall.local(ctx.link.position))

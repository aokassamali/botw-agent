"""Controller rules. Each yield advances exactly one bounded tick at a hold."""

import math
from dataclasses import dataclass

from .. import walk
from ..game import POUCH_CATEGORIES, edible
from ..saves import MENU_FRAMES, PUSH_FRAMES
from ..state import LANDMARKS
from . import bridges
from .base import SKILLS, Skill, Status
from .climbing import PITCH_OVERRUN, Climber, enemy_nearby
from .guardians import BREAK_FRAMES, approach_strength
from .navigation import Journey, Route
from .planner import MAX_DROP, WALK_GRADE, climb_ahead
from .wall import MIN_RISE


CLIMB_LET_GO = "press b 3"  # Checked on the real game: B drops Link off the wall.


def _schema(arguments=None, **types):
    """All fields travel on the wire. Null asks for the constructor default."""
    properties = {}
    for name, kind in types.items():
        description = arguments[name]
        if isinstance(description, list):
            properties[name] = dict(type=kind, enum=description)
        else:
            properties[name] = dict(type=kind, description=description)
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def _ok(**info):
    return Status(True, True, "success", info)


def _fail(reason, **info):
    return Status(True, False, reason, info)


def _health(life):
    return dict(life_before=life, life_after=life, life_lost=0, hits=[])


def _record_life(ctx):
    """Timestamp each loss at the first hold showing it, including death before the zero reading."""
    life = 0 if ctx.link.dead else ctx.link.life
    if "life_before" not in ctx.info:
        ctx.info.update(_health(life))
    previous = ctx.info["life_after"]
    if life is not None:
        ctx.info["life_after"] = life
        if previous is not None and life < previous:
            lost = previous - life
            ctx.info["hits"].append(dict(frame=ctx.frames, quarters=lost))
            ctx.info["life_lost"] += lost
            return lost
    return 0


def _enemies(ctx):
    return [dict(id=t.id, distance=t.distance) for t in ctx.snapshot.things
            if t.kind == "enemy" and (t.life or 0) > 0]


class Scripted(Skill):
    """Keep sequence state between ticks, including across a dialogue interruption."""

    trace = None

    def start(self, ctx):
        self._steps = self.script(ctx, **self.args)

    def tick(self, ctx):
        try:
            return next(self._steps)
        except StopIteration as end:
            return end.value


def _wait(ctx, frames, *commands):
    while frames > 0:
        start = ctx.frames
        step = ctx.advance(min(16, frames), *commands)
        frames -= ctx.frames - start
        yield step
        commands = ()


class Wait(Scripted):
    name = "wait"
    description = "Stay still for the requested game frames."
    arguments = {"frames": "nonnegative integer"}
    schema = _schema(arguments, frames="integer")

    def __init__(self, frames):
        if type(frames) is not int or frames < 0:
            raise ValueError("frames must be a nonnegative integer")
        super().__init__(frames=frames)

    def script(self, ctx, frames):
        yield from _wait(ctx, frames)
        return _ok()


class Dialogue(Skill):
    name = "dialogue"
    description = "Advance the current dialogue, item message or movie until control returns."
    charge_movie_time = True
    arguments = {"skip": "Hold the skip buttons (X, then +) during movies only, default false."}
    schema = _schema(arguments, skip=["boolean", "null"])

    def __init__(self, skip=False):
        if type(skip) is not bool:
            raise ValueError("skip must be a boolean")
        super().__init__(skip=skip)
        self.skip_movies = skip

    def tick(self, ctx):
        # The runner handles the scene before calling tick.
        return _ok() if ctx.events else _fail("nothing to advance")

    def finish(self, ctx, status):
        running = bool(ctx.link.scene_name)
        if running and status.reason in ("budget", "scene still running"):
            status.reason = "still running"
        ctx.info.update(events=ctx.events, scene_seconds=ctx.scene_frames / ctx.game.config.step + ctx.movie_real_seconds,
                        scene_still_running=running, movie_skipped=ctx.movie_skipped)


def _turn(ctx, yaw, pitch="keep"):
    yield ctx.advance(4, f"look {yaw} {pitch}")
    while True:
        state = ctx.game.data("look status")["state"]
        if state != "running":
            return state in ("idle", "done")
        yield ctx.advance(4)


class LookAround(Scripted):
    name = "look_around"
    description = "Scan nearby actors by kind over four quarter turns and restore the original yaw."
    schema = _schema()
    on_view = None

    def script(self, ctx):
        yaw = ctx.game.camera()["yaw"]
        seen = {}
        for quarter in range(1, 5):
            angle = math.remainder(yaw + 90 * quarter, 360)
            if not (yield from _turn(ctx, angle)):
                return _fail("turn failed")
            if self.on_view:
                self.on_view(ctx.snapshot)
            for actor in ctx.game.nearby(60, 256)["actors"]:
                seen[actor["id"]] = actor
        by_kind = {}
        for actor in sorted(seen.values(), key=lambda a: a["dist"]):
            by_kind.setdefault(actor["kind"], []).append(actor)
        error = abs(math.remainder(ctx.game.camera()["yaw"] - yaw, 360))
        if error > 3:
            return _fail("yaw changed", yaw_error=error)
        return _ok(by_kind=by_kind, yaw_error=error)


def _actor(ctx, target):
    return next((a for a in ctx.snapshot.things if a.id == target), None)


def _point(ctx, target):
    if isinstance(target, str):
        return LANDMARKS.get(target)
    actor = _actor(ctx, target)
    if actor:
        return tuple(a + b for a, b in zip(ctx.link.position, actor.position))
    return None


def _lookahead(origin, path, stop_before=()):
    # Look ahead along straight segments only. Cutting a turn can cut across the cliff too.
    x, _, z = origin
    dx, dz = path[0][0] - x, path[0][2] - z
    chosen = path[0]
    for px, py, pz in path[1:3]:
        if (px, pz) in stop_before:
            break
        if (px - x) * dx + (pz - z) * dz < 0 or abs((px - x) * dz - (pz - z) * dx) > 0.1:
            break
        chosen = px, py, pz
    return chosen


def _beyond_drop(position, goal, edge):
    """Is the measured drop between the feet and the goal on this bearing?"""
    px, _, pz = position
    x, z = goal
    ex, _, ez = edge
    dx, dz = ex - px, ez - pz
    return ((x - ex) * dx + (z - ez) * dz > 0
            and abs((x - px) * dz - (z - pz) * dx) <= 0.5 * math.hypot(dx, dz))


def _climb_back(ctx, footing):
    # A warm sample on the wall is not the floor. Check both the last
    # foothold and a downward ray before letting go over a possible drop.
    y = ctx.link.position[1]
    if footing and y < footing[1]:
        return "release b", "stick l 0 1 4"  # Climbing back up after a slide.
    if not footing or y - footing[1] <= MAX_DROP:
        floor = ctx.game.ground(1, up=0.5, down=MAX_DROP).heights[0][0]
        if floor is not None and y - floor <= MAX_DROP:
            return (CLIMB_LET_GO,)
    return "release b", "stick l 0 -1 4"


def _leave_object(ctx, route, direction):
    """Undo an unexpected grab before any wall-relative upward input."""
    feet = ctx.link.position[::2]
    repeat = route.walking.grab(feet, direction)
    route.via = None
    if route.trace:
        route.trace(dict(frame=ctx.frames, position=ctx.link.position, goal=route.goal,
                         destination=route.hazards.destination, outcome="unexpected climb", repeat=repeat))
    yield ctx.advance(3, "stick l 0 0", CLIMB_LET_GO, retreat=True)
    while ctx.link.mode in ("air", "climb"):
        command = CLIMB_LET_GO if ctx.link.mode == "climb" else "release b"
        yield ctx.advance(3, "stick l 0 0", command, retreat=True)
    if ctx.link.mode == "ground":
        x, y, z = ctx.link.position
        dx, dz = direction
        probes = [((x - d * dx, y + 0.6, z - d * dz), (x - d * dx, y - 1, z - d * dz))
                  for d in (0.5, 1, 1.5)]
        if None not in ctx.game.rays(probes):
            walk.steer_toward(ctx.game, x - dx, z - dz, frames=6, strength=0.75)
            yield ctx.advance(6, "release b", retreat=True)


def _navigate(ctx, x, z, y, arrival, *, npc=False, avoid_enemies=False, height_tolerance=6, remember=False):
    ctx.target = (x, y if y is not None else ctx.link.position[1], z)

    def trace(record):
        # The route clock excludes rests and interactions. Keep the action
        # clock alongside it for comparison with individual walking steps.
        ctx.skill.last_trace = ctx.frames
        ctx.skill.trace(dict(record, action_frame=ctx.frames, slowed_frames=ctx.slowed_frames,
                             life=ctx.link.life, mode=ctx.link.mode, cold_damage=ctx.info.get("cold_damage", 0)))

    route = Route(ctx.game, x, z, arrival=arrival, goal_y=y, avoid_enemies=avoid_enemies,
                  trace=trace if ctx.skill.trace else None, measure_turns=True)
    climber = Journey.resume(route, ctx.skill.args["target"], ctx.link.position) if remember else Climber(route)
    if remember:
        ctx.skill.route = route
        exposure = route.hazards.air.exposure
        exposure.observe(ctx.snapshot)
        ctx.info["cold_damage"] = exposure.damage
    unrecorded = remember and ctx.link.mode == "climb" and climber.target is None
    if unrecorded:
        climber.seek_rest(ctx)
    hazards = route.hazards
    watch = route.watch
    walking_since = None
    air = hazards.air
    path = []
    planned = check = ctx.frames - ctx.interaction_frames
    rested = 0
    anchor = ctx.link.position
    stalls = 0
    jump = False
    contact = climb_since = None
    airborne_contact = None
    backing_down = False
    falling = False
    air_since = air_y = None
    planned_top = None
    blocker = None
    blocked_steps = set()
    last_brake = None
    settle_since = None
    backoff = []
    backoff_until = None

    def retreat_once():
        nonlocal backoff_until
        if (not remember or backoff_until is not None or not ctx.remaining or mode != "ground"
                or hazards.active or watch.guards or climber.wall):
            return False
        backoff.extend(route.backoff(ctx.link.position))
        if not backoff:
            return False
        backoff_until = frame + 120
        route.via = None
        path.clear()
        blocked_steps.clear()
        if route.trace:
            route.trace(dict(frame=frame, position=ctx.link.position, goal=route.goal,
                             outcome="back off and replan", trail=backoff.copy()))
        return True

    def blocked(reason):
        if route.water.blocking:
            memory = route.water.memory
            return _fail("no route", why="water", water=memory.edge, nearest_dry=memory.nearest_dry)
        if blocker and reason == "no route":
            return _fail(reason, why="object blocking the path", object=blocker)
        if air.failed or (not air.can_enter and route.fine and air.blocked(route.fine)):
            reason = "hazard"
            why = "too cold to continue"
        elif hazards.ice:
            why = "freezing water on the route"
        elif hazards.active:
            why = "cold on the route"
        elif route.swims:
            why = "water on the route"
        elif watch.guards:
            why = watch.reason()
            reason = "no route"
        elif hazards.nearby_enemy:
            why = "enemy nearby"
        elif last_brake and _beyond_drop(ctx.link.position, route.goal, last_brake):
            why = "unsafe drop ahead"
        else:
            why = "no way found from here" if reason == "no route" else "unable to move"
        return _fail(reason, why=why)

    while True:
        px, py, pz = ctx.link.position
        distance = math.hypot(px - x, pz - z)
        ctx.info["distance"] = distance
        mode, stamina = ctx.link.mode, ctx.link.stamina
        # The game can keep reporting air after a teleport onto solid rock.
        # Keep the raw observation in the trace. Only navigation treats a
        # stationary height for 20 consecutive game frames as ground contact.
        if mode == "air":
            if air_since is None or abs(py - air_y) > 0.001:
                air_since, air_y = ctx.frames, py
            elif ctx.frames - air_since >= 20:
                mode = "ground"
        else:
            air_since = None
        if stamina is not None:
            route.max_stamina = max(route.max_stamina, stamina)
        if remember and mode == "climb" and ctx.pitch_deadline is None:
            ctx.pitch_deadline = ctx.budget + PITCH_OVERRUN
        if mode == "ground":
            unrecorded = False
            # Short terrain climbs don't have a Climber pitch, but the
            # switch back to camera-relative steering is the same.
            grab = airborne_contact or (contact if climb_since is not None else None)
            if remember and grab and not climber.wall and py > grab[0][1]:
                settle_since = ctx.link.game_frame
                climb_since = None
            # A mantle also goes through air. Only the landing tells us
            # whether this contact belongs in the failed wall map.
            if airborne_contact is not None:
                if py < airborne_contact[0][1] - 0.5:
                    route.block_wall(*airborne_contact)
                    if route.trace:
                        route.trace(dict(frame=ctx.frames, position=ctx.link.position, goal=route.goal,
                                         outcome="fell", last_standing=route.shore))
                airborne_contact = None
            if ctx.remaining and not climber.attached and not climber.center:
                ctx.pitch_deadline = None
        frame = ctx.frames - ctx.interaction_frames - rested
        # Charge the actual length of the preceding ground stride, including
        # one clipped by an action budget. Holds on rock and waits cost none.
        ground_frames = frame - walking_since if walking_since is not None else 0
        walking_since = None
        changed = route.observe(ctx.snapshot, path, interaction_frames=ctx.interaction_frames,
                                interrupted_at=ctx.interrupted_at)
        if remember and route.walking.footing(ctx.link.position, "pitch" if climber.wall else mode,
                                             ctx.link.game_frame, route.goal, path,
                                             route.beyond if route.via else ()):
            route.via = None
            changed = True
        if changed:
            path.clear()
            anchor, check = ctx.link.position, frame
            stalls = 0
            jump = False
        if watch.guards:
            ctx.info["guardian_sight_frames"] = max(watch.maximum, ctx.info.get("guardian_sight_frames", 0))
            if watch.target_seen:
                ctx.info["why"] = "target is in Guardian sight"
        if mode == "ground" and climber.wall and (climber.attached or climber.center or climber.settle_since is not None):
            step = climber.land(ctx)
            if step is not None:
                yield step
                continue
        if watch.line or (watch.visible and watch.cover is not None and mode == "ground"):
            path.clear()
            route.via = None
            stalls, jump = 0, False
            anchor, check = ctx.link.position, frame
            status = watch.tick(ctx)
            if status is not None:
                if status.done:
                    return status
                yield status
                continue
        if watch.memory.recovering and mode == "ground":
            path.clear()
            route.via = None
            anchor, check = ctx.link.position, frame
            status = watch.recover(ctx, arrival)
            if status is not None:
                if status.done:
                    return status
                yield status
                continue
            if watch.line:
                continue
        if remember:
            progress = ctx.game.journey.progress
            idle = progress.update(distance, ground_frames, ctx.link.position, mode,
                                   watch.advanced, climber, air)
            if (idle and mode == "ground" and not watch.visible
                    and not air.entry and air.wait_until is None and not air.failed):
                return _fail("no route", why="no progress", best_distance=progress.best)
        close = mode == "ground" and distance <= arrival and not watch.visible
        arrived = close and (y is None or abs(y - py) <= height_tolerance)
        if air.dash and not arrived and (not ctx.remaining or ctx.link.game_frame >= air.stop_at):
            air.turn_back()
        if air.failed:
            return blocked("hazard")
        if air.returning:
            if air.exposure.exit_blocked(ctx.link):
                return _fail("hazard", why="too cold to continue", cold_exit_blocked=True)
            climb_since = None
            climber.wall = None
            if mode == "climb":
                commands = _climb_back(ctx, air.footing)
            else:
                # Keep steering while sliding, including the first frame of control.
                target = route.swim(ctx.link.position) if mode == "swim" else air.backtrack((px, pz))
                walk.steer_toward(ctx.game, *target, frames=4)
                commands = ("press b 4",) if mode == "ground" else ("release b",)
            yield ctx.advance(4, *commands, retreat=True)
            continue
        if air.wait_until is not None and not watch.visible:
            if (air.reserve_stop and not ctx.remaining and mode == "ground"
                    and not ctx.link.cold and ctx.link.temperature is not None):
                return _fail("hazard", why="too cold to continue")
            n = min(16, air.wait_until - ctx.link.game_frame)
            yield ctx.advance(n, "stick l 0 0", "release b", retreat=ctx.link.cold or ctx.link.temperature is None)
            continue
        if mode == "ground" and hazards.unsafe_goal():
            if air.turn_back():
                continue
            return blocked("hazard")
        if mode == "swim":
            climber.wall = None
        if mode == "climb" and ctx.pitch_deadline is not None and ctx.pitch_deadline - ctx.frames <= 16:
            # A full 24.3-unit pitch takes 675 frames. If the game still
            # hasn't released the grip, only step off above verified ground.
            floor = ctx.game.ground(1, up=0.5, down=MAX_DROP).heights[0][0]
            if floor is not None and 0 <= py - floor <= MAX_DROP:
                yield ctx.advance(4, CLIMB_LET_GO)
                continue
        if climber.wall and not watch.visible:
            path.clear()
            anchor, check = ctx.link.position, frame
            stalls, jump = 0, False
            status = climber.tick(ctx, mode, frame)
            if status is not None:
                if mode == "climb" and not climber.wall:
                    unrecorded = True
                yield status
                continue
        if mode == "ground" and ctx.pitch_deadline is not None and not ctx.remaining:
            # Finish the pitch and record the new footing, never start another.
            return _fail("budget")
        if backing_down and mode == "ground":
            if not remember:
                return blocked("stuck")
            # A repeated stall rules out this part of the face. Start a
            # fresh plan from the footing reached by climbing back down.
            backing_down = False
            path.clear()
            anchor, check = ctx.link.position, frame
        if mode == "air":
            # Short hops and slides also set air. Keep steering on those, but
            # once a fall starts, wait for contact even when the floor reappears.
            grid = ctx.snapshot.ground
            floor = grid.heights[grid.n // 2][grid.n // 2] if grid else None
            falling |= ctx.frames == 0 or climb_since is not None or floor is None or floor < -MAX_DROP
            if climb_since is not None:
                if airborne_contact is None:
                    airborne_contact = contact
                climb_since = None
            if falling:
                path.clear()
                anchor, check = ctx.link.position, frame
                jump = False
                yield ctx.advance(4, "stick l 0 0", "release b")
                continue
        else:
            falling = False
        if mode != "climb":
            climb_since = None
        if mode in ("climb", "swim"):
            if (mode == "climb" and remember and not unrecorded and climb_since is None
                    and route.shore and py - route.shore[1] <= MAX_DROP
                    and route.walking.gripping_object(ctx.game, ctx.link)):
                yield from _leave_object(ctx, route, ctx.link.facing_b)
                path.clear()
                anchor, check = ctx.link.position, ctx.frames - ctx.interaction_frames - rested
                stalls, jump = 0, False
                continue
            if mode == "climb":
                # Without a recorded approach or any visible landing, follow
                # the rock down until we find footing.
                route.via = None
                if climb_since is None:
                    contact = ctx.link.position, ctx.link.facing_b or (x - px, z - pz)
                if climb_since is None or (climb_height - py if unrecorded else py - climb_height) >= 1:
                    climb_since, climb_height = frame, py
                stalled = frame - climb_since >= 120
                if stalled and not backing_down:
                    backing_down = route.stalled_climb(frame, ctx.link, contact)
                    if route.trace:
                        route.trace(dict(frame=ctx.frames, position=ctx.link.position, goal=route.goal,
                                         outcome="climb stalled", frames=frame - climb_since,
                                         action="climb down" if backing_down else "let go"))
                if backing_down:
                    yield ctx.advance(8, "stick l 0 -1 8")
                elif stalled:
                    climb_since = None
                    yield ctx.advance(8, CLIMB_LET_GO)
                else:
                    # Once over the lip, stick up becomes camera-relative again.
                    # A long hold can walk straight out of a narrow shadow.
                    n = 1 if watch.guards and planned_top is not None and planned_top - py < 0.4 else 8
                    yield ctx.advance(n, f"stick l 0 {-1 if unrecorded else 1} {n}")
            else:
                walk.steer_toward(ctx.game, *route.swim(ctx.link.position), frames=8)
                yield ctx.advance(8)
            path.clear()
            stalls = 0
            jump = False
            anchor, check = ctx.link.position, ctx.frames - ctx.interaction_frames - rested
            continue
        if arrived and not (remember and ctx.skill.trunk_target):
            return _ok()
        if mode == "ground":
            route.shore = ctx.link.position
            if npc and distance <= 3 and not air.entry and not watch.visible:
                # Sliding along a character's collision boundary can look like progress.
                walk.steer_toward(ctx.game, x, z, frames=4, strength=0.5)
                yield ctx.advance(4)
                cx, _, cz = ctx.link.position
                if math.hypot(cx - x, cz - z) >= distance - 0.1:
                    return blocked("no route")
                continue

        if settle_since is not None and mode == "ground":
            step = ctx.wait_for_stop(settle_since)
            if step:
                yield step
                continue
            settle_since = None
            route.via = None
            path.clear()

        if backoff:
            while backoff and math.dist((px, pz), backoff[0][::2]) <= 0.5:
                backoff.pop(0)
            if (backoff and mode == "ground" and frame < backoff_until and not watch.guards
                    and not air.entry and not hazards.freezing):
                walk.steer_toward(ctx.game, *backoff[0][::2], frames=4, strength=0.65)
                walking_since = frame
                since = ctx.link.game_frame
                step = ctx.advance(4, "release b", replan=True)
                if step.info.get("brake"):
                    settle_since = since
                    last_brake = step.info["edge"]
                    backoff.clear()
                yield step
                continue
            backoff.clear()
            anchor, check = ctx.link.position, frame
            route.via = None
            path.clear()

        if frame - check >= 30:
            # Small ground gains count here too. Otherwise the local check
            # can block every exit while Link is still inching forward.
            if math.hypot(px - anchor[0], pz - anchor[2]) < 0.5 and (not remember or progress.idle >= 30):
                stalls += 1
                if stalls >= 5:
                    if air.turn_back():
                        continue
                    if hazards.active and mode == "ground":
                        return blocked("hazard")
                    if not remember:
                        return blocked("stuck")
                    if hazards.nearby_enemy:
                        return blocked("no route")
                if stalls == 1:
                    jump = True
                elif path:
                    if watch.guards:
                        watch.block(path[0][::2])
                    route.stalled(frame, path[0])
                path.clear()
            else:
                stalls = 0
            anchor, check = ctx.link.position, frame

        while path:
            tolerance = 0.1 if watch.target_seen and len(path) == 1 else 0.9
            if route.near_edge(ctx.link.position, path) or route.water.intercept:
                tolerance = min(tolerance, 0.15 if route.water.intercept else 0.25)
            if math.hypot(path[0][0] - px, path[0][2] - pz) >= tolerance:
                break
            path.pop(0)
        wrong_level = close and not arrived and hazards.destination == route.goal and not air.entry
        # A moving 2.5-unit lattice can lose a one-cell causeway at
        # the next hold. Keep a checked dry path to the goal while it
        # remains clear. The stride guard still probes on every step.
        dry_path = (path and route.water.intercept and not route.via and not hazards.active and not watch.guards
                    and not hazards.nearby_enemy and math.dist(path[-1][::2], route.goal) <= arrival)
        replan = not path or (not dry_path and frame - planned >= 30) or (route.via and frame >= route.scan_at)
        if wrong_level and not any(abs(y - h) < abs(y - py) for _, h, _ in path):
            replan = True
        if replan:
            enemies = [(px + t.position[0], pz + t.position[2]) for t in ctx.snapshot.things
                       if t.ordinary_enemy and t.life != 0]
            path = route.path(ctx.link.position, frame, enemies=enemies)
            planned = frame
            if watch.guards and watch.memory.failure and mode == "ground":
                return _fail("no route", why=watch.reason())
            if (remember and mode == "ground" and not air.entry and not watch.visible
                    and hazards.destination == route.goal):
                crossing = yield from bridges.select(ctx, route, path, ctx.skill.trunk_target)
                if isinstance(crossing, Status):
                    return crossing
                if crossing:
                    # Walk to the run-up with the ordinary ground planner.
                    # Only the outer journey can select a bridge.
                    destination = ctx.target
                    sx, sz = crossing.stage
                    stage = yield from _navigate(ctx, sx, sz, crossing.bank, 0.3,
                                                 height_tolerance=1.5, avoid_enemies=avoid_enemies)
                    ctx.target = destination
                    if not stage.success:
                        return stage
                    ctx.skill.crossing = crossing
                    result = yield from crossing.cross(ctx)
                    if result:
                        return result
                    ctx.skill.crossing = None
                    if ctx.skill.trunk_target:
                        ctx.target = crossing.end
                        return _ok()
                    if not ctx.remaining:
                        cx, cy, cz = ctx.link.position
                        if math.hypot(x - cx, z - cz) <= arrival and (y is None or abs(y - cy) <= height_tolerance):
                            return _ok()
                        return _fail("budget", rest=ctx.link.position)
                    path.clear()
                    route.via = None
                    anchor, check = ctx.link.position, ctx.frames - ctx.interaction_frames - rested
                    stalls, jump = 0, False
                    continue
        if watch.guards and mode == "ground":
            if watch.needs_run(ctx.link.position, path):
                if not ctx.remaining and not watch.visible:
                    return _fail("budget")
                if not watch.visible and watch.memory.hidden < BREAK_FRAMES:
                    if not watch.sheltered(ctx.link.position):
                        watch.regroup(ctx)
                        continue
                    n = min(8, BREAK_FRAMES - watch.memory.hidden)
                    yield ctx.advance(n, "stick l 0 0", "release b")
                    continue
                if watch.start(ctx, path):
                    continue
                if watch.refill:
                    if not watch.sheltered(ctx.link.position):
                        watch.regroup(ctx)
                        continue
                    yield ctx.advance(8, "stick l 0 0", "release b")
                    continue
                if path and not watch.visible and path[0][::2] in watch.memory.failed:
                    # The live check ruled out this entry. Try another one from cover.
                    path.clear()
                    route.via = None
                    continue
                return _fail("no route", why=watch.reason())
            if not path:
                return blocked("no route")
        if not path and route.water.blocking and mode == "ground":
            return blocked("no route")
        approach, rise = climb_ahead(ctx.link.position, path)
        if (replan and mode == "ground" and not watch.guards and not air.entry and hazards.destination == route.goal
                and not (wrong_level and y < py)
                and climber.consider(ctx, y, path, approach, rise)):
            continue
        # The planner can return a final fractional cell on this floor even
        # when the target is on the other side of a roof. A climb or a path
        # that changes level can still make progress inside the arrival radius.
        if wrong_level and not any(abs(y - h) < abs(y - py) for _, h, _ in path):
            return blocked("no route")
        if path:
            # Stop ordinary steering at the last hidden waypoint. Otherwise
            # a long stride can enter sight before the run has been armed.
            ax, ay, az = _lookahead(ctx.link.position, path, watch.exposed_points)
            length = math.hypot(ax - px, az - pz)
        if not path or length < 0.001:
            if mode == "air":
                falling = True
                yield ctx.advance(4, "stick l 0 0", "release b")
                continue
            if air.turn_back():
                continue
            if retreat_once():
                continue
            return blocked("hazard" if hazards.active and mode == "ground" else "no route")
        if mode == "ground" and approach <= 4 and rise > MIN_RISE and enemy_nearby(ctx):
            return _fail("no route", why="enemy nearby")
        if (mode == "ground" and not watch.visible and approach <= 4
                and stamina is not None and stamina < route.max_stamina
                and not air.entry and not (hazards.hurry and rise <= 4)):
            # Only the ground regenerates stamina. Exclude deliberate waits from stall detection.
            rested += 8
            yield ctx.advance(8, "stick l 0 0", "release b")
            continue

        if remember and mode == "ground":
            blocker = route.walking.check(ctx.game, ctx.link.position, (ax, az), ignored=route.ignored_objects)
            if blocker:
                first = path[0][::2]
                if route.trace:
                    route.trace(dict(frame=ctx.frames, position=ctx.link.position, goal=route.goal,
                                     outcome="object detour", aim=(ax, az), object=blocker))
                # Test the measured disc against each edge of the ordinary
                # path first. Blocking a whole cell here also forbids both
                # diagonals beside it, even when they clear a thin object.
                if first in blocked_steps:
                    if retreat_once():
                        continue
                    return blocked("no route")
                blocked_steps.add(first)
                path.clear()
                continue
            blocked_steps.clear()
            planned_top = ay if approach <= 4 or ay - py > 0.25 * length else None
            ctx.skill.short_top = py + rise if approach <= 4 and rise else planned_top

        # Short strides near a turn and when fine positioning for a pickup.
        n = air.stride(ctx.link.game_frame, 8 if min(distance, length) > 4 else 4)
        if watch.guards:
            # Observe the grip before another camera-relative input can be
            # interpreted as sideways/down on a short wall.
            n = min(n, 1 if rise and approach <= 2 else 2 if length < 2 else 4)
        strength = min(1.0, max(0.45, min(distance, length) / 2.5))
        if watch.guards:
            strength = min(strength, approach_strength(length, n))
        if air.entry:
            # Keep running through turns. Shorten only the final push.
            n = min(n, max(1, math.ceil(distance / air.speed)))
            strength = min(1.0, max(0.45, distance / (n * air.speed)))
        narrow = route.near_edge(ctx.link.position, path) or route.water.near(ctx.link.position)
        if last_brake:
            # A turn or residual velocity can trigger a brake even when
            # the new aim leads away. Walk the first step out of danger.
            ex, _, ez = last_brake
            if (ax - px) * (ex - px) + (az - pz) * (ez - pz) <= math.hypot(ex - px, ez - pz) ** 2:
                narrow = True
        if narrow:
            n = min(n, 2)
            strength = min(strength, 0.4)
            jump = False
        walk.steer_toward(ctx.game, ax, az, frames=n, strength=strength)
        commands = ["release b"] if narrow else []
        if not narrow and mode == "ground" and (jump or (not watch.guards and ay - py > WALK_GRADE * length)):
            commands.append("press x 3")
            jump = False
        if not narrow and mode == "ground" and stamina is not None and not watch.guards:
            flat = distance > 7 and abs(ay - py) < 0.15 * length and approach > 15
            danger = avoid_enemies and stamina > 200 and hazards.nearby_enemy and approach > 4
            sprint = (hazards.hurry and stamina > 0) or (flat and stamina > route.max_stamina / 3)
            if danger or (not commands and sprint):
                commands.append(f"press b {n}")
        if mode == "ground":
            walking_since = frame
        origin = ctx.link.position
        since = ctx.link.game_frame
        step = ctx.advance(n, *commands, replan=True, narrow=narrow)
        if step.info.get("brake"):
            ex, ey, ez = step.info["edge"]
            edge = round(ex * 4) / 4, ey, round(ez * 4) / 4
            if not step.info.get("water"):
                route.walking.edges[edge] = step.info["drop"]
                if route.trace:
                    route.trace(dict(position=origin, frame=frame, goal=route.goal, outcome="remembered edge",
                                     aim=(ax, az), edge=edge, drop=step.info["drop"]))
            # Stop early only for a repeated plan straight across the
            # drop to a goal beyond it. Other headings get fresh scans.
            if last_brake == edge and _beyond_drop(origin, route.goal, edge) and not retreat_once():
                return _fail("no route", **step.info)
            last_brake = edge
            settle_since = since
            path.clear()
            jump = False
        else:
            last_brake = None
        yield step


class GoTo(Scripted):
    name = "go_to"
    description = "Travel to a position, actor or landmark, or cross a fallen trunk by id."
    arguments = {"x": "world x", "z": "world z", "y": "optional height",
                 "arrival": "horizontal and vertical tolerance, default 3",
                 "target": "actor id or landmark instead of x,z",
                 "avoid_enemies": "detour around enemies and sprint when close, default true"}
    schema = _schema(arguments, x=["number", "null"], z=["number", "null"], y=["number", "null"],
                     arrival=["number", "null"], target=["integer", "string", "null"],
                     avoid_enemies=["boolean", "null"])

    def __init__(self, x=None, z=None, y=None, arrival=3.0, *, target=None, avoid_enemies=True):
        if arrival <= 0 or not math.isfinite(arrival):
            raise ValueError("arrival must be positive")
        if target is None and (x is None or z is None):
            raise ValueError("Expected x and z or a target")
        super().__init__(x=x, z=z, y=y, arrival=arrival, target=target, avoid_enemies=avoid_enemies)

    def start(self, ctx):
        self.route = self.short_top = self.escape_up = None
        self.hurt = False
        self.last_trace = ctx.frames
        _record_life(ctx)
        super().start(ctx)

    def after_step(self, ctx, previous):
        # This also runs in nested walks, while mounting a trunk, and
        # during cutscenes where the walking generator is suspended.
        if ctx.target is None or not self.route:
            return
        route = self.route
        link = ctx.link
        air = route.hazards.air
        lost = _record_life(ctx)
        cold = air.exposure.observe(ctx.snapshot, previous, lost)
        ctx.info["cold_damage"] = air.exposure.damage
        if lost > cold and not self.hurt:
            self.hurt = True
            self.recover_until = ctx.frames + PITCH_OVERRUN
        if not self.trace or (not lost and ctx.frames - self.last_trace < 60):
            return
        self.last_trace = ctx.frames
        climber = ctx.game.journey.climber
        if link.event or link.movie or link.loading:
            phase = "event"
        elif self.crossing:
            phase = "trunk"
        elif route.watch.line:
            phase = "Guardian crossing"
        elif air.returning:
            phase = "cold retreat"
        elif climber.wall:
            phase = "pitch"
        elif link.mode == "ground" and not link.moving:
            phase = "standing"
        else:
            phase = link.mode
        self.trace(dict(frame=ctx.frames, action_frame=ctx.frames, game_frame=link.game_frame,
                        phase=phase, mode=link.mode, event=link.event, position=link.position,
                        goal=route.goal, destination=route.hazards.destination, stamina=link.stamina,
                        life=link.life, lost=lost, hurt=self.hurt, cold_hit=cold, cold_damage=air.exposure.damage,
                        cold_since=air.exposure.since, cold_retreat=air.returning, reserve_stop=air.reserve_stop,
                        cold_visits=air.visits, cold_marks=[vars(m) for m in air.marks],
                        temperature=link.temperature, enemies=_enemies(ctx)))

    def tick(self, ctx):
        if not self.hurt:
            return super().tick(ctx)
        link = ctx.link
        if link.mode == "ground" or ctx.frames >= self.recover_until:
            return _fail("no route", why="hurt")
        ctx.pitch_deadline = self.recover_until
        if link.mode == "climb":
            climber = ctx.game.journey.climber
            if climber.wall and climber.target:
                return climber.interrupted(ctx)
            foot = self.route.shore
            if self.escape_up is None:
                height = link.position[1]
                self.escape_up = (self.short_top is not None and foot is not None
                                  and self.short_top - height < height - foot[1])
            commands = ("stick l 0 1 4",) if self.escape_up else _climb_back(ctx, foot)
            return ctx.advance(4, *commands)
        if link.mode == "swim":
            walk.steer_toward(ctx.game, *self.route.swim(link.position), frames=4)
            return ctx.advance(4, "release b", retreat=True)
        return ctx.advance(4, "stick l 0 0", "release b")

    def script(self, ctx, x, z, y, arrival, target, avoid_enemies):
        self.crossing = self.trunk_target = None
        if target is not None:
            point = _point(ctx, target)
            if point is None:
                if ctx.game.journey and ctx.game.journey.target != target:
                    ctx.game.journey = None
                return _fail("no target")
            x, y, z = point
            actor = _actor(ctx, target)
            if actor and actor.kind == "trunk":
                self.trunk_target = bridges.observe(ctx.game, ctx.link, ctx.snapshot.things)[target]
        return (yield from _navigate(ctx, x, z, y, arrival, avoid_enemies=avoid_enemies,
                                     height_tolerance=arrival, remember=True))

    def finish(self, ctx, status):
        _record_life(ctx)
        ctx.info["brakes"] = ctx.brakes
        if getattr(self, "route", None):
            memory = self.route.water.memory
            self.route.water.observe(ctx.link)
            if "water" in ctx.info:
                memory.note(**ctx.info["water"])
            if memory.edge:
                ctx.info["water"] = memory.edge
                if "water" in status.info:
                    status.info["water"] = memory.edge
            if status.info.get("why") == "water" and memory.nearest_dry:
                status.info["nearest_dry"] = memory.nearest_dry
        if status.info.get("brake"):
            status.info["edge_distance"] = status.info.pop("distance")
        ctx.info.setdefault("cold_damage", 0)
        ctx.info.setdefault("guardian_sight_frames", 0)
        if getattr(self, "crossing", None):
            self.crossing.finish(ctx, status)
        if getattr(self, "hurt", False) and not ctx.link.dead:
            if ctx.info.get("outcome") == "fell":
                ctx.info["fall"] = status.info.get("why")
            status.success, status.reason = False, "no route"
            status.info.update(why="hurt", enemies=_enemies(ctx))
        journey = ctx.game.journey
        if journey and ctx.target is not None:
            if not status.success and journey.sight.failed_crossing:
                ctx.info["guardian_crossing"] = journey.sight.failed_crossing.copy()
            climber = journey.climber
            if climber.wall and ctx.link.dead:
                climber.observe_fall(ctx)
            if (status.reason == "budget" and ctx.link.mode == "ground"
                    and (climber.wall or ctx.pitch_deadline is not None)):
                ctx.info.update(rest=ctx.link.position, next_pitch=climber.pitch if climber.target else None)
            journey.pause(ctx.link.position)
        # A moving actor may have shifted during the last stride. If it left
        # the scan, use the last destination we actually navigated toward.
        target = self.args["target"]
        if target is None:
            x, y, z = (self.args[key] for key in "xyz")
        else:
            point = ctx.target if ctx.info.get("crossed") and self.trunk_target else _point(ctx, target) or ctx.target
            if point is None:
                ctx.info.update(distance=None, height=None)
                return
            x, y, z = point
        px, py, pz = ctx.link.position
        distance = math.hypot(x - px, z - pz)
        height = y - py if y is not None else None
        ctx.info.update(distance=distance, height=height)
        if "wall" in status.info:
            status.info["why"] = status.info["wall"]
        arrival = self.args["arrival"]
        if (status.reason == "no route" and "landing" not in status.info
                and status.info.get("why") not in ("enemy nearby", "hurt", "no progress", "water") and distance <= arrival
                and height is not None and abs(height) > arrival):
            direction = "above" if height > 0 else "below"
            why = f"target is {round(abs(height), 1):g} {direction}, no way found from here"
            if "wall" in status.info:
                why += " (" + status.info["wall"] + ")"
            status.info["why"] = why


class Interact(Scripted):
    name = "interact"
    description = "Approach an actor and press A to talk or pick it up."
    arguments = {"target": "nearby actor id or landmark name"}
    schema = _schema(arguments, target=["integer", "string"])

    def __init__(self, target):
        super().__init__(target=target)

    def script(self, ctx, target):
        point = _point(ctx, target)
        if not point:
            return _fail("no target")
        actor = _actor(ctx, target)
        x, y, z = point
        npc = actor is not None and actor.kind == "npc"
        reached = yield from _navigate(ctx, x, z, y, 2.0 if npc else 1.0, npc=npc)
        if reached.reason == "hazard":
            return reached
        if npc:
            # Collision can keep the last grid cell out of reach. Face the live actor.
            current = _actor(ctx, target)
            if current is None or current.distance > 3:
                return reached if not reached.success else _fail("out of reach")
            x, _, z = _point(ctx, target)
            walk.steer_toward(ctx.game, x, z, frames=4, strength=0.4)
            yield ctx.advance(4)
        elif not reached.success:
            return reached
        before = _quantity(ctx, actor.name) if actor else 0
        index = len(ctx.events)
        yield from _wait(ctx, 30, "press a 3")
        if len(ctx.events) > index or (actor and (not _actor(ctx, target) or _quantity(ctx, actor.name) > before)):
            return _ok()
        return _fail("no interaction")


def _quantity(ctx, name):
    return sum(item["value"] for item in ctx.pouch["items"] if item["name"] == name)


def _weapons(ctx):
    return [item for item in ctx.pouch["items"] if item["category"] == "weapons"]


def _hand(ctx):
    return next((item for item in _weapons(ctx) if item["equipped"]), None)


def _wheel(ctx, key, shifts):
    # The port's game_menu flag covers the pause screen, not the D-pad
    # selectors. Account for the held wheel explicitly, then resume play.
    yield ctx.advance(20, f"hold {key}", quick=True)
    for direction in shifts:
        yield ctx.advance(20, f"stick r {direction} 0 6", quick=True)
    yield from _wait(ctx, 20, f"release {key}")


def _equip(ctx, name):
    item = next((w for w in _weapons(ctx) if w["name"] == name), None)
    if item is None:
        return _fail("no weapon")
    hand = _hand(ctx)
    if hand and hand["name"] == name:
        # Confirm an automatic first equip on the next tick and record the decision.
        yield ctx.advance(1)
        hand = _hand(ctx)
        return _ok() if hand and hand["name"] == name else _fail("equip failed")
    delta = item["slot"] - (hand["slot"] if hand else 0)
    yield from _wheel(ctx, "right", [1 if delta > 0 else -1] * abs(delta))
    hand = _hand(ctx)
    return _ok() if hand and hand["name"] == name else _fail("equip failed")


class Equip(Scripted):
    name = "equip"
    description = "Select a carried melee weapon by its actor name."
    arguments = {"name": "weapon actor name"}
    schema = _schema(arguments, name="string")

    def __init__(self, name):
        super().__init__(name=name)

    def script(self, ctx, name):
        return (yield from _equip(ctx, name))


@dataclass
class _Swing:
    tree: tuple
    frame: int
    durability: int | None
    existing: tuple
    hit_from: tuple | None = None


class Attack(Scripted):
    name = "attack"
    description = "Approach a tree from the current side and swing the weapon in hand until the tree falls."
    arguments = {"target": "nearby tree id"}
    schema = _schema(arguments, target="integer")

    def __init__(self, target):
        super().__init__(target=target)

    def script(self, ctx, target):
        ctx.info["life_before"] = ctx.link.life
        tree = _actor(ctx, target)
        if not tree or tree.kind != "tree":
            return _fail("no target")
        ctx.info.update(fell=False, swings=0)
        weapon = _hand(ctx)
        if not weapon:
            return _fail("no weapon")
        ctx.info["weapon"] = weapon["name"]
        ctx.target = _point(ctx, target)
        x, _, z = ctx.target
        start_x, _, start_z = tree.position
        length = math.hypot(start_x, start_z)
        if not length:
            return _fail("no route")
        ux, uz = start_x / length, start_z / length
        swing = ctx.game.tree_swing
        if swing and (math.dist(swing.tree, ctx.target) > 0.75 or not 0 <= ctx.link.game_frame - swing.frame < 48):
            swing = None
        air_since = None
        walking = ctx.link.moving

        def parts(name, radius):
            # The scene creates fresh actor ids when a tree comes into range.
            for t in ctx.snapshot.things:
                if t.name == name:
                    pos = tuple(a + b for a, b in zip(ctx.link.position, t.position))
                    d = math.dist(pos, ctx.target)
                    if d <= radius:
                        yield d, t.id, pos

        def new_part(suffix, radius):
            matches = [(d, actor, pos) for d, actor, pos in parts(tree.name + suffix, radius)
                       if not any(name == suffix and math.dist(old, pos) < 0.25 for name, old in swing.existing)]
            if matches:
                _, actor, pos = min(matches)
                return dict(id=actor, position=pos)

        while True:
            elapsed = ctx.link.game_frame - swing.frame if swing else None
            hand = _hand(ctx)
            # A swing can move Link before it connects. Keep the position
            # at contact even if the replacement actors appear a tick later.
            if (swing and swing.hit_from is None and swing.durability is not None
                    and hand and hand.get("value") is not None and hand["value"] < swing.durability):
                swing.hit_from = ctx.link.position
            if not any(parts(tree.name, 0.75)):
                trunk = new_part("_Trunk", 4) if swing else None
                if trunk:
                    stump = new_part("_Stump", 1.5)
                    bridges.remember_cut(ctx.game, ctx.link.game_frame, trunk["position"], stump and stump["position"])
                    hx, _, hz = swing.hit_from or ctx.link.position
                    dx, dz = swing.tree[0] - hx, swing.tree[2] - hz
                    length = math.hypot(dx, dz)
                    direction = (dx / length, dz / length) if length else (ux, uz)
                    return _ok(fell=True, trunk=trunk, stump=stump, fell_toward=direction)
                if not swing or elapsed >= 48:
                    return _fail("no target")
                yield ctx.advance(4, "stick l 0 0")
                continue
            if ctx.link.mode == "climb":
                yield ctx.advance(4, "stick l 0 0", CLIMB_LET_GO)
                continue
            if ctx.link.mode == "air":
                if air_since is None:
                    air_since = ctx.frames
                if ctx.frames - air_since >= 48:
                    return _fail("no route")
                yield ctx.advance(4, "stick l 0 0", "release b")
                continue
            air_since = None
            if swing and elapsed < 40:
                yield ctx.advance(min(8, 40 - elapsed), "stick l 0 0")
                continue
            if not hand:
                return _fail("no weapon")
            px, py, pz = ctx.link.position
            dx, dz = x - px, z - pz
            distance = math.hypot(dx, dz)
            along = dx * ux + dz * uz
            side = dx * uz - dz * ux
            if ctx.link.mode != "ground" or along <= 0:
                return _fail("no route")
            if walking and distance <= 2.1:
                # Let the last walking step finish before deciding to turn or swing.
                walking = False
                yield ctx.advance(4, "stick l 0 0")
                continue
            facing = ctx.link.facing_b or ctx.link.facing
            aligned = facing and dx * facing[0] + dz * facing[1] >= 0.97 * distance
            if distance < 1.5 or distance > 2.1 or abs(side) > 0.15 or not aligned:
                # Aim at the original approach line. Even an overshoot
                # past the 1.7–2.1 band doesn't require turning away until 1.5.
                back = distance < 1.5
                if back:
                    stand = 2.0
                    n = min(12, max(1, math.ceil((stand - along) * ctx.game.config.step / 4.5)))
                    strength = 0.8
                elif distance > 2.1 or abs(side) > 0.15:
                    stand = min(1.9, along)
                    n = 4 if distance > 4 else 2 if distance > 2.7 else 1
                    strength = min(1, max(0.35, (distance - stand) * 0.8))
                else:
                    # Face the tree with a single nudge, especially if
                    # already slightly closer than the desired band.
                    stand, n = 0, 1
                    strength = 0.22 if distance < 1.7 else 0.35
                ax, az = x - stand * ux, z - stand * uz
                step = math.hypot(ax - px, az - pz)
                grid = ctx.snapshot.ground
                if grid:
                    for probe in ((1,) if back else (1, 2)):
                        floor = grid.height_at(grid.x + probe * (ax - px) / step,
                                               grid.z + probe * (az - pz) / step)
                        if floor is None or floor < -MAX_DROP:
                            return _fail("no route")
                walk.steer_toward(ctx.game, ax, az, frames=n, strength=strength)
                walking = True
                yield ctx.advance(n)
                continue
            if abs(ctx.target[1] - py) > 2:
                return _fail("no route")
            existing = tuple((suffix, pos) for suffix in ("_Trunk", "_Stump")
                             for _, _, pos in parts(tree.name + suffix, 4))
            cut = _Swing(ctx.target, ctx.link.game_frame, hand.get("value"), existing)
            step = ctx.advance(8, "stick l 0 0", "press y 3")
            swing = ctx.game.tree_swing = cut
            ctx.info["swings"] += 1
            yield step

    def finish(self, ctx, status):
        ctx.info["life_after"] = ctx.link.life
        if "weapon" in ctx.info:
            hand = _hand(ctx)
            if hand and hand["name"] == ctx.info["weapon"]:
                ctx.info["durability"] = hand.get("value")
            elif not any(w["name"] == ctx.info["weapon"] for w in _weapons(ctx)):
                ctx.info["durability"] = 0


class Fight(Scripted):
    name = "fight"
    description = "Fight one enemy, stopping at low life and reporting health before and after, loss and hits."
    arguments = {"target": "optional enemy id, defaults to the nearest live non-Guardian enemy",
                 "leave_at": "stop at or below this many quarter hearts, default 4"}
    schema = _schema(arguments, target=["integer", "null"], leave_at=["integer", "null"])

    def __init__(self, target=None, leave_at=4):
        if type(leave_at) is not int or leave_at < 0:
            raise ValueError("leave_at must be a nonnegative number of quarter hearts")
        super().__init__(target=target, leave_at=leave_at)

    health = staticmethod(_health)

    def tick(self, ctx):
        _record_life(ctx)
        if ctx.link.life is not None and ctx.link.life <= self.args["leave_at"]:
            live = [t for t in ctx.snapshot.things if t.kind == "enemy" and (t.life or 0) > 0]
            target = ctx.info.get("enemy", self.args["target"])
            if live and (target is not None or any(t.ordinary_enemy for t in live)):
                enemy = _actor(ctx, target)
                if enemy and enemy.kind == "enemy":
                    ctx.info["enemy_life"] = enemy.life
                return _fail("low life", enemies=_enemies(ctx))
        return super().tick(ctx)

    def finish(self, ctx, status):
        # A lethal blow or an interrupted action can end the runner
        # without another call to tick.
        _record_life(ctx)

    def script(self, ctx, target, leave_at):
        if target is None:
            target = next((t.id for t in ctx.snapshot.things if t.ordinary_enemy and (t.life or 0) > 0), None)
            if target is None:
                return _fail("no target")
        if not _weapons(ctx):
            return _fail("no weapon")
        if not _hand(ctx):
            result = yield from _equip(ctx, _weapons(ctx)[0]["name"])
            if not result.success:
                return result
        ctx.info.update(enemy=target, swings=0)
        last = None
        fast = False
        while True:
            enemy = _actor(ctx, target)
            if not enemy or enemy.kind != "enemy" or enemy.life is None:
                if last and not enemy:
                    # Evaluate the last world position, even if Link was moving
                    # during the swing. The body can disappear over a drop.
                    x, y, z = last["position"]
                    if fast or ctx.game.rays([((x, y + 0.4, z), (x, y - 0.6, z))])[0] is None:
                        return Status(True, True, "enemy gone", dict(last_seen=last, knocked_away=True))
                return _fail("enemy missing", last_seen=last)
            position = _point(ctx, target)
            frame = ctx.link.game_frame
            if last:
                fast = math.dist(position, last["position"]) > 0.3 * (frame - last["frame"])
            last = dict(position=position, life=enemy.life, frame=frame)
            ctx.info["enemy_life"] = enemy.life
            if enemy.life <= 0:
                return _ok()
            if not _hand(ctx):
                return _fail("no weapon")
            ctx.target = position
            x, _, z = ctx.target
            dx, _, dz = enemy.position
            if math.hypot(dx, dz) > 2.4:
                walk.steer_toward(ctx.game, x, z, frames=4)
                yield ctx.advance(4)
            else:
                walk.steer_toward(ctx.game, x, z, frames=8, strength=0.5)
                ctx.info["swings"] += 1
                yield ctx.advance(8, "press y 3")


def _inventory(ctx):
    """Wait for a confirmed pause before taking long menu steps."""
    for _ in range(4):
        started = ctx.frames
        yield ctx.advance(8, "press plus 4")
        while not ctx.link.menu and ctx.frames - started < MENU_FRAMES:
            yield ctx.advance(min(8, MENU_FRAMES - (ctx.frames - started)))
        if ctx.link.menu:
            left = MENU_FRAMES - (ctx.frames - started)
            if left:
                yield ctx.advance(left)
            return True
        yield from _wait(ctx, 300 - MENU_FRAMES)
    return False


def _item_inputs(items, item):
    # Empty categories disappear. Each right stick push moves one page
    # (up to twenty slots), including extra pages of the same category.
    pages = list(dict.fromkeys((i["category"], i["slot"] // 20) for i in items))
    page, slot = divmod(item["slot"], 20)
    for key in "llr":
        yield MENU_FRAMES, f"press {key} 4"
    for _ in range(max(len(POUCH_CATEGORIES), len(pages))):
        yield PUSH_FRAMES, "stick r -1 0 4"
    # Wake and home the cursor on the leftmost page, where moving left
    # cannot inadvertently turn back a page.
    for direction in ("0 1", "-1 0"):
        for _ in range(5):
            yield PUSH_FRAMES, f"stick l {direction} 4"
    for _ in range(pages.index((item["category"], page))):
        yield PUSH_FRAMES, "stick r 1 0 4"
    row, column = divmod(slot, 5)
    for _ in range(row):
        yield PUSH_FRAMES, "stick l 0 -1 4"
    for _ in range(column):
        yield PUSH_FRAMES, "stick l 1 0 4"
    for _ in range(3):
        yield MENU_FRAMES, "press a 4"


class Eat(Scripted):
    name = "eat"
    description = "Eat a carried item, preferring prepared food to edible raw materials."
    arguments = {"name": "optional edible actor name"}
    schema = _schema(arguments, name=["string", "null"])

    def __init__(self, name=None):
        super().__init__(name=name)

    def script(self, ctx, name):
        items = ctx.pouch["items"]
        choices = (i for i in items if edible(i) and (name is None or i["name"] == name))
        item = min(choices, key=lambda i: (i["category"] != "food", i["slot"]), default=None)
        if item is None:
            return _fail("no food")
        self.item, self.count = item["name"], _quantity(ctx, item["name"])
        ctx.info["life_before"] = ctx.link.life
        if not (yield from _inventory(ctx)):
            return _fail("menu unavailable")
        for frames, command in _item_inputs(items, item):
            if not ctx.link.menu:
                return _fail("menu unavailable")
            yield ctx.advance(frames, command)
        return _ok()  # The runner closes the menu before checking the resulting pouch.

    def finish(self, ctx, status):
        if "life_before" not in ctx.info:
            return
        ctx.info["life"] = ctx.info["life_after"] = ctx.link.life
        if not ctx.link.dead and _quantity(ctx, self.item) < self.count:
            ctx.info["item"] = self.item
        elif status.success:
            status.success, status.reason = False, "item unchanged"


RUNES = (
    ("Remote Bomb (round)", "IsGet_Obj_RemoteBomb"),
    ("Remote Bomb (cube)", "IsGet_Obj_RemoteBomb"),
    ("Magnesis", "IsGet_Obj_Magnetglove"),
    ("Stasis", "IsGet_Obj_StopTimer"),
    ("Cryonis", "IsGet_Obj_IceMaker"),
)


class UseRune(Scripted):
    name = "use_rune"
    description = "Select and activate an owned rune, optionally aim and press A."
    arguments = {"rune": [name for name, _ in RUNES], "target": "optional actor id or landmark name"}
    schema = _schema(arguments, rune="string", target=["integer", "string", "null"])

    def __init__(self, rune, target=None):
        super().__init__(rune=rune, target=target)

    def script(self, ctx, rune, target):
        flags = ctx.game.data("flag " + " ".join(dict.fromkeys(flag for _, flag in RUNES)))
        owned = [name.casefold() for name, flag in RUNES if flags.get(flag, {}).get("value")]
        choice = rune.casefold()
        if choice == "remote bomb":
            choice += " (round)"
        if choice not in owned:
            return _fail("no such rune")
        if target is not None and not _point(ctx, target):
            return _fail("no target")
        yield from _wheel(ctx, "up", [-1] * 7 + [1] * owned.index(choice))
        before = ctx.link.flags
        yield from _wait(ctx, 20, "press l 3")
        if ctx.link.flags == before:
            return _fail("rune did not activate")
        if target is None:
            return _ok()
        # Aim and A to confirm are not verified on the real game. Report only the attempt.
        ctx.target = _point(ctx, target)
        if ctx.target is None:
            return _fail("no target")
        camera = ctx.game.camera()
        dx, dy, dz = (v - camera[k] for v, k in zip(ctx.target, "xyz"))
        yaw = math.degrees(math.atan2(dx, dz))
        pitch = math.degrees(math.atan2(dy, math.hypot(dx, dz)))
        if not (yield from _turn(ctx, yaw, max(-89, min(89, pitch)))):
            return _fail("aim failed")
        yield from _wait(ctx, 12, "press a 3")
        return _ok(target_verified=False)


for cls in (Wait, Dialogue, LookAround, GoTo, Interact, Fight, Attack, Equip, Eat, UseRune):
    SKILLS[cls.name] = cls

"""Controller rules. Each yield advances exactly one bounded tick at a hold."""

import math

from .. import walk
from ..game import POUCH_CATEGORIES
from ..saves import MENU_FRAMES, PUSH_FRAMES
from ..state import LANDMARKS
from .base import SKILLS, Skill, Status
from .navigation import Route
from .planner import STAMINA_PER_UNIT, WALK_GRADE, climb_ahead


CLIMB_LET_GO = "press b 3"  # Checked on the real game: B drops Link off the wall.


def _ok(**info):
    return Status(True, True, "success", info)


def _fail(reason, **info):
    return Status(True, False, reason, info)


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
        n = min(16, frames)
        frames -= min(n, ctx.remaining)
        yield ctx.advance(n, *commands)
        commands = ()


class Wait(Scripted):
    name = "wait"
    description = "Stay still for the requested game frames."
    arguments = {"frames": "nonnegative integer"}

    def __init__(self, frames):
        if type(frames) is not int or frames < 0:
            raise ValueError("frames must be a nonnegative integer")
        super().__init__(frames=frames)

    def script(self, ctx, frames):
        yield from _wait(ctx, frames)
        return _ok()


class Dialogue(Skill):
    name = "dialogue"
    description = "Advance the current dialogue or item box until control returns."

    def tick(self, ctx):
        # The runner applies the same 3-in-12 rule before every skill tick.
        return _ok()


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

    def script(self, ctx):
        yaw = ctx.game.camera()["yaw"]
        seen = {}
        for quarter in range(1, 5):
            angle = math.remainder(yaw + 90 * quarter, 360)
            if not (yield from _turn(ctx, angle)):
                return _fail("turn failed")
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


def _lookahead(origin, path):
    # Look ahead along straight segments only. Cutting a turn can cut across the cliff too.
    x, _, z = origin
    dx, dz = path[0][0] - x, path[0][2] - z
    chosen = path[0]
    for px, py, pz in path[1:3]:
        if (px - x) * dx + (pz - z) * dz < 0 or abs((px - x) * dz - (pz - z) * dx) > 0.1:
            break
        chosen = px, py, pz
    return chosen


def _navigate(ctx, x, z, y, arrival, *, npc=False, avoid_enemies=False):
    ctx.target = (x, y if y is not None else ctx.link.position[1], z)
    route = Route(ctx.game, x, z, arrival=arrival, avoid_enemies=avoid_enemies, trace=ctx.skill.trace)
    hazards = route.hazards
    path = []
    planned = check = rested = 0
    anchor = ctx.link.position
    stalls = 0
    jump = False
    climb_since = None
    failed_climbs = []
    while True:
        px, py, pz = ctx.link.position
        distance = math.hypot(px - x, pz - z)
        ctx.info["distance"] = distance
        mode, stamina = ctx.link.mode, ctx.link.stamina
        if stamina is not None:
            route.max_stamina = max(route.max_stamina, stamina)
        frame = ctx.frames - ctx.interaction_frames - rested
        if route.observe(ctx.snapshot, path):
            path.clear()
            anchor, check = ctx.link.position, frame
            stalls = 0
            jump = False
        if mode != "swim" and hazards.unsafe_goal():
            return _fail("hazard")
        if mode != "climb":
            climb_since = None
        if mode in ("climb", "swim"):
            if mode == "climb":
                # Hanging still never restores stamina. Wall-relative up keeps climbing.
                route.via = None
                if climb_since is None or py >= climb_height + 1:
                    climb_since, climb_height = frame, py
                if frame - climb_since >= 120:
                    if any(math.dist((px, pz), point) <= 5 for point in failed_climbs):
                        return _fail("stuck")
                    failed_climbs.append((px, pz))
                    if ctx.link.facing_b:
                        dx, dz = ctx.link.facing_b
                        route.stalled(frame, (px + 2 * dx, py, pz + 2 * dz), duration=300)
                    climb_since = None
                    yield ctx.advance(8, CLIMB_LET_GO)
                else:
                    yield ctx.advance(8, "stick l 0 1 8")
            else:
                walk.steer_toward(ctx.game, *route.swim(ctx.link.position), frames=8)
                yield ctx.advance(8)
            path.clear()
            stalls = 0
            jump = False
            anchor, check = ctx.link.position, ctx.frames - ctx.interaction_frames - rested
            continue
        if distance <= arrival and (y is None or abs(y - py) <= 6):
            return _ok()
        if mode == "ground":
            route.shore = ctx.link.position
            if npc and distance <= 3:
                # Sliding along a character's collision boundary can look like progress.
                walk.steer_toward(ctx.game, x, z, frames=4, strength=0.5)
                yield ctx.advance(4)
                cx, _, cz = ctx.link.position
                if math.hypot(cx - x, cz - z) >= distance - 0.1:
                    return _fail("no route")
                continue

        if frame - check >= 30:
            if math.hypot(px - anchor[0], pz - anchor[2]) < 0.5:
                stalls += 1
                if stalls >= 5:
                    return _fail("hazard" if hazards.active else "stuck")
                if stalls == 1:
                    jump = True
                elif path:
                    route.stalled(frame, path[0])
                path.clear()
            else:
                stalls = 0
            anchor, check = ctx.link.position, frame

        while path and math.hypot(path[0][0] - px, path[0][2] - pz) < 0.9:
            path.pop(0)
        if not path or frame - planned >= 30 or (route.via and frame >= route.scan_at):
            enemies = [(px + t.position[0], pz + t.position[2]) for t in ctx.snapshot.things if t.kind == "enemy"]
            path = route.path(ctx.link.position, frame, enemies=enemies)
            planned = frame
            if not path:
                return _fail("hazard" if hazards.active else "no route")
        approach, rise = climb_ahead(ctx.link.position, path)
        required = min(route.max_stamina, 1.2 * STAMINA_PER_UNIT * rise)
        if (mode == "ground" and approach <= 4 and stamina is not None and stamina < required
                and not (hazards.hurry and rise <= 4)):
            # Only the ground regenerates stamina. Exclude deliberate waits from stall detection.
            rested += 8
            yield ctx.advance(8, "stick l 0 0", "release b")
            continue

        ax, ay, az = _lookahead(ctx.link.position, path)
        length = math.hypot(ax - px, az - pz)
        if length < 0.001:
            return _fail("hazard" if hazards.active else "no route")
        # Short strides near a turn and when fine positioning for a pickup.
        n = 8 if min(distance, length) > 4 else 4
        strength = min(1.0, max(0.45, min(distance, length) / 2.5))
        walk.steer_toward(ctx.game, ax, az, frames=n, strength=strength)
        commands = []
        if jump or (ay - py > WALK_GRADE * length and ctx.link.mode == "ground"):
            commands.append("press x 3")
            jump = False
        if mode == "ground" and stamina is not None:
            flat = distance > 7 and abs(ay - py) < 0.15 * length and approach > 15
            danger = avoid_enemies and stamina > 200 and any(
                t.kind == "enemy" and t.distance <= 30 for t in ctx.snapshot.things)
            sprint = (hazards.hurry and stamina > 0) or (flat and stamina > route.max_stamina / 3)
            if danger or (not commands and sprint):
                commands.append(f"press b {n}")
        yield ctx.advance(n, *commands)


class GoTo(Scripted):
    name = "go_to"
    description = "Walk or climb to a position, actor or landmark using local ground rays."
    arguments = {"x": "world x", "z": "world z", "y": "optional height",
                 "arrival": "horizontal tolerance, default 3", "target": "actor id or landmark instead of x,z",
                 "avoid_enemies": "detour around enemies and sprint when close, default true"}

    def __init__(self, x=None, z=None, y=None, arrival=3.0, *, target=None, avoid_enemies=True):
        if arrival <= 0 or not math.isfinite(arrival):
            raise ValueError("arrival must be positive")
        if target is None:
            if x is None or z is None:
                raise ValueError("Expected x and z or a target")
        elif x is not None or z is not None:
            raise ValueError("Choose coordinates or a target")
        super().__init__(x=x, z=z, y=y, arrival=arrival, target=target, avoid_enemies=avoid_enemies)

    def script(self, ctx, x, z, y, arrival, target, avoid_enemies):
        if target is not None:
            point = _point(ctx, target)
            if point is None:
                return _fail("no target")
            x, y, z = point
        return (yield from _navigate(ctx, x, z, y, arrival, avoid_enemies=avoid_enemies))


class Interact(Scripted):
    name = "interact"
    description = "Approach an actor and press A to talk or pick it up."
    arguments = {"target": "nearby actor id or landmark name"}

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
    yield from _wait(ctx, 20, f"hold {key}")
    for direction in shifts:
        yield from _wait(ctx, 20, f"stick r {direction} 0 6")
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

    def __init__(self, name):
        super().__init__(name=name)

    def script(self, ctx, name):
        return (yield from _equip(ctx, name))


class Fight(Scripted):
    name = "fight"
    description = "Close on one enemy and swing the equipped weapon until its life reaches zero."
    arguments = {"target": "optional enemy id, defaults to the nearest live enemy"}

    def __init__(self, target=None):
        super().__init__(target=target)

    def script(self, ctx, target):
        if not _weapons(ctx):
            return _fail("no weapon")
        if not _hand(ctx):
            result = yield from _equip(ctx, _weapons(ctx)[0]["name"])
            if not result.success:
                return result
        if target is None:
            target = next((t.id for t in ctx.snapshot.things if t.kind == "enemy" and (t.life or 0) > 0), None)
        ctx.info.update(enemy=target, swings=0)
        while True:
            enemy = _actor(ctx, target)
            if not enemy or enemy.kind != "enemy" or enemy.life is None:
                return _fail("enemy missing")
            ctx.info["enemy_life"] = enemy.life
            if enemy.life <= 0:
                return _ok()
            if not _hand(ctx):
                return _fail("no weapon")
            ctx.target = _point(ctx, target)
            x, _, z = ctx.target
            dx, _, dz = enemy.position
            if math.hypot(dx, dz) > 2.4:
                walk.steer_toward(ctx.game, x, z, frames=4)
                yield ctx.advance(4)
            else:
                walk.steer_toward(ctx.game, x, z, frames=8, strength=0.5)
                ctx.info["swings"] += 1
                yield ctx.advance(8, "press y 3")


class Eat(Scripted):
    name = "eat"
    description = "Eat the first item of a category, preferring an apple or prepared food."
    arguments = {"name": "optional edible actor name, first slot only"}

    def __init__(self, name=None):
        super().__init__(name=name)

    def script(self, ctx, name):
        items = ctx.pouch["items"]
        if name is None:
            name = next((i["name"] for i in items if i["slot"] == 0 and
                         (i["name"] == "Item_Fruit_A" or i["category"] == "food")), None)
        item = next((i for i in items if i["name"] == name and i["category"] in ("materials", "food")), None)
        if not item:
            return _fail("no food")
        if item["slot"] != 0:
            return _fail("first slot only")
        count, life = _quantity(ctx, name), ctx.link.life
        pages = [c for c in POUCH_CATEGORIES if any(i["category"] == c for i in items)]
        for _ in range(4):
            yield ctx.advance(MENU_FRAMES, "press plus 4", menu=True)
            if ctx.link.menu:
                break
            yield from _wait(ctx, 300 - MENU_FRAMES)
        else:
            return _fail("menu unavailable")
        for key in ("l", "l", "r"):
            yield ctx.advance(MENU_FRAMES, f"press {key} 4", menu=True)
        for direction in [-1] * 7 + [1] * pages.index(item["category"]):
            yield ctx.advance(PUSH_FRAMES, f"stick r {direction} 0 4", menu=True)
        for key in "aaabbb":
            yield ctx.advance(MENU_FRAMES, f"press {key} 4", menu=True)
        if ctx.link.menu:
            return _fail("menu still open")
        if _quantity(ctx, name) < count or (life is not None and ctx.link.life is not None and ctx.link.life > life):
            return _ok(item=name, life=ctx.link.life)
        return _fail("item unchanged")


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


for cls in (Wait, Dialogue, LookAround, GoTo, Interact, Fight, Equip, Eat, UseRune):
    SKILLS[cls.name] = cls

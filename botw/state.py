"""Decode held game observations, track plateau progress and identify transitions."""

import math
from dataclasses import dataclass, field

from .game import GameError, Ground, actor_kind
from .saves import DEATH_EVENT, LOAD_EVENTS, in_cave
from .vec_env import Observer


Point = tuple[float, float, float]
MODES = ("ground", "air", "climb", "swim", "glide")
# A fallback for a single reading. On the plateau the cold targets are
# -4 to -2, but the thermometer takes several strides to reach them.
COLD_BELOW = 5.0
CELL_SIZE = 20
START = (-1029.9, 251.8, 1806.0)
LANDMARKS = {
    "Cave start": START,
    "Great Plateau Tower": (-568.66, 246.44, 1697.44),
    "Owa Daim": (-925.03, 274.18, 2312.03),
    "Oman Au": (-666.04, 173.10, 1518.72),
    "Ja Baij": (-455.89, 180.03, 1990.18),
    "Keh Namut": (-1427.53, 337.59, 1988.37),
}


def cell(position, size=CELL_SIZE):
    """World-aligned x,z cells with the origin at a corner, including negative coordinates."""
    return math.floor(position[0] / size), math.floor(position[2] / size)


def _xyz(data):
    return data["x"], data["y"], data["z"]


def _unit(v):
    if v is None:
        return None
    length = math.hypot(*v)
    if not math.isfinite(length) or length < 1e-6:
        return None
    return tuple(x / length for x in v)


def _dead(life, event):
    return (life is not None and life <= 0) or event == DEATH_EVENT


def _mode(flags):
    # The raw pos.air field is unreliable. It can be 0 in a fall and stay 256 after Continue.
    if flags[1] & 0x80:
        return "glide"
    if flags[1] & 0x04:
        return "swim"
    # Hit reactions also clear bit 2 of byte 4. Only this exact word indicates climbing.
    if flags[4:8] == b"\x00\x02\x00\x00":
        return "climb"
    return "ground" if flags[5] & 0x02 else "air"


@dataclass(frozen=True)
class LinkState:
    position: Point
    game_frame: int
    hour: float | None = None
    life: int | None = None
    max_life: int | None = None
    stamina: float | None = None
    mode: str = "ground"
    moving: bool = False
    sprinting: bool = False
    facing: tuple[float, float] | None = None
    velocity: Point = (0, 0, 0)
    event: str = ""
    menu: bool = False
    movie: bool = False
    loading: bool = False
    flags: bytes = b""
    air: int | None = None
    dash: int | None = None
    facing_a: tuple[float, float] | None = None
    facing_b: tuple[float, float] | None = None
    temperature: float | None = None
    zone: int | None = None

    @property
    def cold(self):
        return self.temperature is not None and self.temperature < COLD_BELOW

    @property
    def dead(self):
        return _dead(self.life, self.event)

    @property
    def scene_name(self):
        # The port supplies the event name but only a flag for video.
        return self.event or ("movie" if self.movie else "")

    @classmethod
    def from_replies(cls, pos, state, previous=None, *, step=20):
        """Velocity is a world-space finite difference in units per simulated second."""
        position = _xyz(pos)
        frame = state["game_frame"]
        flags = bytes.fromhex(pos.get("flags", ""))
        if flags and len(flags) != 16:
            raise GameError("Expected 16 Link flag bytes")
        dash = pos.get("dash")
        event = state.get("event", "")
        life = state.get("life", pos.get("life"))
        dead = _dead(life, event)
        # Keep the default mode while dead.
        mode = _mode(flags) if not dead and flags else "ground"
        forward = _unit(pos.get("facing_b"))  # Third rotation column, verified while walking.
        loading = state.get("loading", False) or event in LOAD_EVENTS
        velocity = (0, 0, 0)
        if previous and frame > previous.game_frame and not (previous.loading or previous.dead or loading):
            rate = step / (frame - previous.game_frame)
            velocity = tuple((now - old) * rate for now, old in zip(position, previous.position))
        return cls(position, frame, state.get("hour"), life,
                   state.get("max_life", pos.get("max_life")), pos.get("stamina"),
                   mode=mode, moving=not dead and bool(flags and flags[5] & 4),
                   sprinting=not dead and bool(dash and dash & 2), facing=forward,
                   velocity=velocity, event=event, menu=state.get("game_menu", False),
                   movie=state.get("movie", False), loading=loading, flags=flags, air=pos.get("air"), dash=dash,
                   facing_a=_unit(pos.get("facing_a")), facing_b=forward,
                   temperature=state.get("temp"), zone=state.get("zone"))


@dataclass(frozen=True)
class Thing:
    kind: str
    name: str
    id: int
    position: Point  # world-axis displacement from Link
    distance: float
    life: int | None = None

    @property
    def guardian(self):
        return self.kind == "enemy" and self.name.startswith("Enemy_Guardian")

    @property
    def ordinary_enemy(self):
        return self.kind == "enemy" and not self.guardian


@dataclass(frozen=True)
class PlateauStep:
    name: str
    flag: str | None = None
    position_rule: str | None = None


# Verified on 1.9.0. A flag can still be unavailable while the game loads.
PLATEAU_STEPS = (
    PlateauStep("Left the cave", position_rule="cave"),
    PlateauStep("Sheikah Slate", "IsGet_Obj_DRStone_Get"),
    PlateauStep("Tower activated", "MapTower_07"),
    PlateauStep("Entered Oman Au", "Enter_Dungeon038"),
    PlateauStep("Magnesis", "IsGet_Obj_Magnetglove"),
    PlateauStep("Cleared Oman Au", "Clear_Dungeon038"),
    PlateauStep("Entered Ja Baij", "Enter_Dungeon041"),
    PlateauStep("Remote Bomb", "IsGet_Obj_RemoteBomb"),
    PlateauStep("Cleared Ja Baij", "Clear_Dungeon041"),
    PlateauStep("Entered Owa Daim", "Enter_Dungeon009"),
    PlateauStep("Stasis", "IsGet_Obj_StopTimer"),
    PlateauStep("Cleared Owa Daim", "Clear_Dungeon009"),
    PlateauStep("Entered Keh Namut", "Enter_Dungeon065"),
    PlateauStep("Cryonis", "IsGet_Obj_IceMaker"),
    PlateauStep("Cleared Keh Namut", "Clear_Dungeon065"),
    PlateauStep("Paraglider", "IsGet_PlayerStole2"),
    PlateauStep("Left the plateau", position_rule="plateau"),
)

# Approximate outer bounds in world x,z, to be refined from real journeys.
PLATEAU_BOUNDS = (-1600, -300, 1300, 2500)


def _position_steps(position):
    x, y, z = position
    west, east, north, south = PLATEAU_BOUNDS
    return {"cave": not in_cave(position),
            "plateau": not (west <= x <= east and north <= z <= south)}


@dataclass(frozen=True)
class StepValue:
    found: bool
    value: bool | int | None
    flag: str | None = None


@dataclass(frozen=True)
class Progress:
    steps: dict[str, StepValue]
    collectibles: dict

    def __getitem__(self, name):
        return self.steps[name]

    @classmethod
    def read(cls, game, previous=None, *, position=None):
        """Read live flags and counts at a hold. Pass previous to latch the position milestones."""
        names = [s.flag for s in PLATEAU_STEPS if s.flag]
        commands = ["flag " + " ".join(names), "collectibles"]
        if position is None:
            commands.append("pos")
        flags, counts, *rest = game.ask_many(commands)
        rules = _position_steps(_xyz(rest[0]) if position is None else position)
        steps = {}
        for s in PLATEAU_STEPS:
            if s.flag:
                data = flags.get(s.flag, {})
                steps[s.name] = StepValue(data.get("found", False), data.get("value"), s.flag)
            else:
                past = previous is not None and previous[s.name].value
                steps[s.name] = StepValue(True, past or rules[s.position_rule])
        return cls(steps, counts)


@dataclass(frozen=True)
class Layout:
    """One slot group per kind, nearest first. Distances in world units, health in quarters.

    Divide each feature by its scale without clipping. The default 16 slots are independent
    of the number of actors requested. Ground spacing is in world units per output cell.
    """
    per_kind: dict[str, int] = field(default_factory=lambda: {
        "enemy": 4, "item": 3, "npc": 2, "animal": 1, "weapon": 1, "armor": 1, "object": 3, "other": 1})
    grid: int = 9
    spacing: float = 2.0
    world_scale: float = 5000
    distance_scale: float = 60
    height_scale: float = 20
    speed_scale: float = 10
    life_scale: float = 120
    enemy_life_scale: float = 1000
    stamina_scale: float = 1000
    temperature_scale: float = 20

    def __post_init__(self):
        if (type(self.grid) is not int or self.grid < 1 or self.grid % 2 == 0
                or any(type(n) is not int or n < 0 for n in self.per_kind.values())):
            raise ValueError("Expected an odd grid and nonnegative slot counts")
        for key, value in vars(self).items():
            if key != "per_kind" and not (math.isfinite(value) and value > 0):
                raise ValueError(f"Invalid layout field {key}")

    def names(self):
        """Names in vector order, generated by the same encoder as the values."""
        empty = Snapshot(LinkState((0, 0, 0), 0), (0, 0, 1))
        return list(empty._features(self))


@dataclass
class Snapshot:
    link: LinkState
    camera: Point
    things: tuple[Thing, ...] = ()
    ground: Ground | None = None  # world x,z, heights relative to Link's y
    target: Point | None = None  # absolute world point
    progress: Progress | None = None

    def vector(self, layout: Layout) -> list[float]:
        """Use camera right, up, forward for displacements, motion, facing and the grid.

        Only Link's own map position and the view direction are global. The camera looks
        toward increasing grid row. Cells outside the sampled square are missing.
        """
        return [float(v) for v in self._features(layout).values()]

    def _height(self, dx, dz):
        grid = self.ground
        if grid is None:
            return None
        # An exact ray remains usable even if the next ray over missed.
        col, row = dx / grid.spacing, dz / grid.spacing
        i, j = round(col) + grid.n // 2, round(row) + grid.n // 2
        if abs(col - round(col)) < 1e-6 and abs(row - round(row)) < 1e-6:
            return grid.heights[j][i] if 0 <= i < grid.n and 0 <= j < grid.n else None
        return grid.height_at(grid.x + dx, grid.z + dz)

    def _features(self, layout):
        link = self.link
        fx, fz = _unit((self.camera[0], self.camera[2])) or (0, 1)
        features = {}

        def local(key, x, y, z, scale):
            features[key + ".right"] = (z * fx - x * fz) / scale
            features[key + ".up"] = y / scale
            features[key + ".forward"] = (x * fx + z * fz) / scale

        for axis, value in zip("xyz", link.position):
            features["link." + axis] = value / layout.world_scale
        for axis, value in zip("xyz", self.camera):
            features["camera." + axis] = value
        local("velocity", *link.velocity, layout.speed_scale)
        features["speed"] = math.hypot(*link.velocity) / layout.speed_scale
        x, z = link.facing or (0, 0)
        features["facing.present"] = link.facing is not None
        features["facing.right"] = z * fx - x * fz
        features["facing.forward"] = x * fx + z * fz
        for key, scale in (("life", layout.life_scale), ("max_life", layout.life_scale),
                           ("stamina", layout.stamina_scale)):
            value = getattr(link, key)
            features[key + ".present"] = value is not None
            features[key] = (value or 0) / scale
        for mode in MODES:
            features["mode." + mode] = mode == link.mode
        features.update(moving=link.moving, sprinting=link.sprinting, dead=link.dead,
                        menu=link.menu, event=bool(link.event or link.movie))
        features["target.present"] = self.target is not None
        delta = tuple(a - b for a, b in zip(self.target or link.position, link.position))
        local("target", *delta, layout.distance_scale)
        for kind, count in layout.per_kind.items():
            nearest = sorted((t for t in self.things if t.kind == kind), key=lambda t: t.distance)
            for i in range(count):
                key = f"{kind}[{i}]"
                t = nearest[i] if i < len(nearest) else None
                features[key + ".present"] = t is not None
                local(key, *(t.position if t else (0, 0, 0)), layout.distance_scale)
                features[key + ".distance"] = t.distance / layout.distance_scale if t else 0
                features[key + ".life.present"] = t is not None and t.life is not None
                features[key + ".life"] = (t.life or 0) / layout.enemy_life_scale if t else 0
        mid = layout.grid // 2
        for row in range(layout.grid):
            for col in range(layout.grid):
                right, forward = (col - mid) * layout.spacing, (row - mid) * layout.spacing
                h = self._height(forward * fx - right * fz, forward * fz + right * fx)
                key = f"ground[{row},{col}]"
                features[key + ".present"] = h is not None
                features[key + ".height"] = (h or 0) / layout.height_scale
        # Append to preserve the indices of the original 307 features.
        features["temperature"] = (link.temperature or 0) / layout.temperature_scale
        return features


def transition_snapshot(game, state, previous=None):
    """Read a hold during Continue when Link or the physics world can be absent."""
    pos = game.pos() if not state.get("loading") else {}
    if not pos:
        state = dict(state, loading=True)
        pos = dict(zip("xyz", previous.link.position if previous else (0, 0, 0)))
    link = LinkState.from_replies(pos, state, step=game.config.step)
    return Snapshot(link, previous.camera if previous else (0, 0, 1))


class StateObserver(Observer):
    """Batched observations. Previous positions belong to one copy and one episode."""

    def __init__(self, radius=60, things=16, grid=9, spacing=2.0):
        if not 0 < radius <= 1000 or type(things) is not int or not 1 <= things <= 256:
            raise ValueError("Invalid nearby radius or actor count")
        if type(grid) is not int or not 1 <= grid <= 33 or not grid % 2 or not 0.25 <= spacing <= 16:
            raise ValueError("Invalid ground grid or spacing")
        commands = ("pos", "camera", "state", f"nearby {radius} {things}", f"ground {grid} {spacing}")
        super().__init__(commands, self._decode, contextual=True)
        self.previous = {}

    def read(self, game, *, index=0, reset=False):
        return self.decode(game.ask_many(self.commands), index=index, step=game.config.step, reset=reset)

    def _decode(self, replies, *, index=0, step=20, reset=False):
        pos, camera, state, nearby, grid = replies
        previous = None if reset else self.previous.get(index)
        link = LinkState.from_replies(pos, state, previous, step=step)
        things = []
        for a in nearby["actors"]:
            offset = tuple(v - u for v, u in zip(_xyz(a), link.position))
            things.append(Thing(actor_kind(a["name"]), a["name"], a["id"], offset, a["dist"], a.get("life")))
        ground = Ground.from_reply(grid)
        ground.heights = [[None if h is None else h - link.position[1] for h in row] for row in ground.heights]
        ground.y = 0
        view = _unit((camera["dx"], camera["dy"], camera["dz"]))
        if view is None:
            raise GameError("Invalid camera direction")
        self.previous[index] = link
        return Snapshot(link, view, tuple(things), ground)


@dataclass(frozen=True)
class Event:
    kind: str
    game_frame: int
    hour: float | None
    payload: dict = field(default_factory=dict)


class EventTracker:
    """Compare consecutive visible actors by id and name. Disappearance alone is not a kill."""

    def __init__(self, cell_size=CELL_SIZE):
        self.cell_size = cell_size
        self.previous = None
        self.cells = set()
        self.reached = set()

    def update(self, snapshot: Snapshot) -> list[Event]:
        link = snapshot.link
        old = self.previous.link if self.previous else None
        events = []

        def emit(kind, **payload):
            events.append(Event(kind, link.game_frame, link.hour, payload))

        if not old or old.scene_name != link.scene_name:
            if old and old.scene_name:
                emit("event_end", name=old.scene_name)
            if link.scene_name:
                emit("event_start", name=link.scene_name)
        if old and not (old.dead or old.loading or link.loading):
            if old.life is not None and link.life is not None and link.life != old.life:
                emit("damage" if link.life < old.life else "healed", amount=abs(link.life - old.life))
            if not link.dead and old.mode != link.mode:
                emit("mode_changed", previous=old.mode, mode=link.mode)
            enemies = {(t.id, t.name): t.life for t in self.previous.things if t.kind == "enemy"}
            for t in snapshot.things:
                if t.kind != "enemy":
                    continue
                life = enemies.get((t.id, t.name))
                if life is not None and t.life is not None and life > t.life:
                    emit("enemy_killed" if t.life <= 0 else "enemy_damage",
                         id=t.id, name=t.name, amount=life - t.life)
        if link.dead and not (old and old.dead):
            emit("died")
        if not link.loading:
            rules = _position_steps(link.position)
            for step in PLATEAU_STEPS:
                if step.position_rule:
                    reached = rules[step.position_rule]
                else:
                    status = snapshot.progress.steps.get(step.name) if snapshot.progress else None
                    reached = status and status.found and status.value
                if reached and step.name not in self.reached:
                    self.reached.add(step.name)
                    emit("progress", step=step.name)
            here = cell(link.position, self.cell_size)
            if here not in self.cells:
                self.cells.add(here)
                emit("cell", x=here[0], z=here[1])
        self.previous = snapshot
        return events

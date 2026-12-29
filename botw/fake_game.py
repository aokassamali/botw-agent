"""Offline control server. Run with `python -m botw.fake_game run` or use FakeGame as a context manager."""

import json
import math
import os
import select
import socket
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

from .fake_skills import Practice
from .fake_wall import Wall, height_hit
from .game import GameConfig, POUCH_CATEGORIES, edible


BUTTONS = "a b x y lstick rstick l r zl zr plus minus left up right down".split()
WALL_X = 10.0
ACTORS = (
    ("Enemy_Bokoblin_Junior", 5.0, -6.0, 13),
    ("Item_Test", 2.0, 1.0, None),
    ("Animal_Test", -12.0, 10.0, None),
    ("FldObj_Test", -210.0, 20.0, None),
)


def _height(x, z):
    slope = 0.08 * x + 0.05 * z + 0.4 * math.sin((x - 2 * z) / 8)
    return slope + (8.0 if x >= WALL_X else 0.0)


def _motion(yaw, right, forward):
    """Horizontal displacement along the camera's right and forward vectors."""
    angle = math.radians(yaw)
    return (forward * math.sin(angle) - right * math.cos(angle),
            forward * math.cos(angle) + right * math.sin(angle))


def _integer(s, maximum):
    if not s.isascii() or not s.isdigit():
        raise ValueError
    value = int(s)
    if not 1 <= value <= maximum:
        raise ValueError
    return value


def _number(s, minimum, maximum):
    if not s.isascii() or "_" in s:
        raise ValueError
    value = float(s)
    if not minimum <= value <= maximum:
        raise ValueError
    return value


def fake_config(root, *, port=None, extra_env=None, control_stdio=False, **options):
    """Launch the module from the game's cwd, even from an uninstalled checkout."""
    env = dict(extra_env or {})
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, os.getenv("PYTHONPATH"))))
    if not control_stdio:
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = port or probe.getsockname()[1]
        except PermissionError:
            # Some offline runners forbid even a loopback listener.
            control_stdio = True
    if control_stdio:
        env["BOTW_FAKE_STDIO"] = "1"
    # Existing movement checks use the practice scene. An explicit empty save with no warp
    # (as used by new_game) starts in the cave.
    if "base_save_dir" not in options:
        options.setdefault("warp", "plateau")
    defaults = dict(press_interval=0.02, poll_interval=0.01, io_timeout=1, stop_timeout=0.5)
    return GameConfig(
        root=root, app_command=[sys.executable, "-m", "botw.fake_game", "run"],
        port=port or 7801, display=False, control_stdio=control_stdio, extra_env=env,
        **(defaults | options),
    )


def _png():
    """A single opaque RGB pixel."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"\0\x38\x86\x52")) + chunk(b"IEND", b""))


class _Story:
    """Small frame-driven cave and System menu. All slot contents are synthetic."""

    STAND = (-1124.96, 237.27, 1903.15)
    TERMINAL = (-1096.05, 235.27, 1879.34)

    def __init__(self, game, broken, miss_once):
        self.game = game
        self.broken = broken
        self.misses = set(miss_once.split(","))
        self.phase = "opening"
        self.facing = (0, 1)
        self.previous = set()
        self.menu = ""
        self.tab = os.getenv("BOTW_FAKE_MENU_TAB", "inventory")
        self.active = os.getenv("BOTW_FAKE_CURSOR_ACTIVE", "0") == "1"
        self.row = int(os.getenv("BOTW_FAKE_SYSTEM_ROW", "5"))
        self.banner = int(os.getenv("BOTW_FAKE_BANNER", "0"))
        self.category = "key_items"
        self.page = self.cursor = 0
        self.heal = 0
        self.cooldown = self.writing = self.sequence = 0
        self.loading = 0
        self.load_record = None
        self.event = ""
        self.load_event_at = None
        self.wait, self.taps = 60, 0
        self.pending_movie = False
        self.movie_started = None
        self.movie_seen = False
        self.gap = 0
        self.climbing = 0
        self.profile = game.save_dir / "save_0"
        self.practice_start = None
        record = self._newest()
        if game.warp:
            self.phase, self.event = "practice", ""
            # A synthetic warped scene can start without any files on disk.
            self.sequence = record["fake_sequence"] if record else 0
            self.practice_start = dict(fake_sequence=self.sequence, position=[game.x, game.y, game.z],
                                       hour=game.hour, phase=self.phase, **game.practice.save())
        elif record:
            self._restore(record)
        else:
            game.x, game.y, game.z = -1130.14, 237.38, 1914.19

    def _newest(self):
        newest = self.practice_start
        for slot in self.profile.glob("[0-5]/game_data.sav"):
            try:
                record = json.loads(slot.read_text(encoding="utf-8"))
            except (UnicodeError, ValueError):
                continue
            if not isinstance(record, dict) or record.get("fake_sequence", 0) <= 0:
                continue
            if not newest or record["fake_sequence"] > newest["fake_sequence"]:
                newest = record
        return newest

    def _restore(self, record):
        g = self.game
        self.sequence = record["fake_sequence"]
        g.x, g.y, g.z = record["position"]
        g.hour, self.phase = record["hour"], record["phase"]
        g.yaw = g.pitch = 0
        g.practice.restore(record)
        if g.wall:
            g.wall.reset()
        g.life = g.max_life
        g.facing, g.jump_start = (0, 1), None
        g.autosave = True  # Loading restores the option, even if switched off in memory.
        g.play_frames = 0
        g._restoring = True
        self.event, self.wait, self.taps = "Demo025_0", 199, 0
        self.cooldown = self.climbing = self.gap = 0
        if self.broken == "restore":
            g.x += 2

    def _load(self, death=False):
        if self.fail("continue" if death else "reload"):
            return
        self.load_record = self._newest()
        if not self.load_record:
            return
        self.menu = ""
        self.event = "" if death else "Demo025_2"
        self.loading = 900 if death else 1200
        if death:
            self.game.continued = True

    def fail(self, stage):
        if stage in self.misses:
            self.misses.remove(stage)
            return True
        return self.broken == stage

    def _write(self, partial=False, manual=False):
        g = self.game
        # Slot 2 is reused by the manual menu. Rotate the others for autosaves.
        slot = self.profile / str(2 if manual else (0, 1, 3, 4, 5)[self.sequence % 5])
        slot.mkdir(parents=True, exist_ok=True)
        data = slot / "game_data.sav"
        if partial:
            data.write_text("{", encoding="utf-8")
            g.save_writes += 1
            return
        self.sequence += 1
        record = dict(fake_sequence=self.sequence, position=[g.x, g.y, g.z], hour=g.hour, phase=self.phase, **g.practice.save())
        data.write_text(json.dumps(record), encoding="utf-8")
        g.save_writes += 1
        for filename in ("caption.sav", "caption.jpg"):
            (slot / filename).write_text("fake", encoding="utf-8")
        (self.profile / "option.sav").write_text("fake", encoding="utf-8")
        (self.profile / "tracker").mkdir(exist_ok=True)

    def actors(self):
        if self.phase == "opening":
            return
        yield "Obj_DRStoneStand", self.STAND
        if self.broken != "first_door":
            yield "Obj_StartPointShutter", (-1118.54, 237.44, 1900.10)
        if self.phase != "stand":
            if self.broken != "slate":
                yield "Item_Conductor", (self.game.x, self.game.y + 0.5, self.game.z)
            yield "FldObj_Terminal_A_01", self.TERMINAL
            if self.broken != "second_door":
                yield "Obj_StartPointShutter_B", (-1096.76, 235.37, 1873.20)

    def _facing(self, target):
        dx, dz = target[0] - self.game.x, target[2] - self.game.z
        d = math.hypot(dx, dz)
        return 0.15 < d < 1.8 and dz < 0 and (dx * self.facing[0] + dz * self.facing[1]) > 0.9 * d

    def _start_movie(self):
        self.pending_movie = False
        self.movie_started = self.game.movie_clock.monotonic()
        self.movie_holds = {}
        self.prompt_at = self.skip_at = None
        self.movie_seen = False

    def movie_input(self):
        """Time the two holds at steps and releases, including timed button expiry."""
        if self.movie_started is None or not self.game.movie_skippable or self.skip_at is not None:
            return
        now = self.game.movie_clock.monotonic()
        for button in ("x", "plus"):
            if button in self.game.buttons:
                if button in self.previous:
                    self.movie_holds.setdefault(button, now)
                continue
            since = self.movie_holds.pop(button, None)
            if since is None or now - since < 0.2 - 1e-9:
                continue
            if button == "x":
                self.prompt_at = now
            elif self.prompt_at is not None and 0 <= since - self.prompt_at <= 3 + 1e-9:
                self.skip_at = now + 1

    def update_movie(self):
        """Playback and the delayed skip response continue even at a step hold."""
        if self.movie_started is None:
            return
        g = self.game
        now = g.movie_clock.monotonic()
        skipped = self.skip_at is not None and now >= self.skip_at - 1e-9
        if skipped or now - self.movie_started >= g.movie_seconds - 1e-9:
            self.movie_started = None
            self.taps = g.movie_text_taps
            if not self.taps:
                self.event = ""

    def _dialogue(self, pressed):
        g = self.game
        if self.movie_started is not None:
            return
        if self.event == "Demo025_0" and self.broken == "ready":
            return
        if self.wait:
            self.wait -= 1
            return
        if self.event == "Demo006_0":
            if "a" in pressed:
                self._load(death=True)
            return
        if self.taps:
            if "a" not in pressed or self.broken == "dialogue":
                return
            self.taps -= 1
            self.wait = 6
            return
        if self.pending_movie:
            self._start_movie()
            return
        event, self.event = self.event, ""
        if event == "Demo102_0":
            self.phase = "stand"
            if self.broken == "start":
                g.x += 10
            if g.autosave:
                self._write()
        elif event == "Obj_DRStone_A_01":
            g.practice.give("Item_Conductor")
            self.phase = "terminal"
            g.yaw = 35
        elif event == "Demo701_0":
            self.phase = "stairs"
            g.x, g.y, g.z = -1099.6, 235.4, 1877.1
            g.yaw = 138
        elif event == "SDemo_D-6" and self.broken != "second_event":
            self.gap = 8
        elif event in ("SDemo_D-6", "Demo318_0") and self.phase != "practice":
            self.phase = "outside"
            g.x, g.y, g.z = -1024.44, 252.64, 1799.84
            if g.autosave:
                self._write()

    def _menu(self, pressed, frame):
        if self.cooldown:
            self.cooldown -= 1
            return
        g = self.game
        tabs = ("log", "inventory", "system")
        left, y, end = g.sticks.get("l", (0, 0, 0))
        x, _, right_end = g.sticks.get("r", (0, 0, 0))
        vertical = (1 if y < 0 else -1) if frame <= end and abs(y) > 0.5 else 0
        across = (1 if left > 0 else -1) if frame <= end and abs(left) > 0.5 else 0
        horizontal = (1 if x > 0 else -1) if frame <= right_end and abs(x) > 0.5 else 0
        if "plus" in pressed and not self.menu:
            if self.fail("menu") or self.banner > 0:
                self.banner -= 1
                return
            self.menu = self.tab
        elif self.menu in tabs and ("l" in pressed or "r" in pressed):
            delta = 1 if "r" in pressed else -1
            self.tab = self.menu = tabs[max(0, min(2, tabs.index(self.tab) + delta))]
        elif self.menu == "inventory" and horizontal:
            pages = [(c, i) for c in POUCH_CATEGORIES for i in range(0, len(g.practice.page(c)), 20)]
            if pages:
                current = self.category, self.page
                index = pages.index(current) if current in pages else 0
                self.category, self.page = pages[max(0, min(len(pages)-1, index + horizontal))]
                self.cursor = min(self.cursor, len(g.practice.page(self.category)) - self.page - 1)
        elif self.menu in tabs and not self.active and (vertical or across or "a" in pressed):
            self.active = True
        elif self.menu == "inventory" and (vertical or across):
            row, col = divmod(self.cursor, 5)
            target = 5 * max(0, row + vertical) + max(0, min(4, col + across))
            if target < min(20, len(g.practice.page(self.category)) - self.page):
                self.cursor = target
        elif self.menu == "system" and vertical:
            self.row = max(0, min(5, self.row + vertical))
        elif self.menu == "system" and "a" in pressed:
            self.menu = ("cancel", "slots", "options", "controls", "dlc", "title")[self.row]
        elif self.menu == "slots" and "a" in pressed:
            self.menu = "load_cancel"
        elif self.menu in ("cancel", "load_cancel") and vertical == -1:
            self.menu = self.menu.replace("cancel", "confirm")
        elif "a" in pressed and self.menu == "load_confirm":
            self._load()
        elif "a" in pressed and self.menu == "load_cancel":
            self.menu = "slots"
        elif "a" in pressed and self.menu == "confirm":
            self.menu = "saving"
            if not self.fail("save"):
                self.writing = 24
        elif self.menu == "inventory" and "a" in pressed and g.practice.page(self.category):
            self.menu = "item"
        elif self.menu == "item" and "a" in pressed:
            items = g.practice.page(self.category)
            index = self.page + self.cursor
            if index < len(items) and edible(items[index]):
                items[index]["value"] -= 1
                if not items[index]["value"]:
                    g.practice.items.remove(items[index])
                    for item in items[index+1:]:
                        item["slot"] -= 1
                self.heal += 2
            self.menu = "inventory"
        elif "b" in pressed or ("a" in pressed and self.menu == "cancel"):
            if self.menu in tabs:
                self.menu = ""
                g.life = min(g.max_life, g.life + self.heal)
                self.heal = 0
                return
            else:
                self.menu = self.tab
        else:
            return
        self.cooldown = 48 if vertical or horizontal or across else 200

    def height(self, x, z):
        if self.phase == "outside":
            return 252.64 + 0.14 * (x + 1024.44)
        if z > 1877:
            return 237.38 - min(2.1, max(0, 1900 - z) * 0.10)
        if z >= 1845.3:
            return 235.4 + 5.9 * (1877 - z) / 31.7
        return 245.3 + (1845.3 - z) * 0.15

    def tick(self, frame):
        g = self.game
        active = {key for key, end in g.buttons.items() if frame <= end}
        pressed = active - self.previous
        self.previous = active
        if self.loading:
            self.loading -= 1
            if not self.loading:
                self._restore(self.load_record)
                self.load_record = None
                self.wait = 299
            return
        if frame == self.load_event_at:
            self.event, self.load_event_at = "Demo025_0", None
            return
        if self.event:
            self._dialogue(pressed)
            return
        if self.phase == "opening":
            # The position is visible before the intro starts. Count from the first hold.
            if g.held:
                self.wait -= 1
                if not self.wait:
                    self.event, self.wait = "Demo102_0", 42
            return
        if self.gap:
            self.gap -= 1
            if not self.gap:
                self.event, self.wait, self.taps = "Demo318_0", 20, 4
            return
        if g.pending_saves and not self.menu:
            g.save_requests += g.pending_saves
            g.pending_saves = 0
            if g.autosave and not g.ignore_save_request and not self.fail("save"):
                self.writing = 24
        if self.writing:
            self.writing -= 1
            manual = self.menu == "saving"
            if self.writing in (16, 0):
                self._write(partial=bool(self.writing), manual=manual)
            if not self.writing and manual:
                self.menu = "saved"
        if self.menu or "plus" in pressed or self.cooldown:
            self._menu(pressed, frame)
            return
        if self.phase == "practice":
            return  # The practice scene has its own movement and ground.
        if "a" in pressed:
            if self.phase == "stand" and self._facing(self.STAND) and not self.fail("stand"):
                self.event, self.wait, self.taps = "Obj_DRStone_A_01", 12, 6
                return
            if self.phase == "terminal" and self._facing(self.TERMINAL) and not self.fail("terminal"):
                self.event, self.wait, self.taps = "Demo701_0", 24, 9
                return
        lx, ly, end = g.sticks.get("l", (0, 0, 0))
        if frame > end or not (lx or ly) or (self.phase == "outside" and self.broken == "movement"):
            self.climbing = 0
            return
        dx, dz = _motion(g.yaw, lx, ly)
        self.facing = dx / math.hypot(dx, dz), dz / math.hypot(dx, dz)
        speed = 8.46 / (1.5 * g.step)
        x, z = g.x + speed * dx, g.z + speed * dz
        if self.phase == "stairs" and z < (1860 if self.broken == "stairs" else 1845.3):
            if "x" in pressed and dz < -0.4 and not self.fail("wall"):
                self.climbing = 1
            if self.climbing and dz < 0:
                self.climbing += 1
                g.y = 241.3 + self.climbing / 4
                if self.climbing >= 16:
                    self.phase = "top"
            return
        g.x, g.y, g.z = x, self.height(x, z), z
        if self.phase == "top" and z <= 1817 and self.broken != "exit":
            self.event = "Demo318_0" if self.broken == "first_event" else "SDemo_D-6"
            self.wait, self.taps = 18, 2
            self.phase = "exiting"


class FakeGame:
    """Serve one client at a time. fps sets game speed in updates per second.

    BOTW_FAKE_SKIP_PRESENT_EVERY=k drops the present on game frames k, 2k, ...
    without changing simulation speed or the duration of scripted input.
    BOTW_FAKE_LOAD_EVENT_DELAY=k starts Demo025_0 k game frames after the first hold.
    BOTW_FAKE_HANG_AFTER_FRAMES and BOTW_FAKE_DIE_AFTER_FRAMES count stepped play
    after loading. BOTW_FAKE_FAIL_RESTART_ONCE exits on the first attempt at episode 1.
    BOTW_FAKE_AUTOSAVE_AFTER_FRAMES writes a slot during play when the switch is on.
    BOTW_FAKE_DIALOGUE_AFTER_FRAMES starts a four-press Demo318_0 in the practice scene.
    BOTW_FAKE_DIALOGUE_WAIT delays the first accepted press during this event.
    BOTW_FAKE_SCENE_FRAMES gives an in-engine Demo004_0 a fixed length.
    BOTW_FAKE_MOVIE_SECONDS plays a real-time video during Demo004_0.
    BOTW_FAKE_MOVIE_TEXT_TAPS adds text before and after the video.
    BOTW_FAKE_MOVIE_SKIPPABLE=1 accepts X then + within three seconds, held at least 0.2 seconds each.
    BOTW_FAKE_MISS_ONCE=movie_state loses one state read during playback.
    BOTW_FAKE_WALL supplies a 3D practice scene as JSON (see fake_wall.py).
    Use BOTW_FAKE_MISS_ONCE=reload or BOTW_FAKE_BREAK_STAGE=reload to drop loads.
    """

    def __init__(
        self, *, port=0, step=20, data_dir=".", save_dir=None, warp=None, hour=10.0,
        fps=120, load_time=0.04, shot_delay=0.03, never_world=False, draw=True,
        hang_after=None, ignore_exit=False, exit_after=None, no_shot=False, no_listen=False,
        no_step=False, step_speed_scale=1.0, late_settle=False, skip_present_every=0,
        no_enemy=False, ground_offset=0.0, corridor=False, broken="", miss_once="",
        no_save_command=False, no_save_sites=False, ignore_save_request=False, load_event_delay=0,
        legacy_state=False, hang_after_frames=0, die_after_frames=0, death_event_only=False,
        autosave_after_frames=0, no_autosave_command=False, dialogue_after_frames=0, dialogue_wait=0,
        scene_frames=0, movie_seconds=0, movie_text_taps=0, movie_skippable=False, movie_clock=time, wall=None,
    ):
        self.port = port
        self.step = step
        self.data_dir = Path(data_dir)
        self.save_dir = Path(save_dir) if save_dir else None
        self.warp = warp
        self.hour = float(hour)
        self.fps = float(fps)
        self.load_time = load_time
        self.shot_delay = shot_delay
        self.never_world = never_world
        self.hang_after = hang_after
        self.legacy_state = legacy_state
        self.draw = draw
        self.hang_after_frames = hang_after_frames
        self.die_after_frames = die_after_frames
        self.dialogue_after_frames = dialogue_after_frames
        self.dialogue_wait = dialogue_wait
        self.scene_frames = scene_frames
        self.movie_seconds = movie_seconds
        self.movie_text_taps = movie_text_taps
        self.movie_skippable = movie_skippable
        self.movie_clock = movie_clock
        self.death_event_only = death_event_only
        self.autosave = True
        self.autosave_after_frames = autosave_after_frames
        self.no_autosave_command = no_autosave_command
        self.play_frames = 0
        self.life = self.max_life = 12
        self.continued = False
        self.next_life = None
        self.ignore_exit = ignore_exit
        self.exit_after = exit_after
        self.no_shot = no_shot
        self.no_listen = no_listen
        self.no_step = no_step
        self.step_speed_scale = step_speed_scale
        self.late_settle = late_settle
        self.no_enemy = no_enemy
        self.ground_offset = ground_offset
        self.corridor = corridor
        self.no_save_command = no_save_command
        self.no_save_sites = no_save_sites
        self.ignore_save_request = ignore_save_request
        self.pending_saves = self.save_requests = self.save_writes = 0
        self._late_until = 0.0
        self.commands = 0
        self.skip_present_every = skip_present_every
        self.frame = 0
        self.game_frame = 0
        self.held = False
        self._base_game_frame = 0
        self.x = self.y = self.z = 0.0
        self.facing = (0, 1)
        self.jump_start = None
        self.moving = self.sprinting = False
        self.yaw = self.pitch = 0.0
        self.buttons = {}
        self.sticks = {}
        self.settings = {"vsync": "on", "fps": "60"}
        self._restoring = False
        self.practice = Practice(self)
        self.wall = Wall(self, **wall) if wall else None
        self.story = _Story(self, broken, miss_once) if self.save_dir else None
        self.load_event_delay = 0
        if self.story and self.story.event == "Demo025_0" and load_event_delay > 0:
            self.story.event = ""
            self.load_event_delay = load_event_delay
        self._start = time.monotonic()
        self._world_at = math.inf
        if self.story and self.story.phase == "opening" and not self.never_world:
            self._world_at = self._start + self.load_time
        self._shots = []
        self._done = threading.Event()
        self._thread = None

    @classmethod
    def from_env(cls):
        env = os.environ
        if (env.get("BOTW_FAKE_FAIL_RESTART_ONCE") == "1" and env.get("BOTW_EPISODE") == "1"
                and env.get("BOTW_LAUNCH_ATTEMPT") == "0"):
            raise SystemExit(1)
        hang_after = env.get("BOTW_FAKE_HANG_AFTER")
        exit_after = env.get("BOTW_FAKE_EXIT_AFTER")
        return cls(
            port=int(env["SAVAGEWIND_CONTROL"]),
            step=int(env.get("SAVAGEWIND_DEBUG_FIXED_STEP", 20)),
            draw=env.get("SAVAGEWIND_NO_DRAW", "0") == "0",
            data_dir=env.get("SAVAGEWIND_DATA_ROOT", "."),
            save_dir=env.get("SAVAGEWIND_SAVE_DIR"),
            warp=env.get("SAVAGEWIND_TEST_WARP"),
            hour=env.get("SAVAGEWIND_TEST_TIME", 10),
            fps=env.get("BOTW_FAKE_FPS", 120),
            load_time=float(env.get("BOTW_FAKE_LOAD_TIME", 0.04)),
            load_event_delay=int(env.get("BOTW_FAKE_LOAD_EVENT_DELAY", 0)),
            never_world=env.get("BOTW_FAKE_NEVER_WORLD") == "1",
            hang_after=int(hang_after) if hang_after else None,
            legacy_state=env.get("BOTW_FAKE_LEGACY_STATE") == "1",
            hang_after_frames=int(env.get("BOTW_FAKE_HANG_AFTER_FRAMES", 0)),
            die_after_frames=int(env.get("BOTW_FAKE_DIE_AFTER_FRAMES", 0)),
            dialogue_after_frames=int(env.get("BOTW_FAKE_DIALOGUE_AFTER_FRAMES", 0)),
            dialogue_wait=int(env.get("BOTW_FAKE_DIALOGUE_WAIT", 0)),
            scene_frames=int(env.get("BOTW_FAKE_SCENE_FRAMES", 0)),
            movie_seconds=float(env.get("BOTW_FAKE_MOVIE_SECONDS", 0)),
            movie_text_taps=int(env.get("BOTW_FAKE_MOVIE_TEXT_TAPS", 0)),
            movie_skippable=env.get("BOTW_FAKE_MOVIE_SKIPPABLE") == "1",
            death_event_only=env.get("BOTW_FAKE_DEATH_EVENT_ONLY") == "1",
            autosave_after_frames=int(env.get("BOTW_FAKE_AUTOSAVE_AFTER_FRAMES",
                                              120 if "BOTW_COPY_INDEX" in env else 0)),
            no_autosave_command=env.get("BOTW_FAKE_NO_AUTOSAVE_COMMAND") == "1",
            ignore_exit=env.get("BOTW_FAKE_IGNORE_EXIT") == "1",
            exit_after=float(exit_after) if exit_after else None,
            no_shot=env.get("BOTW_FAKE_NO_SHOT") == "1",
            no_listen=env.get("BOTW_FAKE_NO_LISTEN") == "1",
            skip_present_every=int(env.get("BOTW_FAKE_SKIP_PRESENT_EVERY", 0)),
            no_step=env.get("BOTW_FAKE_NO_STEP") == "1",
            step_speed_scale=float(env.get("BOTW_FAKE_STEP_SPEED_SCALE", 1)),
            late_settle=env.get("BOTW_FAKE_LATE_SETTLE") == "1",
            broken=env.get("BOTW_FAKE_BREAK_STAGE", ""),
            miss_once=env.get("BOTW_FAKE_MISS_ONCE", ""),
            no_enemy=env.get("BOTW_FAKE_NO_ENEMY") == "1",
            ground_offset=float(env.get("BOTW_FAKE_GROUND_OFFSET", 0)),
            corridor=env.get("BOTW_FAKE_CORRIDOR") == "1",
            wall=json.loads(env.get("BOTW_FAKE_WALL", "null")),
            no_save_command=env.get("BOTW_FAKE_NO_SAVE_COMMAND") == "1",
            no_save_sites=env.get("BOTW_FAKE_NO_SAVE_SITES") == "1",
            ignore_save_request=env.get("BOTW_FAKE_IGNORE_SAVE_REQUEST") == "1",
        )

    @property
    def hung(self):
        return ((self.hang_after is not None and self.commands >= self.hang_after)
                or (self.hang_after_frames > 0 and self.play_frames >= self.hang_after_frames))

    @property
    def in_story(self):
        return self.story is not None and self.story.phase != "practice"

    def _tick(self):
        now = time.monotonic()
        if self.exit_after is not None and now - self._start >= self.exit_after:
            self._done.set()
        if self.hung:
            return
        if not self.held:
            target = self._base_game_frame + int((now - self._base_time) * self.fps)
            self._advance(target - self.game_frame, now)
        # Screenshot writes take real time even while the frame clock is stopped.
        while self._shots and self._shots[0][0] <= now:
            _, path = self._shots.pop(0)
            path.write_bytes(_png())

    def _advance(self, count, now):
        # A single stick command can cross both edges of a cold region.
        if count > 1 and (self.wall or self.practice.cold_regions or self.practice.landmarks):
            for _ in range(count):
                self._advance_batch(1, now)
        else:
            self._advance_batch(count, now)

    def _advance_batch(self, count, now):
        start = self.x, self.z
        old_y = self.y
        playing = False
        if count and now >= self._world_at:
            if self.next_life is not None:
                self.life, self.next_life = self.next_life, None
            playing = self.held and not self._restoring and not (
                self.story and (self.story.menu or self.story.event or self.story.loading or "plus" in self.buttons))
        previous = self.game_frame
        self.game_frame += count
        k = self.skip_present_every
        skipped = self.game_frame // k - previous // k if k > 0 else 0
        self.frame += count - skipped
        scripted = self.story and (self.in_story or self.story.event or self.story.load_event_at or self.story.loading
                                   or self.story.menu or self.story.cooldown
                                   or self.story.writing or self.pending_saves or "plus" in self.buttons)
        if scripted and now >= self._world_at:
            for frame in range(previous + 1, self.game_frame + 1):
                self.story.tick(frame)
        elif self.wall:
            # Start at the first held action. The A presses used to load the world
            # must not double as Climb Down on a scene that starts at a lip.
            if self.wall.demo_left and count:
                self.wall.demo_left -= 1
                playing = False
            elif count and now >= self._world_at and (self.held or self.play_frames):
                right, up, _ = self.sticks.get("l", (0, 0, 0))
                self.wall.frame(*_motion(self.yaw, right, up), right, up)
                if self.wall.lakes:
                    self.wall.check_water()
                if self.wall.guardians:
                    self.wall.watch_link()
        elif now >= self._world_at and "l" in self.sticks:
            x, y, end = self.sticks["l"]
            frames = min(self.game_frame, end) - previous
            # Compute from the stick's starting point so the result is identical
            # whether the clock advances one frame or many frames per tick.
            if self.held:
                self._stepped_frames += frames
            else:
                self._free_frames += frames
            moved = self._free_frames + self._stepped_frames * self.step_speed_scale
            distance = moved * 8.46 / (1.5 * self.step)
            dx, dz = _motion(self.yaw, x, y)
            # A narrow corridor constrains Link to its axis until he passes the end of the walls.
            sideways = distance
            if self.corridor and self._stick_origin[1] < 10:
                sideways = max(0, distance - (10 - self._stick_origin[1]) / dz) if dz > 0 else 0
            self.x = self._stick_origin[0] + dx * sideways
            if not self.practice.scene:
                self.x = min(self.x, WALL_X - 0.01)
            self.z = self._stick_origin[1] + dz * distance
            self.y = self._height(self.x, self.z)
            if self.practice.scene == "pond":
                self.y = 0  # Link floats at the surface. Rays still return the bottom.
        if count and now >= self._world_at and not scripted:
            if self.practice.landmarks and self.practice.slope(start):
                # Stick motion after a slide resumes at the new position.
                self._stick_origin = self.x, self.z
                self._stepped_frames = self._free_frames = 0
            if self.practice.cold_regions or self.practice.landmarks:
                self.practice.air_frame()
        if playing:
            if self.practice.scene and not scripted and not self.wall:
                # A push can turn Link even when an NPC stops the movement.
                dx, dz = self.x - start[0], self.z - start[1]
                length = math.hypot(dx, dz)
                if length:
                    self.facing = dx / length, dz / length
                self.practice.play(old_y)
            previous_play = self.play_frames
            self.play_frames += count
            if self.story and self.autosave and previous_play < self.autosave_after_frames <= self.play_frames:
                self.story._write()
            if (self.story and self.story.phase == "practice"
                    and previous_play < self.dialogue_after_frames <= self.play_frames):
                if self.movie_seconds > 0:
                    self.story.event, self.story.wait, self.story.taps = "Demo004_0", 0, self.movie_text_taps
                    if self.movie_text_taps:
                        self.story.pending_movie = True
                    else:
                        self.story._start_movie()
                elif self.scene_frames > 0:
                    self.story.event, self.story.wait, self.story.taps = "Demo004_0", self.scene_frames - 1, 0
                else:
                    self.story.event, self.story.wait, self.story.taps = "Demo318_0", self.dialogue_wait, 4
            if previous_play < self.die_after_frames <= self.play_frames:
                if not self.death_event_only:
                    self.life = 0
                if self.story and self.story.broken != "death_event":
                    self.story.event, self.story.wait = "Demo006_0", 1950
        if count:
            dx, dz = self.x - start[0], self.z - start[1]
            distance = math.hypot(dx, dz)
            stick_end = self.sticks.get("l", (0, 0, 0))[2]
            self.moving = distance > 0 and stick_end >= self.game_frame
            self.sprinting = (self.moving and self.buttons.get("b", 0) >= self.game_frame
                              and not (self.wall and self.wall.crawl))
            if distance and stick_end > previous and not self.practice.scene and not self.wall:
                self.facing = dx / distance, dz / distance
        self.sticks = {k: s for k, s in self.sticks.items() if s[2] > self.game_frame}
        self.buttons = {k: end for k, end in self.buttons.items() if end > self.game_frame}
        if self.story:
            self.story.movie_input()

    def _queued(self, name, **fields):
        return dict(queued=name, frame=self.frame, apply_frame=self.game_frame + 1, **fields)

    def _step(self, args):
        if self.no_step:
            raise ValueError("Unknown command: step")
        if not args:
            return dict(frame=self.frame, game_frame=self.game_frame, held=self.held)
        if args == ("off",):
            self._late_until = 0.0
            self._restoring = False
            if self.held:
                # Resume at this frame without catching up on time spent held.
                self._base_game_frame = self.game_frame
                self._base_time = time.monotonic()
                self.held = False
            return dict(frame=self.frame, game_frame=self.game_frame, held=False)
        usage = "Usage: step [<frames 0-100000> | off]"
        if len(args) != 1 or not args[0].isascii() or not args[0].isdigit():
            raise ValueError(usage)
        count = int(args[0])
        if count > 100000:
            raise ValueError(usage)
        if self.load_event_delay:
            self.story.load_event_at = self.game_frame + self.load_event_delay
            self.load_event_delay = 0
        self.held = True
        now = time.monotonic()
        self._late_until = 0.0
        if self.late_settle and count:
            # Reproduce a presenter replying while the last simulation frame is still in flight.
            self._advance(count - 1, now)
            self._late_position = self.x, self.y, self.z
            self._late_until = now + 0.025
            self._advance(1, now)
        else:
            self._advance(count, now)
        return dict(frame=self.frame, game_frame=self.game_frame, frames=count, held=True, parked=True)

    def _centre(self):
        if not self.held or time.monotonic() < self._late_until:
            raise ValueError("send step 0 first")
        if time.monotonic() < self._world_at:
            raise ValueError("No world loaded")
        return dict(x=round(self.x, 3), y=round(self.y, 3), z=round(self.z, 3))

    def _height(self, x, z):
        return self.practice.height(x, z) if self.practice.scene else _height(x, z)

    def _nearby(self, args):
        centre = self._centre()
        try:
            if not 1 <= len(args) <= 2:
                raise ValueError
            radius = _number(args[0], 0, 1000)
            if not radius:
                raise ValueError
            limit = _integer(args[1], 256) if len(args) > 1 else 64
        except ValueError:
            raise ValueError("Usage: nearby <radius> [max]") from None
        actors = []
        if self.in_story:
            entries = ((name, x, y, z, None) for name, (x, y, z) in self.story.actors())
        elif self.wall:
            entries = self.wall.nearby()
        else:
            actors_here = self.practice.actors() if self.practice.scene else ACTORS
            entries = ((name, x, self._height(x, z), z, life) for name, x, z, life in actors_here)
        if not self.wall or self.in_story:
            entries = enumerate(entries, 1)
        for actor_id, (name, x, y, z, life) in entries:
            if self.no_enemy and name.startswith("Enemy_"):
                continue
            dist = math.dist((self.x, self.y, self.z), (x, y, z))
            if dist <= radius:
                actor = dict(name=name, id=actor_id, x=x, y=round(y, 3), z=z, dist=dist)
                if life is not None:
                    actor["life"] = life
                actors.append(actor)
        actors.sort(key=lambda a: a["dist"])
        for actor in actors:
            actor["dist"] = round(actor["dist"], 3)
        return dict(centre, total=len(actors), count=min(len(actors), limit), actors=actors[:limit])

    def _ground(self, args):
        centre = self._centre()
        try:
            if not 1 <= len(args) <= 4:
                raise ValueError
            n = _integer(args[0], 33)
            if n % 2 == 0:
                raise ValueError
            spacing = _number(args[1], 0.25, 16) if len(args) > 1 else 1.0
            up = _number(args[2], 0.5, 200) if len(args) > 2 else 20.0
            down = _number(args[3], 0.5, 400) if len(args) > 3 else 40.0
        except ValueError:
            raise ValueError("Usage: ground <n> [spacing] [up] [down]") from None
        heights = []
        start = time.perf_counter_ns()
        for j in range(n):
            z = self.z + (j - n // 2) * spacing
            for i in range(n):
                x = self.x + (i - n // 2) * spacing
                if self.wall:
                    h = self.wall.ground(x, z, self.y + up)
                else:
                    h = self.story.height(x, z) if self.in_story else self._height(x, z)
                heights.append(round(h + self.ground_offset, 3)
                               if h is not None and self.y - down <= h <= self.y + up else None)
        micros = (time.perf_counter_ns() - start) // 1000
        return dict(centre, n=n, spacing=spacing, up=up, down=down, heights=heights, micros=micros)

    def _rays(self, args):
        self._centre()
        objects = bool(args and args[0] == "objects")
        if objects:
            args = args[1:]
        try:
            if not args or len(args) != 1 + 6 * _integer(args[0], 256):
                raise ValueError
            values = [_number(v, -3.4028234e38, 3.4028234e38) for v in args[1:]]
        except ValueError:
            raise ValueError("Usage: rays [objects] <count> x1 y1 z1 x2 y2 z2 ...") from None
        hits = []
        height = self.story.height if self.in_story else self._height
        start = time.perf_counter_ns()
        for i in range(0, len(values), 6):
            a, b = values[i:i+3], values[i+3:i+6]
            hits.append(self.wall.hit(a, b, objects=objects) if self.wall else height_hit(a, b, height))
        return dict(hits=hits, micros=(time.perf_counter_ns() - start) // 1000)

    def _link_fields(self):
        # Practice scene: water to the north, a ten-frame jump, hold X to glide.
        jumping = self.jump_start is not None and 0 < self.game_frame - self.jump_start <= 10
        climbing = self.practice.climbing or (self.story and self.story.phase == "stairs" and self.story.climbing)
        sliding = self.practice.slide is not None
        if self.wall:
            jumping = self.wall.swing_air() or self.wall.jumping
            climbing, sliding = self.wall.climbing, self.wall.falling
        dead = self.life <= 0 or (self.story and self.story.event == "Demo006_0")
        flags = bytearray(16)
        if dead:
            flags[5] = 1
        elif self.wall and self.wall.wet_frames:
            flags[1] = 4
        elif self.practice.scene == "pond" and self.practice.height(self.x, self.z) < 0:
            flags[1] = 4
        elif not self.in_story and not self.practice.scene and not self.wall and self.z < -20:
            flags[1] = 4
        elif jumping and "x" in self.buttons and self.game_frame - self.jump_start >= 5:
            flags[1] = 0x80
        elif climbing:
            flags[5] = 2
        else:
            flags[4] = 4
            if not jumping and not sliding:
                flags[5] = 6 if self.moving else 2
        # Reproduce the stale raw value even when walking after Game Over.
        air = 256 if dead or self.continued else int(jumping or sliding or bool(climbing) or bool(flags[1]))
        flags[8] = int(self.practice.active_rune)
        dx, dz = self.facing
        return dict(flags=flags.hex(), air=air, dash=2 if self.sprinting and flags[5] & 4 else 0,
                    facing_a=[dz, -dx], facing_b=[dx, dz], life=self.life, max_life=self.max_life)

    def _flags(self, names):
        from .state import PLATEAU_STEPS

        if not 1 <= len(names) <= 32:
            raise ValueError("Expected 1 to 32 flag names")
        values = {s.flag: False for s in PLATEAU_STEPS if s.flag}
        values["IsGet_Obj_DRStone_Get"] = bool(self.story and self.story.phase not in ("opening", "stand"))
        for flag in self.practice.runes:
            if flag:
                values[flag] = True
        values["MaxHartValue"] = self.max_life
        values["AutoSaveOnOff"] = self.autosave
        ready = time.monotonic() >= self._world_at and not (self.story and self.story.loading)
        return {key: (dict(found=True, type="bool" if type(values[key]) is bool else "s32", value=values[key])
                      if ready and key in values else dict(found=False)) for key in names}

    def _command(self, name, *args):
        if self.story:
            self.story.update_movie()
        if self.held and name in ("stick", "hold", "press") and self.story and not (self.story.event or self.story.loading):
            # An in-place load stays held. Start fault injection again with the next action.
            self._restoring = False
        if name == "ping":
            return {"pong": True}
        if name == "version":
            return {"version": "fake", "os": "Linux", "arch": "x86-64"}
        if name == "step":
            return self._step(args)
        if name == "pouch":
            if args:
                raise ValueError("Usage: pouch")
            return dict(items=self.practice.items)
        if name == "give":
            self.practice.give(args[0], int(args[1]) if len(args) > 1 else 1)
            return self._queued(name)
        if name == "life":
            value, = args
            self.next_life = _integer(value, 120)
            return dict(life=self.next_life)
        if name == "autosave" and not self.no_autosave_command:
            if args not in ((), ("on",), ("off",)):
                raise ValueError("Usage: autosave [on|off]")
            if time.monotonic() < self._world_at or (self.story and self.story.loading):
                return dict(found=False)
            if args:
                self.autosave = args[0] == "on"
            return dict(found=True, enabled=self.autosave)
        if name == "save" and not self.no_save_command:
            if args:
                raise ValueError("Usage: save")
            available = self.story is not None and not self.no_save_sites
            if available:
                self.pending_saves += 1
            return dict(available=available)
        if name == "nearby":
            return self._nearby(args)
        if name == "ground":
            return self._ground(args)
        if name == "rays":
            return self._rays(args)
        if name == "flag":
            return self._flags(args)
        if name == "collectibles":
            return dict(state="ready", koroks=0, shrines_found=0, shrines_cleared=0, towers="")
        if name == "state":
            now = time.monotonic()
            k = self.skip_present_every
            fps = self.fps * (1 - 1 / k) if k > 0 else self.fps
            event = self.story.event if self.story and now >= self._world_at else ""
            if self.wall and self.wall.demo_left:
                event = self.wall.demo_event
            movie = event == "Demo102_0" or (self.story is not None and self.story.movie_started is not None)
            if self.story and self.story.movie_started is not None:
                if self.story.movie_seen and self.story.fail("movie_state"):
                    raise ValueError("No world loaded")
                self.story.movie_seen = True
            state = dict(frame=self.frame, game_frame=self.game_frame, uptime_s=now - self._start, fps=fps,
                         hour=self.hour, hour_held=False,
                         game_menu=now < self._world_at or bool(self.story and self.story.menu),
                         save_requests=self.save_requests, save_writes=self.save_writes,
                         event=event, movie=movie, overlay_menu=False)
            if not self.legacy_state:
                state.update(draw=self.draw, title=self._world_at == math.inf,
                             loading=now < self._world_at < math.inf or bool(self.story and self.story.loading))
                if now >= self._world_at:
                    state.update(life=self.life, max_life=self.max_life)
                    if self.practice.thermometer and not state["loading"]:
                        state.update(self.practice.temperature())
            return state
        if name == "time":
            return dict(hour=self.hour, hour_held=False)
        if name == "pos":
            now = time.monotonic()
            if now < self._world_at or (self.story and self.story.loading):
                return {}
            x, y, z = self._late_position if now < self._late_until else (self.x, self.y, self.z)
            place = (f"swr:1 x={x:.2f} y={y:.2f} z={z:.2f} "
                     f"yaw={self.yaw:.1f} pitch={self.pitch:.1f} hour={self.hour:.2f}")
            stamina = self.wall.stamina if self.wall else 3000
            return dict(x=x, y=y, z=z, stamina=stamina, place=place, **self._link_fields())
        if name == "camera":
            if self.wall and self.wall.demo_left:
                raise ValueError("No world loaded")
            yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
            dx = math.sin(yaw) * math.cos(pitch)
            dy = math.sin(pitch)
            dz = math.cos(yaw) * math.cos(pitch)
            # The recorded camera sits six units behind a point 1.6 units above Link.
            return dict(x=self.x - 6 * dx, y=self.y + 1.6 - 6 * dy, z=self.z - 6 * dz,
                        dx=dx, dy=dy, dz=dz, yaw=self.yaw, pitch=self.pitch)
        if name == "input":
            data = {button: button in self.buttons for button in BUTTONS}
            data["frame"] = self.frame
            for side in ("l", "r"):
                x, y, end = self.sticks.get(side, (0, 0, None))
                data[f"{side}.x"] = x
                data[f"{side}.y"] = y
                data[f"{side}.held"] = end == math.inf
            return data
        if name == "get":
            return {args[0]: self.settings[args[0]]} if args else self.settings
        if name == "memstats":
            return {"rss_mb": 20.0, "rss_peak_mb": 20.0, "gpu_local_mb": 0.0, "gpu_host_mb": 0.0}
        if name == "threads":
            return {"main": 1000 * (time.monotonic() - self._start)}

        if name in ("press", "hold") and args[0] == "x" and "x" not in self.buttons:
            self.jump_start = self.game_frame
        if name == "set":
            key, value = args
            self.settings[key] = value
        elif name == "press":
            frames = int(args[1]) if len(args) > 1 else 3
            self.buttons[args[0]] = self.game_frame + frames
            if args[0] == "l" and not (self.story and self.story.menu):
                self.practice.active_rune = not self.practice.active_rune
            if args[0] == "a" and not self.never_world and self._world_at == math.inf:
                self._world_at = time.monotonic() + self.load_time
            return self._queued(name, button=args[0], frames=frames)
        elif name == "hold":
            if args[0] == "right":
                self.practice.quick = next((w["slot"] for w in self.practice.page("weapons") if w["equipped"]), 0)
            self.buttons[args[0]] = math.inf
            return self._queued(name, button=args[0])
        elif name == "release":
            if self.jump_start == self.game_frame and (not args or args[0] in ("x", "all")):
                self.jump_start = None  # Cancelled at the hold, before the first frame.
            if "right" in self.buttons and args and args[0] == "right":
                self.practice.select()
            if not args or args[0] == "all":
                self.sticks.clear()
                self.buttons.clear()
            else:
                self.buttons.pop(args[0], None)
            if self.story:
                self.story.movie_input()
            return self._queued(name, button=args[0] if args else "all")
        elif name == "stick":
            side, x, y, *duration = args
            frames = int(duration[0]) if duration else 0
            end = self.game_frame + frames if duration else math.inf
            x, y = float(x), float(y)
            if side == "r" and frames == 6 and x and not (self.story and self.story.menu):
                self.practice.switch(1 if x > 0 else -1)
            if not duration and x == y == 0:
                self.sticks.pop(side, None)
            else:
                if side == "l":
                    self._stick_origin = self.x, self.z
                    self._stepped_frames = self._free_frames = 0
                self.sticks[side] = (x, y, end)
            return self._queued(name, stick=side, x=x, y=y, frames=frames)
        elif name == "look":
            if args == ("status",):
                return dict(state="idle", mode="stick", yaw=self.yaw, pitch=self.pitch)
            if args == ("stop",):
                return dict(state="idle")
            if args[0] != "keep":
                self.yaw = float(args[0])
            if args[1] != "keep":
                self.pitch = float(args[1])
            if "l" in self.sticks:
                self._stick_origin = self.x, self.z
                self._stepped_frames = self._free_frames = 0
        elif name == "shot":
            if not self.draw:
                raise ValueError("Cannot take a screenshot with drawing off")
            filename, = args
            if Path(filename).name != filename:
                raise ValueError("Expected a bare filename")
            if not self.no_shot:
                self._shots.append((time.monotonic() + self.shot_delay, self.data_dir / filename))
        elif name == "exit":
            if not self.ignore_exit:
                self._done.set()
        else:
            raise ValueError(f"Unknown command {name!r}")
        return {}

    def _serve_client(self, reader, send):
        pending = bytearray()
        while not self._done.is_set():
            self._tick()
            if self.hung:
                self._done.wait(0.02)
                continue
            if not select.select([reader], [], [], 0.02)[0]:
                continue
            chunk = os.read(reader.fileno(), 65536)
            if not chunk:
                return
            pending.extend(chunk)
            while b"\n" in pending and not self.hung and not self._done.is_set():
                line, _, pending = pending.partition(b"\n")
                self._tick()
                try:
                    reply = {"ok": True, "data": self._command(*line.decode().split())}
                except (ValueError, IndexError, KeyError, TypeError) as exc:
                    reply = {"ok": False, "error": str(exc)}
                if self.hung:
                    break  # A frame-triggered hang leaves the current step unanswered.
                self.commands += 1
                send((json.dumps(reply) + "\n").encode())

    def _serve(self, listener, stdio):
        self._start = self._base_time = time.monotonic()
        if self.no_listen:
            while not self._done.wait(0.02):
                self._tick()
        elif stdio:
            os.write(1, b"ready\n")
            self._serve_client(sys.stdin, lambda data: os.write(1, data))
        else:
            with listener:
                while not self._done.is_set():
                    self._tick()
                    if select.select([listener], [], [], 0.05)[0]:
                        with listener.accept()[0] as client:
                            try:
                                client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                                self._serve_client(client, client.sendall)
                            except ConnectionError:
                                pass

    def start(self, *, background=True, stdio=False):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        listener = None
        if not stdio and not self.no_listen:
            listener = socket.create_server(("127.0.0.1", self.port))
            self.port = listener.getsockname()[1]
        if background:
            self._thread = threading.Thread(target=self._serve, args=(listener, stdio), daemon=True)
            self._thread.start()
        else:
            self._serve(listener, stdio)
        return self

    def stop(self):
        self._done.set()
        if self._thread:
            self._thread.join(timeout=1)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


if __name__ == "__main__":
    if sys.argv[1:] != ["run"]:
        sys.exit("Usage: python -m botw.fake_game run")
    FakeGame.from_env().start(background=False, stdio=os.getenv("BOTW_FAKE_STDIO") == "1")

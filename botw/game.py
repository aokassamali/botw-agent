"""One Savage Wind process and its line-oriented control connection."""

import json
import math
import os
import select
import shutil
import signal
import socket
import subprocess
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .watermap import WaterMap


class GameError(Exception):
    """A command or a game operation failed."""


class GameGone(GameError):
    """The process exited or its control connection closed."""


class GameTimeout(GameError):
    """The game did not respond or reach the requested state in time."""


_KINDS = {
    "Enemy": "enemy", "Animal": "animal", "Npc": "npc", "Weapon": "weapon",
    "Armor": "armor", "Item": "item", "Obj": "object", "FldObj": "object",
    "DgnObj": "object", "TwnObj": "object",
}


POUCH_CATEGORIES = ("weapons", "bows", "shields", "armor", "materials", "food", "key_items")


def edible(item):
    # Pouch entries expose count, not HitPointRecover. Raw ingredients
    # which only have an effect after cooking must stay out of this list.
    if item["category"] == "food":
        return True
    if item["category"] != "materials":
        return False
    name = item["name"]
    return name.startswith(("Item_Fruit_", "Item_Mushroom_", "Item_MushroomGet_", "Item_Meat_",
                            "Item_FishGet_", "Item_Fish_")) or name in {
        "Item_PlantGet_A", "Item_PlantGet_B", "Item_PlantGet_C", "Item_PlantGet_M", "Item_PlantGet_Q",
        "Item_Plant_A", "Item_Plant_B", "Item_Plant_C", "Item_Plant_M", "Item_Plant_Q",
        "Item_InsectGet_K", "Item_InsectGet_O", "Item_InsectGet_Z", "BeeHome", "Obj_BeeHome_A",
        "Item_Material_04", "Item_Material_05",
    }


def actor_kind(name: str) -> str:
    if name.startswith("Obj_Tree"):
        if name.endswith("_Trunk"):
            return "trunk"
        if name.endswith("_Stump"):
            return "stump"
        return "tree"
    prefix, sep, _ = name.partition("_")
    return _KINDS.get(prefix, "other") if sep else "other"


@dataclass
class Ground:
    """A square of world heights centred on Link. Rows increase along z, columns along x."""

    x: float
    y: float
    z: float
    n: int
    spacing: float
    heights: list[list[float | None]]
    up: float = 20.0
    down: float = 40.0
    micros: int = 0

    @classmethod
    def from_reply(cls, data):
        n = data["n"]
        flat = data.get("heights")
        if not isinstance(flat, list) or len(flat) != n * n:
            raise GameError(f"Expected {n} by {n} ground heights")
        return cls(x=data["x"], y=data["y"], z=data["z"], n=n, spacing=data["spacing"],
                   heights=[flat[k:k + n] for k in range(0, len(flat), n)],
                   up=data["up"], down=data["down"], micros=data["micros"])

    def point(self, i: int, j: int) -> tuple[float, float]:
        if not (0 <= i < self.n and 0 <= j < self.n):
            raise IndexError((i, j))
        mid = self.n // 2
        return self.x + (i - mid) * self.spacing, self.z + (j - mid) * self.spacing

    def contains(self, x: float, z: float) -> bool:
        radius = (self.n // 2) * self.spacing
        return self.x - radius <= x <= self.x + radius and self.z - radius <= z <= self.z + radius

    def height_at(self, x: float, z: float) -> float | None:
        if not self.contains(x, z):
            return None
        if self.n == 1:
            return self.heights[0][0]

        def cell(delta):
            u = min(self.n - 1, max(0, self.n // 2 + delta / self.spacing))
            i = min(int(u), self.n - 2)  # use the last cell on the far edge
            return i, u - i

        i, fx = cell(x - self.x)
        j, fz = cell(z - self.z)
        a, b = self.heights[j][i:i + 2]
        c, d = self.heights[j + 1][i:i + 2]
        if None in (a, b, c, d):
            return None
        return (1 - fz) * ((1 - fx) * a + fx * b) + fz * ((1 - fx) * c + fx * d)


@dataclass
class GameConfig:
    root: Path = field(default_factory=lambda: Path(os.getenv("BOTW_GAME_ROOT", "/root/sw")))
    app_command: list[str] | None = None
    data_dir: Path | None = None
    base_save_dir: Path | None = None
    scratch_dir: Path | None = None
    port: int = 7801
    step: int = 20
    warp: str | None = None
    weather: int | None = None
    time: float | None = None
    gpu: int | None = None
    cpus: str | list[int] | None = None
    extra_env: dict[str, str | None] = field(default_factory=dict)
    vk_driver_files: str = "/etc/vulkan/icd.d/nvidia_icd.json"
    display: bool = True
    wayland_display: str = "wl-botw"
    runtime_dir: Path | None = None
    io_timeout: float = 10
    load_io_timeout: float = 60
    stop_timeout: float = 20
    press_interval: float = 1.5
    poll_interval: float = 1
    control_stdio: bool = False  # Private command and reply pipes for FakeGame.
    draw: bool = True  # The Vulkan runtime still needs a display with drawing off.

    def __post_init__(self):
        self.root = Path(self.root).resolve()
        self.data_dir = Path(self.data_dir or self.root / "data").resolve()
        self.scratch_dir = Path(self.scratch_dir or self.root / "scratch").resolve()
        self.runtime_dir = Path(self.runtime_dir or self.scratch_dir / "xdg").resolve()
        if self.app_command is None:
            self.app_command = [str(self.root / "squashfs-root/AppRun"), "run"]
        if self.step <= 0:
            raise ValueError("step must be positive")
        if not isinstance(self.draw, bool):
            raise ValueError("draw must be a boolean")

    def environment(self, save_dir: Path) -> dict[str, str]:
        env = dict(os.environ)
        env.pop("DISPLAY", None)
        env.update(
            VK_DRIVER_FILES=self.vk_driver_files,
            SDL_VIDEO_DRIVER="wayland",
            WAYLAND_DISPLAY=self.wayland_display,
            XDG_RUNTIME_DIR=str(self.runtime_dir),
            SAVAGEWIND_DATA_ROOT=str(self.data_dir),
            SAVAGEWIND_CONTROL=str(self.port),
            SAVAGEWIND_SAVE_DIR=str(save_dir),
            SAVAGEWIND_NO_LAUNCHER="1",
            SAVAGEWIND_HIDDEN="1",
            SAVAGEWIND_NO_AUDIO="1",
            SAVAGEWIND_NO_DRAW="0" if self.draw else "1",
            SAVAGEWIND_DEBUG_FIXED_STEP=str(self.step),
        )
        for name, value in {
            "SAVAGEWIND_TEST_WARP": self.warp,
            "SAVAGEWIND_TEST_WEATHER": self.weather,
            "SAVAGEWIND_TEST_TIME": self.time,
            "SAVAGEWIND_GPU": self.gpu,
        }.items():
            if value is not None:
                env[name] = str(value)
        for key, value in self.extra_env.items():
            if value is None:
                env.pop(key, None)  # also suppress an inherited test switch
            else:
                env[key] = str(value)
        return env


def group_alive(pgid: int) -> bool:
    group = str(pgid).encode()
    with suppress(OSError):
        readable = False
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_bytes()
            except OSError:
                continue  # The process may have exited during the scan.
            readable = True
            # The command itself can contain spaces and closing parentheses.
            fields = stat.rpartition(b")")[2].split()
            if len(fields) >= 3 and fields[2] == group and fields[0] != b"Z":
                return True
        if readable:
            return False
    # /proc is missing, unmounted or unreadable.
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_group(proc):
    # The launcher can exit before its children do. Always check the group.
    if proc.poll() is not None and not group_alive(proc.pid):
        return
    with suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=2)
    deadline = time.monotonic() + 1
    while group_alive(proc.pid) and time.monotonic() < deadline:
        time.sleep(0.01)


class Compositor:
    """Shared Weston display. Only the instance that started it will stop it."""

    def __init__(self, config: GameConfig):
        self.config = config
        self.proc = None

    @staticmethod
    def _listening(path):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.25)
                probe.connect(str(path))
            return True
        except OSError:
            return False

    def start(self, timeout=20):
        c = self.config
        path = c.runtime_dir / c.wayland_display
        if not c.display:
            return
        if path.is_socket():
            if self._listening(path):
                return
            path.unlink(missing_ok=True)
            Path(f"{path}.lock").unlink(missing_ok=True)
        c.runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if c.runtime_dir.stat().st_mode & 0o777 != 0o700:
            raise GameError(f"XDG_RUNTIME_DIR must have mode 0700: {c.runtime_dir}")
        c.scratch_dir.mkdir(parents=True, exist_ok=True)
        log = c.scratch_dir / "weston.log"
        cmd = ["weston", "--backend=headless", "--renderer=gl",
               f"--socket={c.wayland_display}", "--width=1280", "--height=720",
               "--idle-time=0"]
        with log.open("wb") as out:
            self.proc = subprocess.Popen(
                cmd, env=dict(os.environ, XDG_RUNTIME_DIR=str(c.runtime_dir)),
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            )
        deadline = time.monotonic() + timeout
        try:
            while self.proc.poll() is None:
                if path.is_socket() and self._listening(path):
                    return
                if time.monotonic() >= deadline:
                    raise GameTimeout(f"Weston timed out\n{self._tail(log)}")
                time.sleep(0.05)
            raise GameGone(f"Weston exited ({self.proc.returncode})\n{self._tail(log)}")
        except BaseException:
            self.stop()
            raise

    @staticmethod
    def _tail(log):
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 4096))
            return f.read().decode(errors="replace")

    def stop(self):
        if self.proc is not None:
            with suppress(OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
                self.proc.wait(timeout=2)
            _kill_group(self.proc)
            self.proc = None


def _remaining(deadline, operation):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise GameTimeout(f"Timed out waiting for {operation}")
    return seconds


@dataclass(frozen=True)
class ReadyWait:
    events: tuple[str, ...]
    frames: int


def wait_ready(game, frames=3000, *, initial_quiet=30, dialogue=False) -> ReadyWait:
    """Hold until initial_quiet playable frames, or 30 after an event.

    With dialogue enabled, tap A through conversations while waiting to use a menu.
    """
    if type(frames) is not int or frames <= 0:
        raise ValueError("frames must be a positive integer")
    if type(initial_quiet) is not int or initial_quiet <= 0:
        raise ValueError("initial_quiet must be a positive integer")
    hold = game.step(0)
    if not hold.get("held") or not hold.get("parked"):
        raise GameError(f"Could not hold the game while waiting for input ({hold})")
    game.release()
    state = game.state()
    events = []
    quiet = 0
    for elapsed in range(frames + 1):
        if not isinstance(state.get("event"), str) or "movie" not in state or "game_menu" not in state:
            raise GameError("Waiting for input requires event, movie and game_menu in state (patch 0004)")
        event = state["event"]
        if event and (not events or events[-1] != event):
            events.append(event)
        if dialogue and event and event not in ("Demo006_0", "Demo025_0", "Demo025_2") and elapsed % 12 == 0:
            game.press("a", 3)
        if event or state["movie"] or state["game_menu"] or state.get("loading") or state.get("title"):
            quiet = 0
        elif elapsed:
            quiet += 1
            if quiet == (30 if events else initial_quiet):
                return ReadyWait(tuple(events), elapsed)
        if elapsed == frames:
            raise GameTimeout(f"Input not ready after {frames} game frames, events {events}, "
                              f"last event {event!r}, movie={state['movie']}, "
                              f"game_menu={state['game_menu']}, quiet frames={quiet}")
        # Sample each frame so a short menu or movie resets the quiet interval.
        step, state = game.ask_many(["step 1", "state"])
        if not step.get("held") or not step.get("parked") or step.get("frames") != 1:
            raise GameError(f"Lost the step hold while waiting for input ({step})")


class Game:
    def __init__(self, config: GameConfig):
        self.config = config
        self.journey = None  # Navigation memory belongs to this playthrough.
        self.tree_swing = None  # Tree and hit position, even across a budget.
        self.trunks = {}  # Fallen timber survives a change of destination or actor id.
        self.proc = None
        self.pid = None  # Retain the last group ID so cleanup can be checked after stop().
        self._socket = None
        self._reader = None
        self.save_dir = None
        self.log_path = None
        self.time_to_world = None
        self.load_wait = None
        self._from_save = False
        self._started = None

    @cached_property
    def watermap(self):
        return WaterMap(self.config.root)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.proc is not None or self._reader is not None:
            raise GameError("Stop this copy before starting it again")
        c = self.config
        self.time_to_world = None
        self.load_wait = None
        self._started = time.monotonic()
        work = c.scratch_dir / f"copy-{c.port:d}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(mode=0o700, parents=True)
        self.log_path = work / "game.log"
        self.save_dir = work / "save"
        if c.base_save_dir is None:
            self.save_dir.mkdir()
        else:
            shutil.copytree(c.base_save_dir, self.save_dir)
        self._from_save = any(self.save_dir.glob("save_0/[0-5]/game_data.sav"))
        cmd = c.app_command
        if c.cpus:
            ids = c.cpus if isinstance(c.cpus, str) else ",".join(map(str, c.cpus))
            cmd = ["taskset", "-c", ids, *cmd]
        with self.log_path.open("wb") as log:
            self.proc = subprocess.Popen(
                cmd, cwd=c.root, env=c.environment(self.save_dir), start_new_session=True,
                stdin=subprocess.PIPE if c.control_stdio else subprocess.DEVNULL,
                stdout=subprocess.PIPE if c.control_stdio else log, stderr=log, bufsize=0,
            )
        self.pid = self.proc.pid

    def _check_process(self):
        if self.proc is not None and not self.alive():
            raise GameGone(f"Game exited ({self.proc.returncode}), see {self.log_path}")

    def connect(self, timeout=180):
        if self._reader is not None:
            raise GameError("Already connected")
        deadline = time.monotonic() + timeout
        if self.config.control_stdio:
            self._reader = self.proc.stdout
            if self._receive(deadline) != b"ready\n":
                raise GameError("Unexpected control handshake")
            return
        while True:
            self._check_process()
            remaining = _remaining(deadline, "control port")
            try:
                self._socket = socket.create_connection(
                    ("127.0.0.1", self.config.port), timeout=min(remaining, 0.5)
                )
                self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._reader = self._socket
                return
            except OSError:
                self._check_process()
                time.sleep(min(0.05, _remaining(deadline, "control port")))

    def _receive(self, deadline):
        # One outstanding request. Bound the whole line, even if bytes trickle in.
        line = bytearray()
        while not line.endswith(b"\n"):
            self._check_process()
            wait = _remaining(deadline, "control reply")
            if not select.select([self._reader], [], [], wait)[0]:
                self._check_process()
                raise GameTimeout("Timed out waiting for control reply")
            chunk = os.read(self._reader.fileno(), 65536)
            if not chunk:
                raise GameGone("Control connection closed")
            line.extend(chunk)
        return bytes(line)

    def _send(self, line, timeout):
        encoded = (line + "\n").encode()
        if self._socket is not None:
            self._socket.settimeout(timeout)
            self._socket.sendall(encoded)
        else:
            self.proc.stdin.write(encoded)

    def ask(self, line: str, *, timeout=None) -> dict:
        if "\n" in line or "\r" in line:
            raise ValueError("Expected one command")
        self._check_process()
        if self._reader is None:
            raise GameGone("Control connection is closed")
        wait = self.config.io_timeout if timeout is None else timeout
        deadline = time.monotonic() + wait
        try:
            self._send(line, wait)
            raw = self._receive(deadline)
        except (TimeoutError, GameTimeout) as exc:
            # A delayed response must never be mistaken for the next reply.
            self._disconnect()
            raise GameTimeout(f"No reply to {line!r}") from exc
        except GameGone:
            self._disconnect()
            raise
        except OSError as exc:
            self._disconnect()
            raise GameGone("Control connection lost") from exc
        try:
            reply = json.loads(raw)
        except ValueError as exc:
            endpoint = "stdio" if self.config.control_stdio else f"port {self.config.port}"
            raise GameError(f"Invalid JSON reply to {line!r} ({endpoint}, pid {self.pid}): {raw[:80]!r}") from exc
        if not isinstance(reply, dict):
            raise GameError(f"Expected an object in reply to {line!r}")
        return reply

    def data(self, line: str, *, timeout=None) -> dict:
        reply = self.ask(line, timeout=timeout)
        if not reply.get("ok"):
            raise GameError(f"{line!r} failed: {reply.get('error', reply)}")
        data = reply.get("data", {})
        if not isinstance(data, dict):
            raise GameError(f"Expected an object in data for {line!r}")
        return data

    def ask_many(self, lines, *, timeout=None) -> list[dict]:
        """Send one batch and collect its replies in order under a single deadline."""
        wait = self.config.io_timeout if timeout is None else timeout
        result = self.ask_all({self: lines}, timeout=wait)[self]
        if isinstance(result, GameError):
            raise result
        return result

    @staticmethod
    def ask_all(batches, *, timeout):
        """Send one batch per game before reading any. Return replies or GameError keyed by game.

        All games share a deadline. Drain entire batches before decoding, including after
        command errors. A partial line on one connection cannot stall another connection.
        """
        lines = {}
        for game, commands in batches.items():
            if isinstance(commands, str):
                raise ValueError("Expected a sequence of commands")
            lines[game] = list(commands)
            for line in lines[game]:
                if not isinstance(line, str) or not line.strip() or "\n" in line or "\r" in line:
                    raise ValueError("Expected one nonempty command per line")

        deadline = time.monotonic() + timeout
        results, pending, buffers = {}, {}, {}

        def fail(game, error):
            pending.pop(game._reader, None)
            game._disconnect()
            results[game] = error

        for game, commands in lines.items():
            if not commands:
                results[game] = []
                continue
            try:
                game._check_process()
                if game._reader is None:
                    raise GameGone("Control connection is closed")
                game._send("\n".join(commands), timeout)
                pending[game._reader] = game
                buffers[game] = bytearray()
            except TimeoutError:
                fail(game, GameTimeout("Timed out sending control commands"))
            except (GameGone, OSError) as exc:
                fail(game, GameGone(str(exc)))

        while pending:
            wait = deadline - time.monotonic()
            ready = select.select(list(pending), [], [], wait)[0] if wait > 0 else []
            if not ready:
                for game in list(pending.values()):
                    if game.proc is not None and not game.alive():
                        fail(game, GameGone("Game exited while waiting for batch replies"))
                    else:
                        fail(game, GameTimeout("Timed out waiting for batch replies"))
                break
            for reader in ready:
                game = pending[reader]
                try:
                    chunk = os.read(reader.fileno(), 65536)
                except OSError as exc:
                    fail(game, GameGone(str(exc)))
                    continue
                if not chunk:
                    fail(game, GameGone("Control connection closed"))
                    continue
                buf = buffers[game]
                buf.extend(chunk)
                if buf.count(b"\n") < len(lines[game]):
                    continue
                del pending[reader]
                replies = buf.splitlines()
                if len(replies) != len(lines[game]):
                    fail(game, GameError("Unexpected extra control replies"))
                    continue
                try:
                    results[game] = Game._decode_many(lines[game], replies)
                except GameError as exc:
                    results[game] = exc
        return results

    @staticmethod
    def _decode_many(lines, replies):
        results = []
        for line, raw in zip(lines, replies):
            try:
                reply = json.loads(raw)
            except ValueError as exc:
                raise GameError(f"Invalid JSON reply to {line!r}") from exc
            if not isinstance(reply, dict):
                raise GameError(f"Expected an object in reply to {line!r}")
            if not reply.get("ok"):
                error = reply.get("error", reply)
                if line.startswith("step ") and "timed out" in str(error):
                    raise GameTimeout(str(error))
                raise GameError(f"{line!r} failed: {error}")
            data = reply.get("data", {})
            if not isinstance(data, dict):
                raise GameError(f"Expected an object in data for {line!r}")
            results.append(data)
        return results

    def step(self, n, *, timeout=None) -> dict:
        """Run n game frames and park at the next frame boundary. Zero just parks.

        The reply's game_frame counts simulation frames. Its frame counts
        presents, which can advance by less than n, even by zero.
        """
        if type(n) is not int or not 0 <= n <= 100000:
            raise ValueError("step must be an integer from 0 to 100000")
        if timeout is None:
            timeout = self.config.io_timeout + n * 0.25
        return self.data(f"step {n}", timeout=timeout)

    def free_run(self) -> dict:
        """Resume and return the game_frame and frame counters at release."""
        return self.data("step off")

    def step_status(self) -> dict:
        """Return held and both counters, game_frame and frame."""
        return self.data("step")

    def nearby(self, radius, limit=None, *, timeout=None) -> dict:
        """Actors within a 3D radius of Link, nearest first. Requires a step hold."""
        if type(radius) not in (int, float) or not 0 < radius <= 1000:
            raise ValueError("radius must be positive and at most 1000")
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 256):
            raise ValueError("limit must be an integer from 1 to 256")
        suffix = "" if limit is None else f" {limit}"
        data = self.data(f"nearby {radius}{suffix}", timeout=timeout)
        for actor in data["actors"]:
            actor["kind"] = actor_kind(actor["name"])
        return data

    def ground(self, n=9, spacing=1.0, up=20.0, down=40.0, *, timeout=None) -> Ground:
        """Sample vertical rays around Link at a step hold."""
        if type(n) is not int or not 1 <= n <= 33 or n % 2 == 0:
            raise ValueError("n must be an odd integer from 1 to 33")
        for name, value, low, high in (("spacing", spacing, 0.25, 16), ("up", up, 0.5, 200),
                                       ("down", down, 0.5, 400)):
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        data = self.data(f"ground {n} {spacing} {up} {down}", timeout=timeout)
        if data.get("n") != n:
            raise GameError(f"Expected {n} by {n} ground heights")
        return Ground.from_reply(data)

    @staticmethod
    def _ray_command(segments, objects):
        words = []
        for segment in segments:
            if not isinstance(segment, (tuple, list)):
                raise ValueError("Expected a segment")
            if len(segment) == 2:
                if not all(isinstance(p, (tuple, list)) and len(p) == 3 for p in segment):
                    raise ValueError("Expected two xyz endpoints")
                start, end = segment
                segment = (*start, *end)
            if len(segment) != 6 or any(type(v) not in (int, float) or not -3.4028234e38 <= v <= 3.4028234e38
                                        for v in segment):
                raise ValueError("Expected six finite float coordinates per segment")
            # Nine significant digits round-trip a guest float and fit a whole batch on one line.
            words.extend(format(v, ".9g") for v in segment)
            if len(words) > 256 * 6:
                raise ValueError("Expected 1 to 256 segments")
        n = len(words) // 6
        if not n:
            raise ValueError("Expected 1 to 256 segments")
        command = "rays objects" if objects else "rays"
        return f"{command} {n} " + " ".join(words), n

    @staticmethod
    def _ray_hits(reply, n):
        hits = reply.get("hits")
        if not isinstance(hits, list) or len(hits) != n or any(
                h is not None and (type(h) not in (float, int) or not 0 <= h <= 1) for h in hits):
            raise GameError(f"Expected {n} hit fractions or nulls")
        return hits

    def rays(self, segments, objects=False, *, timeout=None) -> list[float | None]:
        """Cast 1–256 segments at a hold. Optionally include movable objects and trees."""
        command, n = self._ray_command(segments, objects)
        return self._ray_hits(self.data(command, timeout=timeout), n)

    def ray_batch(self, segments) -> list[float | None]:
        """Send a whole visibility map in one batch of up to 256 rays per command."""
        parts = [segments[i:i + 256] for i in range(0, len(segments), 256)]
        if len(parts) <= 1 or self.config.control_stdio:
            # FakeGame's private pipes can fill in both directions if we
            # send several long lines before reading the first reply.
            return [hit for part in parts for hit in self.rays(part)]
        replies = self.ask_many([self._ray_command(part, False)[0] for part in parts])
        return [hit for reply, part in zip(replies, parts) for hit in self._ray_hits(reply, len(part))]

    def check_draw(self, state, *, require=False):
        """Old builds always draw. A comparison needs explicit proof in both runs."""
        if "draw" not in state:
            if require or not self.config.draw:
                raise GameError("No state.draw field. Drawing control requires port patch 0012")
        elif state["draw"] is not self.config.draw:
            raise GameError(f"Requested draw={self.config.draw}, got state.draw={state['draw']!r}")

    def enter_world(self, timeout=300):
        start = self._started or time.monotonic()
        deadline = time.monotonic() + timeout

        def remaining():
            return _remaining(deadline, "the world")

        def command_timeout():
            return min(remaining(), self.config.load_io_timeout)

        self.data("set vsync off", timeout=command_timeout())
        self.data("set fps 360", timeout=command_timeout())
        state = self.data("state", timeout=command_timeout())
        self.check_draw(state)
        if "title" in state and "loading" in state:
            next_press = 0
            while True:
                if state["title"] and not state["loading"]:
                    if time.monotonic() >= next_press:
                        self.data("press a 4", timeout=command_timeout())
                        next_press = time.monotonic() + 0.5
                else:
                    pos = self.pos(timeout=command_timeout())
                    if "x" in pos:
                        break
                time.sleep(min(0.25, remaining()))
                state = self.data("state", timeout=command_timeout())
        else:
            # Release builds have no title/loading indicators.
            pos = {}
            while "x" not in pos:
                for _ in range(3):
                    self.data("press a 8", timeout=command_timeout())
                    time.sleep(min(self.config.press_interval, remaining()))
                for _ in range(20):
                    time.sleep(min(self.config.poll_interval, remaining()))
                    pos = self.pos(timeout=command_timeout())
                    if "x" in pos:
                        break

        self.time_to_world = time.monotonic() - start
        if self._from_save and "event" in state:
            # Demo025_0 can start up to 48 frames after the first hold.
            self.load_wait = wait_ready(self, initial_quiet=120)
            pos = self.data("pos")
            self.free_run()
        return pos

    def launch(self, timeout=300, connect_timeout=180, *, on_start=None):
        try:
            self.start()
            if on_start is not None:
                on_start(self)
            self.connect(connect_timeout)
            self.enter_world(timeout)
            return self
        except BaseException:
            self.stop()
            raise

    def state(self):
        """Runtime state with frame (presents), game_frame and game_menu.

        Patch 0004 adds movie and event. An empty event means idle, "?" means
        an event is running but the name is unavailable. Patch 0005 adds
        save_requests (control requests dispatched) and save_writes (all save-file writes).
        Patch 0006 adds title, loading, and life/max_life in quarter hearts when known.
        Patch 0010 adds temp (air temperature at Link) and zone when readable.
        Patch 0012 adds draw (whether the runtime draws images).
        """
        return self.data("state")

    def pos(self, *, timeout=None):
        """Position and stamina, or an empty dict outside the world.

        Patch 0008 also reports raw flags, air, dash, facing_a, facing_b and known
        health fields when Link is readable. LinkState decodes these values.
        """
        reply = self.ask("pos", timeout=timeout)
        if not reply.get("ok"):
            return {}
        return reply.get("data") or {}

    def camera(self):
        return self.data("camera")

    def pouch(self):
        """Inventory in game order. Each item has a category, slot, name, raw value and equipped flag."""
        return self.data("pouch")

    def read(self):
        state = self.state()
        pos = self.pos()
        reading = dict(frame=state["frame"], pos=pos, stamina=pos.get("stamina"),
                       camera=self.camera(), in_world="x" in pos)
        for key in ("game_frame", "temp", "zone"):
            if key in state:
                reading[key] = state[key]
        return reading

    @staticmethod
    def _button(button):
        if not isinstance(button, str) or not button or any(c.isspace() for c in button):
            raise ValueError("Expected one button name")
        return button

    @staticmethod
    def _frames(frames):
        if type(frames) is not int or frames <= 0:
            raise ValueError("frames must be a positive integer")
        return frames

    def press(self, button, frames=3):
        """Press for a duration in game frames, including any without presents."""
        return self.data(f"press {self._button(button)} {self._frames(frames)}")

    def hold(self, button):
        return self.data(f"hold {self._button(button)}")

    def release(self, button="all"):
        return self.data(f"release {self._button(button)}")

    def stick(self, side, x, y, frames=None):
        """Set a stick for a duration in game frames, or until changed."""
        if side not in ("l", "r") or not (-1 <= x <= 1 and -1 <= y <= 1):
            raise ValueError("Expected stick l or r and axes in [-1, 1]")
        duration = "" if frames is None else f" {self._frames(frames)}"
        return self.data(f"stick {side} {x} {y}{duration}")

    def look(self, yaw, pitch):
        if not (math.isfinite(yaw) and math.isfinite(pitch)):
            raise ValueError("Camera angles must be finite")
        return self.data(f"look {yaw} {pitch}")

    def screenshot(self, path, timeout=10) -> Path:
        if not self.config.draw:
            raise GameError("Cannot take a screenshot with drawing off")
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = self.config.data_dir / f"shot_{uuid.uuid4().hex}.png"
        deadline = time.monotonic() + timeout
        self.data(f"shot {src.name}", timeout=timeout)
        try:
            while True:
                if src.exists():
                    # The writer may still be filling the file. Wait for IEND.
                    with src.open("rb") as f:
                        if f.read(16) == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR":
                            f.seek(-12, os.SEEK_END)
                            if f.read() == b"\0\0\0\0IEND\xaeB\x60\x82":
                                shutil.move(src, dest)
                                return dest
                self._check_process()
                if time.monotonic() >= deadline:
                    if src.exists():
                        raise GameError("Screenshot is not a complete PNG")
                    raise GameTimeout("Screenshot never appeared")
                time.sleep(0.02)
        finally:
            src.unlink(missing_ok=True)

    def _disconnect(self):
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        if self.config.control_stdio and self.proc is not None:
            self.proc.stdin.close()
            self.proc.stdout.close()
        self._reader = None

    def stop(self, *, force=False):
        self.journey = None
        self.tree_swing = None
        self.trunks = {}
        try:
            if not force and self._reader is not None:
                with suppress(OSError, ValueError, subprocess.TimeoutExpired):
                    self._send("exit", min(1, self.config.stop_timeout))
                    if self.proc is not None:
                        self.proc.wait(timeout=self.config.stop_timeout)
        finally:
            with suppress(OSError):
                self._disconnect()
            if self.proc is not None:
                _kill_group(self.proc)
                self.proc = None

    def __enter__(self):
        return self.launch()

    def __exit__(self, *exc):
        self.stop()

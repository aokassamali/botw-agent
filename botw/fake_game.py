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

from .game import GameConfig


BUTTONS = "a b x y lstick rstick l r zl zr plus minus left up right down".split()


def fake_config(root, *, port=None, extra_env=None, **options):
    """Launch the module from the game's cwd, even from an uninstalled checkout."""
    env = dict(extra_env or {})
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, os.getenv("PYTHONPATH"))))
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = port or probe.getsockname()[1]
        stdio = False
    except PermissionError:
        # Some offline runners forbid even a loopback listener.
        stdio = True
        env["BOTW_FAKE_STDIO"] = "1"
    defaults = dict(press_interval=0.02, poll_interval=0.01, io_timeout=1, stop_timeout=0.5)
    return GameConfig(
        root=root, app_command=[sys.executable, "-m", "botw.fake_game", "run"],
        port=port or 7801, display=False, control_stdio=stdio, extra_env=env,
        **(defaults | options),
    )


def _png():
    """A single opaque RGB pixel."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"\0\x38\x86\x52")) + chunk(b"IEND", b""))


class FakeGame:
    """Serve one client at a time. All durations except input counts are seconds."""

    def __init__(
        self, *, port=0, step=20, data_dir=".", save_dir=None, warp=None, hour=10.0,
        fps=120, load_time=0.04, shot_delay=0.03, never_world=False,
        hang_after=None, ignore_exit=False, exit_after=None, no_shot=False, no_listen=False,
    ):
        self.port = port
        self.step = step
        self.data_dir = Path(data_dir)
        self.save_dir = Path(save_dir) if save_dir else None
        self.warp = warp or "plateau"
        self.hour = float(hour)
        self.fps = float(fps)
        self.load_time = load_time
        self.shot_delay = shot_delay
        self.never_world = never_world
        self.hang_after = hang_after
        self.ignore_exit = ignore_exit
        self.exit_after = exit_after
        self.no_shot = no_shot
        self.no_listen = no_listen
        self.commands = 0
        self.frame = 0
        self.x = self.y = self.z = 0.0
        self.yaw = self.pitch = 0.0
        self.buttons = {}
        self.sticks = {}
        self.settings = {"vsync": "on", "fps": "60"}
        self._world_at = math.inf
        self._shots = []
        self._done = threading.Event()
        self._thread = None

    @classmethod
    def from_env(cls):
        env = os.environ
        hang_after = env.get("BOTW_FAKE_HANG_AFTER")
        exit_after = env.get("BOTW_FAKE_EXIT_AFTER")
        return cls(
            port=int(env["SAVAGEWIND_CONTROL"]),
            step=int(env.get("SAVAGEWIND_DEBUG_FIXED_STEP", 20)),
            data_dir=env.get("SAVAGEWIND_DATA_ROOT", "."),
            save_dir=env.get("SAVAGEWIND_SAVE_DIR"),
            warp=env.get("SAVAGEWIND_TEST_WARP"),
            hour=env.get("SAVAGEWIND_TEST_TIME", 10),
            fps=env.get("BOTW_FAKE_FPS", 120),
            load_time=float(env.get("BOTW_FAKE_LOAD_TIME", 0.04)),
            never_world=env.get("BOTW_FAKE_NEVER_WORLD") == "1",
            hang_after=int(hang_after) if hang_after else None,
            ignore_exit=env.get("BOTW_FAKE_IGNORE_EXIT") == "1",
            exit_after=float(exit_after) if exit_after else None,
            no_shot=env.get("BOTW_FAKE_NO_SHOT") == "1",
            no_listen=env.get("BOTW_FAKE_NO_LISTEN") == "1",
        )

    @property
    def hung(self):
        return self.hang_after is not None and self.commands >= self.hang_after

    def _tick(self):
        now = time.monotonic()
        if self.exit_after is not None and now - self._start >= self.exit_after:
            self._done.set()
        if self.hung:
            return
        previous = self.frame
        self.frame = int((now - self._start) * self.fps)
        if now >= self._world_at and "l" in self.sticks:
            x, y, end = self.sticks["l"]
            frames = min(self.frame, end) - previous
            distance = frames * 8.46 / (1.5 * self.step)
            self.x += x * distance
            self.z += y * distance
        self.sticks = {k: s for k, s in self.sticks.items() if s[2] > self.frame}
        self.buttons = {k: end for k, end in self.buttons.items() if end > self.frame}
        while self._shots and self._shots[0][0] <= now:
            _, path = self._shots.pop(0)
            path.write_bytes(_png())

    def _command(self, name, *args):
        if name == "ping":
            return {"pong": True}
        if name == "version":
            return {"version": "fake", "os": "Linux", "arch": "x86-64"}
        if name == "state":
            now = time.monotonic()
            return dict(frame=self.frame, uptime_s=now - self._start, fps=self.fps,
                        hour=self.hour, hour_held=False, game_menu=now < self._world_at,
                        overlay_menu=False)
        if name == "time":
            return dict(hour=self.hour, hour_held=False)
        if name == "pos":
            if time.monotonic() < self._world_at:
                return {}
            place = (f"swr:1 x={self.x:.2f} y={self.y:.2f} z={self.z:.2f} "
                     f"yaw={self.yaw:.1f} pitch={self.pitch:.1f} hour={self.hour:.2f}")
            return dict(x=self.x, y=self.y, z=self.z, stamina=3000, place=place)
        if name == "camera":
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

        if name == "set":
            key, value = args
            self.settings[key] = value
        elif name == "press":
            self.buttons[args[0]] = self.frame + (int(args[1]) if len(args) > 1 else 3)
            if args[0] == "a" and not self.never_world and self._world_at == math.inf:
                self._world_at = time.monotonic() + self.load_time
        elif name == "hold":
            self.buttons[args[0]] = math.inf
        elif name == "release":
            if not args or args[0] == "all":
                self.sticks.clear()
                self.buttons.clear()
            else:
                self.buttons.pop(args[0], None)
        elif name == "stick":
            side, x, y, *duration = args
            end = self.frame + int(duration[0]) if duration else math.inf
            self.sticks[side] = (float(x), float(y), end)
        elif name == "look":
            if args == ("status",):
                return dict(state="idle", mode="stick", yaw=self.yaw, pitch=self.pitch)
            self.yaw, self.pitch = map(float, args)
        elif name == "shot":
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
                self.commands += 1
                send((json.dumps(reply) + "\n").encode())

    def _serve(self, listener, stdio):
        self._start = time.monotonic()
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

"""Play the Shrine of Resurrection opening and keep whole save folders for later episodes."""

import ctypes
import json
import math
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from .game import Game, GameConfig, GameError, GameTimeout, wait_ready
from .walk import push_toward, settle, steer_toward, walk_to


START = (-1130.14, 237.38, 1914.19)
STAND = (-1124.96, 237.27, 1903.15)
TERMINAL = (-1096.05, 235.27, 1879.34)
WALL = (-1070.2, 241.3, 1845.3)
EXIT = (-1041.6, 1812.1)
OUTSIDE = (-1024.4, 1799.8)
EXIT_EVENTS = ("SDemo_D-6", "Demo318_0")
EVENT_BUDGET = 36_000


def in_cave(position):
    """Approximate the interior by a corridor along the measured opening route."""
    x, y, z = position
    if z < 1817:  # the exit event starts here
        return False
    route = (START, STAND, TERMINAL, WALL, (EXIT[0], 250.2, EXIT[1]))
    for a, b in zip(route, route[1:]):
        dx, dy, dz = (end - start for start, end in zip(a, b))
        t = min(1, max(0, ((x - a[0]) * dx + (z - a[2]) * dz) / (dx * dx + dz * dz)))
        if math.hypot(x - a[0] - t * dx, z - a[2] - t * dz) <= 13 and abs(y - a[1] - t * dy) <= 8:
            return True
    return False


def _launch(config, base, **launch_options):
    # Both the inherited environment and extra_env can override the scene on Continue.
    env = dict(config.extra_env)
    env.pop("SAVAGEWIND_SAVE_DIR", None)
    for switch in ("WARP", "TIME", "WEATHER", "FLAGS"):
        env[f"SAVAGEWIND_TEST_{switch}"] = None
    clean = replace(config, base_save_dir=base, warp=None, time=None, weather=None, extra_env=env)
    return Game(clean).launch(**launch_options)


def new_game(config: GameConfig, **launch_options) -> Game:
    """Enter the world from an empty private save directory. The caller owns the running game."""
    return _launch(config, None, **launch_options)


def _step(game, frames):
    reply = game.step(frames)
    if not reply.get("held") or not reply.get("parked") or reply.get("frames") != frames:
        raise GameError(f"Lost the step hold after {frames} frames ({reply})")
    return reply["game_frame"]


def _state(game):
    state = game.state()
    if not isinstance(state.get("event"), str) or "movie" not in state:
        raise GameError("Missing event or movie in state, apply patch 0004")
    return state


def _xyz(pos):
    if not all(math.isfinite(pos.get(k, math.nan)) for k in ("x", "y", "z")):
        raise GameError(f"Invalid position {pos}")
    return pos["x"], pos["y"], pos["z"]


def _expect(pos, target, tolerance):
    point = _xyz(pos)
    if math.dist(point, target) > tolerance:
        raise GameError(f"Expected {target} within {tolerance} units, saw {point}")


def _actor(game, name, expected, tolerance=3):
    actors = game.nearby(50, limit=256)["actors"]
    matches = [a for a in actors if a["name"] == name]
    if not matches:
        seen = ", ".join(a["name"] for a in actors[:10]) or "no actors"
        raise GameError(f"Missing {name} near {expected}, saw {seen}")
    actor = min(matches, key=lambda a: math.dist(_xyz(a), expected))
    try:
        _expect(actor, expected, tolerance)
    except GameError as exc:
        raise GameError(f"{name} {exc}") from exc
    return actor["x"], actor["z"]


def advance_event(game, timeout_frames=EVENT_BUDGET):
    """Advance dialogues and return the events seen, including transitions between them."""
    seen = []
    elapsed = quiet = 0
    while True:
        event = _state(game)["event"]
        if event:
            if not seen or seen[-1] != event:
                seen.append(event)
            quiet = 0
        elif quiet >= 30:
            return seen
        if elapsed >= timeout_frames:
            raise GameTimeout(f"Event did not finish in {elapsed} frames, last event {event!r}, saw {seen}")
        if event:
            game.press("a", 3)
            stride = min(12, timeout_frames - elapsed)
        else:
            # Sample every quiet frame so a short transition can't masquerade as the end.
            quiet += 1
            stride = 1
        _step(game, stride)
        elapsed += stride


def _walk(game, point, **options):
    pos = walk_to(game, *point, **options)
    if pos is None:
        raise GameError(f"Blocked walking to {point} at {_xyz(game.pos())}")
    return pos


def _interact(game, approach, target, frames, expected, log):
    for attempt, length in enumerate((frames, frames - 2, frames + 1, frames - 3), 1):
        _walk(game, approach, arrival=0.4)
        pos = push_toward(game, *target, length)
        log(f"  {expected} attempt {attempt} from {_xyz(pos)}, facing {target} after {length} frames")
        game.press("a", 3)
        for _ in range(10):
            _step(game, 3)
            event = _state(game)["event"]
            if event == expected:
                advance_event(game)
                return
            if event and event != "?":
                raise GameError(f"Expected {expected}, saw {event!r} at {_xyz(game.pos())}")
        if event:
            break
    raise GameError(f"Expected {expected} after pressing A, saw {event!r} at {_xyz(game.pos())}")


def _climb(game, log):
    foot = game.pos()
    for attempt in range(1, 4):
        if attempt > 1:
            push_toward(game, *EXIT, 6, reverse=True)
            _walk(game, (foot["x"], foot["z"]))
        start = game.pos()
        log(f"  Climb attempt {attempt} from {_xyz(start)}")
        steer_toward(game, *EXIT)
        try:
            _step(game, 4)
            game.press("x", 3)
            for elapsed in range(4, 401, 4):
                _step(game, 4)
                event = _state(game)["event"]
                pos = game.pos()
                if event in EXIT_EVENTS or pos["y"] > 249:
                    return
                if event:
                    raise GameError(f"Unexpected event {event!r} at {_xyz(pos)}")
                if elapsed >= 40 and pos["y"] < start["y"] + 0.25:
                    break
        finally:
            game.stick("l", 0, 0)
    raise GameError(f"Climb failed after three attempts at {_xyz(game.pos())}")


def _exit_events(game):
    try:
        for _ in range(60):
            event = _state(game)["event"]
            if event:
                break
            steer_toward(game, *EXIT)
            _step(game, 4)
    finally:
        game.stick("l", 0, 0)
    seen = advance_event(game)
    if not any(name in seen for name in EXIT_EVENTS):
        raise GameError(f"Expected one of {EXIT_EVENTS}, saw {seen} at {_xyz(game.pos())}")


def _outside(game):
    state = _state(game)
    point = _xyz(game.pos())
    if (state["event"] or state["movie"] or state["game_menu"] or point[1] <= 249
            or math.dist(point[::2], OUTSIDE) > 15):
        raise GameError(f"Expected free movement outside near {OUTSIDE}, saw {point} and {state}")
    return point


def _free_movement(game):
    origin = _outside(game)
    game.stick("l", 0, 1)
    try:
        for _ in range(30):
            _step(game, 2)
            if math.dist(_xyz(game.pos())[::2], origin[::2]) >= 2:
                break
    finally:
        game.stick("l", 0, 0)
    settle(game)
    end = _outside(game)
    if math.dist(end[::2], origin[::2]) < 2:
        raise GameError(f"Expected a two-unit walk from {origin}, stopped at {end}")


def play_opening(game: Game, log=None):
    """Play from the cave start through the exit events. Leave Link still and the game held."""
    log = log or (lambda message: None)

    @contextmanager
    def stage(name):
        log(f"Starting {name}")
        try:
            start = _step(game, 0)
            yield
            end = game.step_status()["game_frame"]
            log(f"{name} completed in {end - start} game frames at {_xyz(game.pos())}")
        except GameError as exc:
            raise GameError(f"{name} failed — {exc}") from exc

    with stage("Cave start"):
        # The cave position can appear before the intro starts. A slow launch can also
        # miss the whole intro, so accept an idle start only after 600 quiet frames.
        game.release()
        event = _state(game)["event"]
        for _ in range(600):
            if event:
                break
            _step(game, 1)
            event = _state(game)["event"]
        if event not in ("", "Demo102_0", "?"):
            raise GameError(f"Expected Demo102_0 or an idle start, saw {event!r}")
        if event:
            advance_event(game)
        _expect(game.pos(), START, 3)
        stand = _actor(game, "Obj_DRStoneStand", STAND)

    with stage("Pedestal"):
        _actor(game, "Obj_StartPointShutter", (-1118.54, 237.44, 1900.10))
        _interact(game, (-1126.3, 1905.0), stand, 6, "Obj_DRStone_A_01", log)
        _actor(game, "Item_Conductor", _xyz(game.pos()), 5)

    with stage("Terminal"):
        for point in ((-1116.5, 1899.2), (-1104.0, 1887.0)):
            _walk(game, point, arrival=1.5)
        terminal = _actor(game, "FldObj_Terminal_A_01", TERMINAL)
        _actor(game, "Obj_StartPointShutter_B", (-1096.76, 235.37, 1873.20))
        _interact(game, (-1097.6, 1881.0), terminal, 8, "Demo701_0", log)
        _expect(game.pos(), (-1099.6, 235.4, 1877.1), 5)

    with stage("Stairs"):
        if walk_to(game, *EXIT) is not None:
            raise GameError(f"Expected a wall near {WALL}, reached {_xyz(game.pos())}")
        _expect(game.pos(), WALL, 6)

    with stage("Wall"):
        _climb(game, log)

    with stage("Exit events"):
        _exit_events(game)
        _outside(game)

    with stage("Free movement"):
        _free_movement(game)


# Menus can advance VFR twice per present. Allow the full transition between button edges.
MENU_FRAMES = 240
PUSH_FRAMES = 60
DEATH_EVENT = "Demo006_0"
LOAD_EVENTS = ("Demo025_0", "Demo025_2")


def _menu_press(game, button):
    game.press(button, 4)
    _step(game, MENU_FRAMES)
    return _state(game)["game_menu"]


def _menu_push(game, direction):
    game.stick("l", 0, direction, 4)
    _step(game, PUSH_FRAMES)


def _system_save_row(game):
    """Reach System > Save from any remembered tab, row or cursor state."""
    for _ in range(4):
        if _menu_press(game, "plus"):
            break
        _step(game, 300 - MENU_FRAMES)
        if _state(game)["event"]:
            advance_event(game)
    else:
        return False
    if not (_menu_press(game, "r") and _menu_press(game, "r")):
        return False
    for _ in range(6):
        _menu_push(game, 1)
    return _state(game)["game_menu"]


def _close_menu(game):
    for _ in range(8):
        if not _state(game)["game_menu"]:
            return
        _menu_press(game, "b")
    if _state(game)["game_menu"]:
        raise GameError("Save menu still open after eight B presses")


def _wait_for_load(game, before, *, death=False, on_step=None):
    """Step through the transition in strides, then check every frame before returning control."""
    seen = False
    budget = 6000 if death else 3600
    for elapsed in range(0, budget, 60):
        state = _state(game)
        event = state["event"]
        seen = seen or event in LOAD_EVENTS
        loading = state.get("loading") or state.get("title")
        if not (loading or event or state["movie"] or state["game_menu"]) and state.get("life", 1) > 0:
            pos = game.pos()
            if pos and (seen or (before is not None and math.dist(_xyz(pos), before) > 0.25)):
                wait = wait_ready(game, initial_quiet=120)
                state = _state(game)
                if state.get("life", 1) <= 0 or not game.pos():
                    raise GameError(f"Load ended without a playable Link ({state})")
                if on_step:
                    on_step(wait.frames, pressed=False, ready=True)
                return True
        pressed = False
        if not seen and not loading:
            if death and event in (DEATH_EVENT, ""):
                # The screen may outlast the death event. Keep tapping through its animation.
                game.press("a", 4)
                pressed = True
            elif not death and state["game_menu"] and elapsed >= 2 * MENU_FRAMES:
                break  # Still in the dialog two transitions after confirming.
        _step(game, 60)
        if on_step:
            on_step(60, pressed=pressed, ready=False)
    if seen:
        raise GameTimeout(f"Load did not finish in {budget} game frames ({state})")
    return False


def reload(game: Game):
    """Load the newest slot through System > Load. Return held and ready for input."""
    game.journey = game.tree_swing = None
    game.trunks = {}
    for _ in range(2):
        _step(game, 0)
        game.release()
        _close_menu(game)
        wait_ready(game, EVENT_BUDGET, dialogue=True)
        before = _xyz(game.pos())
        if _system_save_row(game):
            _menu_push(game, -1)
            if _menu_press(game, "a") and _menu_press(game, "a"):
                _menu_push(game, 1)
                game.press("a", 4)
                # Watch the first transition as well. Demo025_2 can start immediately.
                if _wait_for_load(game, before):
                    return
        _close_menu(game)
    raise GameError("Reload failed after two attempts — no load event or position change")


def continue_after_death(game: Game, *, on_step=None):
    """Accept Continue and leave the new world held.

    Optional on_step(frames, pressed=..., ready=...) records each tap or wait, including
    the final wait for input. The callback runs at the resulting hold.
    """
    _step(game, 0)
    event = _state(game)["event"]
    if event != DEATH_EVENT:
        raise GameError(f"Continue requires {DEATH_EVENT}, saw {event!r}")
    game.journey = game.tree_swing = None
    game.trunks = {}
    game.release()
    pos = game.pos()
    if not _wait_for_load(game, _xyz(pos) if pos else None, death=True, on_step=on_step):
        raise GameTimeout("Continue failed — no load after 6000 game frames")


def autosave(game: Game, enabled: bool | None = None) -> bool | None:
    """Read the in-memory switch, or set and verify it. Older builds may lack the query."""
    command = "autosave" if enabled is None else ("autosave on" if enabled else "autosave off")
    reply = game.ask(command)
    if not reply.get("ok"):
        error = reply.get("error", "")
        if enabled is None and "unknown command" in error.lower():
            return None
        raise GameError(f"{command} failed — {error}")
    data = reply["data"]
    value = data.get("enabled") if data["found"] else None
    if enabled is not None and value is not enabled:
        raise GameError(f"Could not set {command} ({data})")
    return value


@contextmanager
def _allow_save_request(game):
    restore = autosave(game) is False
    if restore:
        autosave(game, True)
    try:
        yield
    finally:
        if restore:
            autosave(game, False)


def _slots(game):
    stamps = {}
    for index in range(6):
        slot = game.save_dir / "save_0" / str(index)
        try:
            stat = (slot / "game_data.sav").stat()
        except FileNotFoundError:
            continue
        if stat.st_size:
            stamps[slot] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return stamps


def _wait_for_slot(game, before, timeout_frames, *, writes=None):
    remaining = timeout_frames
    previous = {}
    stable = 0
    while remaining > 0:
        stride = min(10, remaining)
        _step(game, stride)
        remaining -= stride
        changes = {slot: stamp for slot, stamp in _slots(game).items() if before.get(slot) != stamp}
        stable = stable + stride if changes and changes == previous else 0
        if stable >= 40 and (writes is None or _state(game)["save_writes"] > writes):
            # An overwrite of an existing slot is just as valid as a newly created one.
            slot = max(changes, key=lambda p: changes[p][2])
            return slot, changes[slot]
        previous = changes
    return None


class _RequestFailed(GameError):
    """The save command is unavailable or the game did not act on it."""


def _request_save(game, timeout_frames):
    for _ in range(2):
        state = _state(game)
        if "save_writes" not in state:
            raise _RequestFailed("Save command unavailable, missing save_writes in state (patch 0005)")
        before = _slots(game)
        reply = game.ask("save")
        if not reply.get("ok"):
            error = reply.get("error", "")
            if "unknown command" in error.lower():
                raise _RequestFailed(error)
            raise GameError(f"Save command failed — {error}")
        if not reply["data"]["available"]:
            raise _RequestFailed("Autosave sites unavailable for this game version")
        written = _wait_for_slot(game, before, timeout_frames, writes=state["save_writes"])
        if written:
            return written[0]
    state = _state(game)
    raise _RequestFailed(f"No verified save after two requests of {timeout_frames} frames each "
                         f"(save_requests={state['save_requests']}, save_writes={state['save_writes']})")


def _menu_save(game, timeout_frames):
    for _ in range(2):
        try:
            if not _system_save_row(game):
                reason = "Could not open System"
                continue
            if not _menu_press(game, "a"):
                reason = "menu closed before confirmation"
                continue
            _menu_push(game, 1)
            # Ignore the opening autosaves, including any that finished while opening the menu.
            before = _slots(game)
            _menu_press(game, "a")
            written = _wait_for_slot(game, before, timeout_frames)
        finally:
            _close_menu(game)
        if written:
            slot, stamp = written
            if _slots(game).get(slot) == stamp:
                return slot
            reason = f"slot {slot.name} changed again while closing the menu"
        else:
            reason = f"no stable game_data.sav change within {timeout_frames} frames"
    raise GameError(f"Save failed after two attempts — {reason}")


def save_now(game: Game, timeout_frames=600, *, method="auto", details=None) -> Path:
    """Wait for input, save, and leave the game held. Return the verified slot directory.

    Auto tries two direct requests before using the menu. timeout_frames is the write
    budget per attempt. Optional details records the method used and total game frames.
    """
    if type(timeout_frames) is not int or timeout_frames <= 0:
        raise ValueError("timeout_frames must be a positive integer")
    if method not in ("auto", "request", "menu"):
        raise ValueError("method must be auto, request or menu")
    if method == "request" or game.state().get("event") in LOAD_EVENTS:
        ready = wait_ready(game)
    else:
        # Auto may need the menu as well. A conversation can outlast the normal load budget.
        ready = wait_ready(game, EVENT_BUDGET, dialogue=True)
    if details is not None:
        start = game.step_status()["game_frame"] - ready.frames
    if method != "menu":
        try:
            with _allow_save_request(game):
                slot = _request_save(game, timeout_frames)
            method = "request"
        except _RequestFailed as exc:
            if method == "request":
                raise
            if details is not None:
                details["fallback"] = str(exc)
            method = "menu"
            wait_ready(game, EVENT_BUDGET, dialogue=True)
    if method == "menu":
        slot = _menu_save(game, timeout_frames)
    if details is not None:
        details.update(method=method, frames=game.step_status()["game_frame"] - start)
    return slot


@dataclass(frozen=True)
class PoolEntry:
    name: str
    path: Path
    meta: dict

    @property
    def save_dir(self):
        return self.path / "save"


def _exchange(first, second):
    """Linux can atomically swap two populated directories, preserving the old one on failure."""
    libc = ctypes.CDLL(None, use_errno=True)
    at_fdcwd, rename_exchange = -100, 2
    if libc.renameat2(at_fdcwd, os.fsencode(first), at_fdcwd, os.fsencode(second), rename_exchange):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


class SavePool:
    """Named snapshots of complete save trees. Keep the pool outside the per-launch working folder."""

    def __init__(self, root=None):
        self.root = Path(root if root is not None else GameConfig().root / "pool")

    def _path(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError(f"Invalid save pool name {name!r}")
        path = self.root / name
        if path.is_symlink():
            raise ValueError(f"Save pool entry {name!r} is a symbolic link")
        return path

    def check_available(self, name) -> Path:
        path = self._path(name)
        if path.exists():
            raise FileExistsError(f"Save pool entry {name!r} already exists")
        return path

    def names(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir()
                      if re.fullmatch(r"[A-Za-z0-9_.-]+", p.name) and not p.is_symlink()
                      and (p / "meta.json").is_file() and (p / "save").is_dir())

    def entry(self, name) -> PoolEntry:
        path = self._path(name)
        if not (path / "save").is_dir() or (path / "save").is_symlink():
            raise FileNotFoundError(f"No complete save pool entry {name!r}")
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta["name"] != name:
            raise GameError(f"Mismatched metadata for save pool entry {name!r}")
        return PoolEntry(name, path, meta)

    def add(self, game: Game, name: str, *, replace=False, **meta) -> PoolEntry:
        """Publish a complete copy with one rename. Extra metadata lives alongside the measured fields."""
        path = self._path(name) if replace else self.check_available(name)
        pos = _xyz(game.pos())
        info = dict(meta, name=name, created=datetime.now(timezone.utc).isoformat(),
                    position=dict(zip("xyz", pos)), hour=game.state().get("hour"))
        return self._publish(game.save_dir, path, info, replace)

    def copy_from(self, entry: PoolEntry, name: str) -> PoolEntry:
        """Copy a verified snapshot into this pool without another launch."""
        return self._publish(entry.save_dir, self.check_available(name), dict(entry.meta, name=name), False)

    def _publish(self, source, path, info, replace):
        if self.root.resolve().is_relative_to(source.resolve()):
            raise ValueError("The pool cannot be inside the save directory")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        # '+' cannot occur in a pool name. Even after a crash, staging folders never appear in names().
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".stage+") as tmp:
            staged = Path(tmp) / "entry"
            staged.mkdir(mode=0o700)
            shutil.copytree(source, staged / "save")
            (staged / "meta.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            if replace and path.exists():
                self.entry(path.name)  # Never replace an unrelated directory.
                _exchange(staged, path)
            else:
                staged.rename(path)
        return self.entry(path.name)

    def start(self, name, config: GameConfig, **launch_options) -> Game:
        """Launch a private copy, wait through the load event and return ready for input."""
        game = _launch(config, self.entry(name).save_dir, **launch_options)
        if game.load_wait is None:
            game.stop()
            raise GameError("Pool restore requires a save slot and event reporting (patch 0004)")
        return game

    def remove(self, name):
        entry = self.entry(name)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".remove+") as tmp:
            entry.path.rename(Path(tmp) / "entry")

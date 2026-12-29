"""Step independent, held games together. Only launches and resets use worker threads."""

import math
import os
import signal
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from .game import Compositor, Game, GameConfig, GameError, GameGone, GameTimeout, group_alive
from .saves import DEATH_EVENT, SavePool, continue_after_death, reload


_BUTTONS = frozenset("a b x y lstick rstick l r zl zr plus minus left up right down".split())


@dataclass(frozen=True)
class Start:
    """Use a named pool entry, or the config's scene switches and optional alternate base save."""

    pool_entry: str | None = None
    base_save_dir: Path | None = None
    extra_env: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.pool_entry is not None and self.base_save_dir is not None:
            raise ValueError("Choose a pool entry or a base save")


@dataclass(frozen=True)
class Action:
    """Both sticks and the complete set of buttons to hold during this action."""

    left: tuple[float, float] = (0, 0)
    right: tuple[float, float] = (0, 0)
    buttons: frozenset[str] = frozenset()

    def __post_init__(self):
        for name in ("left", "right"):
            axes = tuple(getattr(self, name))
            if len(axes) != 2 or any(not -1 <= value <= 1 for value in axes):
                raise ValueError(f"{name} must have two axes in [-1, 1]")
            object.__setattr__(self, name, axes)
        buttons = frozenset(self.buttons)
        if not buttons <= _BUTTONS:
            raise ValueError(f"Unknown buttons {buttons - _BUTTONS}")
        object.__setattr__(self, "buttons", buttons)

    def commands(self, held):
        return [*(f"release {key}" for key in sorted(held - self.buttons)),
                *(f"hold {key}" for key in sorted(self.buttons - held)),
                f"stick l {self.left[0]} {self.left[1]}", f"stick r {self.right[0]} {self.right[1]}"]


@dataclass(frozen=True)
class Observer:
    """Read commands at a hold. decode receives their data objects in the same order.

    The supervisor also reads state if omitted. For example, to return just the position,
    pass Observer(("pos",), lambda replies: replies[0]).
    """

    commands: tuple[str, ...]
    decode: Callable[..., object]
    # Stateful observers opt in to index, step (frames/second) and reset keyword arguments.
    contextual: bool = False


@dataclass
class StepResult:
    obs: object
    done: bool
    reason: str | None
    ready: bool
    info: dict


class CopyFailed(GameError):
    """Restart attempts for one copy were exhausted. Other copies remain usable."""

    def __init__(self, index, error):
        self.index = index
        super().__init__(f"Copy {index} failed to start: {error}")


@dataclass
class _Reset:
    cause: str | None
    kind: str
    seconds: float
    data: list | None
    errors: list
    fallback: str | None = None


@dataclass
class _Copy:
    index: int
    config: GameConfig
    game: Game | None = None
    start: Start | None = None
    future: Future | None = None
    failed: str | None = None
    reported: bool = False
    episode: int = -1
    frames: int = 0
    game_frame: int = 0
    total_frames: int = 0
    held: frozenset = frozenset()
    obs: object = None
    episodes: Counter = field(default_factory=Counter)
    restarts: Counter = field(default_factory=Counter)
    resets: Counter = field(default_factory=Counter)
    reset_times: list = field(default_factory=list)
    reset_started: float | None = None
    launch_failures: int = 0
    pids: list = field(default_factory=list)

    @property
    def ready(self):
        return self.future is None and self.failed is None and self.game is not None

    def info(self):
        return dict(index=self.index, episode=self.episode, frames=self.frames, total_frames=self.total_frames,
                    episodes=dict(self.episodes), restarts=dict(self.restarts), resets=dict(self.resets),
                    launch_failures=self.launch_failures,
                    failed=self.failed, discard=False)


def _affinity(config, copies, per_copy):
    if per_copy is None:
        return [config.cpus] * copies
    if not isinstance(per_copy, int):
        groups = list(per_copy)
        if len(groups) != copies:
            raise ValueError("Give one CPU set per copy")
        return groups
    cpus = config.cpus or sorted(os.sched_getaffinity(0))
    if isinstance(cpus, str):
        expanded = []
        for part in cpus.split(","):
            first, _, last = part.partition("-")
            expanded.extend(range(int(first), int(last or first) + 1))
        cpus = expanded
    if per_copy <= 0 or per_copy * copies > len(cpus):
        raise ValueError("Need enough CPUs for each copy")
    return [cpus[i * per_copy:(i + 1) * per_copy] for i in range(copies)]


class VecEnv:
    """One caller owns the environment. Copy and episode indices start at zero.

    A list of starts assigns entries by copy index, cycling if shorter than the copy count.
    A callable selects once per episode, including after a loss. Terminal observations
    are ready. Lost episodes have done=True, ready=False and info["discard"]=True.
    While resetting, a copy returns no observation and ignores actions unless wait=True.
    By default the same start reuses the process, with autosaves disabled after each load
    so the newest slot stays fixed. reset="restart" always launches a fresh process.
    """

    def __init__(self, config: GameConfig, copies=3, start=Start(), action_frames=4, episode_frames=2400,
                 observe=None, task=None, *, cpus_per_copy=None, step_timeout=10, restart_attempts=3,
                 restart_backoff=0.25, launch_timeout=300, reset="reload", autosave=False):
        for name, value in (("copies", copies), ("action_frames", action_frames),
                            ("episode_frames", episode_frames), ("restart_attempts", restart_attempts)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if action_frames > 100000 or not 1 <= config.port <= 65536 - copies:
            raise ValueError("Invalid action length or port range")
        if not all(math.isfinite(t) and t > 0 for t in (step_timeout, launch_timeout)):
            raise ValueError("Timeouts must be positive")
        if restart_backoff < 0 or not math.isfinite(restart_backoff):
            raise ValueError("Invalid restart backoff")
        if reset not in ("reload", "restart"):
            raise ValueError("reset must be reload or restart")
        self.reset_mode = reset
        self.autosave = autosave
        if not callable(start) and not isinstance(start, Start):
            starts = list(start)
            if not starts or not all(isinstance(s, Start) for s in starts):
                raise ValueError("Expected a nonempty list of starts")
            start = lambda i, episode: starts[i % len(starts)]
        self.start = start
        self.action_frames = action_frames
        self.episode_frames = episode_frames
        self.task = task
        self.step_timeout = step_timeout
        self.launch_timeout = launch_timeout
        self.restart_attempts = restart_attempts
        self.restart_backoff = restart_backoff
        self.pool = SavePool(config.root / "pool")
        self.display = Compositor(config)
        self.copies = copies
        groups = _affinity(config, copies, cpus_per_copy)
        self._slots = [_Copy(i, replace(config, port=config.port + i, cpus=groups[i])) for i in range(copies)]
        default = ("pos", "camera", "state")
        self.observe = observe if observe is not None else Observer(default, lambda data: dict(zip(default, data)))
        commands = self.observe.commands
        self._commands = list(commands() if callable(commands) else commands)
        self._obs_count = len(self._commands)
        if "state" not in self._commands:
            self._commands.append("state")
        self._state_index = self._commands.index("state")
        self._closing = threading.Event()
        self._workers = ThreadPoolExecutor(max_workers=copies, thread_name_prefix="game-start")
        self._started = None
        self._elapsed = None
        self.leftover_processes = []

    @property
    def games(self):
        """The currently held games, with None for copies that cannot accept input."""
        return [s.game if s.ready and not self._closing.is_set() else None for s in self._slots]

    @property
    def pids(self):
        """For memory sampling, include processes still launching or reloading."""
        return [s.game.pid if s.game else None for s in self._slots]

    def _schedule(self, slot, cause):
        slot.episode += 1
        slot.frames = 0
        slot.held = frozenset()
        slot.obs = slot.failed = None
        slot.reported = False
        start = self.start(slot.index, slot.episode) if callable(self.start) else self.start
        if not isinstance(start, Start):
            raise TypeError("The start selector must return a Start")
        kind = "restart"
        if self.reset_mode == "reload" and slot.ready and start == slot.start:
            if cause in ("time", "success"):
                kind = "reload"
            elif cause == "death":
                kind = "continue"
        slot.start = replace(start, extra_env=dict(start.extra_env))
        if cause and kind == "restart":
            slot.restarts[cause] += 1
        slot.reset_started = time.monotonic()
        slot.future = self._workers.submit(self._reset_copy, slot, cause, kind)

    def _initial_observation(self, game):
        commands = ["step 0", "release all"]
        if not self.autosave:
            commands.append("autosave off")
        replies = game.ask_many([*commands, *self._commands], timeout=self.step_timeout)
        if not self.autosave and (not replies[2].get("found") or replies[2].get("enabled") is not False):
            raise GameError(f"Could not disable autosaves ({replies[2]})")
        data = replies[len(commands):]
        self._check_step(replies[0], data, 0, replies[0]["game_frame"])
        return data

    def _reset_copy(self, slot, cause, kind):
        begin = slot.reset_started
        start = slot.start
        fallback = None
        if kind != "restart":
            try:
                if kind == "continue":
                    continue_after_death(slot.game)
                else:
                    reload(slot.game)
                data = self._initial_observation(slot.game)
                return _Reset(cause, kind, time.monotonic() - begin, data, [])
            except (GameError, OSError) as exc:
                fallback = str(exc)

        # The worker owns this game until the future completes. Publish its handle
        # immediately so close() can interrupt even a blocked handshake or load.
        def launched(game):
            slot.game = game
            slot.pids.append(game.pid)
            if self._closing.is_set():
                raise GameGone("Environment closed")

        if slot.game is not None:
            slot.game.stop(force=fallback is not None or cause in ("hang", "crash", "error"))
        options = dict(on_start=launched, timeout=self.launch_timeout, connect_timeout=min(180, self.launch_timeout))
        errors = []
        for attempt in range(self.restart_attempts):
            if attempt and self._closing.wait(self.restart_backoff * 2 ** (attempt - 1)):
                break
            if self._closing.is_set():
                break
            env = slot.config.extra_env | start.extra_env
            # GameConfig assigns these per copy. A scene must never redirect them to a shared instance.
            env.pop("SAVAGEWIND_CONTROL", None)
            env.pop("SAVAGEWIND_SAVE_DIR", None)
            env.update(BOTW_COPY_INDEX=str(slot.index), BOTW_EPISODE=str(slot.episode),
                       BOTW_LAUNCH_ATTEMPT=str(attempt))
            cfg = replace(slot.config, extra_env=env)
            try:
                if start.pool_entry is not None:
                    game = self.pool.start(start.pool_entry, cfg, **options)
                else:
                    if start.base_save_dir is not None:
                        cfg.base_save_dir = start.base_save_dir
                    game = Game(cfg).launch(**options)
                data = self._initial_observation(game)
                return _Reset(cause, "restart", time.monotonic() - begin, data, errors, fallback)
            except Exception as exc:
                if slot.game is not None:
                    slot.game.stop(force=True)
                errors.append(str(exc))
        return _Reset(cause, "restart", time.monotonic() - begin, None, errors, fallback)

    def _decode(self, slot, data, *, reset):
        replies = data[:self._obs_count]
        if getattr(self.observe, "contextual", False):
            return self.observe.decode(replies, index=slot.index, step=slot.config.step, reset=reset)
        return self.observe.decode(replies)

    def _collect(self, wait=False, *, raise_errors=True):
        failure = None
        for s in self._slots:
            if s.future is not None and (wait or s.future.done()):
                reset = s.future.result()
                data = reset.data
                s.future = None
                s.reset_started = None
                s.launch_failures += len(reset.errors)
                if reset.cause:
                    if reset.fallback is not None:
                        s.restarts[reset.cause] += 1
                    s.resets[reset.kind] += 1
                    s.reset_times.append(dict(index=s.index, episode=s.episode, cause=reset.cause, kind=reset.kind,
                                              seconds=reset.seconds, fallback=reset.fallback, ok=data is not None,
                                              attempts=len(reset.errors) + int(data is not None)))
                if data is None:
                    s.failed = reset.errors[-1] if reset.errors else "Launch cancelled"
                else:
                    s.game_frame = data[self._state_index]["game_frame"]
                    s.obs = self._decode(s, data, reset=True)
            if s.failed and (wait or not s.reported) and failure is None:
                failure = s
        if failure and raise_errors:
            failure.reported = True
            raise CopyFailed(failure.index, failure.failed)

    def reset(self, *, wait=True):
        """Launch in parallel. With wait=False, poll() for the initial holds."""
        if self._closing.is_set():
            raise GameError("Environment closed")
        if self._started is None:
            self.display.start()
        else:
            self._collect(wait=True, raise_errors=False)
        for s in self._slots:
            self._schedule(s, "reset" if s.episode >= 0 else None)
        try:
            self._collect(wait=wait)
        finally:
            if self._started is None:
                self._started = time.monotonic()
        return [s.obs for s in self._slots]

    def poll(self):
        """Current holds without advancing or waiting. Pending copies return None."""
        self._check_running()
        self._collect()
        return [s.obs if s.ready else None for s in self._slots]

    def wait_ready(self):
        """Wait for all pending resets and return observations without advancing any game."""
        self._check_running()
        self._collect(wait=True)
        return [s.obs for s in self._slots]

    def _check_running(self):
        if self._closing.is_set() or self._started is None:
            raise GameError("Call reset on an open environment first")

    def _check_step(self, step, data, frames, expected):
        state = data[self._state_index]
        if (not step.get("held") or not step.get("parked") or step.get("frames") != frames
                or step.get("game_frame") != expected or state.get("game_frame") != expected):
            raise GameError(f"Unexpected step reply {step}, expected game frame {expected}")

    def step(self, actions, *, wait=False):
        """Send ready actions together. wait=True waits for restarts before dispatch.

        A None action leaves a copy parked even if its reset finished since poll().
        """
        self._check_running()
        actions = list(actions)
        if len(actions) != self.copies:
            raise ValueError("Give one action per copy")
        self._collect(wait)
        batches = {}
        for s, action in zip(self._slots, actions):
            if s.ready and action is not None:
                if not isinstance(action, Action):
                    raise TypeError(f"Expected an Action for copy {s.index}")
                n = min(self.action_frames, self.episode_frames - s.frames)
                batches[s.game] = [*action.commands(s.held), f"step {n}", *self._commands]
        replies = Game.ask_all(batches, timeout=self.step_timeout)
        results = []
        for s, action in zip(self._slots, actions):
            if not s.ready or action is None:
                results.append(StepResult(s.obs, False, None, s.ready, s.info()))
                continue
            response = replies[s.game]
            n = min(self.action_frames, self.episode_frames - s.frames)
            try:
                if isinstance(response, GameError):
                    raise response
                data = response[-len(self._commands):]
                self._check_step(response[-len(self._commands) - 1], data, n, s.game_frame + n)
            except GameError as exc:
                cause = "hang" if isinstance(exc, GameTimeout) else "crash" if isinstance(exc, GameGone) else "error"
                s.episodes["lost"] += 1
                info = dict(s.info(), discard=True, cause=cause, error=str(exc))
                results.append(StepResult(None, True, "lost", False, info))
                self._schedule(s, cause)
                continue
            s.held = action.buttons
            s.frames += n
            s.total_frames += n
            s.game_frame += n
            state = data[self._state_index]
            life = state.get("life")
            s.obs = self._decode(s, data, reset=False)
            reason = None
            if (life is not None and life <= 0) or state.get("event") == DEATH_EVENT:
                reason = "death"
            elif self.task is not None and self.task(s.obs, s.info()):
                reason = "success"
            elif s.frames >= self.episode_frames:
                reason = "time"
            if reason:
                s.episodes[reason] += 1
            results.append(StepResult(s.obs, bool(reason), reason, True, s.info()))
            if reason:
                self._schedule(s, reason)
        return results

    def stats(self):
        """Rates exclude initial launch. Reset time includes pending work, averaged across copies."""
        if not self._closing.is_set():
            self._collect(raise_errors=False)
        elapsed = self._elapsed
        if elapsed is None:
            elapsed = time.monotonic() - self._started if self._started is not None else 0
        copies = []
        for s, game in zip(self._slots, self.games):
            reset_seconds = sum(r["seconds"] for r in s.reset_times)
            if s.reset_started is not None and self._started is not None:
                reset_seconds += self._started + elapsed - s.reset_started
            copies.append(dict(index=s.index, episode=s.episode, episode_frames=s.frames, frames=s.total_frames,
                               fps=s.total_frames / elapsed if elapsed > 0 else 0, episodes=dict(s.episodes),
                               resets=dict(s.resets), reset_times=list(s.reset_times), reset_seconds=reset_seconds,
                               restarts=dict(s.restarts), restart_times=[r for r in s.reset_times if r["kind"] == "restart"],
                               launch_failures=s.launch_failures, failed=s.failed, ready=game is not None,
                               pid=game.pid if game else None, time_to_world=game.time_to_world if game else None))
        reset_seconds = sum(c["reset_seconds"] for c in copies) / self.copies
        return dict(copies=copies, seconds=elapsed, frames=sum(c["frames"] for c in copies),
                    fps=sum(c["fps"] for c in copies),
                    episodes=dict(sum((s.episodes for s in self._slots), Counter())),
                    resets=dict(sum((s.resets for s in self._slots), Counter())),
                    reset_times=[r for c in copies for r in c["reset_times"]],
                    reset_seconds=reset_seconds, stepping_seconds=elapsed - reset_seconds,
                    restarts=dict(sum((s.restarts for s in self._slots), Counter())),
                    launch_failures=sum(s.launch_failures for s in self._slots),
                    restart_times=[r for c in copies for r in c["restart_times"]])

    def close(self):
        if self._closing.is_set():
            return
        self._closing.set()
        if self._started is not None:
            self._elapsed = time.monotonic() - self._started
        for s in self._slots:
            game = s.game
            if s.future is not None and not s.future.done() and game and game.proc is not None:
                with suppress(ProcessLookupError):
                    os.killpg(game.pid, signal.SIGKILL)
        self._workers.shutdown(wait=True)
        pids = [pid for s in self._slots for pid in s.pids]
        if self.display.proc is not None:
            pids.append(self.display.proc.pid)
        with ExitStack() as cleanup:
            cleanup.callback(self.display.stop)
            for s in self._slots:
                if s.game is not None:
                    cleanup.callback(s.game.stop)
        self.leftover_processes = [pid for pid in pids if group_alive(pid)]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

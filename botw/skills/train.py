"""Train with held games. Run python -m botw.skills.train --help on the box.

--hours is a total wall-time budget across restarts. Checkpoints are Python
pickle files and must come from a trusted run. The game has no save states.
On live resume we close open windows at their last hold and start fresh
episodes. FakeGame can also reproduce a hold by replaying its inputs.

train.jsonl uses cumulative wall seconds, held action frames (including
discarded work), episode counts and rates. Mean length is in acting steps.
Discarded and unfinished episodes do not enter the last 100 outcomes.
oom_kills counts cgroup kills since the first launch, or null if unavailable.
"""

import argparse
import json
import math
import os
import pickle
import re
import signal
import sys
import tempfile
import time
import warnings
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import limits
from ..fake_game import fake_config
from ..game import GameConfig, GameError
from ..state import EventTracker, StateObserver
from ..vec_env import CopyFailed, VecEnv
from .learn import Learner, Segment
from .reward import reward
from .spaces import ActionSpace, ObservationSpace
from .tasks import GoTo, Tasks, ending


FPS = 20
ACTION_FRAMES = 4


@dataclass(frozen=True)
class Settings:
    root: Path
    copies: int
    tasks: Tasks
    hours: float
    fake: bool = False
    run_dir: Path = Path("runs/train")
    steps_per_update: int = 1024
    checkpoint_minutes: float = 5
    keep_checkpoints: int = 3
    device: str = "cpu"
    dollars_per_hour: float | None = None
    draw: bool = False   # training runs with drawing off (Asad, 2026-12-29); --draw turns it on
    seed: int = 0
    ignore_limits: bool = False

    def check_limits(self):
        if not self.fake:
            return limits.check(self.copies, self.draw, ignore_limits=self.ignore_limits)

    def __post_init__(self):
        for name in ("copies", "hours", "steps_per_update", "checkpoint_minutes", "keep_checkpoints",
                     "dollars_per_hour"):
            value = getattr(self, name)
            if value is not None and not (0 < value < math.inf):
                raise ValueError(f"{name} must be finite and positive")
        if not self.fake and not self.tasks.starts:
            raise ValueError("Supply at least one pool entry with --starts")


def save_pool_frontier(copy, current, events):
    """M12 hook. Keep a new pool entry when this copy reaches a new plateau step."""


@dataclass
class Episode:
    """Keep this copy's windows private until it is safe to hand them to update."""
    copy: int
    episode: int
    task: GoTo
    obs: list
    tracker: EventTracker = field(default_factory=EventTracker)
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    extras: dict = field(default_factory=dict)
    cuts: list = field(default_factory=list)

    def append(self, obs, actions, extras, row, value):
        if self.actions and self.extras.keys() != extras.keys():
            raise ValueError("act changed extras keys within an episode")
        self.obs.append(obs)
        self.actions.append(actions[row].copy())
        self.rewards.append(float(value))
        for key, batch in extras.items():
            self.extras.setdefault(key, []).append(batch[row].copy())

    def close_window(self):
        length = len(self.actions)
        if length and (not self.cuts or length != self.cuts[-1]):
            self.cuts.append(length)

    def segments(self, reason):
        start = 0
        self.close_window()
        for stop in self.cuts:
            terminated, truncated = ending(reason if stop == len(self.actions) else None)
            yield Segment(np.stack(self.obs[start:stop + 1]), np.stack(self.actions[start:stop]),
                          np.asarray(self.rewards[start:stop], dtype=np.float32),
                          {k: np.stack(v[start:stop]) for k, v in self.extras.items()},
                          terminated, truncated, self.copy, self.episode)
            start = stop


@dataclass
class Counters:
    frames: int = 0
    updates: int = 0
    episodes: Counter = field(default_factory=Counter)
    next_episode: dict = field(default_factory=dict)
    recent: deque = field(default_factory=lambda: deque(maxlen=100))
    lost: int = 0
    restarted: int = 0
    oom_kills: int | None = None
    last_oom_kill: int | None = None

    def observe_oom(self, current, copies):
        # Save both counters with the checkpoint. A kill can happen
        # between that checkpoint and the watchdog starting a new trainer.
        if current is None:
            return
        if self.last_oom_kill is None:
            self.oom_kills = 0
        elif current > self.last_oom_kill:
            self.oom_kills += current - self.last_oom_kill
            request = "1 copy does" if copies == 1 else f"{copies} copies do"
            print(f"the kernel killed a process for memory; {request} not fit this box", file=sys.stderr, flush=True)
        self.last_oom_kill = current


class Collector:
    def __init__(self, settings, observations, actions, task_rng, reward_fn):
        self.settings = settings
        self.observations = observations
        self.actions = actions
        self.task_rng = task_rng
        self.reward = reward_fn
        self.counts = Counters()
        self.active = {}
        self.pending = []
        self.pending_steps = 0
        self._restarts = Counter()

    def environment(self):
        s = self.settings
        if s.fake:
            config = fake_config(s.root, control_stdio=True, step=FPS, draw=s.draw)
        else:
            config = GameConfig(root=s.root, step=FPS, draw=s.draw)
            config.app_command = [str(config.root / "ours/AppRun"), "run"]

        offsets = self.counts.next_episode.copy()

        def start(index, episode):
            return s.tasks.start(index, episode + offsets.get(index, 0))

        def arrived(snapshot, info):
            return self.active[info["index"]].task.arrived(snapshot)

        layout = self.observations.layout
        observer = StateObserver(grid=layout.grid, spacing=layout.spacing)
        return VecEnv(config, s.copies, start=start, observe=observer, task=arrived,
                      action_frames=ACTION_FRAMES, episode_frames=s.tasks.seconds * FPS)

    def _begin(self, i, snapshot):
        task = self.settings.tasks.sample(snapshot, self.task_rng)
        snapshot.target = task.target
        ep = Episode(i, self.counts.next_episode.get(i, 0), task, [self.observations.encode(snapshot)])
        ep.tracker.update(snapshot)
        self.active[i] = ep

    def _release(self, ep, reason):
        self.pending.extend(ep.segments(reason))
        self.pending_steps += len(ep.actions)

    def _record(self, i, result, actions, extras, row):
        ep = self.active[i]
        if result.done:
            self.counts.next_episode[i] = ep.episode + 1
            del self.active[i]
        if result.info["discard"]:
            self.counts.lost += 1
            return

        self.counts.frames += ACTION_FRAMES
        current = result.obs
        current.target = ep.task.target
        previous = ep.tracker.previous
        events = ep.tracker.update(current)
        save_pool_frontier(i, current, events)
        value = self.reward(previous, current, events, ep.task)
        ep.append(self.observations.encode(current), actions, extras, row, value)
        if result.done:
            self.counts.episodes[result.reason] += 1
            self.counts.recent.append((sum(ep.rewards), len(ep.actions)))
            self._release(ep, result.reason)
        elif len(ep.actions) % self.settings.steps_per_update == 0:
            ep.close_window()

    def step(self, env, learner):
        holds = env.poll()
        ready = [i for i, snapshot in enumerate(holds) if snapshot is not None]
        if not ready:
            time.sleep(0.005)
            return
        for i in ready:
            if i not in self.active:
                self._begin(i, holds[i])
        obs = np.stack([self.active[i].obs[-1] for i in ready])
        actions, extras = learner.act(obs, explore=True)
        n = len(ready)
        if actions.shape != (n, self.actions.size) or actions.dtype != np.float32:
            raise ValueError(f"act must return float32 actions of shape {(n, self.actions.size)}")
        if any(batch.shape[:1] != (n,) for batch in extras.values()):
            raise ValueError("act extras need one row per ready copy")
        commands = [None] * env.copies
        for row, i in enumerate(ready):
            commands[i] = self.actions.decode(actions[row])
        results = env.step(commands)
        for row, i in enumerate(ready):
            result = results[i]
            restarts = sum(result.info["restarts"].values())
            self.counts.restarted += restarts - self._restarts[i]
            self._restarts[i] = restarts
            self._record(i, result, actions, extras, row)

    def update(self, learner):
        for ep in self.active.values():
            ep.close_window()
        numbers = learner.update(self.pending)
        self.counts.updates += 1
        self.pending = []
        self.pending_steps = 0
        return numbers

    def restore(self, state):
        self.counts = Counters(**state["counters"])
        self.pending = state["pending"]
        self.pending_steps = sum(len(s.actions) for s in self.pending)
        old = state["settings"]
        replay = self.settings.fake and old["fake"] and old["tasks"] == asdict(self.settings.tasks)
        for data in state["active"]:
            ep = Episode(**data)
            if replay and ep.copy < self.settings.copies:
                self.active[ep.copy] = ep
            else:
                # A fresh live game cannot continue the same trajectory.
                self.counts.next_episode[ep.copy] = ep.episode + 1
                self._release(ep, None)

    def replay_fake(self, env):
        """Recreate a mid-episode FakeGame hold without advancing any RNG or counter."""
        for t in range(max(len(ep.actions) for ep in self.active.values())):
            commands = [None] * env.copies
            for i, ep in self.active.items():
                if t < len(ep.actions):
                    commands[i] = self.actions.decode(ep.actions[t])
            results = env.step(commands)
            for i, ep in self.active.items():
                if commands[i] is None:
                    continue
                result = results[i]
                if result.done or not result.ready:
                    raise GameError(f"Could not replay FakeGame copy {i} step {t}")
                result.obs.target = ep.task.target
                if not np.array_equal(self.observations.encode(result.obs), ep.obs[t + 1]):
                    raise GameError(f"FakeGame diverged on copy {i} step {t}")
                ep.tracker.previous = result.obs


def checkpoints(run_dir):
    paths = (run_dir / "checkpoints").glob("step-*.pt")
    return sorted((p for p in paths if re.fullmatch(r"step-[0-9]+\.pt", p.name)),
                  key=lambda p: int(p.stem[5:]), reverse=True)


def load_checkpoint(run_dir, *, quarantine=False):
    """Newest readable trusted pickle, in numeric frame order."""
    skipped = []
    for path in checkpoints(run_dir):
        try:
            with path.open("rb") as f:
                state = pickle.load(f)
            if state["counters"]["frames"] != int(path.stem[5:]):
                raise ValueError("frame count does not match filename")
        except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError, KeyError) as exc:
            warnings.warn(f"Skipping unreadable checkpoint {path}: {exc}")
            skipped.append(path)
            continue
        # A corrupt *higher* frame number must not evict the next good save,
        # especially with --keep-checkpoints 1. Preserve it for inspection.
        if quarantine:
            for bad in skipped:
                bad.rename(bad.with_suffix(".pt.bad"))
        return state
    raise FileNotFoundError(f"No readable checkpoint in {run_dir}")


def save_checkpoint(settings, state):
    directory = settings.run_dir / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"step-{state['counters']['frames']}.pt"
    temp = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    try:
        with temp as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp.name, target)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    for path in checkpoints(settings.run_dir)[settings.keep_checkpoints:]:
        path.unlink()


def _rss(pid):
    if pid is None:
        return None
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return None  # a supervised process can disappear during the read


def metrics(counts, seconds, pids, price, numbers):
    fps = counts.frames / seconds
    returns, lengths = zip(*counts.recent) if counts.recent else ((), ())
    line = dict(wall_seconds=seconds, frames=counts.frames, fps=fps, updates=counts.updates,
                episodes=dict(counts.episodes), copies_lost=counts.lost, copies_restarted=counts.restarted,
                mean_return=sum(returns) / len(returns) if returns else None,
                mean_length=sum(lengths) / len(lengths) if lengths else None,
                learner={k: float(v) for k, v in numbers.items()},
                trainer_rss_bytes=_rss(os.getpid()), game_rss_bytes=[_rss(pid) for pid in pids],
                game_pids=pids, gpu_used_bytes=limits.gpu_memory("used"), oom_kills=counts.oom_kills)
    if price is not None:
        line["frames_per_dollar"] = fps * 3600 / price
    return line


@contextmanager
def stop_signals():
    requested = False

    def stop(signum, frame):
        nonlocal requested
        requested = True

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield lambda: requested
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def run(settings, *, resume=False, learner_factory=Learner, reward_fn=reward,
        observations=None, actions=None, max_frames=None):
    """Run until the time budget or an optional absolute offline frame limit."""
    box = settings.check_limits()
    started = time.monotonic()
    observations = observations or ObservationSpace()
    actions = actions or ActionSpace()
    task_rng, action_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(settings.seed).spawn(2))
    learner = learner_factory(observations.size, actions.size, device=settings.device,
                              seed=settings.seed, action_rng=action_rng)
    collector = Collector(settings, observations, actions, task_rng, reward_fn)
    saved_settings = asdict(settings)
    saved_settings.pop("ignore_limits")  # A launch override, not a checkpoint setting.
    saved_settings.update(layout=asdict(observations.layout), act_dim=actions.size,
                          game_step=FPS, action_frames=ACTION_FRAMES)
    directory = settings.run_dir
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / "train.jsonl"
    elapsed = 0
    if resume:
        state = load_checkpoint(directory, quarantine=True)
        for key, value in saved_settings.items():
            if state["settings"].get(key) != value:
                warnings.warn(f"Changed {key}: {state['settings'].get(key)!r} -> {value!r}")
        learner.load_state_dict(state["learner"])
        task_rng.bit_generator.state = state["task_rng"]
        action_rng.bit_generator.state = state["action_rng"]
        collector.restore(state)
        elapsed = state["wall_seconds"]
        # Drop updates beyond the recovered state, including a torn final line.
        if log_path.exists() and log_path.stat().st_size > state["log_bytes"]:
            with log_path.open("r+b") as log:
                log.truncate(state["log_bytes"])
        del state
    elif checkpoints(directory) or log_path.exists():
        raise FileExistsError(f"Run already exists in {directory}. Use --resume or a new --run-dir.")

    def wall():
        return elapsed + time.monotonic() - started

    counts = collector.counts
    counts.observe_oom(box.oom_kill if box else limits.oom_kills(), settings.copies)

    def poll_oom():
        nonlocal next_poll
        counts.observe_oom(limits.oom_kills(), settings.copies)
        next_poll = time.monotonic() + 1

    next_poll = 0
    with stop_signals() as stopping, log_path.open("ab") as log, collector.environment() as env:
        def checkpoint():
            poll_oom()
            log.flush()
            os.fsync(log.fileno())
            save_checkpoint(settings, dict(settings=saved_settings, counters=vars(collector.counts),
                                           wall_seconds=wall(), log_bytes=log.tell(), learner=learner.state_dict(),
                                           task_rng=task_rng.bit_generator.state,
                                           action_rng=action_rng.bit_generator.state, pending=collector.pending,
                                           active=[vars(ep) for ep in collector.active.values()]))

        if not resume:
            checkpoint()  # allow the watchdog to resume even during first launch
        last_save = wall()
        if wall() < settings.hours * 3600 and not stopping():
            try:
                env.reset(wait=bool(collector.active))
                if collector.active:
                    collector.replay_fake(env)
            finally:
                poll_oom()
        failures = set()
        while not stopping() and wall() < settings.hours * 3600:
            if collector.pending_steps >= settings.steps_per_update:
                numbers = collector.update(learner)
                poll_oom()
                line = metrics(counts, wall(), env.pids, settings.dollars_per_hour, numbers)
                log.write((json.dumps(line, allow_nan=False) + "\n").encode())
                log.flush()
            elif time.monotonic() >= next_poll:
                poll_oom()
            if max_frames is not None and counts.frames >= max_frames:
                break
            if wall() - last_save >= settings.checkpoint_minutes * 60:
                last_save = wall()
                checkpoint()
            if stopping() or wall() >= settings.hours * 3600:
                break
            try:
                collector.step(env, learner)
            except CopyFailed as exc:
                poll_oom()
                failures.add(exc.index)
                if len(failures) == env.copies:
                    raise
                warnings.warn(str(exc))
        checkpoint()
        return counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--copies", type=int)
    parser.add_argument("--starts", help="comma-separated pool entries")
    parser.add_argument("--hours", type=float)
    parser.add_argument("--fake", action="store_true", help="default to one practice copy for one minute")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=Settings.run_dir)
    parser.add_argument("--steps-per-update", type=int, default=Settings.steps_per_update)
    parser.add_argument("--checkpoint-minutes", type=float, default=Settings.checkpoint_minutes)
    parser.add_argument("--keep-checkpoints", type=int, default=Settings.keep_checkpoints)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=Settings.device)
    parser.add_argument("--dollars-per-hour", type=float)
    parser.add_argument("--draw", action="store_true", dest="draw", default=Settings.draw,
                        help="Draw the game (slower, fewer copies fit); off by default")
    parser.add_argument("--no-draw", action="store_false", dest="draw", help="The default; kept for old commands")
    parser.add_argument("--ignore-limits", action="store_true", help="Allow more copies than fit in RAM or GPU memory")
    parser.add_argument("--check-limits", action="store_true", help="Check capacity and exit before starting the trainer")
    parser.add_argument("--seed", type=int, default=Settings.seed)
    args = vars(parser.parse_args(argv))
    if args["fake"]:
        for key, default in dict(root=args["run_dir"] / "fake", copies=1, hours=1 / 60).items():
            if args[key] is None:
                args[key] = default
    elif any(args[k] is None for k in ("root", "copies", "starts", "hours")):
        parser.error("live runs require --root, --copies, --starts and --hours")
    names = args.pop("starts")
    starts = tuple(name.strip() for name in names.split(",")) if names is not None else ()
    if "" in starts:
        parser.error("empty pool entry in --starts")
    resume = args.pop("resume")
    check_only = args.pop("check_limits")
    try:
        settings = Settings(**args, tasks=Tasks(starts))
        if check_only:
            settings.check_limits()
            parser.exit()
        return settings, resume
    except ValueError as exc:
        parser.error(str(exc))


def main(argv=None):
    settings, resume = parse_args(argv)
    try:
        run(settings, resume=resume)
    except (NotImplementedError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Offline M11 plumbing. The deliberately crude learner and reward live only here."""

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from botw.game import Ground, group_alive
from botw.fake_game import fake_config
from botw.skills import train
from botw.skills.learn import Learner
from botw.skills.model import Policy
from botw.skills.reward import reward
from botw.skills.spaces import ActionSpace, ObservationSpace
from botw.skills.tasks import Tasks
from botw.state import LinkState, Snapshot
from botw.vec_env import Action, Start, VecEnv


def progress(previous, current, events, task):
    assert previous.target == current.target == task.target
    return math.dist(previous.link.position, task.target) - math.dist(current.link.position, task.target)


class Search:
    """Try random linear maps of the two goal features. Keep the best by episode return."""

    def __init__(self, obs_dim, act_dim, *, device, seed, action_rng):
        space = ObservationSpace()
        assert obs_dim == space.size
        self.columns = [space.names.index("target." + key) for key in ("right", "forward")]
        self.act_dim = act_dim
        self.rng = action_rng
        self.weights = self.rng.uniform(-1, 1, (2, 2))
        self.best = self.weights
        self.score = -math.inf
        self.trials = 0

    def act(self, obs, *, explore):
        assert explore and obs.dtype == np.float32
        actions = np.zeros((len(obs), self.act_dim), np.float32)
        actions[:, :2] = np.clip(60 * obs[:, self.columns] @ self.weights, -1, 1)
        return actions, {"xy": obs[:, self.columns], "trial": np.full(len(obs), self.trials)}

    def update(self, segments):
        returns = {}
        for s in segments:
            key = s.copy, s.episode
            returns[key] = returns.get(key, 0) + float(s.rewards.sum())
        score = sum(returns.values()) / len(returns)
        if score > self.score:
            self.score, self.best = score, self.weights
        self.trials += 1
        self.weights = (self.rng.uniform(-1, 1, (2, 2)) if self.trials < 10
                        else self.best + self.rng.normal(0, 0.04, (2, 2)))
        return {"trial_return": score, "best": self.score}

    def state_dict(self):
        return dict(weights=self.weights, best=self.best, score=self.score, trials=self.trials)

    def load_state_dict(self, state):
        vars(self).update(state)


def settings(path, **kwargs):
    base = train.Settings(path / "game", 1, Tasks(seconds=30), hours=1 / 60, fake=True,
                          run_dir=path, steps_per_update=4, dollars_per_hour=0.5, seed=7)
    return replace(base, **kwargs)


def search(options, frames, resume=False):
    return train.run(options, resume=resume, learner_factory=Search, reward_fn=progress, max_frames=frames)


def test_search_improves_on_fake_game(tmp_path):
    counts = search(settings(tmp_path), 6000)
    lines = [json.loads(row) for row in (tmp_path / "train.jsonl").read_text().splitlines()]
    returns = [value for value, _ in counts.recent]
    assert len(returns) >= 20 and len(lines) == counts.updates >= 10
    assert np.mean(returns[-10:]) > np.mean(returns[:10])
    assert lines[-1]["mean_return"] > lines[9]["mean_return"]
    assert lines[-1]["learner"]["best"] > lines[0]["learner"]["best"]
    row = lines[-1]
    assert row["frames"] / row["wall_seconds"] == row["fps"]
    assert row["frames_per_dollar"] == row["fps"] * 7200
    assert row["trainer_rss_bytes"] > 0 and row["game_rss_bytes"][0] > 0
    assert row["mean_length"] == np.mean([length for _, length in counts.recent])
    assert row["episodes"] == counts.episodes and row["episodes"]["success"] > 0
    assert row["copies_lost"] == row["copies_restarted"] == 0
    assert "gpu_used_bytes" in row


def test_oom_log_counts_only_new_kills_across_resume(tmp_path, capsys):
    options = settings(tmp_path, copies=2)
    events = tmp_path / "memory.events"
    events.write_text("oom_kill 38\n")
    read = train.limits.oom_kills
    metrics = train.metrics

    def change_counter(*args):
        line = metrics(*args)
        events.write_text("oom_kill 39\n")
        return line

    with patch.object(train.limits, "oom_kills", lambda: read(tmp_path)):
        with patch.object(train, "metrics", change_counter):
            search(options, 2500)  # Two copies can take 1,200 combined frames per update.
        warning = "the kernel killed a process for memory; 2 copies do not fit this box"
        assert capsys.readouterr().err.count(warning) == 1
        rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
        assert rows[0]["oom_kills"] == 0 and rows[-1]["oom_kills"] == 1
        # The watchdog can restart the trainer after an OOM between updates.
        events.write_text("oom_kill 41\n")
        search(options, 4000, resume=True)
        assert capsys.readouterr().err.count(warning) == 1
        assert json.loads((tmp_path / "train.jsonl").read_text().splitlines()[-1])["oom_kills"] == 3


def test_spaces_and_tasks():
    grid = Ground(10, 0, 20, 3, 2, [[None] * 3, [None, 0, -1], [None] * 3])
    s = Snapshot(LinkState((10, 7, 20), 0), (0, 0, 1), ground=grid)
    tasks = Tasks(("first", "second"), radius=3)
    assert tasks.start(1, 0) == tasks.start(0, 1) == Start("second")
    assert tasks.start(1, 1) == Start("first")
    rng = np.random.default_rng(1)
    s.target = tasks.sample(s, rng).target
    assert s.target == (12, 6, 20)
    with pytest.raises(ValueError, match="ground"):
        Tasks(radius=2).sample(s, rng)
    obs = ObservationSpace()
    assert obs.encode(s).shape == (len(obs.names),) == (obs.size,)
    assert obs.encode(s).dtype == np.float32
    np.testing.assert_array_equal(obs.encode(s), np.array(s.vector(obs.layout), np.float32))
    space = ActionSpace()
    action = Action((0.25, -1), (1, 0.5), {"a", "x", "r"})
    assert space.encode(action).tolist() == [0.25, -1, 1, 0.5, 1, 0, 1, 0, 0, 0, 1]
    assert space.decode(space.encode(action)) == action
    assert ActionSpace(("L",)).decode(np.array([0, 0, 0, 0, 1])).buttons == {"l"}
    with pytest.raises(ValueError):
        space.decode(np.full(space.size, 0.25))
    with pytest.raises(ValueError):
        space.decode(np.array([2, 0, 0, 0] + [0] * 7))


class Recorder:
    def __init__(self):
        self.batches = []
        self.segments = []

    def act(self, obs, *, explore):
        self.batches.append(obs.copy())
        return np.zeros((len(obs), 11), np.float32), {"obs": obs, "tick": np.full(len(obs), len(self.batches))}

    def update(self, segments):
        self.segments.extend(segments)
        return {}


def test_segments_discard_and_asynchronous_reset(tmp_path):
    options = settings(tmp_path, copies=3, steps_per_update=2)
    learner = Recorder()
    events_seen = []

    def observe(previous, current, events, task):
        events_seen.extend(events)
        return progress(previous, current, events, task)

    c = train.Collector(options, ObservationSpace(), ActionSpace(), np.random.default_rng(0), observe)
    release = threading.Event()
    with c.environment() as env:
        env.episode_frames = 20  # five steps for this bookkeeping check
        env.start = lambda i, e: Start(extra_env={"BOTW_FAKE_DIE_AFTER_FRAMES": "16"} if i == 0 else {})
        env.reset()
        original = env._reset_copy

        def delayed(slot, *args):
            assert release.wait(5)
            return original(slot, *args)

        def tick():
            c.step(env, learner)
            if c.pending_steps >= options.steps_per_update:
                c.update(learner)

        with patch.object(env, "_reset_copy", delayed):
            try:
                for _ in range(3):
                    tick()
                # Copy 1 already has a closed window. None of it may reach update.
                os.kill(env.games[1].pid, signal.SIGKILL)
                tick()
                tick()
                assert [len(batch) for batch in learner.batches] == [3, 3, 3, 3, 1]
                assert c.counts.episodes == {"death": 1, "time": 1}
                assert c.counts.lost == 1
                assert [e.kind for e in events_seen].count("died") == 1
                assert c.counts.frames == 4 * (4 + 3 + 5)
                assert not any(s.copy == 1 for s in learner.segments)
            finally:
                release.set()
        env.wait_ready()
        for _ in range(5):
            tick()
        assert c.counts.restarted == 1
    first = [s for s in learner.segments if s.episode == 0]
    assert [(s.copy, len(s.actions), s.terminated, s.truncated) for s in first] == [
        (0, 2, False, True), (0, 2, True, False),
        (2, 2, False, True), (2, 2, False, True), (2, 1, False, True)]
    assert {s.copy for s in learner.segments if s.episode == 1} == {0, 1, 2}
    assert not any(s.copy == 1 and s.episode == 0 for s in learner.segments)
    for s in learner.segments:
        t = len(s.rewards)
        assert s.obs.shape == (t + 1, ObservationSpace().size)
        assert s.actions.shape == (t, 11)
        assert s.obs.dtype == s.actions.dtype == s.rewards.dtype == np.float32
        assert s.extras["tick"].shape == (t,)
        np.testing.assert_array_equal(s.extras["obs"], s.obs[:-1])
        assert s.terminated != s.truncated
    np.testing.assert_array_equal(first[0].obs[-1], first[1].obs[0])
    assert first[1].obs[-1, ObservationSpace().names.index("dead")] == 1
    assert first[-1].extras["tick"].tolist() == [5]


def test_ready_between_poll_and_dispatch_stays_parked(tmp_path):
    with VecEnv(fake_config(tmp_path, control_stdio=True), copies=2) as env:
        env.reset()
        os.kill(env.games[0].pid, signal.SIGKILL)
        assert env.step([Action(), Action()])[0].info["discard"]
        fresh, _ = env.wait_ready()
        parked, other = env.step([None, Action()])
        assert parked.ready and parked.obs is fresh and parked.info["frames"] == 0
        assert other.info["frames"] == 8
        assert env.poll()[0] is fresh


def _interruptible_run(path, kill):
    # Kill after a periodic save, but send clean stop signals BETWEEN
    # checkpoints so that the tests can distinguish a final write.
    save = train.save_checkpoint
    step = train.Collector.step

    def ready():
        (path / "ready").touch()
        time.sleep(0.5)

    def pause(options, state):
        save(options, state)
        if kill and state["counters"]["frames"] >= 865 and state["active"]:
            ready()

    def after_step(collector, env, learner):
        step(collector, env, learner)
        if not kill and collector.counts.frames == 900:
            ready()

    with patch.object(train, "save_checkpoint", pause), patch.object(train.Collector, "step", after_step):
        search(settings(path, checkpoint_minutes=0.001 if kill else 5), 1800)


def interrupt(path, sig):
    code = ("import sys; sys.path.insert(0, 'tests'); from test_train import _interruptible_run, Path; "
            "_interruptible_run(Path(sys.argv[1]), sys.argv[2] == 'kill')")
    with subprocess.Popen([sys.executable, "-c", code, str(path), "kill" if sig == signal.SIGKILL else "stop"]) as proc:
        try:
            deadline = time.monotonic() + 15
            while not (path / "ready").exists():
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.005)
            proc.send_signal(sig)
            assert proc.wait(timeout=10) == (-sig if sig == signal.SIGKILL else 0)
        finally:
            if proc.poll() is None:
                proc.kill()


def test_kill_resume_and_corrupt_checkpoint(tmp_path):
    path = tmp_path / "resumed"
    normal = tmp_path / "normal"
    search(settings(normal), 1800)
    interrupt(path, signal.SIGKILL)
    halfway = train.load_checkpoint(path)
    assert 865 <= halfway["counters"]["frames"] < 1800
    assert halfway["counters"]["updates"] > 0 and halfway["active"]
    assert len(train.checkpoints(path)) == 3
    corrupt = path / "checkpoints/step-2000.pt"
    corrupt.write_bytes(train.checkpoints(path)[0].read_bytes()[:50])
    with pytest.warns(UserWarning) as messages:
        search(settings(path, keep_checkpoints=1), 1800, resume=True)
    assert any("Skipping unreadable" in str(m.message) and "2000" in str(m.message) for m in messages)
    assert any("Changed checkpoint_minutes" in str(m.message) for m in messages)
    assert any("Changed keep_checkpoints" in str(m.message) for m in messages)
    expected, actual = train.load_checkpoint(normal), train.load_checkpoint(path)
    assert expected["counters"] == actual["counters"]
    assert expected["task_rng"] == actual["task_rng"]
    assert expected["action_rng"] == actual["action_rng"]
    np.testing.assert_equal(actual["learner"], expected["learner"])
    assert train.checkpoints(path) == [path / "checkpoints/step-1800.pt"]
    lines = [json.loads(row) for row in (path / "train.jsonl").read_text().splitlines()]
    assert [row["updates"] for row in lines] == list(range(1, actual["counters"]["updates"] + 1))


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_clean_stop(tmp_path, sig):
    interrupt(tmp_path, sig)
    state = train.load_checkpoint(tmp_path)
    assert state["counters"]["frames"] == 900
    line = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[-1])
    assert not group_alive(line["game_pids"][0])


def test_guided_gaps_and_cli(tmp_path):
    with pytest.raises(NotImplementedError, match=r"Asad.*model.py.*contract"):
        Policy(1, 1)
    with pytest.raises(NotImplementedError, match=r"Asad.*learn.py.*contract"):
        Learner(1, 1, device="cpu", seed=0, action_rng=np.random.default_rng(0))
    with pytest.raises(NotImplementedError, match=r"Asad.*reward.py.*contract"):
        reward(None, None, [], None)
    proc = subprocess.run([sys.executable, "-m", "botw.skills.train", "--fake"],
                          text=True, capture_output=True, timeout=5)
    assert proc.returncode != 0 and "Traceback" not in proc.stderr
    assert "Asad" in proc.stderr and "botw/skills/learn.py" in proc.stderr

    live = ["--root", str(tmp_path), "--copies", "1", "--starts", "a", "--hours", "0.5"]
    assert not train.parse_args(live)[0].draw            # drawing is off unless asked for
    assert train.parse_args(live + ["--draw"])[0].draw
    s, resume = train.parse_args(["--root", str(tmp_path), "--copies", "2", "--starts", "a,b",
                                  "--hours", "0.5", "--resume", "--no-draw", "--device", "cuda"])
    assert s.tasks.starts == ("a", "b") and s.hours == 0.5 and s.device == "cuda" and resume
    collector = train.Collector(s, ObservationSpace(), ActionSpace(), np.random.default_rng(), progress)
    with collector.environment() as env:
        assert env.action_frames == 4 and env.episode_frames == 20 * s.tasks.seconds
        assert not env.display.config.draw and env.display.config.step == 20
        assert env.display.config.app_command == [str(tmp_path / "ours/AppRun"), "run"]

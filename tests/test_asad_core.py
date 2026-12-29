"""Acceptance checks for Asad's three pieces. Only the marked gaps skip."""

import math
import pickle
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest

from botw.fake_game import fake_config
from botw.skills.learn import Learner, Segment
from botw.skills.model import Policy
from botw.skills.reward import reward
from botw.skills.spaces import ActionSpace, ObservationSpace
from botw.skills.tasks import GoTo, Tasks
from botw.skills.train import Settings, run
from botw.state import EventTracker, StateObserver
from botw.vec_env import Action, VecEnv


@contextmanager
def waiting():
    try:
        yield
    except NotImplementedError as exc:
        for file, piece in (("model.py", "policy network"), ("reward.py", "reward"), ("learn.py", "learner")):
            if f"botw/skills/{file}" in str(exc).split("See the contract")[0]:
                pytest.skip(f"waiting for Asad's {piece}")
        raise


def make_learner(seed=11):
    return Learner(ObservationSpace().size, ActionSpace().size, device="cpu", seed=seed,
                   action_rng=np.random.default_rng(seed))


def test_policy_constructs():
    with waiting():
        Policy(ObservationSpace().size, ActionSpace().size)


@pytest.fixture
def holds(tmp_path):
    config = fake_config(tmp_path, control_stdio=True)
    with VecEnv(config, copies=1, observe=StateObserver()) as env:
        initial, = env.reset()
        initial.target = (0, 0, 6)
        readings = [initial]
        for _ in range(8):
            result, = env.step([Action(left=(0, 0.5))])
            result.obs.target = initial.target
            readings.append(result.obs)
    return readings


def batch(holds):
    space = ObservationSpace()
    return np.stack([space.encode(snapshot) for snapshot in holds])


def test_act_batch(holds):
    obs = batch(holds)
    with waiting():
        learner = make_learner()
        for explore in (False, True):
            actions, extras = learner.act(obs, explore=explore)
            assert actions.shape == (len(obs), ActionSpace().size)
            assert actions.dtype == np.float32 and np.isfinite(actions).all()
            for row in actions:
                ActionSpace().decode(row)
            assert isinstance(extras, dict)
            for key, values in extras.items():
                assert isinstance(key, str) and isinstance(values, np.ndarray)
                assert values.shape[0] == len(obs) and np.isfinite(values).all()


def parameters(learner):
    result = {}
    for name, value in learner.state_dict()["model"].items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        result[name] = np.array(value, copy=True)
    assert result
    return result


def fixed_batch(learner, holds):
    # Supply fixed observations and synthetic numbers. Let act produce whatever
    # extras the learner uses so this check does not depend on the reward gap.
    obs = batch(holds)
    actions, extras = learner.act(obs[:-1], explore=True)
    values = np.array([1, 0, -1, 2, 0.2, 0.3, 0, -1], dtype=np.float32)
    return [Segment(obs[i:i+5], actions[i:i+4], values[i:i+4],
                    {k: v[i:i+4] for k, v in extras.items()}, i == 0, i != 0, 0, i // 4)
            for i in (0, 4)]


def test_update_changes_parameters(holds):
    with waiting():
        learner = make_learner()
        data = fixed_batch(learner, holds)
        before = parameters(learner)
        numbers = learner.update(data)
        after = parameters(learner)
    assert isinstance(numbers, dict) and numbers
    assert all(isinstance(k, str) and math.isfinite(v) for k, v in numbers.items())
    assert before.keys() == after.keys()
    assert all(np.isfinite(v).all() for v in after.values())
    assert any(not np.array_equal(before[k], after[k]) for k in before)


def test_state_round_trip(holds):
    obs = batch(holds)
    with waiting():
        learner = make_learner()
        learner.update(fixed_batch(learner, holds))
        expected, extras = learner.act(obs, explore=False)
        saved = pickle.dumps(learner.state_dict())
        restored = make_learner(seed=42)
        restored.load_state_dict(pickle.loads(saved))
        actual, remembered = restored.act(obs, explore=False)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_equal(remembered, extras)


def test_reward_direction_and_death(holds):
    previous, toward = holds[:2]
    task = GoTo(previous.target, 1.5, 30)
    x, y, z = toward.link.position
    away = replace(toward, link=replace(toward.link, position=(x, y, -z),
                                        velocity=tuple(-v for v in toward.link.velocity)))
    dead = replace(toward, link=replace(toward.link, life=0))

    def score(current):
        tracker = EventTracker()
        tracker.update(previous)
        value = reward(previous, current, tracker.update(current), task)
        assert math.isfinite(value)
        return value

    with waiting():
        assert score(toward) > score(away)
        assert score(dead) < 0


def test_fake_game_mean_return_rises(tmp_path):
    options = Settings(tmp_path / "game", 1, Tasks(seconds=30), hours=0.1, fake=True,
                       run_dir=tmp_path, steps_per_update=256, seed=11)
    with waiting():
        result = run(options, max_frames=24000)
    returns = [value for value, _ in result.recent]
    assert len(returns) >= 20 and result.updates >= 2
    assert np.mean(returns[-10:]) > np.mean(returns[:10])

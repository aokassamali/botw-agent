"""Asad's learner. This is the entire interface to the training loop.

Learner(obs_dim, act_dim, *, device, seed, action_rng) builds model.Policy and
owns the optimizer. device is 'cpu' or 'cuda'. Seed your framework with seed.
Use the supplied NumPy Generator action_rng for action noise, or save any
additional RNGs you use in state_dict.

act(obs: float32 [n, obs_dim], *, explore: bool)
    -> (actions: float32 [n, act_dim], extras: dict[str, ndarray[n, ...]])
    Arrays are NumPy. n is the number of ready copies. Return finite actions
    in spaces.ActionSpace order. explore=False must be deterministic. Extras
    can be empty, or anything to remember per step (e.g. value, log probability).
    Use consistent keys and trailing shapes. The harness only stacks the rows.

update(segments: list[Segment]) -> dict[str, float]
    Called with at least steps_per_update usable acting steps. Return finite
    scalars to log under "learner". Implement the learning algorithm, including
    the loss and any advantage or return computation, here.

    Each Segment is one unbroken run from (copy, episode), both zero-based.
    obs is float32 [T+1, obs_dim], including the observation AFTER the last
    step. actions is float32 [T, act_dim], rewards float32 [T], and each array
    in extras has shape [T, ...]. terminated is true for success or death.
    truncated is true for a time limit or collection window boundary, where
    obs[-1] is valid for bootstrapping. Never join across a reset. Resetting
    copies contribute nothing. To exclude even earlier windows of a discarded
    episode, segments become eligible only when its outcome is known. Other
    copies can trigger updates in the meantime.

state_dict() / load_state_dict(state)
    Save and restore everything needed to continue, including network,
    optimizer, counters and your own RNGs. Return a pickleable dictionary.
    Expose trainable parameters by name under "model" for the change check.
    Prefer CPU tensors for portable saves. The harness separately saves and
    restores action_rng in place. A round trip must reproduce explore=False
    exactly. Only load trusted run directories.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    extras: dict[str, np.ndarray]
    terminated: bool
    truncated: bool
    copy: int
    episode: int


_TODO = ("Asad, write the learner (including the loss and any advantage or return computation) "
         "in botw/skills/learn.py. See the contract in that module's docstring. "
         "The other pieces are botw/skills/model.py and botw/skills/reward.py.")


class Learner:
    def __init__(self, obs_dim: int, act_dim: int, *, device: str, seed: int, action_rng: np.random.Generator):
        raise NotImplementedError(_TODO)

    def act(self, obs: np.ndarray, *, explore: bool) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        raise NotImplementedError(_TODO)

    def update(self, segments: list[Segment]) -> dict[str, float]:
        raise NotImplementedError(_TODO)

    def state_dict(self) -> dict:
        raise NotImplementedError(_TODO)

    def load_state_dict(self, state: dict):
        raise NotImplementedError(_TODO)

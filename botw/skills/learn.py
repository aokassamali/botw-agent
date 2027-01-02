"""The learner. The training loop uses only this class."""

from dataclasses import dataclass

import numpy as np
import torch
from .model import Policy

@dataclass
class Segment:
    """One unbroken run of T steps from one episode of one game copy.

    obs has T+1 rows. The last row is the observation after the last step.
    actions and rewards have T rows. Each array in extras has T rows.
    terminated is true when the episode ended in success or in death.
    truncated is true when a time limit or the end of a collection window
    stopped the run. The episode did not end there, and the last row of obs
    is a valid state.
    """

    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    extras: dict[str, np.ndarray]
    terminated: bool
    truncated: bool
    copy: int
    episode: int



class Learner:
    """Owns the policy. Chooses actions and learns from segments.

    Draw the action noise from action_rng. The training loop saves and
    restores that generator.
    """

    def __init__(self, obs_dim: int, act_dim: int, *, device: str, seed: int, action_rng: np.random.Generator):
        torch.manual_seed(seed)
        self.policy = Policy(obs_dim, act_dim)
        self.rng = action_rng
        

    def act(self, obs: np.ndarray, *, explore: bool) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Chooses one action for each row of obs.

        Returns the actions and a dictionary of arrays to keep for each step.
        When explore is false, the same obs always gives the same actions.
        """
        with torch.no_grad():
            centres, scores, value = self.policy(torch.as_tensor(obs))
            if explore:
                noise = torch.as_tensor(self.rng.standard_normal(centres.shape), dtype=torch.float32)
                rolls = torch.as_tensor(self.rng.random(scores.shape), dtype=torch.float32)
                sticks = (centres + self.policy.log_std.exp() * noise).clamp(-1,1)
                buttons = torch.sigmoid(scores)
                pressed = (buttons > 0).float()
                actions = torch.cat([sticks, pressed], dim=1)
            else:
                pressed = (scores > 0).float()
                actions = torch.cat([centres, pressed], dim=1)
        return actions.numpy(), {}

    def update(self, segments: list[Segment]) -> dict[str, float]:
        """Learns from the segments. Returns numbers for the training log."""
        raise NotImplementedError("Learner.update is not written")

    def state_dict(self) -> dict:
        """Returns all that is necessary to continue, in a dictionary that pickle can save.

        The key "model" holds the trainable parameters by name.
        """
        raise NotImplementedError("Learner.state_dict is not written")

    def load_state_dict(self, state: dict):
        """Restores a dictionary from state_dict."""
        raise NotImplementedError("Learner.load_state_dict is not written")

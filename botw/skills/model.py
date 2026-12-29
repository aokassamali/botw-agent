"""Asad's policy network.

Implement Policy(obs_dim, act_dim) here. The learner in learn.py owns this
object, chooses its framework, device, and output representation, and turns
its outputs into actions. It must accept a batch with one row per ready game
and obs_dim columns in spaces.ObservationSpace.names order. The batch size
can change every step. The learner needs enough outputs to choose act_dim
numbers per row (see spaces.ActionSpace for the replaceable default).

Only the learner calls the network. See the module docstring in learn.py
for the NumPy boundary, including deterministic evaluation and checkpoints.
"""


class Policy:
    def __init__(self, obs_dim: int, act_dim: int):
        raise NotImplementedError("Asad, write the policy network in botw/skills/model.py. "
                                  "See the contract in that module's docstring.")

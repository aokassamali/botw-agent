"""NumPy at the learner boundary. The action parameterisation is a choice
Asad can replace. Training only needs the width and decode(row) -> Action.
"""

from dataclasses import dataclass, field

import numpy as np

from ..state import Layout, Snapshot
from ..vec_env import Action


@dataclass
class ObservationSpace:
    layout: Layout = field(default_factory=Layout)

    def __post_init__(self):
        self.names = tuple(self.layout.names())
        self.size = len(self.names)

    def encode(self, snapshot: Snapshot) -> np.ndarray:
        return np.asarray(snapshot.vector(self.layout), dtype=np.float32)


class ActionSpace:
    """Left x,y and right x,y in [-1, 1], then one 0/1 bit per button."""

    def __init__(self, buttons=("a", "b", "x", "y", "zl", "zr", "r")):
        self.buttons = tuple(key.lower() for key in buttons)
        self._keys = Action(buttons=self.buttons).buttons  # check against VecEnv
        if len(self._keys) != len(self.buttons):
            raise ValueError("Repeated button")
        self.size = 4 + len(self.buttons)

    def encode(self, action: Action) -> np.ndarray:
        if not action.buttons <= self._keys:
            raise ValueError("Action uses a button outside this space")
        return np.asarray([*action.left, *action.right, *(b in action.buttons for b in self.buttons)],
                          dtype=np.float32)

    def decode(self, row: np.ndarray) -> Action:
        if row.shape != (self.size,) or not np.isin(row[4:], (0, 1)).all():
            raise ValueError(f"Expected four stick axes and {len(self.buttons)} button bits")
        x, y, rx, ry, *bits = row.tolist()
        return Action((x, y), (rx, ry), frozenset(b for b, held in zip(self.buttons, bits) if held))

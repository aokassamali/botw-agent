"""Short go_to episodes. VecEnv checks death before arrival, then the time limit."""

import math
from dataclasses import dataclass

import numpy as np

from ..state import Point, Snapshot
from ..vec_env import Start


@dataclass(frozen=True)
class GoTo:
    target: Point
    tolerance: float
    seconds: int

    def arrived(self, snapshot: Snapshot) -> bool:
        return math.dist(snapshot.link.position, self.target) <= self.tolerance


@dataclass(frozen=True)
class Tasks:
    """Choices for M11. Cycle pool names per copy, staggered by copy index.
    With no names FakeGame uses its built-in practice start. Sample uniformly
    over finite ground hits in the 3D distance band, including the outer edge.
    """
    starts: tuple[str, ...] = ()
    radius: float = 8.0
    tolerance: float = 1.5
    seconds: int = 60

    def __post_init__(self):
        if not 30 <= self.seconds <= 120 or not 0 < self.tolerance < self.radius:
            raise ValueError("Expected 30..120 game seconds and 0 < tolerance < radius")

    def start(self, copy: int, episode: int) -> Start:
        if not self.starts:
            return Start()
        return Start(pool_entry=self.starts[(copy + episode) % len(self.starts)])

    def sample(self, snapshot: Snapshot, rng: np.random.Generator) -> GoTo:
        grid = snapshot.ground
        position = snapshot.link.position
        points = []
        if grid is not None:
            for j, row in enumerate(grid.heights):
                for i, height in enumerate(row):
                    if height is None or not math.isfinite(height):
                        continue
                    x, z = grid.point(i, j)
                    point = (x, position[1] + height, z)
                    if self.tolerance < math.dist(position, point) <= self.radius:
                        points.append(point)
        if not points:
            raise ValueError("No ground hit in the go_to distance band. Check the start, radius and grid.")
        return GoTo(points[rng.integers(len(points))], self.tolerance, self.seconds)


def ending(reason: str | None) -> tuple[bool, bool]:
    """Return (terminated, truncated). None denotes a collection boundary."""
    if reason in ("success", "death"):
        return True, False
    if reason in ("time", None):
        return False, True
    raise ValueError(f"Cannot learn from episode ending {reason!r}")

"""The reward for the go-to task."""

from ..state import Event, Snapshot
from .tasks import GoTo
import math


def reward(previous: Snapshot, current: Snapshot, events: list[Event], task: GoTo) -> float:
    """Gives the reward for one step, from previous to current.

    The reward is the distance gained toward the target, less 0.1 for each step.
    Arrival adds 12. Death subtracts 50.
    """
    distance1 = math.dist(previous.link.position, task.target)
    distance2 = math.dist(current.link.position, task.target)
    provisional_reward = distance1 - distance2 - 0.1
    bonus_or_penalty = 0
    if current.link.dead:
        bonus_or_penalty = -50
    elif task.arrived(current):
        bonus_or_penalty = 12
    else:
        bonus_or_penalty = 0

    return provisional_reward + bonus_or_penalty
        

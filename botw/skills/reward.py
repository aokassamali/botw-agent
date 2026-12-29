"""Asad's reward for one action. Return one finite float, including on death.

previous and current are consecutive botw.state.Snapshots, four game frames
(0.2 game seconds) apart. link.position and target are absolute (x,y,z) in
world units, y up. link.velocity is in world units per game second. camera is
a unit direction. Ground heights are relative to Link's y, Thing positions
are displacements from Link, and unavailable readings can be None. Life and
damage to Link are in quarter hearts, stamina and enemy life in game units.
Check current.link.dead even when life is still positive.

events is the list from EventTracker for just this transition. Each Event
has kind, game_frame (20 per game second), hour (in-game clock), and payload,
e.g. "damage" with amount, "died", or "progress" with step. See state.py.
task is this copy's GoTo, with target, tolerance in world units, time limit
in game seconds and arrived(snapshot). Both snapshots carry the same target.
"""

from ..state import Event, Snapshot
from .tasks import GoTo


def reward(previous: Snapshot, current: Snapshot, events: list[Event], task: GoTo) -> float:
    raise NotImplementedError("Asad, write the per-step reward in botw/skills/reward.py. "
                              "See the contract in that module's docstring.")

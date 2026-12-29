"""Stopping room for the next held input, independent of the route search."""

import math
from dataclasses import dataclass, replace


# Flat ground, game frames. The third column is travel after releasing
# the stick. Reversing a sprint carries farther, so always brake in neutral.
# strength, units/frame, coast
STOPS = ((0, 0, 0), (0.4, 0.079, 0.13), (0.6, 0.110, 0.16),
         (0.8, 0.186, 0.30), (1, 0.277, 0.48), (1, 0.404, 0.60))
WALK = 0.4
SLOW_DISTANCE = 3
BUFFER = 0.3
# Walking off real ledges up to 23.3 units cost no life. Leave some
# margin and probe deeper so a brake can report the actual fall.
DANGER_DROP = 20.0
PROBE_HEIGHT = 2.5
PROBE_LENGTH = 180.0


def _interpolate(value, column):
    for a, b in zip(STOPS, STOPS[1:]):
        if value <= b[column]:
            t = (value - a[column]) / (b[column] - a[column])
            return a[column + 1] + t * (b[column + 1] - a[column + 1])
    return STOPS[-1][column + 1]


@dataclass(frozen=True)
class DropAhead:
    edge: tuple
    distance: float
    speed: float
    lookahead: float
    brake: bool
    drop: float | None = None


def _headings(link, step, direction, requested):
    # Input can accelerate from rest. Check it even when the previous
    # hold was stationary, and keep the old velocity during a turn.
    vx, _, vz = link.velocity
    speed = math.hypot(vx, vz) / step
    yield direction, requested
    if speed < 0.01:
        return
    heading = vx / step / speed, vz / step / speed
    yield heading, speed
    # A finite difference through a turn is an average. Include the
    # heading at the end of that stride when it has already changed.
    facing = link.facing_b
    if facing and 0.1 < facing[0] * heading[0] + facing[1] * heading[1] < 0.99:
        yield facing, speed


def dangerous_drops(cast, samples):
    """Index unsafe (origin, x, z) samples by their fall, or None for no ground."""
    down = [((x, y + PROBE_HEIGHT, z), (x, y + PROBE_HEIGHT - PROBE_LENGTH, z))
            for (_, y, _), x, z in samples]
    drops = {}
    for i, hit in enumerate(cast(down)):
        if hit is None:
            drops[i] = None
        elif hit * PROBE_LENGTH - PROBE_HEIGHT > DANGER_DROP:
            drops[i] = hit * PROBE_LENGTH - PROBE_HEIGHT
    if drops:
        # A down ray starting inside solid rock can miss too. Require a
        # barrier both at the knee and at the height of the ray origin.
        # A low bump or rising path before a cliff must not hide a drop.
        walls = []
        for i in drops:
            (a, y, b), x, z = samples[i]
            walls.extend(((a, y + h, b), (x, y + h, z)) for h in (0.5, PROBE_HEIGHT))
        hits = cast(walls)
        for i, knee, high in zip(list(drops), hits[::2], hits[1::2]):
            if knee is not None and high is not None:
                del drops[i]
    return drops


def check_step(game, link, view, controls, frames, *, timber=False):
    """Check the swept distance, including the exact braking point, in one batch."""
    right, up = controls["l.x"], controls["l.y"]
    strength = math.hypot(right, up)
    if not strength:
        return None
    fx, _, fz = view
    scale = strength * math.hypot(fx, fz)
    if not scale:
        return DropAhead(link.position, 0, 0, 0, True)
    direction = (fx * up - fz * right) / scale, (fz * up + fx * right) / scale
    requested = STOPS[-1][1] if controls["b"] else _interpolate(min(1, strength), 0)
    x, y, z = link.position
    probes = []
    for (dx, dz), speed in _headings(link, game.config.step, direction, requested):
        stop = _interpolate(speed, 1)
        ahead = speed * frames + stop + BUFFER
        # Slow before the next tick would enter the last three units.
        # Include intervening samples so a narrow trench can't be skipped.
        slow = SLOW_DISTANCE + speed * frames
        # At most 42 samples per heading, even after a teleport. Two
        # checks per miss on three headings still fit in one 256-ray cast.
        distances = [i / 2 for i in range(1, min(40, math.ceil(2 * slow)))]
        for d in [*distances, ahead, SLOW_DISTANCE, slow]:
            probes.append(DropAhead((x + dx * d, y, z + dz * d), d, speed, ahead, d <= ahead))
    samples = [(link.position, p.edge[0], p.edge[2]) for p in probes]
    drops = dangerous_drops(lambda rays: game.rays(rays, objects=timber), samples)
    if drops:
        i = min(drops, key=lambda i: (not probes[i].brake, probes[i].distance))
        return replace(probes[i], drop=drops[i])

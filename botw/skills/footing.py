"""Stopping room for the next held input, independent of the route search."""

import math
from dataclasses import dataclass, replace

from ..watermap import installed, kind_name, unsafe


# Flat ground, game frames. The third column is travel after releasing
# the stick. Reversing a sprint carries farther, so always brake in neutral.
# strength, units/frame, coast
STOPS = ((0, 0, 0), (0.4, 0.079, 0.13), (0.6, 0.110, 0.16),
         (0.8, 0.186, 0.30), (1, 0.277, 0.48), (1, 0.404, 0.60))
WALK = 0.4
SLOW_DISTANCE = 6
WATER_MARGIN = 1.5
RING = [(math.cos(i * math.tau / 16), math.sin(i * math.tau / 16)) for i in range(16)]
# Between two bearings the chord should still reach the six-unit limit.
OUTER_RADIUS = SLOW_DISTANCE / math.cos(math.pi / len(RING))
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
    water: dict | None = None
    release_sprint: bool = False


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


def dangerous_drops(cast, samples, *, water=None, link=None, wet=None):
    """Index unsafe (origin, x, z) samples by their fall, or None for no ground."""
    down = [((x, y + PROBE_HEIGHT, z), (x, y + PROBE_HEIGHT - PROBE_LENGTH, z))
            for (_, y, _), x, z in samples]
    drops = {}
    for i, hit in enumerate(cast(down)):
        if hit is None:
            drops[i] = None
            continue
        drop = hit * PROBE_LENGTH - PROBE_HEIGHT
        if water:
            (_, y, _), x, z = samples[i]
            surface = water.wet(x, y - drop, z)
            if surface and unsafe(surface[1], link):
                if wet is not None:
                    wet[i] = surface[1]
                drops[i] = drop
        if drop > DANGER_DROP:
            drops[i] = drop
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
                if wet is not None:
                    wet.pop(i, None)
    return drops


def check_step(game, link, view, controls, frames, *, timber=False, ledge=False, water=None):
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
    if water is None:
        water = installed(game)
    headings = list(_headings(link, game.config.step, direction, requested))
    for (dx, dz), speed in headings:
        stop = _interpolate(speed, 1)
        ahead = speed * frames + stop + BUFFER
        # Keep the original three-unit forward guard for measured
        # approaches. A lateral drop must not change their stick input.
        slow = (SLOW_DISTANCE if controls["b"] or water else 3) + speed * frames
        distances = [i / 2 for i in range(1, min(40, math.ceil(2 * slow)))]
        if water:
            distances.append(ahead + WATER_MARGIN)
        for d in [*distances, ahead, 3, 3 + speed * frames, slow]:
            probes.append(DropAhead((x + dx * d, y, z + dz * d), d, speed, ahead, d <= ahead))
    # During a fast turn Link can travel between the stick, velocity and
    # facing rays. Check the arc between the old and new directions too.
    if len(headings) > 1:
        (vx, vz), speed = headings[1]
        angle = math.atan2(vz, vx)
        turn = math.remainder(math.atan2(direction[1], direction[0]) - angle, math.tau)
        count = math.ceil(abs(turn) / (math.pi / 8))
        ahead = speed * frames + _interpolate(speed, 1) + BUFFER
        for i in range(1, count):
            a = angle + i * turn / count
            for d in (ahead / 2, ahead):
                probes.append(DropAhead((x + math.cos(a) * d, y, z + math.sin(a) * d), d, speed, ahead, True))
    # Lateral and rear edges veto sprinting, including on a turn.
    forward = len(probes)
    for dx, dz in RING if controls["b"] or water else ():
        approach = max(0, *((dx * u + dz * v) * s for (u, v), s in headings))
        radii = [WATER_MARGIN, 3, 4.5, OUTER_RADIUS]
        if water:
            radii.extend((1, 2, 2.5))
        if approach > 0:
            radii.append(OUTER_RADIUS + frames * approach)
        for d in radii:
            probes.append(DropAhead((x + dx * d, y, z + dz * d), d, approach, 0, False))
    samples = [(link.position, p.edge[0], p.edge[2]) for p in probes]

    def cast(rays):
        return [hit for i in range(0, len(rays), 256) for hit in game.rays(rays[i:i + 256], objects=timber)]

    wet = {}
    drops = dangerous_drops(cast, samples, water=water, link=link, wet=wet)
    for i, kind in wet.items():
        p = probes[i]
        brake = (p.distance <= p.lookahead + WATER_MARGIN if i < forward
                 else p.speed > 0.001 and p.distance <= WATER_MARGIN + p.speed * frames + BUFFER)
        probes[i] = replace(p, brake=brake, water=dict(kind=kind_name(kind), edge_distance=round(p.distance, 2)))
    for i in list(drops):
        p = probes[i]
        if p.brake or p.water or ((timber or ledge) and i < forward and p.distance <= 3 + p.speed * frames):
            continue
        if controls["b"]:
            probes[i] = replace(p, release_sprint=True)
        else:
            del drops[i]
    if drops:
        i = min(drops, key=lambda i: (not probes[i].brake, probes[i].release_sprint, probes[i].distance, i))
        return replace(probes[i], drop=drops[i])

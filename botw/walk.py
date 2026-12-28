"""Steer the left stick towards a world point while the game is held."""

import math
from contextlib import suppress
from dataclasses import dataclass

from .game import GameError


ARRIVAL = 0.75
MAX_FRAMES = 600
STALL_FRAMES = 60


@dataclass
class Steering:
    # World bearing = rotation + handedness * stick angle, measured from +x towards +z.
    rotation: float
    handedness: int


def _position(game):
    pos = game.pos()
    if not all(math.isfinite(pos.get(k, math.nan)) for k in ("x", "y", "z")):
        raise GameError("Missing or invalid position while walking")
    return pos


def _advance(game, frames):
    step = game.step(frames)
    if not step["held"] or not step["parked"] or step["frames"] != frames:
        raise GameError(f"Lost the step hold while walking ({step})")
    return _position(game)


def _settle(game, pos, budget=60):
    """Release and wait for three consecutive stationary frames, including vertical motion."""
    game.stick("l", 0, 0)
    stable = 0
    for frames in range(1, min(budget, 60) + 1):
        previous, pos = pos, _advance(game, 1)
        if all(abs(pos[k] - previous[k]) <= 0.001 for k in ("x", "y", "z")):
            stable += 1
            if stable == 3:
                return pos, frames
        else:
            stable = 0
    return None, min(budget, 60)


def calibrate(game) -> Steering:
    """Probe both axes from rest. A blocked probe gets one try in the opposite direction."""
    axes = []
    pos = _position(game)
    for x, y in ((1, 0), (0, 1)):
        for sign in (1, -1):
            start = pos
            game.stick("l", sign * x, sign * y, 8)
            pos, _ = _settle(game, _advance(game, 8))
            if pos is None:
                raise GameError("Link did not stop during calibration")
            dx, dz = sign * (pos["x"] - start["x"]), sign * (pos["z"] - start["z"])
            if math.hypot(dx, dz) >= 0.1:
                axes.append(math.atan2(dz, dx))
                break
        else:
            raise GameError("No movement during stick calibration")
    cross = math.sin(axes[1] - axes[0])
    if abs(cross) < 0.3:
        raise GameError("Stick probes moved along the same line")
    handedness = 1 if cross > 0 else -1
    return Steering(axes[1] - handedness * math.pi / 2, handedness)


def walk_to(game, x: float, z: float, steering: Steering | None = None) -> dict | None:
    """Walk from a hold. Return the stopped position within 0.75 units, or None if blocked.

    Pass the same steering to successive walks to retain the measured camera rotation.
    Without it the two calibration probes move Link before steering begins.
    """
    def distance(p):
        return math.hypot(x - p["x"], z - p["z"])

    pos = _position(game)
    best = distance(pos)
    frames = last_progress = 0
    try:
        while frames < MAX_FRAMES:
            remaining = distance(pos)
            if remaining <= ARRIVAL or frames - last_progress >= STALL_FRAMES or MAX_FRAMES - frames < 4:
                pos, waited = _settle(game, pos, MAX_FRAMES - frames)
                frames += waited
                if pos is None:
                    return None
                remaining = distance(pos)
                if remaining <= ARRIVAL:
                    return pos
                if frames - last_progress >= STALL_FRAMES or MAX_FRAMES - frames < 4:
                    return None
                # He coasted past the target. Steer back from rest.

            if steering is None:
                steering = calibrate(game)
                pos = _position(game)
                best = distance(pos)
                continue

            bearing = math.atan2(z - pos["z"], x - pos["x"])
            angle = steering.handedness * (bearing - steering.rotation)
            # Shorten the stride and ease off near the target, staying above the stick dead zone.
            stride = 8 if remaining > 4 and MAX_FRAMES - frames >= 8 else 4
            strength = min(1.0, max(0.45, remaining / 2.5))
            game.stick("l", strength * math.cos(angle), strength * math.sin(angle))
            previous, pos = pos, _advance(game, stride)
            frames += stride
            dx, dz = pos["x"] - previous["x"], pos["z"] - previous["z"]
            if math.hypot(dx, dz) > 0.05:
                # The camera can follow Link. Dampen errors from inertia and sliding along obstacles.
                error = math.remainder(math.atan2(dz, dx) - bearing, math.tau)
                steering.rotation += 0.75 * error
            if distance(pos) < best - 0.05:
                best, last_progress = distance(pos), frames
    finally:
        with suppress(GameError):
            game.stick("l", 0, 0)
    return None

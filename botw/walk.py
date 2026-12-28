"""Steer the left stick towards a world point while the game is held."""

import math
from contextlib import suppress

from .game import GameError


ARRIVAL = 0.75
MAX_FRAMES = 600
STALL_FRAMES = 60


def _position(pos):
    if not all(math.isfinite(pos.get(k, math.nan)) for k in ("x", "y", "z")):
        raise GameError("Missing or invalid position while walking")
    return pos


def _view(game):
    pos, camera = game.ask_many(["pos", "camera"])
    return _position(pos), (camera.get("dx", math.nan), camera.get("dz", math.nan))


def _axes(position, view, x, z, strength):
    dx, dz = view
    horizontal = math.hypot(dx, dz)
    if not math.isfinite(horizontal) or horizontal < 1e-6:
        raise GameError(f"Missing or invalid horizontal camera direction ({dx}, {dz})")
    # Stick up is the camera's forward direction. Stick right is a quarter turn from it.
    rotation = math.atan2(dz, dx) + math.pi / 2
    bearing = math.atan2(z - position[1], x - position[0])
    angle = rotation - bearing
    return strength * math.cos(angle), strength * math.sin(angle)


def stride_toward(position, view, x, z):
    """Left stick for one stride, given horizontal (x,z) position and camera direction."""
    remaining = math.hypot(x - position[0], z - position[1])
    return _axes(position, view, x, z, min(1.0, max(0.45, remaining / 2.5)))


def _advance(game, frames):
    step = game.step(frames)
    if not step["held"] or not step["parked"] or step["frames"] != frames:
        raise GameError(f"Lost the step hold while walking ({step})")


def _settle(game, pos, budget=60):
    """Release and wait for three consecutive stationary frames, including vertical motion."""
    game.stick("l", 0, 0)
    stable = 0
    for frames in range(1, min(budget, 60) + 1):
        _advance(game, 1)
        previous, pos = pos, _position(game.pos())
        if all(abs(pos[k] - previous[k]) <= 0.001 for k in ("x", "y", "z")):
            stable += 1
            if stable == 3:
                return pos, frames
        else:
            stable = 0
    return None, min(budget, 60)


def settle(game) -> dict:
    """Release a held stick and return the stopped position."""
    pos, _ = _settle(game, _position(game.pos()))
    if pos is None:
        raise GameError(f"Link did not stop within 60 frames at {game.pos()}")
    return pos


def steer_toward(game, x, z, *, frames=None, reverse=False, strength=1.0):
    """Set the stick on a world bearing from the current position and camera."""
    pos, view = _view(game)
    game.stick("l", *_axes((pos["x"], pos["z"]), view, x, z, -strength if reverse else strength), frames)


def push_toward(game, x, z, frames, *, reverse=False) -> dict:
    """Take a short measured stride toward a point (or back away), then stop."""
    steer_toward(game, x, z, frames=frames, reverse=reverse)
    _advance(game, frames)
    return settle(game)


def walk_to(game, x: float, z: float, *, arrival=ARRIVAL) -> dict | None:
    """Walk from a hold. Return the stopped position within arrival units, or None if blocked.

    Read the camera each stride. Sliding along a wall can change Link's motion without
    changing the bearing corresponding to the stick.
    """
    best = math.inf
    frames = last_progress = 0
    try:
        while frames < MAX_FRAMES:
            pos, view = _view(game)
            remaining = math.hypot(x - pos["x"], z - pos["z"])
            if remaining < best - 0.05:
                best, last_progress = remaining, frames
            if remaining <= arrival or frames - last_progress >= STALL_FRAMES or MAX_FRAMES - frames < 4:
                pos, waited = _settle(game, pos, MAX_FRAMES - frames)
                frames += waited
                if pos is None:
                    return None
                if math.hypot(x - pos["x"], z - pos["z"]) <= arrival:
                    return pos
                if frames - last_progress >= STALL_FRAMES or MAX_FRAMES - frames < 4:
                    return None
                continue  # He coasted past the target. Read the camera again from rest.

            # Shorten the stride and ease off near the target, staying above the stick dead zone.
            stride = 8 if remaining > 4 and MAX_FRAMES - frames >= 8 else 4
            game.stick("l", *stride_toward((pos["x"], pos["z"]), view, x, z))
            _advance(game, stride)
            frames += stride
    finally:
        with suppress(GameError):
            game.stick("l", 0, 0)
    return None

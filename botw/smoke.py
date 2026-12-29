"""Check a single game or run a supervised group with --copies N."""

import argparse
import ctypes
import json
import math
import os
import random
import shlex
import signal
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from functools import partial
from itertools import pairwise
from pathlib import Path

from . import limits
from .fake_game import fake_config
from .game import Compositor, Game, GameConfig, GameError, GameGone, GameTimeout, group_alive
from .record import Recorder, load_run
from .report import comparison, write_report
from .saves import DEATH_EVENT, SavePool, autosave, continue_after_death, new_game, play_opening, save_now
from .state import Layout, Progress, StateObserver, transition_snapshot
from .vec_env import Action, Start, VecEnv
from .walk import ARRIVAL, MAX_FRAMES, STALL_FRAMES, stride_toward, walk_to


report = partial(print, flush=True)

# Stay short of the cliff near the warp point, about 110 running frames away.
CUTS = {"A": (1,) * 6, "B": (6,), "C": (6,), "D": (5, 1)}
REFERENCE_FRAMES = 80


def start_game(game, fake):
    report("Starting game")
    game.start()
    game.connect(timeout=3 if fake else 180)
    game.enter_world(timeout=2 if fake else 300)
    report(f"Reached the world in {game.time_to_world:.2f} s")


def sample(game, seconds, result):
    start = time.monotonic()
    end = start + seconds
    next_read, next_report = start, start + 10
    first = previous = None
    while True:
        result["reads"] += 1
        try:
            reading = game.read()
            if not reading["in_world"]:
                raise GameError("Missing position")
            pos = reading["pos"]
            xyz = tuple(pos[k] for k in ("x", "y", "z"))
            frame = reading["frame"]
            now = time.monotonic()
            if first is None:
                first = previous = (now, frame)
            elif now > first[0]:
                result["avg_fps"] = round((frame - first[1]) / (now - first[0]), 1)
            if now >= next_report and now > previous[0]:
                fps = (frame - previous[1]) / (now - previous[0])
                report(f"{fps:.1f} fps  position {xyz}  stamina {reading['stamina']}")
                previous = now, frame
                next_report += 10
        except (GameError, KeyError, TypeError) as exc:
            result["failed_reads"] += 1
            report(f"Read failed: {exc}")
            if isinstance(exc, (GameGone, GameTimeout)):
                raise
        if time.monotonic() >= end:
            return
        next_read = min(next_read + 1, end)
        time.sleep(max(0, next_read - time.monotonic()))


def walk(game):
    frames = round(1.5 * game.config.step)
    before = game.pos()
    game.stick("l", 0, 1, frames)
    state = game.state()
    counter = "game_frame" if "game_frame" in state else "frame"
    target = state[counter] + frames
    deadline = time.monotonic() + 15
    while game.state()[counter] <= target:
        if time.monotonic() >= deadline:
            raise GameTimeout("Frame counter stalled during walk")
        time.sleep(0.01)
    after = game.pos()
    distance = math.hypot(after["x"] - before["x"], after["z"] - before["z"])
    report(f"Walked {distance:.2f} units in {frames} frames")
    return distance


def _step_counts(game, n, metrics, start=None):
    try:
        reply = game.step(n)
    except GameError as exc:
        if "Unknown command: step" in str(exc):
            raise GameError("This build is unpatched (Unknown command: step)") from exc
        raise
    return _step_frame(reply, n, metrics, start), reply["frame"]


def _step(game, n, metrics, start=None):
    return _step_counts(game, n, metrics, start)[0]


def _step_frame(reply, n, metrics, start):
    if "game_frame" not in reply:
        raise GameError("The step check requires the game_frame counter from patch 0003")
    frame = reply["game_frame"]
    if reply.get("held") is not True or reply.get("frames") != n:
        raise GameError(f"Unexpected step {n} reply {reply}")
    if start is not None and frame != start + n:
        raise GameError(f"step {n} from frame {start} ended at {frame}, expected {start + n}")
    if not reply.get("parked"):
        metrics.setdefault("unparked_frames", []).append(frame)
        raise GameError(f"Game thread did not park at frame {frame}")
    return frame


def _check_hold(game, metrics):
    metrics["initial_frame"] = game.state().get("game_frame")
    held, start_present = _step_counts(game, 0, metrics)
    metrics.update(held_frame=held, held_present=start_present)
    frame, present = _step_counts(game, 20, metrics, held)
    metrics.update(step20_frame=frame, step20_present=present)
    if not 0 <= present - start_present <= 20:
        raise GameError(f"step 20 moved the present count from {start_present} to {present}")
    state, pos = game.ask_many(["state", "pos"])
    metrics["state_frame"] = state["game_frame"]
    if (state["game_frame"], state["frame"]) != (frame, present):
        raise GameError(f"state after step 20 disagrees with game frame {frame}, present {present} ({state})")
    xyz = metrics["held_position"] = [pos[k] for k in ("x", "y", "z")]
    start = time.monotonic()
    for i in range(1, 9):
        time.sleep(max(0, start + 0.25 * i - time.monotonic()))
        state, pos = game.ask_many(["state", "pos"])
        current = [pos[k] for k in ("x", "y", "z")]
        if (state["game_frame"], state["frame"], current) != (frame, present, xyz):
            raise GameError(f"Hold changed from game frame {frame}, present {present} at {xyz} "
                            f"to {state['game_frame']}, {state['frame']} at {current}")
        metrics["hold_samples"] = i
    metrics["hold_seconds"] = time.monotonic() - start
    report(f"step 20 advanced game frames {held} to {frame}, presents {start_present} to {present}. "
           f"Both counters and position held for {metrics['hold_seconds']:.2f} s")

    metrics["repeat_frames"] = []
    for _ in range(10):
        frame = _step(game, 1, metrics, frame)
        observed = game.state()["game_frame"]
        if observed != frame:
            raise GameError(f"state after step 1 reported frame {observed}, expected {frame}")
        metrics["repeat_frames"].append(frame)
    report(f"Ten single frames reached frame {frame}")


def _horizontal_distance(origin, pos):
    distance = math.hypot(pos["x"] - origin[0], pos["z"] - origin[2])
    if not math.isfinite(distance):
        raise GameError("Non-finite distance from the starting position")
    return distance


def _step_pos(game, n, metrics, frame):
    reply, pos = game.ask_many([f"step {n}", "pos"])
    return _step_frame(reply, n, metrics, frame), pos


def _rest(game, metrics, frame):
    game.stick("l", 0, 0)
    return _step(game, 40, metrics, frame)


def _check_cuts(game, metrics, errors):
    frame = metrics["repeat_frames"][-1]
    distances = metrics["cut_distances"] = {}
    for label, parts in CUTS.items():
        start = game.data("pos")
        origin = [start[k] for k in ("x", "y", "z")]
        game.stick("l", 0, 1)
        if label == "B":
            frame = _step(game, parts[0], metrics, frame)
            immediate = metrics["cut_b_immediate"] = game.data("pos")
            time.sleep(0.05)
            pos = metrics["cut_b_delayed"] = game.data("pos")
            if immediate != pos:
                errors.append("cut B position changed in the 50 ms after the step reply")
        else:
            for i, n in enumerate(parts):
                if label == "D" and i == 0:
                    frame = _step(game, n, metrics, frame)
                else:
                    frame, pos = _step_pos(game, n, metrics, frame)
        distances[label] = _horizontal_distance(origin, pos)
        frame = _rest(game, metrics, frame)

    spread = metrics["cut_spread"] = max(distances.values()) - min(distances.values())
    tolerance = metrics["cut_tolerance"]
    report("Six frames from rest: " + "  ".join(f"{k}={d:.6f}" for k, d in distances.items()) + " units")
    if spread > tolerance and not math.isclose(spread, tolerance, abs_tol=1e-12):
        errors.append(f"step cuts differ by {spread:.6f} units, tolerance {tolerance:g}")


def _stepped_reference(game, metrics):
    h = metrics["stepped_start_frame"] = _step(game, 0, metrics)
    pos = game.data("pos")
    origin = metrics["stepped_start_position"] = [pos[k] for k in ("x", "y", "z")]
    # Index by frames since the stick went forward, including the starting position.
    distances = metrics["d_step"] = [0.0]
    game.stick("l", 0, 1)
    try:
        frame = h
        for _ in range(REFERENCE_FRAMES):
            frame, pos = _step_pos(game, 1, metrics, frame)
            distances.append(_horizontal_distance(origin, pos))
    finally:
        with suppress(GameGone):
            game.stick("l", 0, 0)
    metrics["distance_30"] = distances[30]
    report(f"30 stepped frames: {distances[30]:.3f} units (free-running reference 8.46 units)")
    return frame


def _estimate_fps(game):
    state = game.state()
    # The reported fps measures presents. Size the sampling interval by simulation speed.
    start = time.monotonic()
    time.sleep(0.25)
    frames = game.state()["game_frame"] - state["game_frame"]
    if frames <= 0:
        raise GameError("Cannot estimate free-running frame rate")
    return frames / (time.monotonic() - start)


def _prepare_free_run(game, metrics):
    # The cuts moved Link. Replay the standing frames, inputs and rests on launch
    # two so the free samples cover the same ground as the stepped reference.
    metrics["estimated_fps"] = _estimate_fps(game)
    frame = _step(game, 0, metrics)
    frame = _step(game, 30, metrics, frame)
    for parts in CUTS.values():
        game.stick("l", 0, 1)
        for n in parts:
            frame = _step(game, n, metrics, frame)
        frame = _rest(game, metrics, frame)


def _free_samples(game, metrics):
    fps = metrics["estimated_fps"]
    pause = metrics["pause_seconds"] = max(0.02, min(0.5, 25 / fps))
    h = metrics["free_start_frame"] = _step(game, 0, metrics)
    pos = game.data("pos")
    origin = metrics["free_start_position"] = [pos[k] for k in ("x", "y", "z")]
    separation = metrics["start_distance"] = math.dist(origin, metrics["stepped_start_position"])
    if not math.isfinite(separation) or separation > 0.01:
        raise GameError(f"the two launches did not start in the same place ({separation:.6f} units apart)")

    report(f"Estimated {fps:.1f} fps, sampling after {pause:.3f} s of free running at a time")
    reference = metrics["d_step"]
    samples = metrics["samples"] = []
    game.stick("l", 0, 1)
    try:
        for _ in range(3):
            game.free_run()
            time.sleep(pause)
            # Read only after the hold. Even between equal state frames the guest
            # can be simulating its next frame and changing the position.
            k = _step(game, 0, metrics) - h
            distance = _horizontal_distance(origin, game.data("pos"))
            sample = dict(k=k, d_free=distance)
            samples.append(sample)
            if k >= len(reference):
                raise GameError(f"sample k={k} is outside the {len(reference) - 1}-frame reference "
                                "(frame rate was higher than estimated)")
            if k < 0 or (len(samples) > 1 and k < samples[-2]["k"]):
                raise GameError(f"Free-running frame counter went backwards (k={k})")
            offsets = [off for off in (0, -1, 1) if 0 <= k + off < len(reference)]
            offset = min(offsets, key=lambda off: abs(reference[k + off] - distance))
            sample.update(d_step=reference[k], offset=offset)
            report(f"Sample k={k}  D_free={distance:.6f}  D_step={reference[k]:.6f}  offset={offset:+d}")
            if k >= 45:
                break
    finally:
        with suppress(GameGone):
            game.stick("l", 0, 0)
            game.free_run()


def _compare_samples(metrics, errors):
    samples = [s for s in metrics["samples"] if s["k"] >= 15]
    pairs = metrics["pairs"] = []
    tolerance = metrics["speed_tolerance"]
    for first, last in pairwise(samples):
        k1, k2 = first["k"], last["k"]
        if k1 >= k2:
            continue
        # The closest offset is diagnostic only. Compare the same frame interval
        # on both runs so changes in terrain affect both distances equally.
        free = last["d_free"] - first["d_free"]
        stepped = last["d_step"] - first["d_step"]
        if stepped == 0:
            raise GameError(f"No stepped movement between frames {k1} and {k2}, cannot compare speed")
        difference = (free - stepped) / stepped
        passed = abs(difference) <= tolerance or math.isclose(abs(difference), tolerance, abs_tol=1e-12)
        pairs.append(dict(k1=k1, k2=k2, free_distance=free, stepped_distance=stepped,
                          difference_percent=difference * 100, passed=passed))
        report(f"Frames {k1} to {k2}  free={free:.6f}  stepped={stepped:.6f}  difference {difference:+.3%}")
        if not passed:
            errors.append(f"free-running speed from frame {k1} to {k2} differs by {difference:+.3%}, "
                          f"tolerance {tolerance:.2%}")
    if not pairs:
        raise GameError("Need at least 2 samples with k >= 15 at distinct frames")


def _check_nearby(data):
    actors = data["actors"]
    if data["count"] != len(actors) or len(actors) > min(data["total"], 64):
        raise GameError("Inconsistent nearby actor counts")
    centre = [data[k] for k in ("x", "y", "z")]
    previous = 0
    for actor in actors:
        dist = actor["dist"]
        actual = math.dist(centre, [actor[k] for k in ("x", "y", "z")])
        if not abs(dist - actual) <= 0.05:
            raise GameError(f"Bad distance for {actor['name']}: {dist} vs {actual:.3f}")
        # Both positions were rounded to three decimals, so allow 0.001 per axis.
        if not previous <= dist <= 150 or actual > 150.002:
            raise GameError(f"Actors out of order or outside radius 150 at {actor['name']} ({dist})")
        previous = dist
    kinds = Counter(a["kind"] for a in actors)
    report(f"Nearby returned {len(actors)} of {data['total']} actors within 150 units")
    for kind, count in sorted(kinds.items()):
        report(f"  {kind}  {count}")
    enemies = [a for a in actors if a["kind"] == "enemy"]
    for a in enemies:
        report(f"  {a['name']} #{a['id']}  life {a.get('life')}  distance {a['dist']:.3f}")
    if not any(a.get("life", 0) > 0 for a in enemies):
        raise GameError("No live enemy within 150 units in the nearby reply")


def _gentle_line(grid, start, end):
    """Follow the nearest rays, checking both sides of a diagonal step for holes or ledges."""
    i, j = start
    dx, dz = end[0] - i, end[1] - j
    steps = max(abs(dx), abs(dz))
    old = grid.heights[j][i]
    if old is None:
        return False
    for k in range(1, steps + 1):
        col = start[0] + round(k * dx / steps)
        row = start[1] + round(k * dz / steps)
        new = grid.heights[row][col]
        if new is None or abs(new - old) >= grid.spacing * 0.5:
            return False
        if i != col and j != row:
            for side in (grid.heights[j][col], grid.heights[row][i]):
                if side is None or max(abs(side - old), abs(side - new)) >= grid.spacing * 0.5:
                    return False
        i, j, old = col, row, new
    return True


def _targets(grid, pos):
    if not grid.contains(pos["x"], pos["z"]):
        return
    mid = grid.n // 2
    here = (mid + round((pos["x"] - grid.x) / grid.spacing),
            mid + round((pos["z"] - grid.z) / grid.spacing))
    for j in range(1, grid.n - 1):
        for i in range(1, grid.n - 1):
            if not 6 <= math.hypot(i - mid, j - mid) * grid.spacing <= 14:
                continue
            if not _gentle_line(grid, (mid, mid), (i, j)) or not _gentle_line(grid, here, (i, j)):
                continue
            # Leave room for stopping error and for all four rays used by height_at.
            height = grid.heights[j][i]
            if all(h is not None and abs(h - height) < grid.spacing * 0.5
                   for row in grid.heights[j - 1:j + 2] for h in row[i - 1:i + 2]):
                yield grid.point(i, j)


def _choose_target(grid, pos, origin, attempts, reached):
    def bearing(p):
        return math.atan2(p[1] - origin[1], p[0] - origin[0])

    def separation(p, others):
        return min((abs(math.remainder(bearing(p) - bearing(q), math.tau)) for q in others),
                   default=math.pi)

    def score(p):
        # Prefer well-separated successes and try a new direction after a blocked walk.
        return (separation(p, reached) >= math.pi / 3, separation(p, attempts),
                -abs(math.dist(p, (grid.x, grid.z)) - 9))

    choices = (p for p in _targets(grid, pos)
               if math.dist(p, (pos["x"], pos["z"])) >= 3 and
               all(math.dist(p, q) >= grid.spacing for q in attempts))
    return max(choices, key=score, default=None)


def _walk_grid(game, grid, metrics):
    origin = grid.x, grid.z
    attempts = metrics["attempts"] = []
    comparisons = metrics["comparisons"] = []
    reached = []
    while len(attempts) < 8 and len(reached) < 3:
        pos = game.pos()
        target = _choose_target(grid, pos, origin, attempts, reached)
        if target is None:
            grid = game.ground(17, 2)
            target = _choose_target(grid, pos, origin, attempts, reached)
            if target is None:
                break
        attempts.append(target)
        pos = walk_to(game, *target)
        if pos is None:
            report(f"Abandoned target ({target[0]:.3f}, {target[1]:.3f}) after no progress or timeout")
            continue
        x, y, z = pos["x"], pos["y"], pos["z"]
        if math.dist((x, z), target) > ARRIVAL:
            raise GameError("Walker stopped too far from the target")
        fresh = not grid.contains(x, z)
        if fresh:
            grid = game.ground(17, 2)
            predicted = grid.heights[grid.n // 2][grid.n // 2]
        else:
            predicted = grid.height_at(x, z)
        if predicted is None:
            raise GameError(f"No ground height at arrival ({x:.3f}, {z:.3f})")
        difference = y - predicted
        comparisons.append(dict(target=target, x=x, y=y, z=z, height=predicted, difference=difference,
                                fresh=fresh))
        report(f"Target ({target[0]:.3f}, {target[1]:.3f})  stood ({x:.3f}, {z:.3f})  "
               f"y {y:.3f}  grid {predicted:.3f}  difference {difference:+.3f}")
        if not abs(difference) <= 0.5:
            raise GameError("Ground height at arrival differs by more than 0.5")
        reached.append(target)
    if len(reached) < 3:
        raise GameError(f"Reached only {len(reached)} of 3 targets in {len(attempts)} tries")


def _check_surroundings(game, metrics):
    held = game.step(0)
    if not held["held"] or not held["parked"]:
        raise GameError(f"step 0 did not park both threads ({held})")
    metrics["held_frame"] = held.get("game_frame", held["frame"])
    data = metrics["nearby"] = game.nearby(150)
    _check_nearby(data)
    grid = game.ground(17, 2)
    centre = metrics["centre_height"] = grid.heights[grid.n // 2][grid.n // 2]
    y = metrics["centre_y"] = game.pos()["y"]
    report(f"Ground centre {centre}  Link y {y:.3f}")
    if centre is None or not abs(centre - y) <= 0.5:
        raise GameError("Ground centre missing or more than 0.5 from Link's y")
    _walk_grid(game, grid, metrics)

    calls = 20
    start = time.perf_counter_ns()
    for _ in range(calls):
        game.nearby(150)
    middle = time.perf_counter_ns()
    cast = sum(game.ground(17, 2).micros for _ in range(calls))
    end = time.perf_counter_ns()
    nearby, ground = (middle - start) / calls / 1000, (end - middle) / calls / 1000
    metrics["timing"] = dict(calls=calls, nearby_us=nearby, ground_us=ground, cast_us=cast / calls)
    report(f"Average of {calls} round trips each  nearby 150 {nearby:.1f} us  ground 17 2 {ground:.1f} us  "
           f"casting {cast / calls:.1f} us")


def check_shot(game, path):
    shot = game.screenshot(path)
    size = shot.stat().st_size
    report(f"Screenshot {size} bytes")
    return size > 0


def stop_game(game, result):
    proc = game.proc
    game.stop()
    if proc is not None:
        result.setdefault("pid", proc.pid)
        leftover = proc.poll() is None or group_alive(proc.pid)
        result["leftover_processes"] |= leftover
        metrics = result.get("saves", result["step"])
        if isinstance(metrics, dict):
            metrics["launches"].append(dict(pid=proc.pid, time_to_world=game.time_to_world,
                                            leftover_processes=leftover))
        if leftover:
            result["errors"].append("game process or group still running")


@contextmanager
def _launch(config, args, result):
    game = Game(config)
    try:
        start_game(game, args.fake)
        if result["time_to_world"] is None:
            result["time_to_world"] = round(game.time_to_world, 3)
        warmup = getattr(args, "warmup", 0)
        if warmup:
            report(f"Warming up for {warmup:g} s")
            time.sleep(warmup)
        yield game
    finally:
        stop_game(game, result)


def _check_saves(config, args, result):
    metrics = result["saves"] = dict(launches=[], timing={}, restores=[], load_waits=[], matches=0)
    launch_options = dict(timeout=2, connect_timeout=3) if args.fake else {}
    keep = getattr(args, "keep_pool_entry", None)
    permanent = SavePool(config.root / "pool")
    if keep is not None:
        permanent.check_available(keep)

    @contextmanager
    def timed(part):
        start = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - start
            metrics["timing"][part] = elapsed
            report(f"{part} took {elapsed:.2f} s")

    @contextmanager
    def running(game):
        try:
            yield game
        finally:
            stop_game(game, result)
        if result["leftover_processes"]:
            raise GameError("Stopping the saves check because the previous process is still running")

    def position(game):
        pos = game.data("pos")
        return {k: pos[k] for k in "xyz"}

    config.scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.scratch_dir, prefix="save-check-") as tmp:
        pool = SavePool(tmp)
        with timed("New game"):
            game = new_game(config, **launch_options)
        with running(game):
            result["time_to_world"] = game.time_to_world
            with timed("Opening"):
                play_opening(game, log=report)
            with timed("Walk to save point"):
                # Move clear of the last autosave so restoring that slot would fail the comparison.
                if walk_to(game, -1030.19, 1806.21) is None:
                    raise GameError(f"Save point walk blocked at {position(game)}")
            with timed("Save"):
                saved = metrics["saved_position"] = position(game)
                details = metrics["save"] = {}
                slot = save_now(game, details=details)
                metrics["slot"] = slot.name
                if "fallback" in details:
                    report(f"Used menu fallback after {details['fallback']}")
                report(f"Saved slot {slot.name} at {saved} by {details['method']} in {details['frames']} game frames")
            with timed("Pool copy"):
                entry = pool.add(game, "opening", slot=slot.name)

        for number in range(1, 6):
            with timed(f"Restore {number}"), running(pool.start(entry.name, config, **launch_options)) as game:
                wait = game.load_wait
                metrics["load_waits"].append(dict(events=wait.events, frames=wait.frames))
                report(f"Restore {number} load events {', '.join(wait.events) or 'none'}, "
                       f"waited {wait.frames} game frames")
                actual = position(game)
                metrics["restores"].append(actual)
                report(f"Restore {number} at {actual}")
                if all(abs(actual[k] - saved[k]) <= 0.5 for k in "xyz"):
                    metrics["matches"] += 1
                else:
                    result["errors"].append(f"Restore {number} at {actual} differs from {saved} by over 0.5")
        if keep is not None and metrics["matches"] == 5:
            with timed("Keep verified entry"):
                permanent.copy_from(entry, keep)
                metrics["kept"] = keep
                report(f"Kept pool entry {keep}")


def _random_action(rng):
    def stick():
        angle = rng.uniform(-math.pi, math.pi)
        radius = math.sqrt(rng.random())
        return radius * math.cos(angle), radius * math.sin(angle)

    buttons = rng.sample(("a", "b", "x", "y", "zl", "zr", "l", "r"), rng.randrange(3))
    return Action(stick(), stick(), frozenset(buttons))


def _report_copies(stats, injections, elapsed):
    report(f"{elapsed:.1f} s  total {stats['fps']:.1f} game frames/s  episodes {stats['episodes']}  "
           f"restarts {stats['restarts']}  failed launches {stats['launch_failures']}")
    resets = []
    for kind in ("reload", "continue", "restart"):
        times = [r["seconds"] for r in stats["reset_times"] if r["kind"] == kind]
        average = sum(times) / len(times) if times else 0
        resets.append(f"{kind} {len(times)} (avg {average:.2f}s)")
    report("  Resets  " + "  ".join(resets))
    if stats["seconds"]:
        report(f"  Wall time averaged across copies  stepping {stats['stepping_seconds'] / stats['seconds']:.1%}  "
               f"resetting {stats['reset_seconds'] / stats['seconds']:.1%}")
    for copy in stats["copies"]:
        times = ", ".join(f"{r['cause']} {r['seconds']:.2f}s" for r in copy["restart_times"])
        report(f"  Copy {copy['index']}  {copy['fps']:.1f} game frames/s  episodes {copy['episodes']}  "
               f"restarts {copy['restarts']}  times {times or 'none'}")
    for cause, check in injections.items():
        if cause == "life":
            status = f"death followed {check['death']}"
        else:
            status = f"detected {check['detected']}, recovered {check['recovered']}"
        report(f"  Copy {check['index']}  {cause}  {status}" if "pid" in check else f"  {cause} pending")


def _run_copies(env, args, result):
    env.reset()
    initial = env.stats()["copies"]
    report("Time to world  " + "  ".join(f"copy {c['index']} {c['time_to_world']:.2f}s" for c in initial))
    duration = args.minutes * 60
    interval = min(60, duration / 5) if args.fake else 60
    injections = result["injections"] = {}
    if not args.no_inject:
        for i, cause in enumerate(("crash", "hang", "life")[:args.copies]):
            injections[cause] = dict(index=i, detected=False, recovered=False, death=False)

    def inject(elapsed):
        for cause, check in injections.items():
            i = check["index"]
            if "pid" in check or elapsed < (i + 1) * interval:
                continue
            game = env.games[i]
            if game is None:
                continue  # A normal episode reset is still running.
            check.update(pid=game.pid, episode=env.stats()["copies"][i]["episode"], at=elapsed)
            if cause == "life":
                game.data("life 1")
            else:
                os.killpg(game.pid, signal.SIGKILL if cause == "crash" else signal.SIGSTOP)
            report(f"Injected {cause} on copy {i} at {elapsed:.1f} s")

    def track(results):
        for cause, check in injections.items():
            if "pid" not in check:
                continue
            r = results[check["index"]]
            if r.info["episode"] == check["episode"]:
                if cause == "life":
                    check["death"] |= r.reason == "death"
                elif r.reason == "lost" and r.info["cause"] == cause:
                    check["detected"] = True
            elif check["detected"] and r.ready:
                check["recovered"] = True

    rngs = [random.Random(args.seed + i) for i in range(args.copies)]
    actions = [Action()] * args.copies
    left = [0] * args.copies
    start = time.monotonic()
    next_report = 60
    while (elapsed := time.monotonic() - start) < duration:
        if elapsed >= next_report:
            _report_copies(env.stats(), injections, elapsed)
            next_report += 60
        inject(elapsed)
        for i, rng in enumerate(rngs):
            if not left[i]:
                actions[i] = _random_action(rng)
                left[i] = rng.randint(1, 10)
        results = env.step(actions)
        track(results)
        for i, r in enumerate(results):
            if r.done:
                left[i] = 0
            elif r.ready:
                left[i] -= 1
        if not any(r.ready for r in results):
            time.sleep(0.01)

    # An injection may have come due during a reset. Give it a ready game before the final check.
    env.wait_ready()
    inject(time.monotonic() - start)
    # Finish pending resets and require an actual step from each replacement.
    for _ in range(2):
        results = env.step([Action()] * args.copies, wait=True)
        track(results)
        if all(r.ready for r in results):
            env.wait_ready()  # Even this probe can end a short episode.
            break
    else:
        result["errors"].append("Not every copy was stepping at the end")
    for cause, check in injections.items():
        if cause != "life" and not check["recovered"]:
            result["errors"].append(f"Missing recovery from injected {cause} on copy {check['index']}")
    result["copies"] = env.stats()
    _report_copies(result["copies"], injections, time.monotonic() - start)


def _wander_target(grid, rng):
    """Reject missing or steep stretches and rays more than four units above or below Link."""
    target = _find_wander_target(grid, rng, relax=False)
    if target is None:
        raise GameError(f"No safe wander target near {(grid.x, grid.y, grid.z)}")
    return target


def _find_wander_target(grid, rng, *, relax):
    """Try the safest band first. On a wall, return None so the caller can climb instead."""
    mid = grid.n // 2
    points = [(i, j) for j in range(grid.n) for i in range(grid.n)
              if 15 <= math.hypot(i - mid, j - mid) * grid.spacing <= 40]
    rng.shuffle(points)
    points = [(i, j) for i, j in points if grid.heights[j][i] is not None]
    limits = (4, 8, 16, math.inf) if relax else (4,)
    for limit in limits:
        safe = grid
        if limit != math.inf:
            safe = replace(grid, heights=[[h if h is not None and abs(h - grid.y) <= limit else None
                                           for h in row] for row in grid.heights])
        for i, j in points:
            if _gentle_line(safe, (mid, mid), (i, j)):
                x, z = grid.point(i, j)
                return x, grid.heights[j][i], z
    if not relax:
        return None
    if points:
        # Even if the approach has holes or ledges, aim for a known patch of ground.
        i, j = points[0]
        x, z = grid.point(i, j)
        return x, grid.heights[j][i], z
    # Only the horizontal bearing is known. Use Link's height for the recorded target.
    angle = rng.random() * math.tau
    return grid.x + 15 * math.cos(angle), grid.y, grid.z + 15 * math.sin(angle)


def _wander(game, recorder, duration, seed):
    rng = random.Random(seed)
    observer = StateObserver()
    rate = game.config.step
    snapshot = observer.read(game, reset=True)
    progress = snapshot.progress = Progress.read(game, position=snapshot.link.position)
    recorder.begin(snapshot)
    recorder.screenshot(game)
    started = time.monotonic()
    next_shot = started + 30
    held = frozenset()
    target = None
    idle = 0
    reached = 0
    dead_since = None

    def capture(arrived=False):
        nonlocal next_shot
        now = time.monotonic()
        if arrived or now >= next_shot:
            recorder.screenshot(game)
            if now >= next_shot:
                next_shot += 30

    def record_continue(frames, *, pressed, ready):
        nonlocal snapshot
        if ready:
            snapshot = observer.read(game, reset=True)
        else:
            snapshot = transition_snapshot(game, game.state(), snapshot)
        recorder.step(snapshot, skill="continue", args={"press_a": pressed, "ready": ready}, frames=frames)
        capture()

    while True:
        link = snapshot.link
        if link.event == DEATH_EVENT:
            continue_after_death(game, on_step=record_continue)
            autosave(game, False)
            held, target, idle = frozenset(), None, 0
            continue
        if link.dead:
            if dead_since is None:
                dead_since = link.game_frame
            elif link.game_frame - dead_since >= 60:
                raise GameError(f"Life reached zero without {DEATH_EVENT}, saw {link.event!r}")
        else:
            dead_since = None
        if not link.dead and time.monotonic() - started >= duration:
            break
        action, skill = Action(), "idle"
        frames, args = 4, None
        if link.event and not link.dead:
            # Release the walking inputs and tap A for just the first three frames of each stride.
            target = None
            skill, frames = "dialogue", 12
            args = {"button": "a", "frames": 3}
        elif link.dead or link.loading or link.movie or link.menu:
            skill = "wait"
        elif idle > 0:
            idle -= frames
        else:
            if target is None:
                grid = game.ground(33, 2.5)
                target = _find_wander_target(grid, rng, relax=link.mode != "climb")
                sprint = rng.random() < 0.5
                best = math.inf
                began = improved = link.game_frame
            if target is None:
                # On a wall the left stick follows the wall, independent of camera yaw.
                action, skill, frames = Action(left=(0, 1)), "climb", 3 * rate
            else:
                x, _, z = link.position
                distance = math.hypot(target[0] - x, target[2] - z)
                if distance < best - 0.05:
                    improved, best = link.game_frame, distance
                if link.game_frame - improved >= STALL_FRAMES or link.game_frame - began >= MAX_FRAMES:
                    target = None
                    continue
                axes = stride_toward((x, z), snapshot.camera[::2], target[0], target[2])
                buttons = {"b"} if sprint and distance > 5 else set()
                if distance > 6 and link.mode == "ground" and "x" not in held and rng.random() < 0.035:
                    buttons.add("x")
                action = Action(left=axes, buttons=buttons)
                skill = "jump" if "x" in buttons else "sprint" if buttons else "walk"

        # Read state first. A step can enter Game Over, making nearby and ground unavailable.
        commands = action.commands(held)
        if skill == "dialogue":
            commands.append(f"press {args['button']} {args['frames']}")
        *_, reply, state = game.ask_many([*commands, f"step {frames}", "state"])
        _step_frame(reply, frames, {}, recorder.frame)
        held = action.buttons
        if state.get("life", 1) <= 0 or state["event"] == DEATH_EVENT or state.get("loading"):
            snapshot = transition_snapshot(game, state, snapshot)
        else:
            snapshot = observer.read(game, reset=link.loading)
            progress = snapshot.progress = Progress.read(game, progress, position=snapshot.link.position)
        snapshot.target = target
        recorder.step(snapshot, action, skill=skill, args=args, frames=frames)
        x, _, z = snapshot.link.position
        arrived = (target is not None and not snapshot.link.loading and not snapshot.link.dead
                   and math.hypot(x - target[0], z - target[2]) <= ARRIVAL)
        capture(arrived)
        if arrived:
            reached += 1
            target = None
            if rng.random() < 0.35:
                idle = rng.randint(2, 4) * rate

    game.release()
    return time.monotonic() - started, reached


def _check_record(config, args, result):
    entry = args.start or "plateau-start"
    result["start"] = entry
    duration = args.minutes * 60
    with ExitStack() as stack:
        pool = _check_pool(config, args, stack, entry)
        game = pool.start(entry, config)
        stack.callback(stop_game, game, result)
        result["time_to_world"] = game.time_to_world
        _step(game, 0, {})
        autosave(game, False)
        meta = dict(label="wander", build=args.build, seed=args.seed, start=entry, layout=Layout(), step=config.step)
        recorder = Recorder(config.root / "runs", meta)
        # Close the logs before reporting, even when the game or a command fails mid-run.
        stack.callback(_report_recording, recorder, result)
        stack.enter_context(recorder)
        result["run_dir"] = str(recorder.run_dir)
        report(f"Run folder {recorder.run_dir}")
        started = time.monotonic()
        try:
            seconds, reached = _wander(game, recorder, duration, args.seed)
        except (Exception, KeyboardInterrupt):
            result["record_seconds"] = time.monotonic() - started
            raise
        result.update(record_seconds=seconds, targets=reached)
        _step(game, 0, {}, recorder.frame)
        if seconds < duration or recorder.frame == recorder.meta["start_frame"]:
            raise GameError(f"Recording ended early after {seconds:.2f} seconds at frame {recorder.frame}")


def _report_recording(recorder, result):
    path = recorder.run_dir
    result["measures"] = write_report(path)
    report(comparison([path.name], [result["measures"]])[0])
    if not (path / "report.html").is_file():
        raise GameError("Missing report.html")
    run = load_run(path)
    result["screenshot_ok"] = bool(run["shots"])
    if not run["steps"]:
        return
    expected = run["meta"]["start_frame"]
    moving = 0
    for row in run["steps"]:
        expected += row["frames"]
        if expected != row["game_frame"] or row["frames"] <= 0:
            raise GameError(f"Recording gap at frame {expected}")
        # A stick pressed against a wall makes no progress. Count observed motion, including
        # in the air and water where the ground movement bit is clear.
        if (row["skill"] not in ("dialogue", "continue", "wait") and not row["dead"]
                and (row["moving"] or any(row["velocity"]))):
            moving += row["frames"]
    if expected != recorder.frame:
        raise GameError(f"Recording ended at frame {expected}, expected {recorder.frame}")
    total = expected - run["meta"]["start_frame"]
    result.update(moving_frames=moving, game_frames=total)
    report(f"Moving for {moving}/{total} game frames ({moving / total:.1%})")
    if 2 * moving < total:
        result["errors"].append("Link moved for less than 50% of the recorded game frames")


def _check_pool(config, args, stack, entry):
    pool = SavePool(config.root / "pool")
    practice = entry == "plateau-start" or (entry == "plateau-open" and args.check == "movement")
    if args.fake and practice and entry not in pool.names():
        # Give a standalone fake check its own temporary practice save.
        pool = SavePool(stack.enter_context(tempfile.TemporaryDirectory()))
        seed = Game(replace(config, base_save_dir=None, warp="plateau"))
        seed.launch(timeout=3, connect_timeout=3)
        try:
            save_now(seed)
            pool.add(seed, entry)
        finally:
            seed.stop()
    return pool


def _process_clock(pid):
    """POSIX CPU clock for all threads of the running game, including Vulkan workers."""
    # AppRun execs the port in place. /proc/<pid>/stat ticks are too coarse for short runs.
    clock = ctypes.c_int()
    error = ctypes.CDLL(None).clock_getcpuclockid(pid, ctypes.byref(clock))
    if error:
        raise GameError(f"Cannot read CPU clock for pid {pid}: {os.strerror(error)}")
    return clock.value


def _movement_rates(frames, wall_seconds, cpu_seconds):
    if not (wall_seconds > 0 and cpu_seconds > 0):
        raise GameError(f"Invalid movement timing ({wall_seconds} wall seconds, {cpu_seconds} CPU seconds)")
    return dict(wall_seconds=wall_seconds, cpu_seconds=cpu_seconds, cores=cpu_seconds / wall_seconds,
                fps=frames / wall_seconds, fps_per_core=frames / cpu_seconds)


def _compare_movement(movement, errors):
    drawn, undrawn = movement["drawn"], movement["undrawn"]
    movement["gain"] = undrawn["fps_per_core"] / drawn["fps_per_core"]
    reference = drawn["distance"]
    if reference < 2:
        errors.append("drawn run did not cover 2 units")
        return
    difference = movement["relative_difference"] = abs(undrawn["distance"] - reference) / reference
    if difference > 0.01 and not math.isclose(difference, 0.01, abs_tol=1e-12):
        errors.append(f"distance difference {difference:.4%} exceeds 1% of the drawn distance")


def _movement_run(game):
    metrics = dict(pid=game.pid)
    held = _step(game, 0, metrics)
    game.release()
    game.look(90, -10)  # East along the open ground from plateau-open.
    start = _step(game, 60, metrics, held)

    def position(frame):
        state, pos = game.ask_many(["state", "pos"])
        game.check_draw(state, require=True)
        if (state["game_frame"] != frame or state.get("game_menu") or state.get("loading")
                or state.get("movie") or state.get("event") or state.get("life") == 0):
            raise GameError(f"Expected uninterrupted play at game frame {frame}, got {state}")
        metrics["draw"] = state["draw"]
        return pos

    origin = position(start)
    metrics["origin"] = [origin[k] for k in ("x", "y", "z")]
    game.stick("l", 0, 1, REFERENCE_FRAMES)
    # Time just the held-to-held update block. Both counters exclude boot and loading.
    clock = _process_clock(game.pid)
    cpu = time.clock_gettime_ns(clock)
    wall = time.monotonic_ns()
    end = _step(game, REFERENCE_FRAMES, metrics, start)
    wall = time.monotonic_ns() - wall
    cpu = time.clock_gettime_ns(clock) - cpu
    endpoint = position(end)
    metrics.update(start_frame=start, end_frame=end, endpoint=[endpoint[k] for k in ("x", "y", "z")],
                   distance=_horizontal_distance(metrics["origin"], endpoint))
    metrics.update(_movement_rates(end - start, wall / 1e9, cpu / 1e9))
    return metrics


def _check_movement(config, args, result):
    entry = args.start or "plateau-open"
    movement = result["movement"] = dict(start=entry, frames=REFERENCE_FRAMES)
    with ExitStack() as stack:
        pool = _check_pool(config, args, stack, entry)
        for mode, draw in (("drawn", True), ("undrawn", False)):
            game = pool.start(entry, replace(config, draw=draw), timeout=3 if args.fake else 300,
                              connect_timeout=3 if args.fake else 180)
            try:
                m = movement[mode] = _movement_run(game)
                report(f"{mode} (draw={m['draw']})  {REFERENCE_FRAMES} frames  {m['distance']:.4f} units  "
                       f"{m['wall_seconds']:.6f} wall s  {m['cpu_seconds']:.6f} CPU s  {m['cores']:.2f} cores  "
                       f"{m['fps']:.2f} game fps  {m['fps_per_core']:.2f} fps/core")
            finally:
                stop_game(game, result)

    _compare_movement(movement, result["errors"])


def _check_copies(config, args, result):
    base = any(v is not None for v in (args.warp, args.time, args.weather, args.save))
    entry = None if base else (args.start or "plateau-start")
    result.update(seed=args.seed, start=entry, episode_frames=args.episode_frames)
    env = VecEnv(config, copies=args.copies, start=Start(pool_entry=entry), episode_frames=args.episode_frames,
                 cpus_per_copy=args.cpus_per_copy, step_timeout=0.25 if args.fake else 10,
                 launch_timeout=3 if args.fake else 300)
    try:
        with ExitStack() as stack:
            env.pool = _check_pool(config, args, stack, entry)
            stack.enter_context(env)
            _run_copies(env, args, result)
    finally:
        env.close()
        result["leftover_processes"] = bool(env.leftover_processes)
        if env.leftover_processes:
            result["errors"].append(f"Leftover process groups {env.leftover_processes}")


def run_checks(config, args):
    build = getattr(args, "build", "release")
    result = dict(build=build, step=config.step, warp=config.warp, time=config.time,
                  weather=config.weather, time_to_world=None, reads=0, failed_reads=0, avg_fps=0.0,
                  walk_distance=None, screenshot_ok=False, leftover_processes=False,
                  errors=[])
    check = getattr(args, "check", "smoke")
    check_step = check == "step"
    if check_step:
        metrics = result["step"] = dict(fixed_step=config.step, speed_tolerance=args.speed_tolerance,
                                        cut_tolerance=args.cut_tolerance, unparked_frames=[], launches=[])
    if check != "movement":
        report(f"Build: {build}  Command: {shlex.join(config.app_command)}")
    if check == "copies" and not args.fake:
        try:
            limits.check(args.copies, config.draw, ignore_limits=args.ignore_limits, gpu=config.gpu)
        except ValueError as exc:
            result["errors"].append(str(exc))
            return result
    if not args.fake and not Path(config.app_command[0]).is_file():
        result["errors"].append(f"Launcher not found: {config.app_command[0]}")
        return result

    if check == "copies":
        try:
            _check_copies(config, args, result)
        except KeyboardInterrupt:
            result["errors"].append("interrupted")
        except Exception as exc:
            result["errors"].append(f"{type(exc).__name__}: {exc}")
        return result

    display = Compositor(config)
    try:
        display.start()
        if check == "movement":
            _check_movement(config, args, result)
            return result
        if check == "record":
            _check_record(config, args, result)
            return result
        if check == "saves":
            _check_saves(config, args, result)
            return result
        with _launch(config, args, result) as game:
            if check_step:
                _check_hold(game, metrics)
                _check_cuts(game, metrics, result["errors"])
                metrics["shot_frame"] = _stepped_reference(game, metrics)
                metrics["shot_present"] = game.step_status()["frame"]
            elif check == "surroundings":
                result["surroundings"] = {}
                _check_surroundings(game, result["surroundings"])
            else:
                sample(game, args.minutes * 60, result)
                distance = walk(game)
                result["walk_distance"] = round(distance, 3)
                if not math.isfinite(distance) or distance < 2:
                    result["errors"].append("walk check requires at least 2 units")
            if config.draw and (check != "surroundings" or getattr(args, "shot", None)):
                result["screenshot_ok"] = check_shot(game, args.shot or config.scratch_dir / "smoke.png")
                if not result["screenshot_ok"]:
                    result["errors"].append("empty screenshot")
            if check_step:
                status = game.step_status()
                if (not status["held"] or status["game_frame"] != metrics["shot_frame"]
                        or status["frame"] != metrics["shot_present"]):
                    result["errors"].append(f"game did not stay held during screenshot ({status})")
        if check_step and not result["leftover_processes"]:
            with _launch(config, args, result) as game:
                _prepare_free_run(game, metrics)
                _free_samples(game, metrics)
            _compare_samples(metrics, result["errors"])
    except KeyboardInterrupt:
        result["errors"].append("interrupted")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        display.stop()
    if result["failed_reads"]:
        result["errors"].append(f"{result['failed_reads']} failed reads")
    return result


def compare_baseline(result, path, tolerance):
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        result["errors"].append(f"Cannot read baseline {path}: {exc}")
        return

    baseline_fps = baseline.get("avg_fps") if isinstance(baseline, dict) else None
    if type(baseline_fps) not in (int, float) or not math.isfinite(baseline_fps) or baseline_fps <= 0:
        result["errors"].append(f"Baseline {path} must have a positive avg_fps")
        return

    differences = []
    for key in ("step", "warp", "time", "weather"):
        if key not in baseline:
            differences.append(f"missing {key}")
        elif baseline[key] != result[key]:
            differences.append(f"{key} (baseline {baseline[key]!r}, current {result[key]!r})")
    if differences:
        result["errors"].append("Baseline scene mismatch: " + ", ".join(differences))
        return

    current = result["avg_fps"]
    change = (current - baseline_fps) / baseline_fps
    report(f"Baseline {baseline_fps} fps, current {current} fps ({change:+.1%})")
    minimum = baseline_fps * (1 - tolerance)
    # A run exactly at the limit passes, even if the product rounded up slightly.
    if current < minimum and not math.isclose(current, minimum):
        result["errors"].append(
            f"{current} fps is more than {tolerance * 100:g}% below baseline {baseline_fps} fps"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("smoke", "step", "surroundings", "saves", "record", "movement"),
                        default="smoke", help="movement compares a drawn and an undrawn run from the same save")
    parser.add_argument("--build", choices=("release", "ours"), default="release")
    parser.add_argument("--no-draw", action="store_true", help="Disable drawing at launch (port patch 0012)")
    parser.add_argument("--minutes", type=float, help="Duration in minutes (default 10 for record, 5 with --copies, else 2)")
    parser.add_argument("--copies", type=int, help="Run a supervised group of N games")
    parser.add_argument("--ignore-limits", action="store_true", help="Allow more copies than fit in RAM or GPU memory")
    parser.add_argument("--episode-frames", type=int, help="Game frames per episode in --copies (default 1200)")
    parser.add_argument("--cpus-per-copy", type=int, help="Assign this many CPUs per game in --copies")
    parser.add_argument("--start", help="Pool entry for copies, record or movement (movement defaults to plateau-open)")
    parser.add_argument("--seed", type=int, default=0, help="Random action seed for --copies or --check record")
    parser.add_argument("--no-inject", action="store_true", help="Skip failure injection in --copies")
    parser.add_argument("--warmup", type=float, metavar="SECONDS",
                        help="Wait after world load before sampling (default 10, 0 with --fake)")
    parser.add_argument("--root", type=Path, default=os.getenv("BOTW_GAME_ROOT"))
    parser.add_argument("--save", type=Path, help="Base save directory (default <root>/save-test)")
    parser.add_argument("--keep-pool-entry", metavar="NAME",
                        help="Keep the verified save from --check saves in <root>/pool/NAME")
    parser.add_argument("--warp")
    parser.add_argument("--time", type=float, metavar="HOUR")
    parser.add_argument("--weather", type=int)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--port", type=int)
    parser.add_argument("--cpus", help="CPU list for taskset, e.g. 0-3,6")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--shot", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--baseline", type=Path, help="Compare FPS with a previous --json result")
    parser.add_argument("--tolerance", type=float, default=0.10, metavar="FRACTION",
                        help="Maximum fractional FPS drop from baseline (default 0.10)")
    parser.add_argument("--speed-tolerance", type=float, default=0.01, metavar="FRACTION",
                        help="Maximum fractional speed difference with --check step (default 0.01)")
    parser.add_argument("--cut-tolerance", type=float, default=0.03, metavar="UNITS",
                        help="Maximum spread in distance between step cuts (default 0.03 units)")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    if args.minutes is None:
        args.minutes = 5 if args.copies is not None else (10 if args.check == "record" else 2)
    if args.copies is not None:
        if args.copies < 1 or args.check != "smoke":
            parser.error("--copies requires a positive number and cannot be combined with --check")
        if args.episode_frames is None:
            args.episode_frames = 1200
        if args.episode_frames < 1:
            parser.error("--episode-frames must be positive")
        args.check = "copies"
    elif args.no_inject or args.cpus_per_copy is not None or args.episode_frames is not None:
        parser.error("--no-inject, --episode-frames and --cpus-per-copy require --copies")
    if args.shot and (args.no_draw or args.check == "movement"):
        parser.error("Cannot take a screenshot with drawing off")
    if args.start is not None or args.check == "movement":
        if args.check not in ("copies", "record", "movement"):
            parser.error("--start requires --copies, --check record or --check movement")
        if any(v is not None for v in (args.warp, args.time, args.weather, args.save)):
            parser.error("Choose --start or a base-save scene")
    if args.keep_pool_entry is not None and args.check != "saves":
        parser.error("--keep-pool-entry requires --check saves")
    if args.check in ("saves", "record"):
        args.warp = args.time = args.weather = args.save = None
    if not math.isfinite(args.minutes) or args.minutes < 0 or args.step <= 0:
        parser.error("minutes must be nonnegative and step must be positive")
    if args.warmup is None:
        args.warmup = 0 if args.fake else 10
    if not math.isfinite(args.warmup) or args.warmup < 0:
        parser.error("--warmup must be finite and nonnegative")
    if args.time is not None and not math.isfinite(args.time):
        parser.error("--time must be finite")
    if not 0 <= args.tolerance <= 1:
        parser.error("--tolerance must be a fraction between 0 and 1")
    if not 0 <= args.speed_tolerance <= 1:
        parser.error("--speed-tolerance must be a fraction between 0 and 1")
    if not math.isfinite(args.cut_tolerance) or args.cut_tolerance < 0:
        parser.error("--cut-tolerance must be finite and nonnegative")
    options = dict(warp=args.warp, time=args.time, weather=args.weather, step=args.step,
                   cpus=args.cpus, gpu=args.gpu, draw=not args.no_draw)
    if args.fake:
        # A single ephemeral port does not reserve the next N ports for
        # parallel launches. Each pipe is tied to its own child's ready line.
        if args.copies and args.port is None:
            options["control_stdio"] = True
        if args.check == "movement":
            options["extra_env"] = {"BOTW_FAKE_SCENE": "plateau-open"}
        elif args.check not in ("saves", "record") and args.save is None and args.warp is None:
            options["warp"] = "plateau"
        with tempfile.TemporaryDirectory() as tmp:
            config = fake_config(args.root or tmp, port=args.port, base_save_dir=args.save, **options)
            result = run_checks(config, args)
    else:
        root = args.root or Path("/root/sw")
        config = GameConfig(root=root, port=args.port or 7801,
                            base_save_dir=args.save or root / "save-test", **options)
        if args.build == "ours":
            config.app_command = [str(config.root / "ours/AppRun"), "run"]
        result = run_checks(config, args)

    if args.baseline and result["reads"]:
        compare_baseline(result, args.baseline, args.tolerance)
    result["passed"] = not result["errors"]
    if args.json:
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            result["errors"].append(f"Writing results failed: {exc}")
            result["passed"] = False
    walk_value = "n/a" if result["walk_distance"] is None else f"{result['walk_distance']} units"
    world = "n/a" if result["time_to_world"] is None else f"{result['time_to_world']} s"
    leftover = "yes" if result["leftover_processes"] else "no"
    if args.check == "movement":
        if result["passed"]:
            m = result["movement"]
            report(f"MOVEMENT PASS  distance difference {m['relative_difference']:.4%}  "
                   f"fps/core gain {m['gain']:.2f}x")
            return 0
    elif args.check == "copies":
        report(f"Summary: {args.copies} copies, leftover processes {leftover}")
    elif args.check == "step":
        report(f"Summary: launches {len(result['step']['launches'])}, leftover processes {leftover}")
    elif args.check == "record":
        report(f"Recorded {result.get('record_seconds', 0):.2f} real seconds, leftover processes {leftover}")
    elif args.check == "saves":
        metrics = result.get("saves", {})
        report(f"Restored {metrics.get('matches', 0)} of 5 matching positions, leftover processes {leftover}")
    elif args.check == "surroundings":
        metrics = result.get("surroundings", {})
        report(f"Compared {len(metrics.get('comparisons', []))} targets in {len(metrics.get('attempts', []))} "
               f"tries, time to world {world}, leftover processes {leftover}")
    else:
        report(f"Summary: {result['avg_fps']} fps average, {result['reads']} reads, "
               f"{result['failed_reads']} failed reads, walk {walk_value}, "
               f"time to world {world}, leftover processes {leftover}")
    label = args.check.upper()
    if result["passed"]:
        report(f"{label} PASS")
        return 0
    report(f"{label} FAIL: " + ", ".join(result["errors"]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

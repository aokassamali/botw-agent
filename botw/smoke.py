"""Check one game at a time. Run with python -m botw.smoke [--check step] [--fake]."""

import argparse
import json
import math
import os
import shlex
import tempfile
import time
from contextlib import contextmanager, suppress
from functools import partial
from itertools import pairwise
from pathlib import Path

from .fake_game import fake_config
from .game import Compositor, Game, GameConfig, GameError, GameGone, GameTimeout, group_alive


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
    target = game.state()["frame"] + frames
    deadline = time.monotonic() + 15
    while game.state()["frame"] <= target:
        if time.monotonic() >= deadline:
            raise GameTimeout("Frame counter stalled during walk")
        time.sleep(0.01)
    after = game.pos()
    distance = math.hypot(after["x"] - before["x"], after["z"] - before["z"])
    report(f"Walked {distance:.2f} units in {frames} frames")
    return distance


def _step(game, n, metrics, start=None):
    try:
        reply = game.step(n)
    except GameError as exc:
        if "Unknown command: step" in str(exc):
            raise GameError("This build is unpatched (Unknown command: step)") from exc
        raise
    return _step_frame(reply, n, metrics, start)


def _step_frame(reply, n, metrics, start):
    frame = reply["frame"]
    if reply.get("held") is not True or reply.get("frames") != n:
        raise GameError(f"Unexpected step {n} reply {reply}")
    if start is not None and frame != start + n:
        raise GameError(f"step {n} from frame {start} ended at {frame}, expected {start + n}")
    if not reply["parked"]:
        metrics["unparked_frames"].append(frame)
        report(f"Frame {frame}: guest did not park within 500 ms")
    return frame


def _check_hold(game, metrics):
    metrics["initial_frame"] = game.state()["frame"]
    held = metrics["held_frame"] = _step(game, 0, metrics)
    frame = metrics["step20_frame"] = _step(game, 20, metrics, held)
    state, pos = game.ask_many(["state", "pos"])
    metrics["state_frame"] = state["frame"]
    if state["frame"] != frame:
        raise GameError(f"state after step 20 reported frame {state['frame']}, expected {frame}")
    xyz = metrics["held_position"] = [pos[k] for k in ("x", "y", "z")]
    start = time.monotonic()
    for i in range(1, 9):
        time.sleep(max(0, start + 0.25 * i - time.monotonic()))
        state, pos = game.ask_many(["state", "pos"])
        current = [pos[k] for k in ("x", "y", "z")]
        if state["frame"] != frame or current != xyz:
            raise GameError(f"Hold changed from frame {frame} at {xyz} to {state['frame']} at {current}")
        metrics["hold_samples"] = i
    metrics["hold_seconds"] = time.monotonic() - start
    report(f"step 20 advanced {held} to {frame}, frame and position held for {metrics['hold_seconds']:.2f} s")

    metrics["repeat_frames"] = []
    for _ in range(10):
        frame = _step(game, 1, metrics, frame)
        observed = game.state()["frame"]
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
    fps = state.get("fps")
    if fps and math.isfinite(fps) and fps > 0:
        return fps
    start = time.monotonic()
    time.sleep(0.25)
    frames = game.state()["frame"] - state["frame"]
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
        if isinstance(result["step"], dict):
            result["step"]["launches"].append(dict(pid=proc.pid, time_to_world=game.time_to_world,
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


def run_checks(config, args):
    build = getattr(args, "build", "release")
    result = dict(build=build, step=config.step, warp=config.warp, time=config.time,
                  weather=config.weather, time_to_world=None, reads=0, failed_reads=0, avg_fps=0.0,
                  walk_distance=None, screenshot_ok=False, leftover_processes=False,
                  errors=[])
    check_step = getattr(args, "check", "smoke") == "step"
    if check_step:
        metrics = result["step"] = dict(fixed_step=config.step, speed_tolerance=args.speed_tolerance,
                                        cut_tolerance=args.cut_tolerance, unparked_frames=[], launches=[])
    report(f"Build: {build}  Command: {shlex.join(config.app_command)}")
    if not args.fake and not Path(config.app_command[0]).is_file():
        result["errors"].append(f"Launcher not found: {config.app_command[0]}")
        return result

    display = Compositor(config)
    try:
        display.start()
        with _launch(config, args, result) as game:
            if check_step:
                _check_hold(game, metrics)
                _check_cuts(game, metrics, result["errors"])
                metrics["shot_frame"] = _stepped_reference(game, metrics)
            else:
                sample(game, args.minutes * 60, result)
                distance = walk(game)
                result["walk_distance"] = round(distance, 3)
                if not math.isfinite(distance) or distance < 2:
                    result["errors"].append("walk check requires at least 2 units")
            result["screenshot_ok"] = check_shot(game, args.shot or config.scratch_dir / "smoke.png")
            if not result["screenshot_ok"]:
                result["errors"].append("empty screenshot")
            if check_step:
                status = game.step_status()
                if not status["held"] or status["frame"] != metrics["shot_frame"]:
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
    parser.add_argument("--check", choices=("smoke", "step"), default="smoke")
    parser.add_argument("--build", choices=("release", "ours"), default="release")
    parser.add_argument("--minutes", type=float, default=2)
    parser.add_argument("--warmup", type=float, metavar="SECONDS",
                        help="Wait after world load before sampling (default 10, 0 with --fake)")
    parser.add_argument("--root", type=Path, default=os.getenv("BOTW_GAME_ROOT"))
    parser.add_argument("--save", type=Path, help="Base save directory (default <root>/save-test)")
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
                   cpus=args.cpus, gpu=args.gpu)
    if args.fake:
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
    if args.check == "step":
        report(f"Summary: launches {len(result['step']['launches'])}, leftover processes {leftover}")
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

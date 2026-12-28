"""Quick one-copy health check. Run with python -m botw.smoke [--fake]."""

import argparse
import json
import math
import os
import shlex
import tempfile
import time
from functools import partial
from pathlib import Path

from .fake_game import fake_config
from .game import Compositor, Game, GameConfig, GameError, GameGone, GameTimeout, group_alive


report = partial(print, flush=True)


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


def check_shot(game, path):
    shot = game.screenshot(path)
    size = shot.stat().st_size
    report(f"Screenshot {size} bytes")
    return size > 0


def stop_game(game, result):
    proc = game.proc
    game.stop()
    if proc is not None:
        result["pid"] = proc.pid
        result["leftover_processes"] = proc.poll() is None or group_alive(proc.pid)
        if result["leftover_processes"]:
            result["errors"].append("game process or group still running")


def run_checks(config, args):
    build = getattr(args, "build", "release")
    result = dict(build=build, step=config.step, warp=config.warp, time=config.time,
                  weather=config.weather, time_to_world=None, reads=0, failed_reads=0, avg_fps=0.0,
                  walk_distance=None, screenshot_ok=False, leftover_processes=False,
                  errors=[])
    report(f"Build: {build}  Command: {shlex.join(config.app_command)}")
    if not args.fake and not Path(config.app_command[0]).is_file():
        result["errors"].append(f"Launcher not found: {config.app_command[0]}")
        return result

    display, game = Compositor(config), Game(config)
    try:
        display.start()
        start_game(game, args.fake)
        result["time_to_world"] = round(game.time_to_world, 3)
        warmup = getattr(args, "warmup", 0)
        if warmup:
            report(f"Warming up for {warmup:g} s")
            time.sleep(warmup)
        sample(game, args.minutes * 60, result)
        distance = walk(game)
        result["walk_distance"] = round(distance, 3)
        if not math.isfinite(distance) or distance < 2:
            result["errors"].append("walk check requires at least 2 units")
        result["screenshot_ok"] = check_shot(game, args.shot or config.scratch_dir / "smoke.png")
        if not result["screenshot_ok"]:
            result["errors"].append("empty screenshot")
    except KeyboardInterrupt:
        result["errors"].append("interrupted")
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        try:
            stop_game(game, result)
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
    report(f"Summary: {result['avg_fps']} fps average, {result['reads']} reads, "
           f"{result['failed_reads']} failed reads, walk {walk_value}, "
           f"time to world {world}, leftover processes {leftover}")
    if result["passed"]:
        report("SMOKE PASS")
        return 0
    report("SMOKE FAIL: " + ", ".join(result["errors"]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

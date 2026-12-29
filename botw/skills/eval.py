"""Evaluate skills from repeatable pool starts and write a single M7 run."""

import argparse
import json
import math
from contextlib import nullcontext
from functools import partial
from itertools import product
from pathlib import Path

from ..game import Compositor, Game, GameConfig, GameError
from ..record import Recorder
from ..report import write_report
from ..saves import DEATH_EVENT, SavePool, autosave, continue_after_death, reload
from ..state import Progress, StateObserver
from .base import run
from .scripted import Eat, Equip, Fight, GoTo, Interact, LookAround


# Name, x, z, optional y. Every waypoint starts at plateau-open.
WAYPOINTS = (
    ("axe log", -921.6, 1872.2, None),
    ("meadow", -885.7, 1840.7, None),
    ("east path", -800.0, 1800.0, None),
    ("tower site", -568.7, 1697.4, None),
    ("cave exit", -1029.9, 1806.0, 251.8),
    ("Oman Au shrine", -666.0, 1518.7, 173.1),
    ("Ja Baij shrine", -455.9, 1990.2, 180.0),
    ("Owa Daim shrine", -925.0, 2312.0, 274.2),
    ("Keh Namut shrine", -1427.5, 1988.4, 337.6),
    ("Korok rock", -1382.3, 1858.0, 249.3),
)
WAYPOINT_SETS = {
    "original": WAYPOINTS,
    "temperate": WAYPOINTS[:-2] + (
        ("south-east slope", -671.0, 2032.0, 189.0),
        ("north meadow", -1060.1, 1553.4, 190.4),
    ),
}
AXE = "Weapon_Lsword_032"
MAN = "Npc_King_Vagrant001"


def passed(waypoints, fights):
    return waypoints >= 7 and fights >= 3


def waypoint_limit(start, x, z, y):
    px, py, pz = start
    gain = max(0, y - py) if y is not None else 0
    return 45 + math.hypot(px - x, pz - z) / 2.5 + 2 * gain


def _dead(game):
    state = game.state()
    if state["event"] != DEATH_EVENT and state.get("life", 1) <= 0:
        game.step(16)  # A lethal hit may arrive just before the death event.
        state = game.state()
    return state["event"] == DEATH_EVENT or state.get("life", 1) <= 0


def _reset(game, first):
    if not first:
        if _dead(game):
            continue_after_death(game)
        else:
            try:
                reload(game)
            except GameError:
                # Cold can kill Link while reload is waiting for menu input.
                if not _dead(game):
                    raise
                continue_after_death(game)
    game.step(0)
    game.data("set god_mode false")
    autosave(game, False)


def _trials(group, waypoints, waypoint_set):
    if group == "waypoints":
        table = WAYPOINT_SETS[waypoint_set]
        if waypoints:
            by_name = {row[0]: row for row in table}
            return [by_name[name] for name in waypoints]
        return table
    if group == "fights":
        return [(f"fight {k}",) for k in range(1, 6)]
    # Check equipment in the pickup episode while Link still has the axe.
    return [("pickup and equip",), ("Old Man",), ("eat",), ("look around",)]


def _waypoint(game, goal, limit, recorder, observer, trace, fight):
    """Share one active-frame allowance across all walks and encounters."""
    spent = fights = 0
    fighting = False
    last_empty = None
    while True:
        skill = Fight() if fighting else GoTo(*goal, arrival=5)
        if fighting:
            fights += 1
        if trace:
            def record(data, offset=spent):
                trace(dict(data, waypoint_frame=offset + data.get("action_frame", data.get("frame", 0))))
            skill.trace = record
        result = run(game, skill, budget_frames=limit - spent, recorder=recorder, observer=observer)
        spent += result.active_frames
        if trace and fighting:
            trace(dict(waypoint_frame=spent, fight=fights, reason=result.reason, info=result.info))
        if result.snapshot.link.dead:
            break
        if spent > limit:
            if result.success:
                result.success, result.reason = False, "budget"
            break
        if fighting:
            if not result.success and result.reason != "no target":
                break
            # The attacker may have disappeared. Try walking once without
            # looping on a pair of zero-frame refusals.
            if result.reason == "no target":
                if last_empty == spent:
                    break
                last_empty = spent
            fighting = False
        elif fight and not result.success and result.info.get("why") in ("enemy nearby", "hurt"):
            fighting = True
        else:
            break
        if spent >= limit:
            result.success, result.reason = False, "budget"
            break
    return result, spent, fights


def _trial(game, recorder, group, name, *goal, trace=None, fight=True):
    rate = game.config.step
    if name == "eat":
        game.data("give Item_Fruit_A 3")
        game.data("life 4")
        game.step(30)
    observer = StateObserver(radius=100, things=128)
    initial = observer.read(game, reset=True)
    initial.progress = Progress.read(game, position=initial.link.position)
    recorder.begin_episode(initial, name)
    frames = limit = 0
    detail = ""

    def play(skill, seconds):
        nonlocal frames, limit
        limit += seconds
        skill.trace = trace
        result = run(game, skill, budget_frames=int(seconds * rate), recorder=recorder, observer=observer)
        frames += result.active_frames
        return result

    def actor_id(actor):
        return next((a["id"] for a in game.nearby(100, 256)["actors"] if a["name"] == actor), None)

    if group == "waypoints":
        x, z, y = goal
        limit = waypoint_limit(initial.link.position, x, z, y)
        result, frames, count = _waypoint(game, goal, int(limit * rate), recorder, observer, trace, fight)
        px, _, pz = result.snapshot.link.position
        detail = f"{math.hypot(px - x, pz - z):.2f} units left, fights {count}"
    elif group == "fights":
        result = play(Fight(), 120)
        enemy = next((t for t in result.snapshot.things if t.id == result.info.get("enemy")), None)
        life = enemy.life if enemy else result.info.get("enemy_life", "unknown")
        detail = f"enemy life {life}"
    elif name == "pickup and equip":
        result = play(GoTo(-920.93, 1871.83, 220.65), 60)
        if result.success:
            result = play(Interact(actor_id(AXE)), 120)
        if result.success:
            result = play(Equip(AXE), 30)
        if result.success and not any(i["name"] == AXE and i["equipped"] for i in game.pouch()["items"]):
            result.success, result.reason = False, "axe missing from hand"
    elif name == "Old Man":
        result = play(Interact(actor_id(MAN)), 600)
        if result.success and not result.info.get("events"):
            result.success, result.reason = False, "no conversation"
    elif name == "eat":
        result = play(Eat("Item_Fruit_A"), 300)
        if result.success and result.snapshot.link.life != 6:
            result.success, result.reason = False, "expected life 6"
    else:
        result = play(LookAround(), 120)
        detail = f"yaw error {result.info.get('yaw_error', 'unknown')}"
    link = result.snapshot.link
    row = dict(group=group, name=name, success=result.success, reason=result.reason,
               seconds=frames / rate, limit=limit, mode=link.mode, life=link.life, detail=detail)
    if group == "waypoints":
        row["fights"] = count
    if group == "waypoints" and not result.success:
        if result.info.get("why"):
            row["why"] = result.info["why"]
            row["detail"] += f", {row['why']}"
        if "best_distance" in result.info:
            row["best_distance"] = result.info["best_distance"]
            row["detail"] += f" (best {row['best_distance']:.2f})"
    return row


def start_game(config, entry, fake):
    if fake:
        from ..fake_game import fake_config
        return Game(fake_config(config.root, step=config.step, extra_env={"BOTW_FAKE_SCENE": entry})).launch()
    return SavePool(config.root / "pool").start(entry, config)


def _trace(file, trial, data, *, delay=None):
    record = dict(trial=trial, **data)
    if delay is not None:
        record["delay_frames"] = delay
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    print(line, file=file, flush=True)


def evaluate(config, *, only=None, waypoints=None, waypoint_set="original", fake=False, trace=None, fight=True,
             delay_frames=0, repeat=1):
    if waypoints:
        only = "waypoints"
    groups = {"plateau-open": ["waypoints", "extras"], "fight-start": ["fights"]}
    episodes = []
    display = Compositor(config)
    meta = dict(label="skills-scripted", step=config.step, build="fake" if fake else "ours", waypoint_set=waypoint_set,
                delay_frames=delay_frames, repeat=repeat,
                waypoint_fights=fight, start=[entry for entry, tasks in groups.items() if not only or only in tasks])
    recorder = Recorder(config.root / "runs", meta)
    print(f"Run folder {recorder.run_dir}", flush=True)
    try:
        display.start()
        for entry in meta["start"]:
            game = None
            try:
                for group in groups[entry]:
                    if only and group != only:
                        continue
                    delays = [delay_frames + 7 * i for i in range(repeat)] if group == "waypoints" else [None]
                    trials = _trials(group, waypoints, waypoint_set)
                    for trial, delay in product(trials, delays):
                        label = delay if delay or repeat > 1 else None
                        write = partial(_trace, trace, trial[0], delay=label) if trace is not None else None
                        first = game is None
                        if first:
                            game = start_game(config, entry, fake)
                        try:
                            _reset(game, first)
                            if delay:
                                # Hold still before taking the trial's initial state and starting its clock.
                                game.release()
                                game.stick("l", 0, 0)
                                for offset in range(0, delay, 100000):
                                    game.step(min(100000, delay - offset))
                        except GameError as exc:
                            game.stop()
                            game = None  # The next trial starts from a fresh copy of this entry.
                            row = dict(group=group, name=trial[0], success=False, reason="reset failed",
                                       seconds=0, limit=0, mode="unknown", life=None, detail=str(exc))
                        else:
                            row = _trial(game, recorder, group, *trial, trace=write, fight=fight)
                        if delay is not None:
                            row["delay_frames"] = delay
                            if delay or repeat > 1:
                                row["detail"] += f", delay {delay} frames"
                        episodes.append(row)
                        if write:
                            write({"end": row})
                        verdict = "PASS" if row["success"] else "FAIL"
                        print(f"{row['name']}  {verdict}  {row['reason']}  {row['seconds']:.2f}s  "
                              f"limit {row['limit']:.2f}s  {row['mode']} life {row['life']}  "
                              f"{row['detail']}".rstrip(), flush=True)
            finally:
                if game is not None:
                    game.stop()
    finally:
        display.stop()
        recorder.close()
        (recorder.run_dir / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n", encoding="utf-8")
        write_report(recorder.run_dir)
    totals = {}
    print(f"Waypoint set {waypoint_set}")
    for group in ("waypoints", "fights", "extras"):
        rows = [row for row in episodes if row["group"] == group]
        totals[group] = sum(row["success"] for row in rows)
        if rows:
            if group == "waypoints":
                if repeat > 1:
                    for name in dict.fromkeys(row["name"] for row in rows):
                        attempts = [row for row in rows if row["name"] == name]
                        print(f"{name}  passed {sum(row['success'] for row in attempts)}/{len(attempts)}")
                solo = sum(row["success"] and not row["fights"] for row in rows)
                print(f"waypoints without a fight {solo}/{len(rows)}")
            print(f"{group} {totals[group]}/{len(rows)}")
    return None if only else passed(totals["waypoints"] / repeat, totals["fights"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("scripted", "learned"), default="scripted")
    parser.add_argument("--build", choices=("ours",), default="ours")
    parser.add_argument("--only", choices=("waypoints", "fights", "extras"))
    parser.add_argument("--set", dest="waypoint_set", choices=WAYPOINT_SETS, default="original")
    names = {row[0] for table in WAYPOINT_SETS.values() for row in table}
    parser.add_argument("--waypoint", action="append", choices=sorted(names),
                        help="run only the named waypoint, repeat for additional waypoints")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--trace", type=Path, help="write route scans and trial results as JSON lines")
    parser.add_argument("--fake", action="store_true", help="exercise the evaluator on synthetic scenes")
    parser.add_argument("--no-fights", action="store_true", help="Do not fight and resume during waypoint trials")
    parser.add_argument("--delay-frames", type=int, default=0,
                        help="Stand still this many game frames before each waypoint, outside its time limit")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Run each waypoint K times, adding seven frames of delay on each repeat")
    args = parser.parse_args(argv)
    if args.delay_frames < 0 or args.repeat < 1:
        parser.error("--delay-frames must be nonnegative and --repeat must be positive")
    if args.waypoint and args.only not in (None, "waypoints"):
        parser.error("--waypoint requires a waypoint run")
    for name in args.waypoint or ():
        if name not in {row[0] for row in WAYPOINT_SETS[args.waypoint_set]}:
            parser.error(f"{name!r} is not in the {args.waypoint_set} set")
    if args.impl == "learned":
        print("Learned skills arrive with M11.")
        return 2
    config = GameConfig(display=not args.fake, **({"root": args.root} if args.root else {}))
    config.app_command = [str(config.root / "ours/AppRun"), "run"]
    try:
        with args.trace.open("w", encoding="utf-8") if args.trace else nullcontext() as trace:
            ok = evaluate(config, only=args.only, waypoints=args.waypoint, waypoint_set=args.waypoint_set,
                          fake=args.fake, trace=trace, fight=not args.no_fights,
                          delay_frames=args.delay_frames, repeat=args.repeat)
    except (GameError, OSError, ValueError) as exc:
        print(f"{type(exc).__name__} — {exc}")
        print("SKILLS PARTIAL")
        return 1
    if ok is None:
        print("SKILLS PARTIAL")
        return 0
    print("SKILLS PASS" if ok else "SKILLS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

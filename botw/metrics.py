"""Session measures in game time. Wall time and renderer presents never enter these counts."""

import math
from collections import Counter

from .state import CELL_SIZE, cell


ACTIVITIES = ("ground", "air", "glide", "swim", "climb", "fight", "interact", "idle")


def _activity(row, recent_damage):
    """Assign one category per interval, with interaction, combat and climbing taking priority.

    Interaction includes events, movies, menus and load transitions. Combat requires a
    fight skill or an enemy within 15 units and damage on either side in the last five
    game seconds. All climbing counts, even hanging still. Travel requires the moving
    flag or nonzero measured velocity. Remaining time is idle.
    """
    # A skill knows which ticks advanced a dialogue, including the tap that ended it.
    if row.get("interacting", any(row.get(field) for field in ("event", "menu", "movie", "loading"))):
        return "interact"
    enemy = row.get("enemy_distance")
    if row.get("skill") == "fight" or (recent_damage and enemy is not None and enemy <= 15):
        return "fight"
    if row["mode"] == "climb" or row.get("moving") or any(row.get("velocity", ())):
        return row["mode"]
    return "idle"


def _variety(skills):
    """Shannon entropy over labelled decisions divided by log(distinct labels), or None if absent."""
    if not skills:
        return None
    if len(skills) == 1:
        return 0.0
    total = sum(skills.values())
    return -sum(n / total * math.log(n / total) for n in skills.values()) / math.log(len(skills))


def compute(run, cell_size=CELL_SIZE) -> dict:
    """Summarise one load_run result.

    Duration is elapsed game frames / configured step. Each decision's end observation
    describes the preceding interval. Time shares are frame-weighted. Coverage counts
    distinct floor(x/size), floor(z/size) cells and visits count decision endpoints in
    each, excluding loading screens. Repetition is the fraction of all decisions in
    cells first observed strictly over 60 game seconds earlier. Progress times are
    first detections since the initial hold. Counts use the last available collectibles
    sample. Risk sums quarter-hearts lost and death transitions, including lethal damage.
    """
    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Expected a positive cell size")
    rows, meta = run["steps"], run["meta"]
    rate = meta["step"]
    first = rows[0] if rows else {}
    origin = meta.get("start_frame", first.get("game_frame", 0) - first.get("frames", 0))
    counts, skills, times = Counter(), Counter(), Counter()
    seen, progress = {}, {}
    damage = deaths = repeats = 0
    last_damage = -math.inf
    previous = origin
    events = iter(run["events"])
    event = next(events, None)
    episode = None
    records = meta.get("progress") or {}
    collectibles = records.get("collectibles", {})
    for row in rows:
        if episode != row.get("episode"):
            episode = row.get("episode")
            last_damage = -math.inf
        frame = row["game_frame"]
        elapsed = frame - previous
        if elapsed < 0 or elapsed != row.get("frames", elapsed):
            raise ValueError(f"Inconsistent game frame {frame} after {previous}")
        previous = frame
        while event and event["game_frame"] <= frame:
            key, payload = event["kind"], event["payload"]
            if key == "progress":
                progress.setdefault(payload["step"], (event["game_frame"] - origin) / rate)
            if key in ("damage", "enemy_damage", "enemy_killed"):
                last_damage = event["game_frame"]
            if key == "damage":
                damage += payload["amount"]
            elif key == "died":
                deaths += 1
            event = next(events, None)
        if row.get("loading"):
            last_damage = -math.inf
        else:
            x, z = cell(row["position"], cell_size)
            key = f"{x},{z}"
            counts[key] += 1
            repeats += frame - seen.setdefault(key, frame) > 60 * rate
        times[_activity(row, frame - last_damage <= 5 * rate)] += elapsed
        if row.get("skill"):
            skills[row["skill"]] += 1
        sample = row.get("progress", {}).get("collectibles")
        if sample and (not collectibles or sample.get("state") == "ready"):
            collectibles = sample
    if isinstance(collectibles.get("towers"), str):
        names = [name for name in collectibles["towers"].split(", ") if name]
        collectibles = dict(collectibles, towers=len(names), tower_names=names)
    frames = previous - origin
    return dict(seconds=frames / rate, decisions=len(rows), coverage=len(counts), cell_size=cell_size,
                visits=dict(counts), time_split={k: times[k] / frames if frames else 0.0 for k in ACTIVITIES},
                progress=progress, collectibles=collectibles, damage=damage, deaths=deaths,
                repetition=repeats / len(rows) if rows else 0.0, variety=_variety(skills))

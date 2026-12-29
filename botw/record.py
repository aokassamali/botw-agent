"""A run is a directory of independent, flushed JSON lines and optional frame-named PNGs."""

import json
import re
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from .metrics import compute
from .state import EventTracker, Layout, Snapshot


def _plain(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Cannot record {type(value).__name__}")


def _write(path, value):
    path.write_text(json.dumps(value, default=_plain, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _append(file, row):
    file.write(json.dumps(row, default=_plain, separators=(",", ":"), allow_nan=False) + "\n")
    file.flush()


class Recorder:
    """Create a unique child of run_dir. Each step describes the action and its resulting state.

    Supply start_frame in meta or call begin() at the initial hold. Passing frames on each
    step checks the game's counter against the requested duration, including during loads.
    """

    def __init__(self, run_dir, meta, *, on_events=None):
        now = datetime.now(timezone.utc)
        self.meta = dict(label="run", build=None, seed=None, start=None, layout=Layout(), step=20)
        self.meta.update(meta, started=now.isoformat())
        label = re.sub(r"[^A-Za-z0-9_-]+", "-", self.meta["label"]).strip("-")[:40] or "run"
        self.run_dir = Path(run_dir) / f"{now:%Y%m%dT%H%M%S.%fZ}-{label}"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "shots").mkdir()
        _write(self.run_dir / "meta.json", self.meta)
        self._steps = (self.run_dir / "steps.jsonl").open("x", encoding="utf-8")
        self._events = (self.run_dir / "events.jsonl").open("x", encoding="utf-8")
        self._tracker = EventTracker()
        self._on_events = on_events
        self._progress = None
        self.frame = self.meta.get("start_frame")
        self.menu_frames = 0
        self.movie_frames = self.movie_real_seconds = 0
        self._episode = None
        self._offset = 0

    def begin(self, snapshot: Snapshot):
        """Remember the starting point and already-reached milestones without counting a decision."""
        if self._tracker.previous:
            raise ValueError("Run already started")
        self.frame = snapshot.link.game_frame
        self._progress = snapshot.progress
        self.meta.update(start_frame=self.frame, start_position=snapshot.link.position, progress=self._progress)
        _write(self.run_dir / "meta.json", self.meta)
        for event in self._tracker.update(snapshot):
            _append(self._events, event)

    def begin_episode(self, snapshot: Snapshot, name: str):
        """Join independent trials on a single skill clock, excluding setup and reloads.

        Keep the source frame on each row. Never compare health or actors across trials.
        """
        self._episode = name
        if self.frame is None:
            self.begin(snapshot)
            return
        self._offset = self.frame - snapshot.link.game_frame
        self._tracker.previous = None
        baseline = replace(snapshot, link=replace(snapshot.link, game_frame=self.frame))
        for event in self._tracker.update(baseline):
            _append(self._events, event)

    def step(self, snapshot: Snapshot, action=None, *, skill=None, args=None, frames=None, interacting=None,
             menu_frames=0, movie_real_seconds=None):
        source = snapshot.link.game_frame
        if self._offset:
            snapshot = replace(snapshot, link=replace(snapshot.link, game_frame=source + self._offset))
        link = snapshot.link
        if frames is None:
            frames = link.game_frame - self.frame if self.frame is not None else 0
        if frames < 0 or (self.frame is not None and (not frames or self.frame + frames != link.game_frame)):
            raise ValueError(f"Game frame gap from {self.frame} to {link.game_frame} for {frames} frames")
        events = self._tracker.update(snapshot)
        nearest = min((t.distance for t in snapshot.things if t.kind == "enemy"), default=None)
        # The world can disappear during Continue. Never log a stale position as a visit.
        row = dict(game_frame=link.game_frame, frames=frames, hour=link.hour,
                   temperature=link.temperature, zone=link.zone,
                   position=None if link.loading else link.position,
                   mode=link.mode, moving=link.moving, sprinting=link.sprinting, velocity=link.velocity,
                   life=link.life, max_life=link.max_life, stamina=link.stamina, event=link.event,
                   movie=link.movie, menu=link.menu, loading=link.loading, dead=link.dead,
                   facing_a=link.facing_a, facing_b=link.facing_b, camera=None if link.loading else snapshot.camera,
                   enemy_distance=nearest, target=snapshot.target, action=action, skill=skill,
                   args=args or {}, events=events)
        if self._episode is not None:
            row.update(episode=self._episode, source_game_frame=source)
        if interacting is not None:
            row["interacting"] = interacting
        if menu_frames:
            row["menu_frames"] = menu_frames
            self.menu_frames += menu_frames
        if movie_real_seconds is not None:
            # The final movie step can already show the next text box.
            row["movie_real_seconds"] = movie_real_seconds
            self.movie_frames += frames
            self.movie_real_seconds += movie_real_seconds
        if snapshot.progress is not None and snapshot.progress != self._progress:
            self._progress = row["progress"] = snapshot.progress
        _append(self._steps, row)
        for event in events:
            _append(self._events, event)
        self.frame = link.game_frame
        if events and self._on_events:
            self._on_events(events)
        return events

    def screenshot(self, game):
        if self.frame is None:
            raise ValueError("Record the current frame before taking a screenshot")
        return game.screenshot(self.run_dir / "shots" / f"{self.frame}.png")

    def close(self):
        if not self._steps.closed:
            self._steps.close()
            self._events.close()
            _write(self.run_dir / "summary.json", compute(load_run(self.run_dir)))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_run(run_dir):
    """Read a closed or still-running session into JSON-compatible dictionaries and lists."""
    root = Path(run_dir)

    def lines(name):
        with (root / name).open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.endswith("\n")]

    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    rows = lines("steps.jsonl")
    positions = {meta.get("start_frame"): meta.get("start_position")}
    positions.update((row["game_frame"], row["position"]) for row in rows)
    shots = []
    for path in (root / "shots").glob("*.png"):
        # Player shots carry both the decision number and the held frame.
        match = re.fullmatch(r"(?:decision-\d+-)?(\d+)", path.stem)
        if match:
            frame = int(match[1])
            shots.append(dict(game_frame=frame, position=positions.get(frame), path=f"shots/{path.name}"))
    summary = root / "summary.json"
    run = dict(meta=meta, steps=rows, events=lines("events.jsonl"),
               shots=sorted(shots, key=lambda s: (s["game_frame"], s["path"])),
               summary=json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None)
    session = root / "session.json"
    if session.exists():
        run["session"] = json.loads(session.read_text(encoding="utf-8"))
    if (root / "decisions.jsonl").exists():
        # Keep the large request/response logs on disk. A stop counts as a
        # decision, but only executed skills contribute to skill variety.
        actions = []
        with (root / "decisions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    record = json.loads(line)
                    if "decision" in record:
                        actions.append(record.get("action") if record.get("acted") else None)
        run["player_actions"] = actions
    return run

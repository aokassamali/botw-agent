"""Hold one game on the box and serve one player over a loopback JSON-lines socket."""

import argparse
import base64
import json
import math
import signal
import socket
import time
from collections import Counter, deque
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

from .. import saves
from ..game import Compositor, GameConfig, GameError, GameGone, GameTimeout
from ..record import Recorder
from ..report import write_report
from ..skills import bridges, fight, run
from ..skills.eval import start_game
from ..state import Progress, transition_snapshot
from .actions import PLAYER_SKILLS, SCHEMAS, player_skills
from .base import DIALOGUE_SECONDS, HISTORY_SIZE, NOTEBOOK_SIZE, action_seconds, remember, validate_action
from .observation import PlayerObserver, compass, describe, nearby, owned_runes, pouch_counts, visible_water


def _image(path):
    if Image is None:
        data = path.read_bytes()
    else:
        buffer = BytesIO()
        with Image.open(path) as image:
            image.convert("RGB").save(buffer, "JPEG", quality=85)
        data = buffer.getvalue()
    return base64.b64encode(data).decode("ascii")


class Session:
    def __init__(self, game, root, meta, *, movie_clock=time):
        self.game = game
        self.movie_clock = movie_clock
        self.rate = game.config.step
        self.observer = PlayerObserver()
        self._hidden = {}
        self.snapshot = None
        self.progress = None
        self.pouch = {"items": []}
        # The port reports remaining stamina only. Learn larger wheels as in navigation.
        self.max_stamina = 1000
        self.decisions = self.deaths = 0
        self._outcomes = {}
        self._calls = 0
        self._tokens = Counter()
        self._costs = Counter()
        self.continued = False
        self.events = []
        self.next_capture = None
        self.dialogue = {}
        self.views = []
        self.recorder = Recorder(root / "runs", meta, on_events=self._events)
        self.folder = self.recorder.run_dir
        self.log = self.folder / "decisions.jsonl"
        self.closed = False

    def start(self):
        self.log.touch()
        self.game.step(0)
        self.game.data("set god_mode false")
        saves.autosave(self.game, True)
        state = self.game.state()
        if state["event"] == saves.DEATH_EVENT or (state.get("life") is not None and state["life"] <= 0):
            self.snapshot = transition_snapshot(self.game, state)
        else:
            self._ready()
        self.recorder.begin(self.snapshot)

    def _ready(self):
        self.snapshot = self.observer.read(self.game, reset=True)
        self.progress = Progress.read(self.game, self.progress, position=self.snapshot.link.position)
        self.snapshot.progress = self.progress

    @property
    def seconds(self):
        rec = self.recorder
        frames = rec.frame - rec.meta["start_frame"] - rec.menu_frames - rec.movie_frames
        return frames / self.rate + rec.movie_real_seconds

    def _events(self, events):
        self.events.extend(events)
        for event in events:
            if event.kind == "event_start":
                self.next_capture = event.game_frame

    def _capture(self, link):
        # Keep the schedule across act boundaries, even if a cutscene spans several.
        if self.next_capture is None or link.game_frame >= self.next_capture:
            path = self.folder / "shots" / f"dialogue-{self.decisions:06d}-{link.game_frame}.png"
            self.dialogue[link.game_frame] = self.game.screenshot(path)
            self.next_capture = link.game_frame + 90
        return self.next_capture - link.game_frame

    def _trim_dialogue(self):
        # Event changes can add samples between the regular 90-frame captures.
        # Once the call ends, keep the endpoints and four evenly spaced views.
        frames = list(self.dialogue)
        if len(frames) <= 6:
            return
        keep = {frames[0], frames[-1]}
        for i in range(1, 5):
            target = frames[0] + i * (frames[-1] - frames[0]) / 5
            keep.add(min((f for f in frames if f not in keep), key=lambda f: abs(f - target)))
        for frame in frames:
            if frame not in keep:
                self.dialogue.pop(frame).unlink()

    def _view(self, snapshot):
        dx, _, dz = snapshot.camera
        direction, degrees = compass(dx, dz)
        path = f"shots/view-{self.decisions:06d}-{direction}-{snapshot.link.game_frame}.png"
        self.game.screenshot(self.folder / path)
        self.views.append(dict(direction=direction, degrees=degrees, file=path))

    def _record_continue(self, frames, *, pressed, ready):
        if ready:
            self._ready()
        else:
            self.snapshot = transition_snapshot(self.game, self.game.state(), self.snapshot)
        self.recorder.step(self.snapshot, frames=frames, skill="continue", interacting=True,
                           args=dict(press_a=pressed, ready=ready))

    def _continue(self):
        # A lethal hit can precede the death event by a few frames.
        for _ in range(4):
            if self.snapshot.link.event == saves.DEATH_EVENT:
                break
            self.game.step(15)
            self._record_continue(15, pressed=False, ready=False)
        saves.continue_after_death(self.game, on_step=self._record_continue)
        self.deaths += 1
        self.continued = True

    def observe(self):
        # The skill runner can also return a transition with no nearby reading.
        if self.snapshot.link.dead:
            self._continue()
        self.observer.track(self.snapshot, self.game)
        link = self.snapshot.link
        trunks = {}
        if not (link.event or link.movie or link.menu or link.loading):
            self.pouch = self.game.pouch()
            visible = nearby(self.snapshot.things, self.observer.hidden)
            for actor, trunk in bridges.observe(self.game, link, visible).items():
                trunks[actor] = trunk.survey(self.game, link.game_frame)
            # The tick recorder samples progress once per second. A skill may
            # have changed a flag since the last sample and just returned.
            self.progress = Progress.read(self.game, self.progress, position=link.position)
        self.max_stamina = max(self.max_stamina, link.stamina or 0)
        text = describe(self.snapshot, self.pouch, self.progress, self.max_stamina, self.events, self.continued,
                        hidden_ids=self.observer.hidden, held_by=self.observer.held_by, trunks=trunks,
                        water=visible_water(self.game, self.snapshot))
        # The act reply includes the next observation before the previous decision is logged.
        self._hidden.pop(self.decisions - 1, None)
        hidden = []
        for t in self.snapshot.things:
            if t.id in self.observer.hidden_ids:
                hidden.append(dict(name=t.name, id=t.id))
            elif t.id in self.observer.occluded:
                hidden.append(dict(name=t.name, id=t.id, reason="no line of sight"))
        self._hidden[self.decisions + 1] = hidden
        shot = f"shots/decision-{self.decisions + 1:06d}-{link.game_frame}.png"
        if not (self.folder / shot).exists():
            self.game.screenshot(self.folder / shot)
        return dict(text=text, screenshot=_image(self.folder / shot), shot=shot,
                    media_type="image/jpeg" if Image is not None else "image/png",
                    view_shots=[dict(view, data=_image(self.folder / view["file"])) for view in self.views],
                    dialogue_shots=[_image(path) for path in self.dialogue.values()],
                    dialogue_files=[str(path.relative_to(self.folder)) for path in self.dialogue.values()],
                    game_seconds=self.seconds, deaths=self.deaths, decision=self.decisions, dead=link.dead)

    def act(self, name, args, seconds=None):
        if seconds is None:
            seconds = action_seconds(name)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Expected nonnegative game seconds")
        if name == "dialogue":
            seconds = min(seconds, DIALOGUE_SECONDS)
        self.decisions += 1
        self.events.clear()
        self.dialogue.clear()
        self.views.clear()
        self.continued = False
        try:
            result = self._execute(name, args, seconds)
        finally:
            self._trim_dialogue()
        if name == "fight" and "life_before" not in result["info"]:
            # Visibility checks can refuse a target before the skill runs.
            result["info"].update(fight.health(self.snapshot.link.life))
        self._outcome(self.decisions, name, result)
        return result

    def _pickup(self, before):
        # The runner skips inventory reads during events. The item may already be in the pouch.
        try:
            self.pouch = self.game.pouch()
        except (GameGone, GameTimeout):
            raise
        except GameError:
            return None  # The pouch can disappear during a scene.
        gained = pouch_counts(self.pouch) - before
        return next(iter(gained), None)

    def _execute(self, name, args, seconds):
        cls = PLAYER_SKILLS.get(name) if isinstance(name, str) else None
        if cls is None:
            return dict(success=False, reason="bad skill", info={}, game_seconds=0)
        try:
            validate_action(name, SCHEMAS[name], args, strict=False)
            target = args.get("target")
            if target is not None or name == "fight":
                self.observer.check_sight(self.game, self.snapshot)
                hidden = self.observer.hidden
                if target in hidden:
                    return dict(success=False, reason="no target", info={}, game_seconds=0)
                if target is None:
                    # Fight's scripted default searches the unfiltered engine snapshot.
                    enemy = next((t for t in self.snapshot.things
                                  if t.ordinary_enemy and (t.life or 0) > 0 and t.id not in hidden), None)
                    if enemy is None:
                        return dict(success=False, reason="no target", info={}, game_seconds=0)
                    args = dict(args, target=enemy.id)
                elif not any(t.id == target for t in nearby(self.snapshot.things, hidden)):
                    raise ValueError("Choose an id from the nearby list")
                if name == "interact" and target in self.observer.held_by:
                    return dict(success=False, reason="held by someone else", info={}, game_seconds=0)
            if name == "use_rune" and args["rune"] not in owned_runes(self.progress):
                raise ValueError("Choose a rune listed in your state")
            skill = cls(**{k: v for k, v in args.items() if v is not None})
            if name == "look_around":
                skill.on_view = self._view
        except (ValueError, TypeError, OverflowError) as exc:
            return dict(success=False, reason="bad arguments", info=dict(error=str(exc)), game_seconds=0)
        before = pouch_counts(self.game.pouch()) if name == "interact" else None
        result = run(self.game, skill, budget_frames=math.floor(seconds * self.rate + 1e-9),
                     recorder=self.recorder, observer=self.observer, on_event=self._capture,
                     movie_clock=self.movie_clock)
        self.snapshot = result.snapshot
        self.progress = self.snapshot.progress or self.progress
        # Only dialogue reports the names of the scenes it advanced.
        info = {k: v for k, v in result.info.items() if k not in ("by_kind", "yaw_error")
                and (k != "events" or name == "dialogue")}
        if name == "fight" and "enemies" in info:
            self.observer.check_sight(self.game, self.snapshot)
            info["enemies"] = [e for e in info["enemies"] if e["id"] not in self.observer.hidden]
        if "by_kind" in result.info:
            self.observer.check_sight(self.game, self.snapshot)
            info["seen"] = self.observer.seen(result.info["by_kind"])
        reason = "view changed" if result.reason == "yaw changed" else result.reason
        success = result.success
        link = self.snapshot.link
        if before is not None and reason == "budget" and (link.event or link.movie or link.menu):
            if item := self._pickup(before):
                success, reason = True, "success"
                info["picked_up"] = item
        return dict(success=success, reason=reason, info=info, game_seconds=result.game_seconds(self.rate))

    def _outcome(self, decision, action, result):
        # A direct act can have no log, or a later log can report an observation error.
        self._outcomes[decision] = (action, None if result["success"] else result["reason"])

    def _add_usage(self, record):
        self._calls += record.get("calls", len(record.get("attempts", ())))
        usage = record.get("usage", {})
        self._tokens["input_tokens"] += usage.get("input_tokens", 0)
        self._tokens["output_tokens"] += usage.get("output_tokens", 0)
        self._tokens["cache_read_input_tokens"] += usage.get("cache_read_input_tokens",
                                                             usage.get("cached_input_tokens", 0))
        via = record.get("via", "api" if "cost" in record else None)
        if via in ("api", "claude-code"):
            self._costs[via] = round(self._costs[via] + record.get("cost", 0), 12)

    def _memory(self):
        history, notes = deque(maxlen=HISTORY_SIZE), deque(maxlen=NOTEBOOK_SIZE)
        last_result = None
        with self.log.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if "decision" not in record:
                    continue
                remember(record, history, notes)
                last_result = record["result"]
        return dict(history=list(history), notes=list(notes), last_result=last_result,
                    calls=self._calls, costs=dict(self._costs))

    def _log(self, record):
        if not isinstance(record, dict):
            raise ValueError("Expected a log object")
        if "decision" in record:
            record = dict(record, hidden=self._hidden.get(record["decision"], []))
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        if "decision" in record:
            self._add_usage(record)
            self._outcome(record["decision"], record.get("action"), record["result"])
        # A final stop or interrupted request has no corresponding act.
        if "acted" in record and record.get("decision") == self.decisions + 1:
            self.decisions += 1

    def request(self, message):
        op = message["op"]
        if op == "hello":
            seconds = message.get("decision_seconds", 10)
            return dict(skills=player_skills(seconds), step=self.rate, run=self.folder.name,
                        decision_seconds=seconds, **self._memory())
        if op == "observe":
            return dict(observation=self.observe())
        if op == "act":
            result = self.act(message.get("skill"), message.get("args", {}), message.get("seconds"))
            observation = self.observe()
            # Append the completed decision before writing the reply to the socket.
            # On an observation error the client logs the failure instead.
            if message.get("record") is not None:
                record = dict(message["record"], result=result)
                if self.views:
                    record["captured_views"] = self.views
                self._log(record)
            return dict(result=result, observation=observation)
        if op == "log":
            self._log(message["record"])
            return {}
        if op == "close":
            return dict(summary=self.close(message["reason"], message.get("debrief_usage")))
        raise ValueError(f"Unknown host operation {op!r}")

    def close(self, reason, debrief_usage=None):
        # The debrief has no decision, even when it took multiple attempts.
        self._add_usage(debrief_usage or {})
        actions = Counter(name for name, _ in self._outcomes.values() if isinstance(name, str))
        failures = Counter(failure for _, failure in self._outcomes.values() if failure)
        summary = dict(reason=reason, game_seconds=self.seconds, decisions=self.decisions, deaths=self.deaths,
                       calls=self._calls, **self._tokens,
                       game_seconds_per_decision=self.seconds / self.decisions if self.decisions else 0,
                       actions=dict(actions), failures=dict(failures))
        if self._costs:
            summary["cost"] = round(sum(self._costs.values()), 12)
            if "claude-code" in self._costs:
                summary["cost_type"] = "notional"
        (self.folder / "session.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        self.closed = True
        self.recorder.close()
        write_report(self.folder)
        return summary


def serve(session, connection):
    with connection.makefile("rb") as reader:
        for line in reader:
            try:
                fields = session.request(json.loads(line))
                reply = json.dumps(dict(ok=True, **fields), separators=(",", ":"), allow_nan=False)
            except Exception as exc:
                reply = json.dumps(dict(ok=False, error=str(exc)))
            connection.sendall((reply + "\n").encode())
            if session.closed:
                return


def serve_players(session, port):
    with socket.create_server(("127.0.0.1", port), backlog=1) as listener:
        print(f"HOST READY {listener.getsockname()[1]}", flush=True)
        while not session.closed:
            with listener.accept()[0] as connection:
                try:
                    serve(session, connection)
                except OSError:
                    # A broken SSH forward leaves the session at its current hold.
                    pass


def _terminate(signum, frame):
    raise SystemExit(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--port", type=int, default=7911)
    parser.add_argument("--label", default="player")
    parser.add_argument("--root", type=Path, default=GameConfig().root)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    config = GameConfig(root=args.root, display=not args.fake)
    config.app_command = [str(config.root / "ours/AppRun"), "run"]
    meta = dict(label=args.label, start=args.start, step=config.step, build="fake" if args.fake else "ours")
    with ExitStack() as stack:
        display = Compositor(config)
        display.start()
        stack.callback(display.stop)
        game = start_game(config, args.start, args.fake)
        stack.callback(game.stop)
        session = Session(game, config.root, meta)
        stack.callback(session.recorder.close)
        session.start()
        print(f"Run folder {session.folder}", flush=True)
        previous = signal.signal(signal.SIGTERM, _terminate)
        try:
            serve_players(session, args.port)
        finally:
            signal.signal(signal.SIGTERM, previous)
            if not session.closed:
                session.close("SIGTERM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

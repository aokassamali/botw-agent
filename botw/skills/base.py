"""One held game, one bounded decision at a time."""

import math
import time
from dataclasses import dataclass, field, replace

from ..game import GameError
from ..saves import MENU_FRAMES
from ..state import Layout, LinkState, Progress, Snapshot, StateObserver
from ..vec_env import Action
from ..watermap import installed
from .footing import WALK, check_step
from .water import WaterGrid


@dataclass
class Status:
    done: bool = False
    success: bool = False
    reason: str = ""
    info: dict = field(default_factory=dict)


@dataclass
class Result(Status):
    frames: int = 0
    interaction_frames: int = 0
    snapshot: Snapshot | None = None
    menu_frames: int = 0
    movie_frames: int = 0
    movie_real_seconds: float = 0

    @property
    def active_frames(self):
        """Only these frames run at the game's fixed rate."""
        return self.frames - self.menu_frames - self.movie_frames

    def game_seconds(self, rate):
        return self.active_frames / rate + self.movie_real_seconds


class Skill:
    """Argument values are plain data so a player can construct a skill from the registry."""

    name = ""
    description = ""
    arguments = {}
    auto_dialogue = True
    skip_movies = False
    charge_movie_time = False

    def __init__(self, **args):
        self.args = args

    def start(self, ctx):
        pass

    def tick(self, ctx) -> Status:
        raise NotImplementedError

    def after_step(self, ctx, previous):
        """Observe every held result, including a dialogue, death or the last budgeted stride."""

    def finish(self, ctx, status):
        """Collect final readings even when the runner stopped for death or the frame budget."""
        pass


SKILLS: dict[str, type[Skill]] = {}
MENU_LIMIT = 32 * MENU_FRAMES
WORLD_WAIT_LIMIT = 360
MOVIE_LIMIT = 20
MOVIE_POLL = 0.05
SKIP_HOLD = 0.4
SKIP_GAP = 0.3
SKIP_WAIT = 2.0
SKIP_ATTEMPTS = 3
MAX_BRAKES = 5


class _Budget(Exception):
    pass


class Context:
    """Skills advance once per tick. The runner owns real-time movie playback."""

    def __init__(self, game, budget, observer, recorder, skill):
        self.game = game
        self.frame_budget = budget
        self.pitch_deadline = None
        self.crossing_deadline = None
        self.observer = observer
        self.recorder = recorder
        self.skill = skill
        self.frames = self.interaction_frames = self.menu_frames = self.scene_frames = 0
        self.movie_frames = self.movie_real_seconds = self.skip_attempts = 0
        self.movie_skipped = False
        self.slowed_frames = 0
        self.brakes = 0
        self.events = []
        self.event_stride = None
        self.interrupted_at = None
        self.no_world_since = None
        self.info = {}
        self.held = frozenset()
        self.target = None
        self.progress = None
        self._next_progress = 0
        self._advanced = False
        try:
            state = game.state()
        except GameError as exc:
            state = self._missing_state(exc)
        self.snapshot = self._read(state, reset=True)
        self.life_before = self.last_life = self.link.life
        self.life_lost = 0
        self.moved = False
        if recorder is not None and recorder.frame is None:
            recorder.begin(self.snapshot)

    @property
    def link(self):
        return self.snapshot.link

    @property
    def budget(self):
        # Pitch and crossing deadlines use the raw frame counter.
        return self.frame_budget + self.movie_frames

    @property
    def remaining(self):
        spent = self.frames - self.menu_frames - self.movie_frames
        if self.skill.charge_movie_time:
            spent += math.ceil(self.movie_real_seconds * self.game.config.step - 1e-8)
        return max(0, self.frame_budget - spent)

    def _missing_state(self, exc):
        # The batch was drained. Never repeat a step just because its
        # subsequent state read failed. Verify the hold on the step clock.
        if str(exc) != "'state' failed: No world loaded":
            raise exc
        clock = self.game.step_status()
        if not clock.get("held"):
            raise GameError("Lost frame hold during world transition") from exc
        if not hasattr(self, "snapshot"):
            # A new call can begin in the middle of a movie. Retry the
            # initial read at the same hold before stepping a world load.
            try:
                return self.game.state()
            except GameError as retry:
                if str(retry) != str(exc):
                    raise
        elif self.link.movie:
            # Video playback can outlive the world. Keep polling on the
            # movie clock, including while the event name is unavailable.
            return dict(game_frame=clock["game_frame"], event=self.link.event, movie=True, life=self.link.life)
        return dict(game_frame=clock["game_frame"], loading=True)

    def _read(self, state, reset=False):
        event = state.get("event", "")
        life = state.get("life")
        missing = state.get("loading") and not (event or state.get("movie") or state.get("game_menu"))
        snapshot = None
        if not (event or state.get("movie") or state.get("game_menu") or missing or (life is not None and life <= 0)):
            try:
                snapshot = self.observer.read(self.game, reset=reset)
                self.pouch = self.game.pouch()
                if self.recorder is not None and self.frames >= self._next_progress:
                    self.progress = Progress.read(self.game, self.progress, position=snapshot.link.position)
                    self._next_progress = self.frames + self.game.config.step
            except GameError as exc:
                if not str(exc).endswith("No world loaded"):
                    raise
                missing = True
        if missing:
            state = dict(state, loading=True)
            if self.no_world_since is None:
                self.no_world_since = self.frames
        else:
            self.no_world_since = None
        if missing or event.startswith("Demo"):
            self.interrupted_at = state["game_frame"]
        if snapshot is None or missing:
            # A Demo can outlast the world or end before the camera returns.
            # Keep the script suspended, including between those two holds.
            old = None if reset else self.snapshot
            pos = {} if missing or (old and state.get("movie")) else self.game.pos()
            if "x" not in pos:
                pos = dict(zip("xyz", old.link.position if old else (0, 0, 0)))
            link = LinkState.from_replies(pos, state, old.link if old else None, step=self.game.config.step)
            snapshot = Snapshot(link, old.camera if old else (0, 0, 1))
            if reset:
                self.pouch = {"items": []}
        scene = snapshot.link.scene_name
        if scene and (reset or self.link.scene_name != scene):
            self.events.append(scene)
        snapshot.target = self.target
        snapshot.progress = self.progress
        return snapshot

    def walking_water(self):
        """Every skill has the local ground reading, even without a walking plan."""
        route = getattr(self.skill, "route", None)
        source = route.water.floor if route else installed(self.game)
        if source and self.snapshot.ground:
            return WaterGrid(source, self.snapshot.ground, offset=self.link.position[1], game=self.game)
        return source

    def _check_walk(self, n, commands, timber, ledge):
        """Inspect the scheduled stick and buttons while the world is still held.

        World steering already set the stick. Policies and player controls
        can also supply it alongside the buttons in this very batch.
        """
        controls = self.game.ask_many([*commands, "input"])[-1]
        self.moved |= bool(controls["l.x"] or controls["l.y"])
        view = self.snapshot.camera
        for command in commands:
            if command.startswith("look ") and command.split()[1] not in ("keep", "status", "stop"):
                yaw = math.radians(float(command.split()[1]))
                view = math.sin(yaw), 0, math.cos(yaw)
        water = self.walking_water() if controls["l.x"] or controls["l.y"] else None
        drop = check_step(self.game, self.link, view, controls, n, timber=timber, ledge=ledge, water=water)
        if not drop:
            return n, None, None
        right, up = controls["l.x"], controls["l.y"]
        self.walk_input = right, up
        if drop.brake:
            right = up = 0
        elif not drop.release_sprint:
            n = min(n, 2)
            scale = min(1, WALK / math.hypot(right, up))
            right, up = right * scale, up * scale
        return n, (right, up), drop

    def _trace_footing(self, n, drop, narrow):
        braking = drop and drop.brake
        if not braking:
            self.slowed_frames += n
        trace = getattr(self.skill, "trace", None)
        if trace:
            vx, _, vz = self.link.velocity
            hazard = "water" if drop and drop.water else "drop"
            trace(dict(frame=self.frames, frames=n, position=self.link.position,
                       goal=self.target[::2] if self.target else None,
                       outcome=("braked at " if braking else "slowed at ") + hazard,
                       measured_speed=math.hypot(vx, vz) / self.game.config.step,
                       velocity=self.link.velocity, facing=self.link.facing_b, camera=self.snapshot.camera,
                       requested_stick=self.walk_input if drop else None, brakes=self.brakes,
                       turn_clearance=narrow, slowed_frames=self.slowed_frames,
                       **(vars(drop) if drop else {})))

    def wait_for_stop(self, since, *, centering=False):
        """Take a fresh stationary reading before steering after a mantle or brake."""
        elapsed = self.link.game_frame - since
        # The first observation of a new call has no previous position,
        # so its default zero velocity cannot prove a stop.
        speed = math.hypot(*self.link.velocity) / self.game.config.step
        if self.frames and elapsed > 0 and self.link.facing_b and speed <= 0.001:
            return None
        if elapsed >= 60:
            return Status(True, False, "no route", dict(why="could not settle on the ground"))
        return self.advance(1, "stick l 0 0", "release b", "release x", centering=centering)

    def advance(self, n, *commands, menu=False, quick=False, action=None, retreat=False, centering=False,
                replan=False, timber=False, grip=False, ledge=False, narrow=False, _closing=False) -> Status:
        """The pause screen and held quick wheels have a separate, finite allowance."""
        paused = self.link.menu or quick
        if self._advanced or type(n) is not int or not 1 <= n <= (MENU_FRAMES if paused or menu else 16):
            raise ValueError("Use one advance per tick, up to 16 game frames (240 in menus)")
        if paused:
            if not _closing and (self.menu_frames + n > MENU_LIMIT or (quick and not self.remaining)):
                raise _Budget
        elif self.no_world_since is not None:
            # Only the runner can advance during this bounded pause. Let
            # the world return even if the action budget has just expired.
            n = min(n, WORLD_WAIT_LIMIT - (self.frames - self.no_world_since))
        elif not self.remaining and self.crossing_deadline is not None:
            n = min(n, self.crossing_deadline - self.frames)
        elif (not self.remaining and self.pitch_deadline is not None
                and (centering or self.link.mode in ("climb", "air", "glide"))):
            n = min(n, self.pitch_deadline - self.frames)
        elif not retreat or self.remaining:
            n = min(n, self.remaining)
        if n <= 0:
            raise _Budget
        self._advanced = True
        pending = commands
        status = Status()
        # On the cut end the first reading of a sideways slide can be
        # mid-jump. Check the landing even before Link touches down.
        if ((self.link.mode == "ground" or (timber and self.link.mode == "air"))
                and not paused and not self.link.loading
                and not self.link.event and not self.link.movie):
            n, left, drop = self._check_walk(n, commands, timber, ledge)
            pending = ()  # Commands were queued at the hold before reading input.
            if drop:
                if drop.water and ("water" not in self.info
                                   or drop.water["edge_distance"] < self.info["water"]["edge_distance"]):
                    self.info["water"] = drop.water
                # The climber verifies a grip and the bridge measures its
                # mount independently. A brake cancels even those jumps.
                cancel = {"b", "x"} if drop.brake or not (grip or timber or drop.release_sprint) else {"b"}
                pending = (f"stick l {left[0]} {left[1]} {n}", *(f"release {key}" for key in sorted(cancel)))
                # Record the applied input, without a cancelled sprint or jump.
                replaced = ("stick l ", *(f"{op} {key}" for op in ("press", "hold", "release") for key in cancel))
                commands = tuple(c for c in commands if not c.startswith(replaced)) + pending
                if action is not None:
                    self.held = action.buttons - cancel
                    action = replace(action, left=left, buttons=self.held)
                if drop.brake:
                    self.brakes += 1
                    detail = dict(vars(drop))
                    if drop.water:
                        detail.update(why="water", nearest_dry=self.link.position)
                    else:
                        detail.pop("water")
                        detail["why"] = "unsafe drop ahead"
                    status = Status(not replan or self.brakes >= MAX_BRAKES, False, "no route", detail)
            if drop or narrow:
                self._trace_footing(n, drop, narrow)
        try:
            replies = self.game.ask_many([*pending, f"step {n}", "state"],
                                         timeout=self.game.config.io_timeout + n * 0.25)
            step, state = replies[-2:]
            if not (step.get("held") and step.get("parked") and step.get("frames") == n):
                raise GameError(f"Lost frame hold during {self.skill.name} ({step})")
        except GameError as exc:
            state = self._missing_state(exc)
        self._observe_step(state, n, commands if action is None else action, paused=paused)
        return status

    def _observe_step(self, state, n, action, *, paused=False, movie_seconds=None):
        if state["game_frame"] != self.link.game_frame + n:
            raise GameError(f"Lost frame hold during {self.skill.name} ({state})")
        self.frames += n
        paused = movie_seconds is None and (paused or bool(state.get("game_menu")))
        if movie_seconds is not None:
            self.movie_frames += n
            self.movie_real_seconds += movie_seconds
            if self.pitch_deadline is not None:
                self.pitch_deadline += n
            if self.crossing_deadline is not None:
                self.crossing_deadline += n
        elif paused:
            self.menu_frames += n
        elif self.link.scene_name:
            self.scene_frames += n
        interacting = bool(self.link.scene_name or paused or self.no_world_since is not None)
        if interacting:
            self.interaction_frames += n
        previous = self.link
        self.snapshot = self._read(state)
        self.moved |= previous.position != self.link.position
        life = 0 if self.link.dead else self.link.life
        if life is not None:
            if self.last_life is not None:
                self.life_lost += max(0, self.last_life - life)
            self.last_life = life
        self.skill.after_step(self, previous)
        if self.recorder is not None:
            self.recorder.step(self.snapshot, action,
                               skill=self.skill.name, args=self.skill.args, frames=n, interacting=interacting,
                               menu_frames=n if paused else 0, movie_real_seconds=movie_seconds)

    def play_movie(self, clock, on_event):
        """Keep feeding frames to the video player, timing both playback and input in real seconds."""
        self.held = frozenset()
        self.game.release()
        left = MOVIE_LIMIT - self.movie_real_seconds
        if self.skill.charge_movie_time:
            left = min(left, self.remaining / self.game.config.step)
        last = clock.monotonic()
        deadline = last + left
        next_button, ready_at = "x", last
        commands = ("release all",)
        while self.link.movie and not self.link.dead and last < deadline - 1e-9:
            stride = on_event(self.link) if on_event else None
            now = clock.monotonic()
            button = None
            if self.skill.skip_movies and now >= ready_at - 1e-9:
                # Only start a round if both holds fit. Keep polling in the
                # gap so a natural ending doesn't send + into the next scene.
                if next_button == "plus" and deadline - now >= SKIP_HOLD - 1e-9:
                    button = "plus"
                elif (next_button == "x" and self.skip_attempts < SKIP_ATTEMPTS
                      and deadline - now >= 2 * SKIP_HOLD + SKIP_GAP - 1e-9):
                    button = "x"
                    self.skip_attempts += 1
            if button:
                self.game.hold(button)
                commands += (f"hold {button}",)
                end = min(deadline, clock.monotonic() + SKIP_HOLD)
            else:
                end = min(deadline, now + MOVIE_POLL)
                if now < ready_at - 1e-9:
                    end = min(end, ready_at)
            frames = 0
            try:
                while True:
                    n = min(2, stride or 2)
                    step = self.game.step(n)
                    if not (step.get("held") and step.get("parked") and step.get("frames") == n):
                        raise GameError(f"Lost frame hold during movie ({step})")
                    frames += n
                    remaining = end - clock.monotonic()
                    if remaining > 0:
                        clock.sleep(min(MOVIE_POLL, remaining))
                    if clock.monotonic() >= end - 1e-9:
                        break
            finally:
                if button:
                    self.game.release(button)
            if button == "x":
                next_button, ready_at = "plus", clock.monotonic() + SKIP_GAP
            elif button == "plus":
                next_button, ready_at = "x", clock.monotonic() + SKIP_WAIT
            try:
                state = self.game.state()
            except GameError as exc:
                state = self._missing_state(exc)
            now = clock.monotonic()
            self._observe_step(state, frames, commands, movie_seconds=now - last)
            last = now
            # There is no skip event. The movie flag can lag confirmation
            # by over a second, so watch for it throughout the reply window.
            if (not self.link.movie and self.skip_attempts and next_button == "x"
                    and now <= ready_at + 1e-9):
                self.movie_skipped = True
            commands = (f"release {button}",) if button else ()

    def close_menu(self):
        """Back out of nested screens even at a budget cut. Stop pressing B once control returns."""
        if not self.link.menu or self.link.movie:
            return
        self.game.release()
        # A cut can catch a screen mid-transition, when the first press is ignored.
        for _ in range(8):
            for elapsed in range(0, MENU_FRAMES, 8):
                self._advanced = False
                commands = ("press b 4",) if not elapsed else ()
                self.advance(8, *commands, _closing=True)
                if not self.link.menu:
                    self._advanced = False
                    return
        raise GameError("Game menu still open after eight B presses")


class PolicySkill(Skill):
    layout = Layout()

    def policy(self, vector) -> Action:
        # M11: Asad writes this
        raise NotImplementedError

    def tick(self, ctx):
        action = self.policy(ctx.snapshot.vector(self.layout))
        commands = action.commands(ctx.held)
        ctx.held = action.buttons
        return ctx.advance(4, *commands, action=action)


def run(game, skill, *, budget_frames, recorder=None, observer=None, on_event=None, movie_clock=time) -> Result:
    """Drive one skill, including any dialogue interruptions. Leave the game held and neutral.

    on_event(link) runs at each event hold. It may request a shorter stride to
    capture a particular frame without changing the cadence of the A presses.
    """
    if type(budget_frames) is not int or budget_frames < 0:
        raise ValueError("budget_frames must be a nonnegative integer")
    try:
        if not game.step(0).get("parked"):
            raise GameError("Skill requires a step hold")
        game.release()
        ctx = Context(game, budget_frames, observer or StateObserver(radius=100, things=128), recorder, skill)
        ctx.close_menu()  # Recover an inventory left open before this call.
        try:
            started = False
            status = Status()
            until_press = 0
            while True:
                if ctx.link.dead:
                    status = Status(True, False, "died")
                    break
                ctx._advanced = False
                try:
                    if ctx.link.movie:
                        ctx.play_movie(movie_clock, on_event)
                        until_press = 0
                        if ctx.link.movie and not ctx.link.dead:
                            status = Status(True, False, "scene still running", dict(scene_still_running=True))
                            break
                        continue
                    if ctx.no_world_since is not None:
                        left = WORLD_WAIT_LIMIT - (ctx.frames - ctx.no_world_since)
                        if left <= 0:
                            why = f"No world loaded for {WORLD_WAIT_LIMIT} frames"
                            status = Status(True, False, "no route" if skill.name == "go_to" else "world unavailable",
                                            dict(why=why))
                            break
                        ctx.held = frozenset()
                        ctx.advance(min(left, 2 if ctx.crossing_deadline is not None else 8), "release all")
                        continue
                    in_event = ctx.link.scene_name
                    ctx.event_stride = on_event(ctx.link) if in_event and on_event else None
                    if in_event and skill.auto_dialogue:
                        ctx.held = frozenset()
                        commands = () if until_press else ("release all", "press a 3")
                        until_press = until_press or 12
                        n = min(until_press, ctx.event_stride or 12)
                        if ctx.crossing_deadline is not None:
                            # Regain steering promptly when the event releases control.
                            n = min(n, 2)
                        ctx.advance(n, *commands)
                        until_press -= n
                        continue
                    until_press = 0
                    if status.done:
                        break
                    if not started:
                        skill.start(ctx)
                        started = True
                    status = skill.tick(ctx)
                    if not status.done and not ctx._advanced:
                        raise GameError(f"{skill.name} did not advance or finish")
                except _Budget:
                    status = Status(True, False, "budget")
                    break
        finally:
            ctx.close_menu()
        skill.finish(ctx, status)
        if ctx.link.dead:
            game.journey = game.tree_swing = None
            game.trunks = {}
        info = {**ctx.info, **status.info}
        if ctx.movie_frames or ctx.link.movie:
            info.update(movie=ctx.link.movie, movie_real_seconds=ctx.movie_real_seconds,
                        movie_skipped=ctx.movie_skipped)
        if status.reason == "budget" and ctx.link.scene_name:
            info["scene_still_running"] = True
        if ctx.moved:
            info.update(life_before=ctx.life_before, life_after=ctx.last_life, life_lost=ctx.life_lost)
        if ctx.events:
            info["events"] = ctx.events
        return Result(True, status.success, status.reason, info, ctx.frames, ctx.interaction_frames, ctx.snapshot,
                      ctx.menu_frames, ctx.movie_frames, ctx.movie_real_seconds)
    finally:
        game.release()

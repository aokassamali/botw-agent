"""One held game, one bounded decision at a time."""

from dataclasses import dataclass, field

from ..game import GameError
from ..state import Layout, LinkState, Progress, Snapshot, StateObserver
from ..vec_env import Action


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


class Skill:
    """Argument values are plain data so a player can construct a skill from the registry."""

    name = ""
    description = ""
    arguments = {}

    def __init__(self, **args):
        self.args = args

    def start(self, ctx):
        pass

    def tick(self, ctx) -> Status:
        raise NotImplementedError


SKILLS: dict[str, type[Skill]] = {}


class _Budget(Exception):
    pass


class Context:
    """Skills may read the game at a hold. All time passes through advance, once per tick."""

    def __init__(self, game, budget, observer, recorder, skill):
        self.game = game
        self.budget = budget
        self.observer = observer
        self.recorder = recorder
        self.skill = skill
        self.frames = self.interaction_frames = 0
        self.events = []
        self.info = {}
        self.held = frozenset()
        self.target = None
        self.progress = None
        self._next_progress = 0
        self._advanced = False
        self.snapshot = self._read(game.state(), reset=True)
        if recorder is not None and recorder.frame is None:
            recorder.begin(self.snapshot)

    @property
    def link(self):
        return self.snapshot.link

    @property
    def remaining(self):
        return self.budget - self.frames

    def _read(self, state, reset=False):
        # During death and cutscenes the camera, ray caster or inventory may disappear.
        event = state.get("event", "")
        life = state.get("life")
        if event or state.get("game_menu") or state.get("loading") or (life is not None and life <= 0):
            old = None if reset else self.snapshot
            pos = self.game.pos()
            if "x" not in pos:
                pos = dict(zip("xyz", old.link.position if old else (0, 0, 0)))
            link = LinkState.from_replies(pos, state, old.link if old else None, step=self.game.config.step)
            snapshot = Snapshot(link, old.camera if old else (0, 0, 1))
            if reset:
                self.pouch = {"items": []}
        else:
            snapshot = self.observer.read(self.game, reset=reset)
            self.pouch = self.game.pouch()
            if self.recorder is not None and self.frames >= self._next_progress:
                self.progress = Progress.read(self.game, self.progress, position=snapshot.link.position)
                self._next_progress = self.frames + self.game.config.step
        if event and (reset or self.link.event != event):
            self.events.append(event)
        snapshot.target = self.target
        snapshot.progress = self.progress
        return snapshot

    def advance(self, n, *commands, menu=False, action=None) -> Status:
        """Send inputs and advance one tick, trimming the final tick to the exact budget."""
        if self._advanced or type(n) is not int or not 1 <= n <= (240 if menu else 16):
            raise ValueError("Use one advance per tick, up to 16 game frames (240 in menus)")
        n = min(n, self.remaining)
        if n <= 0:
            raise _Budget
        self._advanced = True
        replies = self.game.ask_many([*commands, f"step {n}", "state"],
                                     timeout=self.game.config.io_timeout + n * 0.25)
        step, state = replies[-2:]
        if not (step.get("held") and step.get("parked") and step.get("frames") == n
                and state["game_frame"] == self.link.game_frame + n):
            raise GameError(f"Lost frame hold during {self.skill.name} ({step})")
        self.frames += n
        interacting = bool(self.link.event or self.link.menu or self.link.movie or menu)
        if interacting:
            self.interaction_frames += n
        self.snapshot = self._read(state)
        if self.recorder is not None:
            self.recorder.step(self.snapshot, commands if action is None else action,
                               skill=self.skill.name, args=self.skill.args, frames=n, interacting=interacting)
        return Status()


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


def run(game, skill, *, budget_frames, recorder=None, observer=None) -> Result:
    """Drive one skill, including any dialogue interruptions. Leave the game held and neutral."""
    if type(budget_frames) is not int or budget_frames < 0:
        raise ValueError("budget_frames must be a nonnegative integer")
    try:
        if not game.step(0).get("parked"):
            raise GameError("Skill requires a step hold")
        game.release()
        ctx = Context(game, budget_frames, observer or StateObserver(radius=100, things=128), recorder, skill)
        started = False
        status = Status()
        while True:
            if ctx.link.dead:
                status = Status(True, False, "died")
                break
            ctx._advanced = False
            try:
                if ctx.link.event:
                    ctx.held = frozenset()
                    ctx.advance(12, "release all", "press a 3")
                    continue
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
        info = {**ctx.info, **status.info}
        if ctx.events:
            info["events"] = ctx.events
        return Result(True, status.success, status.reason, info, ctx.frames, ctx.interaction_frames, ctx.snapshot)
    finally:
        game.release()

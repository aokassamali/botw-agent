"""Player-only controls and the public interface to the scripted skills."""

import math

from ..skills import SKILLS, Skill, Status
from ..vec_env import _BUTTONS
from .instructions import player_skill


def _condition(link):
    return dict(position=link.position, mode=link.mode, life=None if link.life is None else link.life / 4)


class Controls(Skill):
    name = "controls"
    auto_dialogue = False
    properties = dict(buttons=dict(type="array", items=dict(type="string", enum=sorted(_BUTTONS))),
                      hold_frames=dict(type="integer"), stick=dict(type=["number", "null"]),
                      camera=dict(type=["number", "null"]), frames=dict(type="integer"))
    schema = dict(type="object", properties=properties, required=list(properties), additionalProperties=False)

    def start(self, ctx):
        self.started = ctx.frames - ctx.movie_frames
        ctx.info["before"] = ctx.info["after"] = _condition(ctx.link)

    def tick(self, ctx):
        elapsed = ctx.frames - ctx.movie_frames - self.started
        remaining = self.args["frames"] - elapsed
        if remaining == 0:
            return Status(True, True, "success")
        commands = []
        camera, stick = self.args.get("camera"), self.args.get("stick")
        if not elapsed:
            if camera is not None:
                # The port measures from south toward east.
                commands.append(f"look {180 - camera % 360} keep")
            duration = min(self.args["hold_frames"], remaining)
            commands.extend(f"press {key} {duration}" for key in dict.fromkeys(self.args["buttons"]))
        n = min(remaining, 4 if stick is not None else 16, ctx.event_stride or 16)
        if stick is not None:
            # Stick up follows the camera. Recompute as the view turns.
            dx, _, dz = ctx.snapshot.camera
            view = math.atan2(dx, -dz)
            if ctx.link.menu:
                view = 0
            elif not elapsed and camera is not None:
                view = math.radians(camera % 360)
            angle = math.radians(stick % 360) - view
            commands.append(f"stick l {math.sin(angle)} {math.cos(angle)} {n}")
        status = ctx.advance(n, *commands)
        ctx.info["after"] = _condition(ctx.link)
        return status


PLAYER_SKILLS = {**SKILLS, Controls.name: Controls}


def player_skills(seconds=10):
    return [player_skill(name, cls.schema, seconds) for name, cls in PLAYER_SKILLS.items()]


SCHEMAS = {s["name"]: s["schema"] for s in player_skills()}

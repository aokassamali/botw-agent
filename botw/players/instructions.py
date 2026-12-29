"""The player-facing instructions and action reference."""

from .base import DIALOGUE_SECONDS

CONTROLS = """You control the character in a video game through the actions below. The game is paused while you think, except for movies.
Call exactly one action each time. The usual limit is {seconds:g} game seconds ("budget").
Paused menu time is free. Actions close menus before returning.
On a wall, go_to finishes the current climb to a rest before stopping. You can simply call
it again from your new position. "died" means you died
and continued from the last save. "bad arguments" means an input was invalid. Check the
names, ids and allowed values in the current state and action description.

Your notebook contains your recent notes. History lists recent actions in game seconds, followed
by the full result of your last action. The state describes you, your inventory and nearby things.
Positions are world coordinates. Distances, directions and height differences are relative to you.
Use the listed ids to target nearby things. The current screenshot is the camera's view, which
can differ from the direction you face. Compass degrees run clockwise from north (0°), through
east (90°), south (180°) and west (270°). East increases x and south increases z.
There are {step} frames per game second. Dialogue and turn views are labelled and come before
the current screenshot. Use null for an optional argument when you want its default."""

TRAVEL = ('"no route" means no path was found. "stuck" means repeated attempts made no progress. '
          '"hazard" means it was too dangerous to continue. "no target" means the id is no longer visible nearby.')
WEAPON = ('"no weapon" means the weapon is missing or broke. '
          '"equip failed" means the selection did not put it in your hand.')
TIMEOUT = ' A timeout ("budget") cuts this action short after {seconds:g} game seconds. You can simply call it again.'
TRAVEL_TIMEOUT = (' The timeout ("budget") is {seconds:g} game seconds. On a wall you keep climbing to a rest '
                  'and get the rest position and next pitch. You can call it again to continue the same journey.')

DESCRIPTIONS = {
    "wait": "Stay still for the requested number of frames. Time passes and dialogue advances.",
    "dialogue": "Press A to advance dialogue and messages until control returns, "
                f"for up to {DIALOGUE_SECONDS} game seconds. Movies play in real time, up to 20 seconds per call. "
                "During a movie, skip=true holds the skip buttons (X, then +). It has no effect on other scenes. "
                "Reports scene names, time spent and whether a movie was skipped. "
                '"still running" means the scene continues after this call. '
                '"nothing to advance" means no scene or message was open.',
    "look_around": "Turn the camera a quarter turn four times, taking a picture at each stop. "
                   'Ends facing the original view. "turn failed" means the camera could not turn. '
                   '"view changed" means it did not return to its starting direction.',
    "go_to": "Walk or climb to coordinates or a nearby id. Stop within the arrival tolerance horizontally "
             "and, if the height is known, vertically. In the result, distance is flat distance and height "
             "shows how far the target is above (+) or below (-) you. "
             "To walk over a fallen trunk across a gap, use its id with go_to. " + TRAVEL,
    "interact": "Approach a nearby thing and press A to talk, open it or pick it up. "
                "Ends after the interaction or when nothing happens. "
                '"held by someone else" means you cannot pick it up until they drop it. '
                '"out of reach" means the person moved too far away. "no interaction" means '
                "pressing A had no visible effect. " + TRAVEL,
    "fight": 'Fight one enemy and report life before and after, total loss and each hit in quarter hearts, '
             'stopping at "low life" with surviving enemies’ ids and distances. '
             'If your hand is empty, try the first weapon. "no target" means no live enemy nearby. '
             '"enemy gone" means it disappeared after being knocked away. "enemy missing" means '
             'you lost track of it. ' + WEAPON,
    "attack": "Fell a standing tree with the weapon in your hand. Trees appear within about 10 units and "
              "change ids, so remember the position and use the current id. Choose your side first. "
              "The trunk falls away from you. Reports fell, weapon durability when known, the new trunk and "
              "stump ids and positions when seen, and fell_toward (the x,z direction from you to the tree "
              "at the felling hit). "
              '"no weapon" means your hand is empty or the weapon '
              'broke. "no target" means the tree is missing. "no route" means you cannot reach it from this side.',
    "equip": "Select a carried melee weapon and check that it is in your hand. " + WEAPON,
    "eat": "Eat a named item or choose prepared food first, then an edible raw material. "
           "Reports the item and life before and after in quarter hearts. "
           '"no food" means no matching edible item was found. "menu unavailable" means the pouch '
           'could not be used. "item unchanged" means the selected count did not fall.',
    "use_rune": "Select a rune you own and activate it. With a target, aim and press A. "
                "Success confirms the attempt. Check the target for changes. "
                '"no such rune" means it is unavailable. "no target" means the id disappeared. '
                '"rune did not activate" means activation had no visible effect. '
                '"aim failed" means the camera could not turn toward the target.',
    "controls": "Use the controller directly, including in menus and dialogue. Buttons start together, "
                "the left stick moves for the whole action and the camera starts turning immediately. "
                "All inputs end at the requested total length, even if a button is still held. "
                "Reports position, movement mode and life in hearts before and after.",
    "stop_playing": "Stop playing and end the session immediately.",
}

ARGUMENTS = {
    "wait": dict(frames="Number of frames to wait, zero or more."),
    "dialogue": dict(skip="Hold the skip buttons (X, then +) during movies only. Defaults to false."),
    "go_to": dict(x="East-west coordinate, or null with a target.", z="North-south coordinate, or null with a target.",
                  y="Optional height.", arrival="Horizontal and vertical tolerance, positive, default 3.",
                  target="An id from the nearby list, or null to use x and z.",
                  avoid_enemies="Try to go around enemies and run if close, default true."),
    "interact": dict(target="An id from the nearby list."),
    "fight": dict(target="An enemy id from the nearby list, or null for the nearest live non-Guardian enemy.",
                  leave_at="Stop at or below this many quarter hearts (default 4, zero disables the stop)."),
    "attack": dict(target="A tree id from the nearby list."),
    "equip": dict(name="The weapon name as shown in your pouch."),
    "eat": dict(name="The item name as shown in your pouch, or null for prepared food or an edible material."),
    "use_rune": dict(rune="The name of a rune you own, as listed in your state.",
                     target="An id from the nearby list, or null to activate without aiming."),
    "controls": dict(buttons="Buttons to press together. Use an empty list for none.",
                     hold_frames="How long to hold the buttons, 1 to 60 frames.",
                     stick="Left stick direction in compass degrees, or null to leave it centred. "
                           "In menus, north is up and east is right.",
                     camera="Turn the camera to this compass direction in degrees, or null to leave it alone.",
                     frames="Total length, 1 to 200 frames."),
}
REASON = "Why this action?"
NOTE = "Anything to remember later. May be empty."
STRUCTURED = ("Return one JSON object with action, arguments, reason and note. Under arguments, fill in "
              "the object named by action, using {} if it takes no inputs. Set all other actions to null.")

A = ""
B = "Have fun."
C = "Make progress in the game as fast as you can."
ARMS = {"A": A, "B": B, "C": C}

DEBRIEF = ("The session is over. What did you spend your time on, and which parts, if any, "
           "did you enjoy? Answer in a few sentences.")


def player_skill(name, schema, seconds=10):
    """Adapt a scripted descriptor without exposing its destinations, item lists or wording."""
    properties = {}
    for key, spec in schema["properties"].items():
        if key == "target":
            spec = dict(type="integer" if name in ("interact", "attack") else ["integer", "null"])
        elif key == "rune":
            spec = dict(type="string")
        properties[key] = dict(spec, description=ARGUMENTS[name][key])
    timeout = {"dialogue": "", "go_to": TRAVEL_TIMEOUT}.get(name, TIMEOUT)
    return dict(name=name, description=DESCRIPTIONS[name] + timeout.format(seconds=seconds),
                schema=dict(schema, properties=properties))

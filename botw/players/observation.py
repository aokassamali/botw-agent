"""Describe the current hold using the player's surroundings and experience."""

import logging
import math
from collections import Counter

from ..game import GameError, GameGone, GameTimeout
from ..skills.scripted import RUNES
from ..skills.water import WaterGrid
from ..state import LANDMARKS, StateObserver
from ..watermap import installed, kind_name


_HIDDEN_NAMES = tuple(word.casefold().replace(" ", "") for word in (
    "Link", "Zelda", "Hyrule", "Breath of the Wild", "BOTW", *LANDMARKS,
    "shrine", "Paraglider", "Remote Bomb", *(r for r, _ in RUNES)))

_MARKER_PREFIXES = ("GameRom", "GameROM", "EnvSe", "Dm_", "AirWall", "LinkTag", "EventTag", "Area", "SoundTrig")
_MARKER_SUFFIXES = ("Fog", "Locator")
_CARRY_RADIUS = 1.5
_CARRY_TRAVEL = 5.0
_HOLDER_DISTANCE = 3.0


def compass(dx, dz):
    degrees = math.degrees(math.atan2(dx, -dz)) % 360
    point = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[math.floor(degrees / 45 + 0.5) % 8]
    return point, round(degrees) % 360


def _invisible(name, kind, distance):
    return (name in ("Link", "Item_Conductor") or name.startswith(_MARKER_PREFIXES)
            or name.endswith(_MARKER_SUFFIXES) or (kind == "armor" and distance <= _CARRY_RADIUS)
            or (distance <= 2 and name.startswith("Weapon_") and "sheath" in name.casefold()))


class PlayerObserver(StateObserver):
    """Track carried things across holds without removing anything from the skills' snapshots."""

    def __init__(self):
        super().__init__(radius=100, things=128)
        self.hidden_ids = set()
        self.occluded = set()
        self._rays_supported = True
        self._checked = None
        self._checked_things = ()
        self._close_positions = {}
        self.held_by = {}
        self._close_pairs = set()
        self._holder_frame = None

    def read(self, game, **kwargs):
        snapshot = super().read(game, **kwargs)
        self._track_carried(snapshot)
        return snapshot

    @property
    def hidden(self):
        return self.hidden_ids | self.occluded

    def check_sight(self, game, snapshot):
        """One batch for the player's current hold, shared with action validation."""
        if snapshot is self._checked and tuple(snapshot.things) == self._checked_things:
            return
        self.occluded.clear()
        candidates = [t for t in snapshot.things if t.distance > 3 and t.id not in self.hidden_ids]
        if self._rays_supported and candidates:
            x, y, z = snapshot.link.position
            eye = x, y + 1.5, z
            segments = []
            for thing in candidates:
                dx, dy, dz = thing.position
                for up in (0, 1):
                    segments.append((eye, (x + dx, y + dy + up, z + dz)))
            try:
                hits = game.rays(segments)
            except (GameGone, GameTimeout):
                raise
            except GameError:
                self._rays_supported = False
                logging.getLogger(__name__).warning("rays unavailable, skipping line of sight for this session")
            else:
                for i, thing in enumerate(candidates):
                    # The last 1.5 units can be the object's own collision shape.
                    if all(hits[k] is not None and hits[k] < 1 - 1.5 / math.dist(*segments[k])
                           for k in (2 * i, 2 * i + 1)):
                        self.occluded.add(thing.id)
        self._checked = snapshot
        self._checked_things = tuple(snapshot.things)

    def _track_carried(self, snapshot):
        position = snapshot.link.position
        close = {}
        for thing in snapshot.things:
            if thing.id in self.hidden_ids:
                continue
            if _invisible(thing.name, thing.kind, thing.distance):
                self.hidden_ids.add(thing.id)
            elif thing.distance <= _CARRY_RADIUS:
                # A pickup or a change of direction can happen partway through
                # a stretch of proximity. Any two holds in that stretch count.
                positions = self._close_positions.get(thing.id, set())
                if position not in positions and any(math.dist(p, position) >= _CARRY_TRAVEL for p in positions):
                    self.hidden_ids.add(thing.id)
                else:
                    positions.add(position)
                    close[thing.id] = positions
        # Missing or distant things must start a new stretch of following.
        self._close_positions = close

    def track(self, snapshot, game=None):
        # Check continuous following at every hold, but count only distinct
        # player observations as evidence that another character holds gear.
        self._track_carried(snapshot)
        if game is not None:
            self.check_sight(game, snapshot)
        if snapshot.link.game_frame == self._holder_frame:
            return
        self._holder_frame = snapshot.link.game_frame
        hidden = self.hidden
        characters = {t.id: t for t in snapshot.things
                      if t.kind in ("npc", "enemy") and t.id not in hidden}
        pairs = set()
        for gear in snapshot.things:
            if gear.kind not in ("weapon", "shield", "bow") or gear.id in hidden:
                continue
            # Losing sight of the holder isn't evidence of a drop.
            if holder := self.held_by.get(gear.id):
                current = characters.get(holder.id)
                if current and math.dist(gear.position, current.position) > _HOLDER_DISTANCE:
                    del self.held_by[gear.id]

            candidates = []
            for character in characters.values():
                if character.distance <= _HOLDER_DISTANCE:
                    continue
                distance = math.dist(gear.position, character.position)
                if distance <= _CARRY_RADIUS:
                    pair = (gear.id, character.id)
                    pairs.add(pair)
                    if pair in self._close_pairs:
                        candidates.append((distance, character.id))
            if candidates and gear.id not in self.held_by:
                self.held_by[gear.id] = characters[min(candidates)[1]]
        self._close_pairs = pairs

    def seen(self, by_kind):
        counts = Counter()
        # The four camera views can contain more ids than the current 128-actor hold.
        checked = {t.id for t in self._checked_things} if self._rays_supported and self._checked else None
        hidden = self.hidden
        for kind, group in by_kind.items():
            for actor in group:
                if _invisible(actor["name"], kind, actor["dist"]):
                    self.hidden_ids.add(actor["id"])
                elif actor["id"] not in hidden and (checked is None or actor["id"] in checked):
                    counts[kind] += 1
        return dict(counts)


def nearby(things, hidden_ids=()):
    visible = (t for t in things if t.id not in hidden_ids and not _invisible(t.name, t.kind, t.distance))
    return sorted(visible, key=lambda t: t.distance)[:25]


def _name(name, kind):
    # Some internal names give away a person's identity or an undiscovered location.
    if kind == "npc":
        return "Person"
    label = name.replace("_", "").replace(" ", "").casefold()
    return kind if any(word in label for word in _HIDDEN_NAMES) else name


def _hearts(value):
    return "unknown" if value is None else f"{value / 4:g}"


def _quantity(item):
    # Gear uses value for durability. Arrows share the bows page.
    category = item["category"]
    if category in ("weapons", "shields", "armor") or (category == "bows" and item["name"].startswith("Weapon_Bow")):
        return 1
    return max(1, item["value"])


def pouch_counts(pouch):
    counts = Counter()
    for item in pouch["items"]:
        counts[item["name"]] += _quantity(item)
    return counts


def _inventory(pouch):
    hand = "empty"
    pages = {}
    for item in pouch["items"]:
        category = item["category"]
        name = _name(item["name"], "item")
        if category == "weapons" and item["equipped"]:
            hand = name
        pages.setdefault(category, Counter())[name] += _quantity(item)
    yield f"In hand: {hand}."
    if not pages:
        yield "Pouch empty."
    for page, counts in pages.items():
        yield page.replace("_", " ").capitalize() + ": " + ", ".join(f"{n} × {name}" for name, n in counts.items())


def owned_runes(progress):
    owned = {s.flag for s in progress.steps.values() if s.found and s.value} if progress else set()
    return [name for name, flag in RUNES if flag in owned]


def _progress(progress):
    if progress is None:
        return ""
    lines = []
    runes = owned_runes(progress)
    if runes:
        lines.append(f"Runes: {', '.join(runes)}")
    glider = progress.steps.get("Paraglider")
    if glider and glider.found and glider.value:
        lines.append("Key items: Paraglider")
    cleared = progress.collectibles.get("shrines_cleared")
    if cleared is None:
        cleared = sum(1 for k, s in progress.steps.items() if k.startswith("Cleared ") and s.found and s.value)
    if cleared:
        lines.append(f"Shrines finished: {cleared}")
    return "\n".join(lines)


def _label(thing):
    return f"{_name(thing.name, thing.kind)} (id {thing.id})"


def _trunk(ridge, position):
    if ridge is None:
        return "fallen trunk, length and span unknown"
    ends = []
    for x, _, z in (ridge.start, ridge.end):
        dx, dz = x - position[0], z - position[2]
        ends.append(f"{math.hypot(dx, dz):.1f} {compass(dx, dz)[0]}")
    span = "across a gap" if ridge.bridge else "does not span a gap"
    return f"fallen trunk, {ridge.length:.1f} units long, ends {ends[0]} and {ends[1]}, {span}"


def _nearby(things, held_by, trunks, position):
    groups = {}
    for thing in things:
        dx, dy, dz = thing.position
        direction = compass(dx, dz)[0] if dx or dz else "here"
        line = f"{_label(thing)} {thing.distance:.1f} {direction}, height {dy:+.1f}"
        if thing.kind == "enemy":
            line += f", life {thing.life if thing.life is not None else 'unknown'}"
        if thing.kind == "trunk":
            line += ", " + _trunk(trunks.get(thing.id), position)
        if thing.id in held_by:
            line += f", held by {_label(held_by[thing.id])}"
        groups.setdefault(thing.kind, []).append(line)
    for kind, entries in groups.items():
        yield kind + ":\n  " + "\n  ".join(entries)


def _event(event):
    kind, data = event.kind, event.payload
    if kind in ("damage", "healed"):
        return f"{'Lost' if kind == 'damage' else 'Recovered'} {_hearts(data['amount'])} hearts."
    if kind in ("enemy_killed", "enemy_damage"):
        verb = "Killed" if kind == "enemy_killed" else "Hit"
        return f"{verb} {_name(data['name'], 'enemy')} (id {data['id']}) for {data['amount']} damage."
    if kind == "cell":
        return "Reached a new area."
    if kind == "progress":
        # Progress internally names locations. Only report what just happened.
        step = data["step"]
        if step.startswith("Entered "):
            return "Entered a shrine."
        if step.startswith("Cleared "):
            return "Finished a shrine."
        # New items and abilities appear in the inventory above.
        return step + "." if step in ("Left the cave", "Tower activated", "Left the plateau") else ""
    if kind == "mode_changed":
        return f"Changed from {data['previous']} to {data['mode']}."
    if kind in ("event_start", "event_end"):
        return f"Dialogue or scene {'started' if kind == 'event_start' else 'ended'}."
    return kind.replace("_", " ").capitalize() + "."


def visible_water(game, snapshot):
    """Report water within the local reading, whose heights are relative to Link."""
    grid = snapshot.ground
    if not grid or not (water := installed(game)):
        return []
    link = snapshot.link
    x, y, z = link.position
    fx, fz = link.facing_b or snapshot.camera[::2]
    closest = {}
    for cell, (_, kind) in WaterGrid(water, grid, offset=y, game=game).levels.items():
        a, b = grid.point(*cell)
        dx, dz = a - x, b - z
        distance = math.hypot(dx, dz)
        ahead = fx * dx + fz * dz > 0.7 * distance
        item = distance, not ahead, dx, dz
        if kind not in closest or item < closest[kind]:
            closest[kind] = item
    lines = []
    for kind, (distance, aside, dx, dz) in sorted(closest.items(), key=lambda p: p[1]):
        name = "freezing water" if kind == 4 else kind_name(kind)
        bearing = compass(dx, dz)[0]
        where = "here" if not distance else f"{round(distance, 1):g} units {bearing}" + ("" if aside else " ahead")
        lines.append(f"{name.capitalize()} {where}.")
    return lines


def describe(snapshot, pouch, progress, max_stamina, events, continued, *, hidden_ids=(), held_by=None, trunks=None,
             water=()):
    things = nearby(snapshot.things, hidden_ids)
    link = snapshot.link
    x, y, z = link.position
    stamina = "unknown" if link.stamina is None else f"{link.stamina / max_stamina:.0%}"
    hour = "unknown"
    if link.hour is not None:
        h, m = divmod(round(link.hour * 60) % 1440, 60)
        hour = f"{h:02d}:{m:02d}"
    lines = [f"You are at x {x:.1f}, y {y:.1f}, z {z:.1f}. +x is east, +z is south, +y is up."]
    directions = []
    if link.facing:
        point, degrees = compass(*link.facing)
        directions.append(f"Facing {point} ({degrees}°).")
    # During transitions the observer may only have the previous camera.
    dx, _, dz = snapshot.camera
    if not (link.event or link.movie or link.menu or link.loading) and math.hypot(dx, dz) > 1e-6:
        point, degrees = compass(dx, dz)
        directions.append(f"Camera looks {point} ({degrees}°).")
    if directions:
        lines.append(" ".join(directions))
    lines.append(f"Life {_hearts(link.life)} of {_hearts(link.max_life)} hearts. Stamina {stamina}. "
                 f"Mode {link.mode}. Time {hour}.")
    if link.temperature is not None:
        lines.append(f"Air temperature: {link.temperature:.1f} ({'cold' if link.cold else 'comfortable'})")
    lines.extend(water)
    lines.extend(_inventory(pouch))
    if items := _progress(progress):
        lines.append(items)
    if link.event or link.movie:
        lines.append("Dialogue or a scene is playing.")
    if link.menu:
        lines.append("A menu is open.")
    holders = {k: t for k, t in (held_by or {}).items() if t.id not in hidden_ids}
    if things:
        lines.append("Nearby, nearest first in each group:")
        lines.extend(_nearby(things, holders, trunks or {}, link.position))
    else:
        lines.append("Nothing nearby is visible.")
    if updates := " ".join(filter(None, map(_event, events))):
        lines.append("Since the last decision: " + updates)
    if continued:
        lines.append("You died and the game continued from its last save.")
    return "\n".join(lines)

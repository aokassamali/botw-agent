"""Synthetic practice scenes, equipment and combat for the control server.

BOTW_FAKE_SCENE selects skills (small arena), cliff, pond, plateau-open or fight-start.
BOTW_FAKE_RUNES lists the owned flags, separated by commas.
BOTW_FAKE_COLD_REGIONS overrides a scene with a JSON list of [west,north,east,south] rectangles.
BOTW_FAKE_FLAT_CAMP=1 removes the ledge on the approach to the plateau camp.
BOTW_FAKE_TEMP_LAG delays the thermometer by this many frames, without delaying damage.
BOTW_FAKE_NO_TEMPERATURE=1 simulates a port without patch 0010.
"""

import json
import math
import os
from collections import deque

from .game import POUCH_CATEGORIES


AXE = "Weapon_Lsword_032"
APPLE = "Item_Fruit_A"
NPC = "Npc_King_Vagrant001"
ENEMY = "Enemy_Bokoblin_Junior"

# The southern bands start beyond the camp. The western slope also
# reaches the snow north of these bands, on the way to the Korok rock.
SOUTH_COLD = ((-math.inf, 1960, -990, 2040), (-math.inf, 2040, -915, 2240),
              (-math.inf, 2240, -950, math.inf))
PLATEAU_COLD = ((-2000, 1700, -1168, 2500), *SOUTH_COLD)
CAMP = ((-952, 1955), (-949, 1950), (-958, 1955))
TEMP_RATE = 0.6
FOOT, CREST = 2034, 2044
WEST_SLOPE = -1167
SLIDE_LENGTH = 20


def category(name):
    for prefix, kind in (("Weapon_Bow_", "bows"), ("Weapon_Shield_", "shields"), ("Weapon_", "weapons"),
                         ("Armor_", "armor"), ("Item_Cook_", "food"), ("Item_Roast_", "food"),
                         ("Item_Conductor", "key_items")):
        if name.startswith(prefix):
            return kind
    return "materials"


class Practice:
    def __init__(self, game):
        self.game = game
        self.scene = os.getenv("BOTW_FAKE_SCENE", "")
        self.items = []
        self.runes = os.getenv("BOTW_FAKE_RUNES", "").split(",")
        self.rune = self.quick = 0
        self.active_rune = False
        self.enemy_life = 13
        self.camp_ledge = self.scene == "plateau-open" and os.getenv("BOTW_FAKE_FLAT_CAMP") != "1"
        self.picked_up = False
        self.landmarks = ()
        if self.scene in ("plateau-open", "fight-start"):
            from .state import LANDMARKS

            self.landmarks = tuple((*point, 95 if name == "Cave start" else 120)
                                   for name, point in LANDMARKS.items()) + (
                (-671.0, 189.0, 2032.0, 90), (-1060.1, 190.4, 1553.4, 90),
                (-1382.3, 249.3, 1858.0, 120), (-920.93, 220.65, 1871.83, 28),
                (-886.4, 212.95, 1841.22, 30), (-879.94, 209.87, 1804.99, 30))
            game.x, game.y, game.z = (-952.8, 224.70, 1868.9)
            if self.scene == "fight-start":
                game.x, game.y, game.z = (-886.40, 212.95, 1841.22)
                self.give(AXE)
                self.picked_up = True
        if game.warp:
            self.give("Item_Conductor")
        self.cold_regions = PLATEAU_COLD if self.landmarks else ()
        if "BOTW_FAKE_COLD_REGIONS" in os.environ:
            self.cold_regions = json.loads(os.environ["BOTW_FAKE_COLD_REGIONS"])
        self.thermometer = os.getenv("BOTW_FAKE_NO_TEMPERATURE") != "1"
        self.readings = deque(maxlen=int(os.getenv("BOTW_FAKE_TEMP_LAG", "0")) + 1)
        self.reset_temperature()

    def _cold(self):
        return any(w <= self.game.x <= e and n <= self.game.z <= s for w, n, e, s in self.cold_regions)

    def _target(self, cold):
        if not cold:
            return 15.4 - 0.03 * (self.game.y - 224.7) if self.landmarks else 15.4
        # Interpolate dawn and dusk. At 05:00 the measured value was -3.5.
        hour = self.game.hour % 24
        return -4.0 + min(2.0, max(0, min(hour - 4, 22 - hour) * 0.5))

    def reset_temperature(self):
        self.climbing = False
        self.slide = None
        self.cold_frames = 0
        self.warm_frames = 0
        cold = self._cold()
        self.temp = self._target(cold)
        self.readings.extend([(self.temp, cold)] * self.readings.maxlen)

    def air_frame(self):
        cold = self._cold()
        self.temp += max(-TEMP_RATE, min(TEMP_RATE, self._target(cold) - self.temp))
        self.readings.append((self.temp, cold))
        # A brief step across the boundary doesn't buy another full visit.
        if not cold:
            self.warm_frames += 1
            if self.warm_frames >= 20:
                self.cold_frames = 0
            return
        self.warm_frames = 0
        self.cold_frames += 1
        if self.cold_frames >= 208 and (self.cold_frames - 208) % 200 == 0:
            if self.game.settings.get("god_mode") != "true":
                self.game.life = max(0, self.game.life - 2)

    def temperature(self):
        temp, cold = self.readings[0]
        return dict(temp=round(temp, 2), zone=3 if cold else 0)

    def save(self):
        return dict(items=[dict(i) for i in self.items], enemy=self.enemy_life, picked=self.picked_up)

    def restore(self, record):
        self.reset_temperature()
        self.items = [dict(i) for i in record.get("items", [])]
        self.enemy_life = record.get("enemy", 13)
        self.picked_up = record.get("picked", False)
        self.active_rune = False

    def page(self, kind):
        return [item for item in self.items if item["category"] == kind]

    def give(self, name, count=1):
        kind = category(name)
        items = self.page(kind)
        gear = kind in ("weapons", "bows", "shields")
        for item in items:
            if not gear and item["name"] == name:
                item["value"] += count
                return
        value = 4700 if name == AXE and getattr(self.game, "wall", None) else 3000
        for i in range(count if gear else 1):
            self.items.append(dict(name=name, category=kind, slot=len(items)+i,
                                   value=value if gear else count,
                                   equipped=gear and not items and not i and not os.getenv("BOTW_FAKE_UNEQUIPPED")))
        self.items.sort(key=lambda item: POUCH_CATEGORIES.index(item["category"]))

    def switch(self, direction):
        weapons = self.page("weapons")
        if "up" in self.game.buttons:
            self.rune = max(0, min(7, self.rune + direction))
        elif "right" in self.game.buttons and weapons:
            self.quick = max(0, min(len(weapons)-1, self.quick + direction))

    def select(self):
        for i, item in enumerate(self.page("weapons")):
            item["equipped"] = i == self.quick

    def height(self, x, z):
        if self.scene == "cliff":
            return -12 if 5 <= x <= 15 and abs(z) <= 7 else 0
        if self.scene == "pond":
            return -1 if (x - 8)**2 + z*z < 3.25**2 else 0
        # Smooth hills near the four shrines, the tower and the cave. A flat meadow between them.
        height = 224.7 if self.landmarks else 0
        for a, y, b, radius in self.landmarks:
            if abs(x - a) < radius and abs(z - b) < radius:
                d2 = (x-a)**2 + (z-b)**2
                if d2 < radius**2:
                    height += (y-224.7) * (1 - d2 / radius**2)**2
        if self.landmarks:
            # The open meadow otherwise sends the planner east of the camp,
            # missing the western graze on the approach to Owa Daim.
            if self.camp_ledge and -990 <= x <= -880 and 1925 <= z <= 1945:
                height += 16
            # A climb to the southern crest, then a slide down its far face.
            if -1040 <= x <= -915 and FOOT <= z <= CREST + SLIDE_LENGTH:
                height += min((z - FOOT) * 0.55, (CREST + SLIDE_LENGTH - z) * 0.275)
            if 1700 <= z <= 2040 and WEST_SLOPE - 2 * SLIDE_LENGTH <= x <= WEST_SLOPE:
                height -= 0.35 * min(WEST_SLOPE - x, x - WEST_SLOPE + 2 * SLIDE_LENGTH)
        return height

    def slope(self, start):
        """Slide downhill until uphill input arrests the slide or the slope levels off."""
        g = self.game
        x, z = start
        if self.slide is None:
            if self.climbing and "b" in g.buttons and "l" not in g.sticks:
                self.slide = (0, -1, FOOT)
            elif -1040 <= g.x <= -915 and z < CREST <= g.z:
                self.slide = (0, 1, CREST + SLIDE_LENGTH)
            elif 1700 <= g.z <= 2040 and g.x <= WEST_SLOPE < x:
                self.slide = (-1, 0, WEST_SLOPE - SLIDE_LENGTH)
            self.slide_speed = 0.3
        sliding = self.slide is not None
        if sliding:
            dx, dz, end = self.slide
            if dx * (g.x - x) + dz * (g.z - z) < -0.01:
                self.slide_speed = max(0, self.slide_speed - 0.05)
            left = abs(end - (x if dx else z))
            distance = min(self.slide_speed, left)
            g.x, g.z = x + dx * distance, z + dz * distance
            g.y = self.height(g.x, g.z)
            if distance == left or self.slide_speed < 0.01:
                self.slide = None
        self.climbing = (not self.slide and -1040 <= g.x <= -915 and FOOT < g.z < CREST
                         and (self.climbing or g.z > z))
        return sliding

    def actors(self):
        if self.landmarks:
            enemy, axe, npc = (-879.94, 1804.99), (-920.93, 1871.83), (-940.5, 1879.5)
        else:
            enemy, axe, npc = (5, -6), (0, 4), (-5, 3)
        yield ENEMY, *enemy, self.enemy_life
        yield NPC, *npc, None
        if self.scene == "plateau-open":
            for x, z in CAMP:
                yield ENEMY, x, z, self.enemy_life
        if not self.picked_up:
            yield AXE, *axe, None
        for weapon in self.page("weapons"):
            if weapon["equipped"]:
                yield weapon["name"], self.game.x, self.game.z, None

    def play(self, old_y):
        g = self.game
        god = g.settings.get("god_mode") == "true"
        if old_y - g.y > 4 and not god:
            g.life = 0
        for name, x, z, life in self.actors():
            distance = math.hypot(x - g.x, z - g.z)
            if name == NPC and distance < 2.3 and self.scene in ("skills", "plateau-open"):
                # A conversation must be possible even when collision keeps Link out of reach.
                dx, dz = ((g.x - x) / distance, (g.z - z) / distance) if distance else (0, 1)
                g.x, g.z = x + dx * 2.3, z + dz * 2.3
                g.y = self.height(g.x, g.z)
                distance = 2.3
            if name == ENEMY and life and not g.no_enemy and distance <= 2.5 and "y" in g.buttons:
                if any(i["equipped"] for i in self.page("weapons")):
                    self.enemy_life -= 1
                    if self.enemy_life % 4 == 1 and not god:
                        g.life = max(0, g.life - 1)
            if "a" in g.buttons and g.story:
                if name == AXE and distance <= 1.1 and not self.picked_up:
                    self.give(AXE)
                    self.picked_up = True
                    g.story.event, g.story.wait, g.story.taps = "Demo002_0", 24, 2
                    break
                facing = (x - g.x) * g.facing[0] + (z - g.z) * g.facing[1]
                if name == NPC and distance <= 3 and facing > 0.8 * distance:
                    g.story.event, g.story.wait, g.story.taps = "Talk", 6, 3
                    break
        if g.life <= 0 and g.story:
            g.story.event, g.story.wait = "Demo006_0", 1950

"""Synthetic practice scenes, equipment and combat for the control server.

BOTW_FAKE_SCENE selects skills (small arena), cliff, pond, plateau-open or fight-start.
BOTW_FAKE_RUNES lists the owned flags, separated by commas.
"""

import math
import os

from .game import POUCH_CATEGORIES


AXE = "Weapon_Lsword_032"
APPLE = "Item_Fruit_A"
NPC = "Npc_King_Vagrant001"
ENEMY = "Enemy_Bokoblin_Junior"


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
        self.picked_up = False
        self.landmarks = ()
        if self.scene in ("plateau-open", "fight-start"):
            from .state import LANDMARKS

            self.landmarks = tuple((*point, 95 if name == "Cave start" else 120)
                                   for name, point in LANDMARKS.items()) + (
                (-671.0, 189.0, 2032.0, 90), (-1060.1, 190.4, 1553.4, 90),
                (-1382.3, 249.3, 1858.0, 120), (-920.93, 220.65, 1871.83, 28),
                (-886.4, 212.95, 1841.22, 30), (-879.94, 209.87, 1804.99, 30))
            game.x, game.y, game.z = (-952.79, 224.70, 1868.88)
            if self.scene == "fight-start":
                game.x, game.y, game.z = (-886.40, 212.95, 1841.22)
                self.give(AXE)
                self.picked_up = True
        if game.warp:
            self.give("Item_Conductor")

    def save(self):
        return dict(items=[dict(i) for i in self.items], enemy=self.enemy_life, picked=self.picked_up)

    def restore(self, record):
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
        for i in range(count if gear else 1):
            self.items.append(dict(name=name, category=kind, slot=len(items)+i,
                                   value=3000 if gear else count,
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
        return height

    def actors(self):
        if self.landmarks:
            enemy, axe, npc = (-879.94, 1804.99), (-920.93, 1871.83), (-940.5, 1879.5)
        else:
            enemy, axe, npc = (5, -6), (0, 4), (-5, 3)
        yield ENEMY, *enemy, self.enemy_life
        yield NPC, *npc, None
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

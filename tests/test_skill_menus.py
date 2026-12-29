"""World time and menu cleanup at the player host's ten-second action boundary."""

from contextlib import contextmanager
from unittest.mock import patch

import pytest

from botw.fake_game import fake_config
from botw.game import Game
from botw.players.host import Session
from botw.record import load_run
from botw.skills import Skill, run
from botw.skills import base


@contextmanager
def player(root, *items):
    config = fake_config(root, step=30, extra_env={"BOTW_FAKE_SCENE": "skills",
                                                   "BOTW_FAKE_RUNES": "IsGet_Obj_IceMaker"})
    with Game(config) as game:
        game.step(0)
        game.data("life 4")
        for name in items:
            game.data(f"give {name}")
        game.step(1)
        host = Session(game, root, {"step": config.step})
        host.start()
        try:
            yield host
        finally:
            host.close("test")


@pytest.mark.parametrize("items,expected", [
    (["Item_Fruit_A"], "Item_Fruit_A"),
    (["Item_Mushroom_E 3"], "Item_Mushroom_E"),
    (["Item_Ore_A", "Item_Fruit_A", "Item_Cook_B_01"], "Item_Cook_B_01"),
    ([f"Item_Test_{i}" for i in range(27)] + ["Item_Mushroom_E"], "Item_Mushroom_E"),
    (["Item_Ore_A", "Item_PlantGet_O", "Item_Enemy_00"], None),
])
def test_eat_in_ten_seconds(tmp_path, items, expected):
    with player(tmp_path, *items) as host:
        before = host.game.state()["game_frame"]
        reply = host.request(dict(op="act", skill="eat", args={"name": None}, seconds=10))
        result = reply["result"]
        assert result["game_seconds"] == host.seconds == reply["observation"]["game_seconds"] == 0
        assert not host.game.state()["game_menu"] and not host.snapshot.link.menu
        if expected:
            assert result["success"] and result["info"]["item"] == expected
            assert result["info"]["life_before"] == 4 and result["info"]["life_after"] == 6
            assert host.game.state()["game_frame"] - before > 300
        else:
            assert result["reason"] == "no food" and host.snapshot.link.life == 4
            assert host.game.state()["game_frame"] == before
        assert host.act("wait", {"frames": 30}, 10)["game_seconds"] == host.seconds == 1
    recording = load_run(host.folder)
    assert recording["session"]["game_seconds"] == recording["summary"]["seconds"] == 1
    assert sum(s["frames"] - s.get("menu_frames", 0) for s in recording["steps"]) == 30


def test_menu_ceiling_closes_and_the_next_action_can_eat(tmp_path):
    with player(tmp_path, "Item_Mushroom_E 3") as host:
        # Cut in the inventory, including while inputs are still debounced.
        with patch.object(base, "MENU_LIMIT", 300):
            result = host.act("eat", {}, 10)
        assert result["reason"] == "budget" and host.seconds == 0
        assert not host.game.state()["game_menu"] and not host.snapshot.link.menu
        assert host.act("eat", {}, 10)["success"]
        assert host.act("eat", {}, 10)["success"]
        assert host.snapshot.link.life == 8 and host.seconds == 0


def test_interrupted_skill_returns_to_gameplay(tmp_path):
    class Interrupted(Skill):
        name = "interrupted"

        def tick(self, ctx):
            if ctx.link.menu:
                raise RuntimeError("cut")
            return ctx.advance(4, "press plus 4")

    with player(tmp_path) as host:
        with pytest.raises(RuntimeError, match="cut"):
            run(host.game, Interrupted(), recorder=host.recorder, budget_frames=300)
        assert not host.game.state()["game_menu"] and host.seconds == 0


def test_weapon_and_rune_wheels_keep_the_world_budget(tmp_path):
    # Nineteen weapon shifts alone exceed the player's entire budget.
    with player(tmp_path, *(f"Weapon_Sword_{k:03}" for k in range(1, 21))) as host:
        equip = host.act("equip", {"name": "Weapon_Sword_020"}, 10)
        assert equip["success"] and equip["game_seconds"] == pytest.approx(20 / 30)
        use = host.act("use_rune", {"rune": "Cryonis"}, 10)
        assert use["success"] and use["game_seconds"] == pytest.approx(40 / 30)
        assert host.seconds == 2 and not host.game.state()["game_menu"]
        buttons = host.game.data("input")
        assert not any(buttons[k] for k in ("up", "right", "l", "r.x"))


def test_failed_menu_open_spends_active_time_and_stops_at_the_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("BOTW_FAKE_BANNER", "2")
    with player(tmp_path, "Item_Fruit_A") as host:
        result = host.act("eat", {}, 10)
        assert result["reason"] == "budget" and result["game_seconds"] == host.seconds == 10
        assert not host.game.state()["game_menu"] and not host.snapshot.link.menu
        assert host.snapshot.link.life == 4

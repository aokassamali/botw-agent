"""Player visibility, destinations on another level and explicit tree cutting."""

import json
import math
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from botw.fake_game import fake_config
from botw.fake_skills import AXE
from botw.game import Game, GameError, GameTimeout, actor_kind
from botw.players.actions import player_skills
from botw.players.host import Session
from botw.record import Recorder, load_run
from botw.skills import attack, go_to, run
from botw.state import StateObserver


TERMINAL = "FldObj_Terminal_A_01"
TREE = "Obj_TreeConiferous_A_01"
ROOF = [[-50, 250, -50, 50, 278, 50]]


def scene(root, *, start=(0, 0, 0), floor=0, boxes=(), actors=(), **env):
    wall = dict(start=start, floor=floor, boxes=boxes, actors=actors, inward=(1, 0))
    return Game(fake_config(root, extra_env=dict(BOTW_FAKE_WALL=json.dumps(wall), **env)))


@contextmanager
def player(root, **options):
    with scene(root, **options) as game:
        session = Session(game, root, {"step": game.config.step})
        session.start()
        try:
            yield session
        finally:
            session.close("test")


def test_terminal_hidden_through_roof_and_refused_even_before_first_view(tmp_path):
    with player(tmp_path, start=(0, 278, 0), floor=235, boxes=ROOF, actors=[(TERMINAL, 0.4, 235, 0)]) as host:
        assert host.act("go_to", {"target": 1}, 10)["reason"] == "no target"
        view = host.observe()
        assert TERMINAL not in view["text"] and "hidden" not in view
        assert host.snapshot.things[0].name == TERMINAL  # Still available to the scripted caller.
        record = dict(decision=2, acted=True, action="interact", arguments={"target": 1})
        reply = host.request(dict(op="act", skill="interact", args=record["arguments"], record=record))
        assert reply["result"] == dict(success=False, reason="no target", game_seconds=0, info={})
        assert json.loads(host.log.read_text())["hidden"] == [dict(name=TERMINAL, id=1, reason="no line of sight")]
        with patch.object(host.game, "rays", wraps=host.game.rays) as rays:
            reply = host.request(dict(op="act", skill="look_around"))
        assert rays.call_count == 1
        assert reply["result"]["info"]["seen"] == {}


def test_two_heights_last_body_length_and_close_bypass_share_one_batch(tmp_path):
    # The east wall blocks both lines, the south wall only the lower one.
    # The west wall covers just the last unit. North is close enough to skip.
    boxes = [(14, 235, 19, 15, 240, 21), (9, 235, 24.8, 11, 236, 25.2),
             (-1, 235, 19, 1, 239, 21), (9, 235, 18.5, 11, 239, 19)]
    actors = [("Enemy_Test", 20, 235, 20), ("Item_South", 10, 235, 30),
              ("Item_West", 0, 235, 20), ("Item_Close", 10, 235, 17)]
    with player(tmp_path, start=(10, 235, 20), floor=235, boxes=boxes, actors=actors) as host:
        with patch.object(host.game, "rays", wraps=host.game.rays) as rays:
            text = host.observe()["text"]
            assert "Enemy_Test" not in text and all(name in text for name, *_ in actors[1:])
            assert host.act("fight", {"target": 1}, 5)["reason"] == "no target"
            refused = host.act("fight", {}, 5)
            assert refused["reason"] == "no target"
            assert refused["info"] == dict(life_before=12, life_after=12, life_lost=0, hits=[])
            rays.assert_called_once()
        segments, = rays.call_args.args
        assert segments == [((10, 236.5, 20), (x, y + up, z)) for _, x, y, z in actors[:3] for up in (0, 1)]


def test_player_fight_threshold_and_visible_survivors(tmp_path):
    actors = [("Enemy_Test", 2, 0, 0, 13), ("Enemy_Test", 8, 0, 0, 7)]
    with player(tmp_path, actors=actors, boxes=[(4, 0, -2, 5, 4, 2)]) as host:
        result = host.act("fight", {"leave_at": 12}, 10)
        assert not result["success"] and result["reason"] == "low life" and result["game_seconds"] == 0
        assert result["info"]["enemies"] == [dict(id=1, distance=2)]
        assert host.act("fight", {"leave_at": None}, 10)["reason"] == "no weapon"
        assert host.act("fight", {"leave_at": -1}, 10)["reason"] == "bad arguments"


def test_sight_changes_both_ways_and_logs_the_view_before_moving(tmp_path):
    with player(tmp_path, actors=[(TREE, 8, 0, 0)], boxes=[[4, 0, -2, 5, 4, 2]]) as host:
        assert TREE not in host.observe()["text"]
        refused = host.request(dict(op="act", skill="attack", args={"target": 1}))
        assert refused["result"]["reason"] == "no target" and TREE not in refused["observation"]["text"]
        with patch.object(host.game, "rays", wraps=host.game.rays) as rays:
            for direction, visible in [(180, True), (0, False), (180, True)]:
                args = dict(stick=direction, buttons=[], hold_frames=1, frames=20)
                record = dict(decision=host.decisions + 1, acted=True, action="controls", arguments=args)
                reply = host.request(dict(op="act", skill="controls", args=args, record=record))
                assert (TREE in reply["observation"]["text"]) is visible
            # Walking now probes the ground each tick. Sight still needs
            # exactly one batch to the actor per observation.
            sight = [c for c in rays.call_args_list if c.args[0][0][1] == (8, 0, 0)]
            assert len(sight) == 3
        hidden = [json.loads(row)["hidden"] for row in host.log.read_text().splitlines()]
        blocked = [dict(name=TREE, id=1, reason="no line of sight")]
        assert hidden == [blocked, [], blocked]
        assert host.act("attack", {"target": 1}, 10)["reason"] == "no weapon"


def test_sight_filters_before_page_limit_and_accepts_256_segments(tmp_path):
    actors = [(f"Item_Blocked_{n}", 10, 0, 0) for n in range(127)] + [("Item_Visible", 0, 0, 12)]
    with player(tmp_path, actors=actors, boxes=[[4, 0, -3, 5, 4, 3]]) as host:
        with patch.object(host.game, "rays", wraps=host.game.rays) as rays:
            text = host.observe()["text"]
        assert "(id 128)" in text and "Blocked" not in text
        assert rays.call_count == 1 and len(rays.call_args.args[0]) == 256


@pytest.mark.parametrize("message", ["Unknown command: rays", "unsupported game version"])
def test_old_port_retains_the_list_and_warns_only_once(tmp_path, caplog, message):
    with player(tmp_path, actors=[(TREE, 10, 0, 0)], boxes=[[4, 0, -3, 5, 4, 3]]) as host:
        with patch.object(host.game, "rays", side_effect=GameError(message)) as rays:
            assert TREE in host.observe()["text"]
            host.act("wait", {"frames": 2}, 10)
            assert TREE in host.observe()["text"]
            assert host.act("attack", {"target": 1}, 10)["reason"] == "no weapon"
            rays.assert_called_once()
        assert caplog.text.count("rays unavailable") == 1


def test_lost_connection_does_not_disable_sight(tmp_path):
    with player(tmp_path, actors=[(TREE, 10, 0, 0)]) as host:
        with patch.object(host.game, "rays", side_effect=GameTimeout("lost")), pytest.raises(GameTimeout):
            host.observe()


@pytest.mark.parametrize("start_y,target_y,direction", [(278, 235, "below"), (235, 278, "above")])
def test_no_route_to_other_level_from_same_cell(tmp_path, start_y, target_y, direction):
    with scene(tmp_path, start=(0, start_y, 0), floor=235, boxes=ROOF, actors=[(TERMINAL, 0.4, target_y, 0)]) as game:
        for skill in (go_to(target=1), go_to(0.4, 0, target_y)):
            result = run(game, skill, budget_frames=200)
            assert result.reason == "no route" and result.frames == 0
            assert result.info == dict(distance=0.4, height=target_y - start_y, guardian_sight_frames=0, brakes=0,
                                       cold_damage=0, life_before=12, life_after=12, life_lost=0, hits=[],
                                       why=f"target is 43 {direction}, no way found from here")


def test_walk_on_roof_stops_when_flat_distance_is_satisfied(tmp_path):
    with scene(tmp_path, start=(0, 278, 0), floor=235, boxes=ROOF) as game:
        result = run(game, go_to(18, 0, 235), budget_frames=200)
        assert result.reason == "no route" and 0 < result.frames < 100
        assert result.info["distance"] <= 3 and result.info["height"] == -43
        assert "43 below" in result.info["why"]
        assert run(game, go_to(18, 0), budget_frames=200).info["height"] is None


def test_climbable_step_in_same_grid_cell_still_works(tmp_path):
    with scene(tmp_path, boxes=[[0.5, 0, -30, 30, 20, 30]]) as game:
        result = run(game, go_to(0.8, 0, 20), budget_frames=800)
        assert result.success and result.info["height"] == 0
        assert result.info["distance"] <= 3 and result.snapshot.link.mode == "ground"


@pytest.mark.parametrize("death", [False, True])
def test_final_position_used_even_if_last_stride_was_interrupted(tmp_path, death):
    with scene(tmp_path, actors=[(TERMINAL, 20, 7, 0)], BOTW_FAKE_DIE_AFTER_FRAMES="5" if death else "0") as game:
        result = run(game, go_to(target=1), budget_frames=5)
        x, y, z = result.snapshot.link.position
        assert result.reason == ("died" if death else "budget") and x > 0
        assert result.info["distance"] == pytest.approx(math.hypot(x - 20, z))
        assert result.info["height"] == 7 - y


@pytest.mark.parametrize("start", [(-9, 0, 4), (9, 0, -2), (0, 0, 1.6)])
def test_tree_falls_away_from_the_chosen_side(tmp_path, start):
    with scene(tmp_path, start=start, actors=[(TREE, 0, 0, 0)]) as game, Recorder(tmp_path, {}) as log:
        game.data(f"give {AXE}")
        result = run(game, attack(target=1), budget_frames=200, recorder=log)
        assert result.success and result.info["fell"] and result.info["weapon"] == AXE
        assert result.info["durability"] == 4500 and result.info["swings"] == 3
        parts = {a["kind"]: a for a in game.nearby(20)["actors"]}
        assert set(parts) == {"trunk", "stump"}
        for kind, part in parts.items():
            assert result.info[kind]["id"] == part["id"] != 1
            assert result.info[kind]["position"] == pytest.approx(tuple(part[k] for k in "xyz"))
            assert run(game, attack(part["id"]), budget_frames=100).reason == "no target"
        assert result.info["fell_toward"] == pytest.approx((parts["trunk"]["x"], parts["trunk"]["z"]))
        assert parts["trunk"]["x"] * start[0] + parts["trunk"]["z"] * start[2] < 0
    rows = load_run(log.run_dir)["steps"]
    assert "air" in {r["mode"] for r in rows} and not any(r["mode"] == "climb" for r in rows)
    assert sum(b["frames"] for a, b in zip(rows, rows[1:]) if a["mode"] == "air") == 3 * 32
    for row in rows:
        x, _, z = row["position"]
        assert x * start[0] + z * start[2] > 0
        assert x * start[2] - z * start[0] == pytest.approx(0, abs=1e-6)
        if "press y 3" in row["action"]:
            # Starting slightly inside the band only needs a turn. Do
            # not back out and risk changing the chosen side of the cut.
            if math.hypot(start[0], start[2]) < 1.7:
                assert 1.5 <= math.hypot(x, z) <= 1.6
            else:
                assert 1.7 <= math.hypot(x, z) <= 2.1
            dx, dz = row["facing_b"]
            assert -(dx * x + dz * z) == pytest.approx(math.hypot(x, z))


def test_tree_falls_from_hit_position_even_when_facing_is_off(tmp_path):
    # The initial facing is due south, close enough for the axe to connect.
    with scene(tmp_path, start=(0.36, 0, -1.85), actors=[(TREE, 0, 0, 0)]) as game:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=100)
        assert result.success and result.info["swings"] == 2
        assert result.snapshot.link.facing_b == (0, 1)
        length = math.hypot(0.36, 1.85)
        away = (-0.36 / length, 1.85 / length)
        assert result.info["fell_toward"] == pytest.approx(away)
        assert result.info["trunk"]["position"][::2] == pytest.approx(away)


def test_tree_requires_weapon_in_hand_and_explicit_action(tmp_path):
    with scene(tmp_path, actors=[(TREE, 8, 0, 0), (TERMINAL, 0, 0, 3)], BOTW_FAKE_UNEQUIPPED="1") as game:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=200)
        assert result.reason == "no weapon" and not result.info["fell"] and result.frames == 0
        assert run(game, attack(2), budget_frames=200).reason == "no target"
        assert run(game, attack(99), budget_frames=200).reason == "no target"
        assert run(game, go_to(target=1), budget_frames=200).success
        tree = next(t for t in game.nearby(15)["actors"] if t["id"] == 1)
        assert tree["name"] == TREE and tree["kind"] == "tree"


def test_attack_budget_and_resume_in_player_host(tmp_path):
    with player(tmp_path, actors=[(TREE, 0, 0, 1.8)]) as host:
        host.game.data(f"give {AXE}")
        assert TREE in host.observe()["text"]
        assert host.act("go_to", {"target": 1}, 10)["success"]
        first = host.act("attack", {"target": 1}, 0.4)
        assert first["reason"] == "budget" and first["info"]["fell"] is False
        assert first["info"]["life_before"] == first["info"]["life_after"] == 12
        assert first["info"]["durability"] == 4600 and first["info"]["swings"] == 1
        last = host.act("attack", {"target": 1}, 10)
        assert last["success"] and last["info"]["fell"] and last["info"]["durability"] == 4500
        assert TREE + "_Trunk" in host.observe()["text"]


def test_attack_reports_life_at_each_end_of_the_call(tmp_path):
    class LoseLife(StateObserver):
        def read(self, game, **kwargs):
            if not kwargs.get("reset") and not getattr(self, "hit", False):
                game.data("life 10")
                self.hit = True
            return super().read(game, **kwargs)

    with scene(tmp_path, actors=[(TREE, 0, 0, 1.8)]) as game:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=150, observer=LoseLife())
        assert result.success and result.info["fell"]
        assert result.info["life_before"] == 12 and result.info["life_after"] == 10
        missing = run(game, attack(1), budget_frames=20)
        assert missing.reason == "no target" and missing.info["life_before"] == missing.info["life_after"] == 10


def test_attack_stops_short_of_a_drop_on_the_chosen_side(tmp_path):
    banks = [[-20, 0, -30, 4, 15, 30], [8, 0, -30, 30, 15, 30]]
    with scene(tmp_path, start=(0, 15, 0), boxes=banks, actors=[(TREE, 9, 15, 0)]) as game:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=200)
        assert result.reason == "no route" and not result.info["fell"]
        assert result.info["swings"] == 0 and result.info["durability"] == 4700
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.position[0] < 4


def test_broken_weapon_ends_attack_before_the_tree_falls(tmp_path):
    with scene(tmp_path, actors=[(TREE, 0, 0, 1.8)]) as game:
        game.data(f"give {AXE}")
        pouch = game.pouch

        def fragile():
            # Simulate the removal of the weapon after the first hit.
            return dict(items=[i for i in pouch()["items"] if i["name"] != AXE or i["value"] == 4700])

        with patch.object(game, "pouch", side_effect=fragile):
            result = run(game, attack(1), budget_frames=100)
        assert result.reason == "no weapon" and result.info["swings"] == 1
        assert not result.info["fell"] and result.info["durability"] == 0


def test_tree_disappearing_before_first_swing_is_not_a_felling(tmp_path):
    class Gone(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if not kwargs.get("reset"):
                snapshot.things = ()
            return snapshot

    with scene(tmp_path, actors=[(TREE, 0, 0, 6)]) as game:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=200, observer=Gone())
        assert result.reason == "no target" and not result.info["fell"]
        assert result.info["swings"] == 0 and result.info["durability"] == 4700


def test_tree_kind_and_player_action_reference():
    assert all(actor_kind(name) == "tree" for name in (TREE, "Obj_TreeBroadleaf_A_L", "Obj_Tree", "Obj_TreePalm"))
    assert actor_kind("FldObj_Tree") == actor_kind("Obj_WoodLog") == "object"
    tools = {s["name"]: s for s in player_skills()}
    assert tools["attack"]["schema"]["properties"]["target"]["type"] == "integer"
    assert "flat distance" in tools["go_to"]["description"] and "below (-)" in tools["go_to"]["description"]


def test_tree_is_scenery_outside_ten_and_gets_a_new_id_on_return(tmp_path):
    with scene(tmp_path, actors=[(TREE, 0, 0, 9)]) as game:
        game.step(0)
        game.data(f"give {AXE}")
        game.stick("l", 0, -1, 10)
        game.step(10)
        assert not game.nearby(100)["actors"]
        segment = ((0, 20, 9), (0, -1, 9))
        assert game.rays([segment]) == pytest.approx([20 / 21])
        assert game.rays([segment], objects=True) == pytest.approx([4 / 21])
        game.stick("l", 0, 1, 10)
        game.step(10)
        standing, = game.nearby(20)["actors"]
        assert standing["id"] != 1
        assert run(game, attack(1), budget_frames=150).reason == "no target"
        result = run(game, attack(standing["id"]), budget_frames=200)
        assert result.success
        log = ((0, 8, 16), (0, -2, 16))
        assert game.rays([log], objects=True)[0] < game.rays([log])[0] == 0.8
        assert game.ground(33, 1).height_at(0, 16) == 0
        for bad in ("objects", "objects 0", "objects 257", "objects 1 0 1 2 3 4", "other 1 0 1 2 3 4 5"):
            with pytest.raises(GameError, match="Usage: rays"):
                game.data("rays " + bad)


def test_attack_lets_go_of_tree_and_backs_off_before_cutting(tmp_path):
    with scene(tmp_path, actors=[("Obj_TreeConiferous_A_03", 0, 0, 3)]) as game:
        game.step(0)
        game.data(f"give {AXE}")
        game.stick("l", 0, 1, 15)
        game.step(15)
        assert StateObserver().read(game).link.mode == "climb" and game.pos()["y"] > 0
        result = run(game, attack(1), budget_frames=200)
        assert result.success and result.info["durability"] == 4500
        assert result.snapshot.link.position[2] == pytest.approx(1.1, abs=0.15)


@pytest.mark.parametrize("old_trunk", [False, True])
def test_disappearing_tree_without_new_trunk_does_not_count_as_felled(tmp_path, old_trunk):
    class Unloaded(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if not kwargs.get("reset"):
                snapshot.things = tuple(t for t in snapshot.things if t.kind != "tree")
            return snapshot

    actors = [(TREE, 0, 0, 1.9)]
    if old_trunk:
        actors.append((TREE + "_Trunk", 1, 0.7, 1.9))
    with scene(tmp_path, actors=actors) as game:
        game.data(f"give {AXE}")
        result = run(game, attack(1), budget_frames=120, observer=Unloaded())
        assert result.reason == "no target" and not result.info["fell"] and result.info["swings"] == 1

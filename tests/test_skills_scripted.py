import json
import math
from dataclasses import replace
from unittest.mock import Mock, call, patch

import pytest

from botw import walk
from botw.fake_game import fake_config
from botw.fake_skills import APPLE, AXE, ENEMY, NPC
from botw.game import Game, GameConfig, GameError, GameTimeout, Ground
from botw.record import Recorder, load_run
from botw.saves import DEATH_EVENT
from botw.skills import SKILLS, PolicySkill, Skill, run
from botw.skills.eval import WAYPOINTS, WAYPOINT_SETS, _reset, evaluate, main, passed
from botw.skills.navigation import Route
from botw.skills.planner import plan, plan_coarse, subgoal
from botw.skills.scripted import Dialogue, Eat, Equip, Fight, GoTo, Interact, LookAround, UseRune, Wait
from botw.state import LinkState, Snapshot, StateObserver, Thing
from botw.vec_env import Action


def practice(root, scene="skills", **env):
    return Game(fake_config(root, extra_env=dict(BOTW_FAKE_SCENE=scene, **env)))


def actor_id(game, name):
    return next(t["id"] for t in game.nearby(50)["actors"] if t["name"] == name)


def test_planner_detours_around_drop():
    grid = Ground(0, 0, 0, 9, 1, [[0] * 9 for _ in range(9)])
    for j in range(2, 7):
        grid.heights[j][5] = -10
    path = plan(grid, 4, 0)
    assert path[-1] == (4, 0, 0)
    assert min(y for x, y, z in path) == 0
    assert max(abs(z) for x, y, z in path) >= 3
    assert plan(grid, -60, 0)[-1] == (-4, 0, 0)
    assert (-1, 0, 0) not in plan(grid, -60, 0, blocked=[(3, 4)])


def test_planner_climb_budget_and_no_route():
    grid = Ground(0, 0, 0, 7, 2, [[None] * 7 for _ in range(7)])
    grid.heights[3][3:] = [0, 12, 22, 22]
    assert plan(grid, 6, 0) == [(2, 12, 0), (4, 22, 0), (6, 22, 0)]
    grid.heights[3][5:] = [24, 24]
    assert plan(grid, 6, 0)[-1] == (6, 24, 0)
    grid.heights[3][5:] = [25, 25]
    assert plan(grid, 6, 0) == [(2, 12, 0)]
    assert plan(grid, 6, 0, max_stamina=1500)[-1] == (6, 25, 0)
    for gap in (None, 25, -9.5):
        grid.heights[3][4] = gap
        assert plan(grid, 6, 0) == []
    grid.heights[2][4] = 0  # no cutting a corner through two missing cells
    assert plan(grid, 6, -2) == []


@pytest.mark.parametrize("planner", [plan, plan_coarse])
@pytest.mark.parametrize("obstacle", ["hill", "lake"])
def test_plan_around_hill_or_remembered_lake(planner, obstacle):
    grid = Ground(0, 0, 0, 33, 8, [[0] * 33 for _ in range(33)])
    cells = {(i, j) for i in range(18, 22) for j in range(14, 19)}
    blocked = set()
    if obstacle == "hill":
        for i, j in cells:
            grid.heights[j][i] = 12  # climbable, but a detour is cheaper
    else:
        blocked = cells  # all hits look flat, only the swim history reveals water
    path = planner(grid, 96, 0, blocked=blocked)
    assert path[-1] == (96, 0, 0)
    assert all(abs(z) >= 24 for x, _, z in path if 16 <= x <= 40)
    assert 30 <= math.hypot(*subgoal(grid, path)) <= 40


def test_coarse_search_sees_gap_beyond_fine_scan():
    grid = Ground(0, 0, 0, 33, 8, [[0] * 33 for _ in range(33)])
    for j in range(33):
        if not 56 <= grid.point(18, j)[1] <= 72:
            grid.heights[j][18] = 50
    path = plan_coarse(grid, 96, 0)
    assert path[-1] == (96, 0, 0)
    assert any(x == 16 and 56 <= z <= 72 for x, _, z in path)
    sx, sz = subgoal(grid, path)
    assert sx < 16 and 30 <= sz <= 40


def test_moving_scans_follow_a_gap_without_cutting_its_corners(tmp_path):
    with practice(tmp_path) as game, Recorder(tmp_path, {}) as log:
        ground = game.ground

        def wall(*args, **kwargs):
            grid = ground(*args, **kwargs)
            for j, row in enumerate(grid.heights):
                for i in range(grid.n):
                    x, z = grid.point(i, j)
                    if 14 <= x <= 24 and not 54 < z < 76:
                        row[i] = 50
            return grid

        # Even for a close goal, a failed fine route needs the distant opening.
        with patch.object(game, "ground", side_effect=wall):
            result = run(game, GoTo(36, 0), budget_frames=1000, recorder=log)
        assert result.success
    crossing = [row["position"][2] for row in load_run(log.run_dir)["steps"]
                if 14 <= row["position"][0] <= 24]
    assert crossing and all(54 < z < 76 for z in crossing)


def test_coarse_drop_is_checked_again_at_fine_resolution():
    grid = Ground(0, 0, 0, 5, 8, [[0, 0, 0, -8, -8] for _ in range(5)])
    assert plan_coarse(grid, 16, 0)[-1] == (16, -8, 0)
    assert not plan(grid, 16, 0)


def test_reject_impassable_subgoal_until_expiry(tmp_path):
    with practice(tmp_path) as game:
        game.step(0)
        route = Route(game, 100, 0)
        fine = Ground(0, 0, 0, 33, 2.5, [[0] * 33 for _ in range(33)])
        wide = Ground(0, 0, 0, 33, 8, [[0] * 33 for _ in range(33)])
        fine.heights[16][32] = None  # hole between the coarse rays
        with patch.object(game, "ground", side_effect=[fine, fine, wide] * 2) as scans:
            assert route.path((0, 0, 0), 0)
            assert (40, 0) in route.rejected and route.via != (40, 0)
            assert scans.call_args_list[2].args == (33, 8)
            assert scans.call_args_list[2].kwargs == {"up": 120, "down": 200}
            fine.heights[16][32] = 0
            assert route.path((0, 0, 0), 11 * game.config.step)
            assert route.via == (40, 0)


def test_go_to_avoids_lethal_cliff(tmp_path):
    with practice(tmp_path, "cliff") as game, Recorder(tmp_path, {}) as log:
        result = run(game, GoTo(24, 0, 0, arrival=1.5), budget_frames=400, recorder=log)
        assert result.success and result.info["distance"] <= 1.5
        assert result.snapshot.link.life == 12
    rows = load_run(log.run_dir)["steps"]
    assert max(abs(row["position"][2]) for row in rows) > 7
    assert all(row["skill"] == "go_to" and row["args"]["x"] == 24 and row["frames"] <= 16 for row in rows)


def test_stalled_near_enemy_replans_and_reports_no_route(tmp_path):
    with practice(tmp_path, BOTW_FAKE_STEP_SPEED_SCALE="0") as game:
        with patch.object(game, "_send", wraps=game._send) as send:
            result = run(game, GoTo(20, 0), budget_frames=500)
        assert result.reason == "no route"
        assert "enemy" in result.info["why"]
        assert 150 <= result.frames < 500
        assert sum("press x 3" in call.args[0].splitlines() for call in send.call_args_list) == 1


def test_slow_progress_does_not_block_the_way_forward(tmp_path):
    # Less than half a unit in every 30-frame stall check, for over 600 frames.
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY="1", BOTW_FAKE_STEP_SPEED_SCALE="0.03") as game:
        result = run(game, GoTo(9, 0), budget_frames=900)
        assert result.success and result.frames > 600
        assert game.journey.walking.last_stall is None


@pytest.mark.parametrize("stamina", [500, 35])
def test_unrecorded_contact_without_visible_rest_climbs_down(tmp_path, stamina):
    class Wall(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            if kwargs.get("reset"):
                self.start = snapshot.link.game_frame
            mode = "climb" if snapshot.link.game_frame - self.start < 16 else "ground"
            snapshot.link = replace(snapshot.link, mode=mode, stamina=stamina)
            return snapshot

    with practice(tmp_path) as game:
        result = run(game, GoTo(12, 0), budget_frames=8, observer=Wall())
        x, _, z = result.snapshot.link.position
        assert result.reason == "budget" and abs(x) < 0.01
        assert z < 0 and result.snapshot.link.mode == "ground"


@pytest.mark.parametrize("split", [False, True])
def test_stalled_climb_lets_go_then_replans_on_foot_after_repeat(tmp_path, split):
    class Wall(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            if not hasattr(self, "start"):
                self.start = snapshot.link.game_frame
            frame = snapshot.link.game_frame - self.start
            # One dry stride after letting go, then another climb at the same place.
            mode = "ground" if frame == 128 or frame >= 264 else "climb"
            snapshot.link = replace(snapshot.link, mode=mode, facing_b=(1, 0))
            return snapshot

    scans = []
    skill = GoTo(20, 0)
    skill.trace = scans.append
    observer = Wall()
    offset = 128 if split else 0
    with practice(tmp_path, BOTW_FAKE_STEP_SPEED_SCALE="0", BOTW_FAKE_NO_ENEMY="1") as game:
        with Recorder(tmp_path, {}) as log, patch("botw.skills.scripted.climb_ahead", return_value=(0, 4)):
            if split:
                first = run(game, skill, budget_frames=offset, observer=observer, recorder=log)
                assert first.reason == "budget" and first.snapshot.link.mode == "ground"
                skill = GoTo(20, 0)
                skill.trace = scans.append
            result = run(game, skill, budget_frames=400 - offset, observer=observer, recorder=log)
            assert not game.journey.walking.objects
    actions = load_run(log.run_dir)["steps"]
    assert len([r for r in actions if "press b 3" in r["action"]]) == 1
    assert sum(r["frames"] for r in actions[:15]) == 120
    assert actions[15]["action"] == ["press b 3"]
    if not split:
        first = next(r for r in scans if "path" in r)
        assert first["frame"] == 128 and first["obstacles"] == [((2, 0), 420)]
        assert (2.5, 0, 0) not in first["path"]
    assert [(r["frames"], r["action"]) for r in scans if r.get("outcome") == "climb stalled"] == [
        (120, "let go"), (120, "climb down")]
    retry = next(r for r in scans if r.get("failed_walls"))
    assert 264 <= retry["frame"] + offset < 272 and retry["path"] and not retry["objects"]
    assert result.snapshot.link.mode == "ground"
    # The stall marks alone no longer close the walk. This budget is
    # shorter than the separate 600-ground-frame progress guard.
    assert any({"failed walls", "obstacles"}.intersection(r.get("relaxed", ())) and r["path"] for r in scans)
    assert result.reason == "budget" and result.frames == 400 - offset


def test_climb_watchdog_resets_on_a_unit_gained_and_allows_distant_walls(tmp_path):
    class Wall(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            if kwargs.get("reset"):
                self.start = snapshot.link.game_frame
            frame = snapshot.link.game_frame - self.start
            height = 0 if frame < 112 else 1 if frame < 160 else 1.9
            position = (0 if frame < 240 else 6, height, 0)
            # Walk into this wall during the call, and settle after the second release.
            mode = "ground" if frame == 0 or frame >= 368 else "climb"
            snapshot.link = replace(snapshot.link, mode=mode, position=position, facing_b=(0, 1))
            return snapshot

    with practice(tmp_path) as game, Recorder(tmp_path, {}) as log:
        # The route plans this short wall.
        with patch("botw.skills.scripted.climb_ahead", return_value=(0, 4)):
            result = run(game, GoTo(40, 0), budget_frames=370, observer=Wall(), recorder=log)
    assert result.reason == "budget"
    rows = load_run(log.run_dir)["steps"]
    releases = [sum(step["frames"] for step in rows[:i]) for i, r in enumerate(rows) if "press b 3" in r["action"]]
    assert releases == [236, 364]  # Four-frame walk, then eight-frame checks.


def test_rest_on_ground_before_climbing(tmp_path):
    class Tired(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            snapshot.link = replace(snapshot.link, stamina=next(stamina, 1000))
            return snapshot

    stamina = iter([100, 770, 999, 1000])
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY="1") as game, Recorder(tmp_path, {}) as log:
        # The next climb rises 22 in two steps. Wait even at 999.
        grid = Ground(0, 0, 0, 33, 2.5, [[0] * 17 + [11] + [22] * 15 for _ in range(33)])
        with patch.object(game, "ground", side_effect=lambda *a, **kw: replace(grid, x=game.pos()["x"])):
            run(game, GoTo(20, 0), budget_frames=48, observer=Tired(), recorder=log)
    rows = load_run(log.run_dir)["steps"]
    assert all(r["position"] == [0, 0, 0] for r in rows[:3])
    assert rows[3]["position"][0] > 0
    assert not any(r["sprinting"] for r in rows)


def test_walk_instead_of_sprinting_before_a_climb(tmp_path):
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY="1") as game:
        grid = Ground(0, 0, 0, 33, 2.5, [[0] * 21 + [10] * 12 for _ in range(33)])
        with patch.object(game, "ground", side_effect=lambda *a, **kw: replace(grid, x=game.pos()["x"])):
            result = run(game, GoTo(20, 0), budget_frames=8)
        assert result.snapshot.link.position[0] > 0
        assert not result.snapshot.link.sprinting


@pytest.mark.parametrize("avoid,distance,stamina,rise,sprint", [
    (True, 30, 201, 0.75, True), (True, 30, 200, 0.75, False), (True, 31, 800, 0.75, False),
    (False, 5, 800, 0.75, False), (True, 15, 800, 3, False),
])
def test_enemy_sprint_on_a_slope(tmp_path, avoid, distance, stamina, rise, sprint):
    class Slope(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            snapshot.link = replace(snapshot.link, stamina=stamina)
            snapshot.things = (Thing("enemy", "Enemy_Test", 1, (-distance, 0, 0), distance, 13),)
            return snapshot

    with practice(tmp_path) as game, Recorder(tmp_path, {}) as log:
        row = [0] * 17 + [rise] + [2 * rise] * 15
        grid = Ground(0, 0, 0, 33, 2.5, [row[:] for _ in range(33)])
        with patch.object(game, "ground", return_value=grid):
            run(game, GoTo(20, 0, avoid_enemies=avoid), budget_frames=8, observer=Slope(), recorder=log)
    # The steepest approach needs the full wheel even with an enemy nearby.
    commands = load_run(log.run_dir)["steps"][0]["action"]
    assert ("press b 8" in commands) is sprint


def test_go_to_projects_only_current_enemies_from_relative_positions(tmp_path):
    class Patrol(StateObserver):
        def read(self, *args, **kwargs):
            snapshot = super().read(*args, **kwargs)
            x, _, z = snapshot.link.position
            snapshot.things = (Thing("npc", "Npc_Test", 2, (2, 0, 0), 2),)
            if x < 12:
                snapshot.things += (Thing("enemy", "Enemy_Test", 1, (35 - x, 0, -z), 35 - x, 13),)
            return snapshot

    with practice(tmp_path) as game:
        scans = []
        skill = GoTo(70, 0)
        assert skill.args["avoid_enemies"] and "avoid_enemies" in skill.arguments
        skill.trace = scans.append
        result = run(game, skill, budget_frames=500, observer=Patrol())
        assert result.success
        assert scans[0]["enemies"] == [(35, 0)] and scans[-1]["enemies"] == []
        assert any(row["enemies"] and row["position"][0] > 0 for row in scans)
        assert all(row["enemies"] in ([(35, 0)], []) for row in scans)


@pytest.mark.parametrize("speed", ["1", "0.5"])
def test_swim_back_then_detour(tmp_path, speed):
    pond = practice(tmp_path, "pond", BOTW_FAKE_STEP_SPEED_SCALE=speed, BOTW_FAKE_NO_ENEMY="1")
    with pond as game, Recorder(tmp_path, {}) as log:
        result = run(game, GoTo(24, 0), budget_frames=500, recorder=log)
        assert result.success
    rows = load_run(log.run_dir)["steps"]
    first = next(i for i, row in enumerate(rows) if row["mode"] == "swim")
    assert rows[first + 1]["position"][0] < rows[first]["position"][0]
    dry = next(i for i in range(first + 1, len(rows)) if rows[i]["mode"] == "ground")
    assert all(r["mode"] != "swim" for r in rows[dry:])
    assert max(abs(row["position"][2]) for row in rows) > 3.25


def test_water_blocks_the_goal(tmp_path):
    with practice(tmp_path, "pond", BOTW_FAKE_NO_ENEMY="1") as game:
        result = run(game, GoTo(8, 0, arrival=1), budget_frames=400)
    assert result.reason == "no route" and result.snapshot.link.mode == "ground"
    assert "water" in result.info["why"]


def test_talk_from_outside_npc_collision(tmp_path):
    with practice(tmp_path) as game:
        game.step(0)
        scans = []
        skill = Interact(actor_id(game, NPC))
        skill.trace = scans.append
        with patch.object(game, "stick", wraps=game.stick) as stick:
            result = run(game, skill, budget_frames=300)
        assert scans[0]["enemies"] and not scans[0]["avoid_enemies"]
        assert result.success and result.info["events"] == ["Talk"]
        x, _, z = result.snapshot.link.position
        assert 2 <= math.hypot(x + 5, z - 3) <= 3
        side, dx, dz, duration = stick.call_args.args
        assert side == "l" and 0 < math.hypot(dx, dz) < 0.5 and duration <= 6


def test_pouch_pickup_then_quick_switch_and_talk(tmp_path):
    with practice(tmp_path) as game:
        assert game.pouch()["items"][0]["category"] == "key_items"
        assert not game.step_status()["held"]
        game.step(0)
        pickup = run(game, Interact(actor_id(game, AXE)), budget_frames=400)
        assert pickup.success and pickup.info["events"] == ["Demo002_0"]
        weapon = game.pouch()["items"][0]
        assert weapon == dict(category="weapons", slot=0, name=AXE, equipped=True, value=3000)
        game.data("give Weapon_Sword_001")
        game.data("give Weapon_Sword_002")
        assert not game.pouch()["items"][2]["equipped"]
        for name in ("Weapon_Sword_002", AXE):
            equipped = run(game, Equip(name), budget_frames=120)
            assert equipped.success and equipped.frames == 80
            assert [w["name"] for w in game.pouch()["items"] if w["equipped"]] == [name]
        assert run(game, Equip("absent"), budget_frames=20).reason == "no weapon"
        talk = run(game, Interact(actor_id(game, NPC)), budget_frames=600)
        assert talk.success and talk.info["events"] == ["Talk"]
        assert not game.state()["event"]


@pytest.mark.parametrize("active,gear", [("0", False), ("1", True)])
def test_eat_one_skips_empty_categories(tmp_path, active, gear):
    with practice(tmp_path, BOTW_FAKE_CURSOR_ACTIVE=active, BOTW_FAKE_MENU_TAB="system",
                  BOTW_FAKE_BANNER="1") as game, Recorder(tmp_path, {}) as log:
        game.step(0)
        if gear:
            game.data("give " + AXE)
            game.data("give Armor_001_Head")
        game.data("give Item_Fruit_A 3")
        game.data("life 4")
        game.step(2)
        result = run(game, Eat(APPLE if gear else None), budget_frames=4000, recorder=log)
        assert result.success and game.state()["life"] == 6 and not game.state()["game_menu"]
        assert next(i for i in game.pouch()["items"] if i["name"] == APPLE)["value"] == 2
    steps = load_run(log.run_dir)["steps"]
    assert max(s["frames"] for s in steps) == 240
    assert sum("stick r 1 0 4" in row["action"] for row in steps) == (2 if gear else 0)


def test_eat_selects_the_named_item_past_the_first_slot(tmp_path):
    with practice(tmp_path) as game:
        game.data("give Item_Fruit_B")
        game.data("give Item_Fruit_A")
        result = run(game, Eat(APPLE), budget_frames=300)
        assert result.success and result.info["item"] == APPLE
        assert [i["name"] for i in game.pouch()["items"] if i["category"] == "materials"] == ["Item_Fruit_B"]
        assert not game.state()["game_menu"]


@pytest.mark.parametrize("life,reason", [(12, "success"), (1, "died")])
def test_fight_equips_and_wins_or_dies(tmp_path, life, reason):
    with practice(tmp_path, BOTW_FAKE_UNEQUIPPED="1") as game:
        unarmed = run(game, Fight(), budget_frames=10)
        assert unarmed.reason == "no weapon"
        assert unarmed.info == dict(life_before=12, life_after=12, life_lost=0, hits=[])
        game.data("give " + AXE)
        assert not game.pouch()["items"][0]["equipped"]
        game.data(f"life {life}")
        game.step(1)
        result = run(game, Fight(leave_at=0), budget_frames=600)
        assert result.reason == reason
        assert result.success == (life == 12)
        assert result.info["life_before"] == life and result.info["life_after"] == result.snapshot.link.life
        assert result.info["life_lost"] == life - result.snapshot.link.life == sum(
            hit["quarters"] for hit in result.info["hits"])
        if result.success:
            assert result.info["enemy_life"] == 0 and result.info["swings"] == 13
            assert 0 < result.snapshot.link.life < 12
        else:
            assert result.snapshot.link.dead
        assert not game.data("input")["y"]


@pytest.mark.parametrize("options,budget,reason,frames,after", [
    ({}, 100, "low life", 16, 4),
    ({"leave_at": 8}, 100, "low life", 4, 8),
    ({"leave_at": 5}, 16, "low life", 16, 4),
    ({"leave_at": 0}, 16, "budget", 16, 4),
    ({"leave_at": 0}, 100, "died", 24, 0),
])
def test_fight_tracks_hits_on_approach_and_while_swinging(tmp_path, options, budget, reason, frames, after):
    class Hits(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if kwargs.get("reset"):
                self.start = snapshot.link.game_frame
            # FakeGame applies a queued life change on the next step.
            # The first four-frame stride and the first eight-frame swing
            # end twelve frames apart, as in the two-Bokoblin fight.
            frame = snapshot.link.game_frame - self.start
            if frame in (0, 8):
                game.data("life 8" if frame == 0 else "life 4")
            return snapshot

    wall = dict(start=(0, 0, 0), floor=0, boxes=[], actors=[
        (ENEMY, 4.2, 0, 0, 13), (ENEMY, 12, 0, 0, 7), (ENEMY, 2, 0, 0, 0)])
    with practice(tmp_path, BOTW_FAKE_WALL=json.dumps(wall), BOTW_FAKE_DIE_AFTER_FRAMES="24") as game:
        game.data("set god_mode false")
        game.data(f"give {AXE}")
        result = run(game, Fight(**options), budget_frames=budget, observer=Hits())
        assert result.reason == reason and not result.success and result.frames == frames
        info = result.info
        assert info["life_before"] == 12 and info["life_after"] == after and info["life_lost"] == 12 - after
        assert info["hits"] == [dict(frame=f, quarters=4) for f in (4, 16, 24) if f <= frames]
        assert not game.data("input")["y"]
        if reason == "low life":
            assert info["enemies"] == [dict(id=t.id, distance=t.distance)
                                       for t in result.snapshot.things if t.life]
            assert [t["id"] for t in info["enemies"]] == [1, 2]
            assert info["swings"] == (1 if frames == 16 else 0)
            again = run(game, Fight(**options), budget_frames=100)
            assert again.reason == "low life" and again.frames == 0
            assert again.info["life_before"] == again.info["life_after"] == after
            assert again.info["hits"] == [] and again.info["life_lost"] == 0


@pytest.mark.parametrize("survivor", [False, True])
def test_low_life_only_stops_a_fight_with_a_living_enemy(tmp_path, survivor):
    class TradeHits(StateObserver):
        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            if kwargs.get("reset"):
                game.data("life 4")
            else:
                snapshot.things = tuple(replace(t, life=0) if t.id == 1 else t for t in snapshot.things)
            return snapshot

    wall = dict(start=(0, 0, 0), floor=0, boxes=[], actors=[
        (ENEMY, 1.5, 0, 0, 1), (ENEMY, 12, 0, 0, 7 if survivor else 0)])
    with practice(tmp_path, BOTW_FAKE_WALL=json.dumps(wall)) as game:
        game.data(f"give {AXE}")
        result = run(game, Fight(), budget_frames=100, observer=TradeHits())
    assert result.reason == ("low life" if survivor else "success")
    assert result.success == (not survivor) and result.info["enemy_life"] == 0
    assert result.info["hits"] == [dict(frame=8, quarters=8)]
    if survivor:
        assert [e["id"] for e in result.info["enemies"]] == [2]


def test_dialogue_interrupts_and_resumes_skill(tmp_path):
    with practice(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="20") as game, Recorder(tmp_path, {}) as log:
        result = run(game, Wait(60), budget_frames=160, recorder=log)
        assert result.success and result.info["events"] == ["Demo318_0"]
        assert result.frames == 60 + result.interaction_frames
        assert not game.state()["event"]
    session = load_run(log.run_dir)
    assert session["summary"]["time_split"]["interact"] == result.interaction_frames / result.frames
    rows = session["steps"]
    taps = [r for r in rows if "press a 3" in r["action"]]
    assert len(taps) == 4 and all(r["frames"] == 12 for r in taps)
    assert rows[-1]["game_frame"] > taps[-1]["game_frame"]
    assert sum(r["frames"] for r in rows) == result.frames


def test_explicit_dialogue_and_event_death(tmp_path):
    with practice(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="8") as game:
        game.step(0)
        game.step(12)
        result = run(game, Dialogue(), budget_frames=100)
        assert result.success and result.interaction_frames == result.frames == 48
        assert result.info == dict(events=["Demo318_0"], scene_seconds=48 / game.config.step,
                                   scene_still_running=False, movie_skipped=False)
    with practice(tmp_path, BOTW_FAKE_DIE_AFTER_FRAMES="1", BOTW_FAKE_DEATH_EVENT_ONLY="1") as game:
        result = run(game, Wait(120), budget_frames=20)
        assert result.reason == "died" and result.snapshot.link.life > 0


def test_budget_exact_release_and_policy_seam(tmp_path):
    class Stub(PolicySkill):
        name = "stub"

        def policy(self, vector):
            assert len(vector) == len(self.layout.names())
            return Action(left=(0, 1), right=(1, 0), buttons={"b"})

    class Broken(Skill):
        def tick(self, ctx):
            ctx.game.hold("a")
            ctx.game.stick("r", 0, 1)
            raise RuntimeError("interrupted")

    with practice(tmp_path) as game:
        result = run(game, Stub(), budget_frames=11)
        assert not result.success and result.reason == "budget" and result.frames == 11
        assert result.snapshot.link.position[2] > 0
        assert not any(game.data("input")[k] for k in ("b", "l.held", "r.held", "l.y", "r.x"))
        assert run(game, Wait(16), budget_frames=16).success
        assert run(game, Wait(16), budget_frames=10).reason == "budget"
        with pytest.raises(RuntimeError, match="interrupted"):
            run(game, Broken(), budget_frames=30)
        assert not any(game.data("input")[k] for k in ("a", "r.held", "r.y"))
        with pytest.raises(NotImplementedError):
            run(game, PolicySkill(), budget_frames=30)


def test_look_and_rune_selection(tmp_path):
    with practice(tmp_path, BOTW_FAKE_RUNES="IsGet_Obj_RemoteBomb,IsGet_Obj_IceMaker") as game:
        game.step(0)
        game.look(128, 3)
        result = run(game, LookAround(), budget_frames=120)
        assert result.success and "enemy" in result.info["by_kind"]
        assert math.remainder(game.camera()["yaw"] - 128, 360) == pytest.approx(0)
        assert run(game, UseRune("Magnesis"), budget_frames=100).reason == "no such rune"
        with patch.object(game, "_send", wraps=game._send) as send:
            result = run(game, UseRune("Cryonis", target=1), budget_frames=500)
        assert result.success and result.info["target_verified"] is False
        commands = [cmd for call in send.call_args_list for cmd in call.args[0].splitlines()]
        assert commands.count("stick r -1 0 6") == 7 and commands.count("stick r 1 0 6") == 2
        assert "press a 3" in commands


def test_registry_and_pass_mark(capsys):
    assert set(SKILLS) == {"wait", "go_to", "fight", "attack", "look_around", "eat", "dialogue",
                           "equip", "interact", "use_rune"}
    assert all(cls.description and isinstance(cls.arguments, dict) for cls in SKILLS.values())
    assert len(WAYPOINTS) == 10
    assert WAYPOINTS[4] == ("cave exit", -1029.9, 1806.0, 251.8)
    assert passed(7, 3) and not passed(6, 5) and not passed(10, 2)
    assert main(["--impl", "learned"]) != 0 and "M11" in capsys.readouterr().out


@pytest.mark.parametrize("delayed,event", [(False, DEATH_EVENT), (True, DEATH_EVENT), (True, "")])
def test_reset_recovers_death_during_reload(delayed, event):
    game = Mock()
    states = [dict(event="", life=2)]
    if delayed:
        states.append(dict(event="", life=0))
    states.append(dict(event=event, life=0))
    game.state.side_effect = states
    game.ask.return_value = dict(ok=True, data=dict(found=True, enabled=False))
    with patch("botw.skills.eval.reload", side_effect=GameTimeout("Input not ready")) as reload, \
            patch("botw.skills.eval.continue_after_death") as resume:
        _reset(game, first=False)
    reload.assert_called_once_with(game)
    resume.assert_called_once_with(game)
    assert game.step.call_args_list == ([call(16), call(0)] if delayed else [call(0)])
    game.data.assert_called_once_with("set god_mode false")
    game.ask.assert_called_once_with("autosave off")


def test_reset_propagates_reload_error_while_alive():
    game = Mock()
    game.state.return_value = dict(event="", life=2)
    with patch("botw.skills.eval.reload", side_effect=GameError("menu stuck")), \
            patch("botw.skills.eval.continue_after_death") as resume:
        with pytest.raises(GameError, match="menu stuck"):
            _reset(game, first=False)
        resume.assert_not_called()


def test_failed_continue_costs_one_trial_and_restarts_same_pool_entry(tmp_path):
    games = []
    config = GameConfig(root=tmp_path, display=False)

    def start(entry, config):
        assert entry == "plateau-open" and not any(g.alive() for g in games)
        game = practice(config.root, entry).launch()
        games.append(game)
        return game

    def dying(game):
        game.state = Mock(return_value=dict(event=DEATH_EVENT, life=0))
        raise GameTimeout("Input not ready")

    trace = tmp_path / "trace.jsonl"
    with patch("botw.skills.eval.SavePool.start", side_effect=start), \
            patch("botw.skills.eval.reload", side_effect=dying), \
            patch("botw.skills.eval.continue_after_death", side_effect=GameError("lost")) as resume, \
            trace.open("w") as file:
        evaluate(config, waypoints=["axe log", "meadow", "axe log"], trace=file)
    resume.assert_called_once_with(games[0])
    assert len(games) == 2 and not any(g.alive() for g in games)
    episodes = json.loads(next((tmp_path / "runs").glob("*/episodes.json")).read_text())
    assert [row["success"] for row in episodes] == [True, False, True]
    assert episodes[1]["name"] == "meadow" and episodes[1]["reason"] == "reset failed"
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [row["end"] for row in rows if "end" in row] == episodes


def test_eval_preserves_no_progress_reason_and_best_distance(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    steer = walk.steer_toward

    def away(game, x, z, **options):
        steer(game, -1200, 1869, **options)

    with patch.object(walk, "steer_toward", away):
        assert main(["--fake", "--root", str(tmp_path), "--waypoint", "meadow", "--trace", str(trace)]) == 0
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    row = rows[-1]["end"]
    assert row["reason"] == "no route" and row["why"] == "no progress"
    assert row["best_distance"] == pytest.approx(math.dist(rows[0]["position"][::2], rows[0]["goal"]))
    assert "no progress (best " in capsys.readouterr().out


def test_trace_includes_every_scan_and_trial_end(tmp_path):
    trace = tmp_path / "trace.jsonl"
    assert main(["--fake", "--root", str(tmp_path), "--waypoint", "meadow", "--waypoint", "axe log",
                 "--trace", str(trace)]) == 0
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    episodes = json.loads(next((tmp_path / "runs").glob("*/episodes.json")).read_text())
    assert [row for row in rows if "end" in row] == [dict(trial=e["name"], end=e) for e in episodes]
    assert "end" in rows[-1]
    calls = [row for row in rows if "end" not in row]
    assert {row["trial"] for row in calls} == {"meadow", "axe log"}
    assert calls[0]["via_before"] is None and calls[0]["via_after"] is not None
    assert [g["args"]["up"] for g in calls[0]["grids"]] == [30, 2.5, 120]
    for row in calls:
        assert {"position", "frame", "goal", "destination", "via_before", "via_after", "rejected",
                "obstacles", "swim", "cold", "ice", "enemies", "path", "grids", "temperature", "cold_marks"} <= row.keys()
        assert row["temperature"] == pytest.approx(15.4 - 0.03 * (row["position"][1] - 224.7), abs=0.01)
        assert not row["cold_marks"]
        assert len(row["grids"]) in (2, 3)
        for scan in row["grids"]:
            assert scan["args"] == {k: scan[k] for k in ("n", "spacing", "up", "down")}
            grid = Ground(**{k: v for k, v in scan.items() if k != "args"})
            # The ray command rounds its centre to three decimal places.
            assert (grid.x, grid.y, grid.z) == pytest.approx(row["position"], abs=0.00051)
            assert len(grid.heights) == 33 and all(len(line) == 33 for line in grid.heights)


@pytest.mark.parametrize("group", ["extras", "fights"])
def test_partial_eval_has_no_pass_mark(tmp_path, capsys, group):
    assert main(["--fake", "--root", str(tmp_path), "--only", group]) == 0
    out = capsys.readouterr().out
    assert group in out and out.endswith("SKILLS PARTIAL\n")
    assert "SKILLS PASS" not in out and "SKILLS FAIL" not in out


def test_selected_waypoints_have_limits_and_final_state(tmp_path, capsys):
    assert main(["--fake", "--root", str(tmp_path), "--waypoint", "cave exit", "--waypoint", "axe log"]) == 0
    out = capsys.readouterr().out
    assert "waypoints 2/2" in out and "waypoints without a fight 2/2" in out and out.endswith("SKILLS PARTIAL\n")
    assert out.count("fights 0") == 2
    assert "ground" in out and "life 12" in out and "limit" in out
    episodes = json.loads(next((tmp_path / "runs").glob("*/episodes.json")).read_text())
    assert [e["name"] for e in episodes] == ["cave exit", "axe log"]
    for row, (_, x, z, y) in zip(episodes, (WAYPOINTS[4], WAYPOINTS[0])):
        expected = 45 + math.hypot(x + 952.8, z - 1868.9) / 2.5
        assert row["limit"] == pytest.approx(expected + (2 * (y - 224.70) if y else 0))
        assert row["mode"] == "ground" and row["life"] == 12


@pytest.mark.parametrize("options,expected", [(["--repeat", "3"], [0, 7, 14]),
                                             (["--delay-frames", "11", "--repeat", "2"], [11, 18])])
def test_repeat_and_delay_are_real_holds_outside_the_waypoint_limit(tmp_path, capsys, options, expected):
    from botw.skills.eval import _trial

    trace = tmp_path / "trace.jsonl"
    resets, delays = [], []

    def reset(game, first):
        _reset(game, first)
        resets.append(game.step_status()["game_frame"])

    def trial(game, *args, **kwargs):
        delays.append(game.step_status()["game_frame"] - resets[-1])
        return _trial(game, *args, **kwargs)

    with patch("botw.skills.eval._reset", reset), patch("botw.skills.eval._trial", trial):
        assert main(["--fake", "--root", str(tmp_path), "--waypoint", "axe log",
                     "--trace", str(trace), *options]) == 0
    assert delays == expected
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [r["delay_frames"] for r in rows if "end" in r] == expected
    assert len({(r["end"]["limit"], r["end"]["seconds"]) for r in rows if "end" in r}) == 1
    assert f"axe log  passed {len(expected)}/{len(expected)}" in capsys.readouterr().out


def test_eval_fake_single_run(tmp_path, capsys):
    assert main(["--impl", "scripted", "--root", str(tmp_path), "--fake"]) == 0
    output = capsys.readouterr().out
    assert "SKILLS PASS" in output and "fights 5/5" in output and "extras 4/4" in output
    folder, = (tmp_path / "runs").glob("*-skills-scripted")
    assert (folder / "report.html").is_file()
    episodes = json.loads((folder / "episodes.json").read_text())
    assert len(episodes) == 19
    assert [row["name"] for row in episodes[:10]] == [p[0] for p in WAYPOINTS]
    recorded = load_run(folder)
    assert len({row["episode"] for row in recorded["steps"]}) == 19
    assert {"go_to", "interact", "equip", "eat", "fight", "look_around"} <= {
        row["skill"] for row in recorded["steps"]}
    assert recorded["summary"]["seconds"] == pytest.approx(sum(row["seconds"] for row in episodes))
    assert all(row["skill"] in SKILLS and "args" in row and "source_game_frame" in row
               for row in recorded["steps"])
    assert [e["payload"]["amount"] for e in recorded["events"] if e["kind"] == "healed"] == [2]  # apple


def test_low_rays_pass_under_a_roof_and_keep_tall_only_hits(tmp_path):
    with practice(tmp_path) as game:
        tall = Ground(0, 0, 0, 33, 2.5, [[0] * 17 + [8] * 2 + [3] * 14 for _ in range(33)])
        low = replace(tall, heights=[[0] * 19 + [None] * 14 for _ in range(33)])

        def scan(n, spacing, up, down):
            return low if up == 2.5 else tall

        with patch.object(game, "ground", side_effect=scan):
            path = Route(game, 10, 0).path((0, 0, 0), 0)
        assert [y for x, y, z in path] == [0, 0, 3, 3]


class Damage(StateObserver):
    """Inject a measured two-quarter-heart tick without changing the simulated terrain."""

    def __init__(self, frame=200, life=8, *, water=False, landing=False):
        super().__init__()
        self.frame, self.life = frame, life
        self.water, self.landing = water, landing
        self.hit = None

    def read(self, *args, **kwargs):
        snapshot = super().read(*args, **kwargs)
        link = snapshot.link
        if kwargs.get("reset"):
            self.start = link.game_frame
        elapsed = link.game_frame - self.start
        if self.hit is None and (link.mode == "swim" if self.water else elapsed >= self.frame):
            self.hit = link.position
        if self.landing and self.frame - 8 <= elapsed < self.frame:
            link = replace(link, position=(link.position[0], 8, link.position[2]), mode="air")
        if not self.water:
            # Older builds have no thermometer. Exercise the damage-only fallback.
            link = replace(link, temperature=None, zone=None)
        snapshot.link = replace(link, life=self.life - (2 if self.hit else 0), stamina=110)
        return snapshot


def test_cold_press_on_sprints_and_skips_short_rest(tmp_path):
    damage = Damage(8, life=10)
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY="1") as game, Recorder(tmp_path, {}) as log:
        ground = game.ground

        def steps(*args, **kwargs):
            grid = ground(*args, **kwargs)
            if grid.x < 2:
                for row in grid.heights:
                    row[17:] = [3.5 if grid.up > 3 else None] * 16
            return grid

        with patch.object(game, "ground", side_effect=steps):
            result = run(game, GoTo(26, 0), budget_frames=220, observer=damage, recorder=log)
    assert damage.hit and result.success
    assert any(row["sprinting"] for row in load_run(log.run_dir)["steps"])


def test_cold_retreat_to_history_then_route_around_tick(tmp_path):
    damage = Damage()
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY="1") as game, Recorder(tmp_path, {}) as log:
        result = run(game, GoTo(220, 0), budget_frames=1700, observer=damage, recorder=log)
    assert result.success
    rows = load_run(log.run_dir)["steps"]
    after = [(r["position"][0], r["position"][2]) for r in rows if r["life"] == 6]
    assert after[1][0] < after[0][0] and min(x for x, z in after) <= 4
    dry = next(i for i, (x, z) in enumerate(after) if x <= 4)
    assert min(math.dist(p, after[0]) for p in after[dry:]) >= 30


def test_cold_goal_inside_blocked_zone_ends_alive(tmp_path):
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY="1") as game:
        result = run(game, GoTo(76, 0), budget_frames=700, observer=Damage(life=4))
    assert result.reason == "hazard" and not result.success and result.snapshot.link.life == 2
    assert "cold" in result.info["why"]


def test_second_cold_tick_uses_detour_and_keeps_first_retreat_point(tmp_path):
    route = Route(Game(fake_config(tmp_path)), 165, 0)

    def tick(frame, x, life, path):
        link = LinkState((x, 0, 0), frame, life=life)
        route.observe(Snapshot(link, (1, 0, 0)), path)

    tick(0, 0, 12, [])
    tick(200, 55, 10, [])
    assert route.hazards.hurry  # 110 units left, 3 safe ticks cover 150
    tick(400, 80, 8, [(80, 0, 40)])
    # The 85-unit straight line fits into 2 ticks. The 134-unit route does not.
    assert not route.hazards.hurry and route.hazards.destination == (0, 0)
    grid = Ground(0, 0, 0, 33, 8, [[0] * 33 for _ in range(33)])
    blocked = route.hazards.blocked(grid)
    assert (20, 16) in blocked and (29, 16) in blocked  # x=32 and 104, one per tick
    assert (31, 16) not in blocked  # x=120


def test_hazard_skirts_suspected_pond_but_allows_last_route(tmp_path):
    game = Game(fake_config(tmp_path))
    route = Route(game, 25, 0)
    route.hazards.hurry = True
    grid = Ground(0, 0, 0, 33, 2.5, [[0] * 33 for _ in range(33)])
    for j in range(12, 21):
        grid.heights[j][20:23] = [-2] * 3
    with patch.object(game, "ground", return_value=grid):
        path = route.path((0, 0, 0), 0)
        assert path[-1] == (25, 0, 0) and all(y == 0 for _, y, _ in path)
        for j in range(33):
            if j != 16:
                grid.heights[j] = [None] * 33
        assert route.path((0, 0, 0), 1)[-1] == (25, 0, 0)


@pytest.mark.parametrize("landing", [False, True])
def test_enemy_hit_or_fall_does_not_trigger_cold_response(tmp_path, landing):
    with practice(tmp_path, BOTW_FAKE_NO_ENEMY=str(int(landing))) as game:
        result = run(game, GoTo(24, 0), budget_frames=200, observer=Damage(8, life=4, landing=landing))
    assert result.reason == "no route" and result.info["why"] == "hurt"
    assert result.info["cold_damage"] == 0


def test_unexplained_water_damage_swims_straight_back_then_stops_on_land(tmp_path):
    damage = Damage(water=True)
    with practice(tmp_path, "pond", BOTW_FAKE_NO_ENEMY="1") as game, Recorder(tmp_path, {}) as log:
        result = run(game, GoTo(26, 0), budget_frames=500, observer=damage, recorder=log)
    assert result.reason == "no route" and result.info["why"] == "hurt"
    assert result.snapshot.link.mode == "ground" and result.info["cold_damage"] == 0
    rows = load_run(log.run_dir)["steps"]
    first = next(i for i, row in enumerate(rows) if row["mode"] == "swim")
    assert rows[-1]["position"] == pytest.approx(rows[first - 1]["position"])
    assert all(row["mode"] == "swim" for row in rows[first:-1])


def test_temperate_selection(tmp_path, capsys):
    assert WAYPOINT_SETS["original"] == WAYPOINTS
    assert WAYPOINT_SETS["temperate"] == WAYPOINTS[:-2] + (
        ("south-east slope", -671.0, 2032.0, 189.0), ("north meadow", -1060.1, 1553.4, 190.4))
    assert main(["--fake", "--root", str(tmp_path), "--set", "temperate", "--waypoint", "north meadow",
                 "--waypoint", "south-east slope"]) == 0
    output = capsys.readouterr().out
    assert "temperate" in output and "waypoints 2/2" in output and "SKILLS PARTIAL" in output
    folder, = (tmp_path / "runs").glob("*-skills-scripted")
    assert load_run(folder)["meta"]["waypoint_set"] == "temperate"


@pytest.mark.parametrize("last,thrown", [((8, 0, 0), True), ((1, 2, 0), True), ((1, 0, 0), False)])
def test_fight_disappearance_after_a_hit(tmp_path, last, thrown):
    class Thrown(StateObserver):
        frames = []

        def read(self, game, **kwargs):
            snapshot = super().read(game, **kwargs)
            self.frames.append(snapshot.link.game_frame)
            if len(self.frames) > 2:
                snapshot.things = ()
            else:
                pos = (1, last[1], 0) if len(self.frames) == 1 else last
                delta = tuple(a - b for a, b in zip(pos, snapshot.link.position))
                snapshot.things = (Thing("enemy", "Enemy_Bokoblin_Junior", 827, delta, math.hypot(*delta), 4),)
            return snapshot

    wall = dict(start=(0, 0, 0), floor=0, boxes=[])
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)})) as game:
        missing = run(game, Fight(), budget_frames=10)
        assert missing.reason == "no target"
        assert missing.info == dict(life_before=12, life_after=12, life_lost=0, hits=[])
        game.data("give " + AXE)
        observer = Thrown()
        result = run(game, Fight(), budget_frames=50, observer=observer)
    assert result.success == thrown
    assert result.reason == ("enemy gone" if thrown else "enemy missing")
    assert result.info.get("knocked_away", False) == thrown
    assert result.info["life_before"] == result.info["life_after"] == 12
    assert result.info["life_lost"] == 0 and result.info["hits"] == []
    assert result.info["last_seen"] == dict(position=last, life=4, frame=observer.frames[1])

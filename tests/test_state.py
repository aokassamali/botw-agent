import math
from dataclasses import replace
from unittest.mock import Mock

import pytest

from botw.fake_game import fake_config
from botw.game import Game, GameError, Ground
from botw.state import (PLATEAU_STEPS, START, EventTracker, Layout, LinkState, Progress, Snapshot,
                        StateObserver, StepValue, Thing)
from botw.vec_env import Action, VecEnv


@pytest.mark.parametrize("bits,wall,air,mode", [
    (0x84, 0, 1, "glide"), (0x80, 4, 0, "glide"), (4, 0, 1, "swim"),
    (0, 0, 1, "air"), (0, 0, 0, "air"), (0, 4, 1, "air"), (0, 4, 0, "ground"),
])
def test_raw_flags_and_precedence(bits, wall, air, mode):
    flags = bytearray(16)
    flags[1], flags[4], flags[5] = bits, wall, 0x86 if mode == "ground" else 0x84
    pos = dict(x=1, y=2, z=3, flags=flags.hex(), air=air, dash=0x82, stamina=957, life=12,
               max_life=16, facing_a=[-3, 0], facing_b=[3, 4])
    state = dict(game_frame=9, hour=2.5, event="", game_menu=True)
    link = LinkState.from_replies(pos, state)
    assert link.position == (1, 2, 3) and link.mode == mode
    assert link.flags == flags and link.air == air and link.dash == 0x82
    assert link.sprinting and link.moving and link.menu and not link.dead
    assert link.facing_a == (-1, 0) and link.facing == link.facing_b == (0.6, 0.8)
    assert math.hypot(*link.facing) == 1
    assert (link.hour, link.life, link.max_life, link.stamina) == (2.5, 12, 16, 957)


@pytest.mark.parametrize("wall,foot,air,mode,moving", [
    (0x84, 2, 0, "ground", False),     # standing
    (4, 6, 0, "ground", True),         # walking
    (4, 6, 256, "ground", True),       # walking after Continue
    (0x84, 2, 256, "ground", False),    # standing after Continue
    (4, 0, 1, "air", False),           # jumping
    (4, 0, 0, "air", False),           # falling
    (0, 2, 0, "climb", False),         # hanging still
])
def test_ground_contact_uses_flags_even_after_continue(wall, foot, air, mode, moving):
    flags = bytearray(16)
    flags[4:6] = wall, foot
    pos = dict(x=1, y=2, z=3, flags=flags.hex(), air=air)
    link = LinkState.from_replies(pos, dict(game_frame=10, life=12))
    assert (link.mode, link.moving) == (mode, moving)
    assert link.air == air


def test_dead_flags_do_not_indicate_a_climb():
    flags = bytearray(16)
    flags[5] = 1
    pos = dict(x=1, y=2, z=3, flags=flags.hex(), air=256)
    link = LinkState.from_replies(pos, dict(game_frame=10, life=0))
    assert link.dead and not link.moving and link.mode != "climb"


@pytest.mark.parametrize("pattern,bits,expected", [
    ("81000000", 0, "air"), ("01000000", 0, "air"), ("00010000", 0, "air"),
    ("00020000", 0, "climb"), ("00020100", 0, "ground"), ("00020001", 0, "ground"),
    ("00020000", 4, "swim"), ("00020000", 128, "glide"),
])
def test_climbing_requires_exact_flag_word(pattern, bits, expected):
    raw = bytearray(16)
    raw[1] = bits
    raw[4:8] = bytes.fromhex(pattern)
    link = LinkState.from_replies(dict(x=0, y=0, z=0, flags=raw.hex()), dict(game_frame=1, life=8))
    assert link.mode == expected


def test_velocity_with_missing_actor_and_across_restores():
    previous = LinkState((1, 4, 3), 30)
    pos = dict(x=3, y=2, z=4)
    state = dict(game_frame=40, life=0)
    link = LinkState.from_replies(pos, state, previous, step=30)
    assert link.velocity == (6, -6, 3) and link.dead and not link.flags
    assert link.facing is None and not link.moving and not link.sprinting
    assert LinkState.from_replies(pos, dict(game_frame=42, event="Demo006_0", life=1)).dead
    for changes in (dict(game_frame=40), dict(game_frame=41), dict(loading=True), dict(life=0)):
        assert LinkState.from_replies(pos, state, replace(previous, **changes)).velocity == (0, 0, 0)
    for name in ("Demo025_0", "Demo025_2"):
        loading = LinkState.from_replies(pos, dict(state, event=name), previous)
        assert loading.loading and loading.velocity == (0, 0, 0)
    with pytest.raises(GameError):
        LinkState.from_replies(dict(pos, flags="00"), state)


def test_vector_masks_rotation_and_consistent_names():
    layout = Layout(per_kind={"enemy": 2, "item": 1}, grid=3, spacing=1, distance_scale=10,
                    speed_scale=2, height_scale=1, enemy_life_scale=10)
    link = LinkState((10, 20, 30), 20, velocity=(2, -1, 4), facing=(0, 1), life=0, mode="air")
    grid = Ground(10, 0, 30, 3, 1, [[None, 1, 2], [3, 0, 5], [6, 7, 8]])
    enemies = (Thing("enemy", "Enemy_B", 12, (7, 0, 0), 7, 10),
               Thing("enemy", "Enemy_A", 11, (3, 0, 4), 5, 0))
    snap = Snapshot(link, (1, 0, 0), enemies, grid, (12, 19, 31))
    vector = snap.vector(layout)
    names = layout.names()
    assert len(set(names)) == len(names) == len(vector) == 34 + 3 * 7 + 3 * 3 * 2
    assert all(type(v) is float and math.isfinite(v) for v in vector)
    values = dict(zip(names, vector))
    # Looking along +x makes +z camera right. Each ray is still in world order in the snapshot.
    assert values["velocity.forward"] == 1 and values["velocity.right"] == 2
    assert values["facing.right"] == 1 and values["facing.forward"] == 0
    assert values["target.forward"] == 0.2 and values["target.right"] == 0.1 and values["target.up"] == -0.1
    assert values["enemy[0].forward"] == 0.3 and values["enemy[0].right"] == 0.4
    assert values["enemy[0].life"] == 0 and values["enemy[0].life.present"] == 1
    assert values["enemy[1].distance"] == 0.7 and values["enemy[1].life"] == 1
    assert values["mode.air"] == values["dead"] == values["life.present"] == 1
    assert values["ground[1,1].height"] == 0 and values["ground[1,1].present"] == 1
    assert values["ground[2,1].height"] == 5 and values["ground[1,2].height"] == 7
    assert values["ground[0,0].present"] == values["ground[0,0].height"] == 0
    assert not any(v for k, v in values.items() if k.startswith("item["))
    empty = Snapshot(link, (0, 0, 1)).vector(layout)
    assert len(empty) == len(vector)
    assert not any(v for k, v in zip(names, empty) if k.startswith(("target.", "ground[", "enemy[")))
    rotated = replace(snap, camera=(1, 0, 1))
    assert rotated.vector(layout)[names.index("ground[2,2].present")] == 0
    assert layout.names() == names


@pytest.mark.parametrize("temp,zone,cold", [(None, None, False), (-3.5, 3, True), (0, 0, True),
                                            (5.0, 3, False), (15.4, 0, False)])
def test_temperature_from_state_and_vector(temp, zone, cold):
    state = dict(game_frame=1)
    if temp is not None:
        state.update(temp=temp, zone=zone)
    link = LinkState.from_replies(dict(x=1, y=2, z=3), state)
    assert (link.temperature, link.zone, link.cold) == (temp, zone, cold)
    layout = Layout()
    vector = Snapshot(link, (0, 0, 1)).vector(layout)
    assert len(layout.names()) == len(vector) == 308
    assert layout.names()[-1] == "temperature"
    assert vector[-1] == (temp or 0) / 20


def test_state_observer_multiple_copies_and_episodes(tmp_path):
    observer = StateObserver(radius=20, things=2, grid=3, spacing=1)
    assert observer.commands == ("pos", "camera", "state", "nearby 20 2", "ground 3 1")
    config = fake_config(tmp_path, step=30, extra_env={"BOTW_FAKE_SKIP_PRESENT_EVERY": "1"})
    with VecEnv(config, copies=2, episode_frames=8, observe=observer) as env:
        start, second = env.reset()
        assert start.link.velocity == second.link.velocity == (0, 0, 0)
        assert start.camera == (0, 0, 1)
        item, enemy = start.things
        assert item.kind == "item" and item.position[::2] == (2, 1) and item.life is None
        assert enemy.kind == "enemy" and enemy.life == 13 and enemy.position[::2] == (5, -6)
        assert start.ground.n == 3 and start.ground.heights[1][1] == 0
        one, two = env.step([Action(left=(0, 1), buttons={"b"}), Action(left=(1, 0))])
        assert one.obs.link.sprinting and one.obs.link.moving and not two.obs.link.sprinting
        assert one.obs.link.velocity[2] == pytest.approx(8.46 / 1.5)
        assert two.obs.link.velocity[0] == pytest.approx(-8.46 / 1.5)
        assert two.obs.link.velocity[2] == one.obs.link.velocity[0] == 0
        assert two.obs.ground.heights[1][1] == pytest.approx(0, abs=0.001)
        assert all(r.done for r in env.step([Action(), Action()]))
        assert all(s.link.velocity == (0, 0, 0) for s in env.wait_ready())


def test_fake_modes_flag_query_and_counts(tmp_path):
    with Game(fake_config(tmp_path)) as game:
        game.step(0)
        observer = StateObserver()
        game.hold("x")
        game.step(2)
        assert observer.read(game).link.mode == "air"
        game.step(4)
        assert observer.read(game).link.mode == "glide"
        game.release()
        game.step(6)
        assert observer.read(game).link.mode == "ground"
        game.stick("l", 0, -1)
        game.step(80)
        assert observer.read(game).link.mode == "swim"
        assert game.data("flag MaxHartValue IsGet_PlayerStole2 Unknown") == {
            "MaxHartValue": dict(found=True, type="s32", value=12),
            "IsGet_PlayerStole2": dict(found=True, type="bool", value=False),
            "Unknown": dict(found=False)}
        assert len(game.data("flag " + " ".join(map(str, range(32))))) == 32
        for command in ("flag", "flag " + " ".join(map(str, range(33)))):
            with pytest.raises(GameError):
                game.data(command)
        progress = Progress.read(game)
        assert all(v.found for v in progress.steps.values())
        assert progress["Sheikah Slate"] == StepValue(True, True, "IsGet_Obj_DRStone_Get")
        assert not game.data("flag Obj_DRStone_Get")["Obj_DRStone_Get"]["found"]
        assert progress.collectibles["koroks"] == 0


def test_progress_reports_unknown_and_latches_position():
    game = Mock()
    flags = {"MapTower_07": dict(found=False), "IsGet_PlayerStole2": dict(found=True, value=False),
             "IsGet_Obj_IceMaker": dict(found=True, value=True)}
    game.ask_many.return_value = [flags, {"state": "reading"}, dict(zip("xyz", START))]
    p = Progress.read(game)
    names = game.ask_many.call_args.args[0][0].split()
    assert names[0] == "flag" and len(names) == 16
    for number in ("009", "038", "041", "065"):
        assert all(f"{prefix}_Dungeon{number}" in names for prefix in ("Clear", "Enter"))
    assert len(p.steps) == len(PLATEAU_STEPS) == 17
    assert p["Tower activated"] == StepValue(False, None, "MapTower_07")
    assert p["Paraglider"] == StepValue(True, False, "IsGet_PlayerStole2")
    assert p["Cryonis"].value and p["Left the cave"].value and not p["Left the plateau"].value
    game.ask_many.return_value = [flags, {"state": "ready", "koroks": 3}]
    away = Progress.read(game, p, position=(-2000, 200, 1800))
    assert away["Left the plateau"].value and away["Left the cave"].value
    assert Progress.read(game, away, position=START)["Left the plateau"].value
    for pos in (START, (-952.79, 224.7, 1868.88), (-455.89, 180, 1990.18)):
        assert Progress.read(game, position=pos)["Left the cave"].value
    for pos in ((-1130, 237, 1914), (-1096, 235, 1879), (-1070, 241, 1845), (-1056, 247, 1828)):
        assert not Progress.read(game, position=pos)["Left the cave"].value


def test_event_transitions_enemy_identity_and_once_only_milestones():
    tracker = EventTracker()
    link = LinkState(START, 0, life=12, hour=7.5)
    enemy = Thing("enemy", "Enemy_Test", 41, (0, 0, 2), 2, 10)
    snap = Snapshot(link, (0, 0, 1), (enemy,))
    initial = tracker.update(snap)
    assert [e.kind for e in initial] == ["progress", "cell"]
    assert initial[0].payload == {"step": "Left the cave"}
    assert initial[1].payload == dict(x=-52, z=90)
    p = Progress({"Sheikah Slate": StepValue(True, True)}, {})
    snap = replace(snap, link=replace(link, game_frame=4, life=9, mode="climb", event="Demo"),
                   progress=p, things=(replace(enemy, life=6),))
    events = tracker.update(snap)
    assert all(e.game_frame == 4 and e.hour == 7.5 for e in events)
    assert {e.kind: e.payload for e in events} == {
        "event_start": {"name": "Demo"}, "damage": {"amount": 3},
        "mode_changed": dict(previous="ground", mode="climb"), "progress": {"step": "Sheikah Slate"},
        "enemy_damage": dict(id=41, name="Enemy_Test", amount=4)}
    snap = replace(snap, link=replace(snap.link, game_frame=8, life=11, event="Next"),
                   things=(replace(enemy, life=0),))
    assert [(e.kind, e.payload) for e in tracker.update(snap)] == [
        ("event_end", {"name": "Demo"}), ("event_start", {"name": "Next"}),
        ("healed", {"amount": 2}), ("enemy_killed", dict(id=41, name="Enemy_Test", amount=6))]
    snap = replace(snap, link=replace(snap.link, game_frame=12, event="", movie=True), things=(enemy,))
    assert [e.kind for e in tracker.update(snap)] == ["event_end", "event_start"]
    snap = replace(snap, link=replace(snap.link, game_frame=16, movie=False, life=0),
                   things=(replace(enemy, name="Enemy_New", life=0), replace(enemy, id=42, life=0)))
    assert [e.kind for e in tracker.update(snap)] == ["event_end", "damage", "died"]
    assert not tracker.update(snap)
    assert not tracker.update(replace(snap, link=replace(link, game_frame=20), things=()))
    assert [e.kind for e in tracker.update(replace(snap, link=replace(link, position=(-1050, 251, 1806))))] == ["cell"]
    assert not tracker.update(replace(snap, link=replace(link, game_frame=28)))

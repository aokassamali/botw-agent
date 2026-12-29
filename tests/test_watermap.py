"""Small synthetic terrain archives. No game dump or recordings required."""

import json
import math
import struct
from dataclasses import replace
from unittest.mock import patch

import pytest

from botw import watermap
from botw.fake_game import fake_config
from botw.fake_skills import AXE
from botw.game import Game, Ground
from botw.players.actions import Controls
from botw.players.host import Session
from botw.record import Recorder, load_run
from botw.skills import attack, fight, go_to, run
from botw.skills.navigation import Route
from botw.skills.water import WaterGrid
from botw.state import LinkState, StateObserver


def yaz0(data):
    # Literal groups, with an overlapping repeat for the last flat row.
    repeat = 64 if data[-72:-8] == data[-64:] else 0
    n = len(data) - repeat
    out = bytearray(b"Yaz0" + struct.pack(">I8x", len(data)))
    for i in range(0, n, 8):
        out.extend(b"\xff" + data[i:i + 8])
    if repeat:
        out.extend((0, 0, 7, repeat - 18))
    return out


def sarc(files, endian):
    names, entries, body = bytearray(), bytearray(), bytearray()
    for name, data in files.items():
        attr = (1 << 24) + len(names) // 4
        names.extend(name.encode() + b"\0")
        names.extend(bytes(-len(names) % 4))
        entries.extend(struct.pack(endian + "4I", 0, attr, len(body), len(body) + len(data)))
        body.extend(data)
    index = b"SFAT" + struct.pack(endian + "HHI", 12, len(files), 101) + entries
    index += b"SFNT" + struct.pack(endian + "HH", 8, 0) + names
    offset = 20 + len(index)
    return b"SARC" + struct.pack(endian + "HHIIHH", 20, 0xfeff, offset + len(body), offset, 256, 0) + index + body


def encode(root, *tiles, endian="<"):
    directory = root / "data/extracted/romfs/Terrain/A"
    (directory / "MainField").mkdir(parents=True, exist_ok=True)
    table = 0x40
    desc = bytearray(table + 4 * len(tiles))
    desc[:4] = b"TSCB"
    struct.pack_into(">I", desc, 0x1c, len(tiles))
    struct.pack_into(">I", desc, 0x30, table - 0x34)
    files = {}
    for index, (x0, z0, size, sample) in enumerate(tiles):
        name = f"57{0x25bb - index:08X}"
        p = table + 4 * index
        struct.pack_into(">I", desc, p, len(desc) - p)
        desc.extend(struct.pack(">5f12xI", (x0 + size / 2) / 500, (z0 + size / 2) / 500,
                                size / 500, 0, 1, 4) + name.encode() + b"\0\0")
        if sample is None:
            continue
        cells = bytearray()
        for j in range(64):
            for i in range(64):
                h, kind = sample(x0 + size * i / 64, z0 + size * j / 64)
                cells.extend(struct.pack("<HHHBB", round(h / 800 * 65535), i, j, kind + 3, kind))
        files[name + ".water.extm"] = cells
    (directory / "MainField.tscb").write_bytes(desc)
    (directory / "MainField/57000025B8.water.extm.sstera").write_bytes(yaz0(sarc(files, endian)))


@pytest.mark.parametrize("endian", ["<", ">"])
def test_decode_fine_tile_falls_and_neighbouring_archive_entries(tmp_path, endian, capsys):
    # The first tile shares a pack with its neighbours but has no water file.
    encode(tmp_path, (-32, -32, 32, None), (-64, -64, 128, lambda x, z: (300, 3)),
           (-32, -32, 64, lambda x, z: (249.1 if x >= 0 and z >= 0 else 70, 4)),
           (32, -32, 64, lambda x, z: (271, 1)), endian=endian)
    water = watermap.WaterMap(tmp_path)
    with patch.object(watermap, "_yaz0", wraps=watermap._yaz0) as decode:
        assert water.available and not decode.called
        assert water.surface(-9.99, 0) == pytest.approx((70, 4), abs=0.01)
        assert water.surface(-0.5, -0.5) == pytest.approx((70 + 179.1 / 4, 4), abs=0.01)
        assert water.surface(24, 0) == pytest.approx((249.1, 4), abs=0.01)
        assert water.surface(31.5, 0)[0] == pytest.approx((249.1 + 271) / 2, abs=0.01)
        assert water.surface(32.5, 0) == pytest.approx((271, 1), abs=0.01)
        assert water.surface(-49, 0) == pytest.approx((300, 3), abs=0.01)
        assert water.surface(200, 0) is None
        assert water.depth(5, 242.3, 0) == pytest.approx(6.8, abs=0.01)
        assert water.depth(0, 252, 0) == 0
        assert decode.call_count == 1
    assert watermap.main(["--root", str(tmp_path), "--at", "5", "2", "--region", "-10", "2", "0", "2"]) == 0
    out = capsys.readouterr().out
    assert "249.1" in out and "ice water" in out and "249.1/4" in out


def lake(root, *, causeway=False, kind=4, start=(0, 251, 0), actors=(), bank=25.5):
    encode(root, (-64, -64, 128, lambda x, z: (249.1 if x >= 6 else 70, kind)))
    boxes = [[-150, 190, -140, 4.5, 251, 140], [bank, 190, -140, 150, 251, 140]]
    if causeway:
        boxes.append([4.5, 190, 5.6, bank, 251, 9.4])
    wall = dict(start=start, floor=242.3, inward=(1, 0), boxes=boxes, coast=True, actors=actors,
                lakes=[[4.5, -140, bank, 140, 249.1, kind]])
    return Game(fake_config(root, step=30, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)}))


def falls(root):
    # A simplified sloping file edge. The actual lake stays level above
    # the connected bottom all the way west to the drop.
    def sample(x, z):
        if x >= -1411:
            return 249.1, 4
        if x >= -1413:
            return 248.1, 4
        return (219.7 if x >= -1415 else 70), 4

    encode(root, (-1500, 1750, 125, sample))
    wall = dict(start=(-1424, 252.1, 1802.5), floor=212, coast=True,
                boxes=[[-1429, 200, 1770, -1375, 242.3, 1880], [-1490, 200, 1750, -1375, 252.1, 1806.5]],
                lakes=[[-1429, 1806.5, -1375, 1880, 249.1, 4]])
    return Game(fake_config(root, step=30, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)}))


def test_falls_correction_reaches_swim_point_but_stops_at_bank_and_foot(tmp_path, capsys):
    with falls(tmp_path) as game:
        assert game.watermap.surface(-1424, 1808.5) == pytest.approx((70, 4), abs=0.01)
        game.step(0)
        grid = game.ground(17, 2, up=3, down=60)
        water = WaterGrid(game.watermap, grid)
        assert water.wet(-1424, 242.3, 1808.5) == pytest.approx((249.1, 4), abs=0.01)
        assert water.wet(-1410, 252.1, 1804) is None
        assert water.wet(-1430, 212, 1808.5) is None
        trace = []
        skill = go_to(-1424, 1815, arrival=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        assert result.reason == "no route" and result.info["why"] == "water"
        assert result.snapshot.link.position[2] <= 1805 and result.snapshot.link.life == 12
        cells = [p for t in trace if "path" in t for p in t.get("water", [])]
        assert any(p["hard"] and p["source"] == "falls" and p["position"][0] == -1424 for p in cells)
        assert any(p["source"] == "file" for p in cells)
    assert watermap.main(["--root", str(tmp_path), "--at", "-1424", "1808.5", "--raw"]) == 0
    text = capsys.readouterr().out
    assert "surface 249.1" in text and "raw 70.0" in text and "candidate" in text
    assert watermap.main(["--root", str(tmp_path), "--region", "-1426", "-1412", "1808", "1810", "--raw"]) == 0
    assert "249.1/4" in capsys.readouterr().out


def test_local_guard_and_player_see_the_falls_without_a_route_scan(tmp_path):
    with falls(tmp_path) as game:
        game.data("set god_mode false")
        session = Session(game, tmp_path, {"step": 30})
        session.start()
        try:
            assert "Freezing water 6 units S" in session.observe()["text"]
        finally:
            session.close("test")
        result = run(game, Controls(stick=180, buttons=["b"], hold_frames=80, frames=80), budget_frames=80)
        assert result.reason == "no route" and result.info["why"] == "water"
        assert result.info["water"]["kind"] == "ice water" and result.snapshot.link.position[2] <= 1805


def hill(x, z):
    radius = math.hypot(max(0, -1140 - x, x + 1128), max(0, 1818 - z, z - 1830))
    return 270.99 - radius * 0.55, 6


def test_hill_pond_does_not_flood_the_grassy_slope(tmp_path):
    encode(tmp_path, (-1200, 1750, 125, hill))
    water = watermap.WaterMap(tmp_path)
    for x, y, z in [(-1150, 268.5, 1816), (-1142, 261.3, 1800), (-1136, 271.1, 1822)]:
        assert not water.wet(x, y, z)
        assert not list(water.falls(x, z, y))
    # Walk west along the grassy contour, with the pond above Link.
    raster = dict(x0=-1188, z0=1793, spacing=0.5, heights=[
        [round(max(244, hill(x/2, z/2)[0] + 0.2), 2) for x in range(-2376, -2215)] for z in range(3586, 3669)])
    wall = dict(start=(-1118, hill(-1118, 1808)[0] + 0.2, 1808), floor=244, boxes=[], ledge_floor=raster)
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)})) as game:
        trace = []
        skill = go_to(-1175, 1808, arrival=3)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=900)
        assert result.success, result.info
        assert not any(p["source"] == "falls" for t in trace if "path" in t for p in t["water"])


@pytest.mark.parametrize("barrier", [None, 250, 236])
def test_falls_need_a_connected_floor_within_twelve_units(tmp_path, barrier):
    encode(tmp_path, (-32, -32, 64, lambda x, z: (249 if x >= 0 else 70, 4)))
    rows = [[242] * 65 for _ in range(65)]
    for row in rows:
        row[22] = barrier
    grid = WaterGrid(watermap.WaterMap(tmp_path), Ground(0, 250, 0, 65, 1, rows))
    assert grid.wet(-8, 242, 0) == pytest.approx((249, 4), abs=0.01)
    assert grid.wet(-12, 242, 0) is None
    assert grid.wet(-2, 235, 0) is None
    assert grid.wet(-2, 248.8, 0) is None


def test_falls_and_pond_on_one_grid_do_not_share_a_correction(tmp_path):
    def both(x, z):
        if x < 0:
            return (249.1 if x >= -12 else 70), 4
        return 271 - max(0, abs(x - 30) - 5) / 2, 6

    encode(tmp_path, (-64, -64, 128, both))
    row = [242 if x < 0 else 270.8 - max(0, abs(x - 30) - 5) / 3 for x in range(-40, 41, 2)]
    grid = WaterGrid(watermap.WaterMap(tmp_path), Ground(0, 250, 0, 41, 2, [row] * 41))
    assert grid.wet(-34, 242, 0) == pytest.approx((249.1, 4), abs=0.01)
    assert grid.wet(-38, 242, 0) is None  # over 24 units to the nearest still block
    assert grid.wet(15, 267, 0) is None
    assert grid.wet(30, 270.8, 0) is None


@pytest.mark.parametrize("distance", [20, 215])
def test_a_pond_on_the_direct_line_does_not_explain_an_unrelated_empty_path(tmp_path, distance):
    encode(tmp_path, (-64, -64, 128, lambda x, z: (100, 6)))
    game = Game(fake_config(tmp_path))
    trace = []
    route = Route(game, distance, 0, trace=trace.append)
    grid = Ground(0, 102, 0, 33, 2.5, [[102] * 33 for _ in range(33)])
    grid.heights[16][19] = 99
    with patch.object(game, "ground", return_value=grid), patch.object(route, "_walking_path", return_value=[]):
        assert not route.path((0, 102, 0), 0)
    assert trace[-1]["water"] and not any(p["hard"] for p in trace[-1]["water"])
    assert not route.water.blocking


def test_warm_footing_is_not_an_underwater_destination(tmp_path):
    # The last Korok plan was aiming for a warm spot 2.14 units away.
    # Even a whole neighbourhood marked wet must let the planner leave
    # ordinary water when its moving grid puts the origin in it.
    encode(tmp_path, (-64, -64, 128, lambda x, z: (271, 6)))
    wall = dict(start=(0, 265, 0), floor=265, boxes=[])
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)})) as game:
        game.step(0)
        route = Route(game, -214, 23, arrival=5)
        route.hazards.air.dash = 1.37, -1.65
        assert route.path((0, 265, 0), 0) == [(2.5, 265, -2.5)]
    assert not route.water.blocking


def test_ice_lake_is_hard_after_every_relaxation(tmp_path):
    with lake(tmp_path) as game, Recorder(tmp_path, {}) as log:
        game.data("set god_mode false")
        game.data("life 6")
        game.step(1)
        trace = []
        skill = go_to(20, 0, arrival=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=500, recorder=log)
        assert result.reason == "no route" and result.info["why"] == "water", result.info
        assert result.info["water"]["kind"] == "ice water"
        assert 0 < result.info["water"]["edge_distance"] <= 5
        assert result.info["nearest_dry"] == result.snapshot.link.position
        assert result.snapshot.link.life == 6
    plans = [t for t in trace if "path" in t]
    assert "descent checks" in plans[-1]["relaxed"]
    assert any(p["hard"] and p["kind"] == "ice water" for p in plans[-1]["water"])
    assert all(r["mode"] != "swim" and r["position"][0] <= 3 for r in load_run(log.run_dir)["steps"])


def test_dry_goal_surrounded_by_ice_has_no_relaxed_entrance(tmp_path):
    encode(tmp_path, (-128, -128, 256, lambda x, z: (249.1 if x >= 6 else 70, 4)))
    wall = dict(start=(2.5, 251, 0), floor=241.4, coast=True,
                boxes=[[-140, 170, -140, 4.5, 251, 140], [17, 170, -4, 25, 251, 4]],
                lakes=[[4.5, -140, 140, 140, 249.1, 4]])
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)})) as game:
        game.data("set god_mode false")
        trace = []
        skill = go_to(20, 0, 251, arrival=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=500)
        assert result.reason == "no route" and result.info["why"] == "water"
        assert result.info["water"]["kind"] == "ice water" and result.info["nearest_dry"] == (2.5, 251, 0)
        assert result.snapshot.link.life == 12 and result.frames == 0
        assert "descent checks" in trace[-1]["relaxed"]


@pytest.mark.parametrize("kind", [4, 6])
def test_trunk_over_water_refuses_ice_but_keeps_its_pace_over_clear_water(tmp_path, kind):
    encode(tmp_path, (-64, -64, 128, lambda x, z: (0, kind)))
    wall = dict(start=(1.6, 0, 0.4), floor=-60, trunk_direction=(-1, 0), walk_inertia=0.82,
                actors=[("Obj_TreeConiferous_A_03_Trunk", -0.7, 0.7, 0),
                        ("Obj_TreeConiferous_A_03_Stump", 0, 0, 0)],
                boxes=[[-3.5, -60, -100, 100, 0, 100], [-100, -60, -100, -18, 0, 100]],
                lakes=[[-18, -100, -3.5, 100, 0, kind]])
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_WALL": json.dumps(wall)})) as game:
        game.data("set god_mode false")
        trace = []
        skill = go_to(target=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=300)
        if kind == 4:
            assert result.reason == "no route" and result.info["why"] == "water"
            assert result.info["water"]["kind"] == "ice water"
            assert result.snapshot.link.position == wall["start"]
        else:
            assert result.success and result.info["crossed"] and result.snapshot.link.life == 12
            assert any(t.get("outcome") == "at stump" for t in trace)
            assert not any(t.get("outcome") == "slowed at drop" for t in trace)


@pytest.mark.parametrize("offset", [0, 1])
def test_dry_causeway_is_found_and_keeps_the_margin(tmp_path, offset):
    with lake(tmp_path, causeway=True, start=(0, 251, offset)) as game, Recorder(tmp_path, {}) as log:
        game.data("set god_mode false")
        trace = []
        skill = go_to(30, 0, 251, arrival=1)
        skill.trace = trace.append
        result = run(game, skill, budget_frames=1100, recorder=log)
    assert result.success and result.info["water"]["kind"] == "ice water", (result.info, result.snapshot.link.position)
    assert 1.5 <= result.info["water"]["edge_distance"] <= 2.5
    assert any(any(p[2] == 7.5 for p in t.get("path", [])) for t in trace)
    for step in load_run(log.run_dir)["steps"]:
        x, _, z = step["position"]
        assert step["mode"] == "ground" and step["life"] == 12
        if 4.5 <= x <= 25.5:
            assert 7.1 <= z <= 7.9


@pytest.mark.parametrize("kind,life,temp", [(2, 12, 20), (3, 12, 20), (4, 12, 20), (0, 6, 20), (6, 12, -10)])
def test_controller_cannot_step_into_unsafe_water(tmp_path, kind, life, temp):
    class Climate(StateObserver):
        def read(self, game, **kwargs):
            s = super().read(game, **kwargs)
            s.link = replace(s.link, temperature=temp)
            return s

    with lake(tmp_path, kind=kind) as game:
        game.data(f"life {life}")
        game.step(1)
        skill = Controls(stick=90, buttons=["b"], hold_frames=80, frames=80)
        result = run(game, skill, budget_frames=80, observer=Climate())
        assert result.reason == "no route" and result.info["why"] == "water"
        assert result.info["water"]["kind"] == watermap.kind_name(kind)
        assert result.snapshot.link.mode == "ground" and result.snapshot.link.position[0] <= 3
        assert result.info["life_after"] == life


@pytest.mark.parametrize("skill,actor", [(attack, "Obj_TreeConiferous_A_03"), (fight, "Enemy_Bokoblin_Junior")])
def test_direct_approaches_also_brake_at_ice(tmp_path, skill, actor):
    with lake(tmp_path, actors=[(actor, 9, 251, 0)], bank=7.5) as game:
        game.data(f"give {AXE}")
        game.data("set god_mode false")
        result = run(game, skill(1), budget_frames=200)
        assert result.reason == "no route" and result.info["why"] == "water"
        assert result.snapshot.link.mode == "ground" and 0 < result.snapshot.link.position[0] <= 3
        assert result.info["life_before"] == result.info["life_after"] == 12 and not result.info["life_lost"]


def test_plain_water_skirted_before_first_swim(tmp_path):
    encode(tmp_path, (-64, -64, 128, lambda x, z: (0, 0)))
    game = Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_SCENE": "pond", "BOTW_FAKE_NO_ENEMY": "1"}))
    with game, Recorder(tmp_path, {}) as log:
        result = run(game, go_to(24, 0), budget_frames=500, recorder=log)
        assert result.success and result.info["water"]["kind"] == "water"
    assert all(row["mode"] != "swim" for row in load_run(log.run_dir)["steps"])


@pytest.mark.parametrize("damage,cold", [(0, True), (2, False)])
def test_missing_dump_logs_once_and_ponds_stay_blocked_in_relaxation(tmp_path, caplog, damage, cold):
    game = Game(fake_config(tmp_path))
    assert game.watermap.surface(0, 0) is None and not game.watermap.available
    assert not watermap.WaterMap(tmp_path).available
    assert caplog.text.count("Water files missing") == 1
    route = Route(game, 20, 0)
    route.hazards.air.exposure.damage = damage
    route.hazards.previous = LinkState((0, 251, 0), 0, temperature=-10 if cold else 16)
    grid = Ground(0, 251, 0, 33, 2.5, [[251] * 17 + [241.4] * 16 for _ in range(33)])
    # One cell on the bottom is higher than its neighbours. The relaxed
    # search must not thread this gap in the low-flat detector.
    grid.heights[16][17] = 242.5
    with patch.object(game, "ground", return_value=grid):
        path = route.path((0, 251, 0), 0)
    assert "descent checks" in route.relaxed and not path


def test_language_player_gets_only_the_local_water_reading(tmp_path):
    with lake(tmp_path) as game:
        session = Session(game, tmp_path, {"step": 30})
        session.start()
        try:
            text = session.observe()["text"]
            assert "Freezing water 6 units E" in text
        finally:
            session.close("test")

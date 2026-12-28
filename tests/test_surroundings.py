import json
import math
from unittest.mock import Mock, patch

import pytest

from botw import smoke
from botw.fake_game import FakeGame, fake_config
from botw.game import Game, GameError, Ground, group_alive
from botw.walk import walk_to


@pytest.fixture
def game(tmp_path):
    with Game(fake_config(tmp_path)) as game:
        yield game


def test_requires_parked_world_and_propagates_errors(tmp_path):
    game = Game(fake_config(tmp_path))
    try:
        game.start()
        game.connect(timeout=2)
        for read in (game.ground, lambda: game.nearby(10)):
            with pytest.raises(GameError, match="step 0"):
                read()
            game.step(0)
            with pytest.raises(GameError, match="No world"):
                read()
            game.free_run()
    finally:
        game.stop()


def test_unparked_hold_rejected_before_sampling():
    game = Mock()
    game.step.return_value = dict(held=True, parked=False)
    with pytest.raises(GameError, match="did not park"):
        smoke._check_surroundings(game, {})
    game.nearby.assert_not_called()
    game.ground.assert_not_called()


def test_nearby_and_pipeline(game):
    step, raw, grid, status, advanced, limited = game.ask_many([
        "step 0", "nearby 150", "ground 1", "step", "step 4", "nearby 150 1",
    ])
    assert step["game_frame"] == status["game_frame"] == advanced["game_frame"] - 4
    assert step["parked"] and status["held"] and advanced["parked"]
    assert set(raw) == {"x", "y", "z", "count", "total", "actors"}
    assert (raw["x"], raw["y"], raw["z"]) == (0, 0, 0)
    assert raw["count"] == raw["total"] == len(raw["actors"]) == 3
    assert limited == {**raw, "count": 1, "actors": raw["actors"][:1]}
    assert grid == dict(n=1, spacing=1, up=20, down=40, x=0, y=0, z=0, heights=[0], micros=grid["micros"])
    assert grid["micros"] >= 0
    actors = game.nearby(150)["actors"]
    assert [a["kind"] for a in actors] == ["item", "enemy", "animal"]
    assert [a["dist"] for a in actors] == sorted(a["dist"] for a in actors)
    for r, actor in zip(raw["actors"], actors):
        assert isinstance(r["id"], int) and actor == {**r, "kind": actor["kind"]}
        assert r["dist"] == pytest.approx(math.hypot(r["x"], r["y"], r["z"]), abs=0.002)
        if actor["kind"] == "enemy":
            assert r["life"] == 13
        else:
            assert "life" not in r
    assert game.nearby(1000, 256)["total"] > raw["total"]
    assert game.nearby(0.001)["actors"] == []
    assert game.nearby(3)["actors"] == actors[:1]
    assert game.step(0) == {**advanced, "frames": 0}
    game.free_run()
    for cmd in ("ground 3", "nearby 1"):
        with pytest.raises(GameError, match="step 0"):
            game.data(cmd)


def test_all_prefixes_and_default_limit():
    fake = FakeGame()
    fake._world_at = 0
    fake._command("step", "0")
    names = ["Enemy_", "Animal_", "Npc_", "Weapon_", "Armor_", "Item_", "Obj_", "FldObj_",
             "DgnObj_", "TwnObj_", "NPC_", "Enemy", "XEnemy_", "Other"]
    canned = [(name, 0, 0, 1 if name == "Enemy_" else None) for name in names] * 6
    with patch("botw.fake_game.ACTORS", canned):
        data = fake._command("nearby", "1")
    assert data["total"] == len(canned) and data["count"] == len(data["actors"]) == 64
    with patch.object(Game, "data", return_value=data):
        actors = Game(None).nearby(1)["actors"]
    assert [a["kind"] for a in actors[:len(names)]] == [
        "enemy", "animal", "npc", "weapon", "armor", "item", "object", "object",
        "object", "object", "other", "other", "other", "other",
    ]


def test_bad_commands_and_timeouts(game):
    game.step(0)
    for cmd in ("nearby", "nearby 0", "nearby -1", "nearby 1000.01", "nearby inf", "nearby NaN",
                "nearby 1 0", "nearby 2 257", "nearby 1 +1", "nearby 2 3.5", "nearby 1 2 3",
                "ground", "ground 0", "ground 2", "ground 35", "ground 3.0", "ground +1", "ground 1 .24",
                "ground 1 16.1", "ground 1 1 0.49", "ground 1 1 201", "ground 1 1 1 0.4",
                "ground 3 1 1 401", "ground 1 1 1 1 1", "ground 3 nan", "ground 3 1 inf", "ground 3 x"):
        with pytest.raises(GameError, match="Usage: " + cmd.split()[0]):
            game.data(cmd)
    with patch.object(game, "_send", wraps=game._send) as send:
        for fn, args in (
            (game.nearby, (False,)), (game.nearby, ("1",)), (game.nearby, (math.nan,)),
            (game.nearby, (1001,)), (game.nearby, (0,)), (game.nearby, (1, True)),
            (game.nearby, (1, 0)), (game.nearby, (1, 257)), (game.nearby, (1, 1.0)),
            (game.ground, (3.0,)), (game.ground, (True,)), (game.ground, (4,)),
            (game.ground, (35,)), (game.ground, (1, 0.2)), (game.ground, (1, 17)),
            (game.ground, (1, 1, math.inf)), (game.ground, (1, 1, 1, math.nan)),
        ):
            with pytest.raises(ValueError):
                fn(*args)
        send.assert_not_called()
        game.nearby(150)
        send.assert_called_with("nearby 150", game.config.io_timeout)
        game.nearby(1, 2, timeout=3)
        send.assert_called_with("nearby 1 2", 3)
        game.ground(1, 0.25, 0.5, 0.5, timeout=4)
        send.assert_called_with("ground 1 0.25 0.5 0.5", 4)
        grid = game.ground(33, 16, 200, 400)
        assert len(grid.heights) == 33 and all(len(row) == 33 for row in grid.heights)
        assert send.call_args.args[1] == game.config.io_timeout


def test_ground_grid_misses_and_motion(game):
    game.step(0)
    grid = game.ground()
    assert (grid.n, grid.spacing, grid.up, grid.down) == (9, 1, 20, 40)
    assert grid.point(4, 4) == (0, 0)
    assert grid.heights[4][5] == 0.130 and grid.heights[5][4] == -0.049
    wide = game.ground(17, 2)
    assert wide.point(0, 0) == (-16, -16) and wide.point(16, 16) == (16, 16)
    assert wide.heights[8][13] - wide.heights[8][12] > 7
    short = game.ground(17, 2, 0.5, 0.5)
    assert short.heights[8][13] is None and short.heights[8][0] is None
    game.stick("l", 0.6, -0.8, 18)
    game.step(18)
    pos = game.pos()
    assert abs(pos["y"]) > 0.1
    assert wide.height_at(pos["x"], pos["z"]) == pytest.approx(pos["y"], abs=0.05)
    one = game.ground(1)
    assert one.height_at(one.x, one.z) == one.y == round(pos["y"], 3)
    assert one.height_at(one.x, one.z + 0.0001) is None
    with patch.object(game, "data", return_value=dict(n=3, heights=[1, 2])):
        with pytest.raises(GameError, match="heights"):
            game.ground(3)


def test_bilinear_and_edges():
    grid = Ground(10, 7, -5, 3, 2, [[0, 1, 2], [3, 7, 9], [6, 8, 16]])
    assert grid.point(0, 2) == (8, -3)
    assert grid.height_at(8.5, -6) == pytest.approx((0.25 + 4) / 2)
    assert grid.height_at(11, -4) == 10
    assert grid.height_at(12, -3) == 16 and grid.height_at(8, -7) == 0
    assert grid.height_at(9, -3) == 7 and grid.height_at(12, -4) == 12.5
    for point in ((12.01, -3), (7.99, -5), (10, -7.01), (10, -2.99), (math.nan, 0)):
        assert grid.height_at(*point) is None
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        height, grid.heights[j][i] = grid.heights[j][i], None
        assert grid.height_at(9, -6) is None
        grid.heights[j][i] = height


@pytest.mark.parametrize("yaw", [105, -60])
def test_walker_reads_camera_each_stride_and_tracks_turns(tmp_path, yaw):
    with Game(fake_config(tmp_path)) as game:
        game.step(0)
        game.look(yaw, -20)
        real_step = game.step
        turns = []

        def step(n):
            if n != 1:
                assert 4 <= n <= 8
                turns.append(n)
                game.look(yaw + len(turns) * 12, -20)
            return real_step(n)

        with (patch.object(game, "step", step), patch("time.sleep", side_effect=AssertionError),
              patch.object(game, "ask_many", wraps=game.ask_many) as batches):
            pos = walk_to(game, -9, -12)
        assert batches.call_count >= len(turns)
        assert all(call.args[0] == ["pos", "camera"] for call in batches.call_args_list)
        assert len(turns) > 4
        assert pos == game.pos()
        assert math.dist((pos["x"], pos["z"]), (-9, -12)) <= 0.75
        assert not game.data("input")["l.held"] and game.step_status()["held"]


def test_walker_abandons_blocked_and_very_long_walks(game):
    frame = game.step(0)["game_frame"]
    assert walk_to(game, 15, 0) is None  # the fake's wall
    next_frame = game.step_status()["game_frame"]
    assert 60 <= next_frame - frame < 160
    assert not game.data("input")["l.held"]
    assert walk_to(game, -500, 0) is None
    assert 590 <= game.step_status()["game_frame"] - next_frame <= 600
    assert not game.data("input")["l.held"]


def test_standalone_walk_has_no_probing_strides(game):
    frame = game.step(0)["game_frame"]
    assert walk_to(game, 0, 0) == game.pos()
    assert game.step_status()["game_frame"] == frame + 3
    game.look(-60, 0)
    with patch.object(game, "stick", wraps=game.stick) as stick:
        pos = walk_to(game, 2, -7)
    _, right, forward = stick.call_args_list[0].args
    bearing = math.atan2(-7, 2)
    angle = math.radians(240) - bearing
    assert (right, forward) == pytest.approx((math.cos(angle), math.sin(angle)))
    assert math.dist((pos["x"], pos["z"]), (2, -7)) <= 0.75


def test_corridor_sliding_does_not_turn_the_steering(tmp_path):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_CORRIDOR": "1"})) as game:
        game.step(0)
        stick = game.stick
        constrained = []

        def record(side, right, forward, frames=None):
            pos = game.pos()
            if pos["z"] < 10 and (right or forward):
                assert pos["x"] == 0
                constrained.append(pos["z"])
                # Link slides straight ahead even though the target is off to his right.
                assert right / forward == pytest.approx(10 / (14 - pos["z"]))
            return stick(side, right, forward, frames)

        with patch.object(game, "stick", record):
            end = walk_to(game, -10, 14)
        assert len(constrained) >= 5 and max(constrained) > 8
        assert math.dist((end["x"], end["z"]), (-10, 14)) <= 0.75


def test_wrong_stick_mapping_is_reported_as_blocked(game):
    start = game.step(0)["game_frame"]
    stick = game.stick
    with patch.object(game, "stick", lambda side, x, y: stick(side, -x, y)):
        assert walk_to(game, -8, 0) is None
    assert game.pos()["x"] > 0
    assert 60 <= game.step_status()["game_frame"] - start < 80
    assert not game.data("input")["l.held"]


def test_walker_waits_for_rest_and_releases_on_error():
    game = Mock()
    game.step.return_value = dict(held=True, parked=True, frames=1)
    game.ask_many.return_value = [dict(x=0.6, y=2, z=0), dict(dx=0, dz=1)]
    game.pos.side_effect = [dict(x=x, y=y, z=0) for x, y in
                            [(0.5, 2), (0.5, 1), (0.5, 1), (0.5, 1), (0.5, 1)]]
    assert walk_to(game, 0, 0) == dict(x=0.5, y=1, z=0)
    assert game.step.call_count == 5
    game.step.side_effect = GameError("lost hold")
    with pytest.raises(GameError, match="lost hold"):
        walk_to(game, 10, 0)
    game.stick.assert_called_with("l", 0, 0)


def test_candidates_require_gentle_entire_path_and_neighbours():
    grid = Ground(0, 0, 0, 17, 2, [[0.0] * 17 for _ in range(17)])
    pos = dict(x=0, z=0)
    choices = set(smoke._targets(grid, pos))
    assert (6, 0) in choices and (14, 0) in choices
    assert all(6 <= math.hypot(x, z) <= 14 for x, z in choices)
    grid.heights[8][10] = 1.0  # slope exactly at the cutoff, short of the target
    grid.heights[9][2] = None  # diagonal neighbour of (-10, 0)
    grid.heights[6][8] = None  # missing ray halfway to (0, -8)
    choices = set(smoke._targets(grid, pos))
    assert (10, 0) not in choices and (-10, 0) not in choices and (0, -8) not in choices
    assert (0, 8) in choices
    assert (0, 8) not in set(smoke._targets(grid, dict(x=8, z=-8)))  # path from current position crosses ledge


@pytest.mark.parametrize("bad", ["order", "distance", "radius", "dead", "nan"])
def test_nearby_checks_reject_bad_readings(bad):
    actors = [dict(name="Enemy_Test", id=1, kind="enemy", x=3, y=4, z=0, dist=5, life=1),
              dict(name="Item_Test", id=2, kind="item", x=0, y=0, z=7, dist=7)]
    if bad == "order":
        actors.reverse()
    elif bad == "distance":
        actors[0]["dist"] = 5.051
    elif bad == "radius":
        actors[1].update(dist=151, z=151)
    elif bad == "dead":
        actors[0]["life"] = 0
    else:
        actors[0]["x"] = float("nan")
    with pytest.raises(GameError):
        smoke._check_nearby(dict(x=0, y=0, z=0, count=2, total=2, actors=actors))


@pytest.mark.parametrize("switch, passed, message", [
    ({}, True, "Target ("),
    ({"BOTW_FAKE_SKIP_PRESENT_EVERY": "2"}, True, "Target ("),
    ({"BOTW_FAKE_NO_ENEMY": "1"}, False, "No live enemy"),
    ({"BOTW_FAKE_GROUND_OFFSET": "-2"}, False, "Ground centre"),
])
def test_surroundings_smoke(tmp_path, capsys, monkeypatch, switch, passed, message):
    for k, v in switch.items():
        monkeypatch.setenv(k, v)
    path = tmp_path / "check.json"
    shot = tmp_path / "held.png"
    status = smoke.main(["--fake", "--build", "ours", "--check", "surroundings", "--warp", "plateau",
                         "--time", "10", "--weather", "0", "--root", str(tmp_path), "--shot", str(shot),
                         "--json", str(path)])
    result = json.loads(path.read_text())
    assert not result["leftover_processes"] and not group_alive(result["pid"])
    assert result["passed"] is passed and status == (0 if passed else 1)
    output = capsys.readouterr().out
    assert message in output
    if not passed:
        assert output.splitlines()[-1].startswith("SURROUNDINGS FAIL")
        return
    assert output.splitlines()[-1] == "SURROUNDINGS PASS"
    assert "Enemy_Bokoblin_Junior" in output and "life 13" in output and "item  1" in output
    assert output.count("Target (") == 3 and "20 round trips" in output
    assert result["screenshot_ok"] and shot.is_file()
    metrics = result["surroundings"]
    assert metrics["timing"]["calls"] == 20
    assert all(metrics["timing"][key] > 0 for key in ("nearby_us", "ground_us", "cast_us"))
    assert len(metrics["comparisons"]) == len(metrics["attempts"]) == 3
    angles = []
    for comparison in metrics["comparisons"]:
        target = comparison["target"]
        assert math.dist(target, (comparison["x"], comparison["z"])) <= 0.75
        assert 6 <= math.hypot(*target) <= 14 and all(coord % 2 == 0 for coord in target)
        angle = math.atan2(target[1], target[0])
        assert all(abs(math.remainder(a - angle, math.tau)) >= math.pi / 3 for a in angles)
        angles.append(angle)
        assert not comparison["fresh"]
        assert abs(comparison["difference"]) <= 0.5
        assert comparison["y"] - comparison["height"] == comparison["difference"]


def test_retries_blocked_target_and_compares_original_grid(game):
    game.step(0)
    grid = game.ground(17, 2)
    calls = []

    def blocked_once(game, x, z):
        calls.append((x, z))
        return None if len(calls) == 1 else walk_to(game, x, z)

    metrics = {}
    with patch.object(smoke, "walk_to", blocked_once), patch.object(game, "ground", side_effect=AssertionError):
        smoke._walk_grid(game, grid, metrics)
    assert len(set(calls)) == 4 and len(metrics["comparisons"]) == 3


def test_refreshes_grid_when_no_targets_remain(game):
    game.step(0)
    grid = game.ground(17, 2)
    grid.heights = [[None] * 17 for _ in range(17)]
    grid.heights[8][8] = grid.y
    metrics = {}
    with patch.object(game, "ground", wraps=game.ground) as ground:
        smoke._walk_grid(game, grid, metrics)
    ground.assert_called_once_with(17, 2)
    assert len(metrics["comparisons"]) == 3


def test_timings_use_twenty_calls_per_command(game):
    metrics = {}
    with patch.object(game, "nearby", wraps=game.nearby) as nearby, patch.object(
        game, "ground", wraps=game.ground
    ) as ground:
        smoke._check_surroundings(game, metrics)
    assert [c.args for c in nearby.call_args_list] == [(150,)] * 21
    assert [c.args for c in ground.call_args_list] == [(17, 2)] * 21


def test_eight_attempts_max_and_bad_arrival_fails_immediately(game):
    game.step(0)
    grid = game.ground(17, 2)
    with patch.object(smoke, "walk_to", return_value=None) as walk:
        with pytest.raises(GameError, match="8 tries"):
            smoke._walk_grid(game, grid, {})
        assert walk.call_count == 8

    def wrong_height(game, x, z):
        return dict(x=x, y=grid.height_at(x, z) + 0.51, z=z)

    with patch.object(smoke, "walk_to", side_effect=wrong_height) as walk:
        with pytest.raises(GameError, match="height at arrival"):
            smoke._walk_grid(game, grid, {})
        assert walk.call_count == 1

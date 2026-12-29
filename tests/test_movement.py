import json
from dataclasses import replace

import pytest

from botw import smoke
from botw.fake_game import fake_config
from botw.game import Game, GameConfig, GameError
from botw.vec_env import VecEnv


def test_draw_default_overrides_inherited_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("SAVAGEWIND_NO_DRAW", "1")
    config = GameConfig(root=tmp_path)
    assert config.draw is True
    assert config.environment(tmp_path)["SAVAGEWIND_NO_DRAW"] == "0"
    off = replace(config, draw=False)
    assert off.display and off.environment(tmp_path)["SAVAGEWIND_NO_DRAW"] == "1"
    with pytest.raises(ValueError, match="draw"):
        replace(config, draw="off")
    with Game(fake_config(tmp_path, warp="plateau")) as game:
        assert game.state()["draw"] is True


@pytest.mark.parametrize("draw,env", [
    (True, {"SAVAGEWIND_NO_DRAW": "1"}),
    (False, {"SAVAGEWIND_NO_DRAW": "0"}),
    (False, {"BOTW_FAKE_LEGACY_STATE": "1"}),
])
def test_boot_rejects_unverified_draw_mode(tmp_path, draw, env):
    game = Game(fake_config(tmp_path, draw=draw, extra_env=env))
    with pytest.raises(GameError, match=r"state\.draw"):
        game.launch(timeout=3, connect_timeout=3)
    assert not game.alive()


def test_older_drawn_build_cannot_be_used_as_proof(tmp_path):
    game = Game(GameConfig(root=tmp_path))
    game.check_draw({})
    with pytest.raises(GameError, match="0012"):
        game.check_draw({}, require=True)


def test_no_draw_refuses_shot_and_keeps_hold(tmp_path):
    with Game(fake_config(tmp_path, draw=False, warp="plateau")) as game:
        start = game.step(0)["game_frame"]
        target = game.config.data_dir / "old.png"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"stale")
        with pytest.raises(GameError, match="screenshot with drawing off"):
            game.screenshot(target)
        with pytest.raises(GameError, match="screenshot with drawing off"):
            game.data("shot old.png")
        assert target.read_bytes() == b"stale"
        assert game.state()["game_frame"] == start
        assert game.rays([(0, 10, 0, 0, -10, 0)]) == [pytest.approx(0.5)]
        game.stick("l", 0, 1, 10)
        assert game.step(10)["game_frame"] == start + 10
        assert game.pos()["z"] > 0


def test_no_draw_propagates_to_copies(tmp_path):
    config = fake_config(tmp_path, draw=False, control_stdio=True)
    with VecEnv(config, copies=2) as env:
        obs = env.reset()
        assert len(obs) == 2
        assert all(o["state"]["draw"] is False for o in obs)


def test_movement_rates_use_process_cpu_time():
    rates = smoke._movement_rates(80, 0.5, 2.0)
    assert rates["cores"] == 4
    assert rates["fps"] == 160
    assert rates["fps_per_core"] == 40
    with pytest.raises(GameError, match="timing"):
        smoke._movement_rates(80, 1, 0)


@pytest.mark.parametrize("drawn,undrawn,passed", [
    (20, 20.2, True), (20, 19.8, True), (20, 20.201, False), (20, 19.799, False), (0, 0, False)
])
def test_movement_tolerance_is_relative_to_drawn_distance(drawn, undrawn, passed):
    m = dict(drawn=dict(distance=drawn, fps_per_core=10), undrawn=dict(distance=undrawn, fps_per_core=9))
    errors = []
    smoke._compare_movement(m, errors)
    assert (not errors) == passed
    assert m["gain"] == 0.9  # A slowdown is reported but does not fail the movement check.


def test_movement_command_compares_game_frames_from_one_save(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BOTW_FAKE_SKIP_PRESENT_EVERY", "3")
    path = tmp_path / "rates.json"
    status = smoke.main(["--build", "ours", "--no-draw", "--check", "movement", "--fake",
                         "--root", str(tmp_path), "--json", str(path)])
    output = capsys.readouterr().out
    assert status == 0, output
    a, b, summary = output.splitlines()
    assert a.startswith("drawn") and b.startswith("undrawn")
    assert all("fps/core" in line and "wall s" in line for line in (a, b))
    assert summary.startswith("MOVEMENT PASS")
    result = json.loads(path.read_text())
    assert result["passed"] and not result["leftover_processes"]
    m = result["movement"]
    assert m["start"] == "plateau-open"
    assert m["drawn"]["origin"] == m["undrawn"]["origin"]
    assert m["drawn"]["pid"] != m["undrawn"]["pid"]
    for mode in ("drawn", "undrawn"):
        row = m[mode]
        assert row["draw"] is (mode == "drawn")
        assert row["end_frame"] - row["start_frame"] == m["frames"] == 80
        assert row["distance"] == pytest.approx(22.56)
        assert row["fps"] == pytest.approx(80 / row["wall_seconds"])
        assert row["fps_per_core"] == pytest.approx(80 / row["cpu_seconds"])

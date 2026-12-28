import json
import subprocess
from unittest.mock import patch

import pytest

from botw import smoke


def run_smoke(root, *args, output="result.json"):
    path = root / output
    status = smoke.main(["--root", str(root), "--minutes", "0.01", "--json", str(path), *args])
    result = json.loads(path.read_text())
    assert status == (0 if result["passed"] else 1)
    return result


@pytest.mark.parametrize("args, folder, warmup", [
    ([], "squashfs-root", 10),
    (["--build", "ours", "--warmup", "2.5"], "ours", 2.5),
])
def test_launcher_and_warmup(tmp_path, capsys, args, folder, warmup):
    launcher = tmp_path / folder / "AppRun"
    launcher.parent.mkdir()
    launcher.touch()
    events = []

    def start_game(game, fake):
        game.time_to_world = 1.5
        events.append(("world", game.config.app_command))

    def sample(game, seconds, result):
        events.append(("sample", seconds))

    with (
        patch.object(smoke.Compositor, "start"),
        patch.object(smoke, "start_game", start_game),
        patch.object(smoke, "time") as clock,
        patch.object(smoke, "sample", sample),
        patch.object(smoke, "walk", return_value=8.46),
        patch.object(smoke, "check_shot", return_value=True),
    ):
        clock.sleep.side_effect = lambda seconds: events.append(("sleep", seconds))
        result = run_smoke(tmp_path, *args)

    assert result["passed"], result["errors"]
    assert events == [("world", [str(launcher), "run"]), ("sleep", warmup), ("sample", 0.6)]
    first_line = capsys.readouterr().out.splitlines()[0]
    assert result["build"] in first_line and f"{launcher} run" in first_line


def test_missing_launcher(tmp_path, capsys):
    with patch.object(smoke.Compositor, "start") as start:
        result = run_smoke(tmp_path, "--build", "ours")
    start.assert_not_called()
    assert not result["passed"]
    assert f"Launcher not found: {tmp_path / 'ours/AppRun'}" in capsys.readouterr().out


def test_scene_environment_and_json(tmp_path, capsys):
    with patch("botw.game.subprocess.Popen", wraps=subprocess.Popen) as launch:
        result = run_smoke(tmp_path, "--fake", "--step", "30", "--warp", "stable",
                           "--time", "9.5", "--weather", "0")
    assert result["passed"], result["errors"]
    env = launch.call_args.kwargs["env"]
    assert env["SAVAGEWIND_TEST_TIME"] == "9.5"
    assert env["SAVAGEWIND_TEST_WEATHER"] == "0"
    assert result["build"] == "release"
    assert result["step"] == 30 and result["warp"] == "stable"
    assert result["time"] == 9.5 and result["weather"] == 0
    assert "Warming up" not in capsys.readouterr().out


@pytest.mark.parametrize("fps, args, passed", [
    (115, [], True),
    (60, [], False),
    (60, ["--tolerance", "0.6"], True),
    (160, [], True),
])
def test_baseline(tmp_path, monkeypatch, capsys, fps, args, passed):
    monkeypatch.setenv("BOTW_FAKE_FPS", "120")
    release = run_smoke(tmp_path, "--fake", output="release.json")
    assert release["passed"], release["errors"]
    monkeypatch.setenv("BOTW_FAKE_FPS", str(fps))
    result = run_smoke(tmp_path, "--fake", "--build", "ours", "--baseline",
                       str(tmp_path / "release.json"), *args)
    assert result["build"] == "ours"
    assert result["passed"] is passed, result["errors"]
    assert result["avg_fps"] == pytest.approx(fps, abs=3)
    output = capsys.readouterr().out
    change = (result["avg_fps"] - release["avg_fps"]) / release["avg_fps"]
    assert f"Baseline {release['avg_fps']} fps, current {result['avg_fps']} fps" in output
    assert f"({change:+.1%})" in output
    if not passed:
        assert "10% below baseline" in result["errors"][0]


@pytest.mark.parametrize("current, passed", [(42.3, True), (42.2, False)])
def test_tolerance_boundary(tmp_path, current, passed):
    path = tmp_path / "release.json"
    scene = dict(step=20, warp=None, time=None, weather=None)
    path.write_text(json.dumps(dict(scene, avg_fps=47)))
    result = dict(scene, avg_fps=current, errors=[])
    smoke.compare_baseline(result, path, 0.10)
    assert (not result["errors"]) is passed


def test_scene_mismatch(tmp_path):
    path = tmp_path / "release.json"
    path.write_text(json.dumps(dict(step=30, warp="stable", time=10, weather=0, avg_fps=100)))
    result = run_smoke(tmp_path, "--fake", "--baseline", str(path))
    assert not result["passed"]
    error = result["errors"][0]
    assert "scene mismatch" in error
    assert all(key in error for key in ("step", "warp", "time", "weather"))


@pytest.mark.parametrize("contents", [None, b"not JSON", b"\xff"])
def test_bad_baseline(tmp_path, contents):
    path = tmp_path / "bad.json"
    if contents is not None:
        path.write_bytes(contents)
    result = {"errors": []}
    smoke.compare_baseline(result, path, 0.10)
    assert "Cannot read baseline" in result["errors"][0]


@pytest.mark.parametrize("baseline", [
    [], {}, {"avg_fps": 0}, {"avg_fps": -1}, {"avg_fps": True}, {"avg_fps": "120"},
    {"avg_fps": float("inf")},
])
def test_bad_baseline_fps(tmp_path, baseline):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(baseline))
    result = {"errors": []}
    smoke.compare_baseline(result, path, 0.10)
    assert "positive avg_fps" in result["errors"][0]


def test_missing_scene_metadata(tmp_path):
    path = tmp_path / "release.json"
    path.write_text(json.dumps({"avg_fps": 120}))
    result = dict(step=20, warp=None, time=None, weather=None, avg_fps=120, errors=[])
    smoke.compare_baseline(result, path, 0.10)
    assert "missing step" in result["errors"][0]

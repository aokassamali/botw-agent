import json
import subprocess
from unittest.mock import Mock, patch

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


def test_step_check(tmp_path, capsys, monkeypatch):
    check_shot = smoke.check_shot
    start_game = smoke.start_game
    launches = []

    def start_copy(game, fake):
        if launches:
            previous = launches[0]
            assert previous.config is game.config
            assert previous.proc is None and not smoke.group_alive(previous.pid)
        start_game(game, fake)
        game.ask_many = Mock(wraps=game.ask_many)
        game.step = Mock(wraps=game.step)
        launches.append(game)

    def held_shot(game, path):
        status = game.step_status()
        assert status["held"] is True
        assert not game.data("input")["l.held"]
        ok = check_shot(game, path)
        assert game.step_status() == status
        return ok

    monkeypatch.setattr(smoke, "start_game", start_copy)
    monkeypatch.setattr(smoke, "check_shot", held_shot)
    shot = tmp_path / "held.png"
    with patch.object(smoke.Compositor, "start") as start, patch.object(smoke.Compositor, "stop") as stop:
        result = run_smoke(tmp_path, "--fake", "--check", "step", "--build", "ours",
                           "--warmup", "0.01", "--warp", "stable", "--time", "9.5",
                           "--weather", "0", "--shot", str(shot))
    assert result["passed"], result["errors"]
    start.assert_called_once()
    stop.assert_called_once()
    first, second = launches
    moves = [c.args[0] for c in first.ask_many.call_args_list if c.args[0][0].startswith("step ")]
    assert moves == [["step 1", "pos"]] * 6 + [["step 6", "pos"]] + [["step 1", "pos"]] * 81
    assert [c.args[0] for c in first.step.call_args_list] == [
        0, 20, *([1] * 10), 40, 6, 40, 40, 5, 40, 0,
    ]
    assert second.proc is None
    assert result["build"] == "ours" and result["warp"] == "stable"
    assert result["time"] == 9.5 and result["weather"] == 0
    assert result["screenshot_ok"] and shot.read_bytes().startswith(b"\x89PNG")
    assert not result["leftover_processes"]
    step = result["step"]
    assert [launch["pid"] for launch in step["launches"]] == [first.pid, second.pid]
    assert all(not launch["leftover_processes"] for launch in step["launches"])
    assert step["held_frame"] >= step["initial_frame"]
    frame = step["held_frame"] + 20
    assert frame == step["step20_frame"] == step["state_frame"]
    assert step["hold_samples"] == 8 and step["hold_seconds"] >= 2
    assert step["repeat_frames"] == list(range(frame + 1, frame + 11))
    assert not step["unparked_frames"]
    assert step["cut_distances"] == pytest.approx(dict.fromkeys("ABCD", 6 * 8.46 / 30))
    assert step["cut_b_immediate"] == step["cut_b_delayed"]
    assert step["cut_spread"] == 0 and step["cut_tolerance"] == 0.03
    assert step["stepped_start_frame"] == frame + 10 + 4 * (6 + 40)
    assert step["shot_frame"] == step["stepped_start_frame"] + 80
    assert step["stepped_start_position"] == step["free_start_position"]
    assert step["stepped_start_position"][2] == pytest.approx(24 * 8.46 / 30)
    assert step["start_distance"] == 0
    assert step["d_step"] == pytest.approx([k * 8.46 / 30 for k in range(81)])
    assert step["distance_30"] == step["d_step"][30] == 8.46
    assert step["pause_seconds"] == pytest.approx(25 / step["estimated_fps"])
    samples = step["samples"]
    assert 2 <= len(samples) <= 3
    assert all(s["k"] < 45 for s in samples[:-1])
    assert 45 <= samples[-1]["k"] <= 80
    for sample in samples:
        assert sample["d_free"] == sample["d_step"] == step["d_step"][sample["k"]]
        assert sample["offset"] == 0
    ks = [s["k"] for s in samples if s["k"] >= 15]
    assert len(ks) >= 2
    assert [(p["k1"], p["k2"]) for p in step["pairs"]] == list(zip(ks, ks[1:]))
    assert all(p["passed"] and p["difference_percent"] == 0 for p in step["pairs"])
    output = capsys.readouterr().out
    assert output.count("Warming up for 0.01 s") == 2
    assert "A=1.692000  B=1.692000  C=1.692000  D=1.692000" in output
    assert "30 stepped frames: 8.460 units (free-running reference 8.46 units)" in output
    assert output.count("Sample k=") == len(samples)
    assert output.count("difference +0.000%") == len(step["pairs"])
    assert output.splitlines()[-1] == "STEP PASS"


def test_step_skipped_presents(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BOTW_FAKE_SKIP_PRESENT_EVERY", "2")
    result = run_smoke(tmp_path, "--fake", "--check", "step", "--warmup", "0")
    assert result["passed"], result["errors"]
    step = result["step"]
    assert step["step20_frame"] - step["held_frame"] == 20
    assert step["step20_present"] - step["held_present"] == 10
    assert step["pairs"] and all(p["passed"] for p in step["pairs"])
    assert capsys.readouterr().out.splitlines()[-1] == "STEP PASS"


@pytest.mark.parametrize("advance, drift, message", [
    (21, False, "present count"),
    (19, True, "Hold changed"),
])
def test_hold_checks_presents(advance, drift, message):
    game = Mock()
    game.state.return_value = dict(game_frame=100, frame=50)
    game.step.side_effect = [
        dict(game_frame=100, frame=50, frames=0, held=True, parked=True),
        dict(game_frame=120, frame=50 + advance, frames=20, held=True, parked=True),
    ]
    pos = dict(x=1, y=2, z=3)
    game.ask_many.side_effect = [
        (dict(game_frame=120, frame=50 + advance + delta), pos) for delta in (0, int(drift))
    ]
    with patch.object(smoke.time, "sleep"), pytest.raises(smoke.GameError, match=message):
        smoke._check_hold(game, {})


def test_step_unpatched(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BOTW_FAKE_NO_STEP", "1")
    result = run_smoke(tmp_path, "--fake", "--check", "step")
    assert not result["passed"] and not result["leftover_processes"]
    assert "unpatched" in result["errors"][0]
    assert len(result["step"]["launches"]) == 1
    assert "held_frame" not in result["step"] and not result["screenshot_ok"]
    assert capsys.readouterr().out.splitlines()[-1].startswith("STEP FAIL:")


@pytest.mark.parametrize("args, spread_fails", [([], True), (["--cut-tolerance", "0.3"], False)])
def test_step_late_settle(tmp_path, monkeypatch, capsys, args, spread_fails):
    monkeypatch.setenv("BOTW_FAKE_LATE_SETTLE", "1")
    result = run_smoke(tmp_path, "--fake", "--check", "step", *args)
    assert not result["passed"] and not result["leftover_processes"]
    step = result["step"]
    assert step["cut_b_delayed"]["z"] - step["cut_b_immediate"]["z"] == pytest.approx(8.46 / 30)
    assert step["cut_spread"] == pytest.approx(8.46 / 30)
    assert any("cut B position changed" in error for error in result["errors"])
    assert any("step cuts differ" in error for error in result["errors"]) is spread_fails
    assert all(pair["passed"] for pair in step["pairs"])
    assert capsys.readouterr().out.splitlines()[-1].startswith("STEP FAIL:")


@pytest.mark.parametrize("args, passed", [([], False), (["--speed-tolerance", "0.05"], True)])
def test_step_speed_difference(tmp_path, monkeypatch, capsys, args, passed):
    monkeypatch.setenv("BOTW_FAKE_STEP_SPEED_SCALE", "1.05")
    result = run_smoke(tmp_path, "--fake", "--check", "step", "--step", "30", *args)
    assert result["passed"] is passed, result["errors"]
    assert result["screenshot_ok"] and not result["leftover_processes"]
    step = result["step"]
    assert step["fixed_step"] == 30
    assert step["pairs"]
    for pair in step["pairs"]:
        assert pair["stepped_distance"] == pytest.approx(pair["free_distance"] * 1.05)
        assert pair["difference_percent"] == pytest.approx(100 * (1 / 1.05 - 1))
        assert pair["passed"] is passed
    output = capsys.readouterr().out
    assert "difference -4.762%" in output
    if not passed:
        assert "speed" in result["errors"][0]
        assert output.splitlines()[-1].startswith("STEP FAIL:")


def test_step_different_start(tmp_path, monkeypatch):
    original = smoke.start_game
    launches = 0

    def start_game(game, fake):
        nonlocal launches
        original(game, fake)
        launches += 1
        if launches == 2:
            game.step(0)
            game.stick("l", 1, 0, 1)
            game.step(1)
            game.free_run()

    monkeypatch.setattr(smoke, "start_game", start_game)
    result = run_smoke(tmp_path, "--fake", "--check", "step")
    assert not result["passed"] and not result["leftover_processes"]
    assert "the two launches did not start in the same place" in result["errors"][0]
    assert result["step"]["start_distance"] > 0.01
    assert len(result["step"]["launches"]) == 2


def test_step_reference_checks_each_frame_and_releases_stick():
    game = Mock()
    game.step.return_value = dict(frame=9, game_frame=17, frames=0, held=True, parked=True)
    game.data.return_value = dict(x=3, y=4, z=5)
    game.ask_many.side_effect = [
        [dict(frame=9, game_frame=18, frames=1, held=True, parked=True), dict(x=6, y=8, z=9)],
        [dict(frame=9, game_frame=20, frames=1, held=True, parked=True), dict(x=8, y=9, z=10)],
    ]
    metrics = {}
    with pytest.raises(smoke.GameError, match="ended at 20, expected 19"):
        smoke._stepped_reference(game, metrics)
    assert metrics["d_step"] == [0.0, 5.0]
    game.stick.assert_called_with("l", 0, 0)
    game.free_run.assert_not_called()


@pytest.mark.parametrize("reported", [{}, {"fps": 100}])
def test_step_fps_estimate_uses_game_frames(reported):
    game = Mock()
    game.state.side_effect = [dict(frame=50, game_frame=100, **reported), dict(frame=75, game_frame=180)]
    with patch.object(smoke, "time") as clock:
        clock.monotonic.side_effect = [10, 10.25]
        assert smoke._estimate_fps(game) == 320
    game.step.assert_not_called()


def free_run_fixture(ks, distances, fps=100):
    game = Mock()
    game.step.side_effect = [dict(frame=9, game_frame=1000 + k, frames=0, held=True, parked=True) for k in [0, *ks]]
    game.data.side_effect = [dict(x=0, y=0, z=d) for d in [0, *distances]]
    metrics = dict(stepped_start_position=[0, 0, 0], d_step=list(range(81)), speed_tolerance=0.01,
                   estimated_fps=fps)
    return game, metrics


def test_step_offsets_are_diagnostic_and_each_pair_must_pass():
    # A one-frame lead on the first two samples cancels in the first pair.
    # The final interval is slower. Its error must survive even if the overall
    # distance or the nearest offset would have passed.
    game, metrics = free_run_fixture([15, 40, 60], [16, 41, 60])
    with patch.object(smoke.time, "sleep"):
        smoke._free_samples(game, metrics)
    errors = []
    smoke._compare_samples(metrics, errors)
    assert [s["offset"] for s in metrics["samples"]] == [1, 1, 0]
    assert [p["difference_percent"] for p in metrics["pairs"]] == [0, -5]
    assert len(errors) == 1 and "40 to 60" in errors[0]


def test_step_uses_matching_ground_and_stops_at_reference_end():
    game, metrics = free_run_fixture([30, 80], [29, 54], fps=2000)
    metrics["d_step"] = [min(k, 30) + max(k - 30, 0) / 2 for k in range(81)]
    with patch.object(smoke.time, "sleep") as sleep:
        smoke._free_samples(game, metrics)
    assert sleep.call_count == 2 and sleep.call_args.args == (0.02,)
    assert [s["offset"] for s in metrics["samples"]] == [-1, -1]
    errors = []
    smoke._compare_samples(metrics, errors)
    assert not errors
    assert metrics["pairs"][0]["stepped_distance"] == 25


def test_step_outside_reference():
    game, metrics = free_run_fixture([20, 44, 81], [20, 44, 81])
    with patch.object(smoke.time, "sleep"), pytest.raises(smoke.GameError, match="outside the 80-frame reference"):
        smoke._free_samples(game, metrics)
    assert metrics["samples"][-1] == {"k": 81, "d_free": 81}
    game.stick.assert_called_with("l", 0, 0)
    assert game.free_run.call_count == 4


@pytest.mark.parametrize("ks", [[5, 10, 15], [12, 45]])
def test_step_too_few_samples(ks):
    game, metrics = free_run_fixture(ks, ks, fps=10)
    with patch.object(smoke.time, "sleep") as sleep:
        smoke._free_samples(game, metrics)
    assert sleep.call_count == len(ks) and sleep.call_args.args == (0.5,)
    with pytest.raises(smoke.GameError, match="at least 2 samples with k >= 15"):
        smoke._compare_samples(metrics, [])

import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from botw import smoke
from botw.fake_game import FakeGame, fake_config
from botw.game import Compositor, Game, GameConfig, GameError, GameGone, GameTimeout, group_alive


REAL_REPLIES = json.loads((Path(__file__).parent / "fixtures/real_replies.json").read_text())


@pytest.fixture
def game(tmp_path):
    copy = Game(fake_config(tmp_path))
    try:
        yield copy
    finally:
        copy.stop()


def assert_gone(pid):
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


def wait_frames(game, count):
    end = time.monotonic() + 2
    target = game.state()["game_frame"] + count
    while game.state()["game_frame"] < target:
        assert time.monotonic() < end, "frame counter stalled"
        time.sleep(0.01)


def assert_reply_shape(actual, recorded, path):
    # JSON has one numeric type. Python also treats bool as an int subclass.
    if type(recorded) in (int, float):
        assert type(actual) in (int, float), path
    else:
        assert type(actual) is type(recorded), path
    if isinstance(recorded, dict):
        for key, value in recorded.items():
            assert key in actual, f"{path}.{key}"
            assert_reply_shape(actual[key], value, f"{path}.{key}")


@pytest.mark.parametrize("command", [
    "version", "state", "pos", "camera", "input", "memstats", "time", "look status",
])
def test_real_reply_shape(game, command):
    with game:
        reply = game.ask(command)
        assert reply["ok"] is True
        assert_reply_shape(reply, REAL_REPLIES[command], command)


def test_config_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("BOTW_GAME_ROOT", str(tmp_path))
    c = GameConfig()
    assert c.root == tmp_path
    assert c.app_command == [str(tmp_path / "squashfs-root/AppRun"), "run"]
    assert c.data_dir == tmp_path / "data"
    assert c.scratch_dir == tmp_path / "scratch"
    assert (c.port, c.step, c.stop_timeout) == (7801, 20, 20)
    assert (c.io_timeout, c.load_io_timeout) == (10, 60)
    assert (c.press_interval, c.poll_interval) == (1.5, 1)


def test_launch_and_read(game):
    game.config.warp = "stable"
    game.config.time = 9.5
    game.start()
    assert game.alive()
    assert os.getsid(game.pid) == game.pid
    assert game.log_path.is_file()
    assert not list(game.save_dir.iterdir())
    game.connect(timeout=2)
    assert game.data("ping")["pong"]
    assert game.data("version")["version"] == "fake"
    assert "x" not in game.pos()
    assert not game.read()["in_world"]
    game.enter_world(timeout=2)
    assert 0 < game.time_to_world < 4
    assert game.data("get") == {"vsync": "off", "fps": "360"}
    pos = game.pos()
    assert pos["place"] == "swr:1 x=0.00 y=0.00 z=0.00 yaw=0.0 pitch=0.0 hour=9.50"
    assert type(pos["stamina"]) is int and pos["stamina"] == 3000
    assert all(isinstance(pos[key], float) for key in ("x", "y", "z"))
    state = game.state()
    assert state["uptime_s"] > 0 and not state["game_menu"]
    assert state["hour"] == game.data("time")["hour"] == 9.5
    frame = state["frame"]
    assert isinstance(frame, int)
    camera = game.camera()
    reading = game.read()
    assert reading["frame"] >= frame
    assert reading["pos"] == pos
    assert reading["camera"] == camera
    assert reading["stamina"] == pos["stamina"]
    assert reading["in_world"]
    assert {"rss_mb", "gpu_local_mb"} <= game.data("memstats").keys()


def test_reply_timeouts(game):
    game.start()
    game.connect(timeout=2)
    game.config.load_io_timeout = 3
    with patch.object(game, "_send", wraps=game._send) as send:
        game.ask("ping")
        send.assert_called_with("ping", game.config.io_timeout)
        game.ask("ping", timeout=120)
        send.assert_called_with("ping", 120)
        send.reset_mock()
        game.enter_world(timeout=5)
        assert all(call.args[1] == 3 for call in send.call_args_list)
        send.reset_mock()
        game.enter_world(timeout=2)
        assert all(0 < call.args[1] <= 2 for call in send.call_args_list)


def test_loading_and_optional_fields(game):
    # A build may reject pos on the title screen and omit stamina in the world.
    frame = {"ok": True, "data": {"frame": 42}}
    camera = {"ok": True, "data": {"direction": [0, 0, 1]}}
    replies = [
        frame, {"ok": False, "error": "loading"}, camera,
        frame, {"ok": True, "data": {"x": 0, "y": 1, "z": 2}}, camera,
    ]
    with patch.object(game, "ask", side_effect=replies):
        assert not game.read()["in_world"]
        reading = game.read()
    assert reading["in_world"] and reading["stamina"] is None
    assert reading["camera"] == camera["data"]


def test_per_copy_save_and_process_environment(game, tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":1")
    base = tmp_path / "base"
    (base / "sub").mkdir(parents=True)
    marker = Path("sub/marker")
    (base / marker).write_text("base")
    c = game.config
    c.base_save_dir = base
    c.step, c.warp, c.weather, c.time, c.gpu = 30, "stable", 0, 10, 0
    c.cpus = [min(os.sched_getaffinity(0))]
    c.extra_env["BOTW_TEST_EXTRA"] = "value"
    with game:
        save = game.save_dir
        assert save == c.scratch_dir / f"copy-{c.port}" / "save"
        leftover = save.parent / "old-run"
        leftover.touch()
        assert (save / marker).read_text() == "base"
        (save / marker).write_text("changed")
        assert (base / marker).read_text() == "base"
        assert Path(f"/proc/{game.pid}/cwd").resolve() == c.root
        assert os.sched_getaffinity(game.pid) == set(c.cpus)
        entries = Path(f"/proc/{game.pid}/environ").read_bytes().split(b"\0")
        expected = {
            "VK_DRIVER_FILES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "SDL_VIDEO_DRIVER": "wayland",
            "WAYLAND_DISPLAY": c.wayland_display,
            "XDG_RUNTIME_DIR": str(c.runtime_dir),
            "SAVAGEWIND_DATA_ROOT": str(c.data_dir),
            "SAVAGEWIND_CONTROL": str(c.port),
            "SAVAGEWIND_SAVE_DIR": str(save),
            "SAVAGEWIND_NO_LAUNCHER": "1",
            "SAVAGEWIND_HIDDEN": "1",
            "SAVAGEWIND_NO_AUDIO": "1",
            "SAVAGEWIND_DEBUG_FIXED_STEP": "30",
            "SAVAGEWIND_TEST_WARP": "stable",
            "SAVAGEWIND_TEST_WEATHER": "0",
            "SAVAGEWIND_TEST_TIME": "10",
            "SAVAGEWIND_GPU": "0",
            "BOTW_TEST_EXTRA": "value",
        }
        for key, value in expected.items():
            assert any(entry == f"{key}={value}".encode() for entry in entries), key
        assert not any(entry.startswith(b"DISPLAY=") for entry in entries)
    assert game.log_path.is_file()
    with game:
        assert game.save_dir == save
        assert not leftover.exists()
        assert (game.save_dir / marker).read_text() == "base"


@pytest.mark.parametrize("step,x,y", [(20, 0, 1), (30, -0.5, 0.25)])
def test_movement_and_expiry(game, step, x, y):
    game.config.step = step
    with game:
        count = round(step * 1.5)
        start = game.pos()
        game.stick("l", x, y, count)
        controls = game.data("input")
        assert (controls["l.x"], controls["l.y"]) == (x, y)
        assert controls["l.held"] is False
        wait_frames(game, count + 1)
        end = game.pos()
        # At yaw zero the camera looks along +z and its right vector is -x.
        assert end["x"] - start["x"] == pytest.approx(-8.46 * x, abs=0.01)
        assert end["z"] - start["z"] == pytest.approx(8.46 * y, abs=0.01)
        controls = game.data("input")
        assert controls["l.x"] == controls["l.y"] == 0
        assert controls["l.held"] is False
        wait_frames(game, 3)
        assert game.pos() == end


def test_buttons_and_stick_holds(game):
    with game:
        game.release()
        game.hold("x")
        game.press("b", 20)
        controls = game.data("input")
        assert controls["b"] and controls["x"]
        wait_frames(game, 21)
        controls = game.data("input")
        assert not controls["b"] and controls["x"]
        game.hold("y")
        game.release("x")
        controls = game.data("input")
        assert not controls["x"] and controls["y"]
        game.stick("r", 1, 0)
        assert game.data("input")["r.held"] is True
        game.release()
        controls = game.data("input")
        assert controls == dict(REAL_REPLIES["input"]["data"], frame=controls["frame"])
        game.stick("l", 0, 1, 30)
        controls = game.data("input")
        assert controls == dict(REAL_REPLIES["input (stick held)"]["data"], frame=controls["frame"])


def test_camera_direction_and_look_status(game):
    with game:
        recorded = REAL_REPLIES["camera"]["data"]
        game.look(recorded["yaw"], recorded["pitch"])
        camera = game.camera()
        for axis in ("dx", "dy", "dz"):
            assert camera[axis] == pytest.approx(recorded[axis])
        game.look(25.5, -20)
        camera = game.camera()
        status = game.data("look status")
        assert camera["yaw"] == status["yaw"] == 25.5
        assert camera["pitch"] == status["pitch"] == -20
        assert math.hypot(camera["dx"], camera["dy"], camera["dz"]) == pytest.approx(1)
        assert "yaw=25.5 pitch=-20.0" in game.pos()["place"]


def test_validate_before_sending(game):
    with patch.object(game, "ask") as ask:
        for action, args in [
            (game.stick, ("l", 1.01, 0)), (game.stick, ("r", 0, -2)),
            (game.stick, ("z", 0, 0)), (game.stick, ("l", 0, 0, 0)),
            (game.press, ("a", -1)), (game.press, ("a", 1.5)),
            (game.hold, ("a\nexit",)), (game.release, ("",)),
            (game.look, (0, float("nan"))),
        ]:
            with pytest.raises(ValueError):
                action(*args)
        ask.assert_not_called()


def test_screenshot(game, tmp_path):
    with game:
        dest = tmp_path / "images" / "a shot.png"
        assert game.screenshot(dest, timeout=1) == dest
        png = dest.read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert b"IDAT" in png and b"IEND" in png
        assert not list(game.config.data_dir.glob("*.png"))


def test_missing_screenshot(game, tmp_path):
    game.config.extra_env["BOTW_FAKE_NO_SHOT"] = "1"
    with game:
        dest = tmp_path / "old.png"
        dest.write_bytes(b"previous")
        with pytest.raises(GameTimeout):
            game.screenshot(dest, timeout=0.1)
        assert dest.read_bytes() == b"previous"


def test_incomplete_png(game, tmp_path, monkeypatch):
    def partial_shot(command, **kwargs):
        (game.config.data_dir / command.split()[1]).write_bytes(b"\x89PNG\r\n\x1a\n")

    game.config.data_dir.mkdir()
    monkeypatch.setattr(game, "data", partial_shot)
    with pytest.raises(GameError, match="PNG"):
        game.screenshot(tmp_path / "shot.png", timeout=0.05)
    assert not (tmp_path / "shot.png").exists()


@pytest.mark.parametrize("ignore_exit", [True, False])
def test_stop(game, ignore_exit):
    game.config.extra_env["BOTW_FAKE_IGNORE_EXIT"] = str(int(ignore_exit))
    game.launch(timeout=2, connect_timeout=2)
    proc = game.proc
    game.stop()
    game.stop()
    assert not game.alive()
    assert proc.returncode == (-signal.SIGKILL if ignore_exit else 0)
    assert_gone(proc.pid)


def test_zombie_only_group_is_inactive(game):
    game.start()
    assert group_alive(game.pid)
    game.proc.kill()
    os.waitid(os.P_PID, game.pid, os.WEXITED | os.WNOWAIT)  # Leave it unreaped until stop().
    os.killpg(game.pid, 0)
    assert not group_alive(game.pid)
    with patch.object(Path, "iterdir", side_effect=FileNotFoundError):
        assert group_alive(game.pid)
    game.stop()
    assert_gone(game.pid)


def test_context_exception(game):
    with pytest.raises(RuntimeError, match="test failure"):
        with game:
            pid = game.pid
            raise RuntimeError("test failure")
    assert_gone(pid)


def test_never_in_world_cleans_up_failed_launch(game):
    game.config.extra_env["BOTW_FAKE_NEVER_WORLD"] = "1"
    with pytest.raises(GameTimeout, match="world"):
        game.launch(timeout=0.35, connect_timeout=2)
    assert not game.alive()
    assert_gone(game.pid)


def test_hung_game(game):
    game.config.extra_env["BOTW_FAKE_HANG_AFTER"] = "1"
    game.config.io_timeout = 0.1
    game.start()
    game.connect(timeout=2)
    pid = game.pid
    assert game.data("ping")
    with pytest.raises(GameTimeout):
        game.state()
    game.stop()
    assert_gone(pid)


def test_spontaneous_exit(game):
    game.config.extra_env["BOTW_FAKE_EXIT_AFTER"] = "0.25"
    game.start()
    game.connect(timeout=2)
    assert game.proc.wait(timeout=2) == 0
    with pytest.raises(GameGone):
        game.state()
    assert_gone(game.pid)


def test_closes_while_waiting_for_reply(game):
    game.config.extra_env.update(BOTW_FAKE_HANG_AFTER="0", BOTW_FAKE_EXIT_AFTER="0.25")
    game.start()
    game.connect(timeout=2)
    with pytest.raises(GameGone):
        game.ask("ping")
    game.stop()
    assert_gone(game.pid)


def test_connect_retries_os_error(game):
    game.config.control_stdio = False
    client = Mock(spec=socket.socket)
    with patch.object(socket, "create_connection", side_effect=[OSError(), client]) as connect:
        game.connect(timeout=1)
        assert connect.call_count == 2
    client.setsockopt.assert_called_once_with(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def test_fake_server_tcp_nodelay(tmp_path):
    # Exercise the TCP accept path even when this runner forbids loopback sockets.
    fake = FakeGame(data_dir=tmp_path)

    def serve_client(client, send):
        client.setsockopt.assert_called_once_with(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        fake.stop()

    with (
        patch.object(socket, "create_server"),
        patch("botw.fake_game.select.select", return_value=([True], [], [])),
        patch.object(fake, "_serve_client", serve_client),
    ):
        fake.start(background=False)


def test_control_never_listens(game):
    game.config.extra_env["BOTW_FAKE_NO_LISTEN"] = "1"
    game.config.control_stdio = False
    game.start()
    pid = game.pid
    with pytest.raises(GameTimeout, match="port"):
        game.connect(timeout=0.25)
    game.stop()
    assert_gone(pid)


def test_death_during_connect(game):
    game.config.extra_env.update(BOTW_FAKE_NO_LISTEN="1", BOTW_FAKE_EXIT_AFTER="0.1")
    game.start()
    with pytest.raises(GameGone):
        game.connect(timeout=2)


def test_unknown_command(game):
    with game:
        assert game.ask("unknown")["ok"] is False
        with pytest.raises(GameError, match="unknown"):
            game.data("unknown")
        assert game.data("ping")


def test_in_process_fake(game):
    # The clock runs in the server thread even with no listener or client.
    with FakeGame(no_listen=game.config.control_stdio) as fake:
        if not fake.no_listen:
            game.config.port = fake.port
            game.connect(timeout=1)
            assert game.data("ping")
        deadline = time.monotonic() + 1
        while fake.frame == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        fake.hang_after = fake.commands
        time.sleep(0.06)
        frame = fake.frame
        time.sleep(0.06)
        assert fake.frame == frame


@pytest.mark.parametrize("never_world", [False, True])
def test_smoke(tmp_path, never_world):
    env = dict(os.environ, BOTW_FAKE_NEVER_WORLD=str(int(never_world)), BOTW_GAME_ROOT=str(tmp_path))
    summary = tmp_path / "result.json"
    shot = tmp_path / "smoke.png"
    run = subprocess.run(
        [sys.executable, "-m", "botw.smoke", "--fake", "--minutes", "0.05",
         "--json", str(summary), "--shot", str(shot)],
        text=True, capture_output=True, timeout=12, env=env,
    )
    result = json.loads(summary.read_text())
    assert not result["leftover_processes"]
    assert_gone(result["pid"])
    if never_world:
        assert run.returncode != 0
        assert run.stdout.splitlines()[-1].startswith("SMOKE FAIL:")
        assert result["time_to_world"] is None
    else:
        assert run.returncode == 0, run.stdout + run.stderr
        assert run.stdout.splitlines()[-1] == "SMOKE PASS"
        assert result["reads"] >= 3 and result["failed_reads"] == 0
        assert result["avg_fps"] == pytest.approx(120, abs=2)
        assert result["walk_distance"] == pytest.approx(8.46)
        assert result["screenshot_ok"] and shot.read_bytes().startswith(b"\x89PNG")


def test_smoke_interrupt(game, monkeypatch):
    monkeypatch.setattr(smoke, "sample", Mock(side_effect=KeyboardInterrupt))
    result = smoke.run_checks(game.config, SimpleNamespace(fake=True, minutes=1))
    assert "interrupted" in result["errors"]
    assert_gone(result["pid"])


def test_smoke_counts_a_failed_read(game):
    # Two settings, three presses and one successful pos, then fail on the first sample.
    game.config.extra_env["BOTW_FAKE_HANG_AFTER"] = "6"
    game.config.io_timeout = 0.15
    result = smoke.run_checks(game.config, SimpleNamespace(fake=True, minutes=1))
    assert result["reads"] == result["failed_reads"] == 1
    assert result["errors"]
    assert_gone(result["pid"])


def test_weston_timeout(tmp_path):
    config = GameConfig(root=tmp_path)
    display = Compositor(config)
    proc = Mock(pid=123, returncode=None)
    proc.poll.return_value = None

    def start(cmd, **options):
        assert cmd[:3] == ["weston", "--backend=headless", "--renderer=gl"]
        assert options["env"]["XDG_RUNTIME_DIR"] == str(config.runtime_dir)
        options["stdout"].write(b"test renderer error\n")
        return proc

    with patch("botw.game.subprocess.Popen", start), patch("botw.game._kill_group") as kill:
        with pytest.raises(GameTimeout, match="test renderer error"):
            display.start(timeout=0.01)
        kill.assert_called_once_with(proc)
    assert config.runtime_dir.stat().st_mode & 0o777 == 0o700


def test_weston_reuses_live_socket_and_replaces_stale_one(tmp_path):
    config = GameConfig(root=tmp_path, runtime_dir=tmp_path / "xdg")
    config.runtime_dir.mkdir(mode=0o700)
    path = config.runtime_dir / config.wayland_display
    lock = Path(f"{path}.lock")
    lock.touch()
    display = Compositor(config)

    with ExitStack() as stack:
        def listen():
            server = stack.enter_context(socket.socket(socket.AF_UNIX))
            server.bind(str(path))
            server.listen()
            return server

        try:
            original = listen()
        except PermissionError:
            # Sandboxes can forbid bind even for a local Unix socket.
            stack.enter_context(patch.object(Path, "is_socket", Path.exists))
            sockets = stack.enter_context(patch.object(socket, "socket"))
            endpoint = sockets.return_value.__enter__.return_value
            endpoint.bind.side_effect = lambda name: Path(name).touch()
            endpoint.connect.side_effect = [None, ConnectionRefusedError(), None]
            original = listen()

        def start(*args, **kwargs):
            assert not path.exists() and not lock.exists()
            listen()
            proc = Mock()
            proc.poll.return_value = None
            return proc

        with patch("subprocess.Popen", side_effect=start) as popen, patch("botw.game._kill_group"):
            display.start(timeout=1)
            display.stop()
            popen.assert_not_called()
            assert path.exists() and lock.exists()

            original.close()
            display.start(timeout=1)
            popen.assert_called_once()
            display.stop()

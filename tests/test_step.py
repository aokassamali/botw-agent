import os
import time
from unittest.mock import patch

import pytest

from botw.fake_game import FakeGame, fake_config
from botw.game import Game, GameError, GameGone, GameTimeout, group_alive


@pytest.fixture
def game(tmp_path):
    with Game(fake_config(tmp_path)) as game:
        yield game


def stopped_position(pos):
    """The only change after releasing the stick here is the ground movement bit."""
    flags = bytearray.fromhex(pos["flags"])
    assert flags[5] & 4
    flags[5] &= ~4
    return dict(pos, flags=flags.hex())


def test_exact_count_and_hold(game, tmp_path):
    assert game.step_status()["held"] is False
    running = game.state()["game_frame"]
    held = game.step(0)
    frame = held["game_frame"]
    assert frame >= running
    assert held == dict(frame=frame, game_frame=frame, frames=0, held=True, parked=True)
    game.stick("l", 0, 1)
    game.hold("x")
    assert game.step(20) == dict(frame=frame + 20, game_frame=frame + 20, frames=20, held=True, parked=True)
    before = game.read()
    assert before["game_frame"] == frame + 20
    assert before["pos"]["z"] > 0
    time.sleep(0.3)
    assert game.read() == before
    assert game.step_status() == dict(frame=frame + 20, game_frame=frame + 20, held=True)
    assert game.data("input")["x"]
    assert game.data("time")["hour"] == game.state()["hour"]
    assert game.screenshot(tmp_path / "held.png").is_file()
    assert game.step(0)["game_frame"] == frame + 20
    game.release()
    assert game.step(1)["game_frame"] == frame + 21
    assert not game.data("input")["x"]
    assert game.pos() == stopped_position(before["pos"])


def test_free_run(game):
    held = game.step(0)
    game.stick("l", 0, 1)
    assert game.free_run() == dict(frame=held["frame"], game_frame=held["game_frame"], held=False)
    assert game.step_status()["held"] is False
    deadline = time.monotonic() + 1
    while game.state()["game_frame"] == held["game_frame"]:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert game.pos()["z"] > 0


def test_in_process_hold_without_client(tmp_path):
    config = fake_config(tmp_path)
    fake = FakeGame(data_dir=config.data_dir, no_listen=config.control_stdio)
    # Start held even when this sandbox disallows a listener.
    held_frame = fake._command("step", "4")["game_frame"]
    with fake:
        time.sleep(0.08)
        assert fake.game_frame == held_frame
        if fake.no_listen:
            fake._command("step", "off")
        else:
            config.port = fake.port
            client = Game(config)
            try:
                client.connect(timeout=1)
                assert client.step_status() == dict(frame=held_frame, game_frame=held_frame, held=True)
                client.free_run()
            finally:
                client._disconnect()
        deadline = time.monotonic() + 1
        while fake.game_frame == held_frame:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert fake.game_frame > held_frame


@pytest.mark.parametrize("fixed_step", [20, 30])
def test_stick_distance_and_expiry(tmp_path, fixed_step):
    with Game(fake_config(tmp_path, step=fixed_step)) as game:
        game.step(0)
        game.stick("l", 0, 1)
        start = game.pos()["z"]
        game.step(30)
        middle = game.pos()["z"]
        game.step(15)
        game.step(15)
        end = game.pos()["z"]
        speed = 8.46 / (1.5 * fixed_step)
        assert middle - start == pytest.approx(30 * speed)
        assert end - middle == pytest.approx(middle - start)
        game.stick("l", 0, 1, 3)
        game.step(10)
        assert game.pos()["z"] - end == pytest.approx(3 * speed)
        assert game.data("input")["l.y"] == 0


def test_pipeline(game):
    frame = game.step(0)["game_frame"]
    game.stick("l", 0, 1)
    with patch.object(game, "_send", wraps=game._send) as send:
        stepped, pos, state = game.ask_many(["step 4", "pos", "state"], timeout=2)
        send.assert_called_once_with("step 4\npos\nstate", 2)
    assert stepped["game_frame"] == state["game_frame"] == frame + 4
    assert pos == game.pos()
    assert pos["z"] == pytest.approx(4 * 8.46 / 30)
    a, p, b, camera = game.ask_many(["step 1", "pos", "step 2", "camera"])
    assert a["game_frame"] == frame + 5 and b["game_frame"] == frame + 7
    assert p["z"] == pytest.approx(5 * 8.46 / 30)
    assert camera == game.camera()


@pytest.mark.parametrize("skip", [1, 2, 5])
def test_skipped_presents_and_input(tmp_path, skip):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_SKIP_PRESENT_EVERY": str(skip)})) as game:
        start = game.step(0)
        press = game.press("a", 4)
        stick = game.stick("l", 0, 1, 4)
        for command in (press, stick):
            assert command["frame"] == start["frame"]
            assert command["apply_frame"] == start["game_frame"] + 1
            assert command["frames"] == 4
        first, active, fourth, expired, status, state = game.ask_many([
            "step 1", "input", "step 3", "input", "step", "state",
        ])
        assert active["a"] and active["l.y"] == 1
        assert not expired["a"] and expired["l.y"] == 0
        assert first["game_frame"] == start["game_frame"] + 1
        assert fourth["game_frame"] == start["game_frame"] + 4
        assert fourth["held"] and fourth["parked"]
        for reply in (first, fourth, status, state, game.read()):
            assert reply["frame"] == reply["game_frame"] - reply["game_frame"] // skip
        assert status["game_frame"] == state["game_frame"] == fourth["game_frame"]
        pos = game.pos()
        assert pos["z"] == pytest.approx(4 * 8.46 / 30)
        game.step(8)
        assert game.pos() == stopped_position(pos)
        released = game.free_run()
        assert released["game_frame"] == start["game_frame"] + 12
        time.sleep(0.05)
        running = game.state()
        assert running["game_frame"] > released["game_frame"]
        assert running["frame"] == running["game_frame"] - running["game_frame"] // skip


def test_step_partitions_with_skipped_presents():
    def play(parts):
        fake = FakeGame(skip_present_every=3)
        fake._world_at = 0
        fake._command("step", "0")
        fake._command("stick", "l", "0", "1", "12")
        for n in parts:
            fake._command("step", str(n))
        return fake.game_frame, fake.frame, fake.z, fake.sticks

    assert play([12]) == play([1] * 12) == play([5, 7]) == (12, 8, 12 * 8.46 / 30, {})


def test_batch_drains_replies_on_error(game):
    with pytest.raises(GameError, match="step -1"):
        game.ask_many(["ping", "step -1", "step 2", "unknown", "state"])
    assert game.step_status()["held"] is True
    assert game.ask_many([]) == []
    for lines in (["step 1\nexit"], ["ping", " "], ["state\r"], "ping"):
        with pytest.raises(ValueError):
            game.ask_many(lines)
    assert game.data("ping") == {"pong": True}


def test_batch_with_split_and_coalesced_replies(game):
    chunks = [
        b'{"ok":true,"data":{"frame":5}}\n{"ok":true,"da',
        b'ta":{"x":7}}\n{"ok":true,"data":{"frame":6}}\n',
    ]
    with (
        patch.object(game, "_send"),
        patch("botw.game.select.select", return_value=([game._reader], [], [])),
        patch("botw.game.os.read", side_effect=chunks),
    ):
        assert game.ask_many(["state", "pos", "state"]) == [{"frame": 5}, {"x": 7}, {"frame": 6}]


def test_step_arguments_and_timeout(game):
    with patch.object(game, "_send", wraps=game._send) as send:
        for bad in (True, False, None, 1.0, "1", -1, 100001):
            with pytest.raises(ValueError):
                game.step(bad)
        send.assert_not_called()
        frame = game.step(0, timeout=3)["game_frame"]
        send.assert_called_once_with("step 0", 3)
        assert game.step(100000)["game_frame"] == frame + 100000
        send.assert_called_with("step 100000", game.config.io_timeout + 100000 * 0.25)
    for bad in ("-1", "+1", "1.5", "100001", "1 2", "off 1", "on"):
        with pytest.raises(GameError, match="Usage: step"):
            game.data(f"step {bad}")
    assert game.step_status() == dict(frame=frame + 100000, game_frame=frame + 100000, held=True)


def test_batch_timeout_disconnects(tmp_path):
    game = Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_HANG_AFTER": "1"}))
    try:
        game.start()
        game.connect(timeout=2)
        with pytest.raises(GameTimeout):
            game.ask_many(["ping", "state"], timeout=0.15)
        with pytest.raises(GameGone):
            game.state()
    finally:
        game.stop()


def test_stop_while_held(tmp_path):
    with Game(fake_config(tmp_path)) as game:
        proc = game.proc
        assert game.step(3)["held"]
        game.stop()
    assert proc.returncode == 0
    assert not group_alive(proc.pid)
    with pytest.raises(ProcessLookupError):
        os.kill(proc.pid, 0)


def test_unpatched(tmp_path):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_NO_STEP": "1"})) as game:
        for command in (game.step_status, lambda: game.step(0), game.free_run):
            with pytest.raises(GameError, match="Unknown command: step"):
                command()

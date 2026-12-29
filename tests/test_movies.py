"""Real-time playback with a shared, manually advanced clock and the fake control server."""

import socket
import threading
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from test_player_llm import PairSocket

from botw.fake_game import FakeGame, fake_config
from botw.game import Game
from botw.players.actions import Controls
from botw.players.host import Session
from botw.record import Recorder, load_run
from botw.skills import run
from botw.skills.scripted import Dialogue, Wait


class Clock:
    now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= 0.05
        self.now = round(self.now + seconds, 9)


@contextmanager
def movie_game(root, seconds, *, step=20, **options):
    # Use the normal wire protocol, but keep both ends in this process so
    # a sleep can advance the video clock without advancing any game frames.
    clock = Clock()
    game = Game(fake_config(root, step=step))
    game.config.data_dir.mkdir(parents=True, exist_ok=True)
    fake = FakeGame(data_dir=game.config.data_dir, save_dir=root / "save", warp="plateau", step=step,
                    load_time=0, shot_delay=0, dialogue_after_frames=1,
                    movie_clock=clock, movie_seconds=seconds, **options)
    fake._command("step", "0")
    server, client = (PairSocket(s.detach()) for s in socket.socketpair())
    with server, client:
        game._socket = game._reader = client
        thread = threading.Thread(target=fake._serve_client, args=(server, server.sendall), daemon=True)
        thread.start()
        try:
            game.press("a", 1)
            game.release()
            yield game, clock
        finally:
            fake.stop()
            thread.join(timeout=1)


def test_fake_movie_uses_real_holds_not_step_count(tmp_path):
    with movie_game(tmp_path, 45, movie_skippable=True) as (game, clock):
        game.step(1)
        game.step(10000)
        assert game.state()["movie"]
        game.press("minus", 3)
        game.step(3)
        clock.now += 0.4
        assert game.state()["movie"]
        for button, duration in (("plus", 1), ("x", 0.4), ("minus", 0.15), ("minus", 0.19)):
            game.hold(button)
            game.step(2)
            clock.now += duration
            game.release(button)
            assert game.state()["movie"]
        game.hold("minus")
        game.step(2)
        clock.now += 0.3
        assert not game.state()["movie"]


@pytest.mark.parametrize("skip,skippable,holds,elapsed", [
    (False, True, 0, 3), (True, True, 1, 0.5), (True, False, 3, 3),
])
def test_text_movie_text_under_one_event(tmp_path, skip, skippable, holds, elapsed):
    with movie_game(tmp_path, 3, movie_skippable=skippable, movie_text_taps=2) as (game, clock), \
            Recorder(tmp_path, {}) as log:
        game.step(1)
        result = run(game, Dialogue(skip), budget_frames=1200, movie_clock=clock, recorder=log)
        assert result.success and not game.state()["event"]
        assert result.info == dict(events=["Demo004_0"], scene_seconds=48 / 20 + elapsed,
                                   scene_still_running=False, movie=False, movie_real_seconds=elapsed,
                                   movie_skipped=bool(skip and skippable))
        assert result.active_frames == 48 and result.frames == result.interaction_frames
        assert result.game_seconds(20) == result.info["scene_seconds"]
        assert clock.now == elapsed
    recording = load_run(log.run_dir)
    assert recording["summary"]["seconds"] == pytest.approx(48 / 20 + elapsed)
    assert recording["summary"]["time_split"]["interact"] == pytest.approx(1)
    rows = recording["steps"]
    assert sum(r["frames"] for r in rows) == result.frames
    assert all("press plus 3" not in r["action"] for r in rows)
    movie = [r for r in rows if "movie_real_seconds" in r]
    assert [r["movie_real_seconds"] for r in movie if "hold minus" in r["action"]] == pytest.approx([0.5] * holds)
    assert all("press a 3" not in r["action"] for r in movie)
    assert [r for r in rows if "press a 3" in r["action"]] == rows[:2] + rows[-2:]


def test_tower_dialogue_charges_film_against_sixty_seconds(tmp_path):
    with movie_game(tmp_path, 15, movie_text_taps=80) as (game, clock):
        game.step(1)
        first = run(game, Dialogue(), budget_frames=1200, movie_clock=clock)
        assert not first.success and first.reason == "still running"
        assert first.info["scene_seconds"] == 60 and first.info["movie_real_seconds"] == 12
        assert first.info["movie"] and first.info["scene_still_running"]
        second = run(game, Dialogue(), budget_frames=1200, movie_clock=clock)
        assert second.success and second.info["scene_seconds"] == 51
        assert second.info["movie_real_seconds"] == 3 and not second.info["movie"]


@pytest.mark.parametrize("on_entry", [False, True])
def test_missing_world_during_movie_does_not_reset_the_timer(tmp_path, on_entry):
    with movie_game(tmp_path, 25, miss_once="movie_state") as (game, clock):
        start = game.step(1)["game_frame"]
        if on_entry:
            assert game.state()["movie"]
        with patch.object(game, "step_status", wraps=game.step_status) as status:
            result = run(game, Dialogue(), budget_frames=1200, movie_clock=clock)
        assert status.call_count == 1
        assert result.reason == "still running" and not result.success
        assert result.info["scene_still_running"] and result.info["movie"]
        assert result.info["movie_real_seconds"] == result.info["scene_seconds"] == clock.now == 20
        assert result.frames == game.state()["game_frame"] - start
        assert result.info["events"] == ["Demo004_0"]
        end = run(game, Dialogue(), budget_frames=1200, movie_clock=clock)
        assert end.success and end.info["movie_real_seconds"] == 5


def test_unskippable_movie_has_three_holds_and_a_finite_watch_limit(tmp_path):
    with movie_game(tmp_path, 120) as (game, clock):
        game.step(1)
        with patch.object(game, "hold", wraps=game.hold) as hold:
            result = run(game, Dialogue(skip=True), budget_frames=1200, movie_clock=clock)
        assert [call.args for call in hold.call_args_list] == [("minus",)] * 3
        assert result.reason == "still running" and result.info["movie"]
        assert not result.info["movie_skipped"] and result.info["movie_real_seconds"] == 20


def test_unnamed_video_then_named_message_and_zero_budget(tmp_path):
    with movie_game(tmp_path, 0.5, movie_text_taps=1) as (game, clock):
        game.step(1)
        game.press("a", 3)
        game.step(12)
        state = game.state
        unnamed = dict(state(), event="")
        assert unnamed["movie"]
        with patch.object(game, "state", return_value=unnamed):
            cut = run(game, Dialogue(skip=True), budget_frames=0, movie_clock=clock)
        assert cut.reason == "still running" and not cut.success
        assert cut.info == dict(events=["movie"], scene_seconds=0, scene_still_running=True,
                                movie_skipped=False, movie=True, movie_real_seconds=0)
        with patch.object(game, "state", side_effect=lambda: dict(state(), event="") if clock.now < 0.5 else state()):
            result = run(game, Dialogue(), budget_frames=100, movie_clock=clock)
        assert result.success and result.info["events"] == ["movie", "Demo004_0"]
        assert result.info["scene_seconds"] == 0.5 + 12 / game.config.step


@pytest.mark.parametrize("skill", [Wait(30), Controls(buttons=[], hold_frames=1, frames=30)])
def test_movie_does_not_use_an_ordinary_action_frame_budget(tmp_path, skill):
    with movie_game(tmp_path, 2, step=30, movie_skippable=True) as (game, clock):
        result = run(game, skill, budget_frames=30, movie_clock=clock)
        assert result.success and result.active_frames == 30
        assert not result.info["movie"] and not result.info["movie_skipped"]
        assert result.movie_real_seconds == 2 and result.game_seconds(30) == 3
        assert result.frames == result.active_frames + result.movie_frames


def test_automatic_movie_stops_at_twenty_then_host_dialogue_skips(tmp_path):
    with movie_game(tmp_path, 90, movie_skippable=True) as (game, clock):
        session = Session(game, tmp_path, {"step": 20}, movie_clock=clock)
        session.start()
        try:
            first = session.act("wait", {"frames": 100})
            assert not first["success"] and first["reason"] == "scene still running"
            assert first["info"]["movie"] and first["info"]["scene_still_running"]
            assert not first["info"]["movie_skipped"] and first["info"]["movie_real_seconds"] == 20
            assert session.seconds == first["game_seconds"] == 20 + 16 / 20
            assert len(session.observe()["dialogue_shots"]) == 6
            watch = session.act("dialogue", {}, seconds=3.5)
            assert watch["reason"] == "still running" and watch["game_seconds"] == 3.5
            skip = session.act("dialogue", {"skip": True})
            assert skip["success"] and skip["info"]["movie_skipped"] and skip["game_seconds"] == 0.5
            assert session.observe()["game_seconds"] == pytest.approx(24.8)
        finally:
            summary = session.close("done")
    assert summary["game_seconds"] == pytest.approx(24.8)
    data = load_run(session.folder)
    assert data["summary"]["seconds"] == pytest.approx(24.8)
    assert data["summary"]["time_split"]["interact"] == pytest.approx(24 / 24.8)

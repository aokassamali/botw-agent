import json
import math
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from botw import saves, smoke
from botw.fake_game import FakeGame, fake_config
from botw.game import Game, GameError, GameTimeout, group_alive
from botw.saves import (SavePool, advance_event, autosave, continue_after_death, new_game, play_opening,
                        reload, save_now, wait_ready)


@contextmanager
def running(game):
    try:
        yield game
    finally:
        game.stop()
        assert not group_alive(game.pid)


def cave(tmp_path, **env):
    """Start on the first frame of the opening movie for tests that expect it in progress."""
    game = new_game(fake_config(tmp_path, extra_env=env))
    game.step(60)
    return game


def xyz(game):
    pos = game.pos()
    return tuple(pos[k] for k in "xyz")


def test_new_game_ignores_base_and_all_scene_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("SAVAGEWIND_TEST_TIME", "12")
    config = fake_config(tmp_path, base_save_dir=tmp_path / "does-not-exist", warp="plateau",
                         weather=0, time=9.5, extra_env={"SAVAGEWIND_TEST_WARP": "stable",
                                                       "BOTW_FAKE_FPS": "1"})
    with running(new_game(config)) as game:
        assert config.warp == "plateau" and config.base_save_dir.name == "does-not-exist"
        assert config.extra_env["SAVAGEWIND_TEST_WARP"] == "stable"
        assert game.config.base_save_dir is None
        env = game.config.environment(game.save_dir)
        for switch in ("WARP", "TIME", "WEATHER"):
            assert f"SAVAGEWIND_TEST_{switch}" not in env
        game.step(59)
        assert not game.state()["event"] and not game.nearby(50)["actors"]
        game.step(1)
        assert game.state()["movie"] is True
        assert game.state()["event"] == "Demo102_0"
        assert not game.nearby(50)["actors"]
        assert not game.state()["game_menu"]
        assert advance_event(game) == ["Demo102_0"]
        assert xyz(game) == saves.START
        assert game.state()["event"] == "" and not game.state()["movie"]
        assert (game.save_dir / "save_0/0/game_data.sav").is_file()


def test_empty_base_starts_automatically(tmp_path):
    base = tmp_path / "empty"
    base.mkdir()
    game = Game(fake_config(tmp_path, base_save_dir=base, extra_env={"BOTW_FAKE_LOAD_TIME": "0"}))
    with running(game):
        game.start()
        game.connect(timeout=2)
        assert xyz(game) == saves.START  # no title-screen A press
        assert not list(base.iterdir())


def test_cave_start_waits_for_late_opening_and_pedestal(tmp_path):
    with running(new_game(fake_config(tmp_path))) as game:
        start = game.step(0)["game_frame"]
        assert xyz(game) == saves.START and not game.state()["event"]
        assert game.nearby(50)["actors"] == []

        def log(message):
            if message.startswith("Cave start completed"):
                assert game.state()["game_frame"] > start + 60
                assert not game.state()["event"]
                assert "Obj_DRStoneStand" in {a["name"] for a in game.nearby(50)["actors"]}

        play_opening(game, log=log)
        assert xyz(game)[1] > 249


def test_idle_cave_start_requires_pedestal_after_full_wait(tmp_path):
    with running(cave(tmp_path)) as game:
        advance_event(game)
        start = game.step_status()["game_frame"]
        with patch.object(game, "nearby", return_value={"actors": []}), pytest.raises(
                GameError, match="Cave start failed.*Missing Obj_DRStoneStand"):
            play_opening(game)
        assert game.step_status()["game_frame"] == start + 600


@pytest.mark.parametrize("miss_once", ["", "stand,terminal,wall,save"])
def test_opening_and_save_with_skipped_presents(tmp_path, miss_once):
    with running(cave(tmp_path, BOTW_FAKE_SKIP_PRESENT_EVERY="2", BOTW_FAKE_MISS_ONCE=miss_once)) as game:
        messages = []
        game.step(0)
        with patch("time.sleep", side_effect=AssertionError), patch.object(game, "nearby", wraps=game.nearby) as nearby:
            play_opening(game, log=messages.append)
            assert nearby.call_count >= 5
            state = game.state()
            assert state["event"] == "" and not state["game_menu"]
            x, y, z = xyz(game)
            assert y > 249 and 2 <= math.dist((x, z), saves.OUTSIDE) <= 15
            assert game.step_status()["held"]
            assert not game.data("input")["l.held"]
            assert len([s for s in messages if "game frames" in s]) == 7
            if miss_once:
                assert sum("attempt 2" in s for s in messages) == 3
            with patch.object(game, "press", wraps=game.press) as press:
                slot = save_now(game, timeout_frames=120, method="menu")
            sequence = [call.args[0] for call in press.call_args_list]
            assert sequence == ["plus", "r", "r", "a", "a", "b", "b"] * (2 if miss_once else 1)
        assert slot == game.save_dir / "save_0/2"
        for i in (0, 1, 2):
            assert (slot.parent / str(i) / "game_data.sav").is_file()
        assert json.loads((slot / "game_data.sav").read_text())["position"] == [x, y, z]
        assert not game.state()["game_menu"] and game.step_status()["held"]


@pytest.mark.parametrize("broken, stage, observation", [
    ("start", "Cave start", "Expected"),
    ("stand", "Pedestal", "Obj_DRStone_A_01"),
    ("first_door", "Pedestal", "Obj_StartPointShutter"),
    ("slate", "Pedestal", "Item_Conductor"),
    ("terminal", "Terminal", "Demo701_0"),
    ("second_door", "Terminal", "Obj_StartPointShutter_B"),
    ("stairs", "Stairs", "Expected"),
    ("wall", "Wall", "three attempts"),
    ("exit", "Exit events", "SDemo_D-6"),
    ("movement", "Free movement", "two-unit walk"),
])
def test_opening_identifies_broken_stage(tmp_path, broken, stage, observation):
    with running(cave(tmp_path, BOTW_FAKE_BREAK_STAGE=broken)) as game:
        with pytest.raises(GameError, match=f"{stage} failed.*{observation}"):
            play_opening(game)
        assert game.step_status()["held"]
        assert not game.data("input")["l.held"]


@pytest.mark.parametrize("missing", ["first_event", "second_event"])
def test_either_exit_event_is_enough_outside(tmp_path, missing):
    with running(cave(tmp_path, BOTW_FAKE_BREAK_STAGE=missing)) as game:
        seen = []

        def record(game):
            events = advance_event(game)
            seen.extend(events)
            return events

        with patch.object(saves, "advance_event", record):
            play_opening(game)
        assert [e for e in seen if e in saves.EXIT_EVENTS] == [
            "Demo318_0" if missing == "first_event" else "SDemo_D-6"
        ]
        x, y, z = xyz(game)
        assert math.dist((x, z), saves.OUTSIDE) <= 15 and y > 249
        assert not game.state()["event"]


def test_misplaced_actor_fails_before_interaction(tmp_path):
    with running(cave(tmp_path)) as game:
        with patch.object(game, "nearby", return_value={
            "actors": [dict(name="Obj_DRStoneStand", x=0, y=0, z=0)]
        }), pytest.raises(GameError, match="Cave start failed.*Obj_DRStoneStand.*saw"):
            play_opening(game)


def test_event_budget_and_quiet_interval():
    game = Mock()
    frame = 0

    def tick(n):
        nonlocal frame
        frame += n
        return dict(held=True, parked=True, frames=n, game_frame=frame)

    game.step.side_effect = tick
    game.state.side_effect = lambda: dict(event="Dialogue" if frame < 12 or 35 <= frame < 47 else "",
                                          movie=False)
    assert advance_event(game) == ["Dialogue"]
    assert frame == 77
    assert game.press.call_count == 2
    game.state.side_effect = lambda: dict(event="Stuck", movie=False)
    with pytest.raises(GameTimeout, match="Stuck"):
        advance_event(game, timeout_frames=101)
    assert frame == 178


def test_fake_requires_facing_dialogue_presses_and_stick_plus_x(tmp_path):
    fake = FakeGame(save_dir=tmp_path, load_time=0)
    fake._command("step", "120")
    fake.x, fake.z = -1125.5, 1904.0

    def press(key):
        fake._command("press", key, "3")
        fake._command("step", "12")

    press("a")
    assert not fake.story.event  # facing away
    fake._command("stick", "l", "-0.5", "-0.8", "1")
    fake._command("step", "1")
    press("a")
    fake._command("step", "1000")
    assert fake.story.event == "Obj_DRStone_A_01"
    for _ in range(6):
        press("a")
    assert not fake.story.event

    fake.story.phase = "stairs"
    fake.x, fake.y, fake.z = saves.WALL
    press("x")
    fake._command("stick", "l", "0", "-1")
    fake._command("step", "40")
    assert fake.y == saves.WALL[1]
    press("x")
    assert fake.y > saves.WALL[1]


def test_cancel_does_not_write_and_wait_ready_times_out_in_menu(tmp_path):
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        assert game.step_status()["held"]
        before = saves._slots(game)
        assert saves._system_save_row(game)
        for button in ("a", "a"):
            game.press(button)
            game.step(240)
        assert game.state()["game_menu"]
        with pytest.raises(GameTimeout, match="game_menu=True"):
            wait_ready(game, frames=40)
        game.press("b")
        game.step(240)
        assert not game.state()["game_menu"] and saves._slots(game) == before


def test_wait_ready_restarts_quiet_interval_on_each_busy_frame():
    game = Mock()
    game.step.return_value = dict(held=True, parked=True, frames=0)
    game.state.return_value = dict(event="Load", movie=False, game_menu=False)
    frames = iter(range(1, 101))

    def tick(lines):
        assert lines == ["step 1", "state"]
        n = next(frames)
        return (dict(held=True, parked=True, frames=1),
                dict(event="?" if n == 14 else "", movie=n == 38, game_menu=n == 67))

    game.ask_many.side_effect = tick
    waited = wait_ready(game, frames=97)
    assert waited.events == ("Load", "?") and waited.frames == 97
    game.press.assert_not_called()


def test_wait_ready_does_not_count_quiet_frames_while_loading():
    game = Mock()
    game.step.return_value = dict(held=True, parked=True, frames=0)
    quiet = dict(event="", movie=False, game_menu=False)
    game.state.return_value = quiet
    game.ask_many.side_effect = [(dict(held=True, parked=True, frames=1), dict(quiet, loading=n == 100))
                                 for n in range(1, 221)]
    assert wait_ready(game, initial_quiet=120).frames == 220


def test_save_waits_through_event_and_quiet_frames(tmp_path):
    with running(cave(tmp_path, BOTW_FAKE_FPS="1")) as game:
        game.step(0)
        assert game.state()["event"] == "Demo102_0"
        info = {}
        with patch("time.sleep", side_effect=AssertionError), patch.object(game, "press") as press:
            slot = save_now(game, method="request", details=info)
        press.assert_not_called()
        assert slot.name == "1" and info["method"] == "request"
        assert info["frames"] >= 42 + 30 + 40
        assert not game.state()["event"] and game.step_status()["held"]


def test_load_event_blocks_input_and_stuck_event_never_sends_save(tmp_path):
    pool = SavePool(tmp_path / "pool")
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        entry = pool.add(game, "cave")
    config = fake_config(tmp_path, base_save_dir=entry.save_dir,
                         extra_env={"BOTW_FAKE_LOAD_TIME": "0", "BOTW_FAKE_BREAK_STAGE": "ready"})
    with running(Game(config)) as game:
        game.start()
        game.connect(timeout=2)
        game.press("a")
        game.step(0)
        game.press("plus")
        game.step(10)
        assert game.state()["event"] == "Demo025_0" and not game.state()["game_menu"]
        with patch.object(game, "press") as press, pytest.raises(GameTimeout, match="3000.*Demo025_0"):
            save_now(game)
        press.assert_not_called()
        assert game.state()["save_requests"] == 0
    # The ordinary Game launch path also waits for input and cleans up on timeout.
    game = Game(config)
    with pytest.raises(GameTimeout, match="3000.*Demo025_0"):
        game.launch(timeout=2, connect_timeout=2)
    assert not game.alive() and not group_alive(game.pid)


def test_continue_from_save_returns_ready_for_the_first_input(tmp_path):
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        entry = SavePool(tmp_path / "pool").add(game, "cave")
    with Game(fake_config(tmp_path, base_save_dir=entry.save_dir)) as game:
        assert game.load_wait.events == ("Demo025_0",)
        assert not game.state()["event"] and not game.step_status()["held"]
        game.step(0)
        game.press("plus")
        game.step(240)
        assert game.state()["game_menu"]


def test_restore_waits_for_late_load_event(tmp_path):
    pool = SavePool(tmp_path / "pool")
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        pool.add(game, "late")
    config = fake_config(tmp_path, extra_env={"BOTW_FAKE_LOAD_EVENT_DELAY": "45"})
    with running(pool.start("late", config)) as game:
        assert game.load_wait.events == ("Demo025_0",)
        # The fake reports the event on frames 45 through 244, then needs 30 quiet frames.
        assert game.load_wait.frames == 274
        assert wait_ready(game).frames == 30


def test_restore_waits_120_quiet_frames_if_no_event_starts(tmp_path):
    with Game(fake_config(tmp_path)) as game:
        waited = wait_ready(game, initial_quiet=120)
        assert waited.events == () and waited.frames == 120


def test_request_is_queued_per_command_and_writes_later(tmp_path):
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        before = game.state()
        assert not game.ask("save now")["ok"]
        first, second, queued = game.ask_many(["save", "save", "state"])
        assert first == second == {"available": True}
        assert queued["save_requests"] == before["save_requests"] == 0
        assert queued["save_writes"] == before["save_writes"]
        assert queued["game_frame"] == before["game_frame"]
        game.step(1)
        state = game.state()
        assert state["save_requests"] == 2 and state["save_writes"] == before["save_writes"]
        game.step(30)
        state = game.state()
        assert state["save_requests"] == 2 and state["save_writes"] > before["save_writes"]
        assert (game.save_dir / "save_0/1/game_data.sav").is_file()
        game.free_run()
        assert game.data("save")["available"]
        game.step(30)
        assert game.state()["save_requests"] == 3


def test_direct_request_retries_then_succeeds_without_menu(tmp_path):
    with running(cave(tmp_path, BOTW_FAKE_MISS_ONCE="save")) as game:
        wait_ready(game)
        info = {}
        with patch.object(game, "press", side_effect=AssertionError):
            slot = save_now(game, method="request", details=info)
        assert slot.name == "1"
        assert info == {"method": "request", "frames": 30 + 600 + 70}
        assert game.state()["save_requests"] == 2


def test_autosave_flag_and_temporary_save_request(tmp_path):
    with running(Game(fake_config(tmp_path))) as game:
        game.start()
        game.connect(timeout=2)
        assert game.data("autosave off") == {"found": False}
        game.enter_world(timeout=2)
        assert game.data("autosave") == {"found": True, "enabled": True}
        assert not game.ask("autosave yes")["ok"] and not game.ask("autosave on off")["ok"]
        assert autosave(game, False) is False
        game.step(0)
        assert game.data("save")["available"]
        game.step(100)
        assert game.state()["save_requests"] == 1 and not saves._slots(game)
        assert save_now(game, method="request").name == "0"
        assert game.state()["save_requests"] == 2 and autosave(game) is False
        assert save_now(game, method="menu").name == "2"
        assert autosave(game) is False
        assert autosave(game, True) and autosave(game)


def test_autosave_restored_even_on_failure_or_menu_fallback(tmp_path):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_IGNORE_SAVE_REQUEST": "1"})) as game:
        game.step(0)
        autosave(game, False)
        with pytest.raises(GameError, match="two requests"):
            save_now(game, method="request", timeout_frames=80)
        assert autosave(game) is False
        assert save_now(game, timeout_frames=80).name == "2"
        assert autosave(game) is False
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_NO_AUTOSAVE_COMMAND": "1"})) as game:
        assert autosave(game) is None
        assert save_now(game, method="request").name == "0"


@pytest.mark.parametrize("miss", [False, True])
def test_menu_reload_retries_and_returns_ready(tmp_path, miss):
    config = fake_config(tmp_path, extra_env={"BOTW_FAKE_MISS_ONCE": "reload" if miss else ""})
    with Game(config) as game:
        game.step(0)
        game.stick("l", 0, 1, 5)
        game.step(5)
        save_now(game)
        saved = xyz(game)
        game.hold("a")
        game.stick("l", 0, 1)
        game.step(10)
        assert xyz(game) != saved
        with patch("time.sleep", side_effect=AssertionError), patch.object(game, "_send", wraps=game._send) as send:
            reload(game)
        commands = [c.args[0] for c in send.call_args_list]
        assert commands.count("press plus 4") == 1 + miss
        assert ("press b 4" in commands) == miss
        inputs = [c for c in commands if c.startswith(("press ", "stick "))]
        expected = (["press plus 4", "press r 4", "press r 4"] + ["stick l 0 1 4"] * 6 +
                    ["stick l 0 -1 4", "press a 4", "press a 4", "stick l 0 1 4", "press a 4"])
        assert inputs[-len(expected):] == expected
        assert commands.count("step 60") >= 8
        assert xyz(game) == saved and game.step_status()["held"]
        assert not game.state()["event"] and not game.state()["game_menu"]
        assert not game.data("input")["a"] and not game.data("input")["l.held"]
        game.stick("l", 0, 1, 4)
        game.step(4)
        assert xyz(game) != saved


@pytest.mark.parametrize("mistake", ["dpad", "cancel"])
def test_load_menu_requires_stick_and_confirmation(tmp_path, mistake):
    with Game(fake_config(tmp_path)) as game:
        game.step(0)
        save_now(game)
        game.stick("l", 0, 1, 8)
        game.step(8)
        before = xyz(game)
        assert saves._system_save_row(game)
        if mistake == "dpad":
            saves._menu_press(game, "down")
        else:
            saves._menu_push(game, -1)
        for key in (("a", "a", "up", "a") if mistake == "dpad" else ("a", "a", "a")):
            saves._menu_press(game, key)
        game.step(1800)
        assert game.state()["game_menu"] and xyz(game) == before
        saves._close_menu(game)


def test_silent_reload_failure_closes_menu_and_raises(tmp_path):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_BREAK_STAGE": "reload"})) as game:
        game.step(0)
        with patch.object(game, "press", wraps=game.press) as press, pytest.raises(GameError, match="two attempts"):
            reload(game)
        assert [c.args[0] for c in press.call_args_list].count("plus") == 2
        assert game.step_status()["held"] and not game.state()["game_menu"]


def test_reload_can_be_verified_by_position_without_a_visible_event(tmp_path):
    with Game(fake_config(tmp_path)) as game:
        game.step(0)
        start = xyz(game)
        game.stick("l", 0, 1, 8)
        game.step(8)
        original = game.state
        with patch.object(game, "state", side_effect=lambda: dict(original(), event="")):
            reload(game)
        assert xyz(game) == start and not game.state()["event"]


def test_continue_only_from_game_over_and_after_animation(tmp_path):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_DIE_AFTER_FRAMES": "8"})) as game:
        game.step(0)
        with pytest.raises(GameError, match="Demo006_0"):
            continue_after_death(game)
        start = xyz(game)
        for _ in range(3):
            game.stick("l", 0, 1)
            game.hold("a")
            game.step(8)
            assert game.state()["event"] == "Demo006_0" and game.state()["life"] == 0
            first = game.step_status()["game_frame"]
            with patch("time.sleep", side_effect=AssertionError), patch.object(game, "press", wraps=game.press) as press:
                continue_after_death(game)
            assert press.call_count >= 33 and all(c.args == ("a", 4) for c in press.call_args_list)
            assert 3000 <= game.step_status()["game_frame"] - first < 3600
            assert game.state()["life"] == 12 and not game.state()["event"] and xyz(game) == start
            assert game.step_status()["held"] and not game.data("input")["a"]


def test_continue_keeps_tapping_if_game_over_outlasts_the_event(tmp_path):
    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_DIE_AFTER_FRAMES": "4"})) as game:
        game.step(4)
        original = game.state
        first = original()["game_frame"]

        def state():
            current = original()
            if current["event"] == "Demo006_0" and current["game_frame"] > first:
                current.update(event="", game_menu=True)
            return current

        with patch.object(game, "state", state):
            continue_after_death(game)
        assert game.state()["life"] == 12 and not game.state()["event"]


@pytest.mark.parametrize("missing", ["counter", "file"])
def test_request_requires_both_write_counter_and_slot_change(tmp_path, missing):
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        before = game.state()
        slots = saves._slots(game)
        real_state = game.state
        real_slots = saves._slots

        def state():
            current = real_state()
            if missing == "counter":
                current["save_writes"] = before["save_writes"]
            return current

        with (patch.object(game, "state", state),
              patch.object(saves, "_slots", lambda g: slots if missing == "file" else real_slots(g)),
              pytest.raises(GameError, match="two requests.*save_requests=2")):
            save_now(game, method="request", timeout_frames=90)
        assert game.state()["game_frame"] == before["game_frame"] + 30 + 2 * 90
        assert game.state()["save_writes"] > before["save_writes"]
        assert saves._slots(game) != slots
        assert not game.state()["game_menu"]


@pytest.mark.parametrize("switch, requests, reason", [
    ("BOTW_FAKE_NO_SAVE_COMMAND", 0, "Unknown command"),
    ("BOTW_FAKE_NO_SAVE_SITES", 0, "sites unavailable"),
    ("BOTW_FAKE_IGNORE_SAVE_REQUEST", 2, "two requests"),
])
def test_auto_falls_back_and_overwrites_manual_slot(tmp_path, switch, requests, reason):
    with running(cave(tmp_path, **{switch: "1"})) as game:
        info = {}
        with patch("time.sleep", side_effect=AssertionError):
            slot = save_now(game, timeout_frames=90, details=info)
        assert slot.name == "2"
        assert info["method"] == "menu" and reason in info["fallback"]
        assert info["frames"] >= 7 * 240 + 90 * requests
        assert game.state()["save_requests"] == requests
        first = saves._slots(game)
        game.stick("l", 0, 1, 4)
        game.step(5)
        assert save_now(game, method="menu") == slot
        second = saves._slots(game)
        assert first.keys() == second.keys() and first[slot] != second[slot]
        assert json.loads((slot / "game_data.sav").read_text())["position"] == list(xyz(game))
        assert not game.state()["game_menu"]


def test_auto_falls_back_with_pre_0005_state(tmp_path):
    with running(cave(tmp_path)) as game:
        old_state = game.state

        def state():
            return {k: v for k, v in old_state().items() if k not in ("save_requests", "save_writes")}

        with patch.object(game, "state", state):
            with pytest.raises(GameError, match="patch 0005"):
                save_now(game, method="request")
            assert save_now(game).name == "2"
        assert game.state()["save_requests"] == 0


@pytest.mark.parametrize("delay, written", [(60, False), (150, False), (240, True)])
def test_menu_drops_early_presses(tmp_path, delay, written):
    with running(cave(tmp_path)) as game:
        wait_ready(game)
        before = saves._slots(game)
        assert saves._system_save_row(game)
        game.press("a", 4)
        game.step(delay)
        saves._menu_push(game, 1)
        saves._menu_press(game, "a")
        assert (saves._slots(game) != before) is written
        saves._close_menu(game)
        assert not game.state()["game_menu"]


def test_close_menu_allows_eight_attempts():
    game = Mock()
    game.state.side_effect = lambda: dict(event="", movie=False, game_menu=game.press.call_count < 8)
    game.step.return_value = dict(held=True, parked=True, frames=240, game_frame=240)
    saves._close_menu(game)
    assert game.press.call_count == game.step.call_count == 8
    assert all(c.args == ("b", 4) for c in game.press.call_args_list)
    assert all(c.args == (240,) for c in game.step.call_args_list)


def test_save_invalid_method_no_input():
    game = Mock()
    with pytest.raises(ValueError, match="method"):
        save_now(game, method="other")
    game.step.assert_not_called()


def test_save_and_restore_from_practice_scene(tmp_path):
    config = fake_config(tmp_path, warp="plateau")
    pool = SavePool(tmp_path / "pool")
    with running(Game(config).launch()) as game:
        game.step(0)
        game.stick("l", 0, 1, 12)
        game.step(15)
        saved = xyz(game)
        assert save_now(game).name == "0"
        pool.add(game, "practice")
    with running(pool.start("practice", config)) as game:
        assert xyz(game) == saved
        assert game.load_wait.events == ("Demo025_0",)
        assert 30 < game.load_wait.frames <= 230
        assert not game.state()["event"]
        game.step(0)
        assert game.nearby(150)["actors"]
        assert save_now(game).name == "1"


@pytest.mark.parametrize("failure", ["menu", "save"])
def test_save_failure_retries_once_and_closes(tmp_path, failure):
    with running(cave(tmp_path, BOTW_FAKE_BREAK_STAGE=failure)) as game:
        game.step(0)
        advance_event(game)
        before = saves._slots(game)
        with patch.object(game, "press", wraps=game.press) as press:
            with pytest.raises(GameError, match="Save failed after two attempts"):
                save_now(game, timeout_frames=90, method="menu")
        assert sum(call.args[0] == "plus" for call in press.call_args_list) == (8 if failure == "menu" else 2)
        assert not game.state()["game_menu"]
        assert saves._slots(game) == before


def test_save_waits_for_partial_write_and_detects_slot_reuse(tmp_path):
    with running(cave(tmp_path)) as game:
        game.step(0)
        advance_event(game)
        real_step = game.step
        partial = []

        def step(n):
            result = real_step(n)
            path = game.save_dir / "save_0/1/game_data.sav"
            if path.exists() and path.read_text() == "{":
                partial.append(result["game_frame"])
            return result

        with patch.object(game, "step", step):
            slot = save_now(game)
        assert partial and game.state()["game_frame"] - max(partial) >= 40
        assert json.loads((slot / "game_data.sav").read_text())["fake_sequence"] == 2
        for i in (3, 4, 5, 0, 1):
            slot = save_now(game)
            assert slot.name == str(i)
        assert json.loads((slot / "game_data.sav").read_text())["fake_sequence"] == 7


def test_pool_copy_metadata_replace_restore_and_remove(tmp_path):
    pool = SavePool(tmp_path / "pool")
    assert pool.names() == []
    config = fake_config(tmp_path, warp="stable", weather=0, time=7)
    with running(new_game(config)) as game:
        game.step(60)
        advance_event(game)
        saved = save_now(game)
        marker = Path("save_0/tracker/test-marker")
        (game.save_dir / marker).write_text("original")
        first = pool.add(game, "z-1.2_3", rune="example")
        assert first == pool.entry(first.name)
        assert first.save_dir == pool.root / first.name / "save"
        metadata = json.loads((first.path / "meta.json").read_text())
        assert metadata["name"] == first.name and metadata["rune"] == "example"
        assert datetime.fromisoformat(metadata["created"]).tzinfo is not None
        assert metadata["hour"] == game.state()["hour"]
        assert metadata["position"] == dict(zip("xyz", xyz(game)))
        assert (first.save_dir / saved.relative_to(game.save_dir) / "caption.sav").is_file()
        assert (first.save_dir / "save_0/option.sav").is_file()
        (game.save_dir / marker).write_text("changed")
        assert (first.save_dir / marker).read_text() == "original"
        with pytest.raises(FileExistsError):
            pool.add(game, first.name)
        game.stick("l", 1, 0, 12)
        game.step(15)
        save_now(game)
        position = xyz(game)
        replaced = pool.add(game, first.name, replace=True, shrine=True)
        assert replaced.meta["shrine"] and "rune" not in replaced.meta
        pool.add(game, "Alpha")
        assert pool.names() == ["Alpha", first.name]

    with running(pool.start(first.name, config)) as game:
        assert xyz(game) == position
        assert game.config.base_save_dir == first.save_dir
        assert game.save_dir != first.save_dir
        (game.save_dir / marker).unlink()
        assert (first.save_dir / marker).read_text() == "changed"
    pool.remove(first.name)
    assert pool.names() == ["Alpha"]
    with pytest.raises(FileNotFoundError):
        pool.start(first.name, config)
    with pytest.raises(FileNotFoundError):
        pool.remove("missing")


@pytest.mark.parametrize("name", ["", ".", "..", "/bad", "a/b", "a\\b", "../x", "a b", "a\n", "a+", None])
def test_invalid_pool_names(tmp_path, name):
    pool = SavePool(tmp_path)
    game = Mock()
    game.pos.return_value = dict(x=1, y=2, z=3)
    for operation in (lambda: pool.add(game, name), lambda: pool.entry(name), lambda: pool.remove(name)):
        with pytest.raises(ValueError, match="Invalid"):
            operation()


def test_pool_rejects_symlinks_and_ignores_incomplete_entries(tmp_path):
    pool = SavePool(tmp_path)
    target = tmp_path / "target"
    target.mkdir()
    (tmp_path / "alias").symlink_to(target)
    (tmp_path / "partial").mkdir()
    (tmp_path / "partial/meta.json").write_text("{}")
    assert not pool.names()
    with pytest.raises(ValueError):
        pool.remove("alias")
    assert target.is_dir()


def test_interrupted_copy_or_swap_never_publishes_a_partial_entry(tmp_path):
    pool = SavePool(tmp_path / "pool")
    with running(cave(tmp_path)) as game:
        game.step(0)
        advance_event(game)
        old = pool.add(game, "good", version=1)

        def interrupted(src, dst):
            Path(dst).mkdir()
            (Path(dst) / "partial").touch()
            assert pool.entry("good") == old and pool.names() == ["good"]
            raise KeyboardInterrupt

        with patch.object(saves.shutil, "copytree", interrupted):
            with pytest.raises(KeyboardInterrupt):
                pool.add(game, "new")
            with pytest.raises(KeyboardInterrupt):
                pool.add(game, "good", replace=True)
        with patch.object(saves, "_exchange", side_effect=OSError("swap failed")):
            with pytest.raises(OSError, match="swap failed"):
                pool.add(game, "good", replace=True)
        assert pool.entry("good") == old
        assert list(pool.root.iterdir()) == [old.path]


@pytest.mark.parametrize("broken, expected_launches", [("", 6), ("stand", 1), ("save", 1), ("restore", 6)])
def test_saves_smoke(tmp_path, monkeypatch, capsys, broken, expected_launches):
    monkeypatch.setenv("BOTW_FAKE_BREAK_STAGE", broken)
    path = tmp_path / "check.json"
    status = smoke.main(["--fake", "--build", "ours", "--check", "saves", "--root", str(tmp_path),
                         "--keep-pool-entry", "verified", "--json", str(path)])
    result = json.loads(path.read_text())
    output = capsys.readouterr().out
    metrics = result["saves"]
    assert status == int(bool(broken)) and result["passed"] == (not broken)
    assert output.splitlines()[-1].startswith("SAVES FAIL" if broken else "SAVES PASS")
    assert not result["leftover_processes"]
    assert len(metrics["launches"]) == expected_launches
    assert all(not group_alive(launch["pid"]) for launch in metrics["launches"])
    assert not list((tmp_path / "scratch").glob("save-check-*"))
    assert not result["screenshot_ok"]
    pool = SavePool(tmp_path / "pool")
    assert pool.names() == ([] if broken else ["verified"])
    if expected_launches == 6:
        assert len(metrics["restores"]) == 5
        assert metrics["matches"] == (0 if broken else 5)
        assert "Restore 5 at" in output and "Save took" in output
        assert metrics["save"]["method"] == "request"
        assert f"by request in {metrics['save']['frames']} game frames" in output
        assert len(metrics["load_waits"]) == 5
        for number, wait in enumerate(metrics["load_waits"], 1):
            assert wait["events"] == ["Demo025_0"]
            assert 30 < wait["frames"] <= 230
            assert f"Restore {number} load events Demo025_0, waited {wait['frames']} game frames" in output
        assert "Pedestal completed" in output and "game frames" in output
    if not broken:
        assert pool.entry("verified").meta["position"] == metrics["saved_position"]
        assert all(pos == metrics["saved_position"] for pos in metrics["restores"])


def test_saves_smoke_reports_menu_fallback(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BOTW_FAKE_IGNORE_SAVE_REQUEST", "1")
    monkeypatch.setenv("BOTW_FAKE_BREAK_STAGE", "second_event")
    result = tmp_path / "fallback.json"
    assert smoke.main(["--fake", "--build", "ours", "--check", "saves",
                       "--root", str(tmp_path), "--json", str(result)]) == 0
    metrics = json.loads(result.read_text())["saves"]
    output = capsys.readouterr().out
    assert metrics["save"]["method"] == "menu" and metrics["slot"] == "2"
    assert f"by menu in {metrics['save']['frames']} game frames" in output
    assert "two requests" in output and output.count("load events Demo025_0") == 5
    assert metrics["matches"] == 5


@pytest.mark.parametrize("tab,active,row", [("log", "0", "5"), ("inventory", "1", "0"), ("system", "1", "3")])
def test_system_menu_resets_tab_and_cursor_after_banner(tmp_path, tab, active, row):
    env = dict(BOTW_FAKE_MENU_TAB=tab, BOTW_FAKE_CURSOR_ACTIVE=active,
               BOTW_FAKE_SYSTEM_ROW=row, BOTW_FAKE_BANNER="2")
    with Game(fake_config(tmp_path, extra_env=env)) as game:
        game.step(0)
        game.data("give Item_Fruit_A 3")
        saved = xyz(game)
        assert save_now(game, method="menu").is_dir()
        for _ in range(2):
            game.stick("l", 0, 1, 10)
            game.step(10)
            assert xyz(game) != saved
            reload(game)
            assert xyz(game) == saved
            assert not game.state()["game_menu"]


@pytest.mark.parametrize("operation", ["save", "reload"])
def test_system_menu_advances_interrupted_dialogue(tmp_path, operation):
    env = dict(BOTW_FAKE_DIALOGUE_AFTER_FRAMES="8", BOTW_FAKE_NO_SAVE_COMMAND="1")
    with Game(fake_config(tmp_path, extra_env=env)) as game:
        game.step(0)
        start = xyz(game)
        game.stick("l", 0, 1, 8)
        game.step(8)
        assert game.state()["event"] == "Demo318_0"
        if operation == "save":
            assert save_now(game).name == "2"
        else:
            reload(game)
            assert xyz(game) == start
        assert not game.state()["event"] and not game.state()["game_menu"]

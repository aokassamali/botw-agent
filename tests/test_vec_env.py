import json
import math
import os
import signal
import threading
import time
from functools import partial
from unittest.mock import patch

import pytest

from botw import smoke
from botw.fake_game import fake_config as game_config
from botw.game import Compositor, Game, GameError, group_alive
from botw.saves import SavePool, autosave, reload, save_now
from botw.vec_env import Action, CopyFailed, Observer, Start, VecEnv


# A port picked by bind(0) says nothing about the adjacent ports. Use
# one child-owned connection per copy, including during parallel restarts.
fake_config = partial(game_config, control_stdio=True)
IDLE = [Action()] * 3


def test_parallel_reset_and_write_all_before_reading(tmp_path):
    barrier = threading.Barrier(3, timeout=3)
    start = Game.start

    def parallel_start(game):
        start(game)
        barrier.wait()

    config = fake_config(tmp_path, extra_env={"BOTW_FAKE_SKIP_PRESENT_EVERY": "2"})
    with (patch.object(Compositor, "start") as display, patch.object(Compositor, "stop") as stop,
          patch.object(Game, "start", parallel_start), VecEnv(config) as env):
        initial = env.reset()
        display.assert_called_once()
        assert [g.config.port for g in env.games] == [config.port + i for i in range(3)]
        assert len({g.save_dir for g in env.games}) == 3
        assert all(g.step_status()["held"] for g in env.games)
        assert all(set(o) == {"state", "pos", "camera"} for o in initial)
        assert all(o["state"]["life"] == o["state"]["max_life"] == 12 for o in initial)
        pids = [g.pid for g in env.games]
        io = []
        send, read = Game._send, os.read
        readers = {g._reader.fileno() for g in env.games}

        def record_send(game, line, timeout):
            io.append(("send", game.pid, line.splitlines()))
            return send(game, line, timeout)

        def record_read(fd, size):
            if fd in readers:
                io.append(("read", fd))
            return read(fd, size)

        actions = [Action(left=(0, 1), buttons={"b", "a"}), Action(right=(0.25, -1)), Action(left=(1, 0))]
        with patch.object(Game, "_send", record_send), patch("botw.game.os.read", record_read):
            results = env.step(actions)
        assert [e[1] for e in io if e[0] == "send"] == pids
        assert [e[0] for e in io[:4]] == ["send", "send", "send", "read"]
        assert io[0][2] == ["hold a", "hold b", "stick l 0 1", "stick r 0 0", "step 4", "pos", "camera", "state"]
        assert results[0].obs["pos"]["z"] > 0 and results[2].obs["pos"]["x"] < 0
        assert results[1].obs["pos"] == initial[1]["pos"]
        assert env.games[1].data("input")["r.x"] == 0.25
        for i, result in enumerate(results):
            assert result.ready and not result.done and result.reason is None
            assert result.info["index"] == i and result.info["episode"] == 0 and result.info["frames"] == 4
            state = result.obs["state"]
            assert state["game_frame"] == initial[i]["state"]["game_frame"] + 4
            assert state["frame"] == initial[i]["state"]["frame"] + 2
        io.clear()
        with patch.object(Game, "_send", record_send):
            env.step([Action(buttons={"a", "x"}), Action(), Action()])
        assert io[0][2][:3] == ["release b", "hold x", "stick l 0 0"]
        assert env.games[0].data("input")["a"] and not env.games[0].data("input")["b"]
        stats = env.stats()
        assert stats["frames"] == 24 and stats["fps"] == sum(c["fps"] for c in stats["copies"]) > 0
    stop.assert_called_once()
    assert not env.leftover_processes and all(not group_alive(p) for p in pids)


def test_custom_observation_and_episode_reasons(tmp_path):
    observer = Observer(("input", "ground 1"), lambda data: (data[0]["x"], data[1]["heights"][0]))
    starts = [Start(extra_env={"BOTW_FAKE_DIE_AFTER_FRAMES": "4"}), Start(), Start()]
    with VecEnv(fake_config(tmp_path), start=starts, observe=observer, episode_frames=10,
                task=lambda obs, info: obs[0] and info["episode"] == 0) as env:
        assert env.reset() == [(False, 0.0)] * 3
        results = env.step([Action(buttons={"x"})] * 2 + [Action()])
        assert [r.reason for r in results] == ["death", "success", None]
        for r in results[:2]:
            assert r.done and r.ready and r.obs == (True, 0.0) and not r.info["discard"]
            assert r.info["episodes"] == {r.reason: 1}
        assert env.step(IDLE)[2].info["frames"] == 8
        final = env.step(IDLE)[2]
        assert final.ready and final.done and final.reason == "time"
        assert final.obs == (False, 0.0) and final.info["frames"] == 10
        assert env.stats()["episodes"] == {"death": 1, "success": 1, "time": 1}
        assert env.wait_ready() == [(False, 0.0)] * 3
        assert all(c["episode"] == 1 for c in env.stats()["copies"])


@pytest.mark.parametrize("enabled", [False, True])
def test_same_pool_entry_reloads_newest_in_place(tmp_path, enabled):
    config = fake_config(tmp_path)
    with Game(config) as game:
        game.step(0)
        game.stick("l", 0, 1, 6)
        game.step(6)
        save_now(game)
        entry = SavePool(tmp_path / "pool").add(game, "start")
    start = Start(pool_entry=entry.name, extra_env={"BOTW_FAKE_AUTOSAVE_AFTER_FRAMES": "4"})
    with VecEnv(config, copies=1, start=start, episode_frames=8, autosave=enabled) as env:
        first, = env.reset()
        game, = env.games
        assert autosave(game) is enabled
        for episode in range(2):
            action = Action(left=(0, 1), buttons={"a", "b"})
            midway, = env.step([action])
            end, = env.step([action])
            assert end.done and end.reason == "time" and end.info["frames"] == 8
            assert end.obs["pos"]["z"] > midway.obs["pos"]["z"] > first["pos"]["z"]
            new, = env.wait_ready()
            assert env.games[0] is game and game.alive()
            saved = midway.obs["pos"] if enabled else first["pos"]
            # An autosave taken mid-stride restores Link standing still.
            assert new["pos"] == dict(saved, flags=first["pos"]["flags"], dash=0)
            assert new["state"]["save_writes"] == (episode + 1 if enabled else 0)
            assert autosave(game) is enabled and not game.data("input")["b"]
            assert not game.data("input")["l.held"] and game.step_status()["held"]
            assert not new["state"]["event"] and new["state"]["game_frame"] > end.obs["state"]["game_frame"]
        stats = env.stats()
        assert stats["frames"] == 16 and stats["resets"] == {"reload": 2} and not stats["restarts"]
        assert stats["copies"][0]["resets"] == stats["resets"]
        assert stats["seconds"] == pytest.approx(stats["stepping_seconds"] + stats["reset_seconds"])
        assert stats["reset_seconds"] == sum(r["seconds"] for r in stats["reset_times"]) > 0
        assert all(r["kind"] == "reload" and r["cause"] == "time" and r["ok"] for r in stats["reset_times"])
    assert len(list(entry.save_dir.glob("save_0/*/game_data.sav"))) == 1
    assert not env.leftover_processes


@pytest.mark.parametrize("event_only", [True, False])
def test_death_continues_in_same_process(tmp_path, event_only):
    config = fake_config(tmp_path, extra_env={"BOTW_FAKE_DIE_AFTER_FRAMES": "4",
                                             "BOTW_FAKE_DEATH_EVENT_ONLY": str(int(event_only))})
    with VecEnv(config, copies=1, episode_frames=4, task=lambda obs, info: True) as env:
        initial, = env.reset()
        game, = env.games
        for episode in range(3):
            death, = env.step([Action(left=(0, 1), buttons={"a"})], wait=True)
            assert death.reason == "death" and death.done and death.info["episode"] == episode
            assert death.obs["state"]["life"] == (12 if event_only else 0)
            assert death.obs["state"]["event"] == "Demo006_0"
            new, = env.wait_ready()
            assert new["state"]["life"] == 12 and new["pos"] == dict(initial["pos"], air=256)
            assert env.games[0] is game and autosave(game) is False
        assert env.stats()["resets"] == {"continue": 3} and not env.stats()["restart_times"]
        assert env.stats()["frames"] == 12


def test_success_reloads_in_background_and_retries_once(tmp_path):
    loading, proceed = threading.Event(), threading.Event()

    def paused_reload(game):
        loading.set()
        assert proceed.wait(3)
        reload(game)

    starts = [Start(extra_env={"BOTW_FAKE_MISS_ONCE": "reload"}), Start()]
    with (patch("botw.vec_env.reload", paused_reload),
          VecEnv(fake_config(tmp_path), copies=2, start=starts,
                 task=lambda obs, info: info["index"] == info["episode"] == 0) as env):
        env.reset()
        first, second = env.games
        success, other = env.step(IDLE[:2])
        assert success.reason == "success" and not other.done
        assert loading.wait(2)
        try:
            assert env.games == [None, second]
            for i in range(3):
                pending, other = env.step([Action(buttons={"b"}), Action()])
                assert not pending.ready and not pending.done and other.info["frames"] == (i + 2) * 4
            assert env.stats()["copies"][0]["reset_seconds"] > 0
        finally:
            proceed.set()
        fresh, other = env.step(IDLE[:2], wait=True)
        assert fresh.ready and not fresh.done and fresh.info["frames"] == 4 and other.info["frames"] == 20
        assert env.games == [first, second] and not first.data("input")["b"]
        stats = env.stats()
        assert stats["resets"] == {"reload": 1} and not stats["restarts"]
        assert stats["reset_seconds"] == stats["reset_times"][0]["seconds"] / 2


@pytest.mark.parametrize("mode,cause", [("reload", "time"), ("continue", "death"), ("death_event", "death"),
                                        ("restart", "time"), ("changed", "time")])
def test_reset_uses_restart_for_failure_override_or_changed_start(tmp_path, mode, cause):
    def choose(i, episode):
        extra = {}
        if mode == "changed" and episode:
            extra["SAVAGEWIND_TEST_TIME"] = "17"
        if mode in ("reload", "continue", "death_event"):
            extra["BOTW_FAKE_BREAK_STAGE"] = mode
        if cause == "death":
            extra["BOTW_FAKE_DIE_AFTER_FRAMES"] = "4"
        return Start(extra_env=extra)

    with VecEnv(fake_config(tmp_path), copies=1, start=choose, episode_frames=4,
                reset="restart" if mode == "restart" else "reload") as env:
        env.reset()
        old = env.games[0].pid
        done, = env.step([Action()])
        assert done.reason == cause and done.done
        fresh, = env.wait_ready()
        assert env.games[0].pid != old and not group_alive(old) and autosave(env.games[0]) is False
        assert fresh["state"]["hour"] == (17 if mode == "changed" else 10)
        stats = env.stats()
        assert stats["resets"] == {"restart": 1} and stats["restarts"] == {cause: 1}
        reset, = stats["reset_times"]
        assert reset["ok"] and reset["seconds"] > 0 and reset["cause"] == cause
        assert bool(reset["fallback"]) == (mode in ("reload", "continue", "death_event"))
        if mode == "death_event":
            assert done.obs["state"]["life"] == 0 and not done.obs["state"]["event"]
            assert "Demo006_0" in reset["fallback"]
        assert not stats["launch_failures"]
    assert not env.leftover_processes


def test_missing_autosave_control_cannot_silently_change_the_start(tmp_path):
    config = fake_config(tmp_path, extra_env={"BOTW_FAKE_NO_AUTOSAVE_COMMAND": "1"})
    with VecEnv(config, copies=1, restart_attempts=1) as env, pytest.raises(CopyFailed, match="autosave"):
        env.reset()
    assert not env.leftover_processes
    with VecEnv(config, copies=1, autosave=True) as env:
        env.reset()
        assert env.step([Action()])[0].ready


def test_close_interrupts_a_hung_reload(tmp_path):
    stopped = threading.Event()

    def hang(game):
        os.killpg(game.pid, signal.SIGSTOP)
        stopped.set()
        reload(game)

    with patch("botw.vec_env.reload", hang), VecEnv(fake_config(tmp_path), copies=1, episode_frames=4) as env:
        env.reset()
        pid = env.games[0].pid
        assert env.step([Action()])[0].reason == "time"
        assert stopped.wait(2)
    assert not env.leftover_processes and not group_alive(pid)


@pytest.mark.parametrize("cause", ["hang", "death", "crash", "socket"])
def test_recovers_once_while_other_copies_advance(tmp_path, cause):
    calls = []

    def choose(index, episode):
        calls.append((index, episode))
        extra = {}
        if index == 0 and not episode:
            if cause == "hang":
                extra["BOTW_FAKE_HANG_AFTER_FRAMES"] = "8"
            if cause == "death":
                extra["BOTW_FAKE_DIE_AFTER_FRAMES"] = "8"
        if index == 0 and episode:
            extra["BOTW_FAKE_LOAD_TIME"] = "0.32"
            extra["BOTW_FAKE_FAIL_RESTART_ONCE"] = "1"
        return Start(extra_env=extra)

    with VecEnv(fake_config(tmp_path), start=choose, step_timeout=0.25, restart_backoff=0.01) as env:
        env.reset()
        old = env.games[0]
        pids = [g.pid for g in env.games]
        assert all(r.ready for r in env.step([Action(buttons={"a"})] * 3))
        if cause == "crash":
            os.kill(old.pid, signal.SIGKILL)
        elif cause == "socket":
            old._disconnect()
        result, *others = env.step(IDLE)
        assert all(r.ready and r.info["frames"] == 8 for r in others)
        assert result.done and result.info["episode"] == 0
        if cause == "death":
            assert result.reason == "death" and result.ready and not result.info["discard"]
            assert result.obs["state"]["life"] == 0
        else:
            assert result.reason == "lost" and result.info["discard"]
            assert not result.ready and result.obs is None
            assert result.info["cause"] == ("hang" if cause == "hang" else "crash")
        for step in range(3):
            pending, *others = env.step([Action(buttons={"b"}), Action(), Action()])
            assert not pending.ready and not pending.done and pending.reason is None
            assert all(r.info["frames"] == 12 + 4 * step for r in others)
        after = env.step(IDLE, wait=True)
        assert all(r.ready and not r.done for r in after)
        assert [r.info["frames"] for r in after] == [4, 24, 24]
        assert env.games[0].pid != old.pid and not group_alive(old.pid)
        assert not env.games[0].data("input")["b"] and not env.games[0].data("input")["a"]
        assert after[0].info["episode"] == 1 and after[0].obs["state"]["life"] == 12
        assert calls == [(0, 0), (1, 0), (2, 0), (0, 1)]
        stats = env.stats()
        assert stats["episodes"] == {result.reason: 1}
        assert stats["restarts"] == {("crash" if cause == "socket" else cause): 1}
        assert stats["resets"] == {"restart": 1}
        assert stats["launch_failures"] == 1
        restart, = stats["restart_times"]
        assert restart["seconds"] > 0 and restart["attempts"] == 2 and restart["ok"]
        pids.append(env.games[0].pid)
    assert not env.leftover_processes and all(not group_alive(pid) for pid in pids)


def test_simultaneous_timeouts_share_deadline(tmp_path):
    with VecEnv(fake_config(tmp_path), step_timeout=0.2) as env:
        env.reset()
        for game in env.games[:2]:
            os.killpg(game.pid, signal.SIGSTOP)
        start = time.monotonic()
        results = env.step(IDLE)
        assert time.monotonic() - start < 0.38
        assert [r.reason for r in results] == ["lost", "lost", None]
        assert env.stats()["restarts"] == {"hang": 2}
        assert results[2].info["frames"] == 4
        assert all(r.ready for r in env.step(IDLE, wait=True))
    assert not env.leftover_processes


def test_failed_restart_is_bounded_and_isolated(tmp_path):
    def choose(i, episode):
        return Start(pool_entry="missing") if i == 1 and episode else Start()

    with VecEnv(fake_config(tmp_path), start=choose, restart_attempts=2, restart_backoff=0.01) as env:
        env.reset()
        os.kill(env.games[1].pid, signal.SIGKILL)
        assert env.step(IDLE)[1].reason == "lost"
        with pytest.raises(CopyFailed, match="Copy 1.*missing") as error:
            env.step(IDLE, wait=True)
        assert error.value.index == 1
        first, failed, last = env.step(IDLE)
        assert first.ready and last.ready and first.info["frames"] == last.info["frames"] == 8
        assert not failed.ready and not failed.done and "missing" in failed.info["failed"]
        stats = env.stats()
        assert stats["episodes"] == {"lost": 1}
        assert stats["launch_failures"] == 2 and not stats["restart_times"][0]["ok"]
        assert env.games[1] is None and stats["copies"][1]["failed"]
    assert not env.leftover_processes


def test_pool_and_base_start_and_pinning(tmp_path):
    cpus = sorted(os.sched_getaffinity(0))
    with Game(fake_config(tmp_path)) as game:
        game.step(0)
        game.stick("l", 0, 1, 10)
        game.step(10)
        save_now(game)
        entry = SavePool(tmp_path / "pool").add(game, "pool-entry")
    config = fake_config(tmp_path, warp="plateau", time=15, weather=0)
    # The load event otherwise runs on the wall clock and can end before
    # the parent gets scheduled to take the first hold.
    pool = Start(pool_entry=entry.name, extra_env={"BOTW_FAKE_LOAD_EVENT_DELAY": "1"})
    with VecEnv(config, copies=2, start=[pool, Start(base_save_dir=entry.save_dir)],
                cpus_per_copy=[[cpus[0]], [cpus[-1]]]) as env:
        from_pool, base = env.reset()
        assert from_pool["pos"]["z"] > 0 and base["pos"]["z"] == 0
        assert from_pool["state"]["hour"] == 10 and base["state"]["hour"] == 15
        for i, game in enumerate(env.games):
            assert game.config.base_save_dir == entry.save_dir
            assert game.save_dir != entry.save_dir and game.step_status()["held"]
            assert os.sched_getaffinity(game.pid) == {cpus[0 if i == 0 else -1]}
        assert env.games[0].load_wait.events == ("Demo025_0",)
    assert not env.leftover_processes


def test_close_during_blocked_launch_and_exception(tmp_path):
    def choose(i, episode):
        return Start(extra_env={"BOTW_FAKE_NO_LISTEN": "1"}) if i == 0 and episode else Start()

    launched = threading.Event()
    pids = []
    start = Game.start

    def record(game):
        start(game)
        pids.append(game.pid)
        if game.config.extra_env["BOTW_EPISODE"] == "1":
            launched.set()

    with pytest.raises(RuntimeError, match="caller failed"):
        with patch.object(Game, "start", record), VecEnv(fake_config(tmp_path), start=choose) as env:
            env.reset()
            os.kill(env.games[0].pid, signal.SIGKILL)
            assert env.step(IDLE)[0].reason == "lost"
            assert launched.wait(2)
            raise RuntimeError("caller failed")
    env.close()
    assert not env.leftover_processes and all(not group_alive(pid) for pid in pids)
    with pytest.raises(GameError):
        env.step(IDLE)


def test_validation_and_partial_reset_cleanup(tmp_path):
    config = fake_config(tmp_path)
    with pytest.raises(ValueError):
        VecEnv(config, copies=0)
    with pytest.raises(ValueError):
        VecEnv(config, reset="other")
    with pytest.raises(ValueError):
        Action(left=(math.nan, 0))
    with pytest.raises(ValueError):
        Action(buttons={"a\nexit"})
    with pytest.raises(ValueError):
        Start(pool_entry="x", base_save_dir=tmp_path)
    with pytest.raises(CopyFailed, match="Copy 1"):
        with VecEnv(config, start=[Start(), Start(pool_entry="missing"), Start()], restart_attempts=1) as env:
            env.reset()
    assert not env.leftover_processes


def test_title_and_loading_drive_entry(tmp_path):
    game = Game(fake_config(tmp_path))
    now = [0.0]
    commands = []

    def data(line, **options):
        commands.append((now[0], line))
        if line == "state":
            return dict(title=now[0] < 1.25, loading=0.5 <= now[0] < 1)
        return {}

    def pos(**options):
        return dict(x=1) if now[0] >= 1.5 else {}

    with (patch.object(game, "data", data), patch.object(game, "pos", pos),
          patch("botw.game.time.monotonic", lambda: now[0]),
          patch("botw.game.time.sleep", lambda delay: now.__setitem__(0, now[0] + delay))):
        assert game.enter_world(timeout=3) == dict(x=1)
    assert [at for at, cmd in commands if cmd == "state"] == [n / 4 for n in range(7)]
    assert [at for at, cmd in commands if cmd.startswith("press")] == [0, 1]
    assert game.time_to_world == 1.5


def test_title_flags_and_legacy_fallback(tmp_path):
    for legacy in (False, True):
        game = Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_LEGACY_STATE": str(int(legacy))}))
        try:
            game.start()
            game.connect(timeout=2)
            state = game.state()
            assert "life" not in state and "max_life" not in state
            if legacy:
                assert "title" not in state and "loading" not in state
            else:
                assert state["title"] and not state["loading"]
            with patch.object(game, "_send", wraps=game._send) as send:
                game.enter_world(timeout=2)
            presses = [c.args[0] for c in send.call_args_list if c.args[0].startswith("press")]
            assert presses == (["press a 8"] * 3 if legacy else ["press a 4"])
            if not legacy:
                game.step(0)
                assert not game.state()["loading"] and not game.state()["title"]
                game.data("life 1")
                game.step(4)
                assert game.state()["life"] == 1
        finally:
            game.stop()


@pytest.mark.parametrize("inject", [False, True])
def test_copies_check(tmp_path, capsys, inject):
    path = tmp_path / "result.json"
    options = [] if inject else ["--no-inject", "--warp", "plateau", "--time", "11"]
    status = smoke.main(["--build", "ours", "--fake", "--copies", "3", "--root", str(tmp_path),
                         "--minutes", "0.035" if inject else "0.001", "--json", str(path), "--seed", "21", *options])
    result = json.loads(path.read_text())
    output = capsys.readouterr().out
    assert status == 0 and result["passed"], output
    assert output.splitlines()[-1] == "COPIES PASS"
    assert result["episode_frames"] == 1200
    assert "Resets  reload" in output and "continue" in output and "avg" in output
    assert "stepping" in output and "resetting" in output
    assert not result["leftover_processes"]
    assert all(c["ready"] and c["frames"] > 0 for c in result["copies"]["copies"])
    if inject:
        assert result["start"] == "plateau-start"
        for cause in ("crash", "hang"):
            assert result["injections"][cause]["recovered"]
        assert "death followed" in output
    else:
        assert not result["injections"] and result["start"] is None


def test_copies_episode_frames(tmp_path, capsys):
    path = tmp_path / "result.json"
    status = smoke.main(["--build", "ours", "--fake", "--copies", "2", "--root", str(tmp_path),
                         "--minutes", "0.002", "--no-inject", "--episode-frames", "4", "--json", str(path)])
    result = json.loads(path.read_text())
    assert status == 0 and result["passed"], capsys.readouterr().out
    assert result["episode_frames"] == 4 and result["copies"]["resets"]["reload"] >= 2
    assert result["copies"]["reset_seconds"] > 0 and result["copies"]["stepping_seconds"] > 0
    assert not result["leftover_processes"]
    with pytest.raises(SystemExit):
        smoke.main(["--copies", "1", "--episode-frames", "0"])

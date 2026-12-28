import json
import math
import random
import shutil
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import pytest

from botw import report, smoke
from botw.fake_game import fake_config
from botw.game import Game, GameError, Ground
from botw.metrics import compute
from botw.record import Recorder, load_run
from botw.saves import SavePool, save_now
from botw.state import LANDMARKS, Layout, LinkState, Progress, Snapshot, StateObserver, StepValue
from botw.vec_env import Action


SESSION = Path(__file__).parent / "fixtures" / "session"


def test_hand_worked_session():
    # End times 1, 2, 4, 6, 9, 10, 15, 16, 17, 62 seconds (1240 / 20).
    # Combat covers 1 + 5 seconds after damage with an enemy nearby and one
    # labelled second. Game Over wins over fight at t=17. Idle lasts 62 - 17.
    m = compute(load_run(SESSION))
    assert m["seconds"] == 62 and m["decisions"] == 10
    assert m["time_split"] == dict(ground=1/62, air=1/62, glide=2/62, swim=2/62,
                                   climb=3/62, fight=7/62, interact=1/62, idle=45/62)
    # x=1,8,19,1 in cell 0, x=21,25,25,24 in cell 1 and -1 twice in cell -1.
    assert m["coverage"] == 3 and m["visits"] == {"0,0": 4, "1,0": 4, "-1,0": 2}
    assert m["repetition"] == 1/10  # only the last decision, at 62 - 1 > 60 seconds
    assert m["variety"] == 1  # two walks and two fights, -2 * (1/2) * log(1/2) / log(2)
    assert m["progress"] == {"Left the cave": 20/20, "Sheikah Slate": 300/20}
    assert m["damage"] == 3 + 9 and m["deaths"] == 1
    assert m["collectibles"] == dict(state="ready", koroks=3, shrines_found=2, shrines_cleared=1,
                                     towers=2, tower_names=["East", "West"])


def test_metric_boundaries_and_missing_labels():
    run = load_run(SESSION)
    for row in run["steps"]:
        row.pop("skill", None)
    last = run["steps"][-1]
    last.update(game_frame=1220, frames=880, movie=True)
    m = compute(run, cell_size=30)
    assert m["visits"] == {"0,0": 8, "-1,0": 2}
    assert m["repetition"] == 0 and m["variety"] is None  # exactly 60 seconds since first visit
    assert m["time_split"]["interact"] == 45/61
    last.update(movie=False, skill="walk")
    assert compute(run)["variety"] == 0
    run["events"][1]["kind"] = "enemy_damage"
    assert compute(run)["time_split"]["fight"] == 6/61
    run["steps"][5]["enemy_distance"] = 15.01
    assert compute(run)["time_split"]["fight"] == 5/61
    last["game_frame"] += 1
    with pytest.raises(ValueError, match="frame"):
        compute(run)
    with pytest.raises(ValueError):
        compute(run, cell_size=0)


def test_recorder_round_trip_and_report(tmp_path, capsys):
    meta = dict(label="test <&> run", seed=7, build="fake", step=20, start="practice", layout=Layout())
    with Game(fake_config(tmp_path)) as game, Recorder(tmp_path / "runs", meta) as recorder:
        game.step(0)
        observer = StateObserver()
        start = observer.read(game)
        start.progress = Progress.read(game)
        recorder.begin(start)
        action = Action(left=(0, 1), buttons={"x", "b"})
        game.ask_many([*action.commands(set()), "step 4"])
        snapshot = observer.read(game)
        snapshot.progress = replace(start.progress, steps={"Magnesis": StepValue(False, None, "IsGet_Obj_Magnetglove")})
        recorder.step(snapshot, action, frames=4)
        path = recorder.screenshot(game)
        root = recorder.run_dir
        frame = snapshot.link.game_frame
        assert path == root / "shots" / f"{frame}.png" and path.read_bytes().startswith(b"\x89PNG")
        # Both files are already readable while the recorder is open.
        partial = load_run(root)
        assert partial["summary"] is None and partial["events"][-1]["kind"] == "mode_changed"
        assert partial["steps"][0]["action"] == dict(left=[0, 1], right=[0, 0], buttons=["b", "x"])
        assert partial["shots"] == [dict(game_frame=frame, path=f"shots/{frame}.png",
                                          position=list(snapshot.link.position))]
        game.release()
        game.step(20)
        end = observer.read(game)
        end.link = replace(end.link, event="<script> & test")
        recorder.step(end, skill="wait", args={"seconds": 1}, frames=20)
    run = load_run(root)
    assert run["meta"]["step"] == 20 and run["meta"]["layout"]["grid"] == 9
    assert run["meta"]["started"].endswith("+00:00") and run["meta"]["seed"] == 7
    assert run["summary"] == compute(run) and run["summary"]["seconds"] == 24/20
    row = run["steps"][1]
    assert row["skill"] == "wait" and row["args"] == {"seconds": 1}
    assert row["game_frame"] == frame + 20 and row["events"][-1] in run["events"]
    assert report.main([str(root)]) == 0
    assert "Game seconds" in capsys.readouterr().out
    html = (root / "report.html").read_text()
    document = ElementTree.fromstring(html)
    assert document.tag == "html" and len(document.findall(".//{*}svg")) == 2
    assert document.find(".//img").get("src") == f"shots/{frame}.png"
    assert 'data-point="point-' in html and "Frame " + str(frame) in html
    assert "IsGet_Obj_Magnetglove · missing" in html and "&lt;script&gt; &amp; test" in html
    assert all(label in html for label in LANDMARKS) and "North is up" in html
    assert "test &lt;&amp;&gt; run" in html and "Time split" in html
    other = shutil.copytree(SESSION, tmp_path / "second")
    assert report.main([str(root), str(other)]) == 0
    assert "62.00" in capsys.readouterr().out
    table = ElementTree.parse(root / "comparison.html")
    assert len(table.findall(".//tr")[0]) == 3 and (other / "report.html").exists()


def test_recording_rejects_gaps_and_closes_on_error(tmp_path):
    link = LinkState((1, 2, 3), 104, life=10)
    with pytest.raises(ValueError, match="frame gap"):
        with Recorder(tmp_path, dict(start_frame=100, step=30)) as rec:
            rec.step(Snapshot(link, (1, 0, 0)), frames=4)
            rec.step(Snapshot(replace(link, game_frame=109), (1, 0, 0)), frames=4)
    run = load_run(rec.run_dir)
    assert len(run["steps"]) == 1 and run["summary"]["seconds"] == 4/30
    with (rec.run_dir / "steps.jsonl").open("a") as stream:
        stream.write('{"game_frame":')
    assert load_run(rec.run_dir) == run  # an interrupted final line loses no earlier decision


def test_record_wander_excludes_cliffs_and_holes():
    # Only the eastern ray can be reached. A four-unit rise over 40 units is allowed.
    heights = [[None] * 33 for _ in range(33)]
    grid = Ground(5, 10, 3, 33, 2.5, heights)
    for i in range(17):
        heights[16][16+i] = 10 + i/4
    for seed in range(10):
        x, y, z = smoke._wander_target(grid, random.Random(seed))
        assert 15 <= math.hypot(x - 5, z - 3) <= 40 and 10 <= y <= 14
    for bad in (None, 18):
        heights[16][19] = bad
        with pytest.raises(GameError, match="safe wander"):
            smoke._wander_target(grid, random.Random(0))
    for i in range(17):
        heights[16][16+i] = 10 + i * 0.8
    with pytest.raises(GameError, match="safe wander"):
        smoke._wander_target(grid, random.Random(0))


def test_wander_relaxes_height_before_slope_and_falls_back_to_a_bearing():
    heights = [[None] * 13 for _ in range(13)]
    grid = Ground(5, 10, 3, 13, 2.5, heights)
    # Both paths are gentle. Only the east target fits the first usable band (4, 8, 16).
    for rise in (3, 6, 12):
        for k in range(7):
            heights[6][6-k] = 10 + rise + k
            heights[6][6+k] = 10 + rise
        for seed in range(10):
            assert smoke._find_wander_target(grid, random.Random(seed), relax=True) == (20, 10 + rise, 3)
    # The high east path beats the low west target across a gap, until it disappears too.
    heights[6] = [None] * 6 + [30] * 7
    heights[6][0] = 10
    for seed in range(10):
        assert smoke._find_wander_target(grid, random.Random(seed), relax=True) == (20, 30, 3)
    heights[6][6:] = [None] * 7
    assert smoke._find_wander_target(grid, random.Random(0), relax=True) == (-10, 10, 3)
    heights[6][0] = None
    x, y, z = smoke._find_wander_target(grid, random.Random(0), relax=True)
    assert math.hypot(x - grid.x, z - grid.z) == pytest.approx(15)
    assert y == grid.y


@pytest.mark.parametrize("climbing", [True, False])
def test_record_handles_missing_ground_and_reports_partial_run(tmp_path, monkeypatch, capsys, climbing):
    read = StateObserver.read

    def on_wall(self, *args, **kwargs):
        snapshot = read(self, *args, **kwargs)
        snapshot.link = replace(snapshot.link, mode="climb")
        return snapshot

    calls = 0

    def scan(game, n, spacing):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise GameError("ground command failed on rescan")
        pos = game.pos()
        return Ground(pos["x"], pos["y"], pos["z"], n, spacing, [[None] * n for _ in range(n)])

    if climbing:
        monkeypatch.setattr(StateObserver, "read", on_wall)
    monkeypatch.setattr(Game, "ground", scan)
    output = tmp_path / "result.json"
    status = smoke.main(["--fake", "--check", "record", "--minutes", "0.02", "--root", str(tmp_path),
                         "--json", str(output), "--step", "30"])
    text = capsys.readouterr().out
    result = json.loads(output.read_text())
    assert calls == 2 and status == 1 and "ground command failed on rescan" in text, text
    assert text.index("Game seconds") < text.index("RECORD FAIL")
    root = Path(result["run_dir"])
    run = load_run(root)
    assert (root / "report.html").is_file() and run["summary"] == result["measures"]
    assert result["record_seconds"] > 0 and not result["leftover_processes"]
    row = run["steps"][0]
    if climbing:
        assert row["skill"] == "climb" and row["action"]["left"] == [0, 1]
        assert row["frames"] == 3 * run["meta"]["step"]
    else:
        assert math.dist(row["target"], run["meta"]["start_position"]) == pytest.approx(15)


@pytest.mark.parametrize("blocked", [False, True])
def test_record_dialogue_and_start_entry(tmp_path, monkeypatch, capsys, blocked):
    entry = "plateau-open" if blocked else "plateau-start"
    with Game(fake_config(tmp_path)) as game:
        save_now(game)
        SavePool(tmp_path / "pool").add(game, entry)
    monkeypatch.setenv("BOTW_FAKE_DIALOGUE_AFTER_FRAMES", "16")
    if blocked:
        monkeypatch.setenv("BOTW_FAKE_BREAK_STAGE", "dialogue")
    output = tmp_path / "result.json"
    args = ["--fake", "--check", "record", "--minutes", "0.008", "--root", str(tmp_path),
            "--json", str(output), "--seed", "42"]
    if blocked:
        args += ["--start", entry]
    status = smoke.main(args)
    text = capsys.readouterr().out
    result = json.loads(output.read_text())
    run = load_run(result["run_dir"])
    assert run["meta"]["start"] == entry and not result["leftover_processes"]
    dialogue = [row for row in run["steps"] if row["skill"] == "dialogue"]
    assert len(dialogue) >= 4
    assert all(row["frames"] == 12 and row["args"] == {"button": "a", "frames": 3} for row in dialogue)
    assert all(b["game_frame"] - a["game_frame"] == 12 for a, b in zip(dialogue, dialogue[1:]))
    events = [e["kind"] for e in run["events"] if e["payload"].get("name") == "Demo318_0"]
    if blocked:
        assert events == ["event_start"]
        assert status == 1 and "RECORD FAIL" in text and "50%" in text
    else:
        assert events == ["event_start", "event_end"]
        assert any(row["game_frame"] > dialogue[-1]["game_frame"] and row["moving"] for row in run["steps"])
        assert status == 0 and "RECORD PASS" in text, text


def test_smoke_record_includes_continue_without_frame_gaps(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BOTW_FAKE_SKIP_PRESENT_EVERY", "2")
    monkeypatch.setenv("BOTW_FAKE_DIE_AFTER_FRAMES", "180")
    output = tmp_path / "result.json"
    status = smoke.main(["--fake", "--check", "record", "--minutes", "0.015", "--root", str(tmp_path),
                         "--json", str(output), "--seed", "42"])
    text = capsys.readouterr().out
    # A death every 180 frames leaves most game frames in Continue, despite many walking decisions.
    assert status == 1 and "RECORD FAIL" in text and "50%" in text, text
    result = json.loads(output.read_text())
    root = Path(result["run_dir"])
    assert str(root) in text and (root / "report.html").is_file() and not result["leftover_processes"]
    run = load_run(root)
    assert run["meta"]["seed"] == 42 and run["meta"]["start"] == "plateau-start"
    assert result["record_seconds"] >= 0.9 and result["targets"] >= 1
    assert run["summary"]["deaths"] >= 1 and result["measures"] == run["summary"]
    assert len(run["shots"]) >= result["targets"] + 1
    assert any(row["args"].get("ready") and row["skill"] == "continue" for row in run["steps"])
    loading = [row for row in run["steps"] if row["loading"]]
    assert loading and all(row["position"] is None for row in loading)
    frame = run["meta"]["start_frame"]
    for row in run["steps"]:
        frame += row["frames"]
        assert row["game_frame"] == frame

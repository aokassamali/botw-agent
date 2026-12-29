"""Box probes and refusals, with no live game or GPU required."""

import json
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from botw import limits, smoke
from botw.skills import train


CAP = 56_060_018_688
BOX = limits.Limits(CAP, 10.24, 38, 8151 * limits.MIB)


def test_v2_limits_and_copy_counts(tmp_path):
    (tmp_path / "memory.max").write_text(f"{CAP}\n")
    (tmp_path / "cpu.max").write_text("1024000 100000\n")
    (tmp_path / "memory.events").write_text("oom 42\noom_kill 38\noom_group_kill 1\n")
    with patch("subprocess.check_output", return_value="8151\n24576\n") as query:
        box = limits.read(tmp_path)
        assert box == BOX
        assert "--query-gpu=memory.total" in query.call_args.args[0]
        assert limits.copies_that_fit(True, tmp_path) == 8
        assert limits.copies_that_fit(False, tmp_path) == 13
        assert limits.copies_that_fit(True, tmp_path, gpu=1) == 11
    assert box.summary(True) == ("Limits  RAM 52.2 GiB (cgroup)  CPU 10.24 cores (cgroup)  "
                                 "GPU 8151 MiB  oom_kill 38  8 drawn copies fit (GPU memory)")


@pytest.mark.parametrize("path", ["memory.limit_in_bytes", "memory/memory.limit_in_bytes"])
def test_v1_memory_and_no_gpu(tmp_path, path):
    cap = tmp_path / path
    cap.parent.mkdir(exist_ok=True)
    cap.write_text(str(CAP))
    with patch("subprocess.check_output", side_effect=FileNotFoundError), \
            patch("os.sched_getaffinity", return_value={0, 2}):
        box = limits.read(tmp_path)
        assert box.memory_bytes == CAP and box.cpu_cores == 2
        assert box.oom_kill is box.gpu_bytes is None
        assert box.capacity(True) == (11, "RAM")
        assert box.capacity(False) == (13, "RAM")


@pytest.mark.parametrize("unlimited", [False, True])
def test_affinity_and_memtotal_fallback(tmp_path, unlimited):
    if unlimited:
        (tmp_path / "memory.max").write_text("max\n")
        (tmp_path / "cpu.max").write_text("max 100000\n")
        (tmp_path / "memory.events").write_text("oom 33\noom_group_kill 4\n")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       65790556 kB\nMemFree:  123 kB\n")
    with patch("subprocess.check_output", side_effect=subprocess.TimeoutExpired("nvidia-smi", 2)), \
            patch("os.sched_getaffinity", return_value=set(range(12))):
        box = limits.read(tmp_path, meminfo=meminfo)
    assert box.memory_bytes == 65790556 * 1024
    assert box.summary(True) == ("Limits  RAM 62.7 GiB (MemTotal)  CPU 12 cores (affinity)  "
                                 "GPU unknown  oom_kill unknown  14 drawn copies fit (RAM)")


def test_unknown_limits_and_small_box(tmp_path):
    with patch("subprocess.check_output", return_value="N/A\n"), \
            patch("os.sched_getaffinity", side_effect=OSError):
        box = limits.read(tmp_path, meminfo=tmp_path / "absent")
        assert box.cpu_cores is box.memory_bytes is box.oom_kill is box.gpu_bytes is None
        assert box.capacity(True)[0] is None
        (tmp_path / "memory.max").write_text(str(2 * limits.GIB))
        assert limits.copies_that_fit(False, tmp_path) == 0


def test_trainer_checks_before_init_and_allows_override(tmp_path, capsys):
    args = ["--root", str(tmp_path), "--copies", "16", "--starts", "plateau-open", "--hours", "1"]
    with patch.object(limits, "read", return_value=BOX), \
            patch.object(train, "ObservationSpace", side_effect=AssertionError("trainer initialized")):
        assert train.main(args + ["--no-draw"]) == 2
        output = capsys.readouterr()
        assert output.out.count("Limits  ") == 1 and "only 13 fit due to RAM" in output.err
        with pytest.raises(SystemExit) as done:
            train.main(args + ["--draw", "--ignore-limits", "--check-limits"])
        assert done.value.code == 0 and "8 drawn copies fit" in capsys.readouterr().out
        with pytest.raises(AssertionError, match="trainer initialized"):
            train.main(args + ["--ignore-limits"])
    with patch.object(limits, "check") as check:
        with pytest.raises(SystemExit) as done:
            train.main(["--check-limits", "--fake", "--copies", "100"])
        assert done.value.code == 0
        check.assert_not_called()


def test_smoke_refusal_override_and_fake(tmp_path):
    launcher = tmp_path / "ours/AppRun"
    launcher.parent.mkdir()
    launcher.touch()
    result = tmp_path / "smoke.json"
    args = ["--root", str(tmp_path), "--build", "ours", "--copies", "10", "--json", str(result)]
    with patch.object(limits, "read", return_value=BOX) as read, patch.object(smoke, "_check_copies") as launch:
        assert smoke.main(args) == 1
        assert "only 8 fit due to GPU memory" in json.loads(result.read_text())["errors"][0]
        launch.assert_not_called()
        assert smoke.main(args + ["--ignore-limits"]) == 0
        assert smoke.main(args + ["--no-draw"]) == 0
        assert smoke.main(args + ["--fake"]) == 0
        assert launch.call_count == 3 and read.call_count == 3


def test_box_refuses_before_watchdog(tmp_path):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 8151\n")
    smi.chmod(0o755)
    run = tmp_path / "run"
    proc = subprocess.run(["botw/cloud/train_box.sh", "start", "--root", str(tmp_path), "--run-dir", str(run),
                           "--copies", "16", "--starts", "plateau-open", "--hours", "1"],
                          env=dict(os.environ, BOTW_PYTHON=sys.executable, PATH=f"{tmp_path}:{os.environ['PATH']}"),
                          text=True, capture_output=True, timeout=15)
    assert proc.returncode == 2 and "Limits  " in proc.stdout and "--ignore-limits" in proc.stderr
    assert not run.exists()

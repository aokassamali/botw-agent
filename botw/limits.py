"""Capacity of a game box, as seen from inside its container."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


CGROUP = Path("/sys/fs/cgroup")
MEMINFO = Path("/proc/meminfo")
MIB = 1024**2
GIB = 1024**3

# Measured on 2026-12-29. Anonymous game memory plus a shared file-cache
# reserve. Graphics memory is budgeted in decimal GB on the selected GPU.
DRAWN_BYTES = round(4.15 * GIB)
UNDRAWN_BYTES = round(3.75 * GIB)
RESERVE_BYTES = 3 * GIB
DRAWN_GPU_BYTES = 1_000_000_000


def _text(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def _field(path, name):
    for line in _text(path).splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == name and fields[1].isdigit():
            return int(fields[1])


def oom_kills(cgroup=CGROUP):
    """Kernel counter for the whole cgroup, including kills before this run."""
    return _field(Path(cgroup) / "memory.events", "oom_kill")


def gpu_memory(field):
    """One byte count per visible GPU, in nvidia-smi order."""
    try:
        output = subprocess.check_output(["nvidia-smi", f"--query-gpu=memory.{field}",
                                          "--format=csv,noheader,nounits"],
                                         timeout=2, text=True, stderr=subprocess.DEVNULL)
        return [int(mib) * MIB for mib in output.splitlines()] or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class Limits:
    memory_bytes: int | None
    cpu_cores: float | None
    oom_kill: int | None
    gpu_bytes: int | None
    memory_source: str = "cgroup"
    cpu_source: str = "cgroup"

    def capacity(self, draw):
        """Return the copy count and the binding resource. CPU affects throughput only."""
        caps = {}
        if self.memory_bytes is not None:
            free = max(0, self.memory_bytes - RESERVE_BYTES)
            caps["RAM"] = free // (DRAWN_BYTES if draw else UNDRAWN_BYTES)
        if draw and self.gpu_bytes is not None:
            caps["GPU memory"] = self.gpu_bytes // DRAWN_GPU_BYTES
        count = min(caps.values(), default=None)
        return count, " and ".join(name for name, n in caps.items() if n == count)

    def summary(self, draw):
        ram = "unknown" if self.memory_bytes is None else f"{self.memory_bytes / GIB:.1f} GiB ({self.memory_source})"
        cpu = "unknown" if self.cpu_cores is None else f"{self.cpu_cores:g} cores ({self.cpu_source})"
        gpu = "unknown" if self.gpu_bytes is None else f"{self.gpu_bytes // MIB} MiB"
        kills = "unknown" if self.oom_kill is None else self.oom_kill
        count, resource = self.capacity(draw)
        mode = "drawn" if draw else "undrawn"
        fit = f"{mode} capacity unknown" if count is None else f"{count} {mode} copies fit ({resource})"
        if count == 1:
            fit = f"1 {mode} copy fits ({resource})"
        return f"Limits  RAM {ram}  CPU {cpu}  GPU {gpu}  oom_kill {kills}  {fit}"


def read(cgroup=CGROUP, *, meminfo=MEMINFO, gpu=None):
    root = Path(cgroup)
    memory = None
    memory_source = "cgroup"
    for name in ("memory.max", "memory.limit_in_bytes", "memory/memory.limit_in_bytes"):
        raw = _text(root / name)
        # v1 uses a page-rounded LONG_MAX for an unlimited controller.
        if raw.isdigit() and int(raw) < 2**60:
            memory = int(raw)
            break
    if memory is None:
        kib = _field(Path(meminfo), "MemTotal:")
        memory = None if kib is None else kib * 1024
        memory_source = "MemTotal"

    cpu_source = "cgroup"
    try:
        quota, period = map(int, _text(root / "cpu.max").split())
        cores = quota / period if quota > 0 and period > 0 else None
    except ValueError:  # Includes "max PERIOD".
        cores = None
    if cores is None:
        cpu_source = "affinity"
        try:
            cores = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            pass

    cards = gpu_memory("total")
    index = gpu if gpu is not None else 0
    graphics = cards[index] if cards and 0 <= index < len(cards) else None
    return Limits(memory, cores, oom_kills(root), graphics, memory_source, cpu_source)


def copies_that_fit(draw, cgroup=CGROUP, *, meminfo=MEMINFO, gpu=None):
    return read(cgroup, meminfo=meminfo, gpu=gpu).capacity(draw)[0]


def check(copies, draw, *, ignore_limits=False, gpu=None):
    box = read(gpu=gpu)
    print(box.summary(draw), flush=True)
    count, resource = box.capacity(draw)
    if count is not None and copies > count and not ignore_limits:
        raise ValueError(f"Requested {copies} copies, but only {count} fit due to {resource}. "
                         "Use --ignore-limits to override.")
    return box

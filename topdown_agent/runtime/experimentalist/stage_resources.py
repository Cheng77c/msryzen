"""Sample only the stage's launched process tree, without changing its limits."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import psutil

from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io


class StageResources:
    def __init__(self):
        self.started = time.monotonic()
        self.samples = 0
        self.peak_rss = 0
        self.cpu_by_process = {}
        self.io_by_process = {}
        self.measurement_error = None

    def sample(self, pid: int):
        try:
            root = psutil.Process(pid)
            processes = [root, *root.children(recursive=True)]
            rss = 0
            for process in processes:
                try:
                    key = (process.pid, process.create_time())
                    times = process.cpu_times()
                    self.cpu_by_process[key] = times.user + times.system
                    rss += process.memory_info().rss
                    try:
                        io = process.io_counters()
                        self.io_by_process[key] = (io.read_bytes, io.write_bytes)
                    except (AttributeError, psutil.Error):
                        pass
                except psutil.Error:
                    continue
            self.peak_rss = max(self.peak_rss, rss)
            self.samples += 1
        except psutil.Error as exc:
            self.measurement_error = type(exc).__name__

    def write(self, path: Path, *, tool: str, timeout: int, outcome) -> dict:
        wall = time.monotonic() - self.started
        cpu = sum(self.cpu_by_process.values())
        record = {
            "attempt_id": uuid.uuid4().hex,
            "tool": tool, "status": "timeout" if outcome.limit == "WALL" else outcome.reason,
            "timeout_seconds": timeout, "wall_seconds": outcome.wall_seconds,
            "samples": self.samples, "cpu_seconds": cpu if self.samples else None,
            "average_cpu_cores": cpu / wall if wall and self.samples else None,
            "peak_rss_bytes": self.peak_rss or outcome.peak_memory_bytes,
            "read_bytes": sum(v[0] for v in self.io_by_process.values()) if self.io_by_process else None,
            "write_bytes": sum(v[1] for v in self.io_by_process.values()) if self.io_by_process else None,
            "measurement_error": self.measurement_error,
            "resource_assessment": ("Sampled process-tree CPU/RSS/I/O; CPU is a lower bound when short-lived "
                                    "children fall between samples. Compare average CPU cores with requested threads "
                                    "and inspect stage progress before choosing the next action. Limits are unchanged."),
        }
        root, rel = run_io.beneath_loc(path)
        beneath_io.write_text_atomic(root, rel, json.dumps(record, indent=2), mode=0o644)
        return record

"""The misbehaving tool used to test the launcher (winlaunch), in Python.

The same command line as desktop/winbridge/stress (Go), which it replaces on
the test machine: a self-built executable is what Smart App Control may block
(desk-S4C), a script run by the signed python.exe is not. Each process appends
a line to its own file every 100 ms, optionally commits memory at a steady
rate, and starts one child of itself until --depth is used up, so a run is a
three-level tree (tool, child, grandchild) by default.

    python winlaunch_stress.py --out DIR [--depth 2] [--mem-mb-per-sec 0]
        [--mem-max-mb 2048] [--seconds 600] [--exit-code 0] [--stdout-lines 0]
        [--cpu-burn]

--cpu-burn keeps one core busy in every process of the tree (for CPU limits).
--stdout-lines N prints N numbered lines to stdout (tool level only) and, with
--seconds 0, exits with --exit-code right away: the "normal run" case.
An allocation the job refuses is skipped (the process keeps running and
writing), so ending the tree is the launcher's doing.
"""
import argparse
import os
import subprocess
import sys
import threading
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--mem-mb-per-sec", type=int, default=0)
    ap.add_argument("--mem-max-mb", type=int, default=2048)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--exit-code", type=int, default=0)
    ap.add_argument("--stdout-lines", type=int, default=0)
    ap.add_argument("--cpu-burn", default="false", nargs="?", const="true")
    a = ap.parse_args()
    burn = a.cpu_burn == "true"

    if a.level == 0 and a.stdout_lines:
        sys.stdout.buffer.write("".join(f"stress line {i}\n" for i in range(1, a.stdout_lines + 1)).encode())
        sys.stdout.buffer.flush()
    if a.depth > 0:
        try:
            subprocess.Popen([sys.executable, os.path.abspath(__file__), "--out", a.out,
                              "--depth", str(a.depth - 1), "--level", str(a.level + 1),
                              "--mem-mb-per-sec", str(a.mem_mb_per_sec), "--mem-max-mb", str(a.mem_max_mb),
                              "--seconds", repr(a.seconds), f"--cpu-burn={'true' if burn else 'false'}"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            print("stress: start child:", exc, file=sys.stderr)

    name = os.path.join(a.out, f"stress_L{a.level}_{os.getpid()}.log")
    f = open(name, "a", encoding="ascii")
    if burn:
        def spin() -> None:
            x = 0
            while True:
                x = (x * x + 1) & 0xFFFF
        threading.Thread(target=spin, daemon=True).start()
    hoard, held = [], 0
    deadline = time.monotonic() + a.seconds
    n = 0
    while time.monotonic() < deadline:
        f.write(f"L{a.level} pid={os.getpid()} n={n} t={time.time():.3f} held={held}MiB\n")
        f.flush()
        if a.mem_mb_per_sec > 0 and held < a.mem_max_mb:
            size = (a.mem_mb_per_sec << 20) // 10
            try:
                chunk = bytearray(size)
                for i in range(0, size, 4096):
                    chunk[i] = 1          # touch every page so it is really committed
                hoard.append(chunk)
                held += a.mem_mb_per_sec / 10
            except MemoryError:
                pass
        n += 1
        time.sleep(0.1)
    f.close()
    sys.exit(a.exit_code)


if __name__ == "__main__":
    main()

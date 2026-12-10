#!/usr/bin/env python3
"""Capture a scheduler trace (procwatch) and the aquarium's frame times
together, on the same clock, under background CPU load.

  sudo python3 capture.py --name aq_load8 --hold 60
  -> runs/aq_load8/capture/{switch,waking,wakeup,exit}.csv, meta.txt (procwatch)
     frames_epoch.txt  (one line per frame, epoch ms)
     capture.json      (settings)

Needs root (procwatch) and the desktop session (Chromium runs as the user who
called sudo, as in benchmark/aquarium/run_aquarium.py). Keep the machine
otherwise idle.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "benchmark" / "aquarium"))
from run_aquarium import browser_cmd, start, stop, user_env  # noqa: E402

PROCWATCH = ROOT / "procwatch" / "bin" / "procwatch"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hold", type=float, default=60, help="seconds after the first frame")
    ap.add_argument("--fish", type=int, default=1000)
    ap.add_argument("--load-cpus", type=int, default=os.cpu_count())
    ap.add_argument("--load-pct", type=int, default=100)
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--force", action="store_true",
                    help="run even if the machine does not match tools/machine_profile.json")
    a = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("run with sudo (procwatch needs root)")
    if not PROCWATCH.exists():
        sys.exit("build procwatch first: make -C procwatch")
    out = ROOT / "runs" / a.name / "capture"
    if out.exists():
        sys.exit(f"{out} exists: choose another --name")
    out.parent.mkdir(parents=True, exist_ok=True)
    import machine
    machine.begin(out.parent, force=a.force)
    frames = out.parent / f".{a.name}.frames"
    frames.unlink(missing_ok=True)

    prefix, _ = user_env()
    profile = tempfile.mkdtemp(prefix="aquarium-chromium-")
    if prefix:
        shutil.chown(profile, os.environ["SUDO_USER"])
    url = f"http://127.0.0.1:{a.port}/aquarium/aquarium.html?numFish={a.fish}"
    procs = []
    t0 = datetime.now().isoformat(timespec="seconds")
    try:
        # procwatch first, so the browser's start is in the trace too
        pw = subprocess.Popen([str(PROCWATCH), "-o", str(out), "-l", f"critical:{a.name}",
                               "-d", str(int(a.hold + 90))], stdout=subprocess.DEVNULL)
        time.sleep(1)
        procs.append(start([sys.executable, str(HERE / "aq_server.py"), str(a.port), str(frames)], []))
        time.sleep(0.5)
        if a.load_cpus:
            procs.append(start(["stress-ng", "--cpu", str(a.load_cpus), "--cpu-load", str(a.load_pct), "-q"], prefix))
        procs.append(start(browser_cmd(url, profile), prefix))
        deadline = time.time() + 60
        while time.time() < deadline and not (frames.exists() and frames.stat().st_size):
            time.sleep(0.2)
        if not (frames.exists() and frames.stat().st_size):
            sys.exit("no frame within 60 s: did the page load?")
        print(f"first frame; recording {a.hold:.0f} s", flush=True)
        time.sleep(a.hold)
    finally:
        for p in reversed(procs):
            stop(p)
        shutil.rmtree(profile, ignore_errors=True)
        if 'pw' in locals() and pw.poll() is None:
            pw.send_signal(2)   # SIGINT: procwatch flushes and writes meta.txt
            pw.wait(timeout=30)
    machine.end(out.parent)
    time.sleep(0.5)
    shutil.move(frames, out / "frames_epoch.txt")
    (out / "capture.json").write_text(json.dumps(
        {"started": t0, "hold_s": a.hold, "fish": a.fish, "load_cpus": a.load_cpus,
         "load_pct": a.load_pct, "url": url}, indent=1))
    if os.environ.get("SUDO_USER"):
        for p in [out.parent, out, *out.iterdir()]:
            shutil.chown(p, os.environ["SUDO_USER"])
    n = sum(1 for _ in open(out / "frames_epoch.txt"))
    print(f"done: {out} ({n} frames)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""WebGL Aquarium frame-rate benchmark, with a CPU load in the background.

    python3 run_aquarium.py --name eevdf [--runs 3]        # measure
    python3 run_aquarium.py --hold 60                       # just run it (for procwatch)

Each run: start the CPU load (stress-ng), open the aquarium in a fresh
Chromium window, skip --warmup seconds, then record every frame for
--duration seconds. Frame timing comes from the page itself (fpslog.js via
server.py), so no screen capture or manual reading is involved.

Chromium is started with vsync and its frame-rate limit off, so the frame rate
is not capped at the screen's 60 Hz and every scheduler difference shows.

Writes to runs/<name>/ (at the repository root):
  aquarium.csv            one row per run: average fps, median and p99 frame
                          time (ms), "1 % low" fps (1000 / p99 frame time),
                          % of frames slower than 33.3 ms (a visible stutter
                          at 30 fps), frame count
  aquarium_frames/runN.txt  every frame time of run N (ms), for plots

Can run as root: the browser and the load then run as
the user who called sudo, in their desktop session.
"""
import argparse
import csv
import os
import pwd
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "runs"


def user_env():
    """Command prefix and environment to run GUI programs as the desktop user."""
    # sudo (and sudo -u, as used by procwatch/capture_workloads.sh) drops the
    # desktop session variables, so they are rebuilt from /run/user/<uid>.
    root = os.geteuid() == 0
    if root:
        user = os.environ.get("SUDO_USER")
        if not user:
            sys.exit("as root, run through sudo so the desktop user is known")
        pw = pwd.getpwnam(user)
        env = {"HOME": pw.pw_dir, "USER": user, "PATH": "/usr/local/bin:/usr/bin:/bin"}
    else:
        pw = pwd.getpwuid(os.geteuid())
        env = dict(os.environ)
    rt = f"/run/user/{pw.pw_uid}"
    env.setdefault("XDG_RUNTIME_DIR", rt)
    env.setdefault("DISPLAY", os.environ.get("DISPLAY", ":0"))
    sockets = sorted(p.name for p in Path(rt).glob("wayland-[0-9]"))
    if sockets:
        env.setdefault("WAYLAND_DISPLAY", sockets[0])
        env.setdefault("XDG_SESSION_TYPE", "wayland")   # Chromium picks Wayland from this
    if Path(rt, "bus").exists():
        env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={rt}/bus")
    if not root:
        os.environ.update(env)
        return [], env
    return ["sudo", "-u", pw.pw_name, "env"] + [f"{k}={v}" for k, v in env.items()], env


def browser_cmd(url, profile):
    exe = shutil.which("chromium") or shutil.which("google-chrome-stable")
    if not exe:
        sys.exit("chromium not found")
    return [exe, f"--user-data-dir={profile}", "--no-first-run",
            "--no-default-browser-check", "--password-store=basic",
            "--ozone-platform-hint=auto",
            "--disable-gpu-vsync", "--disable-frame-rate-limit",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--window-size=1280,720", "--window-position=0,0", f"--app={url}"]


def start(cmd, prefix):
    return subprocess.Popen(prefix + cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)


def stop(p):
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def session(args, seconds, frames_file):
    """Run load + server + browser for `seconds`; frames go to frames_file."""
    prefix, _ = user_env()
    profile = tempfile.mkdtemp(prefix="aquarium-chromium-")
    if prefix:
        shutil.chown(profile, os.environ["SUDO_USER"])
    url = f"http://127.0.0.1:{args.port}/aquarium/aquarium.html?numFish={args.fish}"
    procs = []
    try:
        procs.append(start([sys.executable, str(HERE / "server.py"), "--port",
                            str(args.port), "--frames", str(frames_file)], []))
        time.sleep(0.5)
        if args.load_cpus:
            procs.append(start(["stress-ng", "--cpu", str(args.load_cpus),
                                "--cpu-load", str(args.load_pct), "-q"], prefix))
        procs.append(start(browser_cmd(url, profile), prefix))
        # under heavy load the page can take a while to show its first frame:
        # count the time from there
        deadline = time.time() + 60
        while time.time() < deadline and not (frames_file.exists() and frames_file.stat().st_size):
            time.sleep(0.2)
        time.sleep(seconds)
    finally:
        for p in reversed(procs):
            stop(p)
        shutil.rmtree(profile, ignore_errors=True)


def analyse(frames_file, warmup, duration):
    t = sorted(float(x) for x in open(frames_file) if x.strip()) if frames_file.exists() else []
    if len(t) < 10:
        sys.exit(f"only {len(t)} frames recorded: did the page load? (check the browser)")
    lo = t[0] + warmup * 1000
    win = [x for x in t if lo <= x <= lo + duration * 1000]
    if len(win) < 2 or win[-1] - t[0] < (warmup + duration) * 1000 * 0.95:
        sys.exit("the recording is shorter than warmup + duration")
    ft = [b - a for a, b in zip(win, win[1:])]
    q = statistics.quantiles(ft, n=100)
    return {
        "fps_avg": (len(win) - 1) / ((win[-1] - win[0]) / 1000),
        "frametime_p50_ms": statistics.median(ft),
        "frametime_p99_ms": q[98],
        "low1_fps": 1000 / q[98],
        "stutter_pct": 100 * sum(x > 1000 / 30 for x in ft) / len(ft),
        "frames": len(ft),
    }, ft


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", help="runs/<name>/ to write to")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=float, default=10, help="seconds ignored at the start")
    ap.add_argument("--duration", type=float, default=30, help="seconds measured")
    ap.add_argument("--fish", type=int, default=1000)
    ap.add_argument("--load-cpus", type=int, default=os.cpu_count(),
                    help="stress-ng --cpu workers in the background (0: no load)")
    ap.add_argument("--load-pct", type=int, default=100, help="stress-ng --cpu-load")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--hold", type=float, help="just run for this many seconds, measure nothing")
    ap.add_argument("--force", action="store_true",
                    help="run even if the machine does not match tools/machine_profile.json")
    args = ap.parse_args()
    if not (HERE / "site/aquarium/aquarium.html").exists():
        sys.exit("run aquarium/fetch.sh first")

    if args.hold:
        with tempfile.NamedTemporaryFile() as f:
            session(args, args.hold, Path(f.name))
        return
    if not args.name:
        sys.exit("--name is required (or --hold)")

    out = RESULTS / args.name
    (out / "aquarium_frames").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE.parent.parent / "tools"))
    import machine
    machine.begin(out, force=args.force)
    rows = []
    for run in range(1, args.runs + 1):
        # every repetition starts from the same thermal state
        gate_wait_s, temp_start_c = machine.temperature_gate()
        frames = out / "aquarium_frames" / f"run{run}.raw"
        frames.unlink(missing_ok=True)
        print(f"[{args.name}] aquarium run {run}/{args.runs} "
              f"({args.fish} fish, {args.load_cpus} CPU workers at {args.load_pct} %)", flush=True)
        session(args, args.warmup + args.duration + 3, frames)
        m, ft = analyse(frames, args.warmup, args.duration)
        frames.unlink()
        (out / "aquarium_frames" / f"run{run}.txt").write_text("".join(f"{x:.3f}\n" for x in ft))
        rows.append({"run": run, "timestamp": datetime.now().isoformat(timespec="seconds"),
                     "fish": args.fish, "load_cpus": args.load_cpus, "load_pct": args.load_pct,
                     "temp_start_c": temp_start_c, "gate_wait_s": gate_wait_s,
                     **{k: round(v, 3) for k, v in m.items()}})
        print("   " + "  ".join(f"{k} {v:.2f}" for k, v in m.items()), flush=True)
        time.sleep(3)

    with open(out / "aquarium.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    machine.end(out)
    mean = {k: statistics.mean(r[k] for r in rows) for k in ("fps_avg", "low1_fps", "stutter_pct")}
    print(f"[{args.name}] mean fps {mean['fps_avg']:.1f}, 1 % low {mean['low1_fps']:.1f}, "
          f"stutter {mean['stutter_pct']:.2f} % -> {out / 'aquarium.csv'}")


if __name__ == "__main__":
    main()

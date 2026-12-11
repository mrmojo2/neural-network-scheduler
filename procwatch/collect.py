#!/usr/bin/env python3
"""Collect the training dataset of experiments/00-dataset.md.

    sudo python3 procwatch/collect.py --pilot            # each family alone, once
    sudo python3 procwatch/collect.py --pilot 2 --only io,interactive   # a later pilot round
    sudo python3 procwatch/collect.py --block 1          # 18 captures, shuffled
    sudo python3 procwatch/collect.py --block 5          # + every family at 150 %, + mixed
    sudo python3 procwatch/collect.py --block 1 --only compile:100   # one cell
    sudo python3 procwatch/collect.py --desktop 300      # you use the desktop (test only)
    python3 procwatch/collect.py --block 1 --dry-run     # print the order, run nothing

Run procwatch/collect_prep.sh once first. A block can be stopped and started
again: cells that already have an accepted capture are skipped, and a
rejected cell is captured again under a new id (<id>-r2, ...), the rejected
one kept.

One capture, runs/dataset-v1/<id>/:
  1. restore the compile tree (compile, mixed), drop the page cache;
  2. tools/machine.py begin: profile check, temperature gate -> system.json;
  3. procwatch, then the background (stress-ng --cpu K), then the foreground,
     all but procwatch as the user who called sudo;
  4. DURATION s from the foreground's start; stop foreground, background,
     procwatch (every process of each session);
  5. machine.py end; accept or reject; compress the CSVs (zstd);
     config.json: everything about the capture, and the PID of every process
     started, by role (features.py follows the process tree from them).
"""
from __future__ import annotations

import argparse
import json
import os
import pwd
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "benchmark" / "aquarium"))
import machine  # noqa: E402
from run_aquarium import browser_cmd, user_env  # noqa: E402

PROCWATCH = ROOT / "procwatch" / "bin" / "procwatch"
PERIODIC = ROOT / "benchmark" / "workloads" / "bin" / "periodic"
AQUARIUM = ROOT / "benchmark" / "aquarium"
WORK = ROOT / "work"
DATASET = "dataset-v1"

DURATION = 90                      # seconds per capture, from the foreground's start
FAMILIES = ["periodic", "request-response", "compile", "message-passing", "io", "interactive"]
TRAIN_LEVELS = [50, 100, 200]
TEST_LEVEL = 150
# Always-busy stress-ng workers per level, for a foreground of about 2 CPUs:
# (foreground 2 + K) / 8 CPUs = level.
K = {50: 2, 100: 6, 150: 10, 200: 14}

# Foreground parameters, sized to about 2 CPUs. Set from the pilot and
# recorded in experiments/00-dataset.md; every capture copies them into
# config.json. Pilot 1 (runs/dataset-v1-pilot, foreground CPUs): periodic
# 1.74, compile 1.69 (kept); request-response 3.66 at 10000 rps, message-
# passing 0.97, io 0.48 with 4 jobs, interactive 3.26 uncapped (changed).
# Pilot 2: message-passing 1.55, interactive 0.97 at 59 fps (kept); io 1.59
# with 16 jobs but procwatch dropped events (152k switches/s); schbench 3.63
# at only 493 rps: its default request (5 operations, 256 KB) is ~8 ms of
# CPU, so 4 workers were saturated whatever -R said. Now ~0.6 ms requests
# (-n 2 -F 64), 8 workers, 4000 rps asked (~3000 reached): 1.85 CPUs alone.
PARAMS = {
    "periodic_threads": 4, "periodic_util": 1.5,
    "schbench_message_threads": 2, "schbench_workers": 4, "schbench_rps": 4000,
    "schbench_operations": 2, "schbench_footprint_kb": 64,
    "make_jobs": 2,
    "messaging_groups": 1, "messaging_loops": 40, "pipe_loops": 20000, "messaging_pause_s": 0.05,
    "fio_jobs": 8,
    "aquarium_fish": 1000, "aquarium_vsync": True,
}
PORT = 8125
# procwatch's reader runs at this nice (fair class). At nice 0 it was starved
# in b1-io-200 (14 stress-ng workers + 8 fio jobs on 8 CPUs) and dropped 5.3M
# events at ~80k switches/s, while b1-io-50 recorded 107k/s with none.
# From block 1's re-capture on (deviation in experiments/00-dataset.md).
PROCWATCH_NICE = -10


# ---------------------------------------------------------------------------
# foreground workloads: lists of (name, command, working directory)
# ---------------------------------------------------------------------------

def fg_periodic(seed, d, out):
    p = PARAMS
    return [("periodic", [str(PERIODIC), "-t", str(p["periodic_threads"]), "-u",
                          str(p["periodic_util"]), "-d", str(d), "-s", str(seed)], None),
            ("mpv", ["mpv", "--no-config", "--really-quiet", "--vo=null", "--ao=null",
                     "--hwdec=no", "--loop-file=inf", str(WORK / "testsrc2-1080p30.mkv")], None)]


def fg_request_response(seed, d, out):
    p = PARAMS
    return [("schbench", ["schbench", "-m", str(p["schbench_message_threads"]),
                          "-t", str(p["schbench_workers"]), "-R", str(p["schbench_rps"]),
                          "-n", str(p["schbench_operations"]), "-F", str(p["schbench_footprint_kb"]),
                          "-r", str(d)], None)]


def fg_compile(seed, d, out):
    return [("make", ["make", f"-j{PARAMS['make_jobs']}", "-k"], WORK / "binutils-build")]


def fg_message_passing(seed, d, out):
    p = PARAMS
    loop = (f"end=$((SECONDS+{d})); while ((SECONDS<end)); do "
            f"perf bench sched messaging -t -g {p['messaging_groups']} -l {p['messaging_loops']} >/dev/null; "
            f"perf bench sched pipe -l {p['pipe_loops']} >/dev/null; "
            f"sleep {p['messaging_pause_s']}; done")
    return [("perf-bench", ["bash", "-c", loop], None)]


def fg_io(seed, d, out):
    return [("fio", ["fio", "--name=randread", f"--filename={WORK / 'fio.dat'}", "--rw=randread",
                     "--bs=4k", "--direct=1", "--ioengine=psync", f"--numjobs={PARAMS['fio_jobs']}",
                     "--time_based", f"--runtime={d}", "--group_reporting",
                     f"--randseed={seed}", "--output-format=json", f"--output={out / 'fio.json'}"],
             None)]


def fg_interactive(seed, d, out):
    url = f"http://127.0.0.1:{PORT}/aquarium/aquarium.html?numFish={PARAMS['aquarium_fish']}"
    cmd = browser_cmd(url, str(out / ".chromium-profile"))
    if PARAMS["aquarium_vsync"]:
        # As a browser normally runs: frames paced by the display (60 Hz).
        # Uncapped (the frame-rate benchmark's setting) it takes every free CPU
        # (3.26 CPUs alone in pilot 1), so it cannot be held near 2 CPUs.
        cmd = [c for c in cmd if c not in ("--disable-gpu-vsync", "--disable-frame-rate-limit")]
    return [("aquarium-server", [sys.executable, str(AQUARIUM / "server.py"), "--port", str(PORT),
                                 "--frames", str(out / "aquarium_frames.txt")], None),
            ("chromium", cmd, None)]


FOREGROUND = {
    "periodic": fg_periodic, "request-response": fg_request_response, "compile": fg_compile,
    "message-passing": fg_message_passing, "io": fg_io, "interactive": fg_interactive,
}
MIXED = ["compile", "request-response", "interactive"]   # all at once, no stress-ng


def foreground(family, seed, d, out):
    fams = MIXED if family == "mixed" else [family]
    return [spec for f in fams for spec in FOREGROUND[f](seed, d, out)]


# ---------------------------------------------------------------------------
# processes
# ---------------------------------------------------------------------------

class User:
    """The desktop user who called sudo: workloads run as them."""

    def __init__(self):
        name = os.environ.get("SUDO_USER") or pwd.getpwuid(os.getuid()).pw_name
        pw = pwd.getpwnam(name)
        self.name, self.uid, self.gid = name, pw.pw_uid, pw.pw_gid
        self.groups = os.getgrouplist(name, pw.pw_gid)
        _, self.env = user_env()

    def popen(self, cmd, cwd=None, log=None):
        kw = {}
        if os.geteuid() == 0:
            kw = dict(user=self.uid, group=self.gid, extra_groups=self.groups)
        return subprocess.Popen(cmd, cwd=cwd, env=self.env, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=log or subprocess.DEVNULL, **kw)

    def run(self, cmd, cwd=None):
        p = self.popen(cmd, cwd=cwd, log=None)
        if p.wait() != 0:
            sys.exit(f"failed: {' '.join(map(str, cmd))}")

    def chown(self, path):
        if os.geteuid() == 0:
            os.chown(path, self.uid, self.gid)


def session_pids(sid):
    pids = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()
        if int(fields[3]) == sid:              # field 6 of /proc/pid/stat: session id
            pids.append(int(d.name))
    return pids


def kill_session(p):
    """Stop every process of the session p leads (children included)."""
    for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        pids = session_pids(p.pid)
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        t = time.time() + wait
        while time.time() < t and session_pids(p.pid):
            time.sleep(0.1)
    try:
        p.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------------------
# one capture
# ---------------------------------------------------------------------------

def versions():
    def first_line(cmd):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return (out.stdout or out.stderr).strip().splitlines()[0]
        except (OSError, IndexError, subprocess.TimeoutExpired):
            return None
    return {"stress-ng": first_line(["stress-ng", "--version"]),
            "perf": first_line(["perf", "--version"]),
            "fio": first_line(["fio", "--version"]),
            "mpv": first_line(["mpv", "--version"]),
            "chromium": first_line(["chromium", "--version"]),
            "schbench": shutil.which("schbench"),
            "gcc": first_line(["gcc", "--version"])}


def read_meta(path):
    return dict(l.split("=", 1) for l in path.read_text().splitlines() if "=" in l)


def capture(cid, out_root, family, level, k, user, force, extra):
    out = out_root / cid
    out.mkdir(parents=True)
    user.chown(out)
    seed = zlib.crc32(cid.encode())
    log_dir = out / "logs"
    log_dir.mkdir()
    user.chown(log_dir)

    # 1. a fixed starting state
    fams = MIXED if family == "mixed" else [family]
    if "compile" in fams:
        user.run(["bash", "-c", f"rm -rf '{WORK}/binutils-build' && "
                                f"cp -a '{WORK}/binutils-configured' '{WORK}/binutils-build'"])
    os.sync()
    Path("/proc/sys/vm/drop_caches").write_text("3")

    # 2. the machine (nothing is left behind if it refuses to start)
    try:
        machine.begin(out, force=force)
    except SystemExit:
        shutil.rmtree(out, ignore_errors=True)
        raise

    config = {"id": cid, "dataset": out_root.name, "family": family, "level": level,
              "stress_workers": k, "seed": seed, "duration_s": DURATION, **extra,
              "params": PARAMS, "versions": versions(),
              "binutils_src_sha256": (WORK / "binutils-src.sha256").read_text().strip()
              if (WORK / "binutils-src.sha256").exists() else None,
              "started": datetime.now().isoformat(timespec="seconds"), "status": "running",
              "procwatch_nice": PROCWATCH_NICE}
    write_config(out, config, user)

    # 3. procwatch, background, foreground
    procs, fg, bg = [], [], []
    pw_dir = out / "procwatch"
    pw = subprocess.Popen([str(PROCWATCH), "-o", str(pw_dir), "-l", cid,
                           "-d", str(DURATION + 120)], stdout=subprocess.DEVNULL,
                          preexec_fn=lambda: os.nice(PROCWATCH_NICE))
    time.sleep(1)
    early = []
    try:
        if k:
            p = user.popen(["stress-ng", "--cpu", str(k), "-q", "--timeout", f"{DURATION + 30}s"],
                           log=open(log_dir / "stress-ng.log", "w"))
            procs.append(p)
            bg.append({"name": "stress-ng", "pid": p.pid, "cmd": p.args})
        t0 = time.time()
        for name, cmd, cwd in foreground(family, seed, DURATION + 10, out):
            p = user.popen(cmd, cwd=cwd, log=open(log_dir / f"{name}.log", "w"))
            procs.append(p)
            fg.append({"name": name, "pid": p.pid, "cmd": [str(c) for c in p.args],
                       "cwd": str(cwd) if cwd else None, "_p": p})
            time.sleep(0.5 if name == "aquarium-server" else 0)
        time.sleep(max(0.0, DURATION - (time.time() - t0)))
        early = [f["name"] for f in fg if f["_p"].poll() is not None]
    finally:
        for p in reversed(procs):
            kill_session(p)
        if pw.poll() is None:
            pw.send_signal(signal.SIGINT)    # procwatch flushes and writes meta.txt
            pw.wait(timeout=60)
        shutil.rmtree(out / ".chromium-profile", ignore_errors=True)

    # 5. the machine, the verdict, compression
    sysinfo = machine.end(out)
    meta = read_meta(pw_dir / "meta.txt")
    reasons = []
    dropped = sum(int(v) for key, v in meta.items() if key.startswith("dropped_"))
    if dropped or int(meta.get("malformed", 0)):
        reasons.append(f"procwatch dropped {dropped} events")
    if sysinfo["check"]["forced"]:
        reasons.append("machine check forced: " + "; ".join(sysinfo["check"]["failures"]))
    if sysinfo.get("throttled"):
        reasons.append("the CPU throttled")
    if sysinfo.get("changed_during_run"):
        reasons.append("machine state changed: " + ", ".join(sysinfo["changed_during_run"]))
    if early:
        reasons.append("foreground exited early: " + ", ".join(early))
    for f in fg:
        del f["_p"]
    config.update({"foreground": fg, "background": bg,
                   "ended": datetime.now().isoformat(timespec="seconds"),
                   "procwatch": {k2: meta.get(k2) for k2 in ("duration_s", "events_switch",
                                                            "events_waking", "events_wakeup")},
                   "status": "rejected" if reasons else "accepted", "reasons": reasons})
    for csv in sorted(pw_dir.glob("*.csv")):
        subprocess.run(["zstd", "-q", "--rm", "-T0", str(csv)], check=True)
        user.chown(csv.with_suffix(".csv.zst"))
    write_config(out, config, user)
    size = sum(f.stat().st_size for f in pw_dir.iterdir()) / 2**20
    print(f"   {config['status']}{': ' + '; '.join(reasons) if reasons else ''} "
          f"({meta.get('events_switch')} switches, {size:.0f} MiB compressed)", flush=True)
    return config["status"] == "accepted"


def write_config(out, config, user):
    path = out / "config.json"
    path.write_text(json.dumps(config, indent=1, default=str) + "\n")
    user.chown(path)


# ---------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------

def block_cells(block):
    """The shuffled cells of one block: (family, level). Block 5 adds the
    test-only cells (every family at 150 %, the mixed capture)."""
    cells = [(f, lv) for f in FAMILIES for lv in TRAIN_LEVELS]
    if block == 5:
        cells += [(f, TEST_LEVEL) for f in FAMILIES] + [("mixed", None)]
    random.Random(1000 + block).shuffle(cells)
    return cells


def cell_id(block, family, level):
    return f"b{block}-{family}-{level if level is not None else 'nobg'}"


def next_attempt(out_root, base):
    """(id to use, or None if an accepted capture exists)."""
    n = 1
    while True:
        cid = base if n == 1 else f"{base}-r{n}"
        cfg = out_root / cid / "config.json"
        if not (out_root / cid).exists():
            return cid
        if cfg.exists() and json.loads(cfg.read_text()).get("status") == "accepted":
            return None
        n += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--block", type=int, choices=range(1, 6))
    g.add_argument("--pilot", type=int, nargs="?", const=1, metavar="ROUND",
                   help="each family alone (no background), once; ROUND (default 1) after "
                        "changing parameters")
    g.add_argument("--desktop", type=int, metavar="SECONDS",
                   help="record while you use the desktop (test only)")
    ap.add_argument("--only", help="cells, comma-separated: FAMILY:LEVEL (with --block) "
                                   "or FAMILY (with --pilot)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--force", action="store_true",
                    help="run even if the machine check fails (the capture is then rejected)")
    a = ap.parse_args()

    if a.pilot:
        out_root = ROOT / "runs" / f"{DATASET}-pilot"
        cells = [(f, None) for f in FAMILIES]
        if a.only:
            want = a.only.split(",")
            if set(want) - set(FAMILIES):
                sys.exit(f"unknown families: {set(want) - set(FAMILIES)}")
            cells = [c for c in cells if c[0] in want]
        tag = "pilot" if a.pilot == 1 else f"pilot{a.pilot}"
        plan = [(f"{tag}-{f}", f, lv, 0, {"block": None, "role": "pilot", "pilot_round": a.pilot})
                for f, lv in cells]
    elif a.desktop:
        out_root = ROOT / "runs" / DATASET
        plan = [("desktop", "desktop", None, 0, {"block": 5, "role": "test-desktop"})]
    else:
        out_root = ROOT / "runs" / DATASET
        cells = block_cells(a.block)
        order = [cell_id(a.block, f, lv) for f, lv in cells]
        if a.only:
            want = a.only.split(",")
            cells = [c for c in cells if f"{c[0]}:{c[1]}" in want]
            if len(cells) != len(want):
                sys.exit(f"not all of {a.only} are cells of block {a.block}")
        plan = []
        for i, (f, lv) in enumerate(cells):
            role = ("train" if a.block <= 3 else "val" if a.block == 4 else "test")
            if lv == TEST_LEVEL or f == "mixed":
                role = "test-unseen"
            plan.append((cell_id(a.block, f, lv), f, lv, K.get(lv, 0),
                         {"block": a.block, "role": role,
                          "order_index": order.index(cell_id(a.block, f, lv)), "order": order}))

    print(f"{len(plan)} captures of {DURATION} s -> {out_root}")
    for cid, f, lv, k, x in plan:
        print(f"  {cid:32} family {f:17} level {str(lv) + ' %' if lv else '-':6} "
              f"stress-ng workers {k:2}  ({x['role']})")
    if a.dry_run:
        return 0
    if os.geteuid() != 0:
        sys.exit("run with sudo (procwatch, dropping the page cache)")
    for need in (PROCWATCH, PERIODIC, WORK / "binutils-configured", WORK / "fio.dat",
                 WORK / "testsrc2-1080p30.mkv", AQUARIUM / "site/aquarium/aquarium.html"):
        if not need.exists():
            sys.exit(f"missing {need}: run procwatch/collect_prep.sh")

    user = User()
    out_root.mkdir(parents=True, exist_ok=True)
    user.chown(out_root)
    results = {}
    for n, (base, f, lv, k, x) in enumerate(plan, 1):
        cid = next_attempt(out_root, base)
        if cid is None:
            print(f"[{n}/{len(plan)}] {base}: already accepted, skipped", flush=True)
            continue
        print(f"[{n}/{len(plan)}] {cid}", flush=True)
        if f == "desktop":
            results[cid] = desktop_capture(cid, out_root, a.desktop, user, a.force, x)
        else:
            results[cid] = capture(cid, out_root, f, lv, k, user, a.force, x)
    bad = [c for c, ok in results.items() if not ok]
    print(f"done: {len(results) - len(bad)} accepted, {len(bad)} rejected"
          + (f" ({', '.join(bad)}): run the same command again to re-capture them" if bad else ""))
    return 1 if bad else 0


def desktop_capture(cid, out_root, seconds, user, force, extra):
    """procwatch only, while the user works normally."""
    global DURATION
    saved, DURATION = DURATION, seconds
    try:
        print(f"   recording {seconds} s: use the desktop as you normally would", flush=True)
        return capture(cid, out_root, "desktop", None, 0, user, force, extra)
    finally:
        DURATION = saved


FOREGROUND["desktop"] = lambda seed, d, out: []


if __name__ == "__main__":
    sys.exit(main())

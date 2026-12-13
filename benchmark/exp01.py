#!/usr/bin/env python3
"""Experiment 01, first round: EEVDF with the default request (A), the module
in dry run (A'), BurstNet's requests (B) and a constant 0.25 ms (C).
Plan: experiments/01-burstnet-vs-default.md.

    sudo python3 benchmark/exp01.py --block 1          # one block (32 runs)
    sudo python3 benchmark/exp01.py --all              # blocks 1-5, resumable
    sudo python3 benchmark/exp01.py --block 1 --only schbench:200
    sudo python3 benchmark/exp01.py --block 1 --dry-run

A block runs every cell (benchmark x load level) once, cells in a shuffled
order, and each cell's four treatments back to back in a shuffled order
(Random(2000 + block)). A run that is already accepted is skipped, so the
same command resumes after an error or a power cut. Each run: a fixed
starting state, the machine check and temperature gate (module not loaded),
the module loaded with the treatment's parameters, 5 s to settle,
stress-ng, the benchmark, then everything stopped and the module unloaded.

Writes runs/exp01-r1/<run>/: config.json, system.json, metrics.json, logs/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "procwatch"), str(ROOT / "benchmark" / "aquarium")]
import machine  # noqa: E402
from collect import PARAMS, PERIODIC, WORK, AQUARIUM, K, User, kill_session, versions  # noqa: E402
from run_aquarium import analyse, browser_cmd  # noqa: E402

OUT = ROOT / "runs" / "exp01-r1"
KMOD = ROOT / "scheds" / "burstnet_kmod"
MODEL = "dataset-v1"
BLOCKS = 5
LEVELS = [100, 200]
BENCHMARKS = ["schbench", "aquarium", "periodic", "compile"]
# Treatment -> module parameters (None: module not loaded).
TREATMENTS = {"A": None, "Ap": ["dry_run=1"], "B": [], "C": ["min_us=250", "max_us=250"]}
SETTLE_S = 5
MEASURE_S = 30
PORT = 8126
SCHBENCH = ["-m", "2", "-t", "4", "-R", "2000", "-n", "2", "-F", "64"]   # see the plan
COMPILE_TARGET = "all-bfd"     # fixed in the pilot (plan, step 3)
COMPILE_TIMEOUT_S = 900
PRIMARY = {"schbench": "request_latency_p99_us", "aquarium": "frametime_p99_ms",
           "periodic": "wake_lateness_p99_us", "compile": "wall_s"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def popen(user, cmd, cwd=None, stdout=None, stderr=None):
    kw = {}
    if os.geteuid() == 0:
        kw = dict(user=user.uid, group=user.gid, extra_groups=user.groups)
    return subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=user.env, start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=stdout or subprocess.DEVNULL,
                            stderr=stderr or subprocess.DEVNULL, **kw)


def ctxt():
    for line in open("/proc/stat"):
        if line.startswith("ctxt "):
            return int(line.split()[1])
    return 0


def session_cpu_s(sid):
    """CPU seconds (user + system) of the live processes of a session."""
    tck, total = os.sysconf("SC_CLK_TCK"), 0
    for d in Path("/proc").glob("[0-9]*"):
        try:
            st = (d / "stat").read_text()
        except OSError:
            continue
        f = st[st.rindex(")") + 2:].split()
        if int(f[3]) == sid:
            total += int(f[11]) + int(f[12])
    return total / tck


def module_loaded():
    return Path("/sys/module/burstnet").exists()


def module_stats():
    try:
        kv = Path("/sys/module/burstnet/parameters/stats").read_text().split()
    except OSError:
        return None
    num = lambda k: int(kv[kv.index(k) + 1])  # noqa: E731
    i = kv.index("requests")
    return {"predictions": num("predictions"), "set_at_waking": num("set_at_waking"),
            "set_at_switch": num("set_at_switch"), "inference_ns_total": num("inference_ns_total"),
            "requests_lt0.5_lt2_lt6_ge6ms": [int(x) for x in kv[i + 2:i + 6]]}


def load_module(params):
    env = dict(os.environ, BURSTNET_MODEL=MODEL)
    subprocess.run([str(KMOD / "burstnet.sh"), "load", *params], env=env, check=True,
                   stdout=subprocess.DEVNULL)
    if not module_loaded():
        sys.exit("burstnet did not load")


def unload_module():
    if module_loaded():
        subprocess.run([str(KMOD / "burstnet.sh"), "unload"], check=False, stdout=subprocess.DEVNULL)
    if module_loaded():
        sys.exit("burstnet is still loaded: unload it by hand before anything else")


# ---------------------------------------------------------------------------
# benchmarks: start(...) -> processes; result(...) -> metrics
# ---------------------------------------------------------------------------

def bench_schbench(user, out, seed, log, procs):
    p = popen(user, ["schbench", *SCHBENCH, "-w", str(SETTLE_S), "-r", str(SETTLE_S + MEASURE_S),
                     "-j", out / "schbench.json"], stdout=log, stderr=log)
    procs.append(p)
    p.wait(timeout=SETTLE_S + MEASURE_S + 60)
    d = json.loads((out / "schbench.json").read_text())["int"]
    return {"request_latency_p50_us": d["request_latency_pct50.0"],
                 "request_latency_p99_us": d["request_latency_pct99.0"],
                 "request_latency_p999_us": d["request_latency_pct99.9"],
                 "rps_p50": d["rps_pct50.0"],
                 "wakeup_latency_p99_us": d["wakeup_latency_pct99.0"]}   # recorded, not used


def bench_aquarium(user, out, seed, log, procs):
    frames = out / "aquarium_frames.txt"
    url = f"http://127.0.0.1:{PORT}/aquarium/aquarium.html?numFish={PARAMS['aquarium_fish']}"
    srv = popen(user, [sys.executable, AQUARIUM / "server.py", "--port", PORT, "--frames", frames],
                stdout=log, stderr=log)
    procs.append(srv)
    time.sleep(0.5)
    br = popen(user, browser_cmd(url, str(out / ".chromium-profile")), stdout=log, stderr=log)
    procs.append(br)
    t0 = time.time()       # uncapped (vsync off), as the frame-rate benchmark
    while time.time() - t0 < 30 and not (frames.exists() and frames.stat().st_size):
        time.sleep(0.2)
    time.sleep(SETTLE_S + MEASURE_S + 3)
    for p in (br, srv):
        kill_session(p)
    shutil.rmtree(out / ".chromium-profile", ignore_errors=True)
    try:
        m, _ = analyse(frames, SETTLE_S, MEASURE_S)
    except SystemExit as e:
        raise RuntimeError(f"aquarium: {e}")
    return {"frametime_p99_ms": m["frametime_p99_ms"], "fps_avg": m["fps_avg"],
                   "frametime_p50_ms": m.get("frametime_p50_ms"),
                   "stutter_pct": m.get("stutter_pct"), "frames": m["frames"]}


def bench_periodic(user, out, seed, log, procs):
    res = out / "periodic.json"
    p = popen(user, [PERIODIC, "-t", PARAMS["periodic_threads"], "-u", PARAMS["periodic_util"],
                     "-d", MEASURE_S, "-s", seed, "-r"], stdout=open(res, "w"), stderr=log)
    procs.append(p)
    p.wait(timeout=MEASURE_S + 60)
    d = json.loads(res.read_text())
    w = d["wake_lateness_us"]
    return {"wake_lateness_p50_us": w["p50"], "wake_lateness_p99_us": w["p99"],
                 "wake_lateness_p999_us": w["p999"], "missed_share": d["missed_share"],
                 "periods": d["periods"]}


def bench_compile(user, out, seed, log, procs):
    t0 = time.monotonic()
    p = popen(user, ["make", f"-j{PARAMS['make_jobs']}", COMPILE_TARGET],
              cwd=WORK / "binutils-build", stdout=log, stderr=log)
    procs.append(p)
    try:
        rc = p.wait(timeout=COMPILE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        kill_session(p)
        raise RuntimeError(f"compile: still running after {COMPILE_TIMEOUT_S} s")
    if rc:
        raise RuntimeError(f"compile: make exited {rc}")
    return {"wall_s": round(time.monotonic() - t0, 3)}


BENCH = {"schbench": bench_schbench, "aquarium": bench_aquarium,
         "periodic": bench_periodic, "compile": bench_compile}


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------

def run(rid, block, bench, level, treatment, user, force):
    out = OUT / rid
    if out.exists():
        shutil.rmtree(out)        # an attempt cut off without a verdict (next_id)
    out.mkdir(parents=True)
    user.chown(out)
    (out / "logs").mkdir()
    user.chown(out / "logs")
    seed = zlib.crc32(f"b{block}-{bench}-{level}".encode())   # the same for a cell's treatments
    k = K[level]

    if bench == "compile":
        user.run(["bash", "-c", f"rm -rf '{WORK}/binutils-build' && "
                                f"cp -a '{WORK}/binutils-configured' '{WORK}/binutils-build'"])
    os.sync()
    Path("/proc/sys/vm/drop_caches").write_text("3")
    unload_module()
    try:
        machine.begin(out, force=force)
    except SystemExit:
        shutil.rmtree(out, ignore_errors=True)
        raise

    params = TREATMENTS[treatment]
    config = {"id": rid, "experiment": "01", "round": 1, "block": block, "benchmark": bench,
              "level": level, "stress_workers": k, "treatment": treatment,
              "module": None if params is None else {"model": MODEL, "params": params},
              "seed": seed, "settle_s": SETTLE_S, "measure_s": MEASURE_S,
              "schbench": SCHBENCH, "compile_target": COMPILE_TARGET, "params": PARAMS,
              "versions": versions(), "started": datetime.now().isoformat(timespec="seconds"),
              "status": "running"}
    write_json(out / "config.json", config, user)

    reasons, metrics, procs, stats0 = [], {}, [], None
    log = open(out / "logs" / f"{bench}.log", "w")
    try:
        if params is not None:
            load_module(params)
            stats0 = module_stats()
        stress = popen(user, ["stress-ng", "--cpu", k, "-q", "--timeout", f"{COMPILE_TIMEOUT_S + 120}s"],
                       stderr=open(out / "logs" / "stress-ng.log", "w"))
        procs.append(stress)
        time.sleep(SETTLE_S)
        c0, s0, t0 = ctxt(), session_cpu_s(stress.pid), time.monotonic()
        try:
            metrics = BENCH[bench](user, out, seed, log, procs)
        except (RuntimeError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
            reasons.append(f"benchmark failed: {e}")
        dt = time.monotonic() - t0
        metrics["ctxt_per_s"] = round((ctxt() - c0) / dt)
        metrics["background_cpus"] = round((session_cpu_s(stress.pid) - s0) / dt, 3)
        if stress.poll() is not None:
            reasons.append("stress-ng exited early")
        if params is not None:
            s1 = module_stats()
            d = {k2: s1[k2] - stats0[k2] for k2 in ("predictions", "set_at_waking",
                                                     "set_at_switch", "inference_ns_total")}
            d["requests_lt0.5_lt2_lt6_ge6ms"] = [b - a for a, b in zip(
                stats0["requests_lt0.5_lt2_lt6_ge6ms"], s1["requests_lt0.5_lt2_lt6_ge6ms"])]
            d["network_ns_per_prediction"] = (d["inference_ns_total"] / d["predictions"]
                                              if d["predictions"] else None)
            d["predictions_per_s"] = round(d["predictions"] / dt)
            metrics["module"] = d
            sets = d["set_at_waking"] + d["set_at_switch"]
            if treatment == "Ap" and sets:
                reasons.append(f"dry run set {sets} requests")
            if treatment in ("B", "C") and not sets:
                reasons.append("the module set no requests")
    finally:
        for p in reversed(procs):
            kill_session(p)
        unload_module()
        log.close()

    sysinfo = machine.end(out)
    if sysinfo["check"]["forced"]:
        reasons.append("machine check forced: " + "; ".join(sysinfo["check"]["failures"]))
    if sysinfo.get("throttled"):
        reasons.append("the CPU throttled")
    if sysinfo.get("changed_during_run"):
        reasons.append("machine state changed: " + ", ".join(sysinfo["changed_during_run"]))
    write_json(out / "metrics.json", metrics, user)
    config.update({"ended": datetime.now().isoformat(timespec="seconds"),
                   "status": "rejected" if reasons else "accepted", "reasons": reasons})
    write_json(out / "config.json", config, user)
    prim = metrics.get(PRIMARY[bench])
    print(f"   {config['status']}{': ' + '; '.join(reasons) if reasons else ''}  "
          f"{PRIMARY[bench]} {prim}  ctxt/s {metrics.get('ctxt_per_s')}", flush=True)
    return config["status"] == "accepted"


def write_json(path, obj, user):
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    user.chown(path)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def block_plan(block):
    rng = random.Random(2000 + block)
    cells = [(b, lv) for b in BENCHMARKS for lv in LEVELS]
    rng.shuffle(cells)
    plan = []
    for b, lv in cells:
        ts = list(TREATMENTS)
        rng.shuffle(ts)
        plan += [(f"b{block}-{b}-{lv}-{t}", block, b, lv, t) for t in ts]
    return plan


def accepted(rid):
    """True if rid or one of its retries (rid-rN) was accepted."""
    for d in [OUT / rid, *OUT.glob(f"{rid}-r*")]:
        c = d / "config.json"
        if c.exists() and json.loads(c.read_text()).get("status") == "accepted":
            return True
    return False


def next_id(rid):
    """A rejected attempt is kept; the retry gets the next free -rN."""
    if not (OUT / rid).exists():
        return rid
    c = OUT / rid / "config.json"
    if not c.exists() or json.loads(c.read_text()).get("status") == "running":
        return rid        # cut off (no verdict): reused
    n = 2
    while (OUT / f"{rid}-r{n}").exists():
        c = OUT / f"{rid}-r{n}" / "config.json"
        if not c.exists() or json.loads(c.read_text()).get("status") == "running":
            return f"{rid}-r{n}"
        n += 1
    return f"{rid}-r{n}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--block", type=int, choices=range(1, BLOCKS + 1))
    g.add_argument("--all", action="store_true", help=f"blocks 1-{BLOCKS}")
    ap.add_argument("--only", help="cells, comma-separated, BENCHMARK:LEVEL (e.g. schbench:200)")
    ap.add_argument("--treatments", help="only these, comma-separated (A,Ap,B,C)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--force", action="store_true", help="run even if the machine check fails")
    a = ap.parse_args()

    plan = [r for b in (range(1, BLOCKS + 1) if a.all else [a.block]) for r in block_plan(b)]
    if a.only:
        want = set(a.only.split(","))
        plan = [r for r in plan if f"{r[2]}:{r[3]}" in want]
    if a.treatments:
        want = set(a.treatments.split(","))
        if want - set(TREATMENTS):
            sys.exit(f"unknown treatments {want - set(TREATMENTS)}")
        plan = [r for r in plan if r[4] in want]
    print(f"{len(plan)} runs -> {OUT}")
    if a.dry_run:
        for rid, *_ in plan:
            print(f"  {rid}{'  (accepted)' if accepted(rid) else ''}")
        return 0
    if os.geteuid() != 0:
        sys.exit("run with sudo (module, caches, machine settings)")
    for need in (PERIODIC, WORK / "binutils-configured", KMOD / "build" / MODEL / "burstnet.ko"):
        if not need.exists():
            sys.exit(f"missing {need}")
    OUT.mkdir(parents=True, exist_ok=True)
    user = User()
    user.chown(OUT)

    bad = []
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    for n, (rid, block, bench, level, t) in enumerate(plan, 1):
        if stop:
            break
        if accepted(rid):
            print(f"[{n}/{len(plan)}] {rid}: already accepted, skipped", flush=True)
            continue
        cid = next_id(rid)
        print(f"[{n}/{len(plan)}] {cid}  ({datetime.now():%H:%M})", flush=True)
        if not run(cid, block, bench, level, t, user, a.force):
            bad.append(cid)
    print(f"done: {len(plan) - len(bad)} accepted or skipped, {len(bad)} rejected"
          f"{' (' + ', '.join(bad) + '): run the same command again' if bad else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

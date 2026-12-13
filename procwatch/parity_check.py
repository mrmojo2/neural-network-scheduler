#!/usr/bin/env python3
"""Parity check: does features.py derive, from a procwatch capture, exactly the
inputs the kernel module computes at the same wakeups? (experiments/00-dataset.md)

    sudo python3 procwatch/parity_check.py [--seconds 30]
    python3 procwatch/parity_check.py --analyze runs/parity-<time>    # again, on a recorded run

1. builds scheds/burstnet_kmod with an untrained model (the predictions do not
   matter here, only the inputs), as the user who called sudo;
2. loads it with dry_run=1 (it predicts, logs, changes nothing) and records
   its tracepoint burstnet:burstnet_predict (the exact Q8 inputs of every
   prediction) in a tracefs instance, together with procwatch, while a mixed
   workload runs: periodic threads, schbench, fio, stress-ng (contention) and
   a loop that keeps starting new processes;
3. unloads the module, then (as the user, in the virtualenv) runs features.py
   on the capture and compares, wakeup by wakeup, every input.

Only tasks created during the capture are compared: the module and the
capture then saw their whole history. Writes runs/parity-<time>/parity.json.
Collection starts only when this passes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KMOD = ROOT / "scheds" / "burstnet_kmod"
NN = ROOT / "ml" / "neural_net"
VENV_PY = ROOT / "ml" / ".venv" / "bin" / "python"
MODEL = "parity-untrained"
TRACEFS = Path("/sys/kernel/tracing")
INSTANCE = TRACEFS / "instances" / "burstnet-parity"
WORK = ROOT / "work"

# Tolerances, in the inputs' own units (log2 for log2_*): the module's log2
# is a 256-entry table on 8 mantissa bits (error < 0.01) and its EWMAs are
# integer, so values agree closely but not bit for bit.
TOL_LOG2 = 0.03
# Times (bursts, sleeps and their EWMAs) are also accepted within TOL_NS: two
# probes on one tracepoint cannot read the clock at the same instant (median
# 0.14 us apart on bursts in the first run), which in log2 is large only for
# times of a few us, all far below the 0.25 ms minimum request.
TOL_NS = 2_000
TIME_INPUTS = {"log2_sleep", "log2_prev1", "log2_prev2", "log2_prev3", "log2_ewma_fast",
               "log2_ewma_slow", "log2_ewma_absdev", "log2_ewma_sleep"}
TOL_FRACTION = 0.02          # ewma_preempted
TOL_FLAG = 0.01              # 0/1 inputs, log2_weight (table rounded to 1/256)
PASS_MATCHED = 0.99          # share of the capture's wakeups found in the module's log
PASS_FEATURE = 0.99          # share within tolerance, for every input


# ---------------------------------------------------------------------------
# recording (root)
# ---------------------------------------------------------------------------

def make_model(user):
    """An untrained BurstNet with the current inputs, built into the module."""
    code = (f"import sys; sys.path.insert(0, {str(NN)!r}); import torch; "
            "from pathlib import Path; from common import *; torch.manual_seed(0); "
            "m = BurstNet(len(FEATURES), [32, 32]); "
            f"save_model(m, Path({str(NN / 'models' / MODEL)!r}), "
            "{'features': FEATURES, 'target': TARGET, 'hidden': [32, 32], 'cap_ns': CAP_NS, "
            "'note': 'untrained: for the parity check only'})")
    user.run([str(VENV_PY), "-W", "ignore", "-c", code])
    user.run(["make", "-s", "-C", str(KMOD), f"MODEL={MODEL}"])


def workload(seconds, seed):
    d = str(seconds + 5)
    return [
        ("periodic", [str(ROOT / "benchmark/workloads/bin/periodic"), "-t", "4", "-u", "1.0",
                      "-d", d, "-s", str(seed)]),
        ("schbench", ["schbench", "-m", "1", "-t", "2", "-R", "2000", "-r", d]),
        ("fio", ["fio", "--name=parity", f"--filename={WORK / 'fio.dat'}", "--rw=randread",
                 "--bs=4k", "--direct=1", "--ioengine=psync", "--numjobs=1", "--time_based",
                 f"--runtime={d}", "--output=/dev/null"]),
        ("stress-ng", ["stress-ng", "--cpu", "6", "-q", "--timeout", f"{d}s"]),
        ("forks", ["bash", "-c", f"end=$((SECONDS+{d})); while ((SECONDS<end)); do "
                                 "/bin/true; ls / >/dev/null; sleep 0.05; done"]),
    ]


def record(seconds, force, model=None):
    sys.path.insert(0, str(ROOT / "procwatch"))
    from collect import PROCWATCH, User, kill_session, machine  # noqa: E402

    user = User()
    if Path("/sys/module/burstnet").exists():
        sys.exit("burstnet is loaded: unload it first (scheds/burstnet_kmod/burstnet.sh unload)")
    if model:   # a trained model: the network's real cost per prediction
        if not (NN / "models" / model / "weights.json").exists():
            sys.exit(f"no trained model ml/neural_net/models/{model}")
        print(f"building the module with model {model}...", flush=True)
        user.run(["make", "-s", "-C", str(KMOD), f"MODEL={model}"])
    else:
        print("building the module with an untrained model...", flush=True)
        make_model(user)
    model = model or MODEL

    out = ROOT / "runs" / f"parity-{datetime.now():%Y%m%d-%H%M%S}"
    machine.begin(out, force=force)
    config = {"id": out.name, "kind": "parity-check", "seconds": seconds, "model": model,
              "workload": [{"name": n, "cmd": c} for n, c in workload(seconds, 1)],
              "started": datetime.now().isoformat(timespec="seconds")}

    env = dict(os.environ, BURSTNET_MODEL=model)
    raw = out / "module_trace.txt"
    procs, pw, reader = [], None, None
    # procwatch attaches BEFORE the module loads, so at every tracepoint its
    # probe runs first and its timestamps are not delayed by the module's
    # (the first run, module first, put every wakeup ~6.6 us late: the time
    # the module spends predicting).
    pw = subprocess.Popen([str(PROCWATCH), "-o", str(out / "procwatch"), "-l", out.name,
                           "-d", str(seconds + 120)], stdout=subprocess.DEVNULL)
    time.sleep(1)
    try:
        subprocess.run([str(KMOD / "burstnet.sh"), "load", "dry_run=1"], env=env, check=True)
        INSTANCE.mkdir(exist_ok=True)
        (INSTANCE / "buffer_size_kb").write_text("16384")      # per CPU
        (INSTANCE / "events/burstnet/burstnet_predict/enable").write_text("1")
        reader = subprocess.Popen(["cat", str(INSTANCE / "trace_pipe")],
                                  stdout=open(raw, "w"))
        time.sleep(1)
        print(f"recording {seconds} s...", flush=True)
        for name, cmd in workload(seconds, 1):
            procs.append(user.popen(cmd, log=open(out / f"{name}.log", "w")))
        time.sleep(seconds)
    finally:
        for p in procs:
            kill_session(p)
        try:
            (INSTANCE / "events/burstnet/burstnet_predict/enable").write_text("0")
        except OSError:
            pass
        time.sleep(1)
        if reader:
            reader.terminate()
            reader.wait()
        overrun = 0
        for st in INSTANCE.glob("per_cpu/cpu*/stats"):
            m = re.search(r"overrun: (\d+)", st.read_text())
            overrun += int(m.group(1)) if m else 0
        try:
            INSTANCE.rmdir()
        except OSError:
            pass
        try:   # the module's counters: inference_ns_total / predictions = the network's cost
            stats = Path("/sys/module/burstnet/parameters/stats").read_text().strip()
        except OSError:
            stats = None
        subprocess.run([str(KMOD / "burstnet.sh"), "unload"], check=False)
        if pw and pw.poll() is None:
            pw.send_signal(2)
            pw.wait(timeout=60)
    machine.end(out)
    cost = None
    if stats:
        kv = stats.split()
        pred, inf = int(kv[kv.index("predictions") + 1]), int(kv[kv.index("inference_ns_total") + 1])
        cost = inf / pred if pred else None
        print(f"module: {pred:,} predictions, network {cost:.0f} ns per prediction (mean)")
    config.update({"module_stats": stats, "inference_ns_per_prediction": cost,
                   "tracefs_overrun": overrun,
                   "ended": datetime.now().isoformat(timespec="seconds")})
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    convert_trace(raw, out / "module_predict.csv", len(load_features()))
    raw.unlink()
    for f in [*out.rglob("*")]:
        user.chown(f)
    user.chown(out)
    subprocess.run(["zstd", "-q", "--rm", "-T0", *map(str, (out / "procwatch").glob("*.csv")),
                    str(out / "module_predict.csv")], check=True)
    for f in out.rglob("*.zst"):
        user.chown(f)
    if overrun:
        print(f"WARNING: tracefs lost {overrun} module events (overrun)", file=sys.stderr)
    return out, user


def load_features():
    src = (NN / "common.py").read_text()
    start = src.index("FEATURES: list[str] = [") + len("FEATURES: list[str] = [")
    return re.findall(r'"([a-z0-9_]+)"', src[start:src.index("\n]", start)])


LINE = re.compile(r"burstnet_predict: ts=(\d+) pid=(\d+) new=(\d+) request_ns=(\d+) x=\{([^}]*)\}")


def convert_trace(raw: Path, csv: Path, nf: int):
    feats = load_features()
    n = 0
    with open(raw) as f, open(csv, "w") as o:
        o.write("ts_ns,pid,is_new_event,request_ns," + ",".join(f"q_{x}" for x in feats) + "\n")
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            xs = [str(int(v, 0)) for v in m.group(5).split(",")]
            if len(xs) != nf:
                sys.exit(f"module logged {len(xs)} inputs, common.FEATURES has {nf}")
            o.write(",".join(m.group(1, 2, 3, 4)) + "," + ",".join(xs) + "\n")
            n += 1
    print(f"module: {n:,} predictions logged")


# ---------------------------------------------------------------------------
# analysis (user, virtualenv)
# ---------------------------------------------------------------------------

def tolerance(f):
    if f == "ewma_preempted":
        return TOL_FRACTION
    if f.startswith("log2_") and f != "log2_weight":
        return TOL_LOG2
    return TOL_FLAG


def analyze(out: Path) -> int:
    sys.path.insert(0, str(NN))
    import numpy as np
    import pandas as pd
    from common import CAP_NS, FEATURES
    import features as F

    trace = out / "procwatch"
    rows = F.process_trace(out, None, CAP_NS)
    wakeup = F.read_events(trace / "wakeup.csv", F.WAKEUP_DTYPES, None)
    born = set(wakeup.loc[wakeup.is_new == 1, "pid"].astype(int))
    rows = rows[rows.pid.isin(born)].copy()

    mod = F.read_events(out / "module_predict.csv",
                        {"ts_ns": "int64", "pid": "int32", "is_new_event": "int8",
                         **{f"q_{f}": "int64" for f in FEATURES}}, None)
    t0, t1 = rows.event_ts.min(), rows.event_ts.max()
    mod = mod[mod.pid.isin(born) & mod.ts_ns.between(t0 - 1_000_000, t1 + 1_000_000)].copy()

    rows = rows.sort_values("event_ts")
    mod = mod.sort_values("ts_ns").rename(columns={"ts_ns": "mod_ts"})
    m = pd.merge_asof(rows, mod, left_on="event_ts", right_on="mod_ts", by="pid",
                      direction="nearest", tolerance=1_000_000)
    matched = m.mod_ts.notna()
    print(f"\n{out.name}: {len(rows):,} wakeups of {len(born):,} tasks created during the "
          f"capture; {matched.sum():,} ({matched.mean():.2%}) found in the module's log "
          f"({len(mod):,} module predictions for those tasks)")
    m = m[matched].copy()
    dt = (m.mod_ts - m.event_ts).abs()
    print(f"time between the two events: median {dt.median():.0f} ns, max {dt.max():.0f} ns")

    res = {"capture_wakeups": int(len(rows)), "module_predictions": int(len(mod)),
           "matched": int(matched.sum()), "matched_share": float(matched.mean()), "inputs": {}}
    print(f"\n{'input':<18} {'within tol':>10} {'max |diff|':>10}  tolerance")
    ok = matched.mean() >= PASS_MATCHED
    for f in FEATURES:
        mod_v, data_v = m[f"q_{f}"].to_numpy(np.float64) / 256, m[f].to_numpy(np.float64)
        diff = mod_v - data_v
        within = np.abs(diff) <= tolerance(f)
        if f in TIME_INPUTS:
            within |= np.abs(np.exp2(mod_v) - np.exp2(data_v)) <= TOL_NS
        share = float(within.mean())
        ok &= share >= PASS_FEATURE
        bad = m.loc[~within, ["pid", "comm", "event_ts", f, f"q_{f}"]].head(3)
        res["inputs"][f] = {"within": share, "max_abs_diff": float(np.abs(diff).max()),
                            "tolerance": tolerance(f),
                            "examples": bad.assign(**{f"q_{f}": bad[f"q_{f}"] / 256})
                                           .to_dict("records")}
        print(f"{f:<18} {share:10.2%} {np.abs(diff).max():10.4f}  {tolerance(f)}"
              f"{' or 2 us' if f in TIME_INPUTS else ''}"
              f"{'' if share >= PASS_FEATURE else '   <-- MISMATCH'}")
        for r in res["inputs"][f]["examples"] if share < PASS_FEATURE else []:
            print(f"    pid {r['pid']} {r['comm']}: data {r[f]:.4f}  module {r[f'q_{f}']:.4f}")
    res["pass"] = bool(ok)
    (out / "parity.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"\n{'PASS' if ok else 'FAIL'}: matched >= {PASS_MATCHED:.0%} and every input within "
          f"tolerance for >= {PASS_FEATURE:.0%} -> {out / 'parity.json'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--analyze", type=Path, help="only analyse a recorded parity run")
    ap.add_argument("--force", action="store_true", help="run even if the machine check fails")
    ap.add_argument("--model", help="a trained model (ml/neural_net/models/<run>) instead of the "
                                    "untrained 21-32-32-1: measures that network's cost")
    a = ap.parse_args()
    if a.analyze:
        return analyze(a.analyze)
    if os.geteuid() != 0:
        sys.exit("run with sudo (module, tracefs, procwatch); or --analyze DIR")
    out, user = record(a.seconds, a.force, a.model)
    # the analysis needs pandas: run it as the user, in the virtualenv
    return subprocess.run([str(VENV_PY), "-W", "ignore", __file__, "--analyze", str(out)],
                          user=user.uid, group=user.gid, extra_groups=user.groups,
                          env=user.env).returncode


if __name__ == "__main__":
    sys.exit(main())

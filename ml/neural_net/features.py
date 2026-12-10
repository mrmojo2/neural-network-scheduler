#!/usr/bin/env python3
"""Turn raw procwatch captures into a per-wakeup training dataset.

Usage:
    python features.py CAPTURE [CAPTURE ...] -o data/wakeups.csv
    python features.py runs/dataset-v1/* --out-dir data/dataset-v1   # one .csv.zst per capture

CAPTURE is a capture of procwatch/collect.py (runs/dataset-v1/<id>/, holding
config.json and procwatch/) or a bare procwatch output directory. The CSVs may
be compressed (.csv.zst).

One row per wakeup of a task the module handles (user thread, fair policy):
the point where scheds/burstnet_kmod predicts and sets the task's EEVDF
request. The target is the CPU burst that starts there, clamped to the
module's request range. Every input is derived as the module computes it
(burstnet.c), at the same event:
  * an ordinary wakeup: at sched_waking (waker = the task running there,
    nr_running of the CPU the task last ran on, read live);
  * a new task: at sched_wakeup_new (waker = its parent, the task running on
    that CPU; nr_running of the chosen CPU, after the enqueue).

Pipeline:
  1. per-CPU timeline   -> length of every run (switch-in to switch-out)
  2. per-task sequence  -> runs grouped into bursts, split where the task blocks
  3. bursts             -> the event the module predicts at (waking / wakeup_new)
  4. bursts             -> per-task history of earlier bursts (EWMAs etc.)
  5. bursts with an event -> one row each: inputs and target

Unfinished bursts (experiments/00-dataset.md):
  * running when the capture started: dropped, and not counted in any history
    (the module does the same for tasks running when it is loaded);
  * still running when the capture ended: kept only if at least CAP_NS of CPU
    time was observed (the clamped target is then exact), dropped otherwise.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CAP_NS, FAIR_POLICIES, FEATURES, REQ_MAX_NS, REQ_MIN_NS,
                    SCHED_BATCH, SCHED_IDLE, TARGET, TASK_DEAD, TASK_NOLOAD,
                    TASK_UNINTERRUPTIBLE, prio_to_weight, write_csv_zst)

ALPHA_FAST = 1 / 2
ALPHA_SLOW = 1 / 8

# Only the columns used, with compact dtypes: a 20M-row capture otherwise needs
# many GB of RAM (task names as Python strings are the worst part).
SWITCH_DTYPES = {
    "ts_ns": "int64", "cpu": "int16", "prev_pid": "int32", "prev_tgid": "int32",
    "prev_comm": "category", "prev_prio": "int16", "prev_policy": "int8",
    "prev_state": "int32", "preempt": "int8", "next_pid": "int32", "next_tgid": "int32",
}
WAKING_DTYPES = {
    "ts_ns": "int64", "pid": "int32", "waker_pid": "int32", "waker_tgid": "int32",
    "nr_running": "int32", "static_prio": "int16", "policy": "int8", "kthread": "int8",
}
WAKEUP_DTYPES = {
    "ts_ns": "int64", "cpu": "int16", "pid": "int32", "tgid": "int32", "policy": "int8",
    "is_new": "int8",
    "nr_running": "int32", "static_prio": "int16", "kthread": "int8",
}
EVENT_COLS = ["event_ts", "nr_running", "static_prio", "policy", "kthread",
              "waker_pid", "waker_tgid", "is_new"]


def log2p(x) -> np.ndarray:
    """log2(1 + x) with missing values mapped to 0."""
    return np.log2(1 + np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0).clip(min=0))


def read_meta(trace: Path) -> dict[str, str]:
    meta = {}
    for line in (trace / "meta.txt").read_text().splitlines():
        k, _, v = line.partition("=")
        meta[k] = v
    return meta


def read_events(path: Path, dtypes: dict, max_rows: int | None,
                max_ts: int | None = None) -> pd.DataFrame:
    """A procwatch CSV, plain or compressed with zstd (decompressed by the zstd
    command, so no extra Python package is needed)."""
    zst = path.with_suffix(".csv.zst")
    if not path.exists() and zst.exists():
        with subprocess.Popen(["zstd", "-dc", str(zst)], stdout=subprocess.PIPE) as z:
            df = pd.read_csv(z.stdout, usecols=list(dtypes), dtype=dtypes, nrows=max_rows)
            z.kill()
    else:
        df = pd.read_csv(path, usecols=list(dtypes), dtype=dtypes, nrows=max_rows)
    return df if max_ts is None else df[df.ts_ns <= max_ts]


def has_trace(d: Path) -> bool:
    return (d / "switch.csv").exists() or (d / "switch.csv.zst").exists()


def assign_roles(wakeup: pd.DataFrame, sw: pd.DataFrame, config: dict) -> dict[int, str]:
    """tgid -> role ("foreground:<name>", "background", or absent = other).

    The processes collect.py started are roots; every process they created is
    found from sched_wakeup_new: a new process (pid == tgid) is created by
    `current`, the task last switched in on the CPU the event fired on.
    """
    roots = {int(f["pid"]): f"foreground:{f['name']}" for f in config.get("foreground", [])}
    roots.update({int(b["pid"]): "background" for b in config.get("background", [])})
    new = wakeup[(wakeup.is_new == 1) & (wakeup.pid == wakeup.tgid)].sort_values("ts_ns")
    cur = sw[["ts_ns", "cpu", "next_tgid"]].sort_values("ts_ns", kind="stable")
    new = pd.merge_asof(new, cur, on="ts_ns", by="cpu", direction="backward")
    parent = dict(zip(new.tgid.astype(int), new.next_tgid.fillna(-1).astype(int)))
    roles: dict[int, str] = {}
    for tgid in parent:
        chain, t = [], tgid
        while t not in roots and t in parent and t not in chain and len(chain) < 64:
            chain.append(t)
            t = parent[t]
        if t in roots:
            for c in chain:
                roles[c] = roots[t]
    roles.update(roots)
    return roles


# ---------------------------------------------------------------------------
# 1 + 2: runs and bursts
# ---------------------------------------------------------------------------

def build_runs(sw: pd.DataFrame) -> pd.DataFrame:
    """One row per switch-out of a real task: the run that just ended."""
    sw = sw.sort_values(["cpu", "ts_ns"], kind="stable").reset_index(drop=True)
    same_cpu = sw.cpu.eq(sw.cpu.shift(1))
    # The run that ends at row i started at row i-1 on the same CPU. Only
    # valid if row i-1 switched this very task in (timeline continuity).
    continuous = same_cpu & sw.next_pid.shift(1).eq(sw.prev_pid)
    sw["run_ns"] = np.where(continuous, sw.ts_ns - sw.ts_ns.shift(1), np.nan)

    runs = sw[sw.prev_pid != 0].rename(columns={
        "prev_pid": "pid", "prev_tgid": "tgid", "prev_comm": "comm",
        "prev_prio": "prio", "prev_policy": "policy", "prev_state": "state",
    })[["ts_ns", "cpu", "pid", "tgid", "comm", "prio", "policy", "state",
        "preempt", "run_ns"]]
    runs = runs.sort_values(["pid", "ts_ns"], kind="stable").reset_index(drop=True)

    # The burst ends when the task really blocks: a voluntary switch-out with a
    # non-running state. A preempted task stays queued even if it had already
    # set a sleep state (as __schedule() and burstnet.c).
    runs["ends"] = (runs.preempt == 0) & (runs.state != 0)
    dead = runs.ends & ((runs.state & TASK_DEAD) != 0)

    # pid reuse: a new "life" of the pid starts after its TASK_DEAD switch-out.
    runs["life"] = dead.groupby(runs.pid).shift(1, fill_value=False).astype(int) \
        .groupby(runs.pid).cumsum()
    runs["burst"] = runs.ends.groupby([runs.pid, runs.life]) \
        .shift(1, fill_value=False).astype(int) \
        .groupby([runs.pid, runs.life]).cumsum()
    return runs


def build_bursts(runs: pd.DataFrame) -> pd.DataFrame:
    """Burst-level summary of the runs (including a cut-off last burst)."""
    runs["start_ts"] = runs.ts_ns - runs.run_ns
    runs["unmeasured"] = runs.run_ns.isna().astype(int)
    agg = runs.groupby(["pid", "life", "burst"], sort=False).agg(
        tgid=("tgid", "last"),
        comm=("comm", "last"),
        cpu=("cpu", "first"),
        start_ts=("start_ts", "first"),
        end_ts=("ts_ns", "last"),
        burst_ns=("run_ns", "sum"),
        n_runs=("run_ns", "size"),
        n_unmeasured=("unmeasured", "sum"),
        end_state=("state", "last"),
        ended=("ends", "last"),
    ).reset_index()
    # A burst with an unmeasured run was already running when the capture
    # started: its length is unknown. Only at the very start, so drop it.
    agg = agg[agg.n_unmeasured == 0].drop(columns="n_unmeasured")
    agg["start_ts"] = agg.start_ts.astype("int64")
    return agg.sort_values(["pid", "life", "start_ts"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3: the event the module predicts at
# ---------------------------------------------------------------------------

def attach_events(b: pd.DataFrame, waking: pd.DataFrame, wakeup: pd.DataFrame,
                  sw: pd.DataFrame) -> pd.DataFrame:
    """For each burst, the event where the module predicts for it.

    Ordinary wakeup: the first sched_waking of the pid after its previous
    burst ended (the module ignores wakings while a burst is in progress), and
    no later than the burst's first run. New task: its sched_wakeup_new.
    Bursts with neither (e.g. a lost event) get no row, but still count in
    the task's history, as in the module.
    """
    key = ["pid", "life"]
    b["prev_end_ts"] = b.groupby(key, sort=False).end_ts.shift(1)
    b["_lb"] = b.prev_end_ts.fillna(-1).astype("int64")

    wk = waking.rename(columns={"ts_ns": "event_ts"}).sort_values("event_ts", kind="stable")
    b = pd.merge_asof(b.sort_values("_lb", kind="stable"), wk, left_on="_lb",
                      right_on="event_ts", by="pid", direction="forward",
                      allow_exact_matches=False)
    late = b.event_ts > b.start_ts
    b.loc[late, wk.columns.drop("pid")] = np.nan
    b["is_new"] = 0.0

    # New tasks: sched_wakeup_new before the first burst of a life. Its waker
    # is `current` there: the parent, i.e. the task last switched in on the
    # CPU the event fired on.
    new = wakeup[wakeup.is_new == 1].rename(columns={"ts_ns": "new_ts"})
    cur = sw[["ts_ns", "cpu", "next_pid", "next_tgid"]].sort_values("ts_ns", kind="stable")
    new = pd.merge_asof(new.sort_values("new_ts", kind="stable"), cur, left_on="new_ts",
                        right_on="ts_ns", by="cpu", direction="backward")
    new = new.rename(columns={"next_pid": "new_waker_pid", "next_tgid": "new_waker_tgid",
                              "nr_running": "new_nr_running", "static_prio": "new_static_prio",
                              "policy": "new_policy", "kthread": "new_kthread"})
    new = new[["new_ts", "pid", "new_waker_pid", "new_waker_tgid", "new_nr_running",
               "new_static_prio", "new_policy", "new_kthread"]]
    b = pd.merge_asof(b.sort_values("start_ts", kind="stable"), new, left_on="start_ts",
                      right_on="new_ts", by="pid", direction="backward")
    is_new = b.new_ts.notna() & b.prev_end_ts.isna() & (b.new_ts <= b.start_ts)
    # A waking after the wakeup_new would belong to a later burst: the new
    # task's first prediction is at wakeup_new.
    for c in ["nr_running", "static_prio", "policy", "kthread"]:
        b.loc[is_new, c] = b.loc[is_new, f"new_{c}"]
    b.loc[is_new, "event_ts"] = b.loc[is_new, "new_ts"]
    b.loc[is_new, "waker_pid"] = b.loc[is_new, "new_waker_pid"]
    b.loc[is_new, "waker_tgid"] = b.loc[is_new, "new_waker_tgid"]
    b.loc[is_new, "is_new"] = 1.0
    b = b.drop(columns=[c for c in b.columns if c.startswith("new_")] + ["_lb"])

    # Module: has_sleep = it has seen the task switch out before.
    b["sleep_ns"] = b.event_ts - b.prev_end_ts
    return b.sort_values(key + ["start_ts"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4: history (over every measured burst) and the inputs of each wakeup
# ---------------------------------------------------------------------------

def _ewm(s: pd.Series, groups, alpha: float) -> pd.Series:
    """Per-group EWMA initialised with the first value (as the module)."""
    return s.groupby(groups, sort=False).transform(
        lambda x: x.ewm(alpha=alpha, adjust=False, ignore_na=True).mean())


def burst_features(b: pd.DataFrame) -> pd.DataFrame:
    """The inputs of each burst's wakeup.

    History uses only completed earlier bursts: a burst's own values are
    shifted out. The EWMA of sleeps uses the sleeps of earlier wakeups only
    (this wakeup's sleep is its own input), updated only at wakeups the module
    predicted at.
    """
    groups = [b.pid, b.life]
    before = lambda s: s.groupby(groups, sort=False).shift(1)

    burst = b.burst_ns.astype(np.float64)
    ewma_fast = _ewm(burst, groups, ALPHA_FAST)
    ewma_slow = _ewm(burst, groups, ALPHA_SLOW)
    absdev = (burst - before(ewma_slow)).abs()
    ewma_absdev = _ewm(absdev, groups, ALPHA_SLOW)
    ewma_pre = _ewm((b.n_runs > 1).astype(float), groups, ALPHA_SLOW)
    ewma_sleep = _ewm(b.sleep_ns.astype(np.float64), groups, ALPHA_SLOW)
    io = ((b.end_state & TASK_UNINTERRUPTIBLE) != 0) & ((b.end_state & TASK_NOLOAD) == 0)
    hist_n = b.groupby(groups, sort=False).cumcount()

    f = pd.DataFrame(index=b.index)
    f["log2_nr_running"] = log2p(b.nr_running)
    f["log2_sleep"] = log2p(b.sleep_ns)
    f["has_sleep"] = b.sleep_ns.notna().astype(int)
    f["is_new"] = b.is_new.fillna(0).astype(int)
    f["has_waker"] = b.event_ts.notna().astype(int)     # the module always knows `current`
    f["waker_same_tgid"] = (b.waker_tgid == b.tgid).astype(int)
    f["waker_idle"] = (b.waker_pid == 0).astype(int)
    f["log2_weight"] = np.log2(b.static_prio.fillna(120).astype(int).map(prio_to_weight)
                               .astype(float))
    f["is_batch"] = (b.policy == SCHED_BATCH).astype(int)
    f["is_idle_policy"] = (b.policy == SCHED_IDLE).astype(int)
    f["has_hist"] = (hist_n > 0).astype(int)
    f["log2_hist_n"] = np.log2(1 + hist_n)
    f["log2_prev1"] = log2p(before(burst))
    f["log2_prev2"] = log2p(burst.groupby(groups, sort=False).shift(2))
    f["log2_prev3"] = log2p(burst.groupby(groups, sort=False).shift(3))
    f["log2_ewma_fast"] = log2p(before(ewma_fast))
    f["log2_ewma_slow"] = log2p(before(ewma_slow))
    f["log2_ewma_absdev"] = log2p(before(ewma_absdev))
    f["ewma_preempted"] = before(ewma_pre).fillna(0)
    f["log2_ewma_sleep"] = log2p(before(ewma_sleep).groupby(groups, sort=False).ffill())
    f["prev_block_io"] = before(io.astype(float)).fillna(0).astype(int)
    assert list(f.columns) == FEATURES, "features out of step with common.FEATURES"
    b = b.drop(columns=[c for c in f.columns if c in b.columns])
    return pd.concat([b, f.astype("float32")], axis=1)


# ---------------------------------------------------------------------------
# 5: rows
# ---------------------------------------------------------------------------

def wakeup_rows(b: pd.DataFrame, cap_ns: int) -> pd.DataFrame:
    """One row per burst the module predicts for, with its clamped target."""
    r = b[b.event_ts.notna()].copy()
    r["event_ts"] = r.event_ts.astype("int64")
    r["wait_ns"] = r.start_ts - r.event_ts        # wakeup -> first run (analysis only)

    # Cut off by the end of the capture: the burst is at least burst_ns long.
    r["censored"] = (~r.ended.astype(bool)).astype(int)
    r = r[(r.censored == 0) | (r.burst_ns >= cap_ns)].copy()

    r[TARGET] = np.log2(r.burst_ns.clip(lower=REQ_MIN_NS, upper=REQ_MAX_NS)).astype("float32")
    return r


# ---------------------------------------------------------------------------

def process_trace(capture: Path, max_switches: int | None, cap_ns: int) -> pd.DataFrame:
    trace = capture / "procwatch" if has_trace(capture / "procwatch") else capture
    config = json.loads((capture / "config.json").read_text()) \
        if (capture / "config.json").exists() else {}
    meta = read_meta(trace)
    sw = read_events(trace / "switch.csv", SWITCH_DTYPES, max_switches)
    truncated = max_switches is not None and len(sw) == max_switches
    end_ts = int(sw.ts_ns.max()) if truncated else None
    # The event files are each in arrival order, so reading the same number of
    # rows covers at least the same time span; drop anything past the cut.
    wakeup = read_events(trace / "wakeup.csv", WAKEUP_DTYPES, max_switches, end_ts)
    waking = read_events(trace / "waking.csv", WAKING_DTYPES, max_switches, end_ts)
    if truncated:
        print(f"{trace}: using the first {max_switches:,} switches "
              f"({(end_ts - sw.ts_ns.min()) / 1e9:.1f}s) of "
              f"{int(meta.get('events_switch', 0)):,}", file=sys.stderr)

    runs = build_runs(sw)
    bursts = build_bursts(runs)
    bursts = attach_events(bursts, waking, wakeup, sw)
    bursts = burst_features(bursts)
    rows = wakeup_rows(bursts, cap_ns)
    rows["comm"] = rows.comm.astype(str)

    # Process name: comm of the thread whose pid == tgid (thread names often
    # contain IDs). Falls back to the thread's own comm.
    leaders = sw.loc[sw.prev_pid == sw.prev_tgid, ["prev_tgid", "prev_comm"]] \
        .drop_duplicates("prev_tgid", keep="last").set_index("prev_tgid").prev_comm.astype(str)
    rows["proc"] = rows.tgid.map(leaders).fillna(rows.comm)
    rows["status"] = config.get("status", "")

    # Only what the module handles: user threads with a fair policy, at the
    # moment of the wakeup. And never procwatch itself.
    self_tgid = int(meta.get("procwatch_tgid", -1))
    rows = rows[(rows.tgid != self_tgid) & (rows.kthread == 0)
                & rows.policy.isin(FAIR_POLICIES)].copy()

    # Where the row comes from: the capture and its place in the design.
    roles = assign_roles(wakeup, sw, config)
    rows["role"] = rows.tgid.map(roles).fillna("other")
    rows.insert(0, "trace", config.get("id", capture.name))
    rows.insert(1, "label", meta.get("label", "") or capture.name)
    for i, key in enumerate(["family", "level", "block", "role"]):
        rows.insert(2 + i, "split" if key == "role" else key, config.get(key))
    keep = ["trace", "label", "family", "level", "block", "split", "status",
            "pid", "tgid", "comm", "proc", "role", "cpu", "event_ts",
            "start_ts", "burst_ns", "n_runs", "censored", "wait_ns", "sleep_ns",
            *FEATURES, TARGET]
    return rows[keep].sort_values("event_ts", kind="stable").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", type=Path,
                    help="collect.py captures or procwatch output directories")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("-o", "--out", type=Path, default=Path("data/wakeups.csv"),
                   help="one CSV for every capture")
    g.add_argument("--out-dir", type=Path,
                   help="one compressed CSV per capture, <out-dir>/<capture>.csv.zst "
                        "(what train.py reads)")
    ap.add_argument("--max-switches", type=int, default=4_000_000,
                    help="use at most this many switch events per capture, from the "
                         "start (default 4M: ~3.5 GB RAM peak, >= 36 s of the busiest "
                         "pilot capture; 0 = no limit)")
    args = ap.parse_args()
    cap = args.max_switches or None

    # Each capture is processed and appended to the output on its own, so
    # memory use is bounded by the largest capture, not the total.
    (args.out_dir or args.out.parent).mkdir(parents=True, exist_ok=True)
    total = 0
    for t in args.traces:
        if not (has_trace(t) or has_trace(t / "procwatch")):
            print(f"skipping {t}: no procwatch capture", file=sys.stderr)
            continue
        df = process_trace(t, cap, CAP_NS)
        print(f"{t}: {len(df):,} wakeups from {df.pid.nunique():,} threads "
              f"({df.is_new.mean():.1%} new), median burst {df.burst_ns.median() / 1e3:.1f} us, "
              f"in request range {df.burst_ns.between(REQ_MIN_NS, REQ_MAX_NS).mean():.1%}, "
              f">= 12 ms {(df.burst_ns >= REQ_MAX_NS).mean():.1%}")
        if args.out_dir:
            write_csv_zst(df, args.out_dir / f"{df.trace.iloc[0] if len(df) else t.name}.csv.zst")
        else:
            df.to_csv(args.out, mode="w" if total == 0 else "a", header=total == 0, index=False)
        total += len(df)
        del df
    if total == 0:
        print("no usable traces", file=sys.stderr)
        return 1
    print(f"wrote {total:,} wakeups -> {args.out_dir or args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Turn raw procwatch captures into a per-enqueue training dataset.

Usage:
    python features.py TRACE_DIR [TRACE_DIR ...] -o data/enqueues.csv

A sched_ext scheduler assigns a time slice every time a task is enqueued:
  * wakeup:  the task was blocked and has just become runnable
  * requeue: the task was switched out while still runnable (preempted) and
             goes back on the queue
Each output row is one such enqueue, i.e. one run of a task on a CPU. The
target is the task's REMAINING burst at that point: the time it will still run
before it next blocks voluntarily, summed across further preemptions and
capped at common.CAP_NS. Features use only information available at the
enqueue.

Pipeline:
  1. per-CPU timeline   -> length of every run (switch-in to switch-out)
  2. per-task sequence  -> runs grouped into bursts, split where the task blocks
  3. bursts             -> the wakeup that started each, sleep time, waker
  4. bursts             -> per-task history of earlier bursts (EWMAs etc.)
  5. runs               -> per-enqueue features and remaining-burst target

Censoring: a CPU-bound task may still be running when the capture ends, so its
last burst never ends in the data. Its runs are kept only if at least CAP_NS
of running was observed after them (then the capped target is known exactly);
the others are dropped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CAP_NS, FAIR_POLICIES, FEATURES, SCHED_BATCH, SCHED_IDLE,
                    TARGET, TASK_DEAD, TASK_NOLOAD, TASK_UNINTERRUPTIBLE,
                    prio_to_weight)

ALPHA_FAST = 1 / 2
ALPHA_SLOW = 1 / 8
WAKER_MATCH_NS = 50_000_000   # a sched_waking must precede its sched_wakeup by < 50 ms

# Only the columns used, with compact dtypes: a 20M-row capture otherwise needs
# many GB of RAM (task names as Python strings are the worst part).
SWITCH_DTYPES = {
    "ts_ns": "int64", "cpu": "int16", "prev_pid": "int32", "prev_tgid": "int32",
    "prev_comm": "category", "prev_prio": "int16", "prev_policy": "int8",
    "prev_state": "int32", "preempt": "int8", "next_pid": "int32", "nr_running": "int32",
}
WAKEUP_DTYPES = {"ts_ns": "int64", "pid": "int32", "target_cpu": "int16", "is_new": "int8"}
WAKING_DTYPES = {"ts_ns": "int64", "pid": "int32", "waker_pid": "int32", "waker_tgid": "int32"}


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
    df = pd.read_csv(path, usecols=list(dtypes), dtype=dtypes, nrows=max_rows)
    return df if max_ts is None else df[df.ts_ns <= max_ts]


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
        "preempt", "nr_running", "run_ns"]]
    runs = runs.sort_values(["pid", "ts_ns"], kind="stable").reset_index(drop=True)

    # The burst ends when the task really blocks. A preempted task stays
    # runnable even if it had already set a sleep state. (The kernel's
    # `preempt` flag alone is not enough: a slice expiring on return to user
    # space shows preempt=0, state=0, i.e. still runnable.)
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
        prio=("prio", "last"),
        policy=("policy", "last"),
        start_ts=("start_ts", "first"),
        end_ts=("ts_ns", "last"),
        burst_ns=("run_ns", "sum"),
        n_runs=("run_ns", "size"),
        n_unmeasured=("unmeasured", "sum"),
        end_state=("state", "last"),
        ended=("ends", "last"),
    ).reset_index()
    # A burst with an unmeasured run started before the capture: its elapsed
    # time is unknown. That only happens at the very start, so drop them.
    agg = agg[agg.n_unmeasured == 0].drop(columns="n_unmeasured")
    agg["start_ts"] = agg.start_ts.astype("int64")
    return agg.sort_values(["pid", "life", "start_ts"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3: wakeup context of each burst
# ---------------------------------------------------------------------------

def attach_wakeups(b: pd.DataFrame, wakeup: pd.DataFrame, waking: pd.DataFrame,
                   sw: pd.DataFrame) -> pd.DataFrame:
    key = ["pid", "life"]
    b["prev_end_ts"] = b.groupby(key, sort=False).end_ts.shift(1)

    # The wakeup that started this burst: the last sched_wakeup of the pid
    # before the burst began, and after its previous burst ended.
    b = b.sort_values("start_ts", kind="stable")
    w = wakeup[["ts_ns", "pid", "target_cpu", "is_new"]].rename(columns={"ts_ns": "wake_ts"})
    w = w.sort_values("wake_ts", kind="stable")
    b = pd.merge_asof(b, w, left_on="start_ts", right_on="wake_ts", by="pid",
                      direction="backward")
    stale = b.prev_end_ts.notna() & (b.wake_ts <= b.prev_end_ts)
    b.loc[stale, ["wake_ts", "target_cpu", "is_new"]] = np.nan

    # A burst without a matching wakeup began before the capture (we only see
    # its tail), so its elapsed time is unknown. Drop it.
    b = b[b.wake_ts.notna()].copy()
    b["wake_ts"] = b.wake_ts.astype("int64")

    # Who woke it: the sched_waking shortly before the sched_wakeup.
    wk = waking[["ts_ns", "pid", "waker_pid", "waker_tgid"]] \
        .rename(columns={"ts_ns": "waking_ts"}).sort_values("waking_ts", kind="stable")
    b = pd.merge_asof(b.sort_values("wake_ts", kind="stable"), wk,
                      left_on="wake_ts", right_on="waking_ts", by="pid",
                      direction="backward", tolerance=WAKER_MATCH_NS)

    # Runnable tasks on the target CPU, from that CPU's most recent switch.
    rq = sw[["ts_ns", "cpu", "nr_running"]].rename(
        columns={"ts_ns": "rq_ts", "cpu": "rq_cpu", "nr_running": "wake_nr_running"}) \
        .astype("int64").sort_values("rq_ts", kind="stable")
    b["rq_cpu"] = b.target_cpu.astype("int64")
    b = pd.merge_asof(b, rq, left_on="wake_ts", right_on="rq_ts", by="rq_cpu",
                      direction="backward")

    b["sleep_ns"] = b.wake_ts - b.prev_end_ts
    return b.sort_values(key + ["start_ts"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4: per-task history (burst level)
# ---------------------------------------------------------------------------

def _ewm(s: pd.Series, groups, alpha: float) -> pd.Series:
    """Per-group EWMA initialised with the first value (as a BPF scheduler would)."""
    return s.groupby(groups, sort=False).transform(
        lambda x: x.ewm(alpha=alpha, adjust=False, ignore_na=True).mean())


def burst_features(b: pd.DataFrame) -> pd.DataFrame:
    """Features of the wakeup and of the task's earlier bursts.

    History only ever uses completed bursts: a burst's own row is shifted out,
    and the only uncompleted burst of a task is its last one, which no later
    burst can see.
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
    f["log2_sleep"] = log2p(b.sleep_ns)
    f["has_sleep"] = b.sleep_ns.notna().astype(int)
    f["is_new"] = b.is_new.fillna(0).astype(int)
    f["has_waker"] = b.waker_pid.notna().astype(int)
    f["waker_same_tgid"] = (b.waker_tgid == b.tgid).astype(int)
    f["waker_idle"] = (b.waker_pid == 0).astype(int)
    f["log2_weight"] = np.log2(b.prio.map(prio_to_weight).astype(float))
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
    f["log2_ewma_sleep"] = log2p(before(ewma_sleep))
    f["prev_block_io"] = before(io.astype(float)).fillna(0).astype(int)
    # float32 is plenty for model inputs and halves the memory of the
    # per-enqueue table these columns are copied into.
    # Raw columns that share a feature's name (is_new from the wakeup merge)
    # are replaced by the feature, so the output has no duplicate columns.
    b = b.drop(columns=[c for c in f.columns if c in b.columns])
    return pd.concat([b, f.astype("float32")], axis=1)


# ---------------------------------------------------------------------------
# 5: per-enqueue rows
# ---------------------------------------------------------------------------

BURST_COLS = [
    "burst_ns", "ended", "wake_ts", "wake_nr_running", "sleep_ns",
    *[f for f in FEATURES if f not in ("is_requeue", "log2_elapsed",
                                        "log2_n_requeue", "log2_nr_running")],
]


def enqueue_rows(runs: pd.DataFrame, b: pd.DataFrame, cap_ns: int) -> pd.DataFrame:
    """One row per run, with what was known when the task was enqueued for it."""
    key = ["pid", "life", "burst"]
    r = runs.drop(columns=["ends", "start_ts", "unmeasured"], errors="ignore") \
        .merge(b[key + BURST_COLS], on=key, how="inner")
    r = r.sort_values(key + ["ts_ns"], kind="stable").reset_index(drop=True)

    g = r.groupby(key, sort=False)
    r["run_idx"] = g.cumcount()
    r["elapsed_ns"] = g.run_ns.cumsum() - r.run_ns       # ran before this enqueue
    r["remaining_ns"] = r.burst_ns - r.elapsed_ns          # this run + all later ones
    r["is_requeue"] = (r.run_idx > 0).astype(int)

    # Enqueue time and runqueue length: at the wakeup for the first run of a
    # burst; at the previous switch-out (still runnable) for later runs.
    prev_out_ts = g.ts_ns.shift(1)
    prev_out_nr = g.nr_running.shift(1)
    r["enqueue_ts"] = np.where(r.is_requeue == 1, prev_out_ts, r.wake_ts).astype("int64")
    r["enq_nr_running"] = np.where(r.is_requeue == 1, prev_out_nr, r.wake_nr_running)
    r["run_start_ts"] = (r.ts_ns - r.run_ns).astype("int64")
    r["wait_ns"] = r.run_start_ts - r.enqueue_ts         # runqueue wait (analysis only)

    # Censoring: in a burst that never ended in the capture, the remaining
    # time is only a lower bound. Keep the run if that bound already reaches
    # the cap (then the capped target is exact); drop it otherwise.
    r["censored"] = (~r.ended.astype(bool)).astype(int)
    r = r[(r.censored == 0) | (r.remaining_ns >= cap_ns)].copy()

    r["log2_elapsed"] = log2p(r.elapsed_ns).astype("float32")
    r["log2_n_requeue"] = np.log2(1 + r.run_idx).astype("float32")
    r["log2_nr_running"] = log2p(r.enq_nr_running).astype("float32")
    r[TARGET] = np.log2(r.remaining_ns.clip(lower=1, upper=cap_ns)).astype("float32")
    return r


# ---------------------------------------------------------------------------

def process_trace(trace: Path, max_switches: int | None, cap_ns: int) -> pd.DataFrame:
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
    bursts = attach_wakeups(bursts, wakeup, waking, sw)
    bursts = burst_features(bursts)
    rows = enqueue_rows(runs, bursts, cap_ns)
    rows["comm"] = rows.comm.astype(str)

    # Process name: comm of the thread whose pid == tgid (thread names often
    # contain IDs). Falls back to the thread's own comm.
    leaders = sw.loc[sw.prev_pid == sw.prev_tgid, ["prev_tgid", "prev_comm"]] \
        .drop_duplicates("prev_tgid", keep="last").set_index("prev_tgid").prev_comm.astype(str)
    rows["proc"] = rows.tgid.map(leaders).fillna(rows.comm)

    # Drop procwatch itself and tasks not scheduled by the fair class.
    self_tgid = int(meta.get("procwatch_tgid", -1))
    rows = rows[(rows.tgid != self_tgid) & rows.policy.isin(FAIR_POLICIES)].copy()

    rows.insert(0, "trace", trace.name)
    rows.insert(1, "label", meta.get("label", "") or trace.name)
    keep = ["trace", "label", "pid", "tgid", "comm", "proc", "cpu", "enqueue_ts",
            "run_start_ts", "run_idx", "run_ns", "elapsed_ns", "remaining_ns",
            "burst_ns", "censored", "wait_ns", "sleep_ns", *FEATURES, TARGET]
    return rows[keep].sort_values("enqueue_ts", kind="stable").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", type=Path, help="procwatch output directories")
    ap.add_argument("-o", "--out", type=Path, default=Path("data/enqueues.csv"))
    ap.add_argument("--max-switches", type=int, default=2_000_000,
                    help="use at most this many switch events per capture, from the "
                         "start (default 2M, ~3 GB RAM peak; 0 = no limit)")
    args = ap.parse_args()
    cap = args.max_switches or None

    # Each capture is processed and appended to the output on its own, so
    # memory use is bounded by the largest capture, not the total.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    for t in args.traces:
        if not (t / "switch.csv").exists():
            print(f"skipping {t}: no switch.csv", file=sys.stderr)
            continue
        df = process_trace(t, cap, CAP_NS)
        print(f"{t}: {len(df):,} enqueues ({df.is_requeue.mean():.1%} requeues) from "
              f"{df.pid.nunique():,} threads, median remaining "
              f"{df.remaining_ns.median() / 1e3:.1f} us, "
              f">=1ms {(df.remaining_ns >= 1_000_000).mean():.1%}, "
              f"at cap {(df.remaining_ns >= CAP_NS).mean():.1%}")
        df.to_csv(args.out, mode="w" if total == 0 else "a", header=total == 0, index=False)
        total += len(df)
        del df
    if total == 0:
        print("no usable traces", file=sys.stderr)
        return 1
    print(f"wrote {total:,} enqueues -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

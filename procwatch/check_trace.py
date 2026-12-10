#!/usr/bin/env python3
"""Sanity-check a procwatch capture.

Usage: python check_trace.py [trace_dir]

Checks that the raw event log is complete and self-consistent before it is used
for feature engineering:
  * events lost in the kernel (ring buffer full)
  * per-CPU timeline continuity: the task switched IN at event i must be the
    task switched OUT at event i+1 on the same CPU
  * reconstructed run durations (gap between consecutive switches on a CPU)
    agree with the kernel's own sum_exec_runtime accounting
  * composition of the trace (idle, procwatch itself, voluntary vs preempted)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_meta(d: Path) -> dict[str, str]:
    meta = {}
    for line in (d / "meta.txt").read_text().splitlines():
        k, _, v = line.partition("=")
        meta[k] = v
    return meta


def main() -> int:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "trace")
    meta = load_meta(d)
    # Only the needed columns, compactly: big captures (20M+ switches) would
    # otherwise not fit in memory.
    sw = pd.read_csv(d / "switch.csv", dtype={
        "ts_ns": "int64", "cpu": "int16", "prev_pid": "int32", "prev_tgid": "int32",
        "prev_state": "int32", "preempt": "int8", "prev_sum_exec_ns": "int64",
        "next_pid": "int32"}, usecols=["ts_ns", "cpu", "prev_pid", "prev_tgid",
        "prev_state", "preempt", "prev_sum_exec_ns", "next_pid"])
    ok = True

    print(f"capture: {d}  label={meta.get('label')!r}  kernel={meta.get('kernel')}")
    print(f"duration {float(meta['duration_s']):.1f}s, {len(sw):,} switches")

    # 1. Kernel-side drops
    drops = {k: int(v) for k, v in meta.items() if k.startswith("dropped_")}
    print("\n[drops]", drops)
    if any(drops.values()):
        ok = False
        print("  FAIL: events were dropped; increase -b or reduce load")

    # 2. Per-CPU timeline continuity
    sw = sw.sort_values(["cpu", "ts_ns"], kind="stable").reset_index(drop=True)
    same_cpu = sw.cpu.eq(sw.cpu.shift(-1))
    nxt_prev = sw.prev_pid.shift(-1)
    pairs = same_cpu.sum()
    broken = (same_cpu & sw.next_pid.ne(nxt_prev)).sum()
    print(f"\n[continuity] {broken:,} breaks in {pairs:,} consecutive pairs "
          f"({broken / max(pairs, 1):.4%})")
    if broken / max(pairs, 1) > 1e-4:
        ok = False
        print("  FAIL: per-CPU timeline has holes")

    # 3. Run durations vs sum_exec_runtime
    #    run of task X on a CPU = ts(switch out of X) - ts(switch into X)
    sw["run_ns"] = np.where(same_cpu.shift(1, fill_value=False),
                            sw.ts_ns - sw.ts_ns.shift(1), np.nan)
    real = sw[sw.prev_pid != 0].sort_values("ts_ns")
    real = real.assign(exec_delta=real.groupby("prev_pid").prev_sum_exec_ns.diff())
    cmp = real.dropna(subset=["exec_delta", "run_ns"])
    cmp = cmp[cmp.run_ns > 0]
    # The kernel starts/stops charging a few microseconds away from where the
    # sched_switch tracepoint fires, so each run carries a small offset: allow
    # max(5%, 25us). With CONFIG_IRQ_TIME_ACCOUNTING, interrupt time is not
    # charged to the interrupted task, so sum_exec_runtime can legitimately be
    # much SMALLER than the wall-clock run (e.g. threaded IRQ handlers). Only
    # the opposite, the kernel charging more than the run lasted, means the
    # reconstruction is wrong.
    diff = cmp.exec_delta - cmp.run_ns
    tol = np.maximum(0.05 * cmp.run_ns, 25_000)
    agree = (diff.abs() <= tol).mean()
    over = (diff > tol).mean()
    under = (diff < -tol).mean()
    total_ratio = cmp.exec_delta.sum() / max(cmp.run_ns.sum(), 1)
    mean_offset = (cmp.exec_delta.sum() - cmp.run_ns.sum()) / max(len(cmp), 1)
    print(f"\n[durations] {len(cmp):,} runs compared with sum_exec_runtime")
    print(f"  {agree:.2%} agree within max(5%, 25us); median abs diff "
          f"{diff.abs().median():,.0f} ns; total exec/run ratio {total_ratio:.4f}")
    print(f"  kernel charged less: {under:.2%} of runs (interrupt time, expected); "
          f"more: {over:.2%} (should be ~0)")
    if under > 0.05:
        worst = cmp.assign(u=diff < -tol).groupby("prev_pid").u.sum().nlargest(3)
        print(f"  most 'charged less' runs come from pids {list(worst.index)}")
    print("  run_ns percentiles:",
          cmp.run_ns.quantile([.5, .9, .99]).round().astype(int).to_dict())
    # Totals may exceed by 2%, or by under 1us per run on average (relevant
    # when runs are only a few microseconds, e.g. pipe ping-pong).
    if over > 0.01 or (total_ratio > 1.02 and mean_offset > 1000):
        ok = False
        print("  WARN: kernel charged more CPU time than the reconstructed runs")

    # 4. Composition
    tgid = int(meta.get("procwatch_tgid", -1))
    idle = (sw.prev_pid == 0).mean()
    self_share = (sw.prev_tgid == tgid).mean()
    nonidle = sw[sw.prev_pid != 0]
    # prev_state is the raw task->__state bitmask. The task blocked only if it
    # set a sleep state AND was not preempted (a preempted task may have set a
    # sleep state without having blocked yet). Everything else was switched out
    # while still runnable. Note preempt=1 only marks in-kernel preemption; a
    # slice expiring on return to user space shows preempt=0, state=0.
    vol = ((nonidle.prev_state != 0) & (nonidle.preempt == 0)).mean()
    print(f"\n[composition] idle {idle:.1%}, procwatch itself {self_share:.1%}")
    print(f"  of non-idle switch-outs: {vol:.1%} blocked, "
          f"{1 - vol:.1%} switched out while still runnable (preempted/yielded)")
    print(f"  nr_running available: {meta.get('nr_running_available') == '1'}")
    if self_share > 0.05:
        print("  WARN: procwatch is >5% of switches (observer effect)")

    for name in ("waking", "wakeup", "exit"):
        n = sum(1 for _ in open(d / f"{name}.csv")) - 1
        print(f"  {name}.csv: {n:,} rows")

    print("\nRESULT:", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

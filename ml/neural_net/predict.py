#!/usr/bin/env python3
"""Inspect a trained model's predictions on a dataset.

Usage:
    python predict.py MODEL_DIR DATA [--proc NAME] [-n 15]

DATA: a directory of per-capture CSVs (features.py --out-dir) or a CSV.
Prints, per process, the actual vs predicted median burst (both clamped to
the request range, as the module sets them) and how often the prediction was
within a factor of 2. With --proc it lists that process's last wakeups, so
you can see how the prediction follows the task's history.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import REQ_MAX_NS, REQ_MIN_NS, load_model


def fmt_ns(ns: float) -> str:
    for unit, div in (("s", 1e9), ("ms", 1e6), ("us", 1e3)):
        if ns >= div:
            return f"{ns / div:.1f}{unit}"
    return f"{ns:.0f}ns"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--proc", help="show individual wakeups of this process name")
    ap.add_argument("-n", type=int, default=15, help="rows to show")
    args = ap.parse_args()

    model, meta = load_model(args.model_dir)
    files = sorted(args.data.glob("*.csv")) if args.data.is_dir() else [args.data]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    with torch.no_grad():
        pred = model(torch.as_tensor(df[meta["features"]].to_numpy(np.float32))).numpy()
    lo, hi = np.log2(REQ_MIN_NS), np.log2(REQ_MAX_NS)
    pred = np.clip(pred, lo, hi)
    df["actual_ns"] = df.burst_ns.clip(REQ_MIN_NS, REQ_MAX_NS)
    df["pred_ns"] = np.exp2(pred)
    df["err"] = pred - df[meta["target"]]

    print(f"model {args.model_dir} on {args.data}: {len(df):,} wakeups, "
          f"MAE log2 {df.err.abs().mean():.3f}, within 2x {(df.err.abs() <= 1).mean():.1%}\n")
    g = df.groupby("proc").agg(wakeups=("err", "size"),
                               actual=("actual_ns", "median"),
                               predicted=("pred_ns", "median"),
                               within_2x=("err", lambda e: (e.abs() <= 1).mean()))
    g = g.sort_values("wakeups", ascending=False).head(args.n)
    print("median burst and prediction, clamped to the request range (0.25-12 ms)")
    print(f"{'process':<18} {'wakeups':>9} {'actual':>9} {'predicted':>10} {'within 2x':>10}")
    for proc, r in g.iterrows():
        print(f"{str(proc)[:18]:<18} {int(r.wakeups):9,} {fmt_ns(r.actual):>9} "
              f"{fmt_ns(r.predicted):>10} {r.within_2x:10.1%}")

    if args.proc:
        sub = df[df.proc == args.proc].tail(args.n)
        print(f"\nlast {len(sub)} wakeups of {args.proc}:")
        print(f"{'pid':>8} {'prev':>9} {'ewma 1/8':>9} {'sleep':>9} {'burst':>10} {'predicted':>10}")
        for _, r in sub.iterrows():
            print(f"{r.pid:8} {fmt_ns(2 ** r.log2_prev1 - 1):>9} "
                  f"{fmt_ns(2 ** r.log2_ewma_slow - 1):>9} {fmt_ns(2 ** r.log2_sleep - 1):>9} "
                  f"{fmt_ns(r.burst_ns):>10} {fmt_ns(r.pred_ns):>10}")


if __name__ == "__main__":
    main()

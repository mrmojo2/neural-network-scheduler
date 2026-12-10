#!/usr/bin/env python3
"""Inspect a trained model's predictions on a dataset.

Usage:
    python predict.py MODEL_DIR DATASET.csv [--proc NAME] [-n 15]

Prints, per process, the actual vs predicted median remaining burst and how
often the prediction was within a factor of 2. With --proc it also lists that
process's individual enqueues (wakeups and requeues), so you can see how the
prediction follows the task's history and the time it has already run.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import load_model


def fmt_ns(ns: float) -> str:
    for unit, div in (("s", 1e9), ("ms", 1e6), ("us", 1e3)):
        if ns >= div:
            return f"{ns / div:.1f}{unit}"
    return f"{ns:.0f}ns"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--proc", help="show individual bursts of this process name")
    ap.add_argument("-n", type=int, default=15, help="rows to show")
    args = ap.parse_args()

    model, meta = load_model(args.model_dir)
    df = pd.read_csv(args.dataset)
    with torch.no_grad():
        pred = model(torch.as_tensor(df[meta["features"]].to_numpy(np.float32))).numpy()
    cap = meta.get("cap_ns", float("inf"))
    df["actual_ns"] = df.remaining_ns.clip(upper=cap)
    df["pred_ns"] = np.exp2(pred)
    df["err"] = pred - df[meta["target"]]

    print(f"model {args.model_dir}  on {args.dataset}: {len(df):,} enqueues, "
          f"MAE log2 {df.err.abs().mean():.3f}, within 2x {(df.err.abs() <= 1).mean():.1%}\n")

    g = df.groupby("proc").agg(enqueues=("err", "size"),
                               actual=("actual_ns", "median"),
                               predicted=("pred_ns", "median"),
                               within_2x=("err", lambda e: (e.abs() <= 1).mean()))
    g = g.sort_values("enqueues", ascending=False).head(args.n)
    print("median remaining burst (capped at the model's cap)")
    print(f"{'process':<18} {'enqueues':>9} {'actual':>9} {'predicted':>10} {'within 2x':>10}")
    for proc, r in g.iterrows():
        print(f"{str(proc)[:18]:<18} {int(r.enqueues):9,} {fmt_ns(r.actual):>9} "
              f"{fmt_ns(r.predicted):>10} {r.within_2x:10.1%}")

    if args.proc:
        sub = df[df.proc == args.proc].tail(args.n)
        print(f"\nlast {len(sub)} enqueues of {args.proc}:")
        print(f"{'pid':>8} {'kind':>7} {'elapsed':>9} {'ewma 1/8':>9} {'sleep':>9} "
              f"{'remaining':>10} {'predicted':>10}")
        for _, r in sub.iterrows():
            kind = "requeue" if r.is_requeue else "wakeup"
            print(f"{r.pid:8} {kind:>7} {fmt_ns(r.elapsed_ns):>9} "
                  f"{fmt_ns(2 ** r.log2_ewma_slow - 1):>9} {fmt_ns(2 ** r.log2_sleep - 1):>9} "
                  f"{fmt_ns(r.actual_ns):>10} {fmt_ns(r.pred_ns):>10}")


if __name__ == "__main__":
    main()

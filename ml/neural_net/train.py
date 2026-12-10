#!/usr/bin/env python3
"""Train BurstNet to predict a task's remaining CPU burst at each enqueue.

Usage:
    python train.py data/enqueues.csv [--out models/run1] [--holdout-label LABEL ...]

Splitting (no shuffling across time, so the test set is always "the future"):
  * by default every capture is split by time: first 70% train, next 15%
    validation, last 15% test.
  * --holdout-label puts whole captures with that label in the test set, to
    measure generalisation to an unseen workload; the remaining captures are
    split 85% train / 15% validation by time.

Balancing: busy workloads produce far more enqueues than quiet ones (hackbench
alone can be half the data). --max-train-per-trace randomly subsamples each
capture's training rows so every workload has a say. Test sets are never
subsampled.

The model predicts log2(min(remaining burst ns, CAP)) and is trained with an L1
loss, so it predicts the median. An error of 1.0 in log2 means "off by a
factor 2".

Every model is compared against:
  global median   - one constant for every enqueue
  prev burst      - the task's previous burst length (classic SJF "last value")
  EWMA 1/2, 1/8   - exponential averages of the task's bursts (classic SJF)
  MLFQ-style      - EWMA 1/8 at a wakeup; on a requeue, the time it has already
                    run ("a task that has run long will keep running")
  linear          - least-squares linear regression on the same features
The network is only worth putting in a scheduler if it beats these, especially
on enqueues with a long remaining burst (>= --long-ns): the only ones where
the slice length changes anything.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import CAP_NS, FEATURES, TARGET, BurstNet, save_model

USECOLS = ["trace", "label", "enqueue_ts", "remaining_ns", "elapsed_ns", *FEATURES, TARGET]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load(paths: list[Path]) -> pd.DataFrame:
    dtypes = {c: "float32" for c in FEATURES + [TARGET]}
    dtypes.update(trace="category", label="category", enqueue_ts="int64",
                  remaining_ns="int64", elapsed_ns="int64")
    return pd.concat([pd.read_csv(p, usecols=USECOLS, dtype=dtypes) for p in paths],
                     ignore_index=True)


def split(df: pd.DataFrame, holdout: list[str]) -> np.ndarray:
    out = np.full(len(df), "train", dtype=object)
    for _, idx in df.groupby("trace", sort=False, observed=True).indices.items():
        idx = idx[np.argsort(df.enqueue_ts.to_numpy()[idx], kind="stable")]
        n = len(idx)
        if df.label.iloc[idx[0]] in holdout:
            out[idx] = "test"
            continue
        cuts = (0.85, 1.0) if holdout else (0.70, 0.85)
        a, b = int(n * cuts[0]), int(n * cuts[1])
        out[idx[a:b]] = "val"
        out[idx[b:]] = "test"
    return out


def subsample(d: pd.DataFrame, per_trace: int | None, seed: int) -> pd.DataFrame:
    if not per_trace:
        return d
    return d.groupby("trace", sort=False, observed=True, group_keys=False).apply(
        lambda g: g.sample(min(len(g), per_trace), random_state=seed))


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def metrics(pred: np.ndarray, y: np.ndarray, long: np.ndarray) -> dict[str, dict]:
    err = pred - y

    def block(e, yy):
        if len(e) == 0:
            return {"n": 0}
        ss = ((yy - yy.mean()) ** 2).sum()
        return {
            "n": int(len(e)),
            "mae_log2": float(np.abs(e).mean()),          # mean |log2 error|
            "within_2x": float((np.abs(e) <= 1).mean()),   # predicted within a factor 2
            "under_2x": float((e < -1).mean()),            # predicted > 2x too short
            "r2": float(1 - (e ** 2).sum() / ss) if ss > 0 else float("nan"),
        }

    return {"all": block(err, y), "long": block(err[long], y[long])}


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    med = float(train[TARGET].median())
    hist = test.has_hist.to_numpy() == 1
    cap = np.log2(CAP_NS)

    def from_hist(col):
        # history features are log2(1 + ns); fall back to the median without history
        ns = np.exp2(test[col].to_numpy(np.float64)) - 1
        return np.where(hist, np.log2(np.clip(ns, 1, CAP_NS)), med)

    ewma_slow = from_hist("log2_ewma_slow")
    requeue = test.is_requeue.to_numpy() == 1
    elapsed = np.log2(np.clip(test.elapsed_ns.to_numpy(np.float64), 1, CAP_NS))

    Xtr = np.c_[train[FEATURES].to_numpy(np.float64), np.ones(len(train))]
    coef, *_ = np.linalg.lstsq(Xtr, train[TARGET].to_numpy(np.float64), rcond=None)
    linear = np.c_[test[FEATURES].to_numpy(np.float64), np.ones(len(test))] @ coef

    return {
        "global median": np.full(len(test), med),
        "prev burst": from_hist("log2_prev1"),
        "EWMA 1/2": from_hist("log2_ewma_fast"),
        "EWMA 1/8": ewma_slow,
        "MLFQ-style": np.where(requeue, elapsed, ewma_slow),
        "linear": np.minimum(linear, cap),
    }


def print_table(results: dict[str, dict], long_ns: float) -> None:
    hdr = (f"{'model':<14} | {'MAE log2':>8} {'within2x':>8} {'R2':>6} | "
           f"{'MAE log2':>8} {'within2x':>8} {'too short':>9}")
    print(f"\n{'':<14} | {'all enqueues':^24} | "
          f"{'remaining >= %g ms' % (long_ns / 1e6):^27}")
    print(hdr)
    print("-" * len(hdr))
    for name, m in results.items():
        a, l = m["all"], m["long"]
        long_part = (f"{l['mae_log2']:8.3f} {l['within_2x']:8.1%} {l['under_2x']:9.1%}"
                     if l["n"] else f"{'(none)':>27}")
        print(f"{name:<14} | {a['mae_log2']:8.3f} {a['within_2x']:8.1%} {a['r2']:6.3f} | {long_part}")


def print_per_label(test: pd.DataFrame, preds: dict[str, np.ndarray], y: np.ndarray) -> dict:
    """MAE (log2) per workload, to see where each model wins or loses."""
    names = list(preds)
    labels = test.label.to_numpy()
    out = {}
    print(f"\nMAE log2 per workload\n{'label':<15} {'n':>9} " +
          " ".join(f"{n[:10]:>10}" for n in names))
    for lab in sorted(pd.unique(labels)):
        m = labels == lab
        row = {n: float(np.abs(preds[n][m] - y[m]).mean()) for n in names}
        out[str(lab)] = row
        best = min(row.values())
        cells = " ".join(f"{v:>9.3f}{'*' if v == best else ' '}" for v in row.values())
        print(f"{str(lab)[:15]:<15} {m.sum():9,} {cells}")
    print("(* = best for that workload)")
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train_model(Xtr, ytr, wtr, Xva, yva, args, device) -> tuple[BurstNet, list[dict]]:
    mean = Xtr.mean(0)
    std = Xtr.std(0)
    std[std < 1e-6] = 1.0   # constant features (e.g. absent in this data) pass through
    model = BurstNet(Xtr.shape[1], args.hidden, mean, std).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss(reduction="none")

    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # copies: input may be read-only
    Xtr_t, ytr_t, wtr_t, Xva_t, yva_t = t(Xtr), t(ytr), t(wtr), t(Xva), t(yva)

    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            loss = (loss_fn(model(Xtr_t[idx]), ytr_t[idx]) * wtr_t[idx]).sum() / wtr_t[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva_t), yva_t).mean().item()
        history.append({"epoch": epoch, "train_l1": total / len(perm), "val_l1": val})
        print(f"epoch {epoch:3d}  train L1 {total / len(perm):.4f}  val L1 {val:.4f}")

        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no validation improvement for {args.patience} epochs")
                break

    model.load_state_dict(best_state)
    return model, history


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, nargs="+", help="CSV(s) from features.py")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default models/<timestamp>)")
    ap.add_argument("--holdout-label", nargs="*", default=[],
                    help="capture labels to use only as test data")
    ap.add_argument("--max-train-per-trace", type=int, default=300_000,
                    help="subsample each capture's training rows to at most this "
                         "many (validation: a fifth of it); 0 = use everything")
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32],
                    help="hidden layer sizes (default: 32 32)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--long-ns", type=float, default=1e6,
                    help="remaining bursts at least this long count as 'long' (default 1 ms)")
    ap.add_argument("--long-weight", type=float, default=1.0,
                    help="loss weight for long remaining bursts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu is usually faster than a GPU for a model this small")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    try:
        df = load(args.dataset)
    except ValueError as e:   # missing columns: an old dataset
        print(f"cannot read dataset ({e}); regenerate it with features.py", file=sys.stderr)
        return 1
    df["split"] = split(df, args.holdout_label)
    per = args.max_train_per_trace or None
    parts = {
        "train": subsample(df[df.split == "train"], per, args.seed),
        "val": subsample(df[df.split == "val"], per // 5 if per else None, args.seed),
        "test": df[df.split == "test"],
    }
    del df
    for s, d in parts.items():
        print(f"{s:5}: {len(d):9,} enqueues ({(d.remaining_ns >= args.long_ns).sum():,} long)  "
              f"labels: {sorted(d.label.unique())}")
    if min(len(d) for d in parts.values()) == 0:
        print("a split is empty: need more data", file=sys.stderr)
        return 1

    X = {s: d[FEATURES].to_numpy(np.float32) for s, d in parts.items()}
    y = {s: d[TARGET].to_numpy(np.float32) for s, d in parts.items()}
    wtr = np.where(parts["train"].remaining_ns >= args.long_ns, args.long_weight, 1.0)

    t0 = time.time()
    model, history = train_model(X["train"], y["train"], wtr, X["val"], y["val"],
                                 args, args.device)
    train_s = time.time() - t0

    # --- evaluation on the test split ---
    test = parts["test"]
    long = (test.remaining_ns >= args.long_ns).to_numpy()
    preds = baselines(parts["train"], test)
    with torch.no_grad():
        preds["BurstNet"] = model.cpu()(torch.tensor(X["test"])).numpy()
    results = {name: metrics(p, y["test"], long) for name, p in preds.items()}
    print_table(results, args.long_ns)
    per_label = print_per_label(test, preds, y["test"])

    # --- save ---
    out = args.out or Path("models") / datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "features": FEATURES,
        "target": TARGET,
        "cap_ns": CAP_NS,
        "hidden": args.hidden,
        "datasets": args.dataset,
        "holdout_labels": args.holdout_label,
        "split_sizes": {s: len(d) for s, d in parts.items()},
        "args": vars(args),
        "train_seconds": round(train_s, 1),
        "history": history,
        "test_metrics": results,
        "test_mae_per_label": per_label,
    }
    save_model(model, out, meta)
    print(f"\nsaved model and metrics to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

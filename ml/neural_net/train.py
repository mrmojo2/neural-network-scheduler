#!/usr/bin/env python3
"""Train BurstNet to predict, at each wakeup, the CPU burst the task starts.

Usage:
    python train.py data/dataset-v1 [--out models/run1]
    python train.py data/dataset-v1 --leave-out compile --out models/loo-compile
    python train.py data/dataset-v1 --select-size --out models/run1

DATA is a directory of per-capture CSVs (features.py --out-dir) or CSV files.
Everything below is fixed in experiments/00-dataset.md, before any data
existed; change it there first.

Split (by the capture's block, never within a capture):
  train         blocks 1-3
  val           block 4 (early stopping only)
  test          block 5: a new run of every setup seen in training
  test-150      the 150 % load level: never trained on
  test-mixed    several families at once, no stress-ng: never trained on
  test-desktop  ordinary desktop use: never trained on
--leave-out FAMILY trains and validates without that family and tests on it
alone (block 5), to measure generalisation to an unseen kind of work.

Sampling: the same number of training wakeups from every (family, level) cell
(--per-cell, spread over its captures), at most --max-proc-share of a
capture's quota from one process, so neither stress-ng nor make's many
processes dominate. Validation the same at a fifth of the size. Test captures
are subsampled uniformly to at most --max-test-per-capture.

Target and predictions are log2(ns) clamped to the module's request range
[0.25, 12] ms: outside it every value gives the same request. Loss: L1 (the
model predicts the median).

Metrics, on each test set:
  primary    mean |log2 error| per family, averaged equally over families
             (1.0 = off by a factor of 2)
  secondary  share more than 2x too short (extra preemptions: the costly
             direction), share within 2x, per family and per level
Network size (--select-size): each candidate (--candidates) is trained and
scored with the primary metric on the VALIDATION set (block 4); the smallest
(fewest multiply-adds, the kernel's cost) within --size-margin (0.02) of the
best is kept. Only the chosen network is evaluated on the test sets.

Baselines, on the same rows: the default request (2.8 ms for every task),
the global median, the previous burst, EWMA 1/2, EWMA 1/8 (median without
history), and linear regression on the same inputs. BurstNet beats a baseline
only if it does on test AND test-150 AND test-mixed.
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

from common import (CAP_NS, DEFAULT_REQUEST_NS, FEATURES, REQ_MAX_NS, REQ_MIN_NS, TARGET,
                    BurstNet, data_files, read_csv, save_model)

LO, HI = np.log2(REQ_MIN_NS), np.log2(REQ_MAX_NS)
INFO = ["trace", "family", "level", "block", "split", "status", "tgid", "proc", "role",
        "burst_ns"]
TEST_SETS = ["test", "test-150", "test-mixed", "test-desktop"]
VERDICT_SETS = ["test", "test-150", "test-mixed"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def which_set(row0: pd.Series) -> str | None:
    """The set a capture belongs to, from its config (features.py columns)."""
    split, level, family = row0.split, row0.level, row0.family
    if split == "train":
        return "train"
    if split == "val":
        return "val"
    if split == "test":
        return "test"
    if split == "test-unseen":
        return "test-mixed" if family == "mixed" else "test-150"
    if split == "test-desktop":
        return "test-desktop"
    return None


def sample_capture(d: pd.DataFrame, quota: int, max_share: float, rng) -> pd.DataFrame:
    """At most `quota` rows, at most max_share of them from one process."""
    cap = max(1, int(np.ceil(quota * max_share)))
    d = d.groupby("tgid", sort=False, group_keys=False).apply(
        lambda g: g.sample(min(len(g), cap), random_state=rng))
    return d.sample(min(len(d), quota), random_state=rng)


def load(paths: list[Path], args) -> dict[str, pd.DataFrame]:
    files = data_files(paths)
    dtypes = {c: "float32" for c in FEATURES + [TARGET]}
    dtypes.update(trace="str", family="str", split="str", status="str", proc="str",
                  role="str", tgid="int32", burst_ns="float64")
    # captures per (family, level) in train / val, to spread a cell's quota
    heads = {f: read_csv(f, nrows=1, dtype=dtypes) for f in files}
    heads = {f: h for f, h in heads.items() if len(h)}
    cells: dict[tuple, int] = {}
    for h in heads.values():
        s = which_set(h.iloc[0])
        if s in ("train", "val"):
            key = (s, h.family.iloc[0], h.level.iloc[0])
            cells[key] = cells.get(key, 0) + 1

    rng = np.random.RandomState(args.seed)
    parts: dict[str, list] = {s: [] for s in ["train", "val", *TEST_SETS]}
    skipped = []
    for f, h in heads.items():
        r0 = h.iloc[0]
        s = which_set(r0)
        if s is None or r0.status != "accepted":
            skipped.append(f"{f.name} ({r0.status or 'no status'})")
            continue
        fam = r0.family
        if args.leave_out:
            if s in ("train", "val") and fam == args.leave_out:
                continue
            if s == "test" and fam != args.leave_out:
                continue
            if s not in ("train", "val", "test"):
                continue
        d = read_csv(f, usecols=INFO + FEATURES + [TARGET], dtype=dtypes)
        if s in ("train", "val"):
            per_cell = args.per_cell if s == "train" else args.per_cell // 5
            quota = per_cell // cells[(s, fam, r0.level)]
            d = sample_capture(d, quota, args.max_proc_share, rng)
        elif len(d) > args.max_test_per_capture:
            d = d.sample(args.max_test_per_capture, random_state=rng)
        parts[s].append(d)
    if skipped:
        print(f"not used (not accepted / no split): {', '.join(skipped)}")
    return {s: pd.concat(v, ignore_index=True) for s, v in parts.items() if v}


# ---------------------------------------------------------------------------
# metrics and baselines
# ---------------------------------------------------------------------------

def clamp(a):
    return np.clip(a, LO, HI)


def summary(err: np.ndarray) -> dict:
    return {"n": int(len(err)), "mae_log2": float(np.abs(err).mean()),
            "within_2x": float((np.abs(err) <= 1).mean()),
            "too_short_2x": float((err < -1).mean())}


def evaluate(d: pd.DataFrame, pred: np.ndarray) -> dict:
    """Primary: per-family MAE averaged over families; plus per family and level.
    Every row counts (the module predicts for every task); the same metric on
    the workloads' own processes alone (role foreground:*) is reported beside
    it, not used for the verdict (decided 2026-12-13)."""
    err = clamp(pred) - d[TARGET].to_numpy(np.float64)
    fam = {f: summary(err[m]) for f, m in d.groupby("family").indices.items()}
    lvl = {str(l): summary(err[m]) for l, m in d.groupby(d.level.fillna(-1)).indices.items()}
    fg = d.role.astype(str).str.startswith("foreground").to_numpy()
    fg_fam = {f: float(np.abs(err[m][fg[m]]).mean()) for f, m in d.groupby("family").indices.items()
              if fg[m].any()}
    return {"primary_mae_log2": float(np.mean([v["mae_log2"] for v in fam.values()])),
            "foreground_primary_mae_log2": float(np.mean(list(fg_fam.values()))) if fg_fam else None,
            "foreground_share": float(fg.mean()),
            "too_short_2x": float(np.mean([v["too_short_2x"] for v in fam.values()])),
            "within_2x": float(np.mean([v["within_2x"] for v in fam.values()])),
            "all": summary(err), "per_family": fam, "per_level": lvl}


def baselines(train: pd.DataFrame, d: pd.DataFrame) -> dict[str, np.ndarray]:
    med = float(train[TARGET].median())
    hist = d.has_hist.to_numpy() == 1

    def from_hist(col):
        # history inputs are log2(1 + ns); the median when there is no history
        ns = np.exp2(d[col].to_numpy(np.float64)) - 1
        return np.where(hist, np.log2(np.clip(ns, 1, None)), med)

    Xtr = np.c_[train[FEATURES].to_numpy(np.float64), np.ones(len(train))]
    coef, *_ = np.linalg.lstsq(Xtr, train[TARGET].to_numpy(np.float64), rcond=None)
    return {
        "default 2.8ms": np.full(len(d), np.log2(DEFAULT_REQUEST_NS)),
        "global median": np.full(len(d), med),
        "prev burst": from_hist("log2_prev1"),
        "EWMA 1/2": from_hist("log2_ewma_fast"),
        "EWMA 1/8": from_hist("log2_ewma_slow"),
        "linear": np.c_[d[FEATURES].to_numpy(np.float64), np.ones(len(d))] @ coef,
    }


def print_results(name: str, res: dict[str, dict]) -> None:
    models = list(res)
    fams = sorted(next(iter(res.values()))["per_family"])
    print(f"\n=== {name}: {next(iter(res.values()))['all']['n']:,} wakeups")
    print(f"{'model':<14} {'PRIMARY':>8} {'too short':>9} {'within2x':>8} {'fg only':>8} | " +
          " ".join(f"{f[:10]:>10}" for f in fams))
    best = min(r["primary_mae_log2"] for r in res.values())
    for m in models:
        r = res[m]
        print(f"{m:<14} {r['primary_mae_log2']:8.3f}{'*' if r['primary_mae_log2'] == best else ' '}"
              f"{r['too_short_2x']:8.1%} {r['within_2x']:8.1%} "
              f"{r['foreground_primary_mae_log2'] if r['foreground_primary_mae_log2'] is not None else float('nan'):8.3f} | " +
              " ".join(f"{r['per_family'][f]['mae_log2']:10.3f}" for f in fams))
    print("PRIMARY = MAE log2 per family, averaged over families (* = best), all rows; "
          "fg only = the same on the workloads' own processes; per-family columns: MAE log2")


def verdict(results: dict[str, dict[str, dict]]) -> dict[str, bool]:
    """BurstNet beats a baseline only if it does on every verdict set present."""
    sets = [s for s in VERDICT_SETS if s in results]
    out = {}
    for b in next(iter(results.values())):
        if b == "BurstNet":
            continue
        out[b] = all(results[s]["BurstNet"]["primary_mae_log2"] < results[s][b]["primary_mae_log2"]
                     for s in sets)
    missing = [s for s in VERDICT_SETS if s not in results]
    print(f"\nBurstNet beats (on {', '.join(sets)}"
          f"{'; MISSING ' + ', '.join(missing) if missing else ''}): " +
          ", ".join(f"{b} {'yes' if v else 'NO'}" for b, v in out.items()))
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train_model(Xtr, ytr, Xva, yva, args, device) -> tuple[BurstNet, list[dict]]:
    mean = Xtr.mean(0)
    std = Xtr.std(0)
    std[std < 1e-6] = 1.0   # constant inputs (e.g. absent in this data) pass through
    model = BurstNet(Xtr.shape[1], args.hidden, mean, std).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.L1Loss()

    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # copies: input may be read-only
    Xtr_t, ytr_t, Xva_t, yva_t = t(Xtr), t(ytr), t(Xva), t(yva)

    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val = loss_fn(torch.clamp(model(Xva_t), LO, HI), yva_t).item()
        history.append({"epoch": epoch, "train_l1": total / len(perm), "val_l1": val})
        print(f"epoch {epoch:3d}  train L1 {total / len(perm):.4f} (unclamped)  val L1 {val:.4f} (clamped)")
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


def macs(n_in: int, hidden: list[int]) -> int:
    """Multiply-adds per prediction: what the kernel pays at every wakeup."""
    sizes = [n_in, *hidden, 1]
    return sum(a * b for a, b in zip(sizes, sizes[1:]))


def select_size(X, y, parts, args) -> tuple[BurstNet, list[dict], dict]:
    """Train every candidate; keep the smallest within the margin of the best,
    judged on validation (block 4) with the primary metric."""
    table = []
    for cand in args.candidates:
        hidden = [int(h) for h in cand.split(",")]
        print(f"\n--- candidate {cand}: {macs(len(FEATURES), hidden):,} multiply-adds")
        args.hidden = hidden
        torch.manual_seed(args.seed)
        model, history = train_model(X["train"], y["train"], X["val"], y["val"], args, args.device)
        with torch.no_grad():
            pv = model.cpu()(torch.tensor(X["val"])).numpy()
        val = evaluate(parts["val"], pv)["primary_mae_log2"]
        table.append({"hidden": hidden, "macs": macs(len(FEATURES), hidden), "val_primary": val,
                      "model": model, "history": history})
    best = min(t["val_primary"] for t in table)
    ok = [t for t in table if t["val_primary"] <= best + args.size_margin]
    chosen = min(ok, key=lambda t: t["macs"])
    print(f"\nsize selection (validation, block 4; margin {args.size_margin}):")
    for t in table:
        mark = " <- chosen" if t is chosen else ""
        print(f"  {str(t['hidden']):10} {t['macs']:6,} multiply-adds  val PRIMARY {t['val_primary']:.4f}{mark}")
    args.hidden = chosen["hidden"]
    info = [{k: v for k, v in t.items() if k not in ("model", "history")} for t in table]
    return chosen["model"], chosen["history"], {"candidates": info, "chosen": chosen["hidden"],
                                                 "margin": args.size_margin}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, nargs="+",
                    help="directory of per-capture CSVs (features.py --out-dir), or CSVs")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default models/<timestamp>)")
    ap.add_argument("--leave-out", metavar="FAMILY",
                    help="train without this family, test on it alone (block 5)")
    ap.add_argument("--per-cell", type=int, default=60_000,
                    help="training wakeups per (family, level) cell (validation: a fifth)")
    ap.add_argument("--max-proc-share", type=float, default=0.1,
                    help="most of a capture's quota one process may supply")
    ap.add_argument("--max-test-per-capture", type=int, default=200_000)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    ap.add_argument("--select-size", action="store_true",
                    help="choose the hidden layers among --candidates on validation")
    ap.add_argument("--candidates", nargs="+", default=["8", "16", "16,16", "32,32"],
                    help="hidden layer sizes to try, e.g. 16 16,16 (default: 8 16 16,16 32,32)")
    ap.add_argument("--size-margin", type=float, default=0.02,
                    help="keep the smallest candidate within this of the best (validation)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu is usually faster than a GPU for a model this small")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    try:
        parts = load(args.data, args)
    except ValueError as e:   # missing columns: an old dataset
        print(f"cannot read the data ({e}); regenerate it with features.py --out-dir",
              file=sys.stderr)
        return 1
    for s, d in parts.items():
        print(f"{s:12}: {len(d):9,} wakeups from {d.trace.nunique():3} captures, "
              f"families {sorted(d.family.unique())}")
    if "train" not in parts or "val" not in parts:
        print("no training or validation captures (blocks 1-4)", file=sys.stderr)
        return 1

    X = {s: d[FEATURES].to_numpy(np.float32) for s, d in parts.items()}
    y = {s: d[TARGET].to_numpy(np.float32) for s, d in parts.items()}
    t0 = time.time()
    selection = None
    if args.select_size:
        model, history, selection = select_size(X, y, parts, args)
    else:
        model, history = train_model(X["train"], y["train"], X["val"], y["val"], args, args.device)
    train_s = time.time() - t0

    results = {}
    model = model.cpu()
    for s in TEST_SETS:
        if s not in parts:
            continue
        preds = baselines(parts["train"], parts[s])
        with torch.no_grad():
            preds["BurstNet"] = model(torch.tensor(X[s])).numpy()
        results[s] = {m: evaluate(parts[s], p) for m, p in preds.items()}
        print_results(s, results[s])
    beats = verdict(results) if results else {}

    out = args.out or Path("models") / datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "features": FEATURES, "target": TARGET, "cap_ns": CAP_NS,
        "request_range_ns": [REQ_MIN_NS, REQ_MAX_NS], "hidden": args.hidden,
        "macs": macs(len(FEATURES), args.hidden), "size_selection": selection,
        "data": args.data, "leave_out": args.leave_out, "args": vars(args),
        "sizes": {s: len(d) for s, d in parts.items()},
        "captures": {s: sorted(d.trace.unique()) for s, d in parts.items()},
        "train_seconds": round(train_s, 1), "history": history,
        "results": results, "beats": beats,
    }
    save_model(model, out, meta)
    print(f"\nsaved model and metrics to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

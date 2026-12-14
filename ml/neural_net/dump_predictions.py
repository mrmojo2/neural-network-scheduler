#!/usr/bin/env python3
"""Write a model's predictions on the test split to an .npz (for plotting).

    ml/.venv/bin/python ml/neural_net/dump_predictions.py [MODEL_DIR] [OUT.npz]

Test split = block 5 at 50/100/200 % (as in train.py); at most 150k wakeups
per capture, sampled with a fixed seed. Saved per family: actual and
predicted log2 burst (both clamped to the request range) and the previous
burst (the best simple baseline on periodic and request-response).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import REQ_MAX_NS, REQ_MIN_NS, load_model, read_csv

HERE = Path(__file__).resolve().parent
FAMILIES = ["compile", "interactive", "io", "message-passing", "periodic", "request-response"]
PER_CAPTURE = 150_000


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "models" / "dataset-v1"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "data" / "pred-test-dataset-v1.npz"
    data = HERE / "data" / "dataset-v1"
    model, meta = load_model(model_dir)
    lo, hi = np.log2(REQ_MIN_NS), np.log2(REQ_MAX_NS)
    rng = np.random.default_rng(1)
    arrays = {}
    for fam in FAMILIES:
        parts = []
        for lvl in (50, 100, 200):
            df = read_csv(data / f"b5-{fam}-{lvl}.csv.zst")
            if len(df) > PER_CAPTURE:
                df = df.iloc[np.sort(rng.choice(len(df), PER_CAPTURE, replace=False))]
            parts.append(df)
        df = pd.concat(parts, ignore_index=True)
        with torch.no_grad():
            p = model(torch.as_tensor(df[meta["features"]].to_numpy(np.float32))).numpy()
        arrays[f"{fam}/pred"] = np.clip(p.reshape(-1), lo, hi).astype(np.float32)
        arrays[f"{fam}/actual"] = df[meta["target"]].to_numpy(np.float32)
        prev = np.log2(np.maximum(2 ** df["log2_prev1"].to_numpy() - 1, 1))
        arrays[f"{fam}/prev"] = np.clip(prev, lo, hi).astype(np.float32)
        print(f"{fam}: {len(df):,} wakeups", flush=True)
    np.savez_compressed(out, **arrays)
    print(f"written {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check that the kernel module's C arithmetic (burstnet_nn.h, compiled into
test_nn) gives exactly the numbers of the Python mirror in
ml/neural_net/export_kernel_model.py, for the given model: on dataset rows
(--data) or on random inputs.

    ../../ml/.venv/bin/python test_nn.py --model ../../ml/neural_net/models/<run> [--data DIR]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ml" / "neural_net"))
import export_kernel_model as ek  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, help="dataset (features.py --out-dir); default: random inputs")
    args = ap.parse_args()
    feats, q, cap_q8, *_ = ek.quantize(args.model)
    tmp = Path(tempfile.mkdtemp(prefix="burstnet-test-"))
    ek.write_header(feats, q, cap_q8, args.model, tmp / "burstnet_model.h")   # this model's header
    # compiled in tmp: "burstnet_model.h" must be this model's, never a stale one beside test_nn.c
    (tmp / "test_nn.c").write_text((HERE / "test_nn.c").read_text())
    subprocess.run(["cc", "-O2", "-Wall", f"-I{tmp}", "-I", str(HERE), "-o", str(tmp / "test_nn"),
                    str(tmp / "test_nn.c")], check=True)
    rng = np.random.default_rng(0)

    if args.data:
        from common import data_files, read_csv
        import pandas as pd
        d = pd.concat([read_csv(f, usecols=feats) for f in data_files([args.data])])
        X = d.sample(min(args.rows, len(d)), random_state=0)[feats].to_numpy(np.float64)
    else:   # plausible values: log2 inputs 0..30, everything else 0..1
        X = np.where([f.startswith("log2_") for f in feats],
                     rng.uniform(0, 30, (args.rows, len(feats))),
                     rng.integers(0, 2, (args.rows, len(feats))).astype(np.float64))
    Xq = np.zeros(X.shape, np.int64)
    for i, f in enumerate(feats):
        if f.startswith("log2_") and f != "log2_weight":
            Xq[:, i] = ek.l1p_q8(np.maximum(np.round(np.exp2(X[:, i]) - 1), 0).astype(np.uint64))
        else:
            Xq[:, i] = np.round(X[:, i] * 256).astype(np.int64)
    raw = np.concatenate([np.arange(0, 5000), rng.integers(0, 2**40, 20000),
                          (2 ** np.arange(0, 40)).astype(np.int64) - 1,
                          (2 ** np.arange(0, 40)).astype(np.int64)]).astype(np.uint64)
    ys = np.arange(0, cap_q8 + 1)

    lines = ["F " + " ".join(map(str, r)) for r in Xq.tolist()]
    lines += [f"L {v}" for v in raw.tolist()] + [f"E {y}" for y in ys.tolist()]
    out = subprocess.run([str(tmp / "test_nn")], input="\n".join(lines), text=True,
                         capture_output=True, check=True).stdout.split()
    out = np.array(out, dtype=object)
    n1, n2 = len(Xq), len(raw)
    c_fwd = out[:n1].astype(np.int64)
    c_l1p = out[n1:n1 + n2].astype(np.int64)
    c_exp = np.array([int(v) for v in out[n1 + n2:]], dtype=object)

    py_fwd = ek.int_forward(Xq, q)
    py_l1p = ek.l1p_q8(raw)
    py_exp = np.array([int(v) for v in ek.exp2_q8(ys)], dtype=object)
    ok = True
    for name, a, b in [("forward", c_fwd, py_fwd), ("l1p_q8", c_l1p, py_l1p),
                       ("exp2_q8", c_exp, py_exp)]:
        bad = int(np.sum(a != b))
        print(f"{name:8} {len(a):6d} cases  mismatches {bad}")
        ok &= bad == 0
    l1p_err = np.abs(c_l1p / 256 - np.log2(raw.astype(np.float64) + 1)).max()
    print(f"l1p_q8 vs exact log2(1+x): max error {l1p_err:.4f} log2")
    print("OK: C and Python agree exactly" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

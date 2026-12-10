#!/usr/bin/env python3
"""Measure inference latency of a trained BurstNet (TorchScript, from Python).

Usage:
    python ml_benchmark.py MODEL_DIR [--iters 10000] [--warmup 200] [--batch 1]

- warm-up runs are excluded (JIT, allocator and cache warm-up)
- reports mean, median, std and p95/p99 tail latency

This measures PyTorch called from Python. It is NOT the cost the scheduler will
pay: a sched_ext scheduler cannot call PyTorch. The real options are a
userspace agent that writes predictions into a BPF map (its cost is off the
scheduling path, but the predictions arrive late), or a fixed-point port of the
network running inside BPF (measure that with kernel.bpf_stats_enabled). Use
this number only as an upper reference and to compare model sizes.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch


def benchmark(model, x, device, iters: int, warmup: int) -> list[int]:
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
            sync()
        timings = []
        for _ in range(iters):
            start = time.perf_counter_ns()
            model(x)
            sync()
            timings.append(time.perf_counter_ns() - start)
    return timings


def report(timings_ns: list[int], batch: int) -> None:
    us = sorted(t / 1000 for t in timings_ns)
    n = len(us)
    print(f"\nSamples          : {n}  (batch {batch})")
    print(f"Mean             : {statistics.mean(us):.3f} us")
    print(f"Median (p50)     : {statistics.median(us):.3f} us")
    print(f"Std dev          : {statistics.stdev(us) if n > 1 else 0.0:.3f} us")
    print(f"Min / Max        : {us[0]:.3f} us / {us[-1]:.3f} us")
    print(f"p95              : {us[int(n * 0.95)]:.3f} us")
    print(f"p99              : {us[int(n * 0.99)]:.3f} us")
    print(f"Per prediction   : {statistics.median(us) / batch:.3f} us (median / batch)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--iters", type=int, default=10_000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1,
                    help="predictions per call (a userspace agent would batch)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    meta = json.loads((args.model_dir / "meta.json").read_text())
    model = torch.jit.load(str(args.model_dir / "model.ts"), map_location=device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {args.model_dir}: {len(meta['features'])} inputs, hidden {meta['hidden']}, "
          f"{n_params:,} parameters, device {device}")

    # Input values don't matter: an MLP has no data-dependent control flow.
    x = torch.zeros(args.batch, len(meta["features"]), device=device)
    report(benchmark(model, x, device, args.iters, args.warmup), args.batch)


if __name__ == "__main__":
    main()

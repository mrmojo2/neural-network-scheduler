#!/usr/bin/env python3
"""Figures for experiment 01 and the dataset-v1 model -> experiments/figures/.

    python3 tools/plot_results.py            # all figures
    python3 tools/plot_results.py --no-pred  # skip predicted-vs-actual (reads the test set)

  exp01-effects.png       primary-metric ratio vs A' with 95 % intervals, per cell
  exp01-metrics.png       every metric, every run, per treatment (5 dots + median)
  model-training.png      train / validation L1 per epoch, each size candidate
  model-pred-vs-actual.png  predicted vs actual burst on the test set, per family
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "experiments" / "figures"
RUNS = ROOT / "runs" / "exp01-r1"
MODEL = ROOT / "ml" / "neural_net" / "models" / "dataset-v1"
DATA = ROOT / "ml" / "neural_net" / "data" / "dataset-v1"

# reference palette (dataviz skill), light mode
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TREAT = ["A", "Ap", "B", "C"]
TLABEL = {"A": "A default", "Ap": "A′ dry run", "B": "B network", "C": "C 0.25 ms"}
TCOLOR = {"A": "#8c8c8c", "Ap": "#8c8c8c", "B": BLUE, "C": ORANGE}
BENCH = ["schbench", "aquarium", "periodic", "compile"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False})


def load_runs():
    sys.path.insert(0, str(ROOT / "benchmark"))
    import analyze_exp01
    return analyze_exp01.load(RUNS)


# ---------------------------------------------------------------------------
def fig_effects():
    rows = json.loads((RUNS / "analysis.json").read_text())
    comps = [("B vs Ap", "B network / A′", BLUE), ("C vs Ap", "C 0.25 ms / A′", ORANGE),
             ("Ap vs A", "A′ dry run / A (module cost)", AQUA)]
    cells = [(b, l) for b in BENCH for l in (100, 200)]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    off = {c[0]: o for c, o in zip(comps, (-0.22, 0, 0.22))}
    for comp, label, col in comps:
        for i, (b, l) in enumerate(cells):
            r = next(r for r in rows if r["comparison"] == comp and r["benchmark"] == b
                     and r["level"] == l)
            y = i + off[comp]
            ax.plot(r["ci95"], [y, y], color=col, lw=2, solid_capstyle="round")
            hollow = r["verdict"] == "no change"
            ax.plot(r["ratio"], y, "o", ms=7, mfc="white" if hollow else col, mec=col,
                    mew=2, label=label if i == 0 else None)
            if r["verdict"] == "hurts" and r["guards"] and \
                    any(g["worse_by"] > 0.05 for g in r["guards"]):
                ax.text(r["ci95"][1] * 1.04, y, "guard ✕", va="center", fontsize=7, color=INK2)
    ax.axvline(1, color=INK, lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.125, 0.25, 0.5, 1, 1.5])
    ax.set_xticklabels(["0.125", "0.25", "0.5", "1", "1.5"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(cells)))
    prim = {"schbench": "request p99", "aquarium": "frame time p99",
            "periodic": "wake lateness p99", "compile": "wall time"}
    ax.set_yticklabels([f"{b} {l} %\n{prim[b]}" for b, l in cells], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ratio of medians (log scale); left of 1 = better, right = worse")
    ax.set_title("Experiment 01: primary metric relative to A′, 95 % bootstrap interval\n"
                 "filled = interval excludes 1; hollow = no change; 'guard ✕' = a guard "
                 "metric >5 % worse", loc="left", fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=col, mfc=col, ms=7, lw=2, label=label)
               for _, label, col in comps]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3, fontsize=8)
    fig.savefig(FIG / "exp01-effects.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
METRICS = {  # benchmark -> [(key, label, lower is better)]
    "schbench": [("request_latency_p99_us", "request latency p99 (µs)", True),
                 ("request_latency_p50_us", "request latency p50 (µs)", True),
                 ("rps_p50", "requests/s (p50)", False)],
    "aquarium": [("frametime_p99_ms", "frame time p99 (ms)", True),
                 ("fps_avg", "average fps", False),
                 ("stutter_pct", "stutter (% frames)", True)],
    "periodic": [("wake_lateness_p99_us", "wake lateness p99 (µs)", True),
                 ("wake_lateness_p50_us", "wake lateness p50 (µs)", True),
                 ("missed_share", "share of periods missed", True)],
    "compile": [("wall_s", "wall time (s)", True)],
}
COMMON = [("ctxt_per_s", "context switches/s", None),
          ("background_cpus", "background CPUs used\n(stress-ng throughput)", False)]


def strip(ax, data, bench, level, key):
    for x, t in enumerate(TREAT):
        v = [m[key] for m in data[(bench, level, t)].values()]
        jitter = np.linspace(-0.12, 0.12, len(v))
        ax.scatter(x + jitter, v, s=14, color=TCOLOR[t], alpha=0.55, lw=0)
        med = statistics.median(v)
        ax.plot([x - 0.25, x + 0.25], [med, med], color=TCOLOR[t], lw=2.5,
                solid_capstyle="round")
    ax.set_xticks(range(len(TREAT)))
    ax.set_xticklabels(["A", "A′", "B", "C"])
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(TREAT) - 0.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.06)   # magnitudes: a zoomed axis would inflate 1 % differences


def fig_metrics(data):
    for bench in BENCH:
        mets = METRICS[bench] + COMMON
        fig, axes = plt.subplots(len(mets), 2, figsize=(6.4, 1.75 * len(mets) + 0.6),
                                 squeeze=False)
        for r, (key, label, lower) in enumerate(mets):
            for c, level in enumerate((100, 200)):
                ax = axes[r][c]
                strip(ax, data, bench, level, key)
                if r == 0:
                    ax.set_title(f"{level} % load", fontsize=9)
                if c == 0:
                    arrow = "" if lower is None else (" ↓ better" if lower else " ↑ better")
                    ax.set_ylabel(label + arrow, fontsize=8)
        fig.suptitle(f"Experiment 01 — {bench}: each dot one run (5 blocks), bar = median; axes from 0.\n"
                     "A default, A′ module loaded (dry run), B network requests, "
                     "C 0.25 ms for all", x=0.02, ha="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"exp01-{bench}.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
def fig_training():
    log = (MODEL / "train.log").read_text().splitlines()
    cands, cur = {}, None
    for line in log:
        m = re.match(r"--- candidate ([\d,]+): ([\d,]+) multiply-adds", line)
        if m:
            cur = m.group(1)
            cands[cur] = {"macs": m.group(2), "ep": [], "tr": [], "va": []}
            continue
        m = re.match(r"epoch\s+(\d+)\s+train L1 ([\d.]+).*val L1 ([\d.]+)", line)
        if m and cur:
            cands[cur]["ep"].append(int(m.group(1)))
            cands[cur]["tr"].append(float(m.group(2)))
            cands[cur]["va"].append(float(m.group(3)))
    chosen = str(json.loads((MODEL / "meta.json").read_text()).get("hidden", ["8"]))
    fig, axes = plt.subplots(1, len(cands), figsize=(10, 3.2), sharey=True)
    for ax, (name, d) in zip(axes, cands.items()):
        ax.plot(d["ep"], d["tr"], color=BLUE, lw=2, label="train (unclamped)")
        ax.plot(d["ep"], d["va"], color=ORANGE, lw=2, label="validation (clamped)")
        best = int(np.argmin(d["va"]))
        ax.plot(d["ep"][best], d["va"][best], "o", ms=7, mfc="white", mec=ORANGE, mew=2)
        ax.annotate(f"best {d['va'][best]:.3f}\n(epoch {d['ep'][best]})",
                    (d["ep"][best], d["va"][best]), xytext=(0, 18),
                    textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
        arch = "21-" + "-".join(name.split(",")) + "-1"
        tag = "  ← chosen" if name == "8" else ""
        ax.set_title(f"{arch} ({d['macs']} MACs){tag}", fontsize=8.5)
        ax.set_xlabel("epoch")
        ax.set_ylim(0.15, 0.45)
    axes[0].set_ylabel("L1 loss, log2 burst")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Training curves (dataset-v1): the network converges in ~20 epochs; "
                 "early stop after 8 epochs without validation improvement.\n"
                 "Epoch 1-2 losses (up to 9.5) are off the top of the axis. "
                 "Smallest net within 0.02 of the best validation was chosen.",
                 x=0.02, ha="left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "model-training.png")
    plt.close(fig)
    return chosen


# ---------------------------------------------------------------------------
PRED = ROOT / "ml" / "neural_net" / "data" / "pred-test-dataset-v1.npz"


def fig_pred_vs_actual():
    """Reads PRED, written by ml/neural_net/dump_predictions.py (torch lives in ml/.venv)."""
    z = np.load(PRED)
    fams = ["compile", "interactive", "io", "message-passing", "periodic", "request-response"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8), sharex=True, sharey=True)
    for ax, fam in zip(axes.flat, fams):
        p, y, prev = z[f"{fam}/pred"], z[f"{fam}/actual"], z[f"{fam}/prev"]
        to_ms = lambda v: np.clip(np.exp2(v.astype(np.float64)) / 1e6, 0.25, 12)  # noqa: E731
        h = ax.hist2d(to_ms(y), to_ms(p), bins=[np.geomspace(0.25, 12, 40)] * 2,
                      cmap="Blues", norm=matplotlib.colors.LogNorm(), rasterized=True)
        ax.plot([0.25, 12], [0.25, 12], color=INK, lw=1)
        ax.plot([0.25, 6], [0.5, 12], color=INK2, lw=0.8, ls="--")
        ax.plot([0.5, 12], [0.25, 6], color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        mae = np.abs(p - y).mean()
        w2 = (np.abs(p - y) <= 1).mean()
        mae_prev = np.abs(prev - y).mean()
        floor = (y <= np.log2(0.25e6) + 1e-3).mean()
        ax.set_title(f"{fam}\n{len(y):,} wakeups, {floor:.0%} at the floor\n"
                     f"network MAE {mae:.3f}, within 2× {w2:.0%}\n"
                     f"prev-burst MAE {mae_prev:.3f}", fontsize=8)
        ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel("actual burst (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted request (ms)")
    for ax in axes.flat:
        ax.set_xticks([0.25, 1, 4, 12])
        ax.set_xticklabels(["0.25", "1", "4", "12"])
        ax.set_yticks([0.25, 1, 4, 12])
        ax.set_yticklabels(["0.25", "1", "4", "12"])
    fig.subplots_adjust(hspace=0.45, top=0.84)
    fig.colorbar(h[3], ax=axes, shrink=0.6, label="wakeups per cell (log)")
    fig.suptitle("Predicted vs actual burst on the test set (block 5, 50/100/200 %; "
                 "up to 150k wakeups per capture sampled; both clamped to 0.25-12 ms).\nSolid line = perfect; "
                 "dashed = within a factor of 2. Most mass sits in the bottom-left corner "
                 "(bursts at the 0.25 ms floor).", x=0.02, ha="left", fontsize=8.5)
    fig.savefig(FIG / "model-pred-vs-actual.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pred", action="store_true")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_effects()
    fig_metrics(load_runs())
    fig_training()
    if not a.no_pred:
        fig_pred_vs_actual()
    for f in sorted(FIG.glob("*.png")):
        print(f)


if __name__ == "__main__":
    main()

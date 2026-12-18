#!/usr/bin/env python3
"""Figures for experiment 01 and the dataset-v1 model, one figure per file.

    python3 tools/plot_results.py                      # everything, PNG, treatments A A' B
    python3 tools/plot_results.py --treat A,Ap,B,C     # put C back in
    python3 tools/plot_results.py --format pdf         # vector output for the report
    python3 tools/plot_results.py --no-titles          # no titles (use the report's captions)
    python3 tools/plot_results.py --only exp01         # or: --only model
    python3 tools/plot_results.py --no-pred            # skip predicted-vs-actual

Output (experiments/figures/):
  exp01/effects.<fmt>                       primary metric / A', 95 % interval, every cell
  exp01/<bench>/<metric>.<fmt>              one metric of one benchmark, 100 % and 200 %
  model/training-21-<hidden>-1.<fmt>        train / validation loss per epoch, one candidate
  model/pred-vs-actual-<family>.<fmt>       predicted vs actual burst, one workload family

Predicted-vs-actual reads ml/neural_net/data/pred-test-dataset-v1.npz, written by
`ml/.venv/bin/python ml/neural_net/dump_predictions.py` (torch is only in the venv;
this script needs only matplotlib + numpy, i.e. the system python3).

Everything you would want to tweak for a report is in the STYLE / LABELS blocks below.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "experiments" / "figures"
RUNS = ROOT / "runs" / "exp01-r1"
MODEL = ROOT / "ml" / "neural_net" / "models" / "dataset-v1"
PRED = ROOT / "ml" / "neural_net" / "data" / "pred-test-dataset-v1.npz"

# ============================================================================
# STYLE — change here for the report
# ============================================================================
FORMAT = "png"            # --format overrides: png | pdf | svg
DPI = 200                 # raster resolution (png only)
SIZE_METRIC = (5.0, 3.2)  # inches, one metric figure
SIZE_EFFECTS = (6.5, 4.4)
SIZE_TRAINING = (4.2, 3.0)
SIZE_PRED = (4.2, 3.8)
TITLES = True             # --no-titles turns them off
TITLE_LOC = "center"      # title alignment: "center" | "left" | "right"

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.bbox": "tight", "legend.frameon": False,
})

# ============================================================================
# LABELS
# ============================================================================
TREAT_ALL = ["A", "Ap", "B", "C"]
TLABEL = {"A": "A", "Ap": "A′", "B": "B", "C": "C"}
TLONG = {"A": "A: default 2.8 ms", "Ap": "A′: module loaded, dry run",
         "B": "B: network requests", "C": "C: 0.25 ms for all"}
TCOLOR = {"A": GREY, "Ap": GREY, "B": BLUE, "C": ORANGE}
LEVELS = [100, 200]

# benchmark -> [(metrics.json key, axis label, lower is better)]
METRICS = {
    "schbench": [("request_latency_p99_us", "request latency p99 (µs)", True),
                 ("request_latency_p50_us", "request latency p50 (µs)", True),
                 ("request_latency_p999_us", "request latency p99.9 (µs)", True),
                 ("rps_p50", "requests per second (p50)", False)],
    "aquarium": [("frametime_p99_ms", "frame time p99 (ms)", True),
                 ("frametime_p50_ms", "frame time p50 (ms)", True),
                 ("fps_avg", "average fps", False),
                 ("stutter_pct", "stutter (% of frames)", True)],
    "periodic": [("wake_lateness_p99_us", "wake lateness p99 (µs)", True),
                 ("wake_lateness_p50_us", "wake lateness p50 (µs)", True),
                 ("wake_lateness_p999_us", "wake lateness p99.9 (µs)", True),
                 ("missed_share", "share of periods missed", True)],
    "compile": [("wall_s", "wall time (s)", True)],
}
# recorded in every run, plotted for every benchmark
COMMON = [("ctxt_per_s", "context switches per second", None),
          ("background_cpus", "stress-ng CPU time (CPU-s per s)", False)]

PRIMARY = {"schbench": "request latency p99", "aquarium": "frame time p99",
           "periodic": "wake lateness p99", "compile": "wall time"}


def fmt(v):
    """Median label: 10,608 / 62.9 / 0.297."""
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.3g}"


def save(fig, path):
    path = path.with_suffix("." + FORMAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(path.relative_to(ROOT))


def title(ax, text):
    if TITLES:
        ax.set_title(text, loc=TITLE_LOC, fontsize=9)


# ============================================================================
# Experiment 01: one figure per metric
# ============================================================================
def load_runs():
    """{(bench, level, treatment): {block: metrics dict}}, accepted clean runs only."""
    sys.path.insert(0, str(ROOT / "benchmark"))
    import analyze_exp01
    return analyze_exp01.load(RUNS)


def fig_metric(data, bench, key, label, lower, treats):
    """Dots = the 5 blocks, bar = median, number under the tick = median. Groups = load level."""
    fig, ax = plt.subplots(figsize=SIZE_METRIC)
    n = len(treats)
    xt, xl = [], []
    for g, level in enumerate(LEVELS):
        base = g * (n + 1)
        for i, t in enumerate(treats):
            x = base + i
            v = [m[key] for m in data[(bench, level, t)].values() if key in m]
            if not v:
                continue
            ax.scatter(x + np.linspace(-0.15, 0.15, len(v)), v, s=16,
                       color=TCOLOR[t], alpha=0.55, lw=0, zorder=3)
            med = statistics.median(v)
            ax.plot([x - 0.3, x + 0.3], [med, med], color=TCOLOR[t], lw=2.5,
                    solid_capstyle="round", zorder=4)
            xt.append(x)
            xl.append(f"{TLABEL[t]}\n{fmt(med)}")  # median printed under the tick
        ax.text(base + (n - 1) / 2, -0.24, f"{level} % load", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=8.5)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.set_xlim(-0.7, (len(LEVELS) - 1) * (n + 1) + n - 0.3)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)  # from 0: a zoomed axis would inflate 1 % gaps
    arrow = "" if lower is None else ("  (lower is better)" if lower else "  (higher is better)")
    ax.set_ylabel(label, fontsize=8.5)
    title(ax, f"{bench}: {label}{arrow}")
    save(fig, FIG / "exp01" / bench / key.replace("p999", "p99.9").replace(".", "_"))


def fig_metrics(data, treats):
    for bench, mets in METRICS.items():
        for key, label, lower in mets + COMMON:
            fig_metric(data, bench, key, label, lower, treats)


def fig_effects(treats):
    """Forest plot from runs/exp01-r1/analysis.json (benchmark/analyze_exp01.py --json)."""
    rows = json.loads((RUNS / "analysis.json").read_text())
    comps = [("B vs Ap", "B / A′", BLUE, "B"), ("C vs Ap", "C / A′", ORANGE, "C"),
             ("Ap vs A", "A′ / A (cost of the loaded module)", AQUA, "Ap")]
    comps = [c for c in comps if c[3] in treats]
    cells = [(b, l) for b in METRICS for l in LEVELS]
    offs = np.linspace(-0.2, 0.2, len(comps)) if len(comps) > 1 else [0]
    fig, ax = plt.subplots(figsize=SIZE_EFFECTS)
    for (comp, label, col, _), off in zip(comps, offs):
        for i, (b, l) in enumerate(cells):
            r = next(r for r in rows if r["comparison"] == comp and r["benchmark"] == b
                     and r["level"] == l)
            y = i + off
            ax.plot(r["ci95"], [y, y], color=col, lw=2, solid_capstyle="round")
            hollow = r["verdict"] == "no change"
            ax.plot(r["ratio"], y, "o", ms=7, mfc="white" if hollow else col, mec=col, mew=2)
            if r["verdict"] == "hurts" and any(g["worse_by"] > 0.05 for g in r["guards"]):
                ax.text(r["ci95"][1] * 1.04, y, "guard ✕", va="center", fontsize=7, color=INK2)
    ax.axvline(1, color=INK, lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.125, 0.25, 0.5, 1, 1.5])
    ax.set_xticklabels(["0.125", "0.25", "0.5", "1", "1.5"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([f"{b} {l} %\n{PRIMARY[b]}" for b, l in cells], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ratio of medians (log scale): left of 1 = better, right = worse")
    title(ax, "Primary metric, ratio of medians with 95 % bootstrap interval\n"
              "filled = interval excludes 1; hollow = no change; "
              "guard ✕ = a guard metric > 5 % worse")
    handles = [Line2D([], [], marker="o", color=c[2], mfc=c[2], ms=7, lw=2, label=c[1])
               for c in comps]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.12),
              ncol=len(comps), fontsize=8)
    save(fig, FIG / "exp01" / "effects")


# ============================================================================
# Model: training curves, one figure per size candidate
# ============================================================================
def parse_train_log():
    cands, cur = {}, None
    for line in (MODEL / "train.log").read_text().splitlines():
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
    return cands


def fig_training(chosen="8", ylim=(0.15, 0.45)):
    for name, d in parse_train_log().items():
        arch = "21-" + "-".join(name.split(",")) + "-1"
        fig, ax = plt.subplots(figsize=SIZE_TRAINING)
        ax.plot(d["ep"], d["tr"], color=BLUE, lw=2, label="training (unclamped)")
        ax.plot(d["ep"], d["va"], color=ORANGE, lw=2, label="validation (clamped)")
        best = int(np.argmin(d["va"]))
        ax.plot(d["ep"][best], d["va"][best], "o", ms=7, mfc="white", mec=ORANGE, mew=2)
        ax.annotate(f"best {d['va'][best]:.3f} (epoch {d['ep'][best]})",
                    (d["ep"][best], d["va"][best]), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
        ax.set_xlabel("epoch")
        ax.set_ylabel("L1 loss (log2 of burst in ns)")
        ax.set_ylim(*ylim)  # epochs 1-2 (loss up to 9.5) are above the axis
        ax.legend(fontsize=7.5, loc="upper right")
        title(ax, "Training curve")  # the network size is in the file name
        save(fig, FIG / "model" / f"training-{arch}")


# ============================================================================
# Model: predicted vs actual, one figure per workload family
# ============================================================================
FAMILIES = ["compile", "interactive", "io", "message-passing", "periodic", "request-response"]
LO_MS, HI_MS = 0.25, 12.0  # the module's clamp


def to_ms(v):
    return np.clip(np.exp2(v.astype(np.float64)) / 1e6, LO_MS, HI_MS)


def fig_pred_vs_actual():
    z = np.load(PRED)
    bins = np.geomspace(LO_MS, HI_MS, 40)
    ticks = [0.25, 0.5, 1, 2, 4, 8, 12]
    for fam in FAMILIES:
        p, y, prev = z[f"{fam}/pred"], z[f"{fam}/actual"], z[f"{fam}/prev"]
        fig, ax = plt.subplots(figsize=SIZE_PRED)
        h = ax.hist2d(to_ms(y), to_ms(p), bins=[bins, bins], cmap="Blues",
                      norm=matplotlib.colors.LogNorm(), rasterized=True)
        ax.plot([LO_MS, HI_MS], [LO_MS, HI_MS], color=INK, lw=1, label="perfect")
        ax.plot([LO_MS, HI_MS / 2], [2 * LO_MS, HI_MS], color=INK2, lw=0.8, ls="--",
                label="within 2×")
        ax.plot([2 * LO_MS, HI_MS], [LO_MS, HI_MS / 2], color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks(ticks)
            axis.set_ticklabels([f"{t:g}" for t in ticks])
            axis.set_minor_formatter(NullFormatter())
        ax.grid(False)
        ax.set_xlabel("actual burst (ms)")
        ax.set_ylabel("predicted request (ms)")
        fig.colorbar(h[3], ax=ax, label="wakeups per cell (log)")
        mae, w2 = np.abs(p - y).mean(), (np.abs(p - y) <= 1).mean()
        mae_prev = np.abs(prev - y).mean()
        floor = (y <= np.log2(LO_MS * 1e6) + 1e-3).mean()
        ax.legend(loc="upper left", fontsize=7.5)
        ax.text(0.98, 0.03,
                f"{len(y):,} wakeups, {floor:.0%} at 0.25 ms\n"
                f"network MAE {mae:.3f} (log2), within 2× {w2:.0%}\n"
                f"previous-burst MAE {mae_prev:.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2)
        title(ax, f"Predicted vs actual burst: {fam} (test set)")
        save(fig, FIG / "model" / f"pred-vs-actual-{fam}")


# ============================================================================
def main():
    global FORMAT, TITLES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--treat", default="A,Ap,B", help="treatments to show (A,Ap,B,C)")
    ap.add_argument("--format", default=FORMAT, choices=["png", "pdf", "svg"])
    ap.add_argument("--no-titles", action="store_true")
    ap.add_argument("--only", choices=["exp01", "model"])
    ap.add_argument("--no-pred", action="store_true")
    a = ap.parse_args()
    FORMAT, TITLES = a.format, not a.no_titles
    treats = [t for t in TREAT_ALL if t in a.treat.split(",")]

    if a.only in (None, "exp01"):
        fig_effects(treats)
        fig_metrics(load_runs(), treats)
    if a.only in (None, "model"):
        fig_training()
        if not a.no_pred:
            fig_pred_vs_actual()


if __name__ == "__main__":
    main()

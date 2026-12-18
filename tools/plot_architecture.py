#!/usr/bin/env python3
"""Neuron-level diagram of BurstNet 21-8-1 -> experiments/figures/model/.

    python3 tools/plot_architecture.py            # PNG and PDF

Every input connects to every hidden neuron (21 x 8 weights), every hidden
neuron to the output (8 weights). Edit FEATURES / labels below to change it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "figures" / "model" / "burstnet-architecture"

FEATURES = ["log2_nr_running", "log2_sleep", "has_sleep", "is_new", "has_waker",
            "waker_same_tgid", "waker_idle", "log2_weight", "is_batch", "is_idle_policy",
            "has_hist", "log2_hist_n", "log2_prev1", "log2_prev2", "log2_prev3",
            "log2_ewma_fast", "log2_ewma_slow", "log2_ewma_absdev", "ewma_preempted",
            "log2_ewma_sleep", "prev_block_io"]
N_HIDDEN = 8

BLUE, BLUE_L = "#257de0", "#dcebfb"
ORANGE, ORANGE_L = "#f47230", "#fde3d6"
INK, INK2, GREY_L = "#191919", "#666666", "#f2f2f2"
EDGE_IN = "#a9c0dc"

S = 0.6                                        # vertical distance between inputs
X_IN, X_H, X_OUT, X_RES = 0.0, 5.0, 8.0, 10.4  # column positions
BOX_W, BOX_H, R_H, R_OUT = 3.2, 0.42, 0.3, 0.36


def main():
    n = len(FEATURES)
    ys_in = [(n - 1 - i) * S for i in range(n)]                 # top to bottom
    mid = (n - 1) * S / 2
    step_h = 1.1
    ys_h = [mid + (N_HIDDEN - 1) / 2 * step_h - j * step_h for j in range(N_HIDDEN)]

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_xlim(-1.9, 13.9)
    ax.set_ylim(-1.0, n * S + 1.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # connections first, so nodes sit on top
    for y in ys_in:
        for yh in ys_h:
            ax.plot([X_IN + BOX_W / 2, X_H - R_H], [y, yh], color=EDGE_IN, lw=0.4, zorder=1)
    for yh in ys_h:
        ax.plot([X_H + R_H, X_OUT - R_OUT], [yh, mid], color=ORANGE, lw=0.9, zorder=1)
    ax.annotate("", xy=(X_RES - 0.75, mid), xytext=(X_OUT + R_OUT, mid),
                arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.2), zorder=1)

    # input boxes
    for i, (f, y) in enumerate(zip(FEATURES, ys_in)):
        ax.add_patch(FancyBboxPatch((X_IN - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=BLUE_L, ec=BLUE, lw=1, zorder=2))
        ax.text(X_IN, y, f"{i + 1}. {f}", ha="center", va="center", fontsize=8,
                color=INK, zorder=3)
    # hidden neurons
    for j, yh in enumerate(ys_h):
        ax.add_patch(Circle((X_H, yh), R_H, fc=ORANGE_L, ec=ORANGE, lw=1.2, zorder=2))
        ax.text(X_H, yh, f"h{j + 1}", ha="center", va="center", fontsize=9, zorder=3)
    # output neuron
    ax.add_patch(Circle((X_OUT, mid), R_OUT, fc=ORANGE_L, ec=ORANGE, lw=1.2, zorder=2))
    ax.text(X_OUT, mid, "ŷ", ha="center", va="center", fontsize=11, zorder=3)
    # result box
    ax.add_patch(FancyBboxPatch((X_RES - 0.7, mid - 0.75), 3.4, 1.5,
                                boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=GREY_L, ec=INK2, lw=1, zorder=2))
    ax.text(X_RES + 1.0, mid + 0.3, "ŷ = log2 of the\npredicted burst (ns)", ha="center",
            va="center", fontsize=9, weight="bold", zorder=3)
    ax.text(X_RES + 1.0, mid - 0.4, "clamped to 0.25–12 ms\nrequest = 2^ŷ ns",
            ha="center", va="center", fontsize=8.5, color=INK, zorder=3)

    # layer headings
    top = (n - 1) * S + 0.55
    heads = [(X_IN, "Input layer", "21 features, standardised (x − μ) / σ"),
             (X_H, "Hidden layer", "8 neurons, ReLU"),
             (X_OUT, "Output layer", "1 neuron, linear")]
    for x, h, sub in heads:
        ax.text(x, top + 0.3, h, ha="center", va="bottom", fontsize=10.5, weight="bold")
        ax.text(x, top + 0.25, sub, ha="center", va="top", fontsize=8.5, color=INK2)
    ax.text((X_IN + BOX_W / 2 + X_H) / 2, -0.7, "21 × 8 weights + 8 biases", ha="center",
            fontsize=8.5, color=INK2)
    ax.text((X_H + X_OUT) / 2, -0.7, "8 weights + 1 bias", ha="center", fontsize=8.5,
            color=INK2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=200, bbox_inches="tight")
        print(OUT.with_suffix("." + ext).relative_to(ROOT))


if __name__ == "__main__":
    main()

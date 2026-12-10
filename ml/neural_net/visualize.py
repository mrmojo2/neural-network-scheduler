#!/usr/bin/env python3
"""Render a trained BurstNet's autograd graph with torchviz (needs graphviz).

Usage:
    python visualize.py MODEL_DIR

Writes MODEL_DIR/graph.png (and the graphviz source MODEL_DIR/graph).
"""
import sys
from pathlib import Path

import torch
from torchviz import make_dot

from common import load_model


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    model_dir = Path(sys.argv[1])
    model, meta = load_model(model_dir)

    x = torch.zeros(1, len(meta["features"]), requires_grad=True)
    dot = make_dot(model(x), params=dict(model.named_parameters()),
                   show_attrs=True, show_saved=True)
    dot.format = "png"
    out = dot.render(str(model_dir / "graph"))
    print(f"Graph written to: {out}")


if __name__ == "__main__":
    main()

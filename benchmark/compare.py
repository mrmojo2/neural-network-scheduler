#!/usr/bin/env python3
"""Side-by-side table of benchmark results (mean ± std over runs).

Usage:
    python compare.py [CONFIG ...]      # default: every directory in runs/

Each CONFIG is a directory under runs/ written by benchmark.py
(e.g. 01-eevdf 01-request500). Cache counters are omitted; they are
dominated by the workload, not the scheduler.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "runs"
BENCHES = ["cpu", "matrix", "schbench", "mixed"]
SKIP = {"run", "timestamp", "cache_misses", "cache_references"}


def load(cfg: str, bench: str) -> list[dict[str, str]]:
    path = RESULTS / cfg / f"{bench}.csv"
    return list(csv.DictReader(path.open())) if path.exists() else []


# Per-run snapshots and bookkeeping; the fixed state is everything else.
IGNORE_SYSTEM = {"git_commit", "start", "end", "check", "throttled",
                 "changed_during_run", "temp_gate_waited_s", "busy_waited_s"}


def check_comparable(cfgs: list[str]) -> None:
    """Warn when the runs differ in more than one setting (config.json) or in
    the machine state (system.json): then the comparison has a confound."""
    for fname, ignore in (("config.json", set()), ("system.json", IGNORE_SYSTEM)):
        docs = {c: json.loads((RESULTS / c / fname).read_text())
                for c in cfgs if (RESULTS / c / fname).exists()}
        missing = [c for c in cfgs if c not in docs]
        if missing:
            print(f"WARNING: no {fname} in: {', '.join(missing)}")
        keys = sorted({k for d in docs.values() for k in d} - ignore)
        diff = [k for k in keys if len({json.dumps(d.get(k), sort_keys=True) for d in docs.values()}) > 1]
        if fname == "system.json" and any(d.get("git_dirty") for d in docs.values()):
            print("WARNING: a run was made with uncommitted changes (git_dirty)")
        if fname == "system.json":
            for c, d in docs.items():
                if d.get("check", {}).get("forced"):
                    print(f"WARNING: {c} was run with --force: {'; '.join(d['check']['failures'])}")
                if d.get("throttled"):
                    print(f"WARNING: {c}: the CPU throttled during the run")
                if d.get("changed_during_run"):
                    print(f"WARNING: {c}: machine state changed during the run: {', '.join(d['changed_during_run'])}")
        if fname == "config.json" and len(diff) > 1:
            print(f"WARNING: runs differ in {len(diff)} settings: {', '.join(diff)}")
        elif fname == "system.json" and diff:
            print(f"WARNING: machine state differs in: {', '.join(diff)}")
        elif diff:
            print(f"factor under test: {diff[0]}")


def main() -> int:
    cfgs = sys.argv[1:] or sorted(p.name for p in RESULTS.iterdir() if p.is_dir())
    if not cfgs:
        print(f"no runs in {RESULTS}")
        return 0
    check_comparable(cfgs)
    width = max(20, *(len(c) + 2 for c in cfgs))
    for bench in BENCHES:
        data = {c: load(c, bench) for c in cfgs}
        rows = next((d for d in data.values() if d), None)
        if rows is None:
            continue
        print(f"\n### {bench}")
        print(f"{'metric':<17}" + "".join(f"{c:>{width}}" for c in cfgs))
        for k in (k for k in rows[0] if k not in SKIP):
            cells = []
            for c in cfgs:
                v = [float(r[k]) for r in data[c] if r.get(k)]
                if not v:
                    cells.append(f"{'-':>{width}}")
                    continue
                sd = st.stdev(v) if len(v) > 1 else 0.0
                cells.append(f"{f'{st.mean(v):,.0f} ±{sd:,.0f}':>{width}}")
            print(f"{k:<17}" + "".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())

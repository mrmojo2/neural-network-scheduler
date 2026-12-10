#!/usr/bin/env python3
"""Measure how the CPU heats under full load and cools back to idle, to choose
the temperature gate in machine_profile.json.

    python3 tools/thermal_curve.py runs/thermal-<date> [--idle 60] [--load 180] [--cool 420]

Phases: idle (the machine at rest), load (stress-ng on every CPU, as the
benchmarks use), cool (back to idle). The package temperature is sampled every
second into thermal.csv; summary.json gives the idle level, the peak, and how
long cooling took to come within 1, 2, 3, 5 °C of the idle level.
Run it with the machine in the profile (sudo python3 tools/machine.py set).
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import machine  # noqa: E402


def sample(w, phase, t0, seconds):
    end = time.time() + seconds
    temps = []
    while time.time() < end:
        t = machine.package_temp_c()
        tc = machine.throttle_counts()
        w.writerow([round(time.time() - t0, 1), phase, t, tc["core"], tc["package"]])
        temps.append(t)
        time.sleep(1)
    return temps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--idle", type=int, default=60)
    ap.add_argument("--load", type=int, default=180)
    ap.add_argument("--cool", type=int, default=420)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fails = machine.check()
    for f in fails:
        print(f"WARNING: {f}", file=sys.stderr)
    state = machine.collect_fixed()
    t0 = time.time()
    with open(out / "thermal.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "phase", "temp_package_c", "throttle_core", "throttle_package"])
        print(f"idle {a.idle} s...", flush=True)
        idle = sample(w, "idle", t0, a.idle)
        print(f"load {a.load} s (stress-ng --cpu {os.cpu_count()})...", flush=True)
        stress = subprocess.Popen(["stress-ng", "--cpu", str(os.cpu_count()), "-q"])
        try:
            load = sample(w, "load", t0, a.load)
        finally:
            stress.terminate()
            stress.wait()
        print(f"cool {a.cool} s...", flush=True)
        cool = sample(w, "cool", t0, a.cool)

    idle_level = statistics.median(idle)
    settled = statistics.median(cool[-60:])
    reach = {}
    for margin in (1, 2, 3, 5):
        i = next((i for i, t in enumerate(cool) if t <= idle_level + margin), None)
        reach[f"within_{margin}C_of_idle_s"] = i
    summary = {"idle_median_c": idle_level, "idle_range_c": [min(idle), max(idle)],
               "load_peak_c": max(load), "load_last60_median_c": statistics.median(load[-60:]),
               "cool_settled_c": settled, **reach,
               "check_failures": fails, "governor": state["governor"], "no_turbo": state["no_turbo"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

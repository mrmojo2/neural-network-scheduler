#!/usr/bin/env python3
"""Analyse experiment 01 as fixed in experiments/01-burstnet-vs-default.md.

Per cell (benchmark x load) and comparison (X vs Y): the ratio of medians
median(X) / median(Y) over the blocks, with a bootstrap 95 % interval
(10,000 resamples, seeded; each treatment's runs resampled on their own).

  helps: primary better, interval excludes 1, no guard more than 5 % worse
  hurts: primary worse, interval excludes 1, or a guard more than 5 % worse

Only accepted runs from a clean tree are used; a retried run (-rN) replaces
its rejected attempt.

    python3 benchmark/analyze_exp01.py [--runs runs/exp01-r1] [--json out.json]
"""
import argparse
import json
import random
import statistics
from pathlib import Path

# metric -> True if lower is better
PRIMARY = {"schbench": ("request_latency_p99_us", True),
           "aquarium": ("frametime_p99_ms", True),
           "periodic": ("wake_lateness_p99_us", True),
           "compile": ("wall_s", True)}
GUARDS = {"schbench": [("rps_p50", False)],
          "aquarium": [("fps_avg", False)],
          "periodic": [("missed_share", True)],
          "compile": []}
# secondary, reported only
EXTRA = {"schbench": ["request_latency_p50_us", "request_latency_p999_us"],
         "aquarium": ["frametime_p50_ms", "stutter_pct"],
         "periodic": ["wake_lateness_p50_us", "wake_lateness_p999_us"],
         "compile": []}
COMMON = ["ctxt_per_s", "background_cpus"]
COMPARISONS = [("Ap", "A"), ("B", "Ap"), ("C", "Ap"), ("B", "C")]
GUARD_TOL = 0.05
RESAMPLES = 10_000
SEED = 1


def load(runs):
    data = {}  # (bench, level, treatment) -> {block: metrics}
    for d in sorted(Path(runs).glob("b*")):
        c = json.loads((d / "config.json").read_text())
        s = json.loads((d / "system.json").read_text())
        if c.get("status") != "accepted" or s.get("git_dirty"):
            continue
        m = json.loads((d / "metrics.json").read_text())
        key = (c["benchmark"], c["level"], c["treatment"])
        if c["block"] in data.setdefault(key, {}):
            raise SystemExit(f"two accepted runs for {key} block {c['block']}")
        data[key][c["block"]] = m
    return data


def ratio_ci(x, y, rng):
    point = statistics.median(x) / statistics.median(y)
    rs = sorted(statistics.median(rng.choices(x, k=len(x))) /
                statistics.median(rng.choices(y, k=len(y)))
                for _ in range(RESAMPLES))
    return point, rs[int(0.025 * RESAMPLES)], rs[int(0.975 * RESAMPLES) - 1]


def div(a, b):
    return a / b if b else float("nan")


def worse_by(ratio, lower_better):
    """Fraction by which the ratio is worse (positive = worse)."""
    return ratio - 1 if lower_better else 1 - ratio


def analyse(data):
    rng = random.Random(SEED)
    cells = sorted({(b, l) for b, l, _ in data})
    out = []
    for bench, level in cells:
        for x, y in COMPARISONS:
            dx, dy = data.get((bench, level, x)), data.get((bench, level, y))
            if not dx or not dy:
                continue
            metric, lower = PRIMARY[bench]
            vx = [m[metric] for m in dx.values()]
            vy = [m[metric] for m in dy.values()]
            r, lo, hi = ratio_ci(vx, vy, rng)
            better = (hi < 1) if lower else (lo > 1)
            worse = (lo > 1) if lower else (hi < 1)
            guards = []
            for g, glower in GUARDS[bench]:
                gr = (statistics.median(m[g] for m in dx.values()) /
                      statistics.median(m[g] for m in dy.values()))
                guards.append({"metric": g, "ratio": gr,
                               "worse_by": worse_by(gr, glower)})
            guard_bad = any(g["worse_by"] > GUARD_TOL for g in guards)
            verdict = ("hurts" if worse or guard_bad else
                       "helps" if better else "no change")
            extra = {e: div(statistics.median(m[e] for m in dx.values()),
                            statistics.median(m[e] for m in dy.values()))
                     for e in EXTRA[bench] + COMMON}
            # paired per-block ratios (same block = close in time), shown only
            paired = {b: dx[b][metric] / dy[b][metric]
                      for b in sorted(set(dx) & set(dy))}
            out.append({"benchmark": bench, "level": level,
                        "comparison": f"{x} vs {y}", "n": (len(vx), len(vy)),
                        "metric": metric, "median_x": statistics.median(vx),
                        "median_y": statistics.median(vy), "ratio": r,
                        "ci95": [lo, hi], "guards": guards, "verdict": verdict,
                        "extra_ratios": extra, "paired_ratios": paired})
    return out


def fmt_guards(gs):
    return ", ".join(f"{g['metric']} {g['ratio']:.3f}" for g in gs) or "-"


def report(rows):
    for comp in [f"{x} vs {y}" for x, y in COMPARISONS]:
        sel = [r for r in rows if r["comparison"] == comp]
        print(f"\n## {comp}   (ratio = {comp.split(' vs ')[0]} / "
              f"{comp.split(' vs ')[1]}; primary: lower is better)\n")
        print(f"{'cell':<15}{'metric':<24}{'med Y':>9}{'med X':>9}"
              f"{'ratio':>7}  {'95 % CI':<15}{'guard ratio':<26}verdict")
        for r in sel:
            cell = f"{r['benchmark']}-{r['level']}"
            print(f"{cell:<15}{r['metric']:<24}{r['median_y']:>9.4g}"
                  f"{r['median_x']:>9.4g}{r['ratio']:>7.3f}  "
                  f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  "
                  f"{fmt_guards(r['guards']):<26}{r['verdict']}")
        helps = sum(r["verdict"] == "helps" for r in sel)
        hurts = sum(r["verdict"] == "hurts" for r in sel)
        print(f"helps {helps}/{len(sel)}, hurts {hurts}/{len(sel)}")
    print("\n## Secondary ratios (X / Y medians)\n")
    for r in rows:
        ex = "  ".join(f"{k} {v:.2f}" for k, v in r["extra_ratios"].items())
        pr = " ".join(f"{v:.2f}" for v in r["paired_ratios"].values())
        print(f"{r['benchmark']}-{r['level']:<4} {r['comparison']:<9} {ex}"
              f"\n{'':15}per-block primary ratios: {pr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/exp01-r1")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = analyse(load(a.runs))
    report(rows)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

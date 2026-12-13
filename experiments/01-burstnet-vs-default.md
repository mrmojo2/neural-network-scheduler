# Experiment 01: EEVDF with the default request vs the request set by BurstNet

Planned 2026-12-13. Status: **first round planned** (exploratory, 5
repetitions); the full round is planned from its results.

## Question

Does stock EEVDF behave better when every task's request (`se.slice`) is set
at each wakeup by the trained network (`ml/neural_net/models/dataset-v1`,
21-8-1, via `scheds/burstnet_kmod`) instead of the default 2.8 ms? And if
it does, is it the per-task prediction that helps, or just a shorter
request?

## Treatments

Four, each pair differing in one factor:

| | What runs | Module parameters |
|---|---|---|
| **A** default | stock EEVDF, module not loaded | |
| **A'** dry run | module loaded, predicts, sets nothing | `dry_run=1` |
| **B** BurstNet | module sets the predicted request | (defaults: 0.25-12 ms) |
| **C** constant | module sets 0.25 ms for every task | `min_us=250 max_us=250` |

| Comparison | Isolates |
|---|---|
| A' vs A | the module's cost (bookkeeping + network at every wakeup) |
| B vs A' | the effect of the predicted requests |
| C vs A' | the effect of a short constant request |
| **B vs C** | whether per-task prediction matters beyond "shorter" |

C runs the network too (its output is then clamped to 0.25 ms), so B and C
cost the same and differ only in the requests. 0.25 ms is the module's
minimum and the training set's median target after the clamp; 98.8 % of
the network's predictions in parity 3 were under 0.5 ms.

## Benchmarks (first round: four)

Each run: background `stress-ng --cpu K` (always busy), then one foreground
benchmark, as in the dataset. The four families where the request is most
likely to matter:

| Family | Benchmark | Primary metric | Guard metrics |
|---|---|---|---|
| request-response | schbench, dataset setup (`-m 2 -t 4 -n 2 -F 64 -R 4000`), 30 s | p99 wakeup latency | requests/s, p99 request latency |
| interactive | aquarium, **uncapped** (vsync off), 5 s warm-up + 30 s | p99 frame time | average fps |
| periodic | `periodic.c` (dataset setup), 30 s | p99 lateness of period starts | share of periods missed |
| compile | binutils, a fixed target at `-j2`, run to completion | wall time | |

For every run also: stress-ng bogo-ops/s (the background's throughput),
context switches/s (`/proc/stat`), and for A', B, C the module's counters
(predictions, network ns per prediction, request histogram).

Message-passing and io are left out of this round: 99.5 % or more of their
bursts are under 0.25 ms, so B and C give them nearly the same requests.

## Load levels

100 % and 200 % (6 and 14 stress-ng workers). At 50 % tasks rarely compete
for a CPU, so the request hardly matters.

## Design

- 4 benchmarks x 2 levels = 8 cells; 4 treatments each; **5 blocks**.
- Within a block, the 8 cells come in a shuffled order, and each cell's 4
  treatments run back to back in a shuffled order (seeded: Random(2000 +
  block)), so the treatments of a cell are close in time.
- Per run: machine check and temperature gate (40 °C), load the module (or
  not), 5 s settle, stress-ng, the benchmark, unload. `system.json` and
  `config.json` per run, as for every run.
- 160 runs; about 2-2.5 min each with the gate: **about 6-7 hours**,
  resumable (an accepted run is skipped when re-run).
- Machine: the fixed profile, Baloo disabled (`balooctl6 disable`), desktop
  idle, nothing else running.

## Analysis (fixed now)

Per cell and comparison: the ratio of medians over the 5 repetitions, with
a bootstrap 95 % confidence interval (10,000 resamples, seeded).

**This round is exploratory.** Five repetitions give coarse intervals; the
round estimates effect sizes and decides the full round (which treatments,
benchmarks, repetitions). Its result is reported as:

- a comparison "helps" in a cell if its primary metric is better with the
  interval excluding no change, and no guard metric is more than 5 % worse;
- "hurts" if the primary metric is worse with the interval excluding no
  change, or a guard metric is more than 5 % worse.

The verdict rule for the full round, fixed now so this round cannot tune it:
**B is better than A if it helps in at least half of the cells and hurts in
none**; the same rule for B vs C.

## Before the first round

1. `periodic.c`: report the lateness of every period start and the share
   of missed periods.
2. A runner, `benchmark/exp01.py`: treatments, blocks, resume, metrics.
3. The compile target: chosen in a short pilot (about 60-120 s at -j2).
4. **Live smoke test of B and C**: the module has only run in dry-run
   mode. A few minutes live with the desktop in use; check that it stays
   responsive and the kernel log stays clean.
5. A pilot: one block, to check every metric is parsed and the run time.

## Results

(after the first round)

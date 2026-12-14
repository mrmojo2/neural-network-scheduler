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
| request-response | schbench `-m 2 -t 4 -n 2 -F 64 -R 2000`, 5 s warm-up + 30 s | p99 request latency | requests/s |
| interactive | aquarium, **uncapped** (vsync off), 5 s warm-up + 30 s | p99 frame time | average fps |
| periodic | `periodic.c -r` (dataset setup), 30 s | p99 wake lateness | share of periods missed |
| compile | binutils `make -j2 all-bfd` (tentative; step 3), run to completion | wall time | |

Changes made while writing the runner, before any run (2026-12-13):

- **schbench:** its *wakeup* latency in `-R` mode is not a scheduling
  delay: p99 0.3-0.8 s on an idle machine, below capacity, so it is
  recorded but not used. Its **request latency** behaves (p99 1.5 ms idle,
  12 ms at 200 % load) and is the primary metric. The rate is 2000/s, not
  the dataset's 4000/s: at 4000/s schbench cannot keep up (about 3000/s),
  so requests queue and the latency measures the backlog; 2000/s is reached
  even at 200 % load (1966/s).
- **periodic:** wake lateness = the time a period actually starts minus the
  time the thread asked to be woken at; a missed period = its compute ran
  past the next period's start. Reported with `-r`; without it the dataset
  workload is unchanged.

For every run also: the background's CPU time per second (stress-ng's throughput),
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

1. ~~`periodic.c` lateness report~~: `-r` (done).
2. ~~A runner~~: `benchmark/exp01.py` (done).
3. ~~The compile target~~: `all-bfd` kept. In the pilot block it took
   64 s at 100 % and 131 s at 200 % (slightly over the 120 s aimed at;
   kept, as the 200 % runs still fit the schedule).
4. ~~Live smoke test~~ (done 2026-12-14, B only, model dataset-v1): 276 s
   live with the desktop in use (browser, a page full of GIFs). The desktop
   stayed smooth by feel; the kernel log showed only the load and unload
   lines (517 tasks set back to the default request); pool_full 0.
   1,442,374 predictions (about 5,200/s), 617 ns each, so 0.32 % of one CPU.
   Requests set: 94.7 % < 0.5 ms, 4.5 % 0.5–2 ms, 0.56 % 2–6 ms,
   0.31 % >= 6 ms. C was not tried live; it uses the same code path with a
   fixed clamp, and the pilot block runs it.
5. ~~A pilot~~: block 1 (2026-12-14, 09:36-10:27, commit f267c42, tree
   clean). All 32 runs accepted, every metric parsed, no throttling;
   temperature-gate waits 0-46 s, busy check 2 s each. **51 minutes per
   block**, not the 75-85 estimated: the full round is about 4.3 h.
   Nothing in the runner was changed afterwards, so block 1 counts as the
   first of the five blocks.

   Notes from the pilot (one repetition, not results):
   - `config.json` `params` holds the dataset's collection parameters
     (e.g. `schbench_rps` 4000); the arguments actually used are in its
     `schbench` and `compile_target` fields. Left as is, so all blocks run
     the same code.
   - With B and C, context switches/s rise 1.5-4x (the requests are
     mostly below 2.8 ms), as expected.
   - The module costs 680-870 ns per prediction under load.
   - Periodic: wake lateness p99 falls a lot with B and C, but the share
     of periods missed (a guard metric) rises at 200 % (A 0.28, B 0.43,
     C 0.38): threads start sooner but are preempted more within their
     compute. The verdict rule already counts this as "hurts" if it holds.

## Results

(after the first round)

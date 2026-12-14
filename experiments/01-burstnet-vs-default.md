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

## Results (first round, 2026-12-14)

Blocks 1-5: 160 of 160 runs accepted (block 1 09:36-10:27, blocks 2-5
10:46-14:08), none from a dirty tree, none throttled. Analysis:
`python3 benchmark/analyze_exp01.py` (written after the runs, implementing
the rules above unchanged); full output in `runs/exp01-r1/analysis.json`.

Ratio = median(X) / median(Y) of the primary metric over the 5 blocks
(below 1 = better), 95 % bootstrap interval; guard ratio in brackets.

| Cell | A' vs A | B vs A' | C vs A' | B vs C |
|---|---|---|---|---|
| schbench 100 % | 0.98 no change | **0.83 helps** | 0.95 no change | 0.88 no change |
| schbench 200 % | 1.00 no change | **0.82 helps** | **0.77 helps** | 1.07 hurts |
| aquarium 100 % | 1.02 no change | 0.96 no change (fps 0.96) | 1.05 hurts (fps 0.93) | **0.91 helps** |
| aquarium 200 % | 0.99 no change | 1.06 hurts (fps 0.95) | 1.09 hurts (fps 0.87) | **0.97 helps** (fps 1.08) |
| periodic 100 % | 0.93 no change | **0.27 helps** (missed 0.79) | **0.14 helps** | 1.94 hurts |
| periodic 200 % | 0.98 hurts (missed 1.07) | 0.26 hurts (missed **1.38**) | 0.16 hurts (missed 1.23) | 1.64 hurts (missed 1.12) |
| compile 100 % | 1.01 no change | 1.00 no change | 0.99 no change | 1.01 no change |
| compile 200 % | 0.99 no change | 1.01 no change | 1.01 hurts (+1.1 %) | 1.00 no change |
| **helps / hurts** | 0 / 1 | 3 / 2 | 2 / 4 | 2 / 3 |

B vs A directly gives the same count (helps 3, hurts 2). By the verdict
rule (help in at least half the cells and hurt in none), **B is not better
than A, and not better than C**, in this round.

Findings:

1. **The module costs nothing measurable.** A' vs A is within noise
   everywhere; the one "hurts" is periodic-200's missed share at a median
   0.297 vs 0.276 (+7 % relative, +2 points), with overlapping per-block
   ranges (A 0.24-0.29, A' 0.27-0.35). The rule counts it; it is most
   likely noise.
2. **Compile does not care** (all within 1 %), as expected for a batch job.
3. **Shorter requests trade throughput for latency, and B and C both make
   requests shorter.** Context switches rise 1.4-4x with B, 1.5-5.6x with C.
   - schbench: p99 request latency falls 17-18 % with B, but p50 rises
     41-50 % (B) and 27-54 % (C).
   - periodic: wake lateness p99 falls about 4x (B) and 7x (C), but at
     200 % the share of missed periods rises from 0.30 (A') to 0.41 (B)
     and 0.37 (C): threads start sooner, then are preempted within their
     compute and finish late.
   - aquarium (uncapped): fps falls 4-5 % (B) and 7-13 % (C).
4. **B vs C: the per-task prediction matters, but not always for the
   better.** B is gentler than C on aquarium (helps in both cells) and
   about level on schbench, but worse than C on periodic in both
   metrics at 200 %.
   Hypothesis, not checked: the stress-ng workers never sleep, so the
   module predicts for them only once, at birth (`sched_wakeup_new`), and
   that request stays. Under C they get 0.25 ms; under B whatever the
   network predicts for a new task with no history, likely longer. The
   periodic threads then wait behind longer background slices under B.
   This would be a property of the setup (always-busy background) more
   than of the network.

Caveat on the periodic metric: after a missed period the next one starts
at once (its lateness is about 0), so more misses add near-zero lateness
values. This shifts the p99 only slightly (at 40 % misses the p99 becomes
roughly the p98 of the real wakeups) and cannot explain a 4x drop.

### Check of the hypothesis in finding 4 (2026-12-14)

`benchmark/check_requests.py` (runs/check-requests-20261214-142432): 200 %
background plus the periodic workload, se.slice of every thread read once a
second for 15 s, under A', B and C.

- A': every thread 2.8 ms; C: every thread 0.25 ms (sanity checks pass).
- B, stress-ng workers: each keeps one value for the whole run (set once,
  at birth, as supposed), but the values are mostly short: median 0.29 ms
  (12 of 14 workers 0.25-0.61 ms, 2 at 1.87 ms). **The hypothesis is
  mostly wrong**: the background is nearly as short under B as under C.
- B, periodic threads: median 1.8 ms, up to 12.0 ms. The network predicts
  long requests for the periodic threads, correctly: their bursts are long.

Revised explanation: in EEVDF the request also sets the virtual deadline
(eligible time + request / weight), so a task with a longer request is
picked later after it wakes. B gives the periodic threads long requests
because their bursts are long, so they wait longer than under C, where
everything is 0.25 ms. An accurate prediction of a long burst is a
latency penalty for that task. The same mechanism explains aquarium going
the other way: longer requests for the render threads mean fewer
preemptions, so B keeps more fps than C.

Figures: `experiments/figures/exp01/<bench>/<metric>.png` (one metric per
figure, A, A′ and B; `--treat A,Ap,B,C` puts C back), `exp01/effects.png`,
`model/training-*.png` (one per size candidate) and
`model/pred-vs-actual-<family>.png`. All are made by `tools/plot_results.py`
(`--format pdf`, `--no-titles` for the report); predicted-vs-actual reads
`ml/neural_net/dump_predictions.py`'s output.

## What the round suggests for the full round (to decide)

- The 21-8-1 network does not beat the default by the fixed rule; its
  effect is mostly "shorter requests", with their usual trade-off.
- Check the hypothesis in finding 4: log the request the network gives a
  freshly started stress-ng worker (one short run).
- Report each benchmark's trade-off pair (p99 vs p50 or fps, lateness vs
  missed) rather than the primary alone; the guards already decide most
  verdicts here.


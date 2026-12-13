# 00: Training dataset for experiment 01

Date planned: 2026-12-10

The specification of how the training data is collected, fixed before any
collection code is written. It is derived from the experiment the data serves
(01). Every rule below follows from how the model is used there.

## The experiment this data serves

**01: EEVDF with the default request vs EEVDF with the request set by BurstNet.**
No new scheduler: Linux's EEVDF does all the scheduling in both arms. The only
difference is each task's EEVDF request (`se.slice`):

| Arm | Request |
|---|---|
| default | the kernel's base slice, the same for every task: 0.7 ms × (1 + log2(8 CPUs)) = **2.8 ms** |
| BurstNet | `scheds/burstnet_kmod`: at every wakeup, BurstNet predicts the CPU burst the task is starting, and the request is set to that prediction, clamped to **0.25 – 12 ms** |

How the module sets the request (`burstnet.c`):
* **When:** at every wakeup (`sched_waking`). If the task is fully off the run
  queue the request is written at once. If EEVDF's delayed dequeue still keeps
  it queued, the value is held and written when the task is next switched in.
  The request then stays until the next wakeup: a task preempted in the middle
  of a burst keeps it. There is no prediction at a requeue.
* **Which tasks:** user threads with policy NORMAL, BATCH or IDLE. Kernel
  threads and RT/DL tasks are never touched.
* **Inputs:** computed in the tracepoints at `sched_waking`, from the task's
  history and the live kernel state at that moment.
* **Effect in EEVDF:** the deadline is vruntime + request / weight. A short
  request gives an earlier deadline (the task is picked sooner after waking)
  but a burst longer than its request is cut into more pieces. A long request
  means fewer interruptions but a later deadline.

The details of 01 (benchmarks, metric, repetitions) are planned in
`01-burstnet-vs-default.md`. Its benchmarks are interactive (aquarium),
request-response latency (schbench) and the throughput of CPU-bound work. Every
kind of work it measures is represented in this dataset.

## What follows for the data

1. **One example per wakeup of a tracked task, and nothing else.** The module
   predicts only at wakeups, so requeue rows are not training or test examples.
   The previous design (a row at every enqueue) taught the model a case it is
   never used for, and made its accuracy look better: requeues are mostly CPU
   hogs whose answer is always "the cap". Kernel threads and RT/DL tasks are
   left out, as the module skips them.
2. **The inputs must be exactly what the module computes, at the moment it
   computes them** (`sched_waking`). Checked input by input below. Two
   differences in the current code have to be fixed before collecting (see
   *Changes before collection*).
3. **The target is the burst starting at this wakeup**: CPU time until the task
   next blocks voluntarily, summed over preemptions. Only its value **between
   0.25 and 12 ms** changes the request: a burst of 20 ms and one of 100 ms get
   the same 12 ms request. Errors are therefore measured after clamping both
   the prediction and the actual burst to [0.25, 12] ms.
4. **The machine must be contended.** The request only matters when tasks wait
   for a CPU. On an idle CPU a woken task runs at once, whatever its request.
   So most data is recorded with more runnable tasks than CPUs.
5. **Collected under the default request.** The model is trained on behaviour
   under the default arm. With the module loaded, preemptions and waits change
   (bursts themselves much less: they end when the task blocks). A second
   collection with the module loaded is a later experiment.

## Model inputs: what the module computes, what the data must match

At a wakeup. Source in the kernel: `features()` in `burstnet.c`. Source in the
data: procwatch events through `ml/neural_net/features.py`.

| # | Input | Module (at `sched_waking`) | Data now | Match |
|---|---|---|---|---|
| 1–3 | `is_requeue`, `log2_elapsed`, `log2_n_requeue` | always 0 (wakeup) | 0 on wakeup rows | yes (constant; dropped from the inputs) |
| 4 | `log2_nr_running` | live `nr_running` of `task_cpu(p)`: the CPU the task last ran on, before a CPU is chosen | `nr_running` of the **target** CPU at that CPU's **last context switch** before the wakeup, which can be long before | **no: fix** |
| 5–6 | `log2_sleep`, `has_sleep` | `sched_waking` time − end of the previous burst | `sched_wakeup` time − end of the previous burst (a few µs later) | **no: fix** (small but systematic) |
| 7 | `is_new` | set at `sched_wakeup_new` | `is_new` of the wakeup event | yes |
| 8–10 | `has_waker`, `waker_same_tgid`, `waker_idle` | `current` at `sched_waking` | the matching `sched_waking` event | yes |
| 11–13 | `log2_weight`, `is_batch`, `is_idle_policy` | `static_prio`, `policy` | prio, policy of the events | yes |
| 14–24 | history: `has_hist`, `log2_hist_n`, `log2_prev1..3`, `log2_ewma_fast`, `log2_ewma_slow`, `log2_ewma_absdev`, `ewma_preempted`, `log2_ewma_sleep`, `prev_block_io` | per-task bookkeeping in the tracepoints, same definitions | the same, from the switch events | yes, to be **verified** by the parity check |
| — | kernel thread? | `PF_KTHREAD` (skipped) | **not recorded** | **no: fix** |

So the model has **21 inputs** (1–3 dropped).

## Changes before collection

1. **procwatch** records at every `sched_waking`: `nr_running` of
   `task_cpu(p)` read exactly as the module reads it, the wakee's
   `PF_KTHREAD` flag and its policy.
2. **features.py**: one row per wakeup; `sleep` measured to the
   `sched_waking` time; `nr_running` from the waking event; kernel threads and
   non-fair tasks dropped; the target clamped as above.
3. **burstnet.c**: in `dry_run`, an optional log of every prediction's inputs
   (pid, time, the 21 values), so the module's inputs can be compared with the
   data's (parity check, in the pilot).

Found while making these changes, and fixed (2026-12-10):
* **burstnet.c ended a burst when a task was preempted while setting itself
  to sleep.** A preempted task stays queued; features.py was right. Fixed in
  the module.
* **burstnet.c never updated `ewma_sleep`**: the input was always 0 in the
  kernel. Now updated at every wakeup, after the inputs are computed (earlier
  sleeps only, as features.py).
* **A burst already running when the module loads** was counted in the task's
  history, with an unknown length; features.py drops it. The module now skips
  it too.
* **The waker of a new task**: the module counts its parent (`current` at
  `sched_wakeup_new`). features.py had "no waker"; it now takes the task
  running on that CPU at that moment, from the switch timeline.

## Design

**6 families × 3 load levels × 5 repetitions = 90 training captures of 90 s**,
plus **test-only captures**: every family at 150 %, and mixed workloads.

### Families (the foreground)
All foreground tasks are user threads, SCHED_NORMAL, nice 0. The foreground
demand is held at about **2 CPUs (25 %)** so that every load level is
reachable; its actual demand is measured in the pilot and recorded.

| Family | Workload | Notes |
|---|---|---|
| periodic | `periodic` (written for this, C) + `mpv` playing a fixed generated video (ffmpeg `testsrc2`, 1080p30) at real-time speed, null output | threads compute C ms every P ms; C is drawn per period from a log-normal (spread ~30 %), P has jitter, and every few seconds each thread switches to a new (C, P) mode (periods 1–33 ms). Seeded. So a task's history must be followed, not memorised |
| request-response | `schbench` | message and worker threads; request rate sized to ~2 CPUs |
| compile | `make -j2` in an out-of-tree, configured build of `~/src/binutils-2.35.2` (`--disable-werror`), restored to the configured state before every capture | does not finish in 90 s; many short-lived processes |
| message-passing | `perf bench sched messaging` (loop) and `perf bench sched pipe` | messaging takes every free CPU. The pilot checks whether it can be held near 2 CPUs by running it on/off. Affinity or cgroup limits are not used (they change the scheduling). If it can't, its real demand is recorded and accepted |
| io | `fio`: synchronous random 4 KiB reads, O_DIRECT, 2 GiB file | real blocking on the device |
| interactive | WebGL aquarium in Chromium, 1000 fish, **vsync on (60 fps), as a browser normally runs** | uncapped (the frame-rate benchmark's setting) it took 3.26 CPUs alone and throttled the package (pilot 1); experiment 01's benchmark stays uncapped |

### Load levels (the background)
Level = total CPU demand / 8 CPUs. The background is `stress-ng --cpu K`:
**K always-busy workers**, never sleeping (no `--cpu-load`: a duty-cycled
worker's real load depends on the contention, so the level would not mean what
it says). Every worker behaves the same at every level; only K changes.

| Level | K (with a 2-CPU foreground) | Use |
|---|---|---|
| 50 % | 2 | train / val / test |
| 100 % | 6 | train / val / test |
| 200 % | 14 | train / val / test |
| 150 % | 10 | **test only** (a level never trained on) |

The achieved load is measured from every trace: CPU utilisation, and the mean
number of runnable tasks / 8.

### Mixed captures (test only)
Never in training: several families at once with no stress-ng (compile +
schbench + aquarium), and 5 minutes of ordinary desktop use. They test the
model on combinations of work it has not seen.

### Order
Five **blocks**. Each block is one repetition of the 18 training cells (family
× level) in its own shuffled order (seed recorded). Block k is repetition k. A
sitting ends only between blocks. The test-only captures are run in block 5,
shuffled in with it.

### One capture
1. `machine.begin` (profile check, temperature gate, `system.json`); drop the
   page cache; restore the compile tree if needed.
2. Start procwatch, then the background, then the foreground (so every task
   that matters is seen from its first wakeup, with no unknown history).
3. 90 s, counted from the foreground's start. Stop the foreground, the
   background, then procwatch.
4. `machine.end`; compress the CSVs (zstd); write `config.json`.

`config.json`: family, parameters, level, K, block, position in the order,
seed, the PIDs and role of every launched process (foreground / background),
workload versions, binutils source checksum.

**Rejected and re-run** (new id, the rejected capture kept and marked) if
procwatch dropped events, the machine check failed, or the CPU throttled.

### Unfinished bursts
* Bursts already running when procwatch started: dropped (their start is
  unknown).
* Bursts still running when the capture ended: kept only if at least 12 ms of
  CPU time was observed, since then the clamped target is exact (12 ms). Dropped
  otherwise. This only affects wakeups in the last moments of a capture.
* Wakeups of a task that existed before procwatch started have no history. The
  module is in the same position for tasks that existed before it was loaded,
  so these are kept, marked `has_hist = 0`.

## Network size (fixed 2026-12-10, before any data)

The data does not limit the size (about 1M training wakeups); the kernel's
cost does: the network runs at every wakeup. Candidates: one hidden layer of
8 or 16, two of 16, two of 32 (176 to 1,728 multiply-adds). Each is trained
and scored with the primary metric on **validation (block 4)**; the
**smallest within 0.02 of the best** is kept (`train.py --select-size`). Only
the chosen network is evaluated on the test sets. Its in-kernel cost is
measured from the module's own counter (`inference_ns_total`).

## Fixed now: split, weighting, metric, baselines

Fixed before any data exists, so none of them is chosen after seeing results.

**Split.** Train: blocks 1–3. Validation: block 4. Test: block 5, the 150 %
captures and the mixed captures, each reported separately.
Leave-one-family-out: for each family, train on the other five (blocks 1–3),
test on that family (block 5).

**Weighting.** The same number of training wakeups is sampled from every
(family, level) cell. Within a cell, at most a fixed share comes from one
process, so neither stress-ng nor `make`'s many processes dominate. Background
wakeups are kept, marked with their role.

**Metric.** Primary: mean absolute log2 error after clamping prediction and
actual burst to [0.25, 12] ms, on test wakeups, **averaged equally over the six
families** (1.0 = off by a factor of 2). Secondary: share more than 2× too
short (the costly direction: extra preemptions), share within 2×, per family
and per level.

**Baselines** (same rows, same split, same clamp): the default request
(2.8 ms for everyone), global median, previous burst, EWMA 1/2, EWMA 1/8,
linear regression on the same 21 inputs. The model is better than a baseline
only if it is better on block 5 **and** on the 150 % **and** the mixed captures.

## Held fixed
| Setting | Value |
|---|---|
| Machine state | `tools/machine_profile.json` at commit 834d085 (kernel 7.3.5-arch1-1, performance, turbo off, gate 40 °C) |
| Scheduler | EEVDF, default request (2.8 ms), no module, no sched_ext |
| Background | `stress-ng --cpu K`, always-busy workers only |
| Data collection | procwatch, 90 s per capture, every switch / waking / wakeup / exit |
| Desktop | idle, no other applications (except in the desktop-use capture) |

## Procedure
1. Install fio. Prepare once, outside the captures: the configured binutils
   build, the test video, the fio file.
2. Code: the procwatch and features.py changes; the module's dry-run input
   log; `periodic`; the collection runner `procwatch/collect.py`.
3. **Pilot** (not part of the dataset):
   * each family alone, 90 s: foreground demand, trace size; set the
     parameters and K, and record them here;
   * message-passing: can it be held near 2 CPUs?
   * **parity check**: procwatch and the module in `dry_run` (with an
     untrained model) at the same time on one capture; the inputs features.py
     derives must equal the inputs the module logged, wakeup by wakeup.
     Collection starts only when they match.
4. Commit. Blocks 1–5 (`sudo python3 procwatch/collect.py --block k`),
   committing the summaries after every block.

## Pilot and parity (2026-12-10)

**Pilot 1** (`runs/dataset-v1-pilot/pilot-*`), each family alone, foreground
CPUs: periodic 1.74, compile 1.69, request-response 3.66, message-passing
0.97, io 0.48, interactive 3.26 (rejected: throttled). Changed for pilot 2:
schbench 10000 -> 5000 requests/s; messaging pause 0.1 -> 0.05 s and loops
20 -> 40; fio 4 -> 16 jobs; aquarium with vsync. Also found: the compile
tree, configured only at the top, finished in 71 s at -j2; it is now
configured in every subproject and cleaned (compiles past 90 s).

**Deviation: at most 4M context switches per capture are used.**
features.py needs about 0.75 GB per million switches; message-passing and io
make 75-105k switches/s (up to 10M per capture), more than this machine's
RAM. 4M switches (3.5 GB) is at least 36 s of the busiest pilot capture. The
two halves of those 36 s have the same burst distribution (message-passing
p10/p50/p90 9.8/12.2/26.7 us vs 9.8/12.3/27.4 us; io identical), and 99.5 %
or more of their bursts are under the 0.25 ms minimum request. Feature CSVs
are written compressed (zstd): uncompressed they would need ~40 GB.

**Parity 1** (`runs/parity-20261210-231402`): every input passed except the
time inputs, from the method, not the definitions. Loaded before procwatch,
the module's probe ran first and spent ~6.6 us predicting, so procwatch
stamped every wakeup that much late (5-95 %: 5.4-7.8 us) and the sleeps it
derived were long by as much; burst lengths differed by a median 0.14 us
(two probes cannot read the clock at one instant). Fixed: procwatch attaches
first, and time inputs also pass within 2 us. With that tolerance every
burst-history input passes on run 1. The ~6.6 us is also a first estimate of
the module's cost per wakeup (with its tracepoint on): ~0.4 CPU at the
59k wakeups/s of that run. Experiment 01 must measure it.

**Parity 2** (`runs/parity-20261211-165101`): **PASS.** 617k wakeups of
born tasks, 99.79 % found in the module's log, every input within tolerance
for at least 99.79 % of them (no tracefs overrun). The module's counter puts
the network itself (forward + exp2) at **4.8 us per prediction (mean)** for
the 21-32-32-1 network: no SIMD in the kernel, 1.6 GHz with turbo off, and
the weights likely out of cache at each wakeup. At 50k wakeups/s that is
0.25 CPU, a cost experiment 01 must count; the size rule above keeps the
smallest network that is as accurate.

**Pilot 2** (`pilot2-*`): message-passing 1.55, interactive 0.97 at 59 fps
with vsync, not throttled (kept). io 1.59 with 16 jobs but **rejected:
procwatch dropped 6.9M events** at 152k switches/s (message-passing's 104k/s
passes): fio now 8 jobs. request-response 3.63 CPUs at **493 requests/s**,
not 5000: schbench's default request (5 operations, 256 KB footprint) is
~8 ms of CPU, so the 4 workers were saturated and the rate never mattered.
Now `-n 2 -F 64` (~0.6 ms requests), 8 workers (`-t 4`), 4000 asked: 1.85
CPUs alone (~3000 requests/s reached). Pilot 3: request-response and io.

**Pilot 3** (`pilot3-*`), both accepted, no drops, not throttled.
request-response 1.75 CPUs at 3018 requests/s; its runs have a median of
604 us and 71 % fall inside the 0.25-12 ms request range. io 1.11 CPUs with
8 jobs at 133k switches/s (plus 1.17 CPUs of other tasks, mostly kernel
threads completing the I/O); its runs have a median of 19 us, none inside
the range. **The pilot is complete; the parameters in collect.py are final
for dataset-v1.**

## Collection log

**Block 1** (2026-12-11): 17 of 18 accepted, none throttled. `b1-io-200`
rejected: procwatch dropped 5.3M events while attempting ~80k switches/s,
although `b1-io-50` recorded 107k/s with no drops. Cause: procwatch's reader,
at nice 0, was starved by 14 stress-ng workers and 8 fio jobs on 8 CPUs.
**Deviation: from the re-capture of `b1-io-200` on, procwatch runs at nice
-10** (fair class; `procwatch_nice` in config.json). The 17 accepted
captures of block 1 are kept: procwatch had no drops in them, so it was not
short of CPU, and its own rows are excluded from the dataset.

Re-capture `b1-io-200-r2` at nice -10: accepted. Block 1 complete.

**Block 2** stopped after 15 accepted captures: before `b2-compile-100` the
machine check measured 10.1 % busy (limit 10 %) over its 2 s window, just
after the compile tree was restored and caches dropped. From then on the
check re-measures for up to 30 s while above the limit (`busy_waited_s` in
system.json); something that keeps running still fails.

Block 2 finished (18/18). **Blocks 3-5** ran overnight, 2026-12-11 to
2026-12-12, 00:54 (log: `runs/dataset-v1/overnight.log`), with a second
pass over all blocks to retry anything left: none was needed.

**Collection complete: 97 of 97 planned captures accepted, exactly one per
cell** (blocks 1-4: 18 each; block 5: 25, including the 150 % cells and
`b5-mixed-nobg`). None forced or throttled; every capture started at or
below 40 °C. One rejected capture is kept as a record (`b1-io-200`,
re-captured as `b1-io-200-r2`). Block 1's other 17 captures ran procwatch
at nice 0, all later ones at nice -10. 5.9 GB of compressed traces. Still
to do: the desktop capture (test only).

**Rows from other processes are kept (decided 2026-12-13).** In compile
captures most rows come from desktop processes, chiefly KDE's file indexer
`baloo_file` indexing the build tree (64k of 88k rows in b2-compile-100),
the same in every block. All rows are used for training and for the
primary metric, as the module predicts for every task; no process supplies
more than 10 % of a cell. The metric on the workloads' own processes
(foreground roles) is reported beside it. For experiment 01's benchmarks
Baloo should be disabled (`balooctl6 disable`).

## Training and export (2026-12-13)

`train.py --select-size` (`ml/neural_net/models/dataset-v1`): validation
PRIMARY 8 -> 0.2012, 16 -> 0.2019, 16x16 -> 0.1996, 32x32 -> 0.1913; kept
**21-8-1** (176 multiply-adds). PRIMARY, BurstNet vs the best baseline:
test 0.233 vs 0.314, test-150 0.256 vs 0.325, test-mixed 0.308 vs 0.351;
it beats every baseline on all three. Weak spots: request-response (0.169
vs prev burst 0.134 on test) and periodic (0.343 vs EWMA 1/8 0.325).

Export: integer vs float 0.002 log2 mean (max 0.026) on 4.4M wakeups, same
per-family accuracy; test_nn: C and Python identical. **Parity 3**
(`runs/parity-20261213-185421`, the trained 21-8-1): PASS (99.68 %
matched, every input >= 99.9 % within tolerance); the network costs **545
ns per prediction** (32x32: 4.8 us), about 0.03 CPU at the run's ~55k
predictions/s. Not yet measured: the rest of the module's cost per wakeup
(input bookkeeping; ~1.8 us with the tracepoint on, from parity 1).

**Leave one family out** (`models/loo-*`, 21-8-1, trained and validated
without the family, tested on its block-5 captures). MAE log2 on the left-out
family: network trained without it / with it / best baseline:

| Left out | Without | With | Best baseline |
|---|---|---|---|
| compile | 0.614 | 0.559 | 0.781 (global median) |
| interactive | 0.315 | 0.306 | 0.327 (EWMA 1/8) |
| io | 0.034 | 0.004 | 0.000 (global median) |
| message-passing | 0.017 | 0.014 | 0.014 (global median) |
| periodic | 0.439 | 0.343 | 0.325 (EWMA 1/8) |
| request-response | 0.283 | 0.169 | 0.133 (prev burst) |

It carries over to an unseen compile or interactive workload, not to an
unseen periodic or request-response one, where a task's own last bursts
predict best and even the network trained on them is behind the simplest
history baseline. (The baselines here are refit without the family.)

## Results
(per capture: enqueues, wakeups, tasks, achieved utilisation and runnable/8,
censored share, burst distribution; filled in after the collection)

## Conclusion

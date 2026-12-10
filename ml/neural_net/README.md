# Burst prediction model

Trains a small neural network (BurstNet) that predicts, **at every wakeup of a
task, the CPU burst it is starting**: its CPU time until it next blocks. The
kernel module `scheds/burstnet_kmod` runs it at the same moment and sets the
task's EEVDF request to the prediction (experiment 01). How the data is
collected and evaluated is fixed in `experiments/00-dataset.md`.

```
procwatch/collect.py ──► features.py --out-dir ──► data/<dataset>/<capture>.csv ──► train.py ──► models/<run>/
 (captures with            (one row per wakeup,                                     (BurstNet +    ├── model.ts, state_dict.pt
  config.json)              the module's inputs)                                     baselines)    ├── weights.json, meta.json
                                                                                                    └── export_kernel_model.py -> module
```

## Quick start

From `ml/neural_net`, with the virtualenv active (`source ../.venv/bin/activate`):

```bash
python features.py ../../runs/dataset-v1/* --out-dir data/dataset-v1
python train.py data/dataset-v1 --out models/run1
python train.py data/dataset-v1 --leave-out compile --out models/loo-compile
python predict.py models/run1 data/dataset-v1 --proc schbench
python export_kernel_model.py --model models/run1 --check data/dataset-v1
```

## What is predicted

A **CPU burst** is the total CPU time a task runs from a wakeup until it next
blocks voluntarily, summed across any preemptions in between. A task blocked
if, at its switch-out, `preempt == 0` and `prev_state != 0`; a preempted task
stays queued even if it had set a sleep state.

One row per wakeup the module predicts at, for the tasks it handles (user
threads with policy NORMAL, BATCH or IDLE): at `sched_waking`, or at
`sched_wakeup_new` for a new task. The module sets the request there and it
stays until the next wakeup: there is no prediction when a preempted task is
requeued, so there are no requeue rows.

The target is `log2(burst)` **clamped to the request range, 0.25 – 12 ms**
(`REQ_MIN_NS`, `REQ_MAX_NS` in `common.py`): a burst of 20 ms and one of 100
ms give the same 12 ms request. The loss is L1, so it predicts the median. An
error of 1.0 means the prediction was off by a factor of 2.

**Unfinished bursts:** a burst already running when the capture started is
dropped and not counted in any history (the module does the same for tasks
running when it is loaded). A burst still running at the end is kept only if
at least 12 ms of it was observed: its clamped target is then exact.

## Features

The 21 inputs are exactly what the module computes at the wakeup
(`features()` in `burstnet.c`); a change here must be mirrored there. They
are cheap to maintain per task in the kernel:
- EWMAs use alpha = 1/2 or 1/8, which is a bit shift.
- `log2` can be approximated with an integer find-last-set.

| Feature | Meaning |
|---|---|
| `log2_nr_running` | runnable tasks on the CPU the task last ran on, read live at `sched_waking` (as the module reads it) |
| `log2_sleep`, `has_sleep` | time since it last switched out, at the wakeup |
| `is_new` | first wakeup of a newly forked task |
| `has_waker`, `waker_same_tgid`, `waker_idle` | who woke it (`current` at the wakeup): a thread of the same process, or an interrupt on an idle CPU; for a new task, its parent |
| `log2_weight`, `is_batch`, `is_idle_policy` | nice level and scheduling policy |
| `has_hist`, `log2_hist_n` | whether there are earlier bursts, and how many |
| `log2_prev1..3` | the last three bursts |
| `log2_ewma_fast`, `log2_ewma_slow` | EWMA of burst lengths, alpha 1/2 and 1/8 |
| `log2_ewma_absdev` | EWMA of \|burst − slow EWMA\|: how variable the task is |
| `ewma_preempted` | how often its bursts were preempted (CPU-bound tasks) |
| `log2_ewma_sleep` | EWMA of its earlier sleeps (not this one) |
| `prev_block_io` | the previous burst ended in uninterruptible (I/O) sleep |

Task names are deliberately **not** inputs. Thread names often contain IDs, and
a model keyed on names can't handle programs it hasn't seen. A task's own
history captures the same information in a general form.

`features.py` also writes columns that are not inputs: the capture (`trace`,
`label`, `family`, `level`, `block`, `split`, `status`, from collect.py's
`config.json`), the task (`pid`, `tgid`, `comm`, `proc`, `role`:
foreground / background / other, found by following the process tree from
the processes collect.py started), and `cpu`, `event_ts`, `start_ts`,
`burst_ns`, `n_runs`, `censored`, `wait_ns` (wakeup to first run),
`sleep_ns`.

**To add an input**, compute it in `burst_features` in `features.py`, add its
name to `common.FEATURES`, and compute it the same way in `burstnet.c`; then
run the parity check (experiments/00-dataset.md).

**Memory:** each capture is processed separately and capped at its first
`--max-switches` (default 2M) context switches. That keeps the peak around
3 GB on the largest capture.

## Evaluation

All fixed in `experiments/00-dataset.md` before any data existed.

**Split by block, never within a capture:** train = blocks 1–3, validation =
block 4, test = block 5, plus three test sets never trained on: the 150 % load
level, the mixed captures, and desktop use. `--leave-out FAMILY` trains
without a family and tests on it alone.

**Sampling:** the same number of training wakeups from every (family, level)
cell (`--per-cell`), at most `--max-proc-share` of a capture's quota from one
process. Test captures are subsampled uniformly to `--max-test-per-capture`.

**Metric:** mean |log2 error| per family, averaged equally over families (the
primary number), after clamping prediction and truth to 0.25–12 ms. Also: the
share more than 2× too short (extra preemptions: the costly direction) and the
share within 2×, per family and per load level.

| Baseline | Meaning |
|---|---|
| default 2.8ms | what EEVDF gives every task today |
| global median | one constant for every wakeup |
| prev burst | the classic SJF "last value" predictor |
| EWMA 1/2, EWMA 1/8 | the classic SJF exponential average |
| linear | least-squares regression on the same inputs |

**BurstNet beats a baseline only if it does on the block-5 test, the 150 %
test and the mixed test.** If it doesn't, that is a valid result to report.

## Files

| File | Purpose |
|---|---|
| `common.py` | inputs, request range, kernel constants, `BurstNet`, save/load |
| `features.py` | captures → one row per wakeup, with the module's inputs |
| `train.py` | training, baselines, evaluation, saving |
| `predict.py` | per-process predicted vs actual bursts |
| `ml_benchmark.py` | PyTorch inference latency (an upper reference, not the in-kernel cost) |
| `visualize.py` | torchviz graph of a trained model |
| `export_kernel_model.py` | fixed-point export of a model to `scheds/burstnet_kmod` |

No trained models or datasets are included: every model is trained from a
capture recorded in this repository.

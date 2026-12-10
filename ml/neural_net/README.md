# Remaining-burst prediction model

Trains a small neural network (BurstNet) that predicts, every time a task is
enqueued, **how much longer it will run before it next blocks**. A sched_ext
scheduler assigns a time slice at every enqueue, so the plan is for it to set
the slice from this prediction.

```
procwatch capture ──► features.py ──► enqueues.csv ──► train.py ──► models/<run>/
 (raw events)          (one row per                     (BurstNet +    ├── model.ts       TorchScript
                        enqueue)                         baselines)    ├── state_dict.pt
                                                                       ├── weights.json   plain weights, for a BPF port
                                                                       ├── meta.json      features, metrics, settings
                                                                       └── graph.png      (visualize.py)
```

## Quick start

All commands are run from `ml/neural_net` with the virtualenv active
(`source ../.venv/bin/activate`).

```bash
# 1. capture labelled workloads (root needed; see procwatch/README.md)
cd ../../procwatch && make && sudo ./capture_workloads.sh -d 60 && cd -
for d in ../../procwatch/traces/*/; do python ../../procwatch/check_trace.py $d; done

# 2. build the dataset (~3 GB RAM peak, a few minutes)
python features.py ../../procwatch/traces/* -o data/enqueues.csv

# 3. train and compare against the baselines (~1 minute)
python train.py data/enqueues.csv --out models/run1
python train.py data/enqueues.csv --out models/holdout-mixed --holdout-label mixed

# 4. inspect
python predict.py models/run1 data/enqueues.csv --proc schbench
python ml_benchmark.py models/run1
python visualize.py models/run1
```

## What is predicted

A **CPU burst** is the total time a task runs from a wakeup until it next blocks
voluntarily, summed across any preemptions in between. A task blocked if, at
its switch-out, `preempt == 0` and `prev_state != 0`. Any other switch-out
leaves it runnable: it was preempted, usually because its slice ran out.

A prediction is made at each **enqueue**:
- **wakeup**: the task has just become runnable (the start of a burst)
- **requeue**: it was preempted and goes back on the queue (the middle of a burst)

The target is the **remaining burst**: the time the task will still run in this
burst, from this enqueue on. It is capped at `CAP_NS = 100 ms` (in `common.py`),
because a CPU-bound task may never block, so its remaining time is unbounded.
The model predicts `log2(min(remaining, cap))`. The loss is L1, so it predicts
the median. An error of 1.0 means the prediction was off by a factor of 2.

**Why every enqueue and not only wakeups:** a CPU-bound task wakes up once and
then runs for the whole capture. Predicting only at wakeups gave it a single
example, which the end of the capture usually cut off. In the `cpu-saturated`
capture, stress-ng contributed 36 examples instead of 102,502. Predicting at
every requeue fixes that, and matches when a scheduler actually sets slices.

**Cut-off bursts:** a burst still running when the capture ends has an unknown
remaining time. Its enqueues are kept only if at least `CAP_NS` of running was
observed after them, so the capped target is exact (the `censored` column).
The rest are dropped.

## Features

All features use only information available **at the enqueue**. They are
cheap to maintain per task in BPF:
- EWMAs use alpha = 1/2 or 1/8, which is a bit shift.
- `log2` can be approximated with an integer find-last-set.

| Feature | Meaning |
|---|---|
| `is_requeue` | 0 = wakeup, 1 = requeued after preemption |
| `log2_elapsed` | time already run in the current burst |
| `log2_n_requeue` | times preempted in the current burst |
| `log2_nr_running` | runnable tasks on the CPU it is queued on |
| `log2_sleep`, `has_sleep` | how long it slept before the wakeup that started this burst |
| `is_new` | first wakeup of a newly forked task |
| `has_waker`, `waker_same_tgid`, `waker_idle` | who woke it: a thread of the same process, or an interrupt on an idle CPU |
| `log2_weight`, `is_batch`, `is_idle_policy` | nice level and scheduling policy |
| `has_hist`, `log2_hist_n` | whether there are earlier bursts, and how many |
| `log2_prev1..3` | the last three bursts |
| `log2_ewma_fast`, `log2_ewma_slow` | EWMA of burst lengths, alpha 1/2 and 1/8 |
| `log2_ewma_absdev` | EWMA of \|burst − slow EWMA\|: how variable the task is |
| `ewma_preempted` | how often its bursts were preempted (CPU-bound tasks) |
| `log2_ewma_sleep` | typical sleep length |
| `prev_block_io` | the previous burst ended in uninterruptible (I/O) sleep |

Task names are deliberately **not** inputs. Thread names often contain IDs, and
a model keyed on names can't handle programs it hasn't seen. A task's own
history captures the same information in a general form.

`features.py` also writes bookkeeping columns that are not inputs:
`trace`, `label`, `pid`, `tgid`, `comm`, `proc` (process name), `cpu`,
`enqueue_ts`, `run_start_ts`, `run_idx`, `run_ns`, `elapsed_ns`,
`remaining_ns`, `burst_ns`, `censored`, `wait_ns` (runqueue wait) and
`sleep_ns`.

**To add a feature**, compute it in `features.py`, in `burst_features` (per
burst) or `enqueue_rows` (per enqueue). Then add its name to `common.FEATURES`.
Every feature must use only information from before the enqueue.

**Memory:** each capture is processed separately and capped at its first
`--max-switches` (default 2M) context switches. That keeps the peak around
3 GB on the largest capture.

## Evaluation

`train.py` splits each capture **by time**: the first 70% for training, the
next 15% for validation and the last 15% for testing. The test set is always
"the future". `--holdout-label` holds out whole workloads instead, to test
whether the model generalises to a workload it has never seen.

Busy workloads produce far more enqueues than quiet ones.
`--max-train-per-trace` (default 300k) randomly subsamples each capture's
training rows so that no single workload dominates. Test sets are never
subsampled.

The model is compared against:

| Baseline | Meaning |
|---|---|
| global median | one constant for every enqueue |
| prev burst | the classic SJF "last value" predictor |
| EWMA 1/2, EWMA 1/8 | the classic SJF exponential average |
| MLFQ-style | EWMA at a wakeup; on a requeue, the time already run ("a task that has run long will keep running") |
| linear | least-squares regression on the same features |

Metrics are reported for all enqueues, for **long remaining bursts**
(≥ `--long-ns`, default 1 ms), and per workload:
- `MAE log2`: mean absolute error in log2 (a factor-of-2 error = 1.0)
- `within2x`: fraction of predictions within a factor of 2 of the actual value
- `too short`: fraction of predictions more than 2× too short, the costly
  direction for a slice because it causes extra preemptions
- `R2`: R² on the log2 target

Long remaining bursts are the ones where the slice matters. A task that blocks
after 20 µs is unaffected by any slice length. `--long-weight W` weights them W
times more in the loss.

**The network is only worth deploying if it beats the baselines, especially on
long remaining bursts.** If it doesn't, that is a valid result to report.

## Files

| File | Purpose |
|---|---|
| `common.py` | feature list, cap, kernel constants, `BurstNet`, save/load |
| `features.py` | procwatch captures → per-enqueue dataset |
| `train.py` | training, baselines, evaluation, saving |
| `predict.py` | per-process predicted vs actual remaining bursts |
| `ml_benchmark.py` | PyTorch inference latency (an upper reference, not the in-kernel cost) |
| `visualize.py` | torchviz graph of a trained model |
| `export_kernel_model.py` | fixed-point export of a model to `scheds/burstnet_kmod` |

No trained models or datasets are included: every model is trained from a
capture recorded in this repository.

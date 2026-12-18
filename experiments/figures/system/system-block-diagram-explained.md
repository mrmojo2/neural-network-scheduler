---
title: "System block diagram: description"
---

![Overall system block diagram](system-block-diagram.png)

## System overview

The system has four stages:

1. **Data collection** records how real tasks behave under the default scheduler.
2. **Learning** turns those recordings into a dataset and trains a neural network to predict CPU bursts.
3. **Online inference** runs the trained network inside the kernel and uses each prediction as the task's EEVDF request.
4. **Evaluation** measures the effect of those requests on benchmarks.

Stages 1 and 2 run offline, once. Stage 3 runs on every wakeup while the module is loaded. Stage 4 runs the module under controlled conditions.

The colours mark where each block runs: blue for kernel space, grey for user space, orange for the learned model and its data. Solid arrows carry data; dashed arrows show control (loading the module, scheduling the benchmarks).

## 1. Data collection (`procwatch/`)

**Workloads.** The foreground programs whose scheduling behaviour is recorded, in six families with different burst patterns:

- **compile:** a binutils build, with long CPU-bound bursts;
- **interactive:** a WebGL animation in a browser;
- **io:** fio doing direct disk reads;
- **message-passing:** processes exchanging short messages;
- **periodic:** threads that wake on a fixed period, compute, and sleep;
- **request-response:** schbench, a server answering requests.

A seventh setting, **mixed**, runs several families at once and is used only for testing.

**Background load.** `stress-ng --cpu K` starts K workers that compute and never sleep, so the foreground has to compete for the CPUs. On the 8-CPU test machine, K = 2, 6, 10 and 14 give loads of 50 %, 100 %, 150 % and 200 %. At 200 % there are about twice as many runnable tasks as CPUs, so the scheduler must constantly choose who waits.

**Linux kernel 7.3, EEVDF scheduler.** The unmodified kernel schedules everything during data collection, with the default request of 2.8 ms for every normal task. The recorded behaviour is therefore how tasks run under the default policy.

**procwatch.** An eBPF tracer written with libbpf and CO-RE. It attaches to five scheduler tracepoints of the BTF-typed (`tp_btf`) kind:

- `sched_switch`: a CPU switches from one task to another;
- `sched_waking` and `sched_wakeup`: a sleeping task is woken;
- `sched_wakeup_new`: a new task starts;
- `sched_process_exit`: a task ends.

Each time one fires, a small kernel-side program writes an event into a BPF ring buffer. The event holds a timestamp, CPU, process and thread IDs, priority, scheduling policy, task state, task name, run-queue length and, for wakeups, the waking task. A user-space reader empties the buffer and writes the events to disk. procwatch records only raw events; everything derived from them is computed offline, so new inputs can be tried without collecting data again. If the ring buffer is full, the event is counted as dropped, and a capture with any drops is rejected.

**Raw traces.** Each capture is one CSV file per event type (switch, waking, wakeup, exit) plus a `meta.txt` with the kernel version, clock offsets and event counts. The runner `collect.py` records one capture per cell (family × load), 90 s each. It shuffles the cells, checks the machine before each capture (fixed CPU frequency, turbo off, temperature below 40 °C), and repeats a capture if it is rejected. The collection was repeated in five blocks, giving **97 captures**.

### The raw trace files

Each capture directory holds four CSV files, one per kind of event, and a `meta.txt`. Every row is one event, written in the order the events reached the ring buffer. A few conventions hold in all four files:

- `ts_ns` is the time of the event in nanoseconds on the kernel's monotonic clock (`CLOCK_MONOTONIC`), the same clock on every CPU, so events from different files and CPUs can be merged into one timeline.
- `cpu` is the CPU the event fired on.
- `pid` is the kernel's ID of one **thread**; `tgid` is the ID of the **process** it belongs to (for a single-threaded program the two are equal).
- `comm` is the thread's name, at most 15 characters.
- `prio` is the kernel priority: 120 is a normal task at nice 0, and 100–139 covers nice −20 to +19. `static_prio` is the same value without temporary boosts.
- `policy` is the scheduling class: 0 normal, 3 batch, 5 idle (all handled by EEVDF), 1 and 2 real-time (not handled by the module).
- `kthread` is 1 for kernel threads, which the module never changes.

#### switch.csv: every context switch

Written at `sched_switch`, each time a CPU stops running one task (`prev`) and starts another (`next`). This is the main file: the sequence of switches on each CPU is a complete timeline of who ran there and for how long.

| Column | Meaning |
|---|---|
| `ts_ns`, `cpu` | when the switch happened, and on which CPU |
| `prev_pid`, `prev_tgid`, `prev_comm`, `prev_prio`, `prev_policy` | the task leaving the CPU |
| `prev_state` | the leaving task's state: 0 = still runnable; non-zero = it is going to sleep (bit 0x1 interruptible sleep, 0x2 uninterruptible, usually disk I/O, 0x80 the thread is exiting) |
| `preempt` | 1 = the task was forced off the CPU (preempted); 0 = it gave up the CPU itself |
| `prev_sum_exec_ns` | the kernel's running total of CPU time used by the leaving task, for cross-checking |
| `next_pid`, `next_tgid`, `next_comm`, `next_prio`, `next_policy` | the task entering the CPU |
| `nr_running` | number of runnable tasks on this CPU's run queue at the switch |

A task really **blocks** (ends its burst) only when `preempt = 0` and `prev_state ≠ 0`. A preempted task can already have a sleep state set and still be runnable. Thread ID 0 is the idle task (`swapper/N`); its rows mark when a CPU was idle and are kept so that every CPU's timeline has no gaps.

#### waking.csv: who woke whom

Written at `sched_waking`, at the moment a sleeping task is woken, in the context of the task or interrupt doing the waking. This is the point at which the kernel module makes its prediction, so it is the anchor of each training row.

| Column | Meaning |
|---|---|
| `ts_ns`, `cpu` | when the wake-up was issued, and on which CPU |
| `pid`, `tgid`, `comm` | the task being woken |
| `waker_pid`, `waker_tgid`, `waker_comm` | the task running when the wake-up was issued; for a wake-up from a timer or device interrupt, this is whichever task the interrupt happened to interrupt |
| `task_cpu` | the CPU the woken task last ran on (no new CPU has been chosen yet) |
| `nr_running` | runnable tasks on that CPU at this moment |
| `static_prio`, `policy`, `kthread` | the woken task's priority, policy and kernel-thread flag |

#### wakeup.csv: when a task became runnable, and where

Written at `sched_wakeup`, or `sched_wakeup_new` for a task that has just been created, once the woken task has been placed on a run queue. It follows the matching `waking` row by a few microseconds.

| Column | Meaning |
|---|---|
| `ts_ns`, `cpu` | when the task was placed on a run queue |
| `pid`, `tgid`, `comm`, `prio`, `policy` | the task |
| `target_cpu` | the CPU whose run queue it was placed on (can differ from `task_cpu` in `waking.csv`: the task was moved) |
| `is_new` | 1 = the first wake-up of a newly created task (`sched_wakeup_new`); 0 = an ordinary wake-up |
| `nr_running` | runnable tasks on the target CPU, after this task was added |
| `static_prio`, `kthread` | priority without boosts, kernel-thread flag |

New tasks have no `waking` row, so for them `wakeup_new` is the prediction point.

#### exit.csv: thread exits

Written at `sched_process_exit`, when a thread ends.

| Column | Meaning |
|---|---|
| `ts_ns`, `cpu` | when the thread exited |
| `pid`, `tgid`, `comm` | the thread |
| `sum_exec_ns` | its total CPU time over its whole life, in nanoseconds |

Exits mark where a thread ID stops being valid (the kernel can reuse it later for an unrelated thread), and the total CPU time is a cross-check on the run lengths rebuilt from `switch.csv`.

#### meta.txt: the capture's metadata

One `key=value` per line: the capture's label, kernel version, number of CPUs, procwatch's own process ID (so its events can be removed), the monotonic and wall-clock times at the start (to convert `ts_ns` to a date), the duration, the ring-buffer size, whether `nr_running` could be read, and for each event type the number of events written and dropped. A capture with any dropped event was rejected.

For example, capture `b1-periodic-100` (periodic workload at 100 % load) recorded 232,649 switches, 129,051 wakings, 129,103 wakeups and 55 exits, with none dropped. Its duration is 112 s rather than 90 s because procwatch is started before the background and foreground and stopped after them.

#### Example: one burst of one thread

These rows from `b1-periodic-100` follow one thread of the periodic workload (thread 70389 of process 70387) through one wake-up, run and sleep:

| File | `ts_ns` (last 7 digits) | CPU | What the row says |
|-------|---------|---|------------------------------------|
| waking | …0163968 | 4 | the thread is woken; it last ran on CPU 4, which had 1 runnable task; the waker is the task an interrupt interrupted |
| wakeup | …0176512 | 0 | 12.5 µs later it is placed on CPU 0's run queue (moved from CPU 4); `is_new` = 0 |
| switch | …0180558 | 0 | 4.0 µs later CPU 0 switches from its idle task to the thread (`next_pid` 70389) |
| switch | …0560937 | 0 | the thread switches out with `preempt` 0 and `prev_state` 8193 (0x2001: interruptible sleep): it blocked |

The run lasted 560,937 − 180,558 = 380,379 ns, and since the thread blocked at its end, this is a complete **burst of 0.38 ms**. `features.py` makes one training row from this: the inputs are computed at the `waking` row, and the target is log2(380,379) ≈ 18.5. If the thread had been preempted instead (`preempt` = 1), the burst would have continued into its next run.

## 2. Learning (`ml/neural_net/`, offline)

**features.py.** Turns each capture's raw events into one training row per wakeup:

1. It rebuilds every CPU's timeline to get the length of each run, from switch-in to switch-out.
2. It joins each task's runs into **bursts**: the CPU time a task uses from waking until it next blocks. Being preempted does not end a burst; voluntarily going to sleep does.
3. At each wakeup it computes the **21 inputs** the kernel module will be able to compute at the same moment:
    - the task's previous three bursts;
    - fast and slow moving averages of its bursts, and their spread;
    - how often it was preempted;
    - how long it slept, and its average sleep;
    - whether its last sleep was disk I/O;
    - who woke it;
    - its priority and policy;
    - the run-queue length.
4. The **target** is the burst that starts at that wakeup, as log2 of nanoseconds, clamped to the module's range of 0.25–12 ms.

Only what the module handles is kept: user threads with a normal (fair) policy.

**dataset-v1.** The result is 88.1 million rows (5.7 GB). It is split by **block**, never inside a capture:

- training: blocks 1–3;
- validation: block 4;
- test: block 5.

Two further test sets are never trained on: the 150 % load level and the mixed workload. This way the model is always tested on a new run of the workload, not on neighbouring wakeups from the same recording.

**train.py.** Trains BurstNet, a small multilayer perceptron, in PyTorch.

- **Sampling:** the same number of wakeups from every family and load level, so the busiest workloads do not dominate.
- **Training:** L1 loss on log2 of the burst (it predicts the median and is robust to rare huge bursts), AdamW, and early stopping on the validation loss.
- **Size selection:** four sizes were trained. The smallest within 0.02 of the best validation error was kept, **21-8-1** (21 inputs, one hidden layer of 8 units, 1 output), because the kernel pays for every multiply-add.
- **Test result:** mean absolute error 0.233 log2, against 0.314 for the best simple predictor and 3.03 for the fixed 2.8 ms request.

**export_kernel_model.py.** The kernel cannot use floating point, so the trained network is converted to integer arithmetic:

- the input standardisation (subtract the mean, divide by the standard deviation) is folded into the first layer's weights;
- inputs are fixed-point with 8 fractional bits (Q8), weights with 14 (Q14) and biases with 22 (Q22), with sums in 64-bit integers;
- two 256-entry tables replace log2 and 2^x.

The result is written as a C header, `burstnet_model.h`, and compiled into the module. On a 5 % sample of the dataset the integer network differs from the float one by 0.002 log2 on average.

## 3. Online inference (`scheds/burstnet_kmod/`, kernel space)

`burstnet.ko` is a loadable kernel module. It does not replace the scheduler. It only changes each task's request inside Linux's own EEVDF.

**Tracepoint probes.** The module attaches to the same scheduler tracepoints as procwatch:

- `sched_switch`;
- `sched_waking`;
- `sched_wakeup` and `sched_wakeup_new`;
- `sched_process_exit`, used to free a task's entry.

It ignores kernel threads and tasks that do not use the normal (fair) policy.

**Per-task history.** A hash table keyed by task holds what the inputs need: the last three bursts, the moving averages, the preemption and sleep statistics, and the time the task last stopped. These are updated with exactly the definitions `features.py` used offline. At each context switch the module adds the finished run to the task's current burst. If the task blocked rather than being preempted, the burst ends and the history is updated.

**BurstNet 21-8-1.** At each wakeup (`sched_waking`, or `sched_wakeup_new` for a new task), the module computes the 21 inputs from the history and runs the integer network: 176 multiply-adds, about 0.6–0.9 µs per prediction. The output is log2 of the predicted burst.

**Clamp, write `se.slice`.** The prediction is converted to nanoseconds and clamped to 0.25–12 ms. It is then written as the task's request in its scheduling entity (`se.slice`, with `custom_slice` set, the same fields `sched_setattr` uses).

- If the task is off the run queue, the request is written at once and applies when the task is enqueued.
- If the task is still queued (EEVDF can keep a sleeping task queued for a while), the value is held and written when the task is next switched in.

When the module is unloaded, every task it changed goes back to the default request. A `dry_run` parameter makes the module predict without writing anything, which measures its own cost.

**EEVDF.** The kernel scheduler then works as usual. Each task gets a **virtual deadline** = eligible time + request / weight, where eligible time is the point from which the task is entitled to run. Among eligible tasks, EEVDF runs the one with the earliest deadline. A shorter request therefore gives an earlier deadline (the task runs sooner after waking) and more frequent preemption. A longer request gives a later deadline and fewer preemptions. Fairness is unchanged: the eligibility rule still gives every task its share of CPU time.

## 4. Evaluation (`benchmark/`, `tools/`)

**exp01.py.** Runs experiment 01, fixed in a plan before any run. It compares four treatments:

| Treatment | Module | Request |
|---|---|---|
| A | not loaded | default 2.8 ms |
| A′ | loaded, `dry_run` | unchanged (measures the module's cost) |
| B | loaded | the network's prediction |
| C | loaded | 0.25 ms for every task (control) |

C tests whether any effect of B comes from the predictions themselves or simply from shorter requests.

Each treatment runs on every combination of 4 benchmarks × 2 loads (100 % and 200 %), repeated in 5 blocks: 160 runs. Within a block, the order of cells and treatments is shuffled with a fixed seed. Each run starts from a clean state (caches dropped, machine checked) and loads the module as the treatment requires. It then starts the background load, runs the benchmark, and rejects and repeats the run if the CPU throttled or the setup changed.

**Benchmarks.**

| Benchmark | Models | Measured |
|---|---|---|
| schbench | a request/response server | request latency |
| aquarium | an interactive graphics app | frame times and frame rate |
| periodic | real-time-style loops | wake-up lateness and missed periods |
| compile | a batch build | wall time |

While they run, the kernel schedules their threads using the requests the module set (dashed arrow from EEVDF).

**Per-run results.** Each run directory holds:

- `config.json`: the run's settings, treatment and versions;
- `system.json`: the machine state before and after;
- `metrics.json`: benchmark metrics, context switches per second, the background's CPU time and the module's counters.

**analyze_exp01.py.** For each benchmark, load level and comparison (A′ vs A, B vs A′, C vs A′, B vs C), it computes the ratio of medians over the 5 blocks, with a bootstrap 95 % confidence interval. It then applies the rule fixed in advance:

- **helps:** the main metric is better and its interval excludes 1, with no guard metric more than 5 % worse;
- **hurts:** the main metric is worse, or a guard metric is more than 5 % worse.

**plot_results.py.** Draws the figures: one per metric per benchmark, the summary chart of all comparisons, and the model's training curves and predicted-vs-actual plots.

## Connections between the stages

- **Raw events (1 → 2):** the traces procwatch recorded are the only input to the learning stage.
- **Weights, compiled in (2 → 3):** the exported header is compiled into `burstnet.ko`. Changing the model means rebuilding the module.
- **Loads module (4 → 3, dashed):** the experiment runner loads the module with the parameters of treatment A′, B or C, and unloads it after each run.
- **Schedules the benchmark threads (3 → 4, dashed):** the requests the module writes change how EEVDF schedules the benchmarks, which is what the evaluation measures.

The same definitions of a burst and of the 21 inputs are used in `features.py` (offline) and in `burstnet.c` (in the kernel). A parity check confirmed that the module computes the same inputs as the dataset. This is what lets a network trained on recorded traces make valid predictions inside the running kernel.

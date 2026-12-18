---
title: "Flowcharts of the main programs, explained"
---

The system has eight main programs. Data collection records how real tasks use the CPU (charts 1 and 2). Feature extraction turns those records into a dataset (chart 3). Training fits the network and exports it to the kernel (charts 4 and 5). The kernel module uses the network while the system runs (chart 6), and experiment 01 measures the effect (charts 7 and 8).

All charts use the same shapes:

| Shape | Meaning |
|------|-------------------------------------|
| Grey oval | start or end of the program, or the event that triggers it |
| Grey rounded box | a processing step |
| Orange diamond | a decision; the arrows leaving it are labelled with the answer |
| Blue parallelogram | data read from or written to files |

\newpage

## 1. Data collection: one block of captures (`procwatch/collect.py`)

![](01-collect.png){width=62%}

`collect.py` records the training data. One call records one **block**. A block contains one 90-second **capture** for every combination of workload family and background load: the six families (periodic, request-response, compile, message-passing, io, interactive) at 50 %, 100 % and 200 % load, 18 captures in all. Block 5 also records every family at 150 % load and one mixed workload; these are used only for testing.

**Planning.** The program first lists the block's cells (family and load) and shuffles their order with a fixed random seed. The order is random so that slow changes in the machine, such as warming up over an hour, do not always fall on the same workload. The seed is fixed so that the order can be repeated.

**Skipping finished cells.** For each cell it checks whether an accepted capture already exists. If so, the cell is skipped. A block that was interrupted can therefore be restarted with the same command, and it continues where it stopped.

**Preparing the machine.** For the compile and mixed workloads, the source tree is restored to a clean state so that every compile does the same work. The page cache is dropped so that no capture starts with files already in memory. Then `machine.py begin` checks the machine profile: CPU frequency settings, turbo off, the expected kernel. It waits until the CPU temperature is below 40 °C. The machine state is saved to `system.json`.

**Recording.** The tracer `procwatch` is started first, so that it sees the whole run. Then the background load starts: `stress-ng --cpu K` with K = 2, 6, 10 or 14 workers for 50, 100, 150 or 200 % load on the 8 CPUs (the foreground workload adds to this). Then the foreground workload starts. It runs as the normal user who started `sudo`, not as root, so that it behaves like an ordinary program. The capture lasts 90 s from the start of the foreground workload. Afterwards the foreground, the background and the tracer are stopped. Every process of each session is stopped, including children such as `make`'s compilers.

**Accept or reject.** A capture is **rejected** if:

- the tracer dropped any events;
- the CPU was throttled;
- the machine state changed during the run;
- the foreground workload exited early;
- or the machine check had failed and the run was forced.

A rejected capture is not deleted. It is kept for inspection, and the cell is recorded again later under a new name (`<id>-r2`, `-r3`, ...). Either way the event files are compressed with zstd. `config.json` records the settings and which process IDs had which role (foreground, background, tracer). The loop continues until no cells are left.

\newpage

## 2. procwatch: the eBPF scheduler tracer (`procwatch/procwatch.c`, `procwatch.bpf.c`)

![](02-procwatch.png){width=92%}

`procwatch` records every scheduler event with a nanosecond timestamp. It has two parts that run at the same time and are connected by a **ring buffer**, a fixed-size block of memory shared between the kernel and the program.

**Kernel side (right).** A small eBPF program is attached to five scheduler tracepoints: `sched_switch` (a CPU changes task), `sched_waking` (a task is being woken), `sched_wakeup` and `sched_wakeup_new` (the woken or newly created task is put on a run queue), and `sched_process_exit`. It runs inside the kernel every time one of them fires:

1. Events about `procwatch` itself are ignored, so that the tracer does not record its own activity. Context switches are always kept, because they decide which task held the CPU.
2. It reserves a slot in the ring buffer. If the buffer is full, the event is lost; it counts a **drop** in a per-CPU counter and stops. Drops are reported at the end, and a capture with any drops is rejected (chart 1).
3. It fills in the record: timestamp, CPU, process and thread IDs, priority, scheduling policy, task state, command name, number of tasks on the run queue, and for wakeups the waking task.
4. It submits the record. The user-space reader is woken only when enough data is waiting, not for every event. This keeps the tracer's own CPU use low.

**User side (left).** The program reads its options: output directory and duration. It loads the eBPF program, attaches it to the tracepoints, and opens one CSV file per event type: `switch.csv`, `waking.csv`, `wakeup.csv`, `exit.csv`. It then repeats a loop. It waits up to 100 ms for data in the ring buffer and writes each event as one CSV row. It stops when the duration is reached or when it is interrupted with Ctrl+C. Then it reads what is still in the buffer, so that no recorded event is lost at the end. Finally it writes `meta.txt`: the run label, kernel version, number of CPUs, the offset between the kernel clock and wall-clock time, and the number of events written and dropped of each type.

The dashed arrow is the ring buffer: records submitted by the kernel side are read by the poll step of the user side.

\newpage

## 3. Feature extraction: traces → one row per wakeup (`ml/neural_net/features.py`)

![](03-features.png){width=52%}

`features.py` turns the raw event files of each capture into the training table. The table has one row per wakeup: the 21 inputs the network sees, and the burst length it should predict.

It handles one capture at a time. It reads `switch.csv`, `waking.csv` and `wakeup.csv`, and from `config.json` the family, the load level, the block and the role of each process.

1. **Runs.** For each CPU it follows the context switches in time order. Each stretch from a task's switch-in to its switch-out is a **run**, with a known length.
2. **Bursts.** For each task it joins consecutive runs into **bursts**. A burst ends when the task **blocks**, i.e. switches out voluntarily and is no longer runnable (it waits for a lock, a timer, I/O). If the task was preempted and is still runnable, the burst continues with its next run. A burst is therefore the CPU time a task wants between two sleeps, which is what the module predicts.
3. **Partial bursts at the start.** A task that was already running when the capture started has a burst of unknown length. That burst is dropped.
4. **Prediction point.** Each burst is attached to the event at which the kernel module will make its prediction: `sched_waking`, or `sched_wakeup_new` for the first run of a new task. Some inputs come from that event: the run-queue length, the waking task, and whether the task is new.
5. **History.** For each task, in time order, it keeps the history of earlier bursts: the last three bursts, the fast (α = 1/2) and slow (α = 1/8) moving averages, their deviation, the share of preempted bursts, the moving average of sleep times, and whether the last burst ended in I/O. Only bursts that ended **before** the wakeup are used. The module has the same information at the same moment, so training and kernel see the same inputs.
6. **Filter.** Only wakeups the module handles are kept: user threads (not kernel threads), with the normal fair-scheduling policy (`SCHED_OTHER`, `SCHED_BATCH`, `SCHED_IDLE`), and not the tracer itself.
7. **Bursts cut off at the end.** A burst still running when the capture ended has an unknown final length. It is kept only if at least 12 ms was already observed. Every target above 12 ms is clamped to 12 ms anyway, so its target is known exactly.
8. **Output.** Each remaining burst becomes one row: the 21 inputs plus the target log2(burst in ns). The rows are written to `<capture>.csv.zst`.

After all captures, the dataset `dataset-v1` has 88.1 million rows from 97 captures.

\newpage

## 4. Training and network-size selection (`ml/neural_net/train.py`)

![](04-train.png){width=50%}

`train.py` trains several network sizes, keeps one, and measures it on the test data.

**Data.** It loads the per-capture files and splits them by the capture's block: blocks 1–3 for training, block 4 for validation, block 5 for testing. The 150 % load and mixed captures are separate test sets, never used in training. Splitting by block, not by row, means that wakeups from the same 90-second capture never appear in both training and testing.

**Sampling.** The training set takes 60,000 rows from each (family, load) cell, so that every workload counts equally. No single process may supply more than 10 % of a capture's share, so that the many identical `stress-ng` workers do not dominate. Validation is sampled the same way at a fifth of the size.

**Preparation.** The inputs are standardised with the mean and standard deviation of the training set; these values are stored with the model. The target log2(burst) is clamped to the request range, 0.25–12 ms.

**Training loop (one per candidate size).** The candidates are a hidden layer of 8 or 16 neurons, or two hidden layers of 16–16 or 32–32. For each candidate:

1. One **epoch**: one pass over the training set in shuffled batches of 1,024, with the AdamW optimiser, learning rate 10⁻³, and L1 loss (mean absolute error).
2. Compute the L1 error on the validation set.
3. If it is better than the best so far by at least 10⁻⁴, save a copy of these weights and reset the patience counter. Otherwise add 1 to the counter.
4. Stop after 8 epochs in a row without improvement (**early stopping**), or after 100 epochs. Otherwise repeat from step 1.
5. Restore the saved best weights and record the validation score.

**Choosing the size.** Of the four candidates, it keeps the **smallest** network whose validation error is within 0.02 of the best. Every multiply-add runs in the kernel at every wakeup, so a small network is worth a small loss of accuracy. This chose 21-8-1 (error 0.201, against the best 0.191 for 21-32-32-1).

**Testing.** Only the chosen network is evaluated on the three test sets. It is compared with simple predictors: the fixed default request (2.8 ms), the previous burst, the moving averages, and linear regression on the same inputs. The weights, `meta.json` (settings and results), `train.log` and the metrics are saved to `models/dataset-v1/`.

\newpage

## 5. Export to integer C for the kernel (`ml/neural_net/export_kernel_model.py`)

![](05-export.png){width=45%}

The Linux kernel does not use floating-point arithmetic, so the trained network must be converted to integers before the module can use it.

1. **Read** the trained floating-point weights and the input means and standard deviations.
2. **Fold the standardisation into layer 1.** Standardising and then multiplying by W₁ is the same as multiplying by W₁ / σ and adjusting the bias: W₁′ = W₁ / σ, b₁′ = b₁ − W₁′ · μ. The kernel then needs no separate standardisation step.
3. **Quantise.** Every number is stored as an integer with a fixed number of fractional bits. Weights have 14 (Q14, in 32-bit integers) and biases 22 (Q22, in 64-bit integers). Inputs and hidden values have 8 (Q8), so a product of an input and a weight has 8 + 14 = 22 fractional bits and can be added to the bias directly. The sums are 64-bit, and shifting right by 14 brings them back to Q8.
4. **Tables.** Two functions are replaced by 256-entry lookup tables: log2(1 + x), used for the inputs, and 2^(f/256), used to turn the output back into nanoseconds.
5. **Write** everything to the C header `burstnet_model.h`.
6. **Check (optional).** With `--check`, it takes a 5 % sample of the dataset (4.4 million wakeups) and compares the integer prediction with the floating-point one, and both with the true bursts. The difference is 0.002 log2 on average.
7. **Build.** `make` compiles the kernel module `burstnet.ko` with this header.

\newpage

## 6. BurstNet kernel module: per-event logic (`scheds/burstnet_kmod/burstnet.c`)

![](06-burstnet-kmod.png){width=100%}

The module attaches to the scheduler's tracepoints. It keeps a small history entry for each task, predicts a burst at each wakeup, and sets the task's EEVDF **request** (`se.slice`) from the prediction. The chart has three parts.

**At a wakeup** (`sched_waking`, `sched_wakeup_new`):

1. Only user threads with a fair-scheduling policy are handled; anything else returns at once.
2. The module finds the task's history entry, or creates one for a new task.
3. If the task is already in a burst, there is nothing to predict and it returns. This happens when a running task is woken again.
4. It records which task woke this one, and the sleep time: now minus the moment the task last stopped.
5. It computes the 21 inputs as Q8 integers, from the history entry and the current state of the system.
6. It runs the integer 21-8-1 network, about 0.6 µs per prediction.
7. It converts the output to nanoseconds (2^ŷ) and clamps it to the allowed range, `min_us`..`max_us`, by default 0.25–12 ms.
8. In **dry-run** mode (treatment A′) it stops here. Everything is computed but nothing is changed, which measures the module's cost on its own.
9. If the task is **not on a run queue** yet, which is the normal case at `sched_waking`, the request is written to `se.slice` immediately. The scheduler then uses it when the task is enqueued and computes its virtual deadline. If the task is already on a run queue, the scheduler's state must not be changed under it, so the value is kept as **pending** and written at the task's next switch-in.

**At a context switch** (`sched_switch`, from task *prev* to task *next*):

1. The length of *prev*'s run is added to its current burst.
2. If *prev* was preempted or is still runnable, the burst continues, and a requeue counter is increased.
3. Otherwise *prev* blocked, so the burst has ended. Its history is updated: the last three bursts, the moving averages, the deviation, the preempted share, and whether it ended in I/O sleep. This history feeds the next prediction.
4. For *next*, it starts timing the new run.
5. If *next* has a pending request, it is written to `se.slice` now. It takes effect from the task's next deadline.

**Other events.**

- When a task exits (`sched_process_exit`), its history entry is freed.
- When the module is unloaded, every task whose request it changed is set back to the default. The system is then in the same state as before it was loaded.

\newpage

## 7. Experiment 01 runner: one block (`benchmark/exp01.py`)

![](07-exp01.png){width=50%}

`exp01.py` runs the benchmarks under each treatment. One call runs one block: every benchmark, load and treatment once.

**Planning.** There are 4 benchmarks (schbench, aquarium, periodic, compile) at 2 background loads (100 % and 200 %), 8 cells in all. Each cell is run under 4 treatments:

- **A**: no module, the default request;
- **A′**: the module in dry-run mode;
- **B**: the module setting requests from the network;
- **C**: the module setting a fixed 0.25 ms for every task.

That is 32 runs per block. Their order is shuffled with a fixed seed per block, so that a slow drift in the machine does not always fall on the same treatment.

**Each run:**

1. If a run with this ID was already accepted, it is skipped, so an interrupted block can be restarted.
2. For compile, the source tree is reset to a clean state. The page cache is dropped, and the program makes sure the module is not loaded from an earlier run.
3. `machine.py begin` checks the machine profile and waits for the temperature gate, as in data collection. The settings are written to `config.json`.
4. For A′, B and C it loads `burstnet.ko` with the treatment's parameters: `dry_run=1` for A′, the defaults for B, and `min_us=max_us=250` for C, which forces every request to 0.25 ms. For A nothing is loaded.
5. It starts the background load, `stress-ng --cpu K` (K = 6 for 100 %, 14 for 200 %), and waits 5 s for it to settle.
6. It runs the benchmark: 5 s warm-up and 30 s of measurement, or the complete build for compile.
7. During the run it also measures context switches per second, the CPU time the background received, and the module's counters (predictions made, requests set, time per prediction).
8. It stops everything and unloads the module.

**Accept or reject.** A run is rejected if:

- the benchmark failed or `stress-ng` exited early;
- the CPU throttled;
- the machine state changed;
- the run was forced despite a failed machine check;
- or the module behaved wrongly for the treatment: in dry-run it set requests, or in B or C it set none.

As in data collection, a rejected run is kept and retried later under a new ID (`-rN`). The results are written to `metrics.json` with the logs.

\newpage

## 8. Analysis of experiment 01 (`benchmark/analyze_exp01.py`)

![](08-analyze.png){width=50%}

`analyze_exp01.py` turns the runs into a verdict for each comparison.

1. **Load.** It reads the accepted runs. If a run was retried, the accepted retry replaces the rejected attempt. A cell therefore has one value per treatment from each of the 5 blocks.
2. **Comparisons.** For each cell it makes four comparisons:
   - A′ vs A: the cost of the module alone;
   - B vs A′: the effect of the network's requests;
   - C vs A′: the effect of a very short request for all;
   - B vs C.
3. **Ratio of medians.** For each comparison it divides the median over the 5 blocks of one treatment by that of the other. This is done for the **primary metric** and for the **guard metrics**:

   | Benchmark | Primary metric | Guard metric |
   |---------|--------------------------|-----------------------|
   | schbench | request latency p99 | requests per second |
   | aquarium | frame time p99 | average fps |
   | periodic | wake-up lateness p99 | share of missed periods |
   | compile | wall-clock time | none |

   The ratio is used, not the difference, so that cells with different scales can be read the same way: 0.83 means 17 % lower.
4. **Confidence interval.** A bootstrap gives the 95 % interval of the ratio. The 5 values of each treatment are resampled with replacement 10,000 times (seed 1), and the ratio of medians is computed each time.
5. **Verdict for the cell:**
   - if any guard metric is more than 5 % worse, the result is **hurts**, whatever the primary metric did;
   - otherwise, if the interval contains 1, the result is **no change**: the difference could be noise;
   - otherwise, if the primary metric is better, the result is **helps**, and if it is worse, **hurts**.
6. **Output.** One table per comparison, and `analysis.json`.

**Overall verdict.** B is called better than the default only if it **helps in at least half of the cells and hurts in none**. In experiment 01, B helped in 3 cells and hurt in 2, so this condition was not met.

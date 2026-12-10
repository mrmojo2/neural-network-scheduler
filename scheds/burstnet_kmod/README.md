# burstnet_kmod: BurstNet inside the kernel, on Linux's own EEVDF

A kernel module. Linux's EEVDF keeps doing all the scheduling; the module
only sets each task's EEVDF **request** (`se.slice`, the same field
`sched_setattr(sched_runtime)` sets) from BurstNet's prediction of the task's
next burst. There is no userspace agent and no BPF tracer: the history
bookkeeping and the network run in the scheduler's own tracepoints, in integer
arithmetic.

| File | What it is |
|---|---|
| `burstnet.c` | the module: per-task burst history (same definitions as procwatch / features.py), BurstNet at every wakeup, writes the request |
| `burstnet_nn.h` | the fixed-point network (shared with the test) |
| `burstnet_model.h` | the weights, generated per model by `make MODEL=<run>` into `build/<run>/` (no model is included) |
| `burstnet.sh` | `load` / `unload` / `stats` / `log` (fills in the `runqueues` address from `/proc/kallsyms`) |
| `test_nn.c`, `test_nn.py` | checks that the C arithmetic equals the Python mirror exactly |

## How it works

* **Tracepoints:** `sched_waking` (who woke whom; predict), `sched_wakeup`
  (a burst starts), `sched_wakeup_new` (new task), `sched_switch` (CPU time,
  preemptions, end of a burst), `sched_process_exit` (forget the task).
* **Inputs:** the 24 features of the training data, computed from the task's
  history at the moment it wakes. The run-queue length is read from the
  kernel's `runqueues` (not exported; `burstnet.sh` passes its address and the
  `nr_running` offset from BTF).
* **Fixed point:** inputs and activations Q8, weights Q14, 64-bit sums; the
  input standardisation is folded into the first layer. `test_nn.py` checks
  that the C arithmetic equals the Python mirror exactly; run it for every new
  model (`--model`), and compare integer vs float error with
  `export_kernel_model.py --check`.
* **Writing the request safely:** at `sched_waking` if the task is fully off
  the run queue (the waker holds `p->pi_lock`, so nothing can enqueue it);
  otherwise (EEVDF's delayed dequeue keeps some blocked tasks queued) when the
  task is next switched in, under the run-queue lock, as the running entity
  that is not in the rbtree. Kernel threads and RT/DL/sched_ext tasks are never
  touched.
* **Unload:** every task the module changed gets the default request back
  (`sched_setattr_nocheck` with `sched_runtime = 0`, policy and nice kept).
* **Request range:** 250 µs to 12 ms (`min_us`, `max_us`); the kernel's default
  is 2.8 ms for every task.

## Use

```
sudo pacman -S linux-headers          # once
make MODEL=<run>                      # a model trained in ml/neural_net/models/<run>
sudo BURSTNET_MODEL=<run> ./burstnet.sh load   # or add dry_run=1 (predict, change nothing)
./burstnet.sh stats
sudo ./burstnet.sh unload
```


# ProcWatch

An eBPF-based recorder of raw Linux scheduler events, used to build the
training data for the learned time-slice scheduler.

ProcWatch attaches to the scheduler's BTF tracepoints and logs every context
switch, wakeup and thread exit to CSV. It records **raw events only**. Every
derived quantity (run durations, CPU bursts, sleep and runqueue-wait times,
per-task history features) is computed offline in `ml/`, so new features can
be tried without collecting the data again.

Built with **libbpf**, **CO-RE**, **BTF tracepoints (`tp_btf`)**, a **BPF ring
buffer** and the **libbpf skeleton API**.

---

## Building and running

Requirements: clang, bpftool, libbpf, and a kernel with BTF
(`/sys/kernel/btf/vmlinux`).

```bash
make
sudo ./bin/procwatch -l "idle desktop baseline" -d 60      # 60 s capture
sudo ./bin/procwatch -o trace_kbuild -l "make -j8 kernel"   # until Ctrl+C
python check_trace.py trace_kbuild                          # validate it
sudo ./capture_workloads.sh -d 60     # one labelled capture per standard workload -> traces/
```

| Option | Meaning |
|---|---|
| `-o DIR` | output directory (default `trace`) |
| `-l LABEL` | workload label written to `meta.txt` |
| `-d SECONDS` | stop automatically after this long |
| `-b MB` | ring buffer size in MiB, a power of two (default 64) |

When run through `sudo`, the output files are handed back to the invoking user.

`vmlinux.h` is only generated when it is missing. Delete it and run `make` to
regenerate it after a kernel upgrade.

---

## Collecting the dataset

`collect.py` records the dataset of `experiments/00-dataset.md`: six workload
families, a stress-ng background at three load levels, five shuffled blocks.

```bash
./collect_prep.sh                          # once, as your user: work/ (binutils tree, video, fio file)
sudo python3 collect.py --pilot            # each family alone
sudo python3 collect.py --block 1          # ... to --block 5
sudo python3 collect.py --desktop 300      # you use the desktop (test only)
```

Each capture is checked against the machine profile and waits for the
temperature gate (`tools/machine.py`), and goes to `runs/dataset-v1/<id>/`:
`config.json` (everything about it, the PID of every process started, and
accepted / rejected with the reasons), `system.json`, `logs/`, and
`procwatch/` (the CSVs, compressed with zstd: not in git). Running a block
again skips its accepted captures and re-captures rejected ones.

### Parity check (before collecting)

```bash
sudo python3 parity_check.py         # ~1 min: build, record 30 s, compare
```

Loads `scheds/burstnet_kmod` (untrained model, `dry_run=1`) and records its
per-prediction inputs (tracepoint `burstnet:burstnet_predict`) together with
procwatch while a mixed workload runs, then checks that `features.py` derives
the same 21 inputs at the same wakeups, for every task created during the
capture. Writes `runs/parity-<time>/parity.json`; PASS or FAIL, with examples
of any mismatch.

## Output

```
trace/
├── switch.csv   every context switch
├── waking.csv   who woke whom
├── wakeup.csv   when a task became runnable, and on which CPU
├── exit.csv     thread exits
└── meta.txt     label, kernel, CPU count, clock offsets, event and drop counts
```

All timestamps (`ts_ns`) are `CLOCK_MONOTONIC` nanoseconds
(`bpf_ktime_get_ns()`). `meta.txt` holds `monotonic_start_ns` and
`realtime_start_ns` for converting them to wall-clock time. Task names (`comm`)
are quoted CSV fields, because thread names can contain commas.

### switch.csv (`sched_switch`)

| Column | Meaning |
|---|---|
| `ts_ns`, `cpu` | when and where the switch happened |
| `prev_pid`, `prev_tgid`, `prev_comm`, `prev_prio`, `prev_policy` | task leaving the CPU |
| `prev_state` | raw `task->__state` bitmask (see below) |
| `preempt` | `1` = preempted inside the kernel (see below) |
| `prev_sum_exec_ns` | the kernel's cumulative CPU time for `prev`, used for cross-checking |
| `next_pid`, `next_tgid`, `next_comm`, `next_prio`, `next_policy` | task entering the CPU |
| `nr_running` | runnable tasks on this CPU's runqueue at the switch |

`prev_state` is the kernel's raw state, not the cleaned-up letter that
`perf sched` or `/proc` show. Useful bits: `0x1` interruptible sleep, `0x2`
uninterruptible (usually I/O), `0x80` TASK_DEAD (the thread's final switch),
`0x400` NOLOAD (`0x402` = TASK_IDLE, an idle kernel thread waiting),
`0x2000` FREEZABLE. **A task blocked only if `preempt == 0 && prev_state != 0`.**
A preempted task can have a sleep state set while it is still runnable, because
it was preempted while getting ready to sleep.

`pid` 0 is the idle task (`swapper/N`). It is kept because it marks idle
periods in each CPU's timeline.

### waking.csv (`sched_waking`)

`ts_ns, cpu, pid, tgid, comm, waker_pid, waker_tgid, waker_comm, task_cpu, nr_running, static_prio, policy, kthread`

Fires in the waker's context, so `waker_*` identifies who woke the task. When
the wakeup comes from an interrupt, `waker_*` is whichever task the interrupt
happened to hit.

This is where `scheds/burstnet_kmod` predicts, and the wakee's fields are read
the way the module reads them: `task_cpu` is the CPU the task last ran on (no
CPU has been chosen yet), `nr_running` that CPU's `rq->nr_running` at this
moment, `static_prio` the nice level (not boosted), `kthread` = `PF_KTHREAD`
(the module skips kernel threads).

### wakeup.csv (`sched_wakeup` / `sched_wakeup_new`)

`ts_ns, cpu, pid, tgid, comm, prio, policy, target_cpu, is_new, nr_running, static_prio, kthread`

The moment the task is placed on a runqueue (`target_cpu`). `is_new = 1` marks
the first wakeup of a newly forked task (which has no `sched_waking`: the module
predicts for it here, so `nr_running` is `target_cpu`'s, after the enqueue).

### exit.csv (`sched_process_exit`)

`ts_ns, cpu, pid, tgid, comm, sum_exec_ns`

---

## Deriving quantities offline

These are reconstructed from the CSVs, not measured by ProcWatch:

- **Run duration:** sort `switch.csv` by `(cpu, ts_ns)`. A task's run lasts
  from the switch that brought it in (`next_pid`) to the next switch on the
  same CPU (where it is `prev_pid`). `check_trace.py` checks this against
  `prev_sum_exec_ns`.
- **Voluntary vs preempted:** the task blocked if `preempt == 0` and
  `prev_state != 0`. Otherwise it was switched out while still runnable
  (preempted or yielded). Don't use `preempt` alone: it is only set for
  preemption inside the kernel. The common case, a slice running out and the
  task being switched on its way back to user space, shows `preempt=0`,
  `prev_state=0`.
- **CPU burst** (the planned prediction target): the total run time from a
  wakeup until the next voluntary block, summed across any preemptions in
  between.
- **Runqueue wait (scheduling latency):** from the `wakeup.csv` timestamp to the
  next switch where the task is `next_pid`.
- **Sleep time:** from a voluntary switch-out to the next `waking` of that task.
- **Process name:** `comm` of the thread whose `pid == tgid`. Thread names
  often contain IDs (`MediaPD~r #1412`) and should not be used as categories.

ProcWatch's own switches are recorded, because dropping them would leave gaps
in the per-CPU timeline. Filter them out with `procwatch_tgid` from `meta.txt`.
Its own wakeups and exits are not recorded.

---

## Validation

`check_trace.py` reports:

- events dropped in the kernel because the ring buffer was full (should be 0)
- gaps in each CPU's switch timeline (should be about 0)
- agreement between the reconstructed run durations and the kernel's
  `sum_exec_runtime`. Each run differs by a few µs, because the kernel starts
  and stops charging CPU time slightly away from where the tracepoint fires.
  Totals should agree to within about 1%.
- trace composition: idle time, ProcWatch's own share, voluntary vs preempted

Run it on every capture before using the data.

---

## Design

```
 tp_btf/sched_switch ─┐
 tp_btf/sched_waking ─┤
 tp_btf/sched_wakeup ─┼─► BPF ring buffer (64 MiB) ─► main thread: poll + consume
 tp_btf/sched_wakeup_new ┤                               │ (4 MiB stdio buffers)
 tp_btf/sched_process_exit ┘                             ▼
                                                  trace/*.csv
```

Design decisions, and the bugs in the earlier version that they fix:

- **No per-task state in BPF.** The old version kept a `pid -> start time` hash
  map, which had two problems:
  - Every CPU's idle task has pid 0, so the CPUs overwrote each other's start
    times. This produced negative durations that wrapped around to
    1.8×10¹⁹ ns.
  - When the 4096-entry map filled up, new entries were silently discarded.

  Durations are now reconstructed exactly from the per-CPU timeline.
- **Batched wakeups.** BPF wakes userspace only once at least 1 MiB is pending.
  Otherwise userspace drains the buffer every 100 ms. Before, userspace was woken
  for every event and also signalled a writer thread for every event, so
  ProcWatch itself made up about 49% of all recorded switches.
- **No writer thread.** The ring buffer callback writes straight into large
  stdio buffers, and the ring buffer itself absorbs slow disk writes.
- **Drops are counted in the kernel.** A per-CPU counter records failed ring
  buffer reservations. The old version only counted drops in its userspace
  queue.
- **`tp_btf` instead of classic tracepoints.** These give typed `task_struct`
  access, needed for `tgid`, `policy`, `sum_exec_runtime` and `nr_running`.

### Known limitations

- `nr_running` reads the per-CPU `runqueues` symbol. If the kernel's BTF lacks
  it, the column is 0 and `meta.txt` reports `nr_running_available=0`. Under a
  sched_ext scheduler, tasks waiting in custom dispatch queues may not be
  counted.
- Tracing every switch has a cost. Report captures as "with tracing enabled",
  and don't run ProcWatch during scheduler benchmarks.
- A pid can be reused after an exit. Use `exit.csv` to split such pids into
  separate tasks.

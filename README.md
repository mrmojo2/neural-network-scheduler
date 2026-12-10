# ml-sched-v2

ML for Linux CPU scheduling, restarted from a clean slate. The tools are
carried over from `ml-linux-scheduler` (tag `report-v1`, which keeps every
earlier result for the report). No results, datasets or trained models are
carried over: everything here is produced in this repository.

## Layout

| Folder | What it holds |
|---|---|
| `procwatch/` | BPF tracer: every context switch, wakeup and exit, as CSV (`make`; root to run) |
| `benchmark/` | `benchmark.py`: the workload battery (schbench, stress-ng, hackbench, perf); `aquarium/`: the WebGL frame-rate benchmark |
| `ml/neural_net/` | dataset building (`features.py`) and training (`train.py`) for the burst predictor |
| `scheds/burstnet_kmod/` | kernel module: runs a trained model inside the kernel and sets each task's EEVDF request |
| `scheds/include`, `scheds/vmlinux` | sched_ext headers, for a BPF scheduler if one is needed |
| `tools/` | `sched_request.py` (set a thread's EEVDF request), `capture.py` + `aq_server.py` (trace and aquarium frames on one clock), `machine.py` (fix, check and record the machine state) |
| `experiments/` | one plan per experiment, written **before** it runs |
| `runs/` | one folder per run: settings, machine state, results |

## Setup

```
python -m venv ml/.venv && ml/.venv/bin/pip install -r requirements.txt
make -C procwatch
benchmark/aquarium/fetch.sh            # once, for the aquarium
```

## Machine state

Every run happens in one fixed machine state, `tools/machine_profile.json`:
kernel 7.3.5-arch1-1 (pinned: `IgnorePkg = linux linux-headers` in
`/etc/pacman.conf`), `performance` governor and EPP, **turbo off** (the
i5-8250U otherwise drifts with temperature), SMT on, AC power, idle desktop.
After each boot:

```
sudo python3 tools/machine.py set
python3 tools/machine.py check
```

Every runner refuses to start if the machine does not match (`--force` runs
anyway and records it), waits until the CPU package has cooled to the
temperature gate, and records the start and end state in `system.json`.

## How experiments are run

Results from the first repository were hard to interpret because too many
things changed between runs. The rules here:

1. **Plan first.** Copy `experiments/TEMPLATE.md` to
   `experiments/NN-short-name.md`. Fill in the question, the metric, the one
   factor that varies, and everything that is held fixed, before any code.
2. **One factor at a time.** Two runs are compared only if their settings
   differ in exactly the factor under test.
3. **Every run is self-describing.** `runs/<id>/` holds:
   - `config.json`: every setting of the run (workload, load, features,
     model, request, number of repetitions...);
   - `system.json`: kernel build, CPU, governor, turbo, power, git commit,
     and temperatures and throttling at the start and end (`tools/machine.py`);
   - the raw outputs and the computed results.
   A run whose `system.json` shows `git_dirty: true` is not used for a result.
4. **Commit after every run.** A rerun never overwrites a committed run: it
   gets a new id.
5. **Baseline in the same sitting.** The default scheduler (EEVDF) is measured
   in the same sitting as the change, interleaved, not taken from an older run.

Raw traces (`capture/*.csv`, `procwatch/traces/`) are large and are not
committed; their summaries are.

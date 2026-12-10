"""Definitions shared by features.py, train.py and the helper scripts.

A prediction is made at every ENQUEUE, the points where a sched_ext scheduler
assigns a time slice:
  * wakeup:  the task was blocked and has just become runnable
  * requeue: the task was switched out while still runnable (preempted / slice
             expired) and is put back on the queue
The target is the task's REMAINING burst: how much longer it will run before
it next blocks voluntarily, capped at CAP_NS (anything longer just means
"CPU-bound"). Every feature uses only information available at the enqueue.

Features are designed to be cheap to maintain per task inside a BPF scheduler:
EWMAs use alpha = 1/2 or 1/8 (a bit shift), and log2 can be approximated with
an integer find-last-set. Any change here must be mirrored in the scheduler.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

# --- kernel constants -------------------------------------------------------

# Raw task->__state bits (include/linux/sched.h)
TASK_UNINTERRUPTIBLE = 0x0002
TASK_DEAD = 0x0080
TASK_NOLOAD = 0x0400

# Scheduling policies handled by EEVDF / sched_ext. RT and deadline tasks are
# scheduled by other classes and are excluded from the dataset.
SCHED_NORMAL, SCHED_BATCH, SCHED_IDLE = 0, 3, 5
FAIR_POLICIES = (SCHED_NORMAL, SCHED_BATCH, SCHED_IDLE)

# kernel/sched/core.c: sched_prio_to_weight, nice -20 .. 19 (nice 0 = 1024)
SCHED_PRIO_TO_WEIGHT = [
    88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916,
    9548, 7620, 6100, 4904, 3906, 3121, 2501, 1991, 1586, 1277,
    1024, 820, 655, 526, 423, 335, 272, 215, 172, 137,
    110, 87, 70, 56, 45, 36, 29, 23, 18, 15,
]
MAX_RT_PRIO = 100


def prio_to_weight(prio: int) -> int:
    """Kernel load weight for a fair-class prio (100..139); 1024 otherwise."""
    idx = prio - MAX_RT_PRIO
    if 0 <= idx < len(SCHED_PRIO_TO_WEIGHT):
        return SCHED_PRIO_TO_WEIGHT[idx]
    return 1024


# --- dataset schema ----------------------------------------------------------

# Model inputs, in order. Missing history is encoded as 0 together with a
# has_* flag, so the network can tell "no data" apart from a small value.
FEATURES: list[str] = [
    # this enqueue
    "is_requeue",        # 0 = wakeup, 1 = put back after being preempted
    "log2_elapsed",      # log2(1 + ns already run in the current burst)
    "log2_n_requeue",    # log2(1 + times preempted in the current burst)
    "log2_nr_running",   # log2(1 + runnable tasks on the CPU it is queued on)
    # the wakeup that started the current burst
    "log2_sleep",        # log2(1 + ns slept before this wakeup)
    "has_sleep",
    "is_new",            # first wakeup of a newly forked task
    "has_waker",
    "waker_same_tgid",   # woken by a thread of the same process
    "waker_idle",        # woken while the CPU was idle, i.e. from an interrupt
    # static task properties
    "log2_weight",       # log2(load weight): nice level
    "is_batch",
    "is_idle_policy",
    # history of this task's previous bursts
    "has_hist",
    "log2_hist_n",       # log2(1 + bursts seen so far)
    "log2_prev1",        # log2(1 + previous burst ns)
    "log2_prev2",
    "log2_prev3",
    "log2_ewma_fast",    # log2(1 + EWMA burst, alpha 1/2)
    "log2_ewma_slow",    # log2(1 + EWMA burst, alpha 1/8)
    "log2_ewma_absdev",  # log2(1 + EWMA |burst - slow EWMA|, alpha 1/8): variability
    "ewma_preempted",    # EWMA of "burst was preempted at least once", alpha 1/8
    "log2_ewma_sleep",   # log2(1 + EWMA sleep ns, alpha 1/8)
    "prev_block_io",     # previous burst ended in uninterruptible (I/O) sleep
]

TARGET = "log2_remaining"  # log2(min(remaining burst ns, CAP_NS))

# Remaining bursts are capped here. CPU-bound tasks may never block, so their
# true remaining time is unbounded or unknown (cut off by the capture end).
CAP_NS = 100_000_000       # 100 ms


# --- model --------------------------------------------------------------------

class BurstNet(nn.Module):
    """Small MLP: standardized features -> log2(remaining burst ns).

    Kept small so it can later be ported to fixed-point arithmetic in BPF.
    Input standardization is part of the module, so a saved model takes raw
    feature values.
    """

    def __init__(self, n_in: int, hidden: list[int], mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_in) if mean is None
                             else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(n_in) if std is None
                             else torch.as_tensor(std, dtype=torch.float32))
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std).squeeze(-1)


def save_model(model: BurstNet, out_dir: Path, meta: dict) -> None:
    """Write state_dict.pt, model.ts (TorchScript), weights.json and meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    torch.save(model.state_dict(), out_dir / "state_dict.pt")
    torch.jit.script(model).save(str(out_dir / "model.ts"))
    # Plain-JSON weights for porting the network outside PyTorch (e.g. BPF).
    weights = {k: v.tolist() for k, v in model.state_dict().items()}
    (out_dir / "weights.json").write_text(json.dumps(weights))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load_model(model_dir: Path, device: str = "cpu") -> tuple[BurstNet, dict]:
    meta = json.loads((Path(model_dir) / "meta.json").read_text())
    model = BurstNet(len(meta["features"]), meta["hidden"])
    state = torch.load(Path(model_dir) / "state_dict.pt", map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval(), meta

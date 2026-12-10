"""Definitions shared by features.py, train.py and the helper scripts.

A prediction is made at every WAKEUP of a task, where scheds/burstnet_kmod
predicts and sets the task's EEVDF request (experiments/00-dataset.md): at
sched_waking, or at sched_wakeup_new for a new task. The target is the CPU
burst starting there: the task's CPU time until it next blocks voluntarily,
summed over preemptions. Only its value in [REQ_MIN_NS, REQ_MAX_NS] can change
the request, so the target is clamped to that range.

Every input is computed exactly as the module computes it at that moment
(burstnet.c, features()); any change here must be mirrored there.
"""
from __future__ import annotations

import io
import json
import subprocess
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

# Model inputs, in order, as the module computes them at a wakeup. Missing
# history is 0 together with a has_* flag, so the network can tell "no data"
# apart from a small value.
FEATURES: list[str] = [
    "log2_nr_running",   # log2(1 + rq->nr_running of task_cpu(p) at sched_waking)
    # this wakeup
    "log2_sleep",        # log2(1 + ns since the task last switched out)
    "has_sleep",
    "is_new",            # first wakeup of a newly forked task
    "has_waker",
    "waker_same_tgid",   # woken by a thread of the same process (new task: by its parent's)
    "waker_idle",        # woken while the CPU was idle, i.e. from an interrupt
    # static task properties
    "log2_weight",       # log2(load weight of static_prio): nice level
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
    "log2_ewma_sleep",   # log2(1 + EWMA of earlier sleeps, alpha 1/8)
    "prev_block_io",     # previous burst ended in uninterruptible (I/O) sleep
]

TARGET = "log2_burst"  # log2(burst ns clamped to [REQ_MIN_NS, REQ_MAX_NS])

# The module's request range (burstnet.c min_us, max_us). A burst outside it
# gets the same request as the nearest bound, so the target is clamped to it.
REQ_MIN_NS = 250_000        # 0.25 ms
REQ_MAX_NS = 12_000_000     # 12 ms
# Bursts cut off by the end of a capture are kept only if at least this much
# CPU time was observed: then the clamped target is exact.
CAP_NS = REQ_MAX_NS
# The kernel's default request on this machine: 0.7 ms * (1 + log2(8 CPUs)).
DEFAULT_REQUEST_NS = 2_800_000


# --- files --------------------------------------------------------------------
# Datasets are CSVs compressed with zstd (the zstd command: no extra Python
# package needed).

def data_files(paths) -> list[Path]:
    """CSV files (plain or .csv.zst) given as files or directories."""
    out = []
    for p in map(Path, paths):
        out += sorted([*p.glob("*.csv"), *p.glob("*.csv.zst")]) if p.is_dir() else [p]
    return out


def read_csv(path, **kw):
    import pandas as pd
    path = Path(path)
    if path.suffix != ".zst":
        return pd.read_csv(path, **kw)
    with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as z:
        df = pd.read_csv(z.stdout, **kw)
        z.kill()
    return df


def write_csv_zst(df, path) -> None:
    with subprocess.Popen(["zstd", "-q", "-f", "-T0", "-o", str(path)],
                          stdin=subprocess.PIPE) as z:
        with io.TextIOWrapper(z.stdin, encoding="utf-8") as w:
            df.to_csv(w, index=False)
    if z.returncode:
        raise RuntimeError(f"zstd failed writing {path}")


# --- model --------------------------------------------------------------------

class BurstNet(nn.Module):
    """Small MLP: standardized features -> log2(clamped burst ns).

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

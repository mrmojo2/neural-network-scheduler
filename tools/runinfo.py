#!/usr/bin/env python3
"""Record the state of the machine and the code next to a run's results.

    python3 tools/runinfo.py runs/<id>      # writes runs/<id>/system.json

Call it at the start of every run (the runners can import write()). Two runs
can only be compared if their system.json files agree on everything that is
not the factor under test.
"""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect():
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                if l.startswith("model name")), None)
    govs = sorted({_read(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")} - {None})
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "kernel": platform.release(),
        "cpu": cpu,
        "online_cpus": _read("/sys/devices/system/cpu/online"),
        "smt": _read("/sys/devices/system/cpu/smt/control"),
        "governors": govs,
        "epp": sorted({_read(p) for p in Path("/sys/devices/system/cpu").glob(
            "cpu[0-9]*/cpufreq/energy_performance_preference")} - {None}),
        "no_turbo": _read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "base_slice_ns": _read("/sys/kernel/debug/sched/base_slice_ns"),   # root only
        "sched_ext": _read("/sys/kernel/sched_ext/state"),
        "sched_ext_ops": _read("/sys/kernel/sched_ext/root/ops"),
        "loaded_modules": sorted(l.split()[0] for l in open("/proc/modules")
                                 if l.split()[0] in ("burstnet",)),
        "on_ac_power": next((_read(d / "online") for d in Path("/sys/class/power_supply").iterdir()
                             if _read(d / "type") == "Mains"), None),
        "loadavg_at_start": _read("/proc/loadavg"),
        "python": sys.version.split()[0],
    }


def write(run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    info = collect()
    (run_dir / "system.json").write_text(json.dumps(info, indent=1) + "\n")
    if os.environ.get("SUDO_USER"):
        import shutil
        shutil.chown(run_dir / "system.json", os.environ["SUDO_USER"])
    return info


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(write(sys.argv[1]), indent=1))

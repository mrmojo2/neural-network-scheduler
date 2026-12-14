#!/usr/bin/env python3
"""Which request (se.slice) does each task get under A', B and C?

Checks the hypothesis in experiments/01-burstnet-vs-default.md (finding 4):
the stress-ng workers never sleep, so the module predicts for them only at
birth and that request stays; under B it may be longer than C's 0.25 ms,
and the periodic threads wait behind it.

Per treatment: module loaded, `stress-ng --cpu 14` (200 %) and the periodic
workload (dataset setup) started as in experiment 01; every second for
SAMPLE_S seconds, read se.slice of every thread of both from
/proc/PID/task/TID/sched. Then everything is stopped and the module unloaded.

    sudo python3 benchmark/check_requests.py        # about 2 minutes
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp01  # noqa: E402
from exp01 import (K, PARAMS, PERIODIC, ROOT, TREATMENTS, User, kill_session,  # noqa: E402
                   load_module, machine, module_stats, popen, unload_module, write_json)

LEVEL = 200
TREATS = ["Ap", "B", "C"]
SAMPLE_S = 15


def threads(pid):
    """[(comm, se.slice ns)] for every thread of every process in session pid."""
    out = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            st = (d / "stat").read_text()
            if int(st[st.rindex(")") + 2:].split()[3]) != pid:
                continue
            for t in (d / "task").iterdir():
                comm = (t / "comm").read_text().strip()
                for line in (t / "sched").read_text().splitlines():
                    if line.startswith("se.slice"):
                        out.append((comm, int(line.split(":")[1])))
        except (OSError, ValueError):
            continue
    return out


def summarise(samples):
    by = {}
    for comm, ns in samples:
        by.setdefault(comm, []).append(ns / 1e6)
    return {c: {"n": len(v), "min_ms": min(v), "median_ms": statistics.median(v),
                "max_ms": max(v),
                "most_common_ms": [[round(x, 3), n] for x, n in
                                   Counter(round(x, 3) for x in v).most_common(5)]}
            for c, v in sorted(by.items())}


def main():
    user = User()
    out = ROOT / "runs" / f"check-requests-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "logs").mkdir()
    user.chown(out)
    unload_module()
    machine.begin(out)
    result = {"level": LEVEL, "stress_workers": K[LEVEL], "model": exp01.MODEL,
              "sample_s": SAMPLE_S, "treatments": {}}
    for tr in TREATS:
        procs = []
        try:
            load_module(TREATMENTS[tr])
            s0 = module_stats()
            stress = popen(user, ["stress-ng", "--cpu", K[LEVEL], "-q", "--timeout", "120s"])
            procs.append(stress)
            per = popen(user, [PERIODIC, "-t", PARAMS["periodic_threads"],
                               "-u", PARAMS["periodic_util"], "-d", SAMPLE_S + 5, "-s", 1])
            procs.append(per)
            st_s, pe_s = [], []
            for _ in range(SAMPLE_S):
                time.sleep(1)
                st_s += threads(stress.pid)
                pe_s += threads(per.pid)
            s1 = module_stats()
            result["treatments"][tr] = {
                "params": TREATMENTS[tr],
                "stress_ng": summarise(st_s), "periodic": summarise(pe_s),
                "module_delta": {k: (s1[k] - s0[k]) if isinstance(s1[k], int)
                                 else [b - a for a, b in zip(s0[k], s1[k])]
                                 for k in s1}}
            print(f"{tr}: stress-ng {summarise(st_s)}\n    periodic {summarise(pe_s)}", flush=True)
        finally:
            for p in procs:
                kill_session(p)
            unload_module()
        time.sleep(3)
    write_json(out / "result.json", result, user)
    print(f"written {out / 'result.json'}")


if __name__ == "__main__":
    main()

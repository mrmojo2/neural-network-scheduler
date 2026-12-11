#!/usr/bin/env python3
"""Fix, check and record the machine state of every run.

    sudo python3 tools/machine.py set     # put the machine in the profile (not kept across reboots)
    python3 tools/machine.py check        # compare with the profile; exit 1 on any difference
    python3 tools/machine.py show         # print the full current state
    python3 tools/machine.py begin DIR [--force]   # check, wait for the temperature gate,
    python3 tools/machine.py end DIR               #   write DIR/system.json; add the end snapshot

The profile (machine_profile.json, next to this file) is the fixed state every
run must be in: kernel build, CPU, governor, EPP, turbo off, SMT, AC power.
Runners call begin() before the run and end() after it. begin() refuses to start
unless the machine matches the profile; --force runs anyway and the mismatches
are written into system.json ("check": {"forced": true, "failures": [...]}).

system.json holds:
  * the fixed state at the top level (compared between runs by compare.py);
  * "start" and "end": time, temperatures, CPU busy %, load average and
    thermal-throttle counters, which change during a run;
  * "check": the result of the profile check, and whether it was forced;
  * "throttled": whether any CPU throttled during the run (throttle counters grew).
Stdlib only, so it runs under sudo without the venv.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILE = Path(__file__).resolve().parent / "machine_profile.json"
CPU = Path("/sys/devices/system/cpu")


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _write(path, value):
    Path(path).write_text(value)


def _set_of(pattern):
    """The distinct values of one sysfs file across all CPUs, sorted."""
    return sorted({_read(p) for p in CPU.glob(pattern)} - {None})


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _cpuinfo(key):
    with open("/proc/cpuinfo") as f:
        return next((l.split(":", 1)[1].strip() for l in f if l.startswith(key)), None)


def _hwmon(name):
    for h in Path("/sys/class/hwmon").iterdir():
        if _read(h / "name") == name:
            return h
    return None


def package_temp_c():
    """CPU package temperature in °C (coretemp 'Package id 0', else x86_pkg_temp)."""
    h = _hwmon("coretemp")
    if h:
        for label in h.glob("temp*_label"):
            if _read(label).startswith("Package"):
                return int(_read(str(label).replace("_label", "_input"))) / 1000
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        if _read(z / "type") == "x86_pkg_temp":
            return int(_read(z / "temp")) / 1000
    return None


def core_temps_c():
    h = _hwmon("coretemp")
    if not h:
        return None
    return {_read(l): int(_read(str(l).replace("_label", "_input"))) / 1000
            for l in sorted(h.glob("temp*_label")) if _read(l).startswith("Core")}


def throttle_counts():
    """Thermal-throttle events since boot, summed over all CPUs."""
    out = {}
    for kind in ("core", "package"):
        vals = [int(v) for v in _set_list(f"cpu[0-9]*/thermal_throttle/{kind}_throttle_count")]
        out[kind] = sum(vals) if vals else None
    return out


def _set_list(pattern):
    return [v for v in (_read(p) for p in sorted(CPU.glob(pattern))) if v is not None]


def cpu_busy_pct(seconds=2.0):
    """Share of all CPU time that was not idle or iowait, over `seconds`."""
    def snap():
        f = open("/proc/stat").readline().split()[1:]
        v = list(map(int, f))
        return v[3] + v[4], sum(v[:8])
    i0, t0 = snap()
    time.sleep(seconds)
    i1, t1 = snap()
    return round(100 * (1 - (i1 - i0) / max(1, t1 - t0)), 1)


def settled_busy_pct(max_pct, timeout=30.0):
    """cpu_busy_pct, re-measured (2 s at a time) while it is above max_pct, for
    up to `timeout` s: a short spike (writeback after the compile tree is
    restored, the end of the previous capture) is waited out; something that
    keeps running still fails. Returns (busy, waited seconds)."""
    t0 = time.time()
    busy = cpu_busy_pct()
    while busy > max_pct and time.time() - t0 < timeout:
        busy = cpu_busy_pct()
    return busy, round(time.time() - t0, 1)


def collect_fixed():
    """Everything that should be identical between two comparable runs."""
    u = platform.uname()
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "kernel_release": u.release,
        "kernel_build": u.version,
        "kernel_cmdline": _read("/proc/cmdline"),
        "machine": " ".join(filter(None, (_read("/sys/class/dmi/id/sys_vendor"),
                                          _read("/sys/class/dmi/id/product_version"),
                                          _read("/sys/class/dmi/id/product_name")))),
        "bios_version": _read("/sys/class/dmi/id/bios_version"),
        "cpu": _cpuinfo("model name"),
        "microcode": _cpuinfo("microcode"),
        "mem_total": _meminfo(),
        "online_cpus": _read(CPU / "online"),
        "smt": _read(CPU / "smt/control"),
        "scaling_driver": _set_of("cpufreq/policy*/scaling_driver"),
        "intel_pstate": _read(CPU / "intel_pstate/status"),
        "governor": _set_of("cpufreq/policy*/scaling_governor"),
        "epp": _set_of("cpufreq/policy*/energy_performance_preference"),
        "no_turbo": _read(CPU / "intel_pstate/no_turbo"),
        "min_perf_pct": _read(CPU / "intel_pstate/min_perf_pct"),
        "max_perf_pct": _read(CPU / "intel_pstate/max_perf_pct"),
        "hwp_dynamic_boost": _read(CPU / "intel_pstate/hwp_dynamic_boost"),
        "scaling_min_freq_khz": _set_of("cpufreq/policy*/scaling_min_freq"),
        "scaling_max_freq_khz": _set_of("cpufreq/policy*/scaling_max_freq"),
        "on_ac_power": next((_read(d / "online") for d in Path("/sys/class/power_supply").iterdir()
                             if _read(d / "type") == "Mains"), None),
        "base_slice_ns": _read("/sys/kernel/debug/sched/base_slice_ns"),   # root only
        "sched_ext": _read("/sys/kernel/sched_ext/state"),
        "sched_ext_ops": _read("/sys/kernel/sched_ext/root/ops"),
        "loaded_modules": sorted(l.split()[0] for l in open("/proc/modules")
                                 if l.split()[0] in ("burstnet",)),
        "python": sys.version.split()[0],
    }


def _meminfo():
    with open("/proc/meminfo") as f:
        return next((l.split(":", 1)[1].strip() for l in f if l.startswith("MemTotal")), None)


def collect_volatile(busy_seconds=2.0):
    """What changes during a run: time, heat, load, throttling."""
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "temp_package_c": package_temp_c(),
        "temp_cores_c": core_temps_c(),
        "cpu_busy_pct": cpu_busy_pct(busy_seconds) if busy_seconds else None,
        "loadavg": _read("/proc/loadavg"),
        "throttle_count": throttle_counts(),
        "cur_freq_khz": _set_list("cpufreq/policy*/scaling_cur_freq"),
    }


def load_profile():
    return json.loads(PROFILE.read_text())


def check(profile=None, fixed=None, busy=None):
    """List of human-readable mismatches between the machine and the profile."""
    p = profile or load_profile()
    s = fixed or collect_fixed()
    fails = []

    def want(key, expected, actual):
        if actual != expected:
            fails.append(f"{key}: want {expected!r}, have {actual!r}")

    want("kernel_release", p["kernel_release"], s["kernel_release"])
    want("kernel_build", p["kernel_build"], s["kernel_build"])
    want("cpu", p["cpu"], s["cpu"])
    want("governor", [p["governor"]], s["governor"])
    want("epp", [p["epp"]], s["epp"])
    want("no_turbo", p["no_turbo"], s["no_turbo"])
    want("smt", p["smt"], s["smt"])
    want("on_ac_power", "1", s["on_ac_power"])
    want("sched_ext", p["sched_ext"], s["sched_ext"])
    if s["git_dirty"]:
        fails.append("git_dirty: uncommitted changes to tracked files")
    if busy is None:
        busy = cpu_busy_pct()
    if busy > p["max_busy_pct"]:
        fails.append(f"cpu_busy_pct: {busy} % > {p['max_busy_pct']} % (something else is running)")
    return fails


def temperature_gate(profile=None, quiet=False):
    """Wait until the package temperature is at or below the gate.
    Returns (waited seconds, temperature) or raises SystemExit on timeout."""
    p = profile or load_profile()
    gate, timeout = p["temp_gate_c"], p["temp_gate_timeout_s"]
    t0 = time.time()
    t = package_temp_c()
    announced = False
    while t is not None and t > gate:
        if time.time() - t0 > timeout:
            sys.exit(f"temperature gate: still {t} °C > {gate} °C after {timeout} s")
        if not quiet and not announced:
            print(f"temperature gate: {t} °C > {gate} °C, waiting to cool...", flush=True)
            announced = True
        time.sleep(2)
        t = package_temp_c()
    waited = round(time.time() - t0, 1)
    if announced and not quiet:
        print(f"temperature gate: {t} °C after {waited} s", flush=True)
    return waited, t


def _chown(path):
    if os.environ.get("SUDO_USER"):
        shutil.chown(path, os.environ["SUDO_USER"])


def begin(run_dir, force=False):
    """Check the profile (exit unless force), pass the temperature gate, and
    write run_dir/system.json. Call before a run."""
    run_dir = Path(run_dir)
    profile = load_profile()
    fixed = collect_fixed()
    busy, busy_waited = settled_busy_pct(profile["max_busy_pct"])
    fails = check(profile, fixed, busy)
    if fails:
        print("machine state does not match tools/machine_profile.json:", file=sys.stderr)
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        if not force:
            sys.exit("refusing to run (fix it with: sudo python3 tools/machine.py set; or pass --force)")
        print("--force: running anyway; recorded in system.json", file=sys.stderr)
    waited, _ = temperature_gate(profile)
    info = {**fixed,
            "profile": profile,
            "check": {"forced": bool(fails) and force, "failures": fails},
            "temp_gate_waited_s": waited, "busy_waited_s": busy_waited,
            "start": collect_volatile(busy_seconds=0) | {"cpu_busy_pct": busy}}
    run_dir.mkdir(parents=True, exist_ok=True)
    _chown(run_dir)
    (run_dir / "system.json").write_text(json.dumps(info, indent=1) + "\n")
    _chown(run_dir / "system.json")
    return info


def end(run_dir):
    """Add the end snapshot to run_dir/system.json. Call after a run."""
    path = Path(run_dir) / "system.json"
    info = json.loads(path.read_text())
    info["end"] = collect_volatile(busy_seconds=0)
    s, e = info["start"]["throttle_count"], info["end"]["throttle_count"]
    info["throttled"] = any(e[k] is not None and s[k] is not None and e[k] > s[k] for k in e)
    changed = [k for k, v in collect_fixed().items() if k != "git_dirty" and info.get(k) != v]
    info["changed_during_run"] = changed
    path.write_text(json.dumps(info, indent=1) + "\n")
    _chown(path)
    if info["throttled"]:
        print(f"WARNING: the CPU throttled during the run ({s} -> {e})", file=sys.stderr)
    if changed:
        print(f"WARNING: machine state changed during the run: {', '.join(changed)}", file=sys.stderr)
    return info


def apply_profile():
    """Put the machine in the profile. Root only; lost at reboot."""
    if os.geteuid() != 0:
        sys.exit("run with sudo")
    p = load_profile()
    _write(CPU / "smt/control", p["smt"])
    _write(CPU / "intel_pstate/no_turbo", p["no_turbo"])
    for pol in sorted(CPU.glob("cpufreq/policy*")):
        _write(pol / "scaling_governor", p["governor"])
        # Under 'performance' intel_pstate forces EPP to 'performance' and
        # refuses writes: only write when it differs.
        if _read(pol / "energy_performance_preference") != p["epp"]:
            _write(pol / "energy_performance_preference", p["epp"])
    fails = check(p, busy=0)
    for f in fails:
        print(f"  - {f}")
    print("machine set to the profile" + (" (other mismatches remain above)" if fails else ""))


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    force = "--force" in argv
    args = [a for a in argv[2:] if a != "--force"]
    if cmd == "set":
        apply_profile()
    elif cmd == "check":
        fails = check()
        for f in fails:
            print(f"  - {f}")
        print("OK: machine matches the profile" if not fails else "MISMATCH")
        return 1 if fails else 0
    elif cmd == "show":
        print(json.dumps(collect_fixed() | collect_volatile(), indent=1))
    elif cmd == "begin" and len(args) == 1:
        print(json.dumps(begin(args[0], force), indent=1))
    elif cmd == "end" and len(args) == 1:
        end(args[0])
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

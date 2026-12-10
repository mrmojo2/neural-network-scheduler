#!/usr/bin/env python3
"""Benchmarking tool for evaluating the *currently active* Linux CPU scheduler.

This tool measures the behaviour of whatever scheduler is already active on the
host. It never loads, unloads, attaches, detaches, or otherwise modifies any
scheduler. It simply runs a fixed battery of workloads, parses the resulting
performance counters / latency summaries, and writes both machine-readable CSV
files and a human-readable summary.

Design goals
------------
* Correctness and robustness first: every subprocess is checked, and any
  unexpected condition raises a descriptive exception instead of being silently
  ignored.
* Extensibility: benchmarks are described declaratively via the ``Benchmark``
  dataclass. ``main()`` simply iterates over a list of them, so adding a new
  benchmark is a matter of writing a runner + parser and appending one object.
* Reproducibility: ``LC_ALL=C`` is forced for every subprocess so that ``perf``
  output parsing is stable regardless of the host locale.

Invocation
----------
The script is always intended to be launched as::

    sudo python benchmark.py --name <label> [--runs N] [--output DIR]

Because it is already run under ``sudo``, it never invokes ``sudo`` itself.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

#: Default number of repetitions per benchmark.
DEFAULT_RUNS = 5

#: Default root directory for results.
DEFAULT_OUTPUT = str(Path(__file__).resolve().parent.parent / "runs")

#: Seconds to sleep between consecutive runs of the same benchmark. This lets
#: caches settle and the machine quiesce so successive runs are more comparable.
INTER_RUN_SLEEP_SECONDS = 2.0

#: Hardware/software events collected via ``perf stat`` (hyphenated as perf
#: expects them on the command line).
PERF_EVENTS: list[str] = [
    "context-switches",
    "cpu-migrations",
    "cache-misses",
    "cache-references",
]

#: CSV/metric field names derived from ``PERF_EVENTS`` (hyphens -> underscores).
PERF_METRICS: list[str] = [event.replace("-", "_") for event in PERF_EVENTS]

#: Throughput of the stress-ng runs: total bogo operations per second of wall
#: time (from ``--metrics-brief``). Counters alone cannot show whether a
#: scheduler gained latency by starving CPU-bound work; this can.
STRESS_METRICS: list[str] = PERF_METRICS + ["bogo_ops_per_s"]

#: Metric field names produced by the schbench parser, in a stable order.
SCHBENCH_METRICS: list[str] = [
    "wakeup_p50",
    "wakeup_p90",
    "wakeup_p99",
    "wakeup_p999",
    "request_p50",
    "request_p90",
    "request_p99",
    "request_p999",
    "average_rps",
]

#: Executables the tool depends on. Presence is verified up front.
REQUIRED_EXECUTABLES: tuple[str, ...] = ("perf", "stress-ng", "schbench")

#: Human-friendly labels for metrics, used when rendering the summary. Any
#: metric missing here falls back to a title-cased version of its field name.
DISPLAY_NAMES: dict[str, str] = {
    "context_switches": "Context switches",
    "cpu_migrations": "CPU migrations",
    "cache_misses": "Cache misses",
    "cache_references": "Cache references",
    "wakeup_p50": "Wakeup latency p50 (usec)",
    "wakeup_p90": "Wakeup latency p90 (usec)",
    "wakeup_p99": "Wakeup latency p99 (usec)",
    "wakeup_p999": "Wakeup latency p99.9 (usec)",
    "request_p50": "Request latency p50 (usec)",
    "request_p90": "Request latency p90 (usec)",
    "request_p99": "Request latency p99 (usec)",
    "request_p999": "Request latency p99.9 (usec)",
    "average_rps": "Average RPS",
    "bogo_ops_per_s": "Throughput (stress-ng bogo ops/s)",
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BenchmarkError(Exception):
    """Base class for all errors raised by this tool."""


class DependencyError(BenchmarkError):
    """A required external executable is missing."""


class BenchmarkExecutionError(BenchmarkError):
    """A subprocess exited with a non-zero return code."""

    def __init__(
        self,
        cmd: list[str],
        returncode: int,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.cmd = cmd
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        # Keep the diagnostic tail short so the message stays readable while
        # still surfacing the most useful context for debugging.
        detail = (stderr or stdout or "").strip()
        tail = detail[-800:] if detail else "(no output captured)"
        super().__init__(
            f"Command {cmd!r} exited with return code {returncode}.\n"
            f"--- captured output (tail) ---\n{tail}"
        )


class BenchmarkParseError(BenchmarkError):
    """Expected data could not be extracted from command output."""


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------


class ProcessRegistry:
    """Tracks long-running background processes for reliable cleanup.

    The mixed workload launches ``stress-ng`` in the background while the
    measured ``schbench`` process runs in the foreground. If the user aborts
    with Ctrl-C (or an exception propagates) we must make sure no orphaned
    ``stress-ng`` keeps hammering the machine. Every background process is
    registered here so it can be terminated deterministically.
    """

    def __init__(self) -> None:
        self._processes: list[subprocess.Popen[bytes]] = []

    def register(self, process: subprocess.Popen[bytes]) -> None:
        self._processes.append(process)

    def unregister(self, process: subprocess.Popen[bytes]) -> None:
        if process in self._processes:
            self._processes.remove(process)

    def terminate_all(self) -> None:
        """Terminate (then, if necessary, kill) every tracked process."""
        for process in list(self._processes):
            _terminate_process(process)
            self.unregister(process)


def _terminate_process(process: subprocess.Popen[bytes]) -> int | None:
    """Best-effort graceful termination followed by a hard kill.

    Returns the process return code, or ``None`` if it could not be reaped.
    Never raises: this runs on cleanup paths where raising would mask the
    original error.
    """
    if process.poll() is not None:
        return process.returncode

    try:
        process.terminate()  # SIGTERM: give the process a chance to clean up.
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()  # SIGKILL: last resort.
            return process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------


def build_env() -> dict[str, str]:
    """Return an environment with ``LC_ALL=C`` forced for stable parsing."""
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    return env


def run_checked(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` to completion, capturing text output, and verify success.

    Never uses a shell. Raises :class:`BenchmarkExecutionError` if the command
    exits non-zero so failures can never be silently ignored.
    """
    completed = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=build_env(),
        check=False,  # We inspect returncode ourselves to attach context.
    )
    if completed.returncode != 0:
        raise BenchmarkExecutionError(
            cmd, completed.returncode, completed.stdout, completed.stderr
        )
    return completed


# ---------------------------------------------------------------------------
# Workload runners
# ---------------------------------------------------------------------------
#
# Each runner takes the shared ProcessRegistry (for background-process cleanup)
# and returns the raw text that its paired parser will consume. Runners that do
# not spawn background processes accept the registry for signature uniformity
# but simply do not use it.


def run_cpu(registry: ProcessRegistry) -> str:
    """CPU oversubscription: 16 CPU workers at 60% load for 30s under perf."""
    cmd = [
        "perf", "stat", "-e", ",".join(PERF_EVENTS),
        "stress-ng", "--cpu", "16", "--cpu-load", "60", "--timeout", "30s",
        "--metrics-brief",
    ]
    # perf writes its counter summary to stderr; stress-ng writes its
    # --metrics-brief table to stdout when that is not a terminal.
    done = run_checked(cmd)
    return done.stderr + "\n" + done.stdout


def run_matrix(registry: ProcessRegistry) -> str:
    """Matrix workload: 8 matrix workers for 30s under perf."""
    cmd = [
        "perf", "stat", "-e", ",".join(PERF_EVENTS),
        "stress-ng", "--matrix", "8", "--timeout", "30s",
        "--metrics-brief",
    ]
    done = run_checked(cmd)
    return done.stderr + "\n" + done.stdout


def run_schbench(registry: ProcessRegistry) -> str:
    """schbench: 2 message threads, 8 worker threads, 30s runtime."""
    cmd = ["schbench", "-m", "2", "-t", "8", "-r", "30"]
    completed = run_checked(cmd)
    # schbench versions differ in whether they print to stdout or stderr;
    # combine both so the parser sees the full summary regardless.
    return completed.stdout + "\n" + completed.stderr


def run_mixed(registry: ProcessRegistry) -> str:
    """Mixed workload: background stress-ng while measuring schbench.

    ``stress-ng`` is started with :func:`subprocess.Popen` and its output is
    fully suppressed so it cannot interleave with ``schbench``'s summary. Only
    ``schbench`` output is captured and returned. After ``schbench`` exits we
    always wait for ``stress-ng`` to finish (terminating it if it overruns).
    """
    stress_cmd = [
        "stress-ng", "--cpu", "4", "--cpu-load", "90",
        "--io", "4", "--timeout", "30s",
    ]
    schbench_cmd = ["schbench", "-m", "1", "-t", "4", "-r", "30"]
    env = build_env()

    # Launch the background load. Suppress its stdout/stderr entirely.
    stress_proc: subprocess.Popen[bytes] = subprocess.Popen(
        stress_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    registry.register(stress_proc)

    schbench_stdout = ""
    schbench_stderr = ""
    schbench_returncode: int | None = None
    try:
        # Run and measure schbench in the foreground.
        completed = subprocess.run(
            schbench_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            check=False,
        )
        schbench_stdout = completed.stdout
        schbench_stderr = completed.stderr
        schbench_returncode = completed.returncode
    finally:
        # Regardless of how schbench ended, ensure stress-ng is reaped. Under
        # normal conditions it self-terminates at its 30s timeout; if it
        # overran or schbench raised, terminate it deterministically.
        try:
            stress_returncode: int | None = stress_proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            stress_returncode = _terminate_process(stress_proc)
        registry.unregister(stress_proc)

    # Validate schbench first: it is the measured process.
    if schbench_returncode != 0:
        raise BenchmarkExecutionError(
            schbench_cmd, schbench_returncode or -1,
            schbench_stdout, schbench_stderr,
        )
    # Then validate the background load actually completed successfully.
    if stress_returncode != 0:
        raise BenchmarkExecutionError(
            stress_cmd, stress_returncode if stress_returncode is not None else -1,
            "", "stress-ng did not exit cleanly during the mixed workload.",
        )

    return schbench_stdout + "\n" + schbench_stderr


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


def parse_perf(output: str, events: list[str]) -> dict[str, float]:
    """Parse ``perf stat`` output into a metric dict keyed by underscored name.

    Counter values may contain thousands separators (commas) and are converted
    to integers. If a counter is missing, or perf reports ``<not counted>`` /
    ``<not supported>``, a :class:`BenchmarkParseError` is raised.
    """
    metrics: dict[str, float] = {}
    for event in events:
        key = event.replace("-", "_")
        metrics[key] = _extract_perf_counter(output, event)
    return metrics


_STRESS_METRIC_ROW = re.compile(
    # stress-ng: metrc: [pid] cpu   2842   2.00   2.41   0.00   1420.92   1179.57
    r"^stress-ng: metrc: \[\d+\]\s+(\S+)\s+(\d+)\s+[\d.]+\s+[\d.]+\s+[\d.]+"
    r"\s+([\d.]+)\s+[\d.]+\s*$",
    re.MULTILINE,
)


def parse_perf_stress(output: str) -> dict[str, float]:
    """perf counters plus stress-ng throughput (summed over stressor types)."""
    metrics = parse_perf(output, PERF_EVENTS)
    rows = _STRESS_METRIC_ROW.findall(output)
    if not rows:
        raise BenchmarkParseError(
            "Could not find stress-ng --metrics-brief rows in the output.\n"
            f"--- output ---\n{output.strip()}"
        )
    metrics["bogo_ops_per_s"] = sum(float(r[2]) for r in rows)
    return metrics


def _extract_perf_counter(output: str, event: str) -> int:
    """Extract a single integer counter for ``event`` from perf output.

    perf lines look like::

        5,123,456      context-switches          #    0.170 M/sec

    or, when a counter is unavailable::

        <not counted>  cache-misses
    """
    pattern = re.compile(
        r"^\s*([\d.,]+|<not counted>|<not supported>)\s+" + re.escape(event) + r"\b",
        re.MULTILINE,
    )
    match = pattern.search(output)
    if match is None:
        raise BenchmarkParseError(
            f"Could not find perf counter {event!r} in perf output.\n"
            f"--- perf output ---\n{output.strip()}"
        )

    raw = match.group(1)
    if raw.startswith("<"):
        raise BenchmarkParseError(
            f"perf reported {raw!r} for event {event!r}; the counter is "
            f"unavailable on this system, so the run cannot be recorded."
        )

    # Strip thousands separators, then coerce to int. float() is used as an
    # intermediate so that a scaled/multiplexed decimal value would not crash.
    cleaned = raw.replace(",", "")
    return int(float(cleaned))


# Matches any schbench section header, e.g. "Wakeup Latencies percentiles",
# "Request Latencies percentiles", or "RPS percentiles". Group 1 is the label.
_SCHBENCH_HEADER = re.compile(
    r"^[ \t]*(Wakeup Latenc\w*|Request Latenc\w*|RPS)[ \t]+percentiles",
    re.MULTILINE,
)


def parse_schbench(output: str) -> dict[str, float]:
    """Parse the FINAL schbench summary into a metric dict.

    schbench with a long runtime may emit intermediate summaries (e.g. at 10s
    and 20s). Those must be ignored; only the last summary of each section is
    used. The parser is deliberately tolerant of spacing differences.
    """
    wakeup = _extract_latency_section(output, "Wakeup")
    request = _extract_latency_section(output, "Request")
    average_rps = _extract_average_rps(output)

    return {
        "wakeup_p50": wakeup["50.0"],
        "wakeup_p90": wakeup["90.0"],
        "wakeup_p99": wakeup["99.0"],
        "wakeup_p999": wakeup["99.9"],
        "request_p50": request["50.0"],
        "request_p90": request["90.0"],
        "request_p99": request["99.0"],
        "request_p999": request["99.9"],
        "average_rps": average_rps,
    }


def _last_section_body(output: str, label_prefix: str) -> str:
    """Return the body of the LAST section whose label starts with the prefix.

    The body spans from the matched header up to (but not including) the next
    section header of any kind, or the end of the output.
    """
    headers = list(_SCHBENCH_HEADER.finditer(output))
    if not headers:
        raise BenchmarkParseError(
            f"No schbench section headers found; cannot locate the "
            f"{label_prefix!r} summary.\n--- schbench output ---\n{output.strip()}"
        )

    target_indices = [
        i for i, m in enumerate(headers) if m.group(1).startswith(label_prefix)
    ]
    if not target_indices:
        raise BenchmarkParseError(
            f"Could not find a {label_prefix!r} section in schbench output.\n"
            f"--- schbench output ---\n{output.strip()}"
        )

    last = target_indices[-1]
    start = headers[last].start()
    end = headers[last + 1].start() if last + 1 < len(headers) else len(output)
    return output[start:end]


def _extract_latency_section(output: str, label_prefix: str) -> dict[str, float]:
    """Extract the p50/p90/p99/p99.9 values from a latency section."""
    body = _last_section_body(output, label_prefix)
    percentiles = ("50.0", "90.0", "99.0", "99.9")
    result: dict[str, float] = {}
    for pct in percentiles:
        # Lines look like "\t* 99.0th: 14 (200000 samples)". The optional '*'
        # marker and trailing "(... samples)" are ignored. The lookbehind
        # prevents matching a longer number that happens to end in the target.
        match = re.search(
            r"(?<!\d)" + re.escape(pct) + r"th:\s*(\d+)",
            body,
        )
        if match is None:
            raise BenchmarkParseError(
                f"Could not find the {pct}th percentile in the "
                f"{label_prefix!r} section.\n--- section ---\n{body.strip()}"
            )
        result[pct] = float(match.group(1))
    return result


def _extract_average_rps(output: str) -> float:
    """Extract the final 'average rps' value from schbench output."""
    matches = re.findall(r"average rps:\s*([\d.]+)", output)
    if not matches:
        raise BenchmarkParseError(
            "Could not find 'average rps' in schbench output.\n"
            f"--- schbench output ---\n{output.strip()}"
        )
    # Use the last occurrence: the final summary.
    return float(matches[-1])


# ---------------------------------------------------------------------------
# Benchmark description
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Benchmark:
    """Declarative description of a single benchmark.

    Adding a benchmark requires only constructing one of these objects with a
    runner (which executes the workload and returns raw text) and a parser
    (which turns that text into a ``{metric: value}`` dict).
    """

    name: str                                   # Human-readable title.
    csv_filename: str                           # e.g. "cpu.csv".
    metrics: list[str]                          # Ordered metric field names.
    runner: Callable[[ProcessRegistry], str]    # Executes workload -> raw text.
    parser: Callable[[str], dict[str, float]]   # Raw text -> metric dict.


@dataclass
class MetricStats:
    """Descriptive statistics for one metric across all runs."""

    mean: float
    stdev: float
    minimum: float
    maximum: float


@dataclass
class BenchmarkResult:
    """Collected results for a benchmark: per-run rows and their statistics."""

    benchmark: Benchmark
    rows: list[dict[str, object]] = field(default_factory=list)
    stats: dict[str, MetricStats] = field(default_factory=dict)


def build_benchmarks() -> list[Benchmark]:
    """Construct the ordered list of benchmarks to execute."""
    # Both perf + stress-ng benchmarks share the same parser.
    perf_parser = parse_perf_stress

    return [
        Benchmark(
            name="CPU Oversubscription Benchmark",
            csv_filename="cpu.csv",
            metrics=STRESS_METRICS,
            runner=run_cpu,
            parser=perf_parser,
        ),
        Benchmark(
            name="Matrix Benchmark",
            csv_filename="matrix.csv",
            metrics=STRESS_METRICS,
            runner=run_matrix,
            parser=perf_parser,
        ),
        Benchmark(
            name="schbench Benchmark",
            csv_filename="schbench.csv",
            metrics=SCHBENCH_METRICS,
            runner=run_schbench,
            parser=parse_schbench,
        ),
        Benchmark(
            name="Mixed Workload Benchmark",
            csv_filename="mixed.csv",
            metrics=SCHBENCH_METRICS,
            runner=run_mixed,
            parser=parse_schbench,
        ),
    ]


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def execute_benchmark(
    benchmark: Benchmark,
    runs: int,
    registry: ProcessRegistry,
) -> list[dict[str, object]]:
    """Run one benchmark ``runs`` times and return per-run metric rows."""
    rows: list[dict[str, object]] = []

    for run_number in range(1, runs + 1):
        print(f"\n{benchmark.name}")
        print(f"Run {run_number} / {runs}")

        raw_output = benchmark.runner(registry)
        metrics = benchmark.parser(raw_output)

        # Assemble a CSV row: run number, timestamp, then every metric in order.
        row: dict[str, object] = {
            "run": run_number,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        for key in benchmark.metrics:
            if key not in metrics:
                raise BenchmarkParseError(
                    f"Parser for {benchmark.name!r} did not return expected "
                    f"metric {key!r}. Got keys: {sorted(metrics)}"
                )
            row[key] = metrics[key]
        rows.append(row)

        # Quiesce the machine between runs (but not after the final run).
        if run_number < runs:
            time.sleep(INTER_RUN_SLEEP_SECONDS)

    return rows


def compute_stats(values: list[float]) -> MetricStats:
    """Compute mean, sample stdev, min and max for a list of values."""
    return MetricStats(
        mean=statistics.mean(values),
        # Sample standard deviation requires at least two data points; with a
        # single run there is no spread to report.
        stdev=statistics.stdev(values) if len(values) > 1 else 0.0,
        minimum=min(values),
        maximum=max(values),
    )


def summarise_result(result: BenchmarkResult) -> None:
    """Populate ``result.stats`` from its collected rows."""
    for key in result.benchmark.metrics:
        values = [float(row[key]) for row in result.rows]  # type: ignore[arg-type]
        result.stats[key] = compute_stats(values)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_csv(path: Path, benchmark: Benchmark, rows: list[dict[str, object]]) -> None:
    """Write one CSV file for a benchmark: one row per run."""
    fieldnames = ["run", "timestamp", *benchmark.metrics]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _display_name(metric: str) -> str:
    """Return a human-friendly label for a metric field name."""
    return DISPLAY_NAMES.get(metric, metric.replace("_", " ").title())


def render_result_summary(result: BenchmarkResult) -> str:
    """Render a single benchmark's statistics as a formatted text block."""
    divider = "=" * 50
    lines: list[str] = [divider, result.benchmark.name, divider]

    for metric in result.benchmark.metrics:
        stats = result.stats[metric]
        lines.append("")
        lines.append(_display_name(metric))
        lines.append(f"  Mean    : {stats.mean:,.2f}")
        lines.append(f"  Std Dev : {stats.stdev:,.2f}")
        lines.append(f"  Min     : {stats.minimum:,.2f}")
        lines.append(f"  Max     : {stats.maximum:,.2f}")

    lines.append("")
    return "\n".join(lines)


def detect_active_scheduler() -> str:
    """Best-effort, informational read of the active scheduler. Never raises.

    On kernels with sched_ext, the active BPF scheduler name is exposed under
    ``/sys/kernel/sched_ext``. If nothing is found we assume the in-tree
    default. This value is recorded for context only and never affects the run.
    """
    try:
        for candidate in (
            Path("/sys/kernel/sched_ext/root/ops"),
            Path("/sys/kernel/sched_ext/ops"),
        ):
            if candidate.exists():
                name = candidate.read_text().strip()
                if name:
                    return name
    except OSError:
        pass
    return "default in-tree scheduler (or undetectable)"


def build_summary_document(name: str, results: list[BenchmarkResult]) -> str:
    """Assemble the full summary.txt content for all benchmarks."""
    header = [
        f"Scheduler benchmark summary: {name}",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Detected scheduler (best-effort): {detect_active_scheduler()}",
        "",
    ]
    blocks = [render_result_summary(result) for result in results]
    return "\n".join(header) + "\n" + "\n".join(blocks)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def check_dependencies() -> None:
    """Verify all required executables are on PATH; raise otherwise."""
    missing = [exe for exe in REQUIRED_EXECUTABLES if shutil.which(exe) is None]
    if missing:
        raise DependencyError(
            "Missing required executable(s): "
            + ", ".join(missing)
            + ". Install them and ensure they are on PATH."
        )


def run_all(
    name: str,
    runs: int,
    output_root: Path,
    registry: ProcessRegistry,
    force: bool = False,
) -> None:
    """Run every benchmark, write CSVs, and produce the summary."""
    benchmarks = build_benchmarks()

    # runs/<name>/
    run_dir = output_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import machine
    machine.begin(run_dir, force=force)

    results: list[BenchmarkResult] = []

    for benchmark in benchmarks:
        rows = execute_benchmark(benchmark, runs, registry)

        result = BenchmarkResult(benchmark=benchmark, rows=rows)
        summarise_result(result)
        results.append(result)

        # Persist this benchmark's raw per-run data immediately, so partial
        # progress is never lost if a later benchmark fails.
        csv_path = run_dir / benchmark.csv_filename
        write_csv(csv_path, benchmark, rows)

        # Show the freshly computed statistics on the console.
        print()
        print(render_result_summary(result))

    # Write the combined summary document.
    summary_text = build_summary_document(name, results)
    summary_path = run_dir / "summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    machine.end(run_dir)

    print(f"\nAll benchmarks complete. Results written to: {run_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate command line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the currently active Linux CPU scheduler. This tool "
            "never loads, unloads, or modifies any scheduler."
        ),
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Label for this benchmark run; also the results subdirectory name.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Number of repetitions per benchmark (default: {DEFAULT_RUNS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT),
        help=f"Root directory for results (default: {DEFAULT_OUTPUT!r}).",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Run even if the machine does not match tools/machine_profile.json "
        "(the mismatches are recorded in system.json).",
    )
    args = parser.parse_args(argv)

    if args.runs < 1:
        parser.error("--runs must be a positive integer.")

    return args


def main(argv: list[str] | None = None) -> int:
    """Program entry point. Returns a process exit code."""
    args = parse_args(argv)

    # A soft check: the script expects root privileges (perf counters, etc.).
    # We warn rather than abort so it remains usable in permissive setups.
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        print(
            "WARNING: not running as root. perf counters and some workloads "
            "may fail. Re-run with: sudo python benchmark.py ...",
            file=sys.stderr,
        )

    registry = ProcessRegistry()

    try:
        check_dependencies()
        run_all(args.name, args.runs, args.output, registry, args.force)
    except KeyboardInterrupt:
        # Clean shutdown: terminate any background load and report clearly.
        print(
            "\nInterrupted by user. Terminating any running background "
            "processes (e.g. stress-ng)...",
            file=sys.stderr,
        )
        registry.terminate_all()
        return 130  # Conventional exit code for SIGINT.
    except BenchmarkError as error:
        # Any expected failure mode: surface a useful message, clean up, exit.
        print(f"\nERROR: {error}", file=sys.stderr)
        registry.terminate_all()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())


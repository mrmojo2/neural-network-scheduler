#!/usr/bin/env bash
# Record one procwatch capture per workload, each with its own label.
#
# Usage: sudo ./capture_workloads.sh [-d SECONDS] [-o DIR] [-f] [workload ...]
#   -d SECONDS  length of each capture (default 60)
#   -o DIR      parent directory for captures (default ./traces)
#   -f          run even if the machine does not match tools/machine_profile.json
#   workloads   subset to run (default: all). Available:
#               idle cpu-oversub cpu-saturated matrix schbench messaging pipe mixed
#               aquarium (not in the default set: WebGL Aquarium in Chromium with
#               N busy CPU workers, as benchmark/aquarium/run_aquarium.py runs it;
#               needs the desktop session and benchmark/aquarium/fetch.sh)
#
# procwatch runs as root; the workloads run as the user who invoked sudo.
# For realistic interactive data, also record yourself using the desktop:
#   sudo ./bin/procwatch -o traces/desktop -l desktop -d 300
set -euo pipefail

DUR=60
OUT=traces
FORCE=
while getopts "d:o:fh" opt; do
	case $opt in
	d) DUR=$OPTARG ;;
	o) OUT=$OPTARG ;;
	f) FORCE=--force ;;   # run even if the machine does not match tools/machine_profile.json
	*) sed -n '2,17p' "$0"; exit 1 ;;
	esac
done
shift $((OPTIND - 1))

ALL=(idle cpu-oversub cpu-saturated matrix schbench messaging pipe mixed)
WORKLOADS=("${@:-${ALL[@]}}")

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
cd "$(dirname "$0")"
[[ -x bin/procwatch ]] || { echo "build first: make" >&2; exit 1; }
for tool in stress-ng schbench perf; do
	command -v "$tool" >/dev/null || { echo "missing $tool" >&2; exit 1; }
done

N=$(nproc)
AS_USER=()
[[ -n ${SUDO_USER:-} ]] && AS_USER=(sudo -u "$SUDO_USER")

# Each workload must finish (or be stopped by `timeout`) within DUR seconds.
run_workload() {
	case $1 in
	idle)          sleep "$DUR" ;;
	# 2N workers at 60%: 1.2x CPU demand, contention with frequent sleeps
	cpu-oversub)   stress-ng --cpu $((2 * N)) --cpu-load 60 --timeout "${DUR}s" -q ;;
	# 1.5N always-busy workers: long bursts that get preempted
	cpu-saturated) stress-ng --cpu $((3 * N / 2)) --timeout "${DUR}s" -q ;;
	# cache-heavy compute
	matrix)        stress-ng --matrix "$N" --timeout "${DUR}s" -q ;;
	# latency-sensitive request/response threads
	schbench)      schbench -m 2 -t "$N" -r "$DUR" >/dev/null 2>&1 ;;
	# hackbench: many short wakeup chains between groups of tasks
	messaging)     timeout "$DUR" bash -c 'while :; do perf bench sched messaging -g 10 -l 500 >/dev/null; done' || true ;;
	# two tasks ping-ponging through a pipe: tiny bursts, constant wakeups
	pipe)          timeout "$DUR" perf bench sched pipe -l 1000000000 >/dev/null 2>&1 || true ;;
	# batch CPU + I/O load alongside latency-sensitive threads
	mixed)
		stress-ng --cpu "$((N / 2))" --cpu-load 90 --io "$((N / 2))" --timeout "${DUR}s" -q &
		schbench -m 1 -t "$((N / 2))" -r "$DUR" >/dev/null 2>&1
		wait ;;
	# interactive graphics under CPU load (same setup as the FPS benchmark)
	aquarium)      python3 "$AQ" --hold "$DUR" ;;
	*) echo "unknown workload: $1" >&2; return 1 ;;
	esac
}

pw=
trap '[[ -n $pw ]] && kill -INT "$pw" 2>/dev/null; wait' EXIT

mkdir -p "$OUT"
[[ -n ${SUDO_UID:-} ]] && chown "$SUDO_UID:$SUDO_GID" "$OUT"

for w in "${WORKLOADS[@]}"; do
	dir="$OUT/$w"
	echo "=== $w: ${DUR}s -> $dir"
	# check the machine profile, wait for the temperature gate, write $dir/system.json
	python3 ../tools/machine.py begin "$dir" $FORCE >/dev/null
	./bin/procwatch -o "$dir" -l "$w" &
	pw=$!
	sleep 1   # let procwatch attach before the workload starts
	"${AS_USER[@]}" env DUR="$DUR" N="$N" AQ="$PWD/../benchmark/aquarium/run_aquarium.py" bash -c "$(declare -f run_workload); run_workload $w"
	kill -INT "$pw"
	wait "$pw"
	pw=
	python3 ../tools/machine.py end "$dir"
	sleep 2   # let the machine settle between captures
done

echo "done. validate with:  for d in $OUT/*/; do python check_trace.py \$d; done"

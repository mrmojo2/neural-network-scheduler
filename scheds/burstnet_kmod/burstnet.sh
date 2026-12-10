#!/usr/bin/env bash
# Load / unload the burstnet module, and log its counters.
#
#   sudo ./burstnet.sh load [dry_run=1] [min_us=250] [max_us=12000]
#        (needs BURSTNET_MODEL=<run>: loads build/<run>/burstnet.ko,
#         built with: make MODEL=<run>)
#   sudo ./burstnet.sh unload
#   ./burstnet.sh stats            # one line of counters
#   ./burstnet.sh log SECONDS      # a counters line every SECONDS (until killed)
#
# The module needs the address of the kernel's per-CPU run queues (for the
# run-queue length input); it is read from /proc/kallsyms here (root only).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/sys/module/burstnet/parameters

case ${1:-} in
load)
	shift
	[[ -n ${BURSTNET_MODEL:-} ]] || { echo "set BURSTNET_MODEL=<run> (built with make MODEL=<run>)" >&2; exit 1; }
	ko=$HERE/build/$BURSTNET_MODEL/burstnet.ko
	[[ -f $ko ]] || { echo "build first: make -C $HERE ${BURSTNET_MODEL:+MODEL=$BURSTNET_MODEL}" >&2; exit 1; }
	addr=$(awk '$3 == "runqueues" {print $1}' /proc/kallsyms)
	[[ -n $addr && $addr != 0000000000000000 ]] || { echo "cannot read runqueues from /proc/kallsyms (root?)" >&2; exit 1; }
	# offset of nr_running in struct rq, from the kernel's BTF
	# (awk reads to the end: stopping early would kill bpftool with SIGPIPE,
	# which set -o pipefail turns into a silent exit)
	off=$(bpftool btf dump file /sys/kernel/btf/vmlinux format raw 2>/dev/null |
		awk "/STRUCT 'rq' size/ {f=1; next} f && !done && /'nr_running'/ {sub(/.*bits_offset=/, \"\"); print \$0/8; done=1}") || true
	[[ -n $off ]] || { echo "cannot find struct rq nr_running in BTF; using offset 0" >&2; off=0; }
	insmod "$ko" runqueues=0x$addr nr_running_off=$off "$@"
	echo "burstnet loaded ($(cat $P/stats | cut -d' ' -f1-4))"
	;;
unload)
	rmmod burstnet
	dmesg | grep burstnet | tail -1
	;;
stats)
	cat $P/stats
	;;
log)
	iv=${2:-5}
	echo "burstnet attached: logging counters every ${iv}s"
	# Python, not a bash loop: started in the background by run_scheds.sh, this
	# process begins with SIGINT ignored, and bash cannot re-enable a signal
	# ignored on entry. Python can, so SIGINT (and SIGTERM) stop it at once.
	exec python3 -u -c '
import signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
iv, path = float(sys.argv[1]), sys.argv[2]
while True:
    time.sleep(iv)
    try:
        print(open(path).read(), end="", flush=True)
    except OSError:
        print("module gone", flush=True)
        sys.exit(1)
' "$iv" "$P/stats"
	;;
*)
	sed -n '2,10p' "$0"
	exit 1
	;;
esac

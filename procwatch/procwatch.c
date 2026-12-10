// SPDX-License-Identifier: GPL-2.0
/*
 * procwatch: record raw scheduler events to CSV files for offline analysis.
 *
 * Output directory layout (default ./trace):
 *   switch.csv  - every context switch (per-CPU timeline)
 *   waking.csv  - who woke whom (fired in the waker's context)
 *   wakeup.csv  - when a task became runnable and on which CPU
 *   exit.csv    - thread exits
 *   meta.txt    - run metadata: label, kernel, CPU count, clock offsets, drop counts
 *
 * Events are written straight from the ring buffer callback into large stdio
 * buffers. The previous design (callback -> locked queue -> writer thread)
 * signalled the writer for every event, which itself caused a flood of
 * context switches that ended up in the trace.
 */
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include <errno.h>
#include <getopt.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#include "events.h"
#include "procwatch.skel.h"

#define WRITE_BUF_SIZE (4 << 20)

static volatile sig_atomic_t running = 1;

static struct {
	const char *out_dir;
	const char *label;
	unsigned int duration_s;	/* 0 = until Ctrl+C */
	unsigned int ringbuf_mb;
} opt = {
	.out_dir = "trace",
	.label = "",
	.duration_s = 0,
	.ringbuf_mb = 64,
};

static const char *type_names[EV_MAX] = {
	[EV_SWITCH] = "switch",
	[EV_WAKING] = "waking",
	[EV_WAKEUP] = "wakeup",
	[EV_EXIT]   = "exit",
};

static FILE *out[EV_MAX];
static unsigned long long written[EV_MAX];
static unsigned long long malformed;

static void on_signal(int sig)
{
	(void)sig;
	running = 0;
}

static void usage(const char *prog)
{
	fprintf(stderr,
		"Usage: sudo %s [-o DIR] [-l LABEL] [-d SECONDS] [-b RINGBUF_MB]\n"
		"  -o DIR        output directory (default: trace)\n"
		"  -l LABEL      free-text workload label stored in meta.txt\n"
		"  -d SECONDS    stop after SECONDS (default: run until Ctrl+C)\n"
		"  -b MB         ring buffer size in MiB, power of two (default: 64)\n",
		prog);
}

static int parse_args(int argc, char **argv)
{
	int c;

	while ((c = getopt(argc, argv, "o:l:d:b:h")) != -1) {
		switch (c) {
		case 'o': opt.out_dir = optarg; break;
		case 'l': opt.label = optarg; break;
		case 'd': opt.duration_s = strtoul(optarg, NULL, 10); break;
		case 'b': opt.ringbuf_mb = strtoul(optarg, NULL, 10); break;
		default:  usage(argv[0]); return -1;
		}
	}
	if (opt.ringbuf_mb == 0 || (opt.ringbuf_mb & (opt.ringbuf_mb - 1))) {
		fprintf(stderr, "ERROR: -b must be a power of two\n");
		return -1;
	}
	return 0;
}

/*
 * Write a comm as a quoted CSV field. Thread names are user-controlled and may
 * contain commas or quotes, which broke the old unquoted CSV.
 */
static void put_comm(FILE *f, const char *comm)
{
	fputc('"', f);
	for (int i = 0; i < TASK_COMM_LEN && comm[i]; i++) {
		if (comm[i] == '"')
			fputc('"', f);
		fputc(comm[i], f);
	}
	fputc('"', f);
}

static int handle_event(void *ctx, void *data, size_t size)
{
	const struct event_hdr *h = data;
	FILE *f;

	(void)ctx;
	if (size < sizeof(*h) || h->type >= EV_MAX) {
		malformed++;
		return 0;
	}
	f = out[h->type];

	switch (h->type) {
	case EV_SWITCH: {
		const struct switch_event *e = data;

		fprintf(f, "%llu,%u,%u,%u,", e->hdr.ts_ns, e->hdr.cpu, e->prev_pid, e->prev_tgid);
		put_comm(f, e->prev_comm);
		fprintf(f, ",%d,%u,%u,%u,%llu,%u,%u,", e->prev_prio, e->prev_policy,
			e->prev_state, e->preempt, e->prev_sum_exec_ns,
			e->next_pid, e->next_tgid);
		put_comm(f, e->next_comm);
		fprintf(f, ",%d,%u,%u\n", e->next_prio, e->next_policy, e->nr_running);
		break;
	}
	case EV_WAKING: {
		const struct waking_event *e = data;

		fprintf(f, "%llu,%u,%u,%u,", e->hdr.ts_ns, e->hdr.cpu, e->pid, e->tgid);
		put_comm(f, e->comm);
		fprintf(f, ",%u,%u,", e->waker_pid, e->waker_tgid);
		put_comm(f, e->waker_comm);
		fprintf(f, ",%u,%u,%d,%u,%u\n", e->task_cpu, e->nr_running, e->static_prio,
			e->policy, e->kthread);
		break;
	}
	case EV_WAKEUP: {
		const struct wakeup_event *e = data;

		fprintf(f, "%llu,%u,%u,%u,", e->hdr.ts_ns, e->hdr.cpu, e->pid, e->tgid);
		put_comm(f, e->comm);
		fprintf(f, ",%d,%u,%u,%u,%u,%d,%u\n", e->prio, e->policy, e->target_cpu,
			e->is_new, e->nr_running, e->static_prio, e->kthread);
		break;
	}
	case EV_EXIT: {
		const struct exit_event *e = data;

		fprintf(f, "%llu,%u,%u,%u,", e->hdr.ts_ns, e->hdr.cpu, e->pid, e->tgid);
		put_comm(f, e->comm);
		fprintf(f, ",%llu\n", e->sum_exec_ns);
		break;
	}
	}
	written[h->type]++;
	return 0;
}

static const char *headers[EV_MAX] = {
	[EV_SWITCH] = "ts_ns,cpu,prev_pid,prev_tgid,prev_comm,prev_prio,prev_policy,"
		      "prev_state,preempt,prev_sum_exec_ns,next_pid,next_tgid,next_comm,"
		      "next_prio,next_policy,nr_running",
	[EV_WAKING] = "ts_ns,cpu,pid,tgid,comm,waker_pid,waker_tgid,waker_comm,"
		      "task_cpu,nr_running,static_prio,policy,kthread",
	[EV_WAKEUP] = "ts_ns,cpu,pid,tgid,comm,prio,policy,target_cpu,is_new,"
		      "nr_running,static_prio,kthread",
	[EV_EXIT]   = "ts_ns,cpu,pid,tgid,comm,sum_exec_ns",
};

/* When run via sudo, hand the output back to the invoking user. */
static void chown_to_sudo_user(const char *path)
{
	const char *uid = getenv("SUDO_UID"), *gid = getenv("SUDO_GID");

	if (uid && gid && chown(path, atoi(uid), atoi(gid)))
		fprintf(stderr, "WARNING: chown %s: %s\n", path, strerror(errno));
}

static int open_outputs(void)
{
	char path[4096];

	if (mkdir(opt.out_dir, 0755) && errno != EEXIST) {
		fprintf(stderr, "ERROR: mkdir %s: %s\n", opt.out_dir, strerror(errno));
		return -1;
	}
	chown_to_sudo_user(opt.out_dir);

	for (int t = 0; t < EV_MAX; t++) {
		snprintf(path, sizeof(path), "%s/%s.csv", opt.out_dir, type_names[t]);
		out[t] = fopen(path, "w");
		if (!out[t]) {
			fprintf(stderr, "ERROR: fopen %s: %s\n", path, strerror(errno));
			return -1;
		}
		setvbuf(out[t], NULL, _IOFBF, WRITE_BUF_SIZE);
		fprintf(out[t], "%s\n", headers[t]);
		chown_to_sudo_user(path);
	}
	return 0;
}

static __u64 clock_ns(clockid_t id)
{
	struct timespec ts;

	clock_gettime(id, &ts);
	return (__u64)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void sum_drops(struct procwatch_bpf *skel, unsigned long long drops[EV_MAX])
{
	int ncpu = libbpf_num_possible_cpus();
	__u64 *vals;

	memset(drops, 0, sizeof(unsigned long long) * EV_MAX);
	if (ncpu <= 0 || !(vals = calloc(ncpu, sizeof(*vals))))
		return;
	for (__u32 t = 0; t < EV_MAX; t++) {
		if (bpf_map__lookup_elem(skel->maps.drops, &t, sizeof(t), vals,
					 sizeof(*vals) * ncpu, 0))
			continue;
		for (int c = 0; c < ncpu; c++)
			drops[t] += vals[c];
	}
	free(vals);
}

static void write_meta(struct procwatch_bpf *skel, __u64 mono_start, __u64 real_start,
		       __u64 mono_end, int nr_running_ok)
{
	unsigned long long drops[EV_MAX];
	char path[4096];
	struct utsname u;
	FILE *f;

	snprintf(path, sizeof(path), "%s/meta.txt", opt.out_dir);
	f = fopen(path, "w");
	if (!f) {
		fprintf(stderr, "ERROR: fopen %s: %s\n", path, strerror(errno));
		return;
	}
	uname(&u);
	sum_drops(skel, drops);

	fprintf(f, "label=%s\n", opt.label);
	fprintf(f, "kernel=%s %s %s\n", u.sysname, u.release, u.machine);
	fprintf(f, "nr_cpus_online=%ld\n", sysconf(_SC_NPROCESSORS_ONLN));
	fprintf(f, "procwatch_tgid=%d\n", getpid());
	/* ts_ns in the CSVs is CLOCK_MONOTONIC; wall = ts_ns - mono_start + realtime_start */
	fprintf(f, "monotonic_start_ns=%llu\n", (unsigned long long)mono_start);
	fprintf(f, "realtime_start_ns=%llu\n", (unsigned long long)real_start);
	fprintf(f, "duration_s=%.3f\n", (mono_end - mono_start) / 1e9);
	fprintf(f, "ringbuf_mb=%u\n", opt.ringbuf_mb);
	fprintf(f, "nr_running_available=%d\n", nr_running_ok);
	for (int t = 0; t < EV_MAX; t++) {
		fprintf(f, "events_%s=%llu\n", type_names[t], written[t]);
		fprintf(f, "dropped_%s=%llu\n", type_names[t], drops[t]);
	}
	fprintf(f, "malformed=%llu\n", malformed);
	fclose(f);
	chown_to_sudo_user(path);

	fprintf(stderr, "\n");
	for (int t = 0; t < EV_MAX; t++)
		fprintf(stderr, "%-7s written=%-12llu dropped=%llu\n",
			type_names[t], written[t], drops[t]);
	if (malformed)
		fprintf(stderr, "malformed records: %llu\n", malformed);
}

int main(int argc, char **argv)
{
	struct procwatch_bpf *skel = NULL;
	struct ring_buffer *rb = NULL;
	struct sigaction sa = { .sa_handler = on_signal };
	__u64 mono_start, real_start, deadline = 0;
	int err = 1, nr_running_ok;

	if (parse_args(argc, argv))
		return 1;

	/* No SA_RESTART: let a blocked poll return immediately on Ctrl+C. */
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);

	skel = procwatch_bpf__open();
	if (!skel) {
		fprintf(stderr, "ERROR: failed to open BPF skeleton\n");
		return 1;
	}
	skel->rodata->self_tgid = getpid();
	bpf_map__set_max_entries(skel->maps.events, opt.ringbuf_mb << 20);

	if (procwatch_bpf__load(skel)) {
		fprintf(stderr, "ERROR: failed to load BPF programs (are you root?)\n");
		goto out;
	}
	if (open_outputs())
		goto out;

	rb = ring_buffer__new(bpf_map__fd(skel->maps.events), handle_event, NULL, NULL);
	if (!rb) {
		fprintf(stderr, "ERROR: failed to create ring buffer reader\n");
		goto out;
	}

	if (procwatch_bpf__attach(skel)) {
		fprintf(stderr, "ERROR: failed to attach BPF programs\n");
		goto out;
	}
	mono_start = clock_ns(CLOCK_MONOTONIC);
	real_start = clock_ns(CLOCK_REALTIME);
	if (opt.duration_s)
		deadline = mono_start + opt.duration_s * 1000000000ull;

	fprintf(stderr, "procwatch: recording to %s/ ... Ctrl+C to stop\n", opt.out_dir);

	while (running) {
		/*
		 * BPF only sends a wakeup once enough data is pending, so poll()
		 * mostly times out; consume() then drains whatever accumulated.
		 */
		int n = ring_buffer__poll(rb, 100);

		if (n < 0 && n != -EINTR) {
			fprintf(stderr, "ERROR: ring buffer poll: %d\n", n);
			break;
		}
		ring_buffer__consume(rb);
		if (deadline && clock_ns(CLOCK_MONOTONIC) >= deadline)
			break;
	}

	/* Stop producing first, then drain everything still in the buffer. */
	procwatch_bpf__detach(skel);
	ring_buffer__consume(rb);

	nr_running_ok = skel->bss->have_runqueues;
	write_meta(skel, mono_start, real_start, clock_ns(CLOCK_MONOTONIC), nr_running_ok);
	err = 0;
out:
	ring_buffer__free(rb);
	for (int t = 0; t < EV_MAX; t++)
		if (out[t] && fclose(out[t]))
			err = 1;
	procwatch_bpf__destroy(skel);
	return err;
}

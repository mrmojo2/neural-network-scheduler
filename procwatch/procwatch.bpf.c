// SPDX-License-Identifier: GPL-2.0
/*
 * procwatch: raw scheduler event logger.
 *
 * Design notes
 *  - No per-task state is kept in BPF. Earlier versions stored a pid->start
 *    timestamp in a hash map, which broke for the idle tasks (every CPU's
 *    swapper has pid 0, so they overwrote each other and produced negative
 *    durations) and silently lost samples once the map was full. Run durations
 *    are now reconstructed offline from the per-CPU sequence of switch events,
 *    which is exact.
 *  - tp_btf programs get typed task_struct pointers, so we can read fields that
 *    the classic tracepoint format does not expose (tgid, policy, sum_exec_runtime).
 *  - Ring buffer wakeups are batched: userspace is only woken once WAKEUP_BYTES
 *    of data are pending (it also polls on a timer). Waking it for every event
 *    made procwatch itself ~50% of all recorded context switches.
 */
#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "events.h"

char LICENSE[] SEC("license") = "GPL";

/* Set by userspace before load. */
const volatile __u32 self_tgid = 0;		/* procwatch's own tgid: its wakeups are not logged */
const volatile __u64 wakeup_bytes = 1 << 20;	/* wake userspace when this much data is pending */

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 64 << 20);		/* 64 MiB default; userspace may resize before load */
} events SEC(".maps");

/* Events lost because the ring buffer was full, per event type. */
struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, EV_MAX);
	__type(key, __u32);
	__type(value, __u64);
} drops SEC(".maps");

extern struct rq runqueues __ksym __weak;

/* Set once the per-CPU runqueue symbol has been used, so userspace can tell
 * whether nr_running is real or just 0. Only ever written 0 -> 1 to avoid
 * cross-CPU cache line bouncing. */
__u32 have_runqueues = 0;

#define PF_KTHREAD 0x00200000	/* include/linux/sched.h */

/* rq->nr_running of a CPU, as the module reads it (0 if unavailable). */
static __always_inline __u32 cpu_nr_running(__u32 cpu)
{
	struct rq *rq;

	if (!bpf_ksym_exists(&runqueues))
		return 0;
	rq = bpf_per_cpu_ptr(&runqueues, cpu);
	return rq ? rq->nr_running : 0;
}

static __always_inline void count_drop(__u32 type)
{
	__u64 *cnt = bpf_map_lookup_elem(&drops, &type);

	if (cnt)
		(*cnt)++;	/* per-CPU slot, tracepoints run with preemption off */
}

static __always_inline __u64 submit_flags(void)
{
	return bpf_ringbuf_query(&events, BPF_RB_AVAIL_DATA) >= wakeup_bytes ?
		BPF_RB_FORCE_WAKEUP : BPF_RB_NO_WAKEUP;
}

static __always_inline void fill_hdr(struct event_hdr *h, __u32 type)
{
	h->ts_ns = bpf_ktime_get_ns();
	h->type = type;
	h->cpu = bpf_get_smp_processor_id();
}

SEC("tp_btf/sched_switch")
int BPF_PROG(handle_switch, bool preempt, struct task_struct *prev,
	     struct task_struct *next, unsigned int prev_state)
{
	struct switch_event *e;

	/*
	 * Switches involving procwatch itself are still logged: dropping them
	 * would leave holes in the per-CPU timeline and corrupt the run
	 * durations of the neighbouring tasks. Filter it out offline instead.
	 */
	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count_drop(EV_SWITCH);
		return 0;
	}

	fill_hdr(&e->hdr, EV_SWITCH);
	e->prev_sum_exec_ns = prev->se.sum_exec_runtime;
	e->prev_pid = prev->pid;
	e->prev_tgid = prev->tgid;
	e->next_pid = next->pid;
	e->next_tgid = next->tgid;
	e->prev_state = prev_state;
	e->prev_prio = prev->prio;
	e->next_prio = next->prio;
	e->prev_policy = prev->policy;
	e->next_policy = next->policy;
	e->preempt = preempt;
	e->__pad = 0;
	e->nr_running = 0;
	if (bpf_ksym_exists(&runqueues)) {
		struct rq *rq = bpf_this_cpu_ptr(&runqueues);

		e->nr_running = rq->nr_running;
		if (!have_runqueues)
			have_runqueues = 1;
	}
	bpf_probe_read_kernel_str(e->prev_comm, sizeof(e->prev_comm), prev->comm);
	bpf_probe_read_kernel_str(e->next_comm, sizeof(e->next_comm), next->comm);

	bpf_ringbuf_submit(e, submit_flags());
	return 0;
}

SEC("tp_btf/sched_waking")
int BPF_PROG(handle_waking, struct task_struct *p)
{
	struct waking_event *e;
	__u64 id;

	if (p->tgid == self_tgid)
		return 0;

	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count_drop(EV_WAKING);
		return 0;
	}

	fill_hdr(&e->hdr, EV_WAKING);
	id = bpf_get_current_pid_tgid();
	e->pid = p->pid;
	e->tgid = p->tgid;
	e->waker_pid = (__u32)id;
	e->waker_tgid = id >> 32;
	e->task_cpu = p->thread_info.cpu;
	e->nr_running = cpu_nr_running(e->task_cpu);
	e->static_prio = p->static_prio;
	e->policy = p->policy;
	e->kthread = !!(p->flags & PF_KTHREAD);
	e->__pad = 0;
	bpf_probe_read_kernel_str(e->comm, sizeof(e->comm), p->comm);
	bpf_get_current_comm(e->waker_comm, sizeof(e->waker_comm));

	bpf_ringbuf_submit(e, submit_flags());
	return 0;
}

static __always_inline int emit_wakeup(struct task_struct *p, __u32 is_new)
{
	struct wakeup_event *e;

	if (p->tgid == self_tgid)
		return 0;

	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count_drop(EV_WAKEUP);
		return 0;
	}

	fill_hdr(&e->hdr, EV_WAKEUP);
	e->pid = p->pid;
	e->tgid = p->tgid;
	e->prio = p->prio;
	e->policy = p->policy;
	e->target_cpu = p->thread_info.cpu;
	e->is_new = is_new;
	e->nr_running = cpu_nr_running(e->target_cpu);
	e->static_prio = p->static_prio;
	e->kthread = !!(p->flags & PF_KTHREAD);
	e->__pad = 0;
	bpf_probe_read_kernel_str(e->comm, sizeof(e->comm), p->comm);

	bpf_ringbuf_submit(e, submit_flags());
	return 0;
}

SEC("tp_btf/sched_wakeup")
int BPF_PROG(handle_wakeup, struct task_struct *p)
{
	return emit_wakeup(p, 0);
}

SEC("tp_btf/sched_wakeup_new")
int BPF_PROG(handle_wakeup_new, struct task_struct *p)
{
	return emit_wakeup(p, 1);
}

SEC("tp_btf/sched_process_exit")
int BPF_PROG(handle_exit, struct task_struct *p)
{
	struct exit_event *e;

	if (p->tgid == self_tgid)
		return 0;

	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count_drop(EV_EXIT);
		return 0;
	}

	fill_hdr(&e->hdr, EV_EXIT);
	e->sum_exec_ns = p->se.sum_exec_runtime;
	e->pid = p->pid;
	e->tgid = p->tgid;
	bpf_probe_read_kernel_str(e->comm, sizeof(e->comm), p->comm);

	bpf_ringbuf_submit(e, submit_flags());
	return 0;
}

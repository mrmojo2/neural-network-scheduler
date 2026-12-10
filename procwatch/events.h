/*
 * Event records shared between procwatch.bpf.c (producer) and procwatch.c
 * (consumer). procwatch logs RAW scheduler events only; every derived quantity
 * (run durations, CPU bursts, sleep/wait times, EWMAs, ...) is computed offline.
 */
#ifndef PROCWATCH_EVENTS_H
#define PROCWATCH_EVENTS_H

#ifndef __VMLINUX_H__
#include <linux/types.h>	/* userspace: __u32/__u64; BPF side gets them from vmlinux.h */
#endif

#define TASK_COMM_LEN 16

enum event_type {
	EV_SWITCH = 0,	/* sched_switch: a CPU stopped running prev and started running next */
	EV_WAKING = 1,	/* sched_waking: fired in the WAKER's context -> who woke whom */
	EV_WAKEUP = 2,	/* sched_wakeup(_new): task became runnable on target_cpu */
	EV_EXIT   = 3,	/* sched_process_exit: a thread exited */
	EV_MAX,
};

/* Every record starts with this header so userspace can dispatch on type. */
struct event_hdr {
	__u64 ts_ns;	/* bpf_ktime_get_ns() == CLOCK_MONOTONIC */
	__u32 type;	/* enum event_type */
	__u32 cpu;	/* CPU the event fired on */
};

struct switch_event {
	struct event_hdr hdr;
	__u64 prev_sum_exec_ns;	/* prev->se.sum_exec_runtime: cumulative CPU time, for cross-checking */
	__u32 prev_pid;
	__u32 prev_tgid;
	__u32 next_pid;
	__u32 next_tgid;
	__u32 prev_state;	/* 0 = TASK_RUNNING (still runnable), otherwise it blocked/slept */
	__u32 nr_running;	/* this CPU's rq->nr_running at switch time (0 if unavailable) */
	__s32 prev_prio;
	__s32 next_prio;
	__u32 prev_policy;
	__u32 next_policy;
	__u32 preempt;		/* 1 = involuntary preemption, 0 = voluntary switch */
	__u32 __pad;
	char prev_comm[TASK_COMM_LEN];
	char next_comm[TASK_COMM_LEN];
};

/*
 * The wakee's fields below are read exactly as scheds/burstnet_kmod reads
 * them when it predicts (at sched_waking), so the training data's inputs are
 * the module's inputs.
 */
struct waking_event {
	struct event_hdr hdr;
	__u32 pid;		/* wakee */
	__u32 tgid;
	__u32 waker_pid;	/* current task; if woken from IRQ this is the interrupted task */
	__u32 waker_tgid;
	__u32 task_cpu;		/* task_cpu(p): the CPU it last ran on (no CPU chosen yet) */
	__u32 nr_running;	/* rq->nr_running of task_cpu (0 if unavailable) */
	__s32 static_prio;	/* nice level, not boosted by priority inheritance */
	__u32 policy;
	__u32 kthread;		/* PF_KTHREAD: the module skips kernel threads */
	__u32 __pad;
	char comm[TASK_COMM_LEN];
	char waker_comm[TASK_COMM_LEN];
};

struct wakeup_event {
	struct event_hdr hdr;
	__u32 pid;
	__u32 tgid;
	__s32 prio;
	__u32 policy;
	__u32 target_cpu;	/* runqueue the task was placed on */
	__u32 is_new;		/* 1 = first wakeup of a newly forked task */
	__u32 nr_running;	/* rq->nr_running of target_cpu, after the enqueue (0 if unavailable) */
	__s32 static_prio;
	__u32 kthread;
	__u32 __pad;
	char comm[TASK_COMM_LEN];
};

struct exit_event {
	struct event_hdr hdr;
	__u64 sum_exec_ns;
	__u32 pid;
	__u32 tgid;
	char comm[TASK_COMM_LEN];
};

#endif /* PROCWATCH_EVENTS_H */

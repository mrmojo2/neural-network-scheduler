// SPDX-License-Identifier: GPL-2.0
/*
 * burstnet: BurstNet inside the kernel, on top of Linux's own EEVDF.
 *
 * No scheduler is replaced and no userspace agent runs. The module attaches
 * to the scheduler tracepoints, keeps every task's burst history (the same
 * definitions as procwatch/features.py and scheds/burst), and when a task
 * wakes up it runs BurstNet in fixed-point integer arithmetic
 * (burstnet_model.h, from ml/neural_net/export_kernel_model.py) and sets the
 * prediction as the task's EEVDF request, se.slice. EEVDF then gives the task
 * the deadline vruntime + request / weight; its eligibility rule still
 * guarantees every task its fair share.
 *
 * When se.slice is written (the same fields sched_setattr(sched_runtime)
 * sets: se.slice and se.custom_slice):
 *   - at sched_waking, if the task is fully off the run queue (on_rq == 0):
 *     the waker holds p->pi_lock, so nothing can enqueue the task meanwhile,
 *     and the new request is used when the task is placed on the queue;
 *   - otherwise (EEVDF "delayed dequeue": a blocked task can stay queued
 *     until its lag is used up) the value waits and is written when the task
 *     is next switched in: then it is the running entity, held under the
 *     run-queue lock and not in the rbtree, and the request applies from its
 *     next deadline.
 * Kernel threads and non-fair tasks are never touched. On unload every task
 * the module changed goes back to the default request (sched_setattr).
 *
 * Parameters (/sys/module/burstnet/parameters/):
 *   runqueues       address of the kernel's per-CPU runqueues (from
 *                   /proc/kallsyms; load.sh fills it in): the run-queue length
 *                   is one of BurstNet's inputs and is not exported
 *   nr_running_off  offset of nr_running in struct rq (0 on 7.3, from BTF)
 *   min_us, max_us  clamp of the request (default 250 .. 12000 us)
 *   dry_run         predict but never change a task (cost of the module alone)
 *   stats           (read) counters since load
 */
#include <linux/atomic.h>
#include <linux/hashtable.h>
#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/percpu.h>
#include <linux/pid.h>
#include <linux/sched.h>
#include <linux/sched/clock.h>
#include <linux/sched/signal.h>
#include <linux/sched/task.h>
#include <linux/spinlock.h>
#include <linux/string.h>
#include <linux/sysfs.h>
#include <linux/timekeeping.h>
#include <linux/tracepoint.h>
#include <linux/vmalloc.h>
#include <uapi/linux/sched/types.h>

#include "burstnet_model.h"
#include "burstnet_nn.h"

#define CREATE_TRACE_POINTS
#include "burstnet_trace.h"

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("BurstNet: per-task EEVDF request from an in-kernel neural network");

static unsigned long runqueues;
module_param(runqueues, ulong, 0400);
static uint nr_running_off;
module_param(nr_running_off, uint, 0400);
static uint min_us = 250;
module_param(min_us, uint, 0600);
static uint max_us = 12000;
module_param(max_us, uint, 0600);
static bool dry_run;
module_param(dry_run, bool, 0400);

/* ---- statistics ------------------------------------------------------------ */

static atomic64_t st_predictions, st_set_waking, st_set_switch, st_skip_full,
	st_bursts, st_infer_ns, st_hist[4];

static int stats_get(char *buf, const struct kernel_param *kp)
{
	return sysfs_emit(buf,
		"model %s dry_run %d predictions %lld set_at_waking %lld set_at_switch %lld "
		"bursts %lld pool_full %lld inference_ns_total %lld "
		"requests <0.5/<2/<6/>=6ms %lld %lld %lld %lld\n",
		BN_MODEL_NAME, dry_run, atomic64_read(&st_predictions),
		atomic64_read(&st_set_waking), atomic64_read(&st_set_switch),
		atomic64_read(&st_bursts), atomic64_read(&st_skip_full),
		atomic64_read(&st_infer_ns), atomic64_read(&st_hist[0]),
		atomic64_read(&st_hist[1]), atomic64_read(&st_hist[2]),
		atomic64_read(&st_hist[3]));
}
static const struct kernel_param_ops stats_ops = { .get = stats_get };
module_param_cb(stats, &stats_ops, NULL, 0444);

/* ---- per-task state ---------------------------------------------------------- */

#define EWMA_PREEMPTED_ONE	65536
#define POOL_SIZE		32768
#define HASH_BITS_N		14

struct bn_task {
	struct hlist_node node;
	pid_t pid;
	u64 start_time;
	/* burst bookkeeping (scheds/burst_eevdf/burst_trace.bpf.c) */
	u64 run_start, elapsed, last_stop;
	u32 n_requeue;
	bool in_burst, is_new, waker_seen, waker_same_tgid, waker_idle;
	bool partial;		/* burst already running when first seen: not in the history */
	/* history of completed bursts */
	u32 hist_n, prev_block_io, has_absdev, has_ewma_sleep, ewma_preempted;
	u64 prev_ns[3], ewma_fast, ewma_slow, ewma_absdev, ewma_sleep;
	/* request */
	u64 pending_ns;		/* predicted, not yet written (task was queued) */
	bool touched;		/* se.slice changed by us: restore on unload */
};

static struct bn_task *pool;
static struct bn_task **free_stack;
static int free_top;
static DEFINE_RAW_SPINLOCK(pool_lock);
static DEFINE_HASHTABLE(tasks, HASH_BITS_N);
static raw_spinlock_t bucket_lock[1 << HASH_BITS_N];

static inline u32 bucket_of(pid_t pid)
{
	return hash_min(pid, HASH_BITS_N);
}

/* caller holds bucket_lock[bucket_of(p->pid)] */
static struct bn_task *find_task(struct task_struct *p, bool create)
{
	struct bn_task *t;
	unsigned long flags;

	hash_for_each_possible(tasks, t, node, p->pid) {
		if (t->pid != p->pid)
			continue;
		if (t->start_time == p->start_time)
			return t;
		/* pid reused by a new task: start over (keep its place in the table) */
		{
			struct hlist_node node = t->node;

			memset(t, 0, sizeof(*t));
			t->node = node;
			t->pid = p->pid;
			t->start_time = p->start_time;
		}
		return t;
	}
	if (!create)
		return NULL;
	raw_spin_lock_irqsave(&pool_lock, flags);
	t = free_top > 0 ? free_stack[--free_top] : NULL;
	raw_spin_unlock_irqrestore(&pool_lock, flags);
	if (!t) {
		atomic64_inc(&st_skip_full);
		return NULL;
	}
	memset(t, 0, sizeof(*t));
	t->pid = p->pid;
	t->start_time = p->start_time;
	hash_add(tasks, &t->node, p->pid);
	return t;
}

static inline bool tracked(struct task_struct *p)
{
	return !(p->flags & PF_KTHREAD) &&
	       (p->policy == SCHED_NORMAL || p->policy == SCHED_BATCH ||
		p->policy == SCHED_IDLE);
}

static inline u64 now_ns(void)
{
	return ktime_get_mono_fast_ns();
}

/* y += alpha * (x - y), alpha = 2^-shift (same as burst.bpf.c) */
static inline u64 ewma(u64 y, u64 x, u32 shift)
{
	return (u64)((s64)y + ((s64)x - (s64)y) / (1LL << shift));
}

/* ---- the network (fixed point, see export_kernel_model.py) ----------------- */

static u32 rq_nr_running(int cpu)
{
	if (!runqueues)
		return 1;
	return *(u32 *)((char *)per_cpu_ptr((char __percpu *)runqueues, cpu) + nr_running_off);
}

#define Q8(b) ((b) ? 256 : 0)

/* Inputs of a wakeup (features.py), from the task's history and this wakeup. */
static void features(struct task_struct *p, struct bn_task *t, bool has_sleep,
		     u64 sleep_ns, s32 *x)
{
	int prio = p->static_prio - MAX_RT_PRIO;

	memset(x, 0, sizeof(s32) * BN_NF);
	/* is_requeue, log2_elapsed, log2_n_requeue: 0 at a wakeup */
	x[BN_F_LOG2_NR_RUNNING] = l1p_q8(rq_nr_running(task_cpu(p)));
	x[BN_F_LOG2_SLEEP] = has_sleep ? l1p_q8(sleep_ns) : 0;
	x[BN_F_HAS_SLEEP] = Q8(has_sleep);
	x[BN_F_IS_NEW] = Q8(t->is_new);
	x[BN_F_HAS_WAKER] = Q8(t->waker_seen);
	x[BN_F_WAKER_SAME_TGID] = Q8(t->waker_seen && t->waker_same_tgid);
	x[BN_F_WAKER_IDLE] = Q8(t->waker_seen && t->waker_idle);
	x[BN_F_LOG2_WEIGHT] = bn_log2_weight_q8[clamp(prio, 0, 39)];
	x[BN_F_IS_BATCH] = Q8(p->policy == SCHED_BATCH);
	x[BN_F_IS_IDLE_POLICY] = Q8(p->policy == SCHED_IDLE);
	x[BN_F_HAS_HIST] = Q8(t->hist_n > 0);
	x[BN_F_LOG2_HIST_N] = l1p_q8(t->hist_n);
	x[BN_F_LOG2_PREV1] = l1p_q8(t->prev_ns[0]);
	x[BN_F_LOG2_PREV2] = l1p_q8(t->prev_ns[1]);
	x[BN_F_LOG2_PREV3] = l1p_q8(t->prev_ns[2]);
	x[BN_F_LOG2_EWMA_FAST] = l1p_q8(t->ewma_fast);
	x[BN_F_LOG2_EWMA_SLOW] = l1p_q8(t->ewma_slow);
	x[BN_F_LOG2_EWMA_ABSDEV] = l1p_q8(t->ewma_absdev);
	x[BN_F_EWMA_PREEMPTED] = t->ewma_preempted >> 8;
	x[BN_F_LOG2_EWMA_SLEEP] = l1p_q8(t->ewma_sleep);
	x[BN_F_PREV_BLOCK_IO] = Q8(t->prev_block_io);
}

static u64 predict_ns(const s32 *x)
{
	u64 t0 = local_clock(), ns;
	s64 y = forward(x);

	y = clamp_t(s64, y, 0, BN_CAP_Q8);
	ns = clamp_t(u64, exp2_q8(y), (u64)min_us * 1000, (u64)max_us * 1000);
	atomic64_add(local_clock() - t0, &st_infer_ns);
	atomic64_inc(&st_predictions);
	atomic64_inc(&st_hist[ns < 500000 ? 0 : ns < 2000000 ? 1 : ns < 6000000 ? 2 : 3]);
	return ns;
}

static inline void write_request(struct task_struct *p, u64 ns)
{
	WRITE_ONCE(p->se.slice, ns);
	WRITE_ONCE(p->se.custom_slice, 1);
}

/* ---- tracepoint probes ------------------------------------------------------- */

static void start_burst(struct bn_task *t, u64 now)
{
	t->in_burst = true;
	t->elapsed = 0;
	t->n_requeue = 0;
	t->waker_seen = false;
}

static void end_burst(struct bn_task *t, unsigned int state)
{
	u64 b = t->elapsed, dev;
	u32 pre = t->n_requeue > 0 ? EWMA_PREEMPTED_ONE : 0;

	t->in_burst = false;
	if (t->partial) {	/* its length is unknown (features.py drops it too) */
		t->partial = false;
		return;
	}
	if (t->hist_n == 0) {
		t->ewma_fast = b;
		t->ewma_slow = b;
		t->ewma_preempted = pre;
	} else {
		dev = b > t->ewma_slow ? b - t->ewma_slow : t->ewma_slow - b;
		t->ewma_absdev = t->has_absdev ? ewma(t->ewma_absdev, dev, 3) : dev;
		t->has_absdev = 1;
		t->ewma_fast = ewma(t->ewma_fast, b, 1);
		t->ewma_slow = ewma(t->ewma_slow, b, 3);
		t->ewma_preempted = ewma(t->ewma_preempted, pre, 3);
	}
	t->prev_ns[2] = t->prev_ns[1];
	t->prev_ns[1] = t->prev_ns[0];
	t->prev_ns[0] = b;
	t->prev_block_io = (state & TASK_UNINTERRUPTIBLE) && !(state & TASK_NOLOAD);
	t->hist_n++;
	t->is_new = false;
	atomic64_inc(&st_bursts);
}

/*
 * A wakeup: record the waker, compute this wakeup's inputs, predict, and set
 * the request now if the task is off the run queue (else at its switch-in).
 */
static void wake(struct task_struct *p, bool is_new)
{
	struct task_struct *cur = current;
	u32 b = bucket_of(p->pid);
	struct bn_task *t;
	unsigned long flags;
	bool has_sleep;
	u64 now, sleep_ns, ns;
	s32 x[BN_NF];

	if (!tracked(p))
		return;
	now = now_ns();
	raw_spin_lock_irqsave(&bucket_lock[b], flags);
	t = find_task(p, true);
	if (!t || t->in_burst) {
		raw_spin_unlock_irqrestore(&bucket_lock[b], flags);
		return;
	}
	if (is_new)
		t->is_new = true;
	t->waker_seen = true;
	t->waker_same_tgid = cur->tgid == p->tgid;
	t->waker_idle = cur->pid == 0;
	has_sleep = t->last_stop != 0;
	sleep_ns = has_sleep && now > t->last_stop ? now - t->last_stop : 0;
	features(p, t, has_sleep, sleep_ns, x);
	/* The sleep EWMA covers earlier wakeups only: update it after the inputs. */
	if (has_sleep) {
		t->ewma_sleep = t->has_ewma_sleep ? ewma(t->ewma_sleep, sleep_ns, 3) : sleep_ns;
		t->has_ewma_sleep = 1;
	}
	raw_spin_unlock_irqrestore(&bucket_lock[b], flags);

	ns = predict_ns(x);
	trace_burstnet_predict(now, p->pid, is_new, x, ns);
	if (dry_run)
		return;
	raw_spin_lock_irqsave(&bucket_lock[b], flags);
	t = find_task(p, false);
	if (t) {
		t->touched = true;
		if (!READ_ONCE(p->on_rq)) {
			write_request(p, ns);
			t->pending_ns = 0;
			atomic64_inc(&st_set_waking);
		} else {
			t->pending_ns = ns;
		}
	}
	raw_spin_unlock_irqrestore(&bucket_lock[b], flags);
}

static void probe_waking(void *data, struct task_struct *p)
{
	wake(p, false);
}

static void probe_wakeup(void *data, struct task_struct *p)
{
	u32 b = bucket_of(p->pid);
	struct bn_task *t;
	unsigned long flags;

	if (!tracked(p))
		return;
	raw_spin_lock_irqsave(&bucket_lock[b], flags);
	t = find_task(p, true);
	if (t && !t->in_burst)
		start_burst(t, now_ns());
	raw_spin_unlock_irqrestore(&bucket_lock[b], flags);
}

static void probe_wakeup_new(void *data, struct task_struct *p)
{
	wake(p, true);
	probe_wakeup(data, p);
}

static void probe_switch(void *data, bool preempt, struct task_struct *prev,
			 struct task_struct *next, unsigned int prev_state)
{
	u64 now = now_ns();
	struct bn_task *t;
	unsigned long flags;
	u32 b;

	if (tracked(prev)) {
		b = bucket_of(prev->pid);
		raw_spin_lock_irqsave(&bucket_lock[b], flags);
		t = find_task(prev, false);
		if (t && t->run_start) {
			t->elapsed += now - t->run_start;
			t->run_start = 0;
			t->last_stop = now;
			/* Preempted (even while setting itself to sleep) or still
			 * runnable: the task stays queued, the burst goes on. It
			 * blocks only when it switches out voluntarily with a
			 * non-running state (as __schedule() and features.py). */
			if (preempt || prev_state == TASK_RUNNING)
				t->n_requeue++;
			else if (t->in_burst)
				end_burst(t, prev_state);
		}
		raw_spin_unlock_irqrestore(&bucket_lock[b], flags);
	}
	if (tracked(next)) {
		b = bucket_of(next->pid);
		raw_spin_lock_irqsave(&bucket_lock[b], flags);
		t = find_task(next, true);
		if (t) {
			if (!t->in_burst) {	/* running already when the module loaded */
				start_burst(t, now);
				t->partial = true;
			}
			t->run_start = now;
			if (t->pending_ns) {	/* the running entity: not in the rbtree */
				write_request(next, t->pending_ns);
				t->pending_ns = 0;
				atomic64_inc(&st_set_switch);
			}
		}
		raw_spin_unlock_irqrestore(&bucket_lock[b], flags);
	}
}

static void forget(struct task_struct *p)
{
	u32 b = bucket_of(p->pid);
	struct bn_task *t;
	unsigned long flags;

	raw_spin_lock_irqsave(&bucket_lock[b], flags);
	t = find_task(p, false);
	if (t)
		hash_del(&t->node);
	raw_spin_unlock_irqrestore(&bucket_lock[b], flags);
	if (t) {
		raw_spin_lock_irqsave(&pool_lock, flags);
		free_stack[free_top++] = t;
		raw_spin_unlock_irqrestore(&pool_lock, flags);
	}
}

static void probe_exit(void *data, struct task_struct *p, bool group_dead)
{
	forget(p);
}

/* ---- registration ------------------------------------------------------------ */

static struct {
	const char *name;
	void *probe;
	struct tracepoint *tp;
} tps[] = {
	{ "sched_waking", probe_waking },
	{ "sched_wakeup", probe_wakeup },
	{ "sched_wakeup_new", probe_wakeup_new },
	{ "sched_switch", probe_switch },
	{ "sched_process_exit", probe_exit },
};

static void find_tp(struct tracepoint *tp, void *priv)
{
	int i;

	for (i = 0; i < ARRAY_SIZE(tps); i++)
		if (!strcmp(tp->name, tps[i].name))
			tps[i].tp = tp;
}

static void unregister_all(void)
{
	int i;

	for (i = 0; i < ARRAY_SIZE(tps); i++)
		if (tps[i].tp)
			tracepoint_probe_unregister(tps[i].tp, tps[i].probe, NULL);
	tracepoint_synchronize_unregister();
}

/* Give every task we changed its default request back (process context). */
static int restore_all(void)
{
	struct sched_attr attr;
	struct task_struct *p;
	struct bn_task *t;
	int i, n = 0;

	for (i = 0; i < POOL_SIZE; i++) {
		t = &pool[i];
		if (!t->touched || !t->pid)
			continue;
		rcu_read_lock();
		p = pid_task(find_pid_ns(t->pid, &init_pid_ns), PIDTYPE_PID);
		if (p && p->start_time == t->start_time && tracked(p))
			get_task_struct(p);
		else
			p = NULL;
		rcu_read_unlock();
		if (!p)
			continue;
		memset(&attr, 0, sizeof(attr));
		attr.size = sizeof(attr);
		attr.sched_policy = p->policy;
		attr.sched_nice = task_nice(p);
		attr.sched_runtime = 0;		/* back to the default request */
		if (p->sched_reset_on_fork)
			attr.sched_flags |= SCHED_FLAG_RESET_ON_FORK;
		if (!sched_setattr_nocheck(p, &attr))
			n++;
		put_task_struct(p);
	}
	return n;
}

static int __init burstnet_init(void)
{
	int i, err;

	if (!runqueues)
		pr_warn("burstnet: runqueues not given: run-queue length input fixed at 1\n");
	pool = vzalloc(sizeof(*pool) * POOL_SIZE);
	free_stack = vmalloc(sizeof(*free_stack) * POOL_SIZE);
	if (!pool || !free_stack) {
		vfree(pool);
		vfree(free_stack);
		return -ENOMEM;
	}
	for (i = 0; i < POOL_SIZE; i++)
		free_stack[i] = &pool[POOL_SIZE - 1 - i];
	free_top = POOL_SIZE;
	for (i = 0; i < ARRAY_SIZE(bucket_lock); i++)
		raw_spin_lock_init(&bucket_lock[i]);

	for_each_kernel_tracepoint(find_tp, NULL);
	for (i = 0; i < ARRAY_SIZE(tps); i++) {
		if (!tps[i].tp) {
			pr_err("burstnet: tracepoint %s not found\n", tps[i].name);
			err = -ENOENT;
			goto fail;
		}
	}
	for (i = 0; i < ARRAY_SIZE(tps); i++) {
		err = tracepoint_probe_register(tps[i].tp, tps[i].probe, NULL);
		if (err) {
			pr_err("burstnet: cannot attach to %s: %d\n", tps[i].name, err);
			for (i--; i >= 0; i--)
				tracepoint_probe_unregister(tps[i].tp, tps[i].probe, NULL);
			tracepoint_synchronize_unregister();
			goto fail;
		}
	}
	pr_info("burstnet: loaded, model %s, request %u..%u us%s\n", BN_MODEL_NAME,
		min_us, max_us, dry_run ? ", dry run" : "");
	return 0;
fail:
	vfree(pool);
	vfree(free_stack);
	return err;
}

static void __exit burstnet_exit(void)
{
	int n;

	unregister_all();
	n = dry_run ? 0 : restore_all();
	pr_info("burstnet: unloaded, %d tasks set back to the default request\n", n);
	vfree(pool);
	vfree(free_stack);
}

module_init(burstnet_init);
module_exit(burstnet_exit);

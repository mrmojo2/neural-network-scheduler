/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Tracepoint burstnet:burstnet_predict: one event per prediction, with the
 * exact inputs the network saw (Q8 fixed point, in model feature order) and
 * the request it produced. Off unless enabled in tracefs:
 *
 *   echo 1 > /sys/kernel/tracing/events/burstnet/burstnet_predict/enable
 *
 * Used for the parity check against the training data (features.py must
 * derive the same inputs from a procwatch capture of the same wakeups).
 */
#undef TRACE_SYSTEM
#define TRACE_SYSTEM burstnet

#if !defined(_BURSTNET_TRACE_H) || defined(TRACE_HEADER_MULTI_READ)
#define _BURSTNET_TRACE_H

#include <linux/tracepoint.h>

TRACE_EVENT(burstnet_predict,
	TP_PROTO(u64 ts, pid_t pid, bool is_new, const s32 *x, u64 request_ns),
	TP_ARGS(ts, pid, is_new, x, request_ns),
	TP_STRUCT__entry(
		__field(u64, ts)
		__field(pid_t, pid)
		__field(u8, is_new)
		__field(u64, request_ns)
		__array(s32, x, BN_NF)
	),
	TP_fast_assign(
		__entry->ts = ts;
		__entry->pid = pid;
		__entry->is_new = is_new;
		__entry->request_ns = request_ns;
		memcpy(__entry->x, x, sizeof(s32) * BN_NF);
	),
	TP_printk("ts=%llu pid=%d new=%u request_ns=%llu x=%s",
		  __entry->ts, __entry->pid, __entry->is_new, __entry->request_ns,
		  __print_array(__entry->x, BN_NF, sizeof(s32)))
);

#endif /* _BURSTNET_TRACE_H */

#undef TRACE_INCLUDE_PATH
#define TRACE_INCLUDE_PATH .
#undef TRACE_INCLUDE_FILE
#define TRACE_INCLUDE_FILE burstnet_trace
#include <trace/define_trace.h>

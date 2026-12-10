#!/usr/bin/env python3
"""Read and set a thread's EEVDF request (se.slice) with sched_setattr.

The request is sched_attr.sched_runtime for SCHED_OTHER/BATCH/IDLE threads:
a shorter request gives an earlier virtual deadline (and wakeup preemption);
0 restores the kernel default (2.8 ms on this machine, see
/sys/kernel/debug/sched/base_slice_ns). Setting it needs root, or
CAP_SYS_NICE, for threads of other users.

    python3 sched_request.py TID            # print policy, nice, request
    sudo python3 sched_request.py TID 500   # request 500 us
    sudo python3 sched_request.py TID 0     # back to the default

As a module: get_request(tid), set_request(tid, ns).
"""
import ctypes
import struct
import sys

SYS_SCHED_SETATTR, SYS_SCHED_GETATTR = 314, 315   # x86_64
SCHED_ATTR = "IIQiIQQQII"                          # struct sched_attr, 56 bytes
FAIR = (0, 3, 5)                                   # SCHED_OTHER, SCHED_BATCH, SCHED_IDLE
_libc = ctypes.CDLL(None, use_errno=True)


def get_request(tid):
    """(policy, nice, request_ns) or None if the thread is gone."""
    buf = ctypes.create_string_buffer(56)
    if _libc.syscall(SYS_SCHED_GETATTR, tid, buf, 56, 0):
        return None
    _, pol, _, nice, _, runtime, *_ = struct.unpack(SCHED_ATTR, buf.raw)
    return pol, nice, runtime


def set_request(tid, ns):
    """Set a fair-class thread's request; False if it is gone, not fair-class,
    or not permitted. Policy, nice and reset-on-fork are kept."""
    buf = ctypes.create_string_buffer(56)
    if _libc.syscall(SYS_SCHED_GETATTR, tid, buf, 56, 0):
        return False
    _, pol, flags, nice, prio, *_ = struct.unpack(SCHED_ATTR, buf.raw)
    if pol not in FAIR:
        return False
    attr = struct.pack(SCHED_ATTR, 56, pol, flags & 1, nice, prio, ns, 0, 0, 0, 0)
    return _libc.syscall(SYS_SCHED_SETATTR, tid, ctypes.c_char_p(attr), 0) == 0


if __name__ == "__main__":
    if len(sys.argv) == 2:
        r = get_request(int(sys.argv[1]))
        sys.exit("no such thread") if r is None else print("policy %d nice %d request %d ns" % r)
    elif len(sys.argv) == 3:
        ok = set_request(int(sys.argv[1]), int(sys.argv[2]) * 1000)
        sys.exit(0 if ok else "failed (not fair-class, gone, or not root?)")
    else:
        sys.exit(__doc__)

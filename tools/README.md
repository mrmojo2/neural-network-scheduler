# tools

| Script | Use |
|---|---|
| `sched_request.py` | `python3 sched_request.py TID` reads a thread's policy, nice and EEVDF request; `sudo python3 sched_request.py TID US` sets the request (0 = default). Importable: `get_request`, `set_request`. |
| `runinfo.py` | `python3 runinfo.py runs/<id>` writes `system.json`: git commit, kernel, CPU, governor, power, sched_ext state. Call at the start of every run. |
| `capture.py` | `sudo python3 capture.py --name ID [--hold 60] [--fish N] [--load-cpus N]`: procwatch trace + aquarium frame times on one clock, under stress-ng load, into `runs/ID/capture/`. |
| `aq_server.py`, `fpslog_epoch.js` | the aquarium server variant used by `capture.py`: frame times in epoch milliseconds, so they line up with the trace |

Converting frame epoch times to the trace clock:
`mono_ns = epoch_ns - (realtime_start_ns - monotonic_start_ns)` (both
start times are in procwatch's `meta.txt`).

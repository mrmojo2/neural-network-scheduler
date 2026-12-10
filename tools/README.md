# tools

| Script | Use |
|---|---|
| `sched_request.py` | `python3 sched_request.py TID` reads a thread's policy, nice and EEVDF request; `sudo python3 sched_request.py TID US` sets the request (0 = default). Importable: `get_request`, `set_request`. |
| `machine.py` | the fixed machine state. `sudo python3 machine.py set` applies `machine_profile.json` (governor, EPP, turbo off, SMT; lost at reboot); `check` compares the machine with it; `show` prints everything. Runners call `begin(dir)` (refuses to run on a mismatch unless `--force`, waits for the temperature gate, writes `system.json`) and `end(dir)` (end snapshot, throttling). |
| `machine_profile.json` | the profile: exact kernel build, CPU, governor, EPP, turbo, SMT, max idle CPU %, temperature gate. Change it only deliberately, in its own commit. |
| `thermal_curve.py` | `python3 thermal_curve.py runs/<id>`: idle, 3 min of full load, cool-down; the package temperature every second. Used to choose the temperature gate. |
| `capture.py` | `sudo python3 capture.py --name ID [--hold 60] [--fish N] [--load-cpus N]`: procwatch trace + aquarium frame times on one clock, under stress-ng load, into `runs/ID/capture/`. |
| `aq_server.py`, `fpslog_epoch.js` | the aquarium server variant used by `capture.py`: frame times in epoch milliseconds, so they line up with the trace |

Converting frame epoch times to the trace clock:
`mono_ns = epoch_ns - (realtime_start_ns - monotonic_start_ns)` (both
start times are in procwatch's `meta.txt`).

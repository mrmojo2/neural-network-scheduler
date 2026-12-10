# WebGL Aquarium frame-rate benchmark

An interactive, visible workload: the WebGL Aquarium demo (WebGLSamples, BSD
licence) in Chromium, while `stress-ng` keeps every CPU busy. The measure is the
frame rate, the number anyone can see on screen.

| File | What it does |
|---|---|
| `fetch.sh` | downloads the demo into `site/` (pinned commit, ~70 MB, not in git) |
| `server.py` | serves `site/`, injects `fpslog.js`, writes every frame's timestamp to a file |
| `fpslog.js` | in the page: records each frame (`requestAnimationFrame`) and posts them once a second |
| `run_aquarium.py` | one benchmark: load + browser + measurement, N runs, results to `runs/<name>/` (repository root) |

## Setup (what every run uses)

* 1000 fish; Chromium window 1280×720; vsync and Chromium's frame cap off, so the
  frame rate is not stuck at 60 and differences between schedulers show.
* Background load: `stress-ng --cpu <number of CPUs>` at 100 %, so the browser
  competes with one busy program per CPU. Change it with `--load-cpus` / `--load-pct`.
* Each run: 10 s warm-up (ignored), 30 s measured, counted from the first frame.
* Normal maps and reflections are switched on from the first frame. (The demo
  normally switches them on only once it is above 40 fps, which would make the
  scene cheaper to draw under a slower scheduler.)

Calibration on this machine (EEVDF, 2026-12-08): about 144 fps with no load,
about 89 fps with 8 busy workers, about 67 fps with 16.

## Results

`runs/<name>/aquarium.csv`, one row per run:

| Column | Meaning |
|---|---|
| `fps_avg` | frames per second over the 30 s |
| `frametime_p50_ms`, `frametime_p99_ms` | median and 99th-percentile time between frames |
| `low1_fps` | "1 % low": 1000 / p99 frame time, the frame rate of the slowest 1 % of frames |
| `stutter_pct` | % of frames that took longer than 33.3 ms (below 30 fps: a visible stutter) |

`runs/<name>/aquarium_frames/runN.txt` keeps every frame time, for plots.

## Running it

```
./fetch.sh                                                 # once
python3 run_aquarium.py --name test --runs 1               # as yourself, default scheduler
sudo ../../procwatch/capture_workloads.sh -d 120 aquarium  # record training data
```

Do not use the computer while it runs, and keep the screen from locking: the
window must stay on screen.

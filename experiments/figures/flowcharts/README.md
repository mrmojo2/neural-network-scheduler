# Flowcharts of the main programs

| File | Program | What it shows |
|---|---|---|
| 01-collect | procwatch/collect.py | one block of training captures, accept / reject |
| 02-procwatch | procwatch/procwatch.c + .bpf.c | the eBPF tracer: kernel side per event, user side loop |
| 03-features | ml/neural_net/features.py | raw traces -> one row per wakeup (21 inputs + target) |
| 04-train | ml/neural_net/train.py | split, sampling, training with early stop, size selection |
| 05-export | ml/neural_net/export_kernel_model.py | float model -> integer C header for the kernel |
| 06-burstnet-kmod | scheds/burstnet_kmod/burstnet.c | what the module does at a wakeup, a switch, an exit |
| 07-exp01 | benchmark/exp01.py | one block of experiment 01 runs |
| 08-analyze | benchmark/analyze_exp01.py | ratio of medians, bootstrap CI, helps / hurts verdict |

Shapes: oval = start / end, box = step, diamond = decision, blue parallelogram =
data read or written.

Edit a `.dot` file (each box is one `name [label="..."]` line; `\n` is a line
break; arrows are `a -> b [label=" yes"]`), then render all of them to PNG, PDF
and SVG:

```bash
experiments/figures/flowcharts/render.sh
```

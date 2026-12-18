---
title: "BurstNet: network architecture, inputs and training"
---

BurstNet is a small fully connected neural network (multilayer perceptron) that predicts, at each wakeup of a task, how much CPU time the task will use before it next blocks: its **CPU burst**. The prediction becomes the task's EEVDF request inside the kernel module `burstnet.ko`. The deployed network is **21-8-1**: 21 inputs, one hidden layer of 8 neurons, and 1 output. It has **185 trainable parameters** and needs **176 multiply-adds** per prediction.

Model files: `ml/neural_net/models/dataset-v1/` (`state_dict.pt`, `weights.json`, `meta.json`, `train.log`). Code: `ml/neural_net/common.py` (network, input list), `features.py` (inputs), `train.py` (training), `export_kernel_model.py` (integer version for the kernel).

![BurstNet 21-8-1. Every input is connected to every hidden neuron, and every hidden neuron to the output.](burstnet-architecture.png)

## 1. Architecture

| Layer | Size | Operation | Trainable parameters |
|----|---|--------------------|----------|
| Input | 21 | standardisation: (x − μ) / σ, with μ and σ fixed from the training set | 0 (42 fixed values) |
| Hidden | 8 | fully connected, then ReLU: h = max(0, W₁x + b₁) | 21 × 8 weights + 8 biases = 176 |
| Output | 1 | fully connected, linear: ŷ = W₂h + b₂ | 8 weights + 1 bias = 9 |
| **Total** | | | **185** |

In one formula, with z the standardised input vector:

ŷ = W₂ · ReLU(W₁ z + b₁) + b₂,  where z = (x − μ) / σ

- **Output.** ŷ is the base-2 logarithm of the predicted burst in nanoseconds; for example ŷ = 20 means 2²⁰ ns ≈ 1.05 ms. Predicting the logarithm makes the error relative: being off by a factor of two costs the same for a 0.3 ms burst as for a 10 ms burst. An error of 1.0 in ŷ means a factor of 2.
- **Clamp.** The module turns ŷ into nanoseconds (2^ŷ) and clamps it to the request range **0.25–12 ms**; below or above that range every value gives the same request.
- **Standardisation inside the model.** μ and σ are stored in the model as fixed values (buffers), not trained. A saved model therefore takes raw input values. A constant input (σ = 0) gets σ = 1 so that it passes through unchanged.
- **Activation.** ReLU in the hidden layer, none at the output (regression).
- **Initialisation.** PyTorch's default for linear layers (uniform, scaled by the number of inputs); random seed 0.

## 2. The 21 inputs

All inputs are computed at the moment the kernel module predicts: at `sched_waking` for an ordinary wakeup, or at `sched_wakeup_new` for a new task. They use only information the module has at that moment, so the dataset and the kernel compute exactly the same values. Times are in nanoseconds; "log2" means log2(1 + x), so that 0 stays 0. A missing value (no history yet, no previous sleep) is 0, with a separate yes/no flag so the network can tell "none" from "small".

The **burst history** uses only bursts that ended before this wakeup. The moving averages (EWMA) start at the task's first burst and are updated at each later one: y ← y + α(x − y). α = 1/2 is the fast average (mostly the last few bursts) and α = 1/8 the slow one (about the last eight).

| # | Input | Meaning | Mean μ | Std σ |
|--|----------|--------------------------------|----|----|
| | **System state** | | | |
| 1 | `log2_nr_running` | log2(1 + number of runnable tasks on the CPU the task last ran on); for a new task, on the CPU it was placed on | 1.12 | 0.83 |
| | **This wakeup** | | | |
| 2 | `log2_sleep` | log2(1 + time since the task last stopped running) | 18.20 | 6.19 |
| 3 | `has_sleep` | 1 if the task has been seen to stop running before | 0.97 | 0.18 |
| 4 | `is_new` | 1 for the first wakeup of a newly created task | 0.03 | 0.16 |
| 5 | `has_waker` | 1 if the waking task is known (1 in all the training data) | 1.00 | 1 |
| 6 | `waker_same_tgid` | 1 if woken by a thread of the same process (for a new task: by its parent's process) | 0.20 | 0.40 |
| 7 | `waker_idle` | 1 if woken while the CPU was idle, i.e. from an interrupt (timer, device) | 0.14 | 0.35 |
| | **Task properties** | | | |
| 8 | `log2_weight` | log2 of the kernel's load weight for the task's nice level (nice 0 → 1024 → 10) | 9.11 | 2.15 |
| 9 | `is_batch` | 1 if the policy is `SCHED_BATCH` | 0.09 | 0.28 |
| 10 | `is_idle_policy` | 1 if the policy is `SCHED_IDLE` | 0.06 | 0.23 |
| | **Burst history** | | | |
| 11 | `has_hist` | 1 if at least one earlier burst of this task was measured | 0.97 | 0.18 |
| 12 | `log2_hist_n` | log2(1 + number of earlier bursts) | 9.88 | 4.56 |
| 13 | `log2_prev1` | log2(1 + previous burst) | 15.11 | 3.51 |
| 14 | `log2_prev2` | log2(1 + burst before that) | 14.83 | 3.97 |
| 15 | `log2_prev3` | log2(1 + third-last burst) | 14.60 | 4.28 |
| 16 | `log2_ewma_fast` | log2(1 + fast moving average of bursts, α = 1/2) | 15.40 | 3.63 |
| 17 | `log2_ewma_slow` | log2(1 + slow moving average of bursts, α = 1/8) | 15.61 | 3.73 |
| 18 | `log2_ewma_absdev` | log2(1 + moving average, α = 1/8, of \|burst − slow average\|): how much the bursts vary | 13.55 | 4.77 |
| 19 | `ewma_preempted` | moving average, α = 1/8, of "the burst was preempted at least once" (0–1) | 0.08 | 0.18 |
| 20 | `log2_ewma_sleep` | log2(1 + moving average, α = 1/8, of earlier sleep times) | 19.13 | 6.71 |
| 21 | `prev_block_io` | 1 if the previous burst ended in uninterruptible sleep, usually disk I/O | 0.23 | 0.42 |

μ and σ are those of the training set, as stored in the model. In log2 units, 15 ≈ 33 µs, 18 ≈ 0.26 ms and 20 ≈ 1 ms.

`has_waker` is 1 in every row, so it carries no information (its σ is 0 and is stored as 1). It is kept so that the input list matches the kernel module exactly.

**Target.** `log2_burst` = log2 of the burst that starts at this wakeup, in nanoseconds, clamped to 0.25–12 ms (18.0–23.5 in log2). The burst is the task's CPU time from this wakeup until it next blocks, added up over any preemptions in between.

## 3. Data used for training

The dataset (`dataset-v1`) has 88.1 million wakeups from 97 captures of 90 s each. It covers six workload families (compile, interactive, io, message-passing, periodic, request-response) at 50 %, 100 % and 200 % background load in five blocks, plus test-only captures at 150 % load and of a mixed workload. It is split by **block**, so that no capture contributes to more than one set:

| Set | Captures | Wakeups used | Purpose |
|------|------|-----|----------|
| Training | 54 (blocks 1–3) | 922,226 | fitting the weights |
| Validation | 18 (block 4) | 193,892 | early stopping and choosing the size |
| Test | 18 (block 5) | 2,876,244 | final accuracy |
| Test, 150 % load | 6 | 932,616 | a load level never trained on |
| Test, mixed | 1 | 200,000 | several families at once, never trained on |

**Sampling.** The training set takes 60,000 wakeups from every (family, load) cell, spread over that cell's captures; validation takes 12,000 per cell. Within a capture, one process may supply at most 10 % of the capture's share, so that the many `stress-ng` workers or `make`'s compiler processes do not dominate. Test captures are sampled uniformly down to at most 200,000 wakeups each.

## 4. Training configuration

| Setting | Value |
|--------|-------------------------|
| Loss | L1 (mean absolute error) on log2(burst); the network learns the median, and rare very long bursts do not dominate |
| Optimiser | AdamW |
| Learning rate | 1 × 10⁻³ (constant) |
| Weight decay | 1 × 10⁻⁴ |
| Batch size | 1,024, shuffled every epoch |
| Maximum epochs | 100 |
| Early stopping | stop after 8 epochs without a validation improvement of at least 10⁻⁴; restore the best weights |
| Validation loss | L1 with the prediction clamped to 0.25–12 ms, as in the kernel |
| Training loss | L1 on the raw (unclamped) prediction, so that gradients exist outside the range |
| Random seed | 0 |
| Hardware | CPU (Intel i5-8250U); the network is too small to gain from a GPU |
| Software | Python 3.14, PyTorch 2.13, NumPy 2.5, pandas 3.0 |
| Training time | 166 s for all four candidate sizes together |

**Metric.** The main accuracy measure is the mean absolute error of log2(burst), computed per workload family and then averaged equally over the families (called PRIMARY in `train.log`). Averaging per family stops the families with the most wakeups from deciding the result.

## 5. Choosing the network size

Four sizes were trained with the same data and settings. The size was fixed **before** looking at the test set: the smallest network whose validation error was within 0.02 of the best was kept, because the kernel pays for every multiply-add at every wakeup.

| Network | Hidden layers | Trainable parameters | Multiply-adds | Validation error (log2) |
|---|---|---|---|---|
| **21-8-1** | 8 | **185** | **176** | 0.201 (kept) |
| 21-16-1 | 16 | 369 | 352 | 0.202 |
| 21-16-16-1 | 16, 16 | 641 | 608 | 0.200 |
| 21-32-32-1 | 32, 32 | 1,793 | 1,728 | 0.191 (best) |

21-32-32-1 was the most accurate. 21-8-1 was within 0.010 of it (inside the 0.02 margin) with a tenth of the computation; in the kernel, 21-32-32-1 took 4.8 µs per prediction against 0.55–0.87 µs for 21-8-1.

![Training curve of 21-8-1: loss per epoch on the training set (blue) and the validation set (orange).](training-21-8-1.png){width=70%}

21-8-1 converged in about 20 epochs. The best validation loss, 0.209, came at epoch 40; no later epoch improved on it by 10⁻⁴, so training stopped at epoch 48 and the epoch-40 weights were kept. The first two epochs (loss up to 9.5, before the output reached the range of the targets) are above the top of the plot. The validation curve lies slightly below the training curve because its predictions are clamped, which can only reduce the error.

## 6. Accuracy on the test sets

Mean absolute error in log2 (lower is better; 1.0 = off by a factor of 2), per family and averaged over families:

| Predictor | Test | Test 150 % | Test mixed | Within 2× (test) |
|----------------------|-----|-----|-----|------|
| **BurstNet 21-8-1** | **0.233** | **0.256** | **0.308** | **93.2 %** |
| Previous burst | 0.314 | 0.330 | 0.367 | 90.1 % |
| Fast moving average (α = 1/2) | 0.314 | 0.325 | 0.351 | 90.2 % |
| Slow moving average (α = 1/8) | 0.346 | 0.352 | 0.372 | 89.4 % |
| Linear regression on the same 21 inputs | 0.389 | 0.408 | 0.434 | 89.1 % |
| One value for all (median burst) | 0.549 | 0.572 | 0.733 | 78.3 % |
| Default request, 2.8 ms | 3.033 | 3.032 | 2.816 | 5.1 % |

BurstNet beats every simpler predictor on all three test sets. An error of 0.233 means a typical prediction is off by a factor of 2^0.233 ≈ 1.18. Linear regression on the same inputs is much worse (0.389), so the hidden layer's non-linearity matters.

Per family on the test set:

| Family | BurstNet | Best simple predictor |
|------|----|----------------------|
| compile | 0.559 | 0.767 (linear regression) |
| interactive | 0.306 | 0.329 (slow average) |
| io | 0.004 | 0.000 (one value: bursts all at the 0.25 ms floor) |
| message-passing | 0.014 | 0.014 (one value) |
| periodic | 0.343 | 0.325 (slow average) |
| request-response | 0.169 | 0.134 (previous burst) |

The network gains most on compile, where bursts vary a lot. On periodic and request-response, the task's own last bursts predict slightly better than the network.

**Unseen workload families.** Trained without one family and tested on it, the network still beat the simple predictors on compile (0.614) and interactive (0.315), but not on periodic (0.439) or request-response (0.283).

## 7. The integer version in the kernel

The Linux kernel does not use floating point, so `export_kernel_model.py` converts the trained network to integers:

- the standardisation is folded into the first layer: W₁′ = W₁ / σ, b₁′ = b₁ − W₁′ μ;
- inputs are fixed-point numbers with 8 fractional bits (Q8), weights with 14 (Q14) and biases with 22 (Q22); sums use 64-bit integers;
- log2(1 + x) and 2^ŷ are computed with 256-entry tables;
- the result is written to `burstnet_model.h` and compiled into `burstnet.ko`.

On a 5 % sample of the dataset (4.4 million wakeups) the integer network differs from the floating-point one by 0.002 log2 on average (largest difference 0.026), with the same accuracy per family. In the kernel it takes 0.55–0.87 µs per prediction.

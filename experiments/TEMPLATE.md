# NN: <short name>

Date planned: YYYY-MM-DD

## Question
One sentence. What do we want to know?

## Hypothesis and the decision it drives
What do we expect, and what will we do differently if it is true or false?

## Metric
The one primary number (and how it is computed). Secondary numbers, if any.
What difference counts as real (from repeat runs of the baseline)?

## Factor under test
The single setting that changes, and its levels.

## Held fixed
| Setting | Value |
|---|---|
| Machine state | tools/machine_profile.json at commit ... (kernel, governor, turbo off, temperature gate) |
| Workload | |
| Background load | |
| Data collection | (capture length, workloads captured, which events) |
| Input features | |
| Model | (architecture, training split, seed) |
| Repetitions | (runs per level, order: interleaved / shuffled) |

## Procedure
Exact commands, in order.

## Results
Filled in after the runs: table of the metric per level, with spread, and the
run ids it comes from.

## Conclusion
Answer to the question. What is the next single factor to vary?

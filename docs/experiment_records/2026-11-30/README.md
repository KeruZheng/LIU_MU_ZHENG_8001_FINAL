# 2026-11-30: completed training and local evaluation restart

The main RQ1/RQ2/RQ3 evidence remains complete: 114 unique trainings,
342 checkpoint evaluations and 34200 repeated episode records. All 15 frozen
input/CSV hashes checked against the plot-data manifest passed today.

E4 continuation jobs 30759/30760 both completed EquiDiff epoch 500 / 112000
updates. Subsequent D1 scene auditing failed before formal evaluation. The
recorded differences concern `agentview_image` hashes; recorded physical,
geometric and low-dimensional fields agree. Pixel magnitude and the full root
cause remain unestablished. Sequential DP seeds 1/2 never started.

At approximately 13:25 CST, a local RTX 5090 queue started EquiDiff seed 1,
with seed 2 next. Both 1.09 GB final-EMA inference packages were downloaded
and verified against export manifests. Remote full checkpoints are retained.
The local upstream matches 128 frozen remote source files. The unchanged v3
evaluator retains exact scene checks, 100 episodes per domain and 400 steps.
The initial observed stage is D1 preflight, not formal scoring.

Seed 0 corrected paired results remain DP 77/0/0 and EquiDiff 85/0/0 successes
on D0/D1/D2, each out of 100. All 300 initial scenes pair exactly. New EquiDiff
evaluations alone cannot establish a three-seed comparison with DP.

- [Local queue and protocol](../../../operations/e4_local_eval_20261130/README.md)
- Local runtime dashboard: `tasks/rq1_transfer/results/e4_local_eval_20261130/STATUS.md`
- Local result directories are runtime artifacts, not included in this record.

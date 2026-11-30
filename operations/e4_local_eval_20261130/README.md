# Local RTX 5090 evaluation of E4 EquiDiff seeds 1 and 2

The remote November 27 continuations both reached epoch 500 / 112000 updates.
Their evaluation stopped during scene auditing, before formal episodes, and
DP seeds 1/2 did not start. Recorded mismatch fields concern the main camera
image only; this does not establish that the pixel difference is negligible.

The local queue reuses the exact evaluator that completed seed 0 successfully:
SHA256 `b019d74d929632075fe25feeae17a1bdf7cb0f764a6ac117d83386f4fbf45981`.
It preserves all exact scene checks and protocol `seeded_fresh_scene_v3`.
The 128 frozen upstream source files match the remote training release.
Policy configuration, observation history and action horizons match seed 0.

Each remote inference package contains the final EMA, configuration, minimal
domain metadata and its export manifest. Local SHA256 verification precedes
evaluation. Copying these packages does not constitute backing up the full
optimizer checkpoint; remote checkpoints remain retained.

Seeds run sequentially, each with two independent 100-scene audits per domain,
model smoke tests, the 400-step D2 reset regression, then 100 formal episodes
per domain in four-episode subprocesses. Failed checks stop that seed and remain
visible in its status. The independent second seed can still run; failures are
never counted as zero success. A failed seed requires diagnosis and a fresh
output directory, not blind resubmission or weakening of checks.

Runtime paths relative to the workspace containing `codes/`:

- Frozen evaluator/queue: `development/proposal_v2/releases/e4_local_eval_20261130_v1/`.
- Verified input packages: `development/proposal_v2/operations/e4_local_eval_20261130/inputs/`.
- Output: `codes/tasks/rq1_transfer/results/e4_local_eval_20261130/`.
- `queue_status.json` and `STATUS.md` report the queue; each `equidiff_sN/status.json`
  distinguishes preflight, formal evaluation, completion and failure.
- `results.json` is written when both attempted seeds exit. It reports only
  completed seeds and lists failed seeds explicitly.

The project-local Stack-D1 environment uses PyTorch 2.12.0.dev20260407+cu128
and CUDA 12.8. CUDA availability and RTX 5090 allocation were checked before
launch. Existing unrelated GPU processes and remote releases are unchanged.
DP seeds 1/2 remain outstanding; these evaluations alone do not complete a
three-seed DP-versus-EquiDiff comparison.

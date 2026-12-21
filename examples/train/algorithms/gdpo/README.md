# GDPO (Group reward-Decoupled Normalization Policy Optimization)

GDPO ([arXiv:2601.05242](https://arxiv.org/abs/2601.05242)) is a GRPO-style advantage estimator for
**multi-channel rewards**. Instead of normalizing the summed scalar reward per prompt group, GDPO
normalizes each reward channel separately within the group and then combines the per-channel
advantages with configurable weights:

1. For each channel `i` and prompt group `g`: `adv_i = (r_i - mean_g(r_i)) / (std_g(r_i) + eps)`
   (set `trainer.algorithm.grpo_norm_by_std=false` to skip the std division, Dr. GRPO style).
2. Combine: `adv = sum_i w_i * adv_i` with weights from `trainer.algorithm.gdpo.reward_weights`
   (default: all ones).
3. Optionally z-score the combined advantage across the batch
   (`trainer.algorithm.gdpo.batch_normalize=true`, the default). Padding rows are excluded from the
   batch statistics.

Decoupling the normalization prevents a high-variance channel (e.g. correctness) from drowning out a
low-variance channel (e.g. format) that a single normalization of the summed reward would suppress.
With a single channel and `batch_normalize=false`, GDPO reduces exactly to GRPO.

## Multi-channel rewards

The environment must return `reward_components` (a `Dict[str, float]` with the same keys on every
step/trajectory) alongside the scalar `reward`. This example uses the `gsm8k_multi_reward`
environment, which exposes three channels:

- `correct`: 1.0 if the extracted answer matches the ground truth, else 0.0
- `format`: 1.0 if the response contains a `#### <answer>` suffix, else 0.0
- `length`: 1.0 if the response is within `extras.max_response_chars` characters (default 1024)

The scalar reward remains the sum of the channels, so reward metrics and GRPO-style estimators are
unaffected. Custom environments can emit any channels by adding `reward_components` to their
`BaseTextEnvStepOutput`. Channel values must be finite: NaN/inf propagates through the group
mean/std into the advantages, the same convention as scalar GRPO rewards.

Because the scalar reward is a sum, reward-based pass@N (`reward/avg_pass_at_N`, `eval/all/pass_at_N`)
counts a trajectory as passing when **any** channel is positive — a wrong but well-formatted, short
answer passes on `format`+`length` alone. Use the correctness metrics instead:
`reward/correct/avg_pass_at_N` (training) and `environment/correct` (rollout/eval, reported by the
env's `get_metrics`).

## Quick start

```bash
# --env_class is required: the row-level env_class in the parquet takes precedence over
# the launcher's environment.env_class, so a plain gsm8k dataset would fail GDPO's
# reward_components check on the first batch.
uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k --env_class gsm8k_multi_reward
export WANDB_API_KEY=<your_key_here>  # or LOGGER=console
bash examples/train/algorithms/gdpo/run_gdpo_gsm8k.sh
```

To weight channels unequally (weights may name a subset of the channels; unlisted channels get
weight 1.0, and unknown names are rejected):

```bash
bash examples/train/algorithms/gdpo/run_gdpo_gsm8k.sh \
  'trainer.algorithm.gdpo.reward_weights={correct: 1.0, format: 0.5, length: 0.25}'
```

## Notes and interactions

- **Dynamic sampling / zero-variance filtering**: with GDPO, a prompt group is dropped only when
  *every* channel has zero variance within the group (union of the per-channel filters), so groups
  whose summed reward is flat but whose channels vary are kept.
- **Policy losses**: GDPO only changes the advantage; it composes with any `policy_loss_type`
  (including SSR / sample support replay, which operates on the loss side).
- **Rejected combinations** (validated at startup):
  - `trainer.algorithm.advantage_batch_normalize=true` — GDPO already batch-normalizes; enabling
    both would normalize twice. Use `trainer.algorithm.gdpo.batch_normalize` instead.
  - `trainer.algorithm.use_kl_in_reward=true` — the KL penalty is applied to the summed scalar
    reward and never reaches the per-channel components. Use `use_kl_loss=true` instead.
- **Step-wise trajectories** (`generator.step_wise_trajectories=true`) are supported: the last
  step's components are used, mirroring how scalar rewards are handled.
- Groups with a single sample use the SkyRL convention (mean 0, std 1), and per-channel std is the
  unbiased sample std, matching `compute_grpo_outcome_advantage`.
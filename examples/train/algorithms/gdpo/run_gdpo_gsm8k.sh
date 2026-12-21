# Colocated GDPO training+generation for Qwen2.5-1.5B-Instruct on GSM8K with multi-channel rewards.

# uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
# bash examples/train/algorithms/gdpo/run_gdpo_gsm8k.sh

bash examples/train/gsm8k/run_gsm8k.sh \
  trainer.algorithm.advantage_estimator="gdpo" \
  trainer.algorithm.grpo_norm_by_std=true \
  environment.env_class=gsm8k_multi_reward \
  trainer.run_name="gdpo_gsm8k" \
  "$@"
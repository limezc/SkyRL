#!/bin/bash
set -x

# Bit-exact rollout/trainer logprobs for Qwen4 (qwen4_moe) with Megatron, full fine-tuning, one B200.
#
# The trainer runs every layer on the rollout engine's kernels, and
# `policy/rollout_train_logprobs_bit_mismatches` is 0 at every step. Measured on the 4-layer slice
# (examples/train/qwen3_8_flash_next/make_slice.py --num-layers 4 --ple-vocab-base 2048); the 40-layer model does
# not fit one GPU for training at TP = EP = 1.
#
# Needs the patched vLLM of skyrl/backends/skyrl_train/patches/vllm/qwen4_bit_exact/ (see its README) in the
# environment that runs this script.
#
# Usage:
#
# uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
# MODEL_PATH=/path/to/Qwen4-35B-A3B-4layer bash examples/train/qwen4/run_gsm8k_qwen4_bit_exact_1gpu.sh

: "${MODEL_PATH:?Set MODEL_PATH to a Qwen4 checkpoint}"
: "${DATA_DIR:="$HOME/data/gsm8k"}"

export VLLM_BATCH_INVARIANT=1
ENGINE_INIT_KWARGS='{"max_model_len": 2048, "kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}}'

python -m skyrl.train.entrypoints.main_base \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.strategy=megatron \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.policy_loss_type=regular \
  trainer.algorithm.loss_reduction=sequence_mean \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=1 \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 \
  trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=1 \
  trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.mtp_num_layers=0 \
  trainer.policy.megatron_config.transformer_config_kwargs.qwen4_bit_exact=true \
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=false \
  trainer.policy.optimizer_config.lr=1e-6 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.remove_microbatch_padding=true \
  trainer.fused_lm_head_logprob=true \
  trainer.fused_lm_head_logprob_backend=vllm_bit_exact \
  trainer.max_tokens_per_microbatch=4096 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size=8 \
  trainer.policy_mini_batch_size=8 \
  trainer.update_epochs_per_batch=1 \
  trainer.epochs=1 \
  trainer.max_training_steps=2 \
  trainer.max_prompt_length=512 \
  trainer.eval_before_train=false \
  trainer.eval_interval=-1 \
  trainer.ckpt_interval=-1 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.num_engines=1 \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.gpu_memory_utilization=0.5 \
  generator.inference_engine.enable_prefix_caching=false \
  generator.inference_engine.engine_init_kwargs="$ENGINE_INIT_KWARGS" \
  generator.sampling_params.max_generate_length=512 \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.additional_kwargs.min_tokens=0 \
  generator.batched=true \
  generator.n_samples_per_prompt=4 \
  environment.env_class=gsm8k \
  trainer.logger=console \
  trainer.project_name=qwen4_bit_exact \
  trainer.run_name=qwen4_bit_exact_gsm8k \
  "$@"

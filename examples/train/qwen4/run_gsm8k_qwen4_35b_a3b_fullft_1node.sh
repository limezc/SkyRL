set -x

# Colocated GRPO for Qwen4-35B-A3B (HF qwen4_moe, 35B MoE / 3B active) on GSM8K with Megatron, full
# fine-tuning, BF16. One node of 8xB200. Stops after MAX_TRAINING_STEPS.
# LoRA: run_gsm8k_qwen4_35b_a3b_lora_1node.sh.
#
#   uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
#   export WANDB_API_KEY=<your_key_here>   # or LOGGER=console
#   MODEL_PATH=/path/to/Qwen4-35B-A3B bash examples/train/qwen4/run_gsm8k_qwen4_35b_a3b_fullft_1node.sh
#
# Qwen4 is the Qwen3.8-Flash-Next (qwen4_exp) architecture at a smaller size, and runs on the same
# Megatron implementation (skyrl/backends/skyrl_train/patches/megatron/qwen4_exp), with its limits:
#   - CP=PP=1, TP=1 (TP=2 runs with sequence parallelism); scale is expert parallelism. EP also
#     row-shards the frozen PLE n-gram table (kept in pinned host memory).
#   - Text only (language_model_only) and packed sequences (remove_microbatch_padding).
#   - Sequences must stay within the QSA indexer budget (2048 + 3 tokens), where the indexer selects
#     every key and attention is exactly dense; longer packed sequences take the sparse path. Hence the
#     512 + 1024 length caps.
#   - MTP is not trained (mtp_num_layers=0).
#   - The PLE n-gram table is frozen: never trained, never weight-synced (vLLM keeps it across sleep).
#     Full FT trains (and syncs) everything else, including the PLE projections/norms/conv and the
#     hyper-connections; the QSA indexer weights stay frozen.
#
# Tool calling through vLLM's OpenAI chat endpoint (e.g. agent harnesses sending `tools`). SkyRL's own
# multi-turn generator needs none of this: it renders with Qwen4's tokenizer directly and its envs parse
# their own tags. Two settings:
#   - A chat template. Qwen4's tokenizer renders in Python (encoding_qwen4.py) and ships no Jinja
#     template, and vLLM rejects a request with `tools` (ChatTemplateResolutionError) unless it finds
#     one. Point it at the model's tokenizer-compat/chat_template.jinja (a local path): vLLM only
#     resolves it, and Qwen4's apply_chat_template ignores it and renders with its own encoder (checked:
#     token-identical to the encoder, tools and tool results included).
#   - A tool-call parser. Qwen4 emits Qwen3-Coder-style XML tool calls
#     (<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>), which
#     the pinned vLLM parses with `qwen3_coder` (or `qwen3_xml`); it has no `qwen4` parser, and `hermes`
#     (JSON tool calls) finds none.
#   generator.inference_engine.engine_init_kwargs.chat_template=/local/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja
#   generator.inference_engine.engine_init_kwargs.enable_auto_tool_choice=true
#   generator.inference_engine.engine_init_kwargs.tool_call_parser=qwen3_coder
# skycap's token mode needs a Qwen4 renderer in the `renderers` library, which it does not have yet; its
# qwen3.8 renderer is no stand-in (different system prompt and tool preamble).

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen4-35B-A3B}"
DATA_DIR="${DATA_DIR:-$HOME/data/gsm8k}"
LOGGER="${LOGGER:-wandb}"

NUM_NODES=1
NUM_GPUS_PER_NODE=8
NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-4}"
INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE="${INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE:-2}"

MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=1024
INFERENCE_ENGINE_MAX_MODEL_LEN=2048

MAX_TRAINING_STEPS="${MAX_TRAINING_STEPS:-30}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-32}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
MAX_TOKENS_PER_MICROBATCH=4096
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"

MEGATRON_TP="${MEGATRON_TP:-1}"
MEGATRON_PP=1
MEGATRON_CP=1
MEGATRON_EP="${MEGATRON_EP:-8}"
MEGATRON_ETP=1

# Memory (per GPU): EP8 shards the experts over the 8 GPUs (expert-DP 1) and the distributed optimizer
# shards the dense state over 8. The optimizer stays on the GPU: bf16 weights ~12 GB + bf16 grads ~12 GB
# (grad_reduce_in_fp32=false) + FP32 masters and Adam moments ~52 GB. Colocated with vLLM: SkyRL offloads
# the trainer's weights, grads and optimizer state to the host while vLLM generates.
LR=1e-6

# vLLM's custom all-reduce registers CUDA-graph buffers over CUDA IPC, which fails on sleep mode's cumem
# allocator (colocate_all=true, TP>1) at engine start.
ENGINE_INIT_KWARGS='{"max_model_len": '"$INFERENCE_ENGINE_MAX_MODEL_LEN"', "disable_custom_all_reduce": true}'
RUN_NAME="${RUN_NAME:-qwen4_35b_a3b_gsm8k_fullft_ep${MEGATRON_EP}}"
# fla's TileLang GDN backward aborts on Blackwell; default to Triton.
export FLA_TILELANG="${FLA_TILELANG:-0}"
# A cold node JIT-builds flashinfer kernels at vLLM startup (~10 min), past the 600 s health-wait default.
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S="${SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S:-1800}"
# Otherwise redirect_actor_output_to_file() swallows vLLM's errors.
export SKYRL_DUMP_INFRA_LOG_TO_STDOUT=1

uv run --isolated --extra megatron -m skyrl.train.entrypoints.main_base \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.strategy=megatron \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.loss_reduction="sequence_mean" \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_nodes=$NUM_NODES \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS_PER_NODE \
  trainer.policy.megatron_config.tensor_model_parallel_size=$MEGATRON_TP \
  trainer.policy.megatron_config.pipeline_model_parallel_size=$MEGATRON_PP \
  trainer.policy.megatron_config.context_parallel_size=$MEGATRON_CP \
  trainer.policy.megatron_config.expert_model_parallel_size=$MEGATRON_EP \
  trainer.policy.megatron_config.expert_tensor_parallel_size=$MEGATRON_ETP \
  trainer.policy.megatron_config.mtp_num_layers=0 \
  trainer.policy.megatron_config.moe_token_dispatcher_type="alltoall" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity="full" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_method="uniform" \
  trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=1 \
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=false \
  trainer.policy.optimizer_config.lr=$LR \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  trainer.remove_microbatch_padding=true \
  trainer.use_expandable_segments=true \
  trainer.fused_lm_head_logprob=true \
  trainer.max_tokens_per_microbatch=$MAX_TOKENS_PER_MICROBATCH \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.policy_mini_batch_size=$MINI_BATCH_SIZE \
  trainer.update_epochs_per_batch=1 \
  trainer.epochs=1 \
  trainer.max_training_steps=$MAX_TRAINING_STEPS \
  trainer.max_prompt_length=$MAX_PROMPT_LENGTH \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.ckpt_interval=-1 \
  trainer.resume_mode=null \
  trainer.ckpt_path="$HOME/ckpts/$RUN_NAME" \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.distributed_executor_backend="mp" \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=$INFERENCE_ENGINE_TENSOR_PARALLEL_SIZE \
  generator.inference_engine.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION \
  generator.inference_engine.max_num_seqs=512 \
  generator.inference_engine.engine_init_kwargs="$ENGINE_INIT_KWARGS" \
  generator.sampling_params.max_generate_length=$MAX_RESPONSE_LENGTH \
  generator.batched=true \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  environment.env_class=gsm8k \
  trainer.logger="$LOGGER" \
  trainer.project_name="qwen4_35b_a3b_gsm8k" \
  trainer.run_name="$RUN_NAME" \
  "$@"

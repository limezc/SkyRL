# Qwen4 batch-invariant vLLM kernels (patch for vLLM v0.36.0rc0)

`vllm-v0.36.0rc0-qwen4-bit-exact.patch` makes vLLM's Qwen4-35B-A3B path batch invariant under
`VLLM_BATCH_INVARIANT=1`: a token's logprob does not depend on the batch, on prefill vs decode, or on
chunking. SkyRL does not apply the patch yet.

An engine may spread over GPUs with data and expert parallel (`data_parallel_size`, `expert_parallel_size`), not
with tensor or pipeline parallel. Under `VLLM_BATCH_INVARIANT=1` the patch makes the expert-parallel combine (the
`allgather_reducescatter` backend) add each token's per-rank partial MoE outputs in ascending rank order in FP32. The
engine's bits then depend on its expert parallel size, and the trainer reproduces them for that size
(`qwen4_bit_exact_engine_ep_size`, copied from `generator.inference_engine.expert_parallel_size`).

Bit-exactness needs the NVFP4 KV cache and the FP8 indexer cache (`--kv-cache-dtype nvfp4
--attention-config.indexer_kv_dtype fp8`). With a BF16 KV cache, `qwen4_exp/nvidia/qsa.py` attends with a Triton kernel
for decode and FlashInfer for prefill, and the two differ. Stock v0.36.0rc0 refuses `VLLM_BATCH_INVARIANT=1` for Qwen4
(`RuntimeError: VLLM batch_invariant mode is not supported for PLE_SHORT_CONV_ATTN`).

## GPU results (8x B200, 2026-12-18, 4-layer Qwen4-35B-A3B slice, TP1, `VLLM_BATCH_INVARIANT=1`)

64 sampled sequences, about 500 prompt and 1024 response tokens each. A token counts as a mismatch when its FP32
logprob differs in any bit.

| KV cache | decode vs prefill | prefill, concurrency 1 vs 32 |
|---|---|---|
| BF16 | 64,599 / 64,672 (first differing module: layer 3 attention core) | 0 / 64,672 |
| NVFP4 + FP8 indexer | 0 / 65,008 | 0 / 65,008 |
| BF16, patch applied, `VLLM_BATCH_INVARIANT=0` | 64,669 / 64,672 | 62,958 / 64,672 |

Trainer against engine, same slice and date: SkyRL's Megatron trainer with `qwen4_bit_exact=true` (TP = EP = 1), one
TP1 engine, NVFP4 KV cache, `min_tokens=0`, 32 sequences of 512 response tokens per step.

| step | bit mismatches | note |
|---|---|---|
| 1 | 0 / 16,384 | weight sync before the first rollout |
| 2 | 0 / 16,370 | the gradient was 0 (the slice earns no reward), so the weights did not change |

With SkyRL's default `min_tokens=1` the first response token of each sequence differs by 1 to 2 ulp (28 / 16,381).

With an entropy bonus (`entropy_loss_coef=0.01`, lr 1e-4) the weights change between steps (grad norm 0.049,
0.0033, 0.0024), and three steps give 0 / 16,384 each.

Full Qwen4-35B-A3B, engine only, one B200, TP1, NVFP4 KV cache, 64 sequences. Decode vs prefill and prefill at
concurrency 1 vs 32 give the same count in every row.

| arm | bit mismatches | tok/s |
|---|---|---|
| prefix caching off | 0 / 57,737 | 3,849 |
| prefix caching on | 0 / 57,737 | 3,846 |
| MTP-3 (`index_share_for_mtp_iteration`) | 0 / 61,306 | 5,198 |
| prefix caching off, `VLLM_BATCH_INVARIANT=0` | 56,564 / 57,967 | 5,158 |

Full Qwen4-35B-A3B, trainer against engine, forward only (`trainer.policy.inference_only_init=true`, one B200 for
the trainer and one for the engine, weight sync before the rollout): 0 / 8,430. Peak memory was 157 GB on the trainer
GPU and 145 GB on the engine GPU.

Full fine-tuning of the 40-layer model does not fit one B200 at TP = EP = 1: Megatron's parameter and gradient
buffers alone need more than 180 GB.

### LoRA (4-layer slice, rank 16, 4 training steps, entropy bonus so that the adapter moves)

| mode | trainer vs engine, bit mismatches per step |
|---|---|
| merged (`merge_lora=true`, all-linear targets incl. routed experts) | 0 / 16,384, 0 / 16,370, 0 / 16,384, 0 / 16,130 |
| per request (`merge_lora=false`, in-memory adapter sync) | 0 / 16,384, 0 / 16,384, 0 / 16,384, 0 / 16,124 |

Full Qwen4-35B-A3B, per-request LoRA training (one B200 for the trainer, one for the engine, 3 GSM8K steps):
0 / 8,481, 0 / 8,289 and 0 / 5,719. The trainer GPU peaks at 85 GB, and a step takes 25 to 35 s (sync 0.31 s).

Full-model rollout throughput with LoRA, one B200, no MTP: 3,849 tok/s with LoRA off, 3,806 tok/s for base
requests on a LoRA engine, 3,315 tok/s for adapter requests. All three give 0 mismatches.

Per-request mode needs the engine's wrappers limited to the adapted modules
(`engine_init_kwargs.lora_target_modules`: `q_proj k_proj v_proj o_proj in_proj_qkv in_proj_z in_proj_b in_proj_a
out_proj gate_proj up_proj down_proj`) and no adapter on the routed experts (trainer targets: `linear_qkv linear_proj
in_proj out_proj *.shared_experts.linear_fc1 *.shared_experts.linear_fc2`). With that list the MoE stays on
`TrtLlmBf16ExpertsMonolithic`, and on the engine alone (random rank-16 adapters, 64 sequences):

- adapter requests, base requests and a mixed batch each give 0 mismatches (decode vs prefill, concurrency 1 vs 32);
- requests in a mixed batch have the bits they have in a batch of their own kind;
- base requests have the bits of an engine started without LoRA.

With `experts` in `lora_target_modules` the MoE moves to `TritonExperts` with `FusedMoEWithLoRA`. That engine is
also self-consistent (0 mismatches), but its base path differs from the engine without LoRA, and the trainer does
not mirror it.

## Source

- https://github.com/vllm-project/zero-mismatch-rl, branch `vllm/qwen4-35b-a3b`, commit `6ec3346961`
  (Apache-2.0). That branch reports `0 / 682,536` rollout/trainer logprob bit mismatches on 8x GB200.
- The branch's base is not a public vLLM revision, so the changes are ported to the pinned
  `v0.36.0rc0` (`86057816a9`). The port is one commit on that tag.
- Two changes on top of the port. The GDN chunk buffer pool has one buffer per request slot
  (`max_num_seqs`); see "Concurrency". Speculative decode rows and ordinary decode rows have separate
  decode plan buffers: with one shared set, a step that holds both kinds gives every GDN layer after
  the first the plan of the wrong rows. The second change has no GPU run yet.
- The patched tree is the branch `qwen4-bit-exact-on-v0.36.0rc0` of https://github.com/xinyuangui2/vllm
  (`61a498a`). The patch file here is `git diff v0.36.0rc0` of that branch. Change the branch first,
  then regenerate the patch file.

## Concurrency

The chunk-form GDN decode keeps one buffer per request in a pool, and its allocator never releases a
buffer. The source sizes the pool at 128. An engine that has used more than 128 request slots then
takes the buffer of a live request, and that request's decode output is wrong (garbage tokens,
non-finite logprobs). Measured on the full model, one engine, 256 concurrent requests: about
106,000 to 120,000 mismatching tokens per run with the pool of 128, and 0 with a pool of 512.

This patch sizes the pool from `max_num_seqs`. `VLLM_BI_GDN_CHUNK_POOL_SIZE` can raise the pool
size, not lower it. Engine warmup uses every request slot, so with the pool of 128 an engine with
`max_num_seqs` above 128 gives wrong decode output from its first requests on.

Measured with this patch on the full model, one engine per row, 0 mismatches and 0 non-finite
logprobs in every phase:

| engine | phases (concurrent requests) |
|---|---|
| `max_num_seqs=512` | 16, 256, 64, 256, 512, 16, then 6 rounds of 128 with staggered arrival |
| `max_num_seqs=128` | 16, 256 at once (the scheduler queues the excess), 6 rounds of 128, 16 |
| `max_num_seqs=256`, per-request LoRA | 16, 256, 64, 256 |

A buffer costs about 96 MiB over the 30 GDN layers. vLLM's memory profiling does not count the pool,
so the pool takes memory that the KV cache would use. Set `max_num_seqs` to the number of
concurrent requests that the engine must serve.

| `max_num_seqs` | KV cache at `gpu_memory_utilization=0.85` on one B200 |
|---|---|
| 128 | 1,316,864 tokens (69.2 GiB) |
| 256 (LoRA engine) | 1,062,684 tokens (55.9 GiB) |
| 512 | 615,082 tokens (32.3 GiB) |
| 1024 (SkyRL's default) | The engine runs out of GPU memory during warmup. |

## Contents

- 6 new files: `cublaslt_bi_cuda.py` (fixed-tree GEMM), `bi_hc_down_silu_cuda.py` + `.cu` (gated
  residual), `bi_qsa_topk_cuda.py` (deterministic top-k), `gdn_bi_cuda.py` and `gdn_bi_chunk_cuda.py`
  (chunk-form GDN prefill and decode replay, SM100 only).
- 15 modified files. Git merges 11 without conflict. Four need manual resolution:

| file | resolution |
|---|---|
| `qwen_gdn_linear_attn.py` (7 regions) | Keeps the v0.36.0rc0 structure and adds the chunk-form GDN paths. Speculative decoding under `VLLM_BATCH_INVARIANT=1` is allowed only with the SM100 chunk-form kernels; upstream rejects it everywhere. |
| `trtllm_bf16_moe.py` | Keeps both static methods. |
| `qsa.py` | Keeps v0.36.0rc0: it has no CAKE small-batch decode branch for the source's guard. |
| `layernorm_guard.py` | Keeps the source's 8 rows per block under batch-invariant mode (upstream: 1). |

## Apply

uv hardlinks installed files to its cache by default, so patching an environment in place also patches uv's cache
and every other environment that shares those files. Build a separate environment with copied files, then patch it:

```bash
UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=<env> uv sync --frozen --extra megatron --extra dev
patch -p1 -d <env>/lib/python3.12/site-packages --dry-run < vllm-v0.36.0rc0-qwen4-bit-exact.patch
patch -p1 -d <env>/lib/python3.12/site-packages < vllm-v0.36.0rc0-qwen4-bit-exact.patch
```

The new CUDA sources compile at first use and need `nvcc`.

## Checks run (CPU only)

- The patch applies to the installed `vllm==0.36.0rc0` wheel without fuzz:
  `patch -p1 -d <site-packages> --dry-run < vllm-v0.36.0rc0-qwen4-bit-exact.patch`.
- Every patched file compiles, every `vllm` import in it resolves, and it has no undefined names.
- 19 of the 20 patched Python modules import on CPU. `vllm.models.qwen4_exp.nvidia.qsa` fails with the
  same circular import as the unpatched wheel when it is imported before its package.

## Remove

Delete this folder when vLLM carries these kernels, or when SkyRL pins a vLLM build that includes them.

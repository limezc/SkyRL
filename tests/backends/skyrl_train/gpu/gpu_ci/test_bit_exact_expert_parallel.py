"""GPU tests: the bit-exact MoE under expert parallel (EP) gives the bits of one GPU with all experts.

Each process is one EP rank on its own GPU, with its own token count. Qwen4-35B-A3B's MoE shapes, sm_100,
patched vLLM. Run alone, so that ``VLLM_BATCH_INVARIANT`` is set before vLLM is imported:
VLLM_BATCH_INVARIANT=1 uv run --no-sync pytest tests/backends/skyrl_train/gpu/gpu_ci/test_bit_exact_expert_parallel.py
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10
    or os.environ.get("VLLM_BATCH_INVARIANT") != "1",
    reason="needs sm_100 (B200/B300) and VLLM_BATCH_INVARIANT=1",
)
pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.bi_hc_down_silu_cuda", reason="needs the patched vLLM")

C, EXPERTS, TOP_K, MOE_DIM, SHARED_DIM = 2048, 256, 8, 512, 512
# Token counts of the ranks: a one-token rank, a rank with no token of a whole 128-row tile, and larger ones.
COUNTS = (700, 1, 333, 64, 1100, 65, 2, 517)


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _weights():
    return [
        _randn(EXPERTS, C, seed=40, scale=0.05),
        _randn(EXPERTS, 2 * MOE_DIM, C, seed=41, scale=0.02),
        _randn(EXPERTS, C, MOE_DIM, seed=42, scale=0.02),
        _randn(SHARED_DIM, C, seed=43, scale=0.02),
        _randn(SHARED_DIM, C, seed=44, scale=0.02),
        _randn(C, SHARED_DIM, seed=45, scale=0.02),
        _randn(1, C, seed=46, scale=0.02),
    ]


def _worker(rank, world, init_file, frozen, engine_ep=1):
    import torch.distributed as dist

    from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops
    from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (
        init_vllm_batch_invariance,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world)
    init_vllm_batch_invariance()
    counts = COUNTS[:world]
    start, count = sum(counts[:rank]), counts[rank]
    total = sum(counts)
    x_all = _randn(total, C, seed=0)
    grad_all = _randn(total, 2 * C + 1, seed=1, scale=0.01)  # routed, shared, shared_gate
    per_rank = EXPERTS // world
    local = slice(rank * per_rank, (rank + 1) * per_rank)

    # One GPU, all experts, all tokens.
    full_w = [w.requires_grad_(not (frozen and i in (1, 2))) for i, w in enumerate(_weights())]
    x_full = x_all.clone().requires_grad_()
    out_full = torch.cat(ops.moe_op(x_full, *full_w, top_k=TOP_K, engine_ep_size=engine_ep), dim=-1)
    out_full.float().backward(grad_all.float())

    # EP: this rank's tokens and experts.
    ep_w = [w.detach()[local].clone() if i in (1, 2) else w.detach().clone() for i, w in enumerate(full_w)]
    ep_w = [w.requires_grad_(not (frozen and i in (1, 2))) for i, w in enumerate(ep_w)]
    kwargs = {}
    if frozen:
        w13, w2 = ep_w[1], ep_w[2]
        kwargs["frozen_experts"] = ops.FrozenExperts(ops.moe_block_layout(w13, w2), lambda: (w13, w2))
        args = [ep_w[0], None, None, *ep_w[3:]]
    else:
        args = ep_w
    x = x_all[start : start + count].clone().requires_grad_()
    out = torch.cat(
        ops.moe_op(x, *args, top_k=TOP_K, ep_group=dist.group.WORLD, engine_ep_size=engine_ep, **kwargs), dim=-1
    )
    out.float().backward(grad_all[start : start + count].float())

    assert torch.equal(out, out_full[start : start + count]), (rank, (out != out_full[start : start + count]).sum())

    # The gradients come from a reference that sums in another order: close, not equal.
    def close(a, b, name):
        cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
        assert cos > 0.9999, (rank, name, float(cos))

    close(x.grad, x_full.grad[start : start + count], "x")
    router_grad = ep_w[0].grad.float()
    dist.all_reduce(router_grad)
    close(router_grad, full_w[0].grad, "router")
    if not frozen:
        close(ep_w[1].grad, full_w[1].grad[local], "gate_up")
        close(ep_w[2].grad, full_w[2].grad[local], "down")
    for i in range(3, 7):
        # The shared expert sees only this rank's tokens; data parallel sums the ranks.
        g = ep_w[i].grad.float()
        dist.all_reduce(g)
        close(g, full_w[i].grad, f"shared {i}")
    dist.destroy_process_group()


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_expert_parallel_matches_one_gpu(world, frozen, tmp_path):
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(world, str(tmp_path / "init"), frozen), nprocs=world)


@pytest.mark.parametrize("world, engine_ep", [(2, 8), (4, 2), (8, 8)])
def test_expert_parallel_trainer_reproduces_an_expert_parallel_engine(world, engine_ep, tmp_path):
    """Trainer EP and engine EP are independent: any trainer EP gives the one-GPU result of the engine's EP."""
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(world, str(tmp_path / "init"), False, engine_ep), nprocs=world)


def _engine_ep_routed(x, weights, engine_ep):
    """The routed MoE output of a vLLM engine at expert parallel ``engine_ep``, on one GPU: every engine rank runs
    the kernel on all tokens with its own experts and finalizes its pairs, and vLLM's fixed-order kernel adds the
    rank partials in ascending rank order (the batch-invariant reduce-scatter's sum)."""
    import flashinfer
    import triton
    from vllm.model_executor.determinism.batch_invariant import _fixed_order_sum_kernel
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        bi_trtllm_moe_finalize,
        convert_flashinfer_moe_output,
    )
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )

    from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops

    w_router, w13, w2 = weights[:3]
    per_rank = EXPERTS // engine_ep
    logits = ops._vllm_linear(x, w_router)
    partials = []
    for rank in range(engine_ep):
        local = slice(rank * per_rank, (rank + 1) * per_rank)
        w13_block, w2_block = ops.moe_block_layout(w13[local], w2[local])
        out = convert_flashinfer_moe_output(
            flashinfer.fused_moe.trtllm_bf16_moe(
                routing_logits=logits,
                routing_bias=None,
                hidden_states=x,
                gemm1_weights=w13_block,
                gemm2_weights=w2_block,
                num_experts=EXPERTS,
                top_k=TOP_K,
                n_group=None,
                topk_group=None,
                intermediate_size=MOE_DIM,
                local_expert_offset=rank * per_rank,
                local_num_experts=per_rank,
                routed_scaling_factor=None,
                routing_method_type=RoutingMethodType.Renormalize,
                activation_type=activation_to_flashinfer_int(MoEActivation.SILU),
                tune_max_num_tokens=16384,
                do_finalize=False,
            ),
            do_finalize=False,
            num_tokens=x.shape[0],
            top_k=TOP_K,
        )
        partials.append(
            bi_trtllm_moe_finalize(out.gemm2_permuted, out.expert_weights, out.expanded_idx_to_permuted_idx)
        )
    gathered = torch.stack(partials).reshape(engine_ep, -1).contiguous()
    routed = torch.empty_like(partials[0])
    numel = routed.numel()
    _fixed_order_sum_kernel[(triton.cdiv(numel, 1024),)](
        gathered, routed, numel, numel, WORLD_SIZE=engine_ep, BLOCK_SIZE=1024, LARGE=False
    )
    return routed


@pytest.mark.parametrize("engine_ep", [2, 4, 8])
def test_moe_op_reproduces_an_expert_parallel_engine(engine_ep):
    from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops
    from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (
        init_vllm_batch_invariance,
    )

    init_vllm_batch_invariance()
    weights = _weights()
    x = _randn(1100, C, seed=0)
    want = _engine_ep_routed(x, weights, engine_ep)
    routed, _, _ = ops.moe_op(x, *weights, top_k=TOP_K, engine_ep_size=engine_ep)
    assert torch.equal(routed, want), int((routed != want).sum())
    # A DP / EP engine adds the gated shared expert inside its MoE block, in BF16 steps.
    merged = ops.moe_op(x, *weights, top_k=TOP_K, engine_ep_size=engine_ep, merge_shared=True)
    _, shared, gate = ops.moe_op(x, *weights, top_k=TOP_K, engine_ep_size=engine_ep)
    assert torch.equal(merged, torch.nn.functional.sigmoid(gate) * shared + want)
    # The engine's result does depend on its EP size, so the setting matters.
    one, _, _ = ops.moe_op(x, *weights, top_k=TOP_K)
    assert not torch.equal(one, want)
    # Rows do not depend on the batch.
    for m in (1, 33, 512):
        part, _, _ = ops.moe_op(x[200 : 200 + m], *weights, top_k=TOP_K, engine_ep_size=engine_ep)
        assert torch.equal(part, routed[200 : 200 + m]), m

"""GPU tests: the Invariant-kernel gradient references (``native_backward=True``) of the bit-exact GDN and MoE ops.

The forward stays on vLLM's kernels, so the outputs must keep their bits. The gradients must match the PyTorch
references to BF16 precision. Qwen4-35B-A3B's shapes, sm_100, patched vLLM, Invariant-kernel. Run alone, so that
``VLLM_BATCH_INVARIANT`` is set before vLLM is imported:
VLLM_BATCH_INVARIANT=1 uv run --no-sync pytest tests/backends/skyrl_train/gpu/gpu_ci/test_bit_exact_native_backward.py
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
pytest.importorskip("invariant_kernel", reason="needs Invariant-kernel")

from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops  # noqa: E402
from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (  # noqa: E402
    init_vllm_batch_invariance,
)

C, HK, HV, DK, DV, CONV_K = 2048, 16, 32, 128, 128, 4
EXPERTS, TOP_K, MOE_DIM, SHARED_DIM = 256, 8, 512, 512
GDN_GEOMETRY = dict(num_k_heads=HK, head_k_dim=DK, num_v_heads=HV, head_v_dim=DV, eps=1e-6)
LENGTHS = (700, 1, 64, 65, 333, 2048)


@pytest.fixture(scope="module", autouse=True)
def _batch_invariant_mode():
    init_vllm_batch_invariance()


def _randn(*shape, seed, scale=1.0, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(*shape, device=device, generator=g) * scale).bfloat16()


def _cu(lengths, device="cuda"):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device)


def _gdn_weights():
    key_dim, val_dim = HK * DK, HV * DV
    return [
        _randn(2 * key_dim + val_dim, C, seed=10, scale=0.02),
        _randn(val_dim, C, seed=11, scale=0.02),
        _randn(HV, C, seed=12, scale=0.02),
        _randn(HV, C, seed=13, scale=0.02),
        _randn(2 * key_dim + val_dim, 1, CONV_K, seed=14, scale=0.3),
        _randn(HV, seed=15).float(),
        _randn(HV, seed=16).float(),
        _randn(DV, seed=17, scale=0.1) + 1,
        _randn(C, val_dim, seed=18, scale=0.02),
    ]


def _moe_weights(device="cuda"):
    return [
        _randn(EXPERTS, C, seed=40, scale=0.05, device=device),
        _randn(EXPERTS, 2 * MOE_DIM, C, seed=41, scale=0.02, device=device),
        _randn(EXPERTS, C, MOE_DIM, seed=42, scale=0.02, device=device),
        _randn(SHARED_DIM, C, seed=43, scale=0.02, device=device),
        _randn(SHARED_DIM, C, seed=44, scale=0.02, device=device),
        _randn(C, SHARED_DIM, seed=45, scale=0.02, device=device),
        _randn(1, C, seed=46, scale=0.02, device=device),
    ]


def _assert_close_grads(got, want, names, threshold=0.9999):
    for name, a, b in zip(names, got, want):
        if b is None:
            assert a is None or not a.any(), name
            continue
        assert a.isfinite().all(), name
        cosine = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
        assert cosine > threshold, (name, float(cosine))


def _run(op, x, weights, grad, **kwargs):
    x = x.clone().requires_grad_()
    weights = [w.clone().requires_grad_() for w in weights]
    out = op(x, *weights, **kwargs)
    flat = torch.cat(out, dim=-1) if isinstance(out, tuple) else out
    grads = torch.autograd.grad(flat, (x, *weights), grad(flat), allow_unused=True)
    return flat.detach(), grads


def test_gdn_native_backward_keeps_the_forward_and_matches_the_gradients():
    weights = _gdn_weights()
    x = _randn(sum(LENGTHS), C, seed=0)
    cu = _cu(LENGTHS)

    def gdn(inp, *w, **kwargs):
        return ops.gdn_op(inp, *w, cu, **GDN_GEOMETRY, **kwargs)

    def grad(out):
        return _randn(*out.shape, seed=1)

    out_ref, g_ref = _run(gdn, x, weights, grad)
    out_nat, g_nat = _run(gdn, x, weights, grad, native_backward=True)
    assert torch.equal(out_nat, out_ref)
    names = ["x", "w_qkv", "w_z", "w_b", "w_a", "w_conv", "a_log", "dt_bias", "w_norm", "w_out"]
    _assert_close_grads(g_nat, g_ref, names)


def test_moe_native_backward_keeps_the_forward_and_matches_the_gradients():
    weights = _moe_weights()
    x = _randn(3000, C, seed=0)

    def grad(out):
        return _randn(*out.shape, seed=1)

    out_ref, g_ref = _run(ops.moe_op, x, weights, grad, top_k=TOP_K)
    out_nat, g_nat = _run(ops.moe_op, x, weights, grad, top_k=TOP_K, native_backward=True)
    assert torch.equal(out_nat, out_ref)
    names = ["x", "w_router", "w_gate_up", "w_down", "w_shared_gate", "w_shared_up", "w_shared_down", "w_seg"]
    _assert_close_grads(g_nat, g_ref, names)


def _ep_worker(rank, world, init_file):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world)
    init_vllm_batch_invariance()
    counts = [700 + 37 * r for r in range(world)]
    x_all = _randn(sum(counts), C, seed=0)
    grad_all = _randn(sum(counts), 2 * C + 1, seed=1)
    start = sum(counts[:rank])
    x = x_all[start : start + counts[rank]]
    weights = _moe_weights()
    local = EXPERTS // world
    shard = [
        weights[0],
        weights[1][rank * local : (rank + 1) * local],
        weights[2][rank * local : (rank + 1) * local],
        *weights[3:],
    ]

    def grad(out):
        return grad_all[start : start + counts[rank]]

    group = dist.group.WORLD
    out_ref, g_ref = _run(ops.moe_op, x, shard, grad, top_k=TOP_K, ep_group=group)
    out_nat, g_nat = _run(ops.moe_op, x, shard, grad, top_k=TOP_K, ep_group=group, native_backward=True)
    assert torch.equal(out_nat, out_ref), rank
    # Each rank's router gradient covers other (token, expert) pairs in the two references: the PyTorch one
    # runs this rank's experts on all tokens, Invariant-kernel's all experts on this rank's tokens. Data parallel
    # sums the router gradient over the ranks; compare the sums.
    g_ref, g_nat = list(g_ref), list(g_nat)
    for grads in (g_ref, g_nat):
        grads[1] = grads[1].float()
        dist.all_reduce(grads[1])
    names = ["x", "w_router", "w_gate_up", "w_down", "w_shared_gate", "w_shared_up", "w_shared_down", "w_seg"]
    _assert_close_grads(g_nat, g_ref, names)
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_moe_native_backward_under_expert_parallel(world, tmp_path):
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_ep_worker, args=(world, str(tmp_path / "init")), nprocs=world)

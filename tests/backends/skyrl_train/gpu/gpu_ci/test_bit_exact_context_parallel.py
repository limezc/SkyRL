"""GPU tests: the bit-exact GDN and sparse-attention ops under context parallel (CP) give the bits of one GPU
with whole sequences.

Each process is one CP rank on its own GPU and holds its zigzag chunks of every sequence, as megatron-core splits
them. Both ops split their heads over the ranks (see ``kernels/bit_exact/context_parallel.py``). Qwen4-35B-A3B's
shapes, sm_100, patched vLLM. Run alone, so that ``VLLM_BATCH_INVARIANT`` is set before vLLM is imported:
VLLM_BATCH_INVARIANT=1 uv run --no-sync pytest tests/backends/skyrl_train/gpu/gpu_ci/test_bit_exact_context_parallel.py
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
pytest.importorskip("megatron.core", reason="requires the megatron extra")

C, HK, HV, DK, DV, CONV_K = 2048, 16, 32, 128, 128, 4
GEOMETRY = dict(num_k_heads=HK, head_k_dim=DK, num_v_heads=HV, head_v_dim=DV, eps=1e-6)


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _weights():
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


def _worker(rank, world, init_file):
    import torch.distributed as dist

    from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops
    from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (
        init_vllm_batch_invariance,
    )
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        CPLayout,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world)
    init_vllm_batch_invariance()
    # Multiples of 2 * CP * 4 (megatron's CP split with QSA's 4-token blocks); one long, one short, one mid.
    unit = 8 * world
    lengths = [unit * 33, unit, unit * 9]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
    layout = CPLayout.build(cu, dist.group.WORLD)
    x_all = _randn(int(cu[-1]), C, seed=0)
    grad_all = _randn(int(cu[-1]), C, seed=1)

    w_one = [w.requires_grad_() for w in _weights()]
    x_one = x_all.clone().requires_grad_()
    out_one = ops.gdn_op(x_one, *w_one, cu, **GEOMETRY)
    out_one.backward(grad_all)

    w_cp = [w.requires_grad_() for w in _weights()]
    x_cp = x_all[layout.positions].clone().requires_grad_()
    out_cp = ops.gdn_op(x_cp, *w_cp, cu, cp_layout=layout, **GEOMETRY)
    out_cp.backward(grad_all[layout.positions])

    want = out_one[layout.positions]
    assert torch.equal(out_cp, want), (rank, int((out_cp != want).sum()))

    def close(a, b, name):
        cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
        assert cos > 0.9999, (rank, name, float(cos))

    close(x_cp.grad, x_one.grad[layout.positions], "x")
    for i, (a, b) in enumerate(zip(w_cp, w_one)):
        g = a.grad.float()
        dist.all_reduce(g)  # data parallel over CP sums the ranks
        close(g, b.grad, f"weight {i}")
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_gdn_under_cp_matches_one_gpu(world, tmp_path):
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(world, str(tmp_path / "init")), nprocs=world)


HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
QSA_GEOMETRY = dict(
    num_heads=HEADS,
    num_kv_heads=KV_HEADS,
    head_dim=HEAD_DIM,
    index_heads=4,
    index_kv_heads=1,
    index_head_dim=128,
    compress_ratio=4,
    indexer_budget=2048,
    mrope_section=(11, 11, 10),
    eps=1e-6,
)


def _qsa_weights():
    return [
        _randn(HEADS * 2 * HEAD_DIM, C, seed=30, scale=0.02),
        _randn(KV_HEADS * HEAD_DIM, C, seed=31, scale=0.02),
        _randn(KV_HEADS * HEAD_DIM, C, seed=32, scale=0.02),
        _randn(5 * 128, C, seed=33, scale=0.02),
        _randn(HEAD_DIM, seed=34, scale=0.1),
        _randn(HEAD_DIM, seed=35, scale=0.1),
        _randn(128, seed=36, scale=0.1),
        _randn(128, seed=37, scale=0.1),
        _randn(C, HEADS * HEAD_DIM, seed=38, scale=0.02),
    ]


def _qsa_worker(rank, world, init_file):
    import torch.distributed as dist

    from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops
    from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (
        init_vllm_batch_invariance,
    )
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        CPLayout,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world)
    init_vllm_batch_invariance()
    unit = 8 * world
    # One sequence longer than the indexer budget (sparse), one short, one mid (dense).
    lengths = [unit * -(-2500 // unit), unit, unit * 9]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
    positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    layout = CPLayout.build(cu, dist.group.WORLD)
    cos_sin = ops.rope_cos_sin_cache(65536, HEAD_DIM // 4, 1e7, torch.device("cuda"))
    x_all = _randn(int(cu[-1]), C, seed=0)
    grad_all = _randn(int(cu[-1]), C, seed=1)

    w_one = [w.requires_grad_() for w in _qsa_weights()]
    x_one = x_all.clone().requires_grad_()
    out_one = ops.qsa_op(x_one, *w_one, positions, cu, cos_sin, **QSA_GEOMETRY)
    out_one.backward(grad_all)

    w_cp = [w.requires_grad_() for w in _qsa_weights()]
    x_cp = x_all[layout.positions].clone().requires_grad_()
    out_cp = ops.qsa_op(x_cp, *w_cp, positions, cu, cos_sin, cp_layout=layout, **QSA_GEOMETRY)
    out_cp.backward(grad_all[layout.positions])

    want = out_one[layout.positions]
    assert torch.equal(out_cp, want), (rank, int((out_cp != want).sum()))

    def close(a, b, name):
        cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
        assert cos > 0.9999, (rank, name, float(cos))

    close(x_cp.grad, x_one.grad[layout.positions], "x")
    for i, (a, b) in enumerate(zip(w_cp, w_one)):
        if b.grad is None or not b.grad.any():  # the indexer weights only choose blocks
            continue
        g = a.grad.float()
        dist.all_reduce(g)  # data parallel over CP sums the ranks
        close(g, b.grad, f"weight {i}")
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_sparse_attention_under_cp_matches_one_gpu(world, tmp_path):
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_qsa_worker, args=(world, str(tmp_path / "init")), nprocs=world)

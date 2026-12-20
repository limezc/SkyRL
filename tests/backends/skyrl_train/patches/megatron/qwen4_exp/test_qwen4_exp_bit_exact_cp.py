"""Gradient references of the bit-exact ops under context parallel (CP), on gloo processes (CPU, fp32).

Each process is one CP rank holding its zigzag chunks of a packed stream, as megatron-core splits it. The CP
reference on each rank must give the rows and gradients of the one-rank reference.
"""

import pytest
import torch

pytest.importorskip("megatron.core", reason="requires the megatron extra")

from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops  # noqa: E402

C, HK, HV, DK, DV, CONV_K, RANK = 32, 4, 8, 8, 8, 4, 2


def _init(rank, world_size, init_file):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    return dist


def _gdn_inputs(total):
    g = torch.Generator().manual_seed(0)

    def randn(*shape, scale=0.3):
        return torch.randn(*shape, generator=g) * scale

    qkv = 2 * HK * DK + HV * DV
    weights = [
        randn(qkv, C),
        randn(HV * DV, C),
        randn(HV, C),
        randn(HV, C),
        randn(qkv, 1, CONV_K),
        randn(HV),
        randn(HV),
        1 + randn(DV),
        randn(C, HV * DV),
    ]
    lora = {
        "qkvz": ops.LoRAFactors((randn(RANK, C), randn(RANK, C)), (randn(qkv, RANK), randn(HV * DV, RANK)), 2.0),
        "ba": ops.LoRAFactors((randn(RANK, C), randn(RANK, C)), (randn(HV, RANK), randn(HV, RANK)), 2.0),
        "out": ops.LoRAFactors((randn(RANK, HV * DV),), (randn(C, RANK),), 2.0),
    }
    return randn(total, C, scale=1.0), weights, lora, randn(total, C, scale=1.0)


def _leaves(weights, lora):
    """Fresh leaf copies that need gradients, and the LoRA mapping rebuilt on them."""
    w = [t.clone().requires_grad_() for t in weights]
    lo = {
        k: ops.LoRAFactors(
            tuple(a.clone().requires_grad_() for a in f.a), tuple(b.clone().requires_grad_() for b in f.b), f.scaling
        )
        for k, f in lora.items()
    }
    return w, lo


def _grads(w, lo):
    return [t.grad for t in w] + [t.grad for k in sorted(lo) for t in (*lo[k].a, *lo[k].b)]


def _gdn_worker(rank, world_size, init_file):
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        CPLayout,
    )

    dist = _init(rank, world_size, init_file)
    lengths = [16, 8, 24]  # multiples of 2 * CP for CP = 2 and 4
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    layout = CPLayout.build(cu, dist.group.WORLD)
    x, weights, lora, grad = _gdn_inputs(int(cu[-1]))
    geometry = dict(num_k_heads=HK, head_k_dim=DK, num_v_heads=HV, head_v_dim=DV, eps=1e-6)

    w_full, lo_full = _leaves(weights, lora)
    x_full = x.clone().requires_grad_()
    out_full = ops.gdn_reference(x_full, *w_full, cu, lora=lo_full, **geometry)
    out_full.backward(grad)

    w_cp, lo_cp = _leaves(weights, lora)
    x_cp = x[layout.positions].clone().requires_grad_()
    out_cp = ops.gdn_reference_cp(x_cp, *w_cp, cu, layout, lora=lo_cp, **geometry)
    out_cp.backward(grad[layout.positions])

    torch.testing.assert_close(out_cp, out_full[layout.positions].detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_cp.grad, x_full.grad[layout.positions], rtol=1e-4, atol=1e-4)
    # Each rank holds the weight gradient of its own heads; data parallel over CP sums the ranks.
    for i, (g_cp, g_full) in enumerate(zip(_grads(w_cp, lo_cp), _grads(w_full, lo_full))):
        g_cp = g_cp.clone()
        dist.all_reduce(g_cp)
        torch.testing.assert_close(g_cp, g_full, rtol=1e-4, atol=1e-4, msg=lambda m, i=i: f"tensor {i}: {m}")


@pytest.mark.parametrize("cp", [2, 4])
def test_gdn_reference_under_cp_matches_one_rank(cp, tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_gdn_worker, args=(cp, str(tmp_path / "init")), nprocs=cp)


QH, QKV, QD, ROTARY, RATIO, BUDGET = 8, 2, 8, 4, 4, 8


def _qsa_inputs(total):
    g = torch.Generator().manual_seed(1)

    def randn(*shape, scale=0.3):
        return torch.randn(*shape, generator=g) * scale

    weights = [
        randn(QH * 2 * QD, C),
        randn(QKV * QD, C),
        randn(QKV * QD, C),
        1 + randn(QD),
        1 + randn(QD),
        randn(C, QH * QD),
    ]
    lora = {
        "qkv": ops.LoRAFactors(
            (randn(RANK, C), randn(RANK, C), randn(RANK, C)),
            (randn(QH * 2 * QD, RANK), randn(QKV * QD, RANK), randn(QKV * QD, RANK)),
            2.0,
        ),
        "o": ops.LoRAFactors((randn(RANK, QH * QD),), (randn(C, RANK),), 2.0),
    }
    return randn(total, C, scale=1.0), weights, lora, randn(total, C, scale=1.0)


def _latest_blocks(lengths):
    """Each query selects its two latest complete key blocks (``-1`` where it has fewer)."""
    rows = []
    for n in lengths:
        visible = (torch.arange(n) + 1) // RATIO
        picks = torch.stack([visible - 1, visible - 2], dim=1)
        rows.append(torch.where(picks >= 0, picks, -1))
    return torch.cat(rows)


def _qsa_worker(rank, world_size, init_file):
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        CPLayout,
    )

    dist = _init(rank, world_size, init_file)
    lengths = [16, 8, 24]  # sequences longer than BUDGET take the sparse path
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    layout = CPLayout.build(cu, dist.group.WORLD)
    total = int(cu[-1])
    x, weights, lora, grad = _qsa_inputs(total)
    positions = torch.cat([torch.arange(n) for n in lengths])
    cos_sin = ops.rope_cos_sin_cache(64, ROTARY, 10000.0, torch.device("cpu")).float()
    common = (positions, cu, cos_sin, _latest_blocks(lengths))
    geometry = dict(num_heads=QH, num_kv_heads=QKV, head_dim=QD, compress_ratio=RATIO, indexer_budget=BUDGET, eps=1e-6)

    w_full, lo_full = _leaves(weights, lora)
    x_full = x.clone().requires_grad_()
    out_full = ops.qsa_reference(x_full, *w_full, *common, lora=lo_full, **geometry)
    out_full.backward(grad)

    w_cp, lo_cp = _leaves(weights, lora)
    x_cp = x[layout.positions].clone().requires_grad_()
    out_cp = ops.qsa_reference(x_cp, *w_cp, *common, lora=lo_cp, cp_layout=layout, **geometry)
    out_cp.backward(grad[layout.positions])

    torch.testing.assert_close(out_cp, out_full[layout.positions].detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_cp.grad, x_full.grad[layout.positions], rtol=1e-4, atol=1e-4)
    for i, (g_cp, g_full) in enumerate(zip(_grads(w_cp, lo_cp), _grads(w_full, lo_full))):
        g_cp = g_cp.clone()
        dist.all_reduce(g_cp)
        torch.testing.assert_close(g_cp, g_full, rtol=1e-4, atol=1e-4, msg=lambda m, i=i: f"tensor {i}: {m}")


@pytest.mark.parametrize("cp", [2, 4])
def test_qsa_reference_under_cp_matches_one_rank(cp, tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_qsa_worker, args=(cp, str(tmp_path / "init")), nprocs=cp)


def test_qsa_cp_heads_rejects_a_split_across_key_value_heads():
    import types

    layout = types.SimpleNamespace(size=3, rank=0)
    with pytest.raises(ValueError, match="does not split"):
        ops.qsa_cp_heads(QH, QKV, layout)
    assert ops.qsa_cp_heads(QH, QKV, types.SimpleNamespace(size=4, rank=3)) == (2, 1)

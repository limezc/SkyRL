"""GPU tests: the Qwen4 bit-exact ops at Qwen4-35B-A3B's layer shapes (sm_100, patched vLLM).

Needs vLLM v0.36.0rc0 with ``skyrl/backends/skyrl_train/patches/vllm/qwen4_bit_exact/`` applied. Run alone, so
that ``VLLM_BATCH_INVARIANT`` is set before vLLM is imported:
VLLM_BATCH_INVARIANT=1 uv run --no-sync pytest tests/backends/skyrl_train/gpu/gpu_ci/test_bit_exact_qwen4_ops.py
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

from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops  # noqa: E402
from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (  # noqa: E402
    init_vllm_batch_invariance,
)

C, N, RANK, EPS = 2048, 4, 256, 1e-6
HK, HV, DK, DV, CONV_K = 16, 32, 128, 128, 4
PLE_DIM, PLE_K, DILATION = 2048, 4, 3
LENGTHS = (700, 1, 64, 65, 333)  # one-token, chunk-aligned and partial-chunk sequences


@pytest.fixture(scope="module", autouse=True)
def _batch_invariant_mode():
    init_vllm_batch_invariance()


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _cu(lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")


def _assert_sequences_do_not_depend_on_packing(fn, *token_inputs):
    """``fn(*token_inputs, cu_seqlens)`` gives each sequence the bits it gets when it is packed alone."""
    packed = fn(*token_inputs, _cu(LENGTHS))
    start = 0
    for length in LENGTHS:
        alone = fn(*(t[start : start + length] for t in token_inputs), _cu((length,)))
        assert torch.equal(alone, packed[start : start + length]), length
        start += length


def _hc_weights(use_combine=True):
    return (
        _randn(N * C, seed=1, scale=0.1),
        _randn(RANK, N * C, seed=2, scale=0.02),
        _randn(N, N * C, seed=3, scale=0.02) if use_combine else None,
        _randn(N * C, RANK, seed=4, scale=0.02),
    )


def _gdn_weights():
    key_dim, val_dim = HK * DK, HV * DV
    return (
        _randn(2 * key_dim + val_dim, C, seed=10, scale=0.02),
        _randn(val_dim, C, seed=11, scale=0.02),
        _randn(HV, C, seed=12, scale=0.02),
        _randn(HV, C, seed=13, scale=0.02),
        _randn(2 * key_dim + val_dim, 1, CONV_K, seed=14, scale=0.3),
        _randn(HV, seed=15).float(),
        _randn(HV, seed=16).float(),
        _randn(DV, seed=17, scale=0.1) + 1,
        _randn(C, val_dim, seed=18, scale=0.02),
    )


def _ple_weights():
    return (
        _randn(N * C, PLE_DIM, seed=20, scale=0.02),
        _randn(C, PLE_DIM, seed=21, scale=0.02),
        _randn(N * C, seed=22, scale=0.1),
        _randn(N * C, seed=23, scale=0.1),
        _randn(N * C, seed=24, scale=0.1),
        _randn(N * C, 1, PLE_K, seed=25, scale=0.3),
    )


GDN_GEOMETRY = dict(num_k_heads=HK, head_k_dim=DK, num_v_heads=HV, head_v_dim=DV, eps=EPS)


@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_mix_rows_do_not_depend_on_batch_and_match_the_reference(use_combine):
    weights = _hc_weights(use_combine)
    x = _randn(sum(LENGTHS), N * C, seed=0)

    def mixed(t):
        out = ops.hc_mix_op(t, *weights, hc_count=N, eps=EPS)
        return torch.cat(out, dim=-1) if use_combine else out

    full = mixed(x)
    for m in (1, 7, 64):
        assert torch.equal(mixed(x[100 : 100 + m]), full[100 : 100 + m]), m

    ref_mixed, ref_logits = ops.hc_mix_reference(x, weights[0], weights[1], weights[2], weights[3], EPS, N)
    torch.testing.assert_close(full[:, :C].float(), ref_mixed.float(), rtol=0.05, atol=0.05)
    if use_combine:
        torch.testing.assert_close(full[:, C:].float(), ref_logits.float(), rtol=0.05, atol=0.05)


def test_hc_combine_and_mix_matches_the_reference_and_has_gradients():
    weights = _hc_weights()
    x = _randn(512, N * C, seed=0).requires_grad_()
    y = _randn(512, C, seed=5).requires_grad_()
    logits = _randn(512, N, seed=6).requires_grad_()

    new_res, mixed, next_logits = ops.hc_combine_and_mix_op(x, y, logits, *weights, hc_count=N, eps=EPS)
    ref_res = ops.hc_combine_reference(x, y, logits, N)
    torch.testing.assert_close(new_res.float(), ref_res.float(), rtol=0.05, atol=0.05)
    assert mixed.shape == (512, C) and next_logits.shape == (512, N)

    grads = torch.autograd.grad(mixed.float().sum() + new_res.float().sum(), (x, y, logits))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)


def test_gdn_sequences_do_not_depend_on_packing():
    weights = _gdn_weights()
    x = _randn(sum(LENGTHS), C, seed=0)
    _assert_sequences_do_not_depend_on_packing(lambda t, cu: ops.gdn_op(t, *weights, cu, **GDN_GEOMETRY), x)


def test_gdn_matches_the_reference_and_has_gradients():
    weights = [w.requires_grad_() for w in _gdn_weights()]
    lengths = (130, 70)
    x = _randn(sum(lengths), C, seed=0).requires_grad_()

    out = ops.gdn_op(x, *weights, _cu(lengths), **GDN_GEOMETRY)
    ref = ops.gdn_reference(x, *weights, _cu(lengths), **GDN_GEOMETRY)
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.1, atol=0.1)

    g = torch.randn_like(ref)
    for got, want in zip(torch.autograd.grad(out, (x, *weights), g), torch.autograd.grad(ref, (x, *weights), g)):
        assert got.isfinite().all()
        cosine = torch.nn.functional.cosine_similarity(got.float().flatten(), want.float().flatten(), dim=0)
        assert cosine > 0.98, cosine


def test_ple_sequences_do_not_depend_on_packing_and_match_the_reference():
    weights = _ple_weights()
    x = _randn(sum(LENGTHS), N * C, seed=0)
    emb = _randn(sum(LENGTHS), PLE_DIM, seed=7)

    def run(res, e, cu):
        return ops.ple_op(res, e, *weights, cu, hc_count=N, eps=EPS, dilation=DILATION)

    _assert_sequences_do_not_depend_on_packing(run, x, emb)
    ref = ops.ple_reference(x, emb, *weights, _cu(LENGTHS), hc_count=N, eps=EPS, dilation=DILATION)
    torch.testing.assert_close(run(x, emb, _cu(LENGTHS)).float(), ref.float(), rtol=0.05, atol=0.05)

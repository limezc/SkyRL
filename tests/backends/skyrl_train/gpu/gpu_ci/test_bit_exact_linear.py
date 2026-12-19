"""GPU tests: the bit-exact linear and LoRA linear run vLLM's batch-invariant kernels.

Run alone, so that ``VLLM_BATCH_INVARIANT`` is set before vLLM is imported:
VLLM_BATCH_INVARIANT=1 uv run --isolated --extra dev --extra megatron pytest tests/backends/skyrl_train/gpu/gpu_ci/test_bit_exact_linear.py
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9
    or os.environ.get("VLLM_BATCH_INVARIANT") != "1",
    reason="needs sm_90 or newer and VLLM_BATCH_INVARIANT=1",
)
pytest.importorskip("vllm")

from skyrl.backends.skyrl_train.kernels.bit_exact import (  # noqa: E402
    bit_exact_linear,
    bit_exact_lora_linear,
)
from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (  # noqa: E402
    VLLMLoRAKernel,
    init_vllm_batch_invariance,
)

IN, OUT, RANK = 2048, 4096, 32
BATCHES = (1, 2, 7, 64, 1000)


@pytest.fixture(scope="module", autouse=True)
def _batch_invariant_mode():
    init_vllm_batch_invariance()


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _assert_rows_do_not_depend_on_batch(fn, x):
    full = fn(x)
    for m in BATCHES:
        for start in (0, 513, x.shape[0] - m):
            assert torch.equal(fn(x[start : start + m]), full[start : start + m]), (m, start)


def test_linear_rows_do_not_depend_on_batch():
    x, w = _randn(2048, IN, seed=0), _randn(OUT, IN, seed=1, scale=0.02)
    _assert_rows_do_not_depend_on_batch(lambda t: bit_exact_linear(t, w), x)


@pytest.mark.parametrize("slice_sizes", [(OUT,), (1024, 1024, 2048)])
def test_lora_linear_rows_do_not_depend_on_batch(slice_sizes):
    x, w = _randn(2048, IN, seed=0), _randn(OUT, IN, seed=1, scale=0.02)
    lora_a = [_randn(RANK, IN, seed=10 + i, scale=0.02) for i in range(len(slice_sizes))]
    lora_b = [_randn(s, RANK, seed=20 + i, scale=0.02) for i, s in enumerate(slice_sizes)]
    kernel = VLLMLoRAKernel(torch.device("cuda"), max_lora_rank=RANK)

    def fn(t):
        return bit_exact_lora_linear(t, w, lora_a, lora_b, 2.0, lora_kernel=kernel)

    _assert_rows_do_not_depend_on_batch(fn, x)
    assert not torch.equal(fn(x), bit_exact_linear(x, w))


def test_lora_linear_is_close_to_the_fp32_math_and_its_gradient():
    x, w = _randn(512, IN, seed=0).requires_grad_(), _randn(OUT, IN, seed=1, scale=0.02)
    a = _randn(RANK, IN, seed=2, scale=0.02).requires_grad_()
    b = _randn(OUT, RANK, seed=3, scale=0.02).requires_grad_()
    kernel = VLLMLoRAKernel(torch.device("cuda"), max_lora_rank=RANK)

    out = bit_exact_lora_linear(x, w, [a], [b], 2.0, lora_kernel=kernel)
    leaves = [t.detach().float().requires_grad_() for t in (x, a, b)]
    ref = leaves[0] @ w.float().T + 2.0 * (leaves[0] @ leaves[1].T) @ leaves[2].T
    torch.testing.assert_close(out.float(), ref, rtol=0.05, atol=0.05)

    g = torch.randn_like(ref)
    # The gradients come back in BF16, and the LoRA-factor gradients sum over all tokens (values in the
    # hundreds), so compare them by norm.
    for got, want in zip(torch.autograd.grad(out, (x, a, b), g.bfloat16()), torch.autograd.grad(ref, leaves, g)):
        assert (got.float() - want).norm() / want.norm() < 1e-2


@pytest.mark.parametrize("slice_sizes", [(OUT,), (1024, 1024, 2048)])
def test_lora_kernel_leaves_no_entry_in_the_vllm_pointer_caches(slice_sizes):
    from vllm.lora.ops.triton_ops import utils as lora_utils

    x, w = _randn(64, IN, seed=0), _randn(OUT, IN, seed=1, scale=0.02)
    kernel = VLLMLoRAKernel(torch.device("cuda"), max_lora_rank=RANK)
    before = len(lora_utils._LORA_A_PTR_DICT), len(lora_utils._LORA_B_PTR_DICT)
    for step in range(3):
        lora_a = [_randn(RANK, IN, seed=10 + i + step, scale=0.02) for i in range(len(slice_sizes))]
        lora_b = [_randn(s, RANK, seed=20 + i + step, scale=0.02) for i, s in enumerate(slice_sizes)]
        bit_exact_lora_linear(x, w, lora_a, lora_b, 2.0, lora_kernel=kernel)
    assert (len(lora_utils._LORA_A_PTR_DICT), len(lora_utils._LORA_B_PTR_DICT)) == before

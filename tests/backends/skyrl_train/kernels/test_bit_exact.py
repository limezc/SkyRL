"""Kernel-forward / reference-backward ops (``kernels.bit_exact``), on CPU with stand-in kernels."""

import pytest
import torch
import torch.nn.functional as F

from skyrl.backends.skyrl_train.kernels.bit_exact import (
    bit_exact_linear,
    bit_exact_lora_linear,
    fold_lora_b,
    kernel_forward_reference_backward,
    stack_lora_factors,
)


def _bf16_linear(x, w):
    return F.linear(x.bfloat16(), w.bfloat16()).to(x.dtype)


def _stand_in_lora_kernel(y, x, a_stacked, b_stacked, slices):
    """``y[:, slice] += (x @ A^T) @ B^T`` in FP32, written back in ``y``'s dtype."""
    offset = 0
    for a, b, size in zip(a_stacked, b_stacked, slices):
        delta = (x.float() @ a[0, 0].float().T) @ b[0, 0].float().T
        y[:, offset : offset + size] += delta.to(y.dtype)
        offset += size


def test_forward_is_the_kernel_and_gradient_is_the_reference():
    torch.manual_seed(0)
    x = torch.randn(5, 8, requires_grad=True)
    w = torch.randn(3, 8, requires_grad=True)

    out = kernel_forward_reference_backward(_bf16_linear, F.linear, (x, w))
    assert torch.equal(out, _bf16_linear(x, w))
    assert not torch.equal(out, F.linear(x, w))

    g = torch.randn_like(out)
    dx, dw = torch.autograd.grad(out, (x, w), g)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    assert torch.equal(dx, ref_dx)
    assert torch.equal(dw, ref_dw)


def test_frozen_inputs_get_no_gradient_and_are_not_differentiated():
    x = torch.randn(4, 6, requires_grad=True)
    w = torch.randn(2, 6)
    seen = {}

    def reference(x_, w_):
        seen["w_requires_grad"] = w_.requires_grad
        return F.linear(x_, w_)

    kernel_forward_reference_backward(_bf16_linear, reference, (x, w)).sum().backward()
    assert seen == {"w_requires_grad": False}
    assert x.grad is not None and w.grad is None


def test_tuple_outputs_with_an_unused_and_an_integer_output():
    x = torch.randn(4, 6, requires_grad=True)

    def op(x_):
        return x_ * 2, x_.square(), x_.argmax(-1)

    doubled, squared, index = kernel_forward_reference_backward(op, op, (x,))
    assert not index.requires_grad
    (squared.sum()).backward()
    assert torch.equal(x.grad, 2 * x.detach())
    assert doubled.requires_grad


def test_kernel_output_that_is_an_input_is_copied():
    x = torch.randn(3, 2, requires_grad=True)
    out, _ = kernel_forward_reference_backward(lambda t: (t, t + 1), lambda t: (t, t + 1), (x,))
    assert out is not x and torch.equal(out, x)


def test_parameter_written_between_forward_and_backward_raises():
    x = torch.randn(4, 6, requires_grad=True)
    w = torch.randn(2, 6, requires_grad=True)
    out = kernel_forward_reference_backward(_bf16_linear, F.linear, (x, w))
    with torch.no_grad():
        w.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        out.sum().backward()


def test_bit_exact_linear_gradients_match_autograd():
    torch.manual_seed(1)
    x = torch.randn(2, 5, 8, requires_grad=True)
    w = torch.randn(3, 8, requires_grad=True)
    out = bit_exact_linear(x, w, kernel=_bf16_linear)
    assert torch.equal(out, _bf16_linear(x, w))
    g = torch.randn_like(out)
    dx, dw = torch.autograd.grad(out, (x, w), g)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(dw, ref_dw)


def test_fold_and_stack_follow_vllm_adapter_load():
    b = torch.tensor([[1.001, -2.003], [0.3337, 4.0]])
    folded = fold_lora_b(b, 2.0, torch.bfloat16)
    expected = b.bfloat16()
    expected *= 2.0
    assert folded.dtype == torch.bfloat16 and torch.equal(folded, expected)
    assert torch.equal(fold_lora_b(b, 1, torch.float32), b)

    a = torch.randn(2, 6)
    a_stacked, b_stacked = stack_lora_factors([a], [b], 2.0, max_rank=4, dtype=torch.bfloat16)
    assert a_stacked[0].shape == (1, 1, 4, 6) and b_stacked[0].shape == (1, 1, 2, 4)
    assert torch.equal(a_stacked[0][0, 0, :2], a.bfloat16()) and not a_stacked[0][0, 0, 2:].any()
    assert torch.equal(b_stacked[0][0, 0, :, :2], folded) and not b_stacked[0][0, 0, :, 2:].any()
    with pytest.raises(ValueError, match="exceeds max_rank"):
        stack_lora_factors([a], [b], 2.0, max_rank=1, dtype=torch.bfloat16)


def _lora_reference(x, w, lora_a, lora_b, scaling):
    delta = torch.cat([scaling * (x @ a.T) @ b.T for a, b in zip(lora_a, lora_b)], dim=-1)
    return F.linear(x, w) + delta


@pytest.mark.parametrize("slice_sizes, ranks", [((6,), (4,)), ((3, 2, 4), (4, 2, 4))])
def test_lora_linear_forward_runs_both_kernels_and_gradients_match_autograd(slice_sizes, ranks):
    torch.manual_seed(2)
    x = torch.randn(2, 7, 8, requires_grad=True)
    w = torch.randn(sum(slice_sizes), 8, requires_grad=True)
    lora_a = [torch.randn(r, 8, requires_grad=True) for r in ranks]
    lora_b = [torch.randn(s, r, requires_grad=True) for s, r in zip(slice_sizes, ranks)]
    scaling = 0.5  # A power of two: the FP32 fold is exact, so the stand-in equals the reference.

    out = bit_exact_lora_linear(
        x,
        w,
        lora_a,
        lora_b,
        scaling,
        lora_kernel=_stand_in_lora_kernel,
        linear_kernel=F.linear,
        max_rank=4,
        lora_dtype=torch.float32,
    )
    reference = _lora_reference(x, w, lora_a, lora_b, scaling)
    torch.testing.assert_close(out, reference)

    g = torch.randn_like(out)
    leaves = (x, w, *lora_a, *lora_b)
    for got, want in zip(torch.autograd.grad(out, leaves, g), torch.autograd.grad(reference, leaves, g)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_lora_linear_bf16_forward_adds_the_delta_to_the_rounded_base():
    torch.manual_seed(3)
    x = torch.randn(9, 8).bfloat16()
    w = torch.randn(6, 8).bfloat16()
    a = (torch.randn(4, 8) * 0.1).bfloat16().requires_grad_()
    b = (torch.randn(6, 4) * 0.1).bfloat16().requires_grad_()

    out = bit_exact_lora_linear(x, w, [a], [b], 2.0, lora_kernel=_stand_in_lora_kernel, linear_kernel=F.linear)

    expected = F.linear(x, w)
    expected += ((x.float() @ a.detach().float().T) @ fold_lora_b(b, 2.0, torch.bfloat16).float().T).bfloat16()
    assert out.dtype == torch.bfloat16 and torch.equal(out, expected)

    out.float().sum().backward()
    assert a.grad is not None and b.grad is not None and a.grad.dtype == torch.bfloat16


def test_lora_linear_frozen_base_gets_no_gradient():
    x = torch.randn(5, 8, requires_grad=True)
    w = torch.randn(6, 8)
    a = torch.randn(2, 8, requires_grad=True)
    b = torch.zeros(6, 2, requires_grad=True)
    out = bit_exact_lora_linear(
        x, w, [a], [b], 1.0, lora_kernel=_stand_in_lora_kernel, linear_kernel=F.linear, lora_dtype=torch.float32
    )
    out.sum().backward()
    assert w.grad is None
    # Zero-initialized B: A gets a zero gradient and B a nonzero one.
    assert not a.grad.any() and b.grad.any()


def test_lora_linear_rejects_slices_that_do_not_cover_the_base():
    x, w = torch.randn(5, 8), torch.randn(6, 8)
    with pytest.raises(ValueError, match="cover 4 rows, base weight has 6"):
        bit_exact_lora_linear(
            x,
            w,
            [torch.randn(2, 8)],
            [torch.randn(4, 2)],
            1.0,
            lora_kernel=_stand_in_lora_kernel,
            linear_kernel=F.linear,
        )

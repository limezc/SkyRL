"""Linear and LoRA-linear whose forward bits are the rollout engine's.

vLLM computes a LoRA linear as ``y = base(x)`` rounded to the model dtype, followed by an in-place
``y += (x @ A^T) @ (s * B)^T`` (punica shrink, then expand). ``s * B`` is formed once at adapter load,
in the adapter dtype. ``bit_exact_lora_linear`` runs the same two kernels on the same tensors and
differentiates the FP32 math ``x W^T + s (x A^T) B^T``.
"""

from typing import Any, Callable, Optional, Protocol, Sequence, Tuple

import torch
from torch import Tensor

LinearKernel = Callable[[Tensor, Tensor], Tensor]


class LoRAKernel(Protocol):
    def __call__(
        self,
        y: Tensor,
        x: Tensor,
        lora_a_stacked: Tuple[Tensor, ...],
        lora_b_stacked: Tuple[Tensor, ...],
        output_slices: Tuple[int, ...],
    ) -> None:
        """Adds the adapter delta to ``y`` ([tokens, sum(output_slices)]) in place."""


def fold_lora_b(lora_b: Tensor, scaling: float, dtype: torch.dtype) -> Tensor:
    """The ``B`` vLLM holds after adapter load: cast to the adapter dtype, then scaled in that dtype."""
    folded = lora_b.detach().to(dtype).clone()
    if scaling != 1:
        folded *= scaling
    return folded


def stack_lora_factors(
    lora_a: Sequence[Tensor], lora_b: Sequence[Tensor], scaling: float, max_rank: int, dtype: torch.dtype
) -> Tuple[Tuple[Tensor, ...], Tuple[Tensor, ...]]:
    """vLLM's ``lora_a_stacked`` / ``lora_b_stacked`` for one adapter in slot 0.

    Returns one ``[1, 1, max_rank, in]`` and one ``[1, 1, out_slice, max_rank]`` tensor per output slice,
    zero-padded above each slice's rank.
    """
    a_stacked, b_stacked = [], []
    for a, b in zip(lora_a, lora_b, strict=True):
        rank = a.shape[0]
        if rank > max_rank:
            raise ValueError(f"LoRA rank {rank} exceeds max_rank {max_rank}")
        sa = a.new_zeros((1, 1, max_rank, a.shape[1]), dtype=dtype)
        sa[0, 0, :rank] = a.detach().to(dtype)
        sb = b.new_zeros((1, 1, b.shape[0], max_rank), dtype=dtype)
        sb[0, 0, :, :rank] = fold_lora_b(b, scaling, dtype)
        a_stacked.append(sa)
        b_stacked.append(sb)
    return tuple(a_stacked), tuple(b_stacked)


def _default_linear_kernel() -> LinearKernel:
    from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import vllm_linear

    return vllm_linear


class _BitExactLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, kernel: LinearKernel):
        ctx.save_for_backward(x, weight)
        return kernel(x, weight)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        x, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1]).float()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ weight.float()).to(x.dtype).reshape(x.shape)
        if ctx.needs_input_grad[1]:
            dw = (dy.T @ x.reshape(-1, x.shape[-1]).float()).to(weight.dtype)
        return dx, dw, None


def bit_exact_linear(x: Tensor, weight: Tensor, *, kernel: Optional[LinearKernel] = None) -> Tensor:
    """``x @ weight^T`` from the rollout GEMM (vLLM's batch-invariant linear by default), FP32 gradient."""
    return _BitExactLinear.apply(x, weight, kernel or _default_linear_kernel())


class _BitExactLoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, spec: tuple, *factors: Tensor):
        linear_kernel, lora_kernel, scaling, max_rank, lora_dtype = spec
        n = len(factors) // 2
        lora_a, lora_b = factors[:n], factors[n:]
        slices = tuple(b.shape[0] for b in lora_b)
        a_stacked, b_stacked = stack_lora_factors(lora_a, lora_b, scaling, max_rank, lora_dtype)
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        y = linear_kernel(x2d, weight)
        lora_kernel(y, x2d, a_stacked, b_stacked, slices)
        ctx.save_for_backward(x, weight, *factors)
        ctx.scaling, ctx.lora_dtype = scaling, lora_dtype
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        x, weight, *factors = ctx.saved_tensors
        n = len(factors) // 2
        lora_a, lora_b = factors[:n], factors[n:]
        x32 = x.reshape(-1, x.shape[-1]).float()
        dy = grad_output.reshape(-1, grad_output.shape[-1]).float()
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dx = dy @ weight.float() if need_dx else None
        dw = (dy.T @ x32).to(weight.dtype) if need_dw else None
        grads_a, grads_b = [], []
        offset = 0
        for i, (a, b) in enumerate(zip(lora_a, lora_b)):
            dy_s = dy[:, offset : offset + b.shape[0]]
            offset += b.shape[0]
            a32 = a.float()
            # The forward multiplies by the folded B; the gradient to the unfolded B passes straight
            # through the fold's rounding and keeps its scale.
            dy_b = dy_s @ fold_lora_b(b, ctx.scaling, ctx.lora_dtype).float()
            if need_dx:
                dx = dx + dy_b @ a32
            grads_a.append((dy_b.T @ x32).to(a.dtype) if ctx.needs_input_grad[3 + i] else None)
            grads_b.append(
                ((dy_s.T @ (x32 @ a32.T)) * ctx.scaling).to(b.dtype) if ctx.needs_input_grad[3 + n + i] else None
            )
        if need_dx:
            dx = dx.to(x.dtype).reshape(x.shape)
        return (dx, dw, None, *grads_a, *grads_b)


def bit_exact_lora_linear(
    x: Tensor,
    weight: Tensor,
    lora_a: Sequence[Tensor],
    lora_b: Sequence[Tensor],
    scaling: float,
    *,
    lora_kernel: LoRAKernel,
    linear_kernel: Optional[LinearKernel] = None,
    max_rank: Optional[int] = None,
    lora_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """The rollout engine's LoRA linear for one adapter, with an FP32 gradient.

    Args:
        x: ``[..., in]`` activations.
        weight: ``[out, in]`` base weight. vLLM packs several projections into one linear; pass the
            rows in vLLM's slice order.
        lora_a: Per output slice, the ``[rank, in]`` factor.
        lora_b: Per output slice, the ``[out_slice, rank]`` factor, unscaled.
        scaling: ``alpha / rank`` (``alpha / sqrt(rank)`` for rsLoRA).
        lora_kernel: Adds the delta in place; ``VLLMLoRAKernel`` on a GPU.
        linear_kernel: Base GEMM; vLLM's batch-invariant linear by default.
        max_rank: The engine's ``max_lora_rank``; the stacked factors are padded to it. Defaults to the
            largest slice rank.
        lora_dtype: The engine's adapter dtype.
    """
    if len(lora_a) != len(lora_b) or not lora_a:
        raise ValueError("lora_a and lora_b need one factor per output slice")
    if sum(b.shape[0] for b in lora_b) != weight.shape[0]:
        raise ValueError(f"LoRA slices cover {sum(b.shape[0] for b in lora_b)} rows, base weight has {weight.shape[0]}")
    max_rank = max_rank or max(a.shape[0] for a in lora_a)
    spec = (linear_kernel or _default_linear_kernel(), lora_kernel, float(scaling), int(max_rank), lora_dtype)
    return _BitExactLoRALinear.apply(x, weight, spec, *lora_a, *lora_b)

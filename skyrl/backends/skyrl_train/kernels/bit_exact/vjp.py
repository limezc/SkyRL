"""Autograd node whose forward value comes from a rollout kernel and whose gradient comes from a reference.

The rollout engine and the trainer give the same bits for a token only when both run the same kernel:
a tensor-core GEMM sums its products in an order that a second implementation does not reproduce. The
rollout kernels have no backward, so the node pairs each one with a differentiable PyTorch function of
the same math. The reference differs from the kernel by rounding only, and the gradient is taken at the
kernel's inputs.
"""

from typing import Any, Callable, Sequence, Tuple, Union

import torch
from torch import Tensor

Outputs = Union[Tensor, Tuple[Tensor, ...]]


def _own(out: Tensor, inputs: Sequence[Any]) -> Tensor:
    """Returns ``out``, cloned when it is one of ``inputs``: a custom Function must not return an input."""
    return out.clone() if any(out is i for i in inputs) else out


def op_name(fn: Callable) -> str:
    """The name of the op that defines ``fn``: ``gdn_op`` for ``gdn_op.<locals>.kernel``. Profiler labels use it."""
    return getattr(fn, "__qualname__", "op").split(".")[0]


class _KernelForwardReferenceBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, kernel_op: Callable, reference_op: Callable, *inputs: Tensor):
        with torch.no_grad(), torch.profiler.record_function(f"bit_exact/{op_name(kernel_op)}/kernel"):
            out = kernel_op(*inputs)
        outs = tuple(_own(o, inputs) for o in (out if isinstance(out, (tuple, list)) else (out,)))
        ctx.reference_op = reference_op
        ctx.returns_tuple = isinstance(out, (tuple, list))
        ctx.save_for_backward(*inputs)
        ctx.mark_non_differentiable(*(o for o in outs if not o.is_floating_point()))
        return outs if ctx.returns_tuple else outs[0]

    @staticmethod
    def backward(ctx: Any, *grad_outputs):
        # The first two arguments of forward are the callables.
        needs = ctx.needs_input_grad[2:]
        with torch.enable_grad(), torch.profiler.record_function(f"bit_exact/{op_name(ctx.reference_op)}/reference"):
            inputs = tuple(t.detach().requires_grad_(need) for t, need in zip(ctx.saved_tensors, needs))
            out = ctx.reference_op(*inputs)
            outs = out if isinstance(out, (tuple, list)) else (out,)
            pairs = [(o, g) for o, g in zip(outs, grad_outputs) if g is not None and o.requires_grad]
            wanted = [t for t in inputs if t.requires_grad]
            grads = (
                torch.autograd.grad(
                    [o for o, _ in pairs], wanted, grad_outputs=[g.to(o.dtype) for o, g in pairs], allow_unused=True
                )
                if pairs and wanted
                else (None,) * len(wanted)
            )
        grads = iter(grads)
        return (None, None, *(next(grads) if t.requires_grad else None for t in inputs))


def kernel_forward_reference_backward(
    kernel_op: Callable[..., Outputs],
    reference_op: Callable[..., Outputs],
    inputs: Sequence[Tensor],
) -> Outputs:
    """Returns ``kernel_op(*inputs)`` with the gradient of ``reference_op(*inputs)``.

    Args:
        kernel_op: The rollout kernel. It runs without autograd and must not write to ``inputs``.
        reference_op: A differentiable function of the same inputs with the same output structure. It
            runs in ``backward`` only, on the inputs that need a gradient.
        inputs: Activations and parameters. Integer metadata (``cu_seqlens``, positions) belongs in the
            closures, not here.

    A parameter written in place between forward and backward raises in ``backward``, as it does for
    any saved tensor.
    """
    return _KernelForwardReferenceBackward.apply(kernel_op, reference_op, *inputs)

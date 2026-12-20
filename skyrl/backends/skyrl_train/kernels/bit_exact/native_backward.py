"""Gradient references on ByteDance's Invariant-kernel SM100 kernels (https://github.com/bytedance/Invariant-kernel).

The bit-exact ops run vLLM's kernels in the forward and differentiate a reference of the same function in the
backward (see ``vjp.py``). The default references are PyTorch code plus flash-linear-attention's delta rule.
The functions here compute the same parts of the references with Invariant-kernel's fused forward and backward
kernels, which are faster. Their forward values do not reach the model output: only their gradients are used.

Install Invariant-kernel without its pinned dependencies (``--no-deps``); it runs with this environment's torch,
triton and CUTLASS DSL. It needs an SM100 GPU (B200 / B300).
"""

from typing import List, Optional

import torch
import torch.distributed as dist
from torch import Tensor


def available() -> bool:
    """True if Invariant-kernel imports and the current GPU is SM100."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        import invariant_kernel  # noqa: F401
    except ImportError:
        return False
    return True


def require() -> None:
    if not available():
        raise RuntimeError(
            "qwen4_bit_exact_native_backward needs Invariant-kernel on an SM100 GPU: "
            "uv pip install --no-deps 'invariant-kernel @ git+https://github.com/bytedance/Invariant-kernel'"
        )


def gdn_core(
    qkv: Tensor,
    w_conv: Tensor,
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    cu_seqlens: Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
) -> Tensor:
    """The GDN core from the input projection to the delta-rule output: ``[T, Hv, 128]``.

    The SiLU causal conv, the L2 norm of q and k, the gates ``g = -exp(A_log) * softplus(a + dt_bias)`` and
    ``beta = sigmoid(b)``, and the chunked delta rule, as ``gdn_reference`` computes them.

    Args:
        qkv: ``[T, (2 * Hk + Hv) * 128]`` input projection before the conv.
        w_conv: ``[(2 * Hk + Hv) * 128, 1, K]`` conv weight.
        a, b: ``[T, Hv]`` raw gate projections.
    """
    from invariant_kernel.ops.gdn import causal_conv1d, causal_wy_gdn

    cu = cu_seqlens.to(device=qkv.device, dtype=torch.int32)
    weight = w_conv.squeeze(1) if w_conv.ndim == 3 else w_conv
    mixed = causal_conv1d(qkv.contiguous(), weight.contiguous(), cu_seqlens=cu)
    return causal_wy_gdn(
        mixed, a.contiguous(), b.contiguous(), a_log, dt_bias, Hk=num_k_heads, Hv=num_v_heads, cu_seqlens=cu
    )


def routed_moe(
    x: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    weights: Tensor,
    experts: Tensor,
    ep_group: Optional[dist.ProcessGroup] = None,
) -> Tensor:
    """The routed experts' output of this rank's tokens, ``sum_k weights[t, k] * expert_k(x[t])``, in BF16.

    Args:
        x: ``[T, C]`` this rank's tokens.
        w_gate_up: ``[E_local, 2 * I, C]``, the gate rows first. ``w_down``: ``[E_local, C, I]``.
        weights: ``[T, top_k]`` routing weights (differentiable).
        experts: ``[T, top_k]`` global expert ids. With ``ep_group``, rank ``r`` holds experts
            ``[r * E_local, (r + 1) * E_local)``; all ranks of the group call this together.
    """
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe

    ep = ep_group if ep_group is not None and dist.get_world_size(ep_group) > 1 else None
    return ep_all2all_moe(
        x.contiguous(),
        w_gate_up.contiguous(),
        w_down.contiguous(),
        weights.float().contiguous(),
        experts.to(torch.int32).contiguous(),
        ep_group=ep,
        use_symm_p2p=False,
    )


def local_rows(experts: Tensor, counts: List[int], group: dist.ProcessGroup) -> Tensor:
    """This rank's rows of ``experts``, which holds the rows of all ranks of ``group`` in rank order."""
    rank = dist.get_rank(group)
    start = sum(counts[:rank])
    return experts[start : start + counts[rank]]

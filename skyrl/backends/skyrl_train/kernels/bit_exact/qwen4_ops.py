"""Qwen4 (``qwen4_moe``) trainer ops whose forward bits are vLLM's under ``VLLM_BATCH_INVARIANT=1``.

Each op runs the kernels the rollout engine runs for one packed prefill, and differentiates a PyTorch
reference of the same math. The kernels need the pinned vLLM with the patch in
``patches/vllm/qwen4_bit_exact/`` and an SM100 GPU. The ``*_reference`` functions run anywhere.

All ops take packed tokens: activations are ``[T, ...]`` and ``cu_seqlens`` (``[num_seqs + 1]``) holds the
sequence boundaries.

Adapted from the ``megatron/qwen4-35b-a3b`` branch of https://github.com/vllm-project/zero-mismatch-rl
(``experimental/lite/megatron/lite/model/qwen4/vllm_ops.py``).
"""

import functools
import math
from typing import Callable, List, Mapping, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from skyrl.backends.skyrl_train.kernels.bit_exact import context_parallel as cp_ops
from skyrl.backends.skyrl_train.kernels.bit_exact import expert_parallel
from skyrl.backends.skyrl_train.kernels.bit_exact import native_backward as native
from skyrl.backends.skyrl_train.kernels.bit_exact.linear import (
    LoRAKernel,
    stack_lora_factors,
)
from skyrl.backends.skyrl_train.kernels.bit_exact.vjp import (
    kernel_forward_reference_backward,
)

_HOST_BOUNDS = "_skyrl_host_bounds"
_PAGED_LAYOUTS = "_skyrl_qsa_paged_layouts"


def attach_host_bounds(cu_seqlens: Tensor, bounds: List[int]) -> Tensor:
    """Stores the sequence bounds as a Python list on ``cu_seqlens``, so ops read them without a device sync."""
    setattr(cu_seqlens, _HOST_BOUNDS, list(bounds))
    return cu_seqlens


def host_bounds(cu_seqlens: Tensor) -> List[int]:
    """``cu_seqlens`` as a Python list: the stored copy if ``attach_host_bounds`` set one, else a device sync."""
    bounds = getattr(cu_seqlens, _HOST_BOUNDS, None)
    return bounds if bounds is not None else cu_seqlens.tolist()


_CONV_METADATA = "_skyrl_conv_metadata"


def conv_metadata(cu_seqlens: Tensor, device: torch.device):
    """The launch metadata of vLLM's ``causal_conv1d_fn`` for one packed prefill, from the host bounds.

    Without it, the kernel copies the sequence lengths to the host on every call. The result is stored on
    ``cu_seqlens``: the GDN layers of one micro-batch build it once. The kernel only reads it.
    """
    from types import SimpleNamespace

    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    cache = getattr(cu_seqlens, _CONV_METADATA, None)
    if cache is None:
        cache = {}
        setattr(cu_seqlens, _CONV_METADATA, cache)
    key = torch.device(device)
    if key not in cache:
        bounds = torch.tensor(host_bounds(cu_seqlens), dtype=torch.int32)
        nums_dict, batch_ptr, offsets = compute_causal_conv1d_metadata(bounds, device=key)
        cache[key] = SimpleNamespace(nums_dict=nums_dict, batch_ptr=batch_ptr, token_chunk_offset_ptr=offsets)
    return cache[key]


class LoRAFactors(NamedTuple):
    """One adapter on a (possibly packed) vLLM linear: a factor pair per output slice, in vLLM's slice order."""

    a: Tuple[Tensor, ...]  # [rank, in] each
    b: Tuple[Tensor, ...]  # [out_slice, rank] each, unscaled
    scaling: float  # alpha / rank


class _LoRAPlan:
    """The adapters of one op, flattened to autograd inputs and rebuilt inside the kernel and the reference.

    ``lora=None`` is an engine without LoRA. A mapping, even an empty one, is an engine started with LoRA, which
    changes some base paths (see ``qsa_op``).
    """

    def __init__(self, lora: Optional[Mapping[str, LoRAFactors]], kernel: Optional[LoRAKernel], max_rank: int):
        self.enabled = lora is not None
        self.names = sorted(lora) if lora else []
        self.meta = {n: (len(lora[n].a), lora[n].scaling) for n in self.names}
        self.tensors = tuple(t for n in self.names for t in (*lora[n].a, *lora[n].b))
        self.kernel, self.max_rank = kernel, max_rank
        if self.names and kernel is None:
            raise ValueError("LoRA factors need a lora_kernel (VLLMLoRAKernel on a GPU)")

    def unpack(self, tensors) -> dict:
        out, i = {}, 0
        for n in self.names:
            slices, scaling = self.meta[n]
            out[n] = LoRAFactors(tuple(tensors[i : i + slices]), tuple(tensors[i + slices : i + 2 * slices]), scaling)
            i += 2 * slices
        return out

    def linear(self, x: Tensor, weight: Tensor, factors: Optional[LoRAFactors]) -> Tensor:
        """vLLM's LoRA linear: the base GEMM rounded to the model dtype, then the in-place adapter add."""
        y = _vllm_linear(x, weight)
        if factors is not None:
            max_rank = self.max_rank or max(a.shape[0] for a in factors.a)
            a_stacked, b_stacked = stack_lora_factors(factors.a, factors.b, factors.scaling, max_rank, weight.dtype)
            self.kernel(y, x.contiguous(), a_stacked, b_stacked, tuple(b.shape[0] for b in factors.b))
        return y


def lora_linear_reference(x: Tensor, weight: Tensor, factors: Optional[LoRAFactors], part: Optional[int] = None):
    """``x W^T`` plus the adapter delta of output slice ``part`` (all slices, concatenated, when None)."""
    out = F.linear(x, weight)
    if factors is None:
        return out
    parts = range(len(factors.a)) if part is None else (part,)
    delta = [factors.scaling * F.linear(F.linear(x.float(), factors.a[i].float()), factors.b[i].float()) for i in parts]
    return (out.float() + torch.cat(delta, dim=-1)).to(out.dtype)


# ------------------------------------------------------------------------------------------------
# References (differentiable; FP32 math, rounded to the input dtype where the kernels round)
# ------------------------------------------------------------------------------------------------


def _mean_square(x: Tensor) -> Tensor:
    """``mean(x^2)`` over the last dim, kept. It uses ``sum``: batch-invariant mode replaces the CUDA ``mean``
    with a slower fixed-order kernel, and the references do not need that order."""
    return x.square().sum(dim=-1, keepdim=True) / x.shape[-1]


def grouped_rmsnorm_reference(x: Tensor, weight: Tensor, eps: float, hc_count: int) -> Tensor:
    """Per-stream ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` over ``hc_count`` streams of ``[T, n*C]``."""
    t, d = x.shape
    xf = x.float().view(t, hc_count, d // hc_count)
    out = xf * torch.rsqrt(_mean_square(xf) + eps)
    return (out * (1.0 + weight.float().view(1, hc_count, -1))).view(t, d).to(x.dtype)


def hc_combine_reference(residual: Tensor, block_output: Tensor, injection: Tensor, hc_count: int) -> Tensor:
    """``residual + block_output ⊗ 2 * sigmoid(injection / hc_count)``: the write to the ``hc_count`` streams."""
    t, d = residual.shape
    weights = (2.0 * torch.sigmoid(injection.float() / float(hc_count))).unsqueeze(-1)
    out = residual.float().view(t, hc_count, -1) + block_output.float().view(t, 1, -1) * weights
    return out.view(t, d).to(residual.dtype)


def hc_mix_reference(
    residual: Tensor,
    norm_weight: Tensor,
    w_down: Tensor,
    w_inject: Optional[Tensor],
    w_up: Tensor,
    eps: float,
    hc_count: int,
) -> Tuple[Tensor, Optional[Tensor]]:
    """The read from the streams: the single-stream sub-layer input, and the injection logits (or None)."""
    t, d = residual.shape
    xn = grouped_rmsnorm_reference(residual, norm_weight, eps, hc_count)
    low = F.linear(xn, w_down).float() / float(hc_count)
    low = (low * torch.sigmoid(low)).to(xn.dtype)
    gate = torch.sigmoid(F.linear(low, w_up).float().view(t, hc_count, -1))
    mixed = ((gate * xn.float().view(t, hc_count, -1)).sum(dim=1) / hc_count).to(xn.dtype)
    return mixed, (F.linear(xn, w_inject) if w_inject is not None else None)


def gated_delta_rule_reference(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """The gated delta rule as a token recurrence, for one sequence.

    Args:
        q, k: ``[T, H, K]``, already L2-normalized.
        v: ``[T, H, V]``.
        g: ``[T, H]`` log decay (``<= 0``).
        beta: ``[T, H]`` write strength.

    Returns:
        ``[T, H, V]``: ``o_t = S_t^T (q_t / sqrt(K))`` with
        ``S_t = e^{g_t} S_{t-1} + k_t (beta_t (v_t - (e^{g_t} S_{t-1})^T k_t))^T``.
    """
    t, h, key_dim = q.shape
    state = q.new_zeros((h, key_dim, v.shape[-1]), dtype=torch.float32)
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    scale = key_dim**-0.5
    out = []
    for i in range(t):
        state = state * g[i].exp()[:, None, None]
        err = (v[i] - torch.einsum("hkv,hk->hv", state, k[i])) * beta[i][:, None]
        state = state + k[i][:, :, None] * err[:, None, :]
        out.append(torch.einsum("hkv,hk->hv", state, q[i] * scale))
    return torch.stack(out)


def _fla_packed_gated_delta_rule(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, cu_seqlens: Tensor, dtype: torch.dtype
) -> Tensor:
    """``gated_delta_rule_reference`` for all packed sequences in one call of flash-linear-attention's chunked
    kernels (GPU, with a backward). The kernels take their inputs in ``dtype``, the activation dtype."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    q, k, v, g, beta = (x.to(dtype)[None] for x in (q, k, v, g, beta))
    out, _ = chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens.long(), use_qk_l2norm_in_kernel=False)
    return out[0]


def _l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


def _causal_depthwise_conv(x: Tensor, weight: Tensor, cu_seqlens: Tensor, dilation: int = 1) -> Tensor:
    """SiLU of a causal depthwise conv over each packed sequence. ``x``: ``[T, C]``, ``weight``: ``[C, 1, K]``.

    One ``conv1d`` over all sequences: each sequence gets its left padding of zeros in a longer buffer, so no
    tap reads a token of the sequence before.
    """
    pad = (weight.shape[-1] - 1) * dilation
    cu_seqlens = cu_seqlens.to(x.device).long()
    num_seqs = cu_seqlens.numel() - 1
    # ``output_size`` spares the device sync that reads the total length.
    sequence = torch.repeat_interleave(
        torch.arange(num_seqs, device=x.device), cu_seqlens.diff(), output_size=x.shape[0]
    )
    padded_row = torch.arange(x.shape[0], device=x.device) + pad * (sequence + 1)
    padded = x.new_zeros((x.shape[0] + pad * num_seqs, x.shape[1]), dtype=torch.float32)
    padded = padded.index_copy(0, padded_row, x.float())
    out = F.conv1d(padded.T[None], weight.float(), dilation=dilation, groups=x.shape[-1])[0].T
    # Output row r ends its window at padded row r + pad.
    return F.silu(out.index_select(0, padded_row - pad))


def gdn_reference(
    x: Tensor,
    w_qkv: Tensor,
    w_z: Tensor,
    w_b: Tensor,
    w_a: Tensor,
    w_conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    w_norm: Tensor,
    w_out: Tensor,
    cu_seqlens: Tensor,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    eps: float,
    delta_rule: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor] = gated_delta_rule_reference,
    packed_delta_rule: Optional[Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]] = None,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    native_core: bool = False,
) -> Tensor:
    """HF ``Qwen4ExpTextGatedDeltaNet`` on packed tokens: projections, short conv, delta rule, gated norm.

    ``lora`` keys: ``qkvz`` (slices qkv, z), ``ba`` (slices b, a), ``out``.

    ``delta_rule`` runs on one sequence. ``packed_delta_rule`` replaces it when given: it takes the tensors of
    all sequences and ``cu_seqlens``. ``native_core`` replaces the conv, the gates and the delta rule with
    Invariant-kernel's kernels (``native_backward.gdn_core``).
    """
    lora = lora or {}
    t = x.shape[0]
    key_dim, val_dim = num_k_heads * head_k_dim, num_v_heads * head_v_dim
    qkv = lora_linear_reference(x, w_qkv, lora.get("qkvz"), 0)
    a_proj = lora_linear_reference(x, w_a, lora.get("ba"), 1)
    b_proj = lora_linear_reference(x, w_b, lora.get("ba"), 0)
    if native_core:
        core = native.gdn_core(
            qkv.to(x.dtype),
            w_conv,
            a_proj.to(x.dtype),
            b_proj.to(x.dtype),
            a_log,
            dt_bias,
            cu_seqlens,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
        )
        core = core.reshape(t, num_v_heads, head_v_dim).float()
        return _gdn_output(x, core, w_z, w_norm, w_out, lora, num_v_heads, head_v_dim, eps)
    conv = _causal_depthwise_conv(qkv, w_conv, cu_seqlens)
    q, k, v = conv.split([key_dim, key_dim, val_dim], dim=-1)
    repeat = num_v_heads // num_k_heads
    q = _l2norm(q.view(t, num_k_heads, head_k_dim)).repeat_interleave(repeat, dim=1)
    k = _l2norm(k.view(t, num_k_heads, head_k_dim)).repeat_interleave(repeat, dim=1)
    v = v.view(t, num_v_heads, head_v_dim)
    g = -a_log.float().exp() * F.softplus(a_proj.float() + dt_bias.float())
    beta = torch.sigmoid(b_proj.float())

    if packed_delta_rule is not None:
        core = packed_delta_rule(q, k, v, g, beta, cu_seqlens).float()
    else:
        bounds = host_bounds(cu_seqlens)
        core = torch.cat(
            [delta_rule(q[s:e], k[s:e], v[s:e], g[s:e], beta[s:e]) for s, e in zip(bounds[:-1], bounds[1:])], dim=0
        ).float()
    return _gdn_output(x, core, w_z, w_norm, w_out, lora, num_v_heads, head_v_dim, eps)


def _gdn_output(x, core, w_z, w_norm, w_out, lora, num_v_heads, head_v_dim, eps) -> Tensor:
    """The gated RMS norm of the delta-rule output ``core`` (``[T, Hv, Dv]``, FP32) and the output projection."""
    t = x.shape[0]
    normed = core * torch.rsqrt(_mean_square(core) + eps) * w_norm.float()
    z = lora_linear_reference(x, w_z, lora.get("qkvz"), 1)
    gated = normed * torch.sigmoid(z.float().view(t, num_v_heads, head_v_dim))
    return lora_linear_reference(gated.reshape(t, num_v_heads * head_v_dim).to(w_out.dtype), w_out, lora.get("out"))


def ple_reference(
    residual: Tensor,
    ngram_embedding: Tensor,
    w_key: Tensor,
    w_value: Tensor,
    w_norm_key: Tensor,
    w_norm_query: Tensor,
    w_norm_conv: Tensor,
    w_conv: Tensor,
    cu_seqlens: Tensor,
    *,
    hc_count: int,
    eps: float,
    dilation: int,
) -> Tensor:
    """HF ``Qwen4ExpTextPLELayer``: the n-gram value, gated per stream by key/query agreement, plus its conv."""
    t, d = residual.shape
    h = d // hc_count

    def norm(z: Tensor, weight: Tensor) -> Tensor:
        return z * torch.rsqrt(_mean_square(z) + eps) * (1.0 + weight.float().view(1, hc_count, h))

    key = F.linear(ngram_embedding, w_key).float().view(t, hc_count, h)
    value = F.linear(ngram_embedding, w_value).float().view(t, 1, h)
    dot = (norm(key, w_norm_key) * norm(residual.float().view(t, hc_count, h), w_norm_query)).sum(dim=-1, keepdim=True)
    dot = dot / math.sqrt(float(h))
    gated = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp(min=1e-6))) * value
    conv = _causal_depthwise_conv(norm(gated, w_norm_conv).view(t, d), w_conv, cu_seqlens, dilation)
    return (gated.view(t, d) + conv + residual.float()).to(residual.dtype)


# ------------------------------------------------------------------------------------------------
# Kernel-forward ops
# ------------------------------------------------------------------------------------------------


def _vllm_linear(x: Tensor, weight: Tensor) -> Tensor:
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight, None)


def _hc_read_kernel(xn: Tensor, w_down: Tensor, w_inject: Optional[Tensor], w_up: Tensor, hc_count: int):
    """vLLM's gated-residual read on normalized streams: fused down + SiLU (+ injection), then the up gate mix."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_down_silu_sm100_supported,
        hc_silu,
        hc_up_gate_mix_tcgen05,
    )

    rank = w_down.shape[0]
    if w_inject is None:
        return hc_up_gate_mix_tcgen05(hc_silu(_vllm_linear(xn, w_down), hc_count), xn, w_up), None
    # vLLM stores the down and injection projections as one weight, zero-padded to a multiple of 16 rows.
    pad = (-(rank + hc_count)) % 16
    merged = torch.cat([w_down, w_inject, w_down.new_zeros((pad, w_down.shape[1]))], dim=0)
    if hc_down_silu_sm100_supported(merged, rank, hc_count):
        from vllm.models.qwen4_exp.nvidia.ops.bi_hc_down_silu_cuda import (
            bi_hc_down_silu_sm100,
        )

        low, injection = bi_hc_down_silu_sm100(xn, merged)
    else:
        low, injection, _ = _vllm_linear(xn, merged).split([rank, hc_count, pad], dim=-1)
        low = hc_silu(low, hc_count)
    return hc_up_gate_mix_tcgen05(low, xn, w_up), injection


def hc_mix_op(
    residual: Tensor,
    norm_weight: Tensor,
    w_down: Tensor,
    w_inject: Optional[Tensor],
    w_up: Tensor,
    *,
    hc_count: int,
    eps: float,
):
    """Gated-residual read (HF ``Qwen4ExpTextGatedResidual.forward``).

    Returns ``(mixed, injection_logits)``, or ``mixed`` alone when ``w_inject`` is None (the final mixer).
    """
    from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm

    if w_inject is None:

        def kernel(res, nw, wd, wu):
            xn = grouped_gemma_rmsnorm(res, nw, eps, hc_count)
            return _hc_read_kernel(xn, wd, None, wu, hc_count)[0]

        def reference(res, nw, wd, wu):
            return hc_mix_reference(res, nw, wd, None, wu, eps, hc_count)[0]

        return kernel_forward_reference_backward(kernel, reference, (residual, norm_weight, w_down, w_up))

    def kernel(res, nw, wd, wi, wu):
        xn = grouped_gemma_rmsnorm(res, nw, eps, hc_count)
        return _hc_read_kernel(xn, wd, wi, wu, hc_count)

    def reference(res, nw, wd, wi, wu):
        return hc_mix_reference(res, nw, wd, wi, wu, eps, hc_count)

    return kernel_forward_reference_backward(kernel, reference, (residual, norm_weight, w_down, w_inject, w_up))


def _moe_block_output_reference(block_output):
    """``routed + sigmoid(shared_gate) * shared`` for a ``moe_op`` triple; a tensor passes through."""
    if isinstance(block_output, Tensor):
        return block_output
    routed, shared, shared_gate = block_output
    return (routed.float() + torch.sigmoid(shared_gate.float()) * shared.float()).to(routed.dtype)


def _split_block_output(block_output):
    return (block_output,) if isinstance(block_output, Tensor) else tuple(block_output)


def hc_combine_op(residual: Tensor, block_output, injection: Tensor, *, hc_count: int) -> Tensor:
    """Writes a sub-layer's output to the streams (the write before a PLE layer).

    ``block_output`` is a ``[T, C]`` tensor or the ``(routed, shared, shared_gate)`` triple of ``moe_op``.
    """
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput, hc_combine

    parts = _split_block_output(block_output)

    def kernel(res, inj, *blk):
        return hc_combine(res, blk[0] if len(blk) == 1 else GatedSharedMoEOutput(*blk), inj, hc_count)

    def reference(res, inj, *blk):
        return hc_combine_reference(res, _moe_block_output_reference(blk[0] if len(blk) == 1 else blk), inj, hc_count)

    return kernel_forward_reference_backward(kernel, reference, (residual, injection, *parts))


def hc_combine_and_mix_op(
    residual: Tensor,
    block_output,
    injection: Tensor,
    norm_weight: Tensor,
    w_down: Tensor,
    w_inject: Optional[Tensor],
    w_up: Tensor,
    *,
    hc_count: int,
    eps: float,
):
    """Writes the previous sub-layer's output to the streams, then reads the next sub-layer's input.

    vLLM fuses the write with the next read's norm. ``block_output`` is a ``[T, C]`` tensor or the
    ``(routed, shared, shared_gate)`` triple of ``moe_op``. Returns ``(new_residual, mixed, injection_logits)``;
    ``injection_logits`` is None when ``w_inject`` is None.
    """
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        GatedSharedMoEOutput,
        hc_combine_norm,
    )

    parts = _split_block_output(block_output)
    weights = (norm_weight, w_down, w_up) if w_inject is None else (norm_weight, w_down, w_inject, w_up)
    n = len(parts)

    def unpack(ws):
        return (ws[0], ws[1], None, ws[2]) if w_inject is None else ws

    def kernel(res, inj, *rest):
        blk, (nw, wd, wi, wu) = rest[:n], unpack(rest[n:])
        blk = blk[0] if n == 1 else GatedSharedMoEOutput(*blk)
        new_res, xn = hc_combine_norm(res, blk, inj, nw, eps, hc_count)
        mixed, logits = _hc_read_kernel(xn, wd, wi, wu, hc_count)
        return (new_res, mixed) if wi is None else (new_res, mixed, logits)

    def reference(res, inj, *rest):
        blk, (nw, wd, wi, wu) = rest[:n], unpack(rest[n:])
        new_res = hc_combine_reference(res, _moe_block_output_reference(blk[0] if n == 1 else blk), inj, hc_count)
        mixed, logits = hc_mix_reference(new_res, nw, wd, wi, wu, eps, hc_count)
        return (new_res, mixed) if wi is None else (new_res, mixed, logits)

    out = kernel_forward_reference_backward(kernel, reference, (residual, injection, *parts, *weights))
    return (*out, None) if w_inject is None else out


def ple_op(
    residual: Tensor,
    ngram_embedding: Tensor,
    w_key: Tensor,
    w_value: Tensor,
    w_norm_key: Tensor,
    w_norm_query: Tensor,
    w_norm_conv: Tensor,
    w_conv: Tensor,
    cu_seqlens: Tensor,
    *,
    hc_count: int,
    eps: float,
    dilation: int = 3,
) -> Tensor:
    """PLE layer on the ``hc_count`` streams (HF ``Qwen4ExpTextPLELayer``). ``w_conv``: ``[n*C, 1, K]``."""
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv, ple_gate

    num_seqs = cu_seqlens.numel() - 1
    key_dim, value_dim = w_key.shape[0], w_value.shape[0]
    state_len = (w_conv.shape[-1] - 1) * dilation
    starts = cu_seqlens.to(torch.int32)

    def kernel(res, emb, wk, wv, wnk, wnq, wnc, wc):
        key, value = _vllm_linear(emb, torch.cat([wk, wv], dim=0)).split([key_dim, value_dim], dim=-1)
        gated, conv_in = ple_gate(key, value, res, wnk, wnq, wnc, eps)
        # Slot 0 is vLLM's null block; every sequence starts from an empty conv state.
        ple_conv(
            inputs=conv_in,
            residual=gated,
            conv_state=res.new_zeros((num_seqs + 1, res.shape[-1], state_len)),
            conv_weights=wc.squeeze(1),
            state_indices=torch.arange(1, num_seqs + 1, dtype=torch.int32, device=res.device),
            outer_residual=res,
            mode="prefill",
            dilation=dilation,
            query_start_loc=starts,
            has_initial_states=torch.zeros(num_seqs, dtype=torch.bool, device=res.device),
        )
        return gated

    def reference(res, emb, wk, wv, wnk, wnq, wnc, wc):
        return ple_reference(
            res, emb, wk, wv, wnk, wnq, wnc, wc, cu_seqlens, hc_count=hc_count, eps=eps, dilation=dilation
        )

    return kernel_forward_reference_backward(
        kernel,
        reference,
        (residual, ngram_embedding, w_key, w_value, w_norm_key, w_norm_query, w_norm_conv, w_conv),
    )


def gdn_op(
    x: Tensor,
    w_qkv: Tensor,
    w_z: Tensor,
    w_b: Tensor,
    w_a: Tensor,
    w_conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    w_norm: Tensor,
    w_out: Tensor,
    cu_seqlens: Tensor,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    eps: float,
    delta_rule_reference: Optional[Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]] = None,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    lora_kernel: Optional[LoRAKernel] = None,
    max_lora_rank: int = 0,
    cp_layout=None,
    native_backward: bool = False,
) -> Tensor:
    """GDN linear attention (HF ``Qwen4ExpTextGatedDeltaNet``) on vLLM's SM100 chunk-form prefill kernels.

    ``lora`` holds per-request adapters on vLLM's packed projections: ``qkvz`` (slices qkv, z), ``ba`` (slices
    b, a) and ``out``. ``max_lora_rank`` is the engine's.

    ``cp_layout``: context parallel (see ``context_parallel.py``). ``x`` then holds this rank's rows and
    ``cu_seqlens`` the global sequence bounds. The conv and the delta rule run on whole sequences for
    ``1 / cp`` of the heads; the projections and the gated norm run on this rank's rows.

    Args:
        x: ``[T, C]`` sub-layer input.
        w_qkv, w_z, w_b, w_a: The four input projections. vLLM packs them as ``[qkv; z]`` and ``[b; a]``.
        w_conv: ``[2 * key_dim + value_dim, 1, K]`` short conv weight.
        delta_rule_reference: The delta rule the backward differentiates, for one sequence. Defaults to
            flash-linear-attention's chunked kernel on all sequences, in the dtype of ``x``.
        native_backward: Differentiate Invariant-kernel's conv and delta rule instead (``native_backward.py``).
    """
    from flashinfer.gdn_prefill import chunk_gated_delta_rule
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        fused_post_conv_prep,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layernorm_fn,
    )

    key_dim, val_dim = num_k_heads * head_k_dim, num_v_heads * head_v_dim
    qkv_dim = 2 * key_dim + val_dim
    num_seqs = cu_seqlens.numel() - 1
    starts = cu_seqlens.to(torch.int32).contiguous()
    geometry = dict(
        num_k_heads=num_k_heads, head_k_dim=head_k_dim, num_v_heads=num_v_heads, head_v_dim=head_v_dim, eps=eps
    )
    plan = _LoRAPlan(lora, lora_kernel, max_lora_rank)
    if cp_layout is not None:
        cp_channels, _, cp_v_heads = gdn_cp_slices(
            cp_layout, num_k_heads, head_k_dim, num_v_heads, head_v_dim, x.device
        )

    def kernel(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout, *factors):
        adapters = plan.unpack(factors)
        t = inp.shape[0]
        qkvz = plan.linear(inp, torch.cat([wqkv, wz], dim=0), adapters.get("qkvz"))
        mixed_qkv, z = qkvz.split([qkv_dim, val_dim], dim=-1)
        ba = plan.linear(inp, torch.cat([wb, wa], dim=0), adapters.get("ba"))
        b_proj, a_proj = ba.split([num_v_heads, num_v_heads], dim=-1)
        hk, hv = num_k_heads, num_v_heads
        if cp_layout is not None:
            # All rows of the sequences for this rank's heads; each channel group moves as whole heads.
            q_l, k_l, v_l = mixed_qkv.split([key_dim, key_dim, val_dim], dim=-1)
            parts = [
                cp_ops.heads_to_sequence(p.reshape(t, h, -1), cp_layout).flatten(1)
                for p, h in ((q_l, hk), (k_l, hk), (v_l, hv))
            ]
            mixed_qkv = torch.cat(parts, dim=-1)
            b_proj = cp_ops.heads_to_sequence(b_proj.unsqueeze(-1), cp_layout).flatten(1)
            a_proj = cp_ops.heads_to_sequence(a_proj.unsqueeze(-1), cp_layout).flatten(1)
            hk, hv = hk // cp_layout.size, hv // cp_layout.size
            wconv, alog, dtb = wconv[cp_channels], alog[cp_v_heads], dtb[cp_v_heads]
        # Slot 0 is vLLM's null block; every sequence starts from an empty conv state.
        conv = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            wconv.squeeze(1),
            None,
            activation="silu",
            conv_states=inp.new_zeros((num_seqs + 1, wconv.shape[-1] - 1, mixed_qkv.shape[-1])).transpose(1, 2),
            has_initial_state=torch.zeros(num_seqs, dtype=torch.bool, device=inp.device),
            cache_indices=torch.arange(1, num_seqs + 1, dtype=torch.int32, device=inp.device),
            query_start_loc=starts,
            metadata=conv_metadata(cu_seqlens, inp.device),
        )
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv.transpose(0, 1).contiguous(),
            a=a_proj,
            b=b_proj,
            A_log=alog.float(),
            dt_bias=dtb,
            num_k_heads=hk,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            apply_l2norm=True,
            output_g_exp=True,
            beta_scale=1.0,
        )
        core = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=torch.zeros((num_seqs, hv, head_v_dim, head_k_dim), dtype=torch.float32, device=inp.device),
            output_final_state=False,
            cu_seqlens=cu_seqlens.to(torch.int64),
            use_cp=False,
            backend="flashinfer",
        )
        if cp_layout is not None:
            core = cp_ops.sequence_to_heads(core.reshape(core.shape[-3], hv, head_v_dim), cp_layout)
        normed = layernorm_fn(
            core.reshape(-1, head_v_dim),
            wnorm,
            bias=None,
            z=z.reshape(-1, head_v_dim),
            eps=eps,
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="sigmoid",
        )
        return plan.linear(normed.reshape(t, val_dim), wout, adapters.get("out"))

    def reference(inp, *weights_and_factors):
        weights, factors = weights_and_factors[:9], weights_and_factors[9:]
        if native_backward:
            delta = dict(native_core=True)
        elif delta_rule_reference is not None:
            delta = dict(delta_rule=delta_rule_reference)
        else:
            delta = dict(packed_delta_rule=functools.partial(_fla_packed_gated_delta_rule, dtype=inp.dtype))
        kwargs = dict(lora=plan.unpack(factors), **delta, **geometry)
        if cp_layout is None:
            return gdn_reference(inp, *weights, cu_seqlens, **kwargs)
        return gdn_reference_cp(inp, *weights, cu_seqlens, cp_layout, **kwargs)

    return kernel_forward_reference_backward(
        kernel, reference, (x, w_qkv, w_z, w_b, w_a, w_conv, a_log, dt_bias, w_norm, w_out, *plan.tensors)
    )


def gdn_cp_slices(layout, num_k_heads: int, head_k_dim: int, num_v_heads: int, head_v_dim: int, device):
    """``(qkv channels, v channels, v heads)`` of one CP rank's heads, as index tensors.

    The qkv channels index the packed ``[q; k; v]`` (rows of ``w_qkv`` and of the conv weight); the v channels
    index ``z`` and the input of the output projection.
    """
    if num_k_heads % layout.size:
        raise ValueError(f"GDN has {num_k_heads} key heads, which do not split over CP = {layout.size}")
    k_heads, v_heads = (cp_ops.head_range(h, layout) for h in (num_k_heads, num_v_heads))
    v_channels = torch.arange(v_heads.start * head_v_dim, v_heads.stop * head_v_dim, device=device)
    k_channels = torch.arange(k_heads.start * head_k_dim, k_heads.stop * head_k_dim, device=device)
    key_dim = num_k_heads * head_k_dim
    channels = torch.cat([k_channels, key_dim + k_channels, 2 * key_dim + v_channels])
    return channels, v_channels, torch.arange(v_heads.start, v_heads.stop, device=device)


def gdn_reference_cp(
    x: Tensor,
    w_qkv: Tensor,
    w_z: Tensor,
    w_b: Tensor,
    w_a: Tensor,
    w_conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    w_norm: Tensor,
    w_out: Tensor,
    cu_seqlens: Tensor,
    layout,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    **kwargs,
) -> Tensor:
    """``gdn_reference`` under context parallel: ``x`` holds this rank's rows, ``cu_seqlens`` the global bounds.

    Every rank runs its own heads on all rows. The output projection sums over heads, so the partial outputs of
    the ranks add up to the output; ``reduce_sequence`` adds them on the rank that holds each row.
    """
    channels, v_channels, v_heads = gdn_cp_slices(layout, num_k_heads, head_k_dim, num_v_heads, head_v_dim, x.device)
    partial = gdn_reference(
        cp_ops.gather_sequence(x, layout),
        w_qkv[channels],
        w_z[v_channels],
        w_b[v_heads],
        w_a[v_heads],
        w_conv[channels],
        a_log[v_heads],
        dt_bias[v_heads],
        w_norm,
        w_out[:, v_channels],
        cu_seqlens,
        num_k_heads=num_k_heads // layout.size,
        head_k_dim=head_k_dim,
        num_v_heads=num_v_heads // layout.size,
        head_v_dim=head_v_dim,
        lora=_slice_gdn_lora(lora or {}, channels, v_channels, v_heads),
        **kwargs,
    )
    return cp_ops.reduce_sequence(partial, layout)


def _slice_gdn_lora(lora: Mapping[str, LoRAFactors], channels: Tensor, v_channels: Tensor, v_heads: Tensor) -> dict:
    """The GDN adapters restricted to one CP rank's heads: output rows of the input projections, input columns of
    the output projection."""
    out = {}
    if "qkvz" in lora:
        f = lora["qkvz"]
        out["qkvz"] = f._replace(b=(f.b[0][channels], f.b[1][v_channels]))
    if "ba" in lora:
        f = lora["ba"]
        out["ba"] = f._replace(b=(f.b[0][v_heads], f.b[1][v_heads]))
    if "out" in lora:
        f = lora["out"]
        out["out"] = f._replace(a=(f.a[0][:, v_channels],))
    return out


# ------------------------------------------------------------------------------------------------
# Sparse attention (QSA)
# ------------------------------------------------------------------------------------------------

_KV_PAGE_SIZE = 16


def rmsnorm_reference(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (1 + w)`` over the last dim."""
    xf = x.float()
    return (xf * torch.rsqrt(_mean_square(xf) + eps) * (1.0 + weight.float())).to(x.dtype)


def rope_cos_sin_cache(num_positions: int, rotary_dim: int, theta: float, device: torch.device) -> Tensor:
    """vLLM's RoPE table: ``[num_positions, rotary_dim]`` in BF16, cosines then sines.

    Build it on the GPU, as the engine does. A CPU ``libm`` rounds some ``cos`` / ``sin`` values differently.
    """
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / float(rotary_dim))
    )
    freqs = torch.outer(torch.arange(num_positions, dtype=torch.float32, device=device), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).bfloat16().contiguous()


def partial_rope_reference(x: Tensor, cos_sin_cache: Tensor, positions: Tensor) -> Tensor:
    """NeoX-style RoPE on the first ``cos_sin_cache.shape[-1]`` dims of ``x`` (``[T, heads, D]``)."""
    half = cos_sin_cache.shape[-1] // 2
    cos_sin = cos_sin_cache.index_select(0, positions.long())
    cos, sin = cos_sin[:, None, :half].float(), cos_sin[:, None, half : 2 * half].float()
    x1, x2 = x[..., :half].float(), x[..., half : 2 * half].float()
    return torch.cat([(x1 * cos - x2 * sin).to(x.dtype), (x2 * cos + x1 * sin).to(x.dtype), x[..., 2 * half :]], dim=-1)


def sparse_attention_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selected_blocks: Optional[Tensor],
    cu_seqlens: Tensor,
    compress_ratio: int,
    indexer_budget: int,
    query_chunk: int = 512,
) -> Tensor:
    """Causal grouped-query attention over each query's selected key blocks plus its open block.

    Args:
        q: ``[T, heads, D]``; k, v: ``[T, kv_heads, D]``.
        selected_blocks: ``[T, indexer_budget // compress_ratio]`` block ids per query within its sequence,
            ``-1`` for unused entries. Not read for sequences of at most ``indexer_budget`` tokens, which
            attend densely.
    """
    t, heads, d = q.shape
    kv_heads = k.shape[1]
    scale = d**-0.5
    bounds = host_bounds(cu_seqlens)

    outs = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        length = end - start
        q_s, k_s, v_s = q[start:end], k[start:end], v[start:end]
        if length <= indexer_budget:
            # Not the cuDNN SDPA backend: on B200 with torch 2.14 it returns wrong output for BF16 at head dim 256
            # with at most 16 query heads and 4096 or more keys.
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                dense = F.scaled_dot_product_attention(
                    q_s.transpose(0, 1)[None],
                    k_s.transpose(0, 1)[None],
                    v_s.transpose(0, 1)[None],
                    is_causal=True,
                    scale=scale,
                    enable_gqa=heads != kv_heads,
                )
            outs.append(dense[0].transpose(0, 1))
            continue
        # Masked attention over the keys up to the chunk end. The mask allows exactly the tokens the kernel
        # reads: the selected blocks and the query's own incomplete block, up to the query.
        groups = heads // kv_heads
        for c0 in range(0, length, query_chunk):
            c1 = min(c0 + query_chunk, length)
            pos = torch.arange(c0, c1, device=q.device)
            keys = torch.arange(c1, device=q.device)
            num_blocks = (c1 + compress_ratio - 1) // compress_ratio
            blocks = selected_blocks[start + c0 : start + c1].long()
            # Unused entries (-1) mark the extra column ``num_blocks``, which is dropped.
            allowed = torch.zeros((c1 - c0, num_blocks + 1), dtype=torch.bool, device=q.device)
            allowed.scatter_(1, torch.where(blocks >= 0, blocks, num_blocks).clamp(max=num_blocks), True)
            mask = allowed[:, :num_blocks].repeat_interleave(compress_ratio, dim=1)[:, :c1]
            own_block = (keys[None, :] // compress_ratio == (pos // compress_ratio)[:, None]) & (
                (pos + 1) % compress_ratio != 0
            )[:, None]
            mask = (mask | own_block) & (keys[None, :] <= pos[:, None])
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                part = F.scaled_dot_product_attention(
                    q_s[c0:c1].transpose(0, 1)[None],
                    k_s[:c1].repeat_interleave(groups, dim=1).transpose(0, 1)[None],
                    v_s[:c1].repeat_interleave(groups, dim=1).transpose(0, 1)[None],
                    attn_mask=mask[None, None],
                    scale=scale,
                )
            outs.append(part[0].transpose(0, 1))
    return torch.cat(outs, dim=0)


def qsa_reference(
    x: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_q_norm: Tensor,
    w_k_norm: Tensor,
    w_o: Tensor,
    positions: Tensor,
    cu_seqlens: Tensor,
    cos_sin_cache: Tensor,
    selected_blocks: Optional[Tensor],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    compress_ratio: int,
    indexer_budget: int,
    eps: float,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    cp_layout=None,
) -> Tensor:
    """HF ``Qwen4ExpTextAttention`` given the indexer's block selection. ``w_q`` holds ``[query; gate]`` per head.

    ``lora`` keys: ``qkv`` (slices q, k, v) and ``o``.

    ``cp_layout``: context parallel. ``x`` holds this rank's rows; ``positions``, ``cu_seqlens`` and
    ``selected_blocks`` cover all rows. Each rank attends over all rows for its group of query heads (see
    ``qsa_cp_heads``) and returns its own rows.
    """
    lora = lora or {}
    t = x.shape[0]
    q_gate = lora_linear_reference(x, w_q, lora.get("qkv"), 0).view(t, num_heads, 2, head_dim)
    k = lora_linear_reference(x, w_k, lora.get("qkv"), 1)
    v = lora_linear_reference(x, w_v, lora.get("qkv"), 2)
    heads, kv_heads = num_heads, num_kv_heads
    if cp_layout is not None:
        heads, kv_head = qsa_cp_heads(num_heads, num_kv_heads, cp_layout)
        q_gate = cp_ops.heads_to_sequence(q_gate, cp_layout)
        kv_cols = slice(kv_head * head_dim, (kv_head + 1) * head_dim)
        k = cp_ops.gather_sequence(k, cp_layout)[:, kv_cols]
        v = cp_ops.gather_sequence(v, cp_layout)[:, kv_cols]
        kv_heads = 1
    rows = q_gate.shape[0]
    q = partial_rope_reference(rmsnorm_reference(q_gate[:, :, 0], w_q_norm, eps), cos_sin_cache, positions)
    k = partial_rope_reference(
        rmsnorm_reference(k.reshape(rows, kv_heads, head_dim), w_k_norm, eps), cos_sin_cache, positions
    )
    v = v.reshape(rows, kv_heads, head_dim)
    out = sparse_attention_reference(q, k, v, selected_blocks, cu_seqlens, compress_ratio, indexer_budget)
    gated = (out.float() * torch.sigmoid(q_gate[:, :, 1].float())).to(x.dtype)
    if cp_layout is not None:
        gated = cp_ops.sequence_to_heads(gated, cp_layout)
    return lora_linear_reference(gated.reshape(t, num_heads * head_dim), w_o, lora.get("o"))


def qsa_cp_heads(num_heads: int, num_kv_heads: int, layout) -> Tuple[int, int]:
    """``(query heads per rank, key-value head)`` of this rank under context parallel.

    Each rank takes ``num_heads / cp`` consecutive query heads. They must share one key-value head, so the heads
    per rank must divide the grouped-query group ``num_heads / num_kv_heads``.
    """
    group = num_heads // num_kv_heads
    if num_heads % layout.size or group % (num_heads // layout.size):
        raise ValueError(
            f"Context parallel {layout.size} does not split {num_heads} query heads in groups of {group} per"
            " key-value head"
        )
    heads = num_heads // layout.size
    return heads, (layout.rank * heads) // group


def qsa_paged_layout(cu_seqlens: Tensor, compress_ratio: int, device: torch.device) -> dict:
    """The paged-cache metadata vLLM's QSA kernels read, for one packed prefill.

    Each sequence gets contiguous pages of the main KV cache and of the compressed-key cache (block 0 of
    each is vLLM's null block), and one row of the raw-key state cache that holds its open block.

    The result is stored on ``cu_seqlens``: the sparse-attention layers of one micro-batch build it once. The
    kernels only read it.
    """
    cache = getattr(cu_seqlens, _PAGED_LAYOUTS, None)
    if cache is None:
        cache = {}
        setattr(cu_seqlens, _PAGED_LAYOUTS, cache)
    key = (compress_ratio, torch.device(device))
    if key not in cache:
        cache[key] = _build_qsa_paged_layout(host_bounds(cu_seqlens), compress_ratio, device)
    return cache[key]


def _build_qsa_paged_layout(bounds: List[int], compress_ratio: int, device: torch.device) -> dict:
    page = _KV_PAGE_SIZE
    num_seqs, total = len(bounds) - 1, bounds[-1]
    lengths = [e - s for s, e in zip(bounds[:-1], bounds[1:])]
    main_pages = [(n + page - 1) // page for n in lengths]
    comp_pages = [max((n // compress_ratio + page - 1) // page, 1) for n in lengths]

    main_table = torch.zeros((num_seqs, max(main_pages)), dtype=torch.int32)
    comp_table = torch.zeros((num_seqs, max(comp_pages)), dtype=torch.int32)
    main_slots = torch.empty(total, dtype=torch.int64)
    raw_slots = torch.full((total,), -1, dtype=torch.int64)
    comp_slots = torch.full((total,), -1, dtype=torch.int64)
    token_to_seq = torch.empty(total, dtype=torch.int32)
    logical_positions = torch.empty(total, dtype=torch.int32)
    visible_blocks = torch.empty(total, dtype=torch.int32)
    k_work = []
    next_main, next_comp = 1, 1
    for r, (start, n) in enumerate(zip(bounds[:-1], lengths)):
        pos = torch.arange(n)
        main_table[r, : main_pages[r]] = next_main + torch.arange(main_pages[r], dtype=torch.int32)
        comp_table[r, : comp_pages[r]] = next_comp + torch.arange(comp_pages[r], dtype=torch.int32)
        token_to_seq[start : start + n] = r
        logical_positions[start : start + n] = pos
        visible_blocks[start : start + n] = torch.clamp((pos + 1) // compress_ratio, max=n // compress_ratio)
        main_slots[start : start + n] = next_main * page + pos
        # The last ``compress_ratio`` tokens are the open block: their raw keys stay in the state cache.
        open_block = pos >= n - compress_ratio
        raw_slots[start : start + n][open_block] = (r + 1) * compress_ratio + pos[open_block] % compress_ratio
        closes_block = (pos + 1) % compress_ratio == 0
        comp_slots[start : start + n][closes_block] = next_comp * page + pos[closes_block] // compress_ratio
        k_work.append(torch.stack([torch.full((n // compress_ratio,), r), torch.arange(n // compress_ratio)], dim=1))
        next_main += main_pages[r]
        next_comp += comp_pages[r]

    return {
        "bounds": bounds,
        "seq_lens": torch.tensor(lengths, dtype=torch.int32, device=device),
        "max_seq_len": max(lengths),
        "num_main_blocks": next_main,
        "num_comp_blocks": next_comp,
        "main_block_table": main_table.to(device),
        "comp_block_table": comp_table.to(device),
        "raw_block_table": torch.arange(1, num_seqs + 1, dtype=torch.int32, device=device)[:, None],
        "main_slot_mapping": main_slots.to(device),
        "raw_slot_mapping": raw_slots.to(device),
        "comp_slot_mapping": comp_slots.to(device),
        "token_to_seq": token_to_seq.to(device),
        "logical_positions": logical_positions.to(device),
        "visible_blocks": visible_blocks.to(device),
        "k_work_metadata": torch.cat(k_work).to(device=device, dtype=torch.int32),
    }


_PRIMTS_WORKSPACE: dict = {}


def qsa_op(
    x: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_index_qk: Tensor,
    w_q_norm: Tensor,
    w_k_norm: Tensor,
    w_index_q_norm: Tensor,
    w_index_k_norm: Tensor,
    w_o: Tensor,
    positions: Tensor,
    cu_seqlens: Tensor,
    cos_sin_cache: Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    index_heads: int,
    index_kv_heads: int,
    index_head_dim: int,
    compress_ratio: int,
    indexer_budget: int,
    mrope_section: Tuple[int, int, int],
    eps: float,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    lora_kernel: Optional[LoRAKernel] = None,
    max_lora_rank: int = 0,
    cp_layout=None,
) -> Tensor:
    """Sparse attention (HF ``Qwen4ExpTextAttention``) on vLLM's NVFP4-KV, FP8-indexer prefill kernels.

    ``lora`` holds per-request adapters on ``qkv`` (slices q, k, v) and ``o``. An engine started with LoRA
    (``lora`` not None) projects the indexer in its own GEMM; without LoRA it shares the q/k/v GEMM.

    The kernel writes this micro-batch's keys and values to temporary paged caches in vLLM's cache formats and
    attends over them, as the engine does. The backward attends over the unquantized keys and values of the
    blocks the kernel selected: the selection and both quantizations are straight-through.

    ``cp_layout``: context parallel. ``x`` holds this rank's rows; ``positions`` and ``cu_seqlens`` cover all
    rows. The projections run on this rank's rows. The indexer runs on all rows on every rank. The attention runs
    on all rows for this rank's query heads and their key-value head (``qsa_cp_heads``). The kernel launches the
    attention with one key-value head and a full group of query heads, the unused ones zero, as the engine
    launches each group.
    """
    import triton
    from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
        _zero_partial_tail_kernel,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        init_gvr2,
        qsa_select_paged_prefill,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import (
        build_qsa_nvfp4_primts_metadata,
        qsa_nvfp4_primts_attention,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare
    from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim

    block_topk = indexer_budget // compress_ratio
    qkv_width = (2 * num_heads + 2 * num_kv_heads) * head_dim
    starts = cu_seqlens.to(torch.int32).contiguous()
    selected_blocks = []
    plan = _LoRAPlan(lora, lora_kernel, max_lora_rank)

    def kernel(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo, *factors):
        adapters = plan.unpack(factors)
        t, dev = inp.shape[0], inp.device
        if plan.enabled:
            main_qkv = plan.linear(inp, torch.cat([wq, wk, wv], dim=0), adapters.get("qkv")).contiguous()
            index_proj = _vllm_linear(inp, wiqk)
        else:
            proj = _vllm_linear(inp, torch.cat([wq, wk, wv, wiqk], dim=0))
            main_qkv, index_proj = proj[:, :qkv_width].contiguous(), proj[:, qkv_width:]
        heads, kv_heads, local_rows = num_heads, num_kv_heads, t
        if cp_layout is not None:
            cp_heads, kv_head = qsa_cp_heads(num_heads, num_kv_heads, cp_layout)
            group = num_heads // num_kv_heads
            q_width = 2 * num_heads * head_dim
            q_gate = cp_ops.heads_to_sequence(main_qkv[:, :q_width].reshape(t, num_heads, 2 * head_dim), cp_layout)
            q_gate = F.pad(q_gate, (0, 0, 0, group - cp_heads))
            kv = cp_ops.gather_sequence(main_qkv[:, q_width:].contiguous(), cp_layout)
            k_cols = slice(kv_head * head_dim, (kv_head + 1) * head_dim)
            v_cols = slice((num_kv_heads + kv_head) * head_dim, (num_kv_heads + kv_head + 1) * head_dim)
            t = q_gate.shape[0]
            main_qkv = torch.cat([q_gate.reshape(t, -1), kv[:, k_cols], kv[:, v_cols]], dim=-1).contiguous()
            index_proj = cp_ops.gather_sequence(index_proj.contiguous(), cp_layout)
            heads, kv_heads = group, 1
        index_q, raw_keys = index_proj.split([index_heads * index_head_dim, index_kv_heads * index_head_dim], dim=-1)
        layout = qsa_paged_layout(cu_seqlens, compress_ratio, dev)
        cache_head = nvfp4_kv_cache_full_dim(head_dim)
        kv_cache = torch.zeros(
            (layout["num_main_blocks"], kv_heads, _KV_PAGE_SIZE, 2 * cache_head), dtype=torch.uint8, device=dev
        )
        raw_key_cache = torch.zeros(
            (len(layout["bounds"]), compress_ratio, 1, index_head_dim), dtype=torch.bfloat16, device=dev
        )
        comp_key_cache = torch.zeros(
            (layout["num_comp_blocks"], _KV_PAGE_SIZE, 1, index_head_dim), dtype=torch.float8_e4m3fn, device=dev
        )
        index_q_fp8 = torch.empty((t, index_heads, index_head_dim), dtype=torch.float8_e4m3fn, device=dev)
        kv_cache_t = kv_cache.transpose(1, 2)

        main_q, gate = qsa_prepare(
            index_q.contiguous(),
            raw_keys.contiguous(),
            positions,
            cos_sin_cache,
            wiqn,
            wikn,
            eps,
            index_q_fp8,
            raw_key_cache,
            layout["raw_slot_mapping"],
            layout["raw_block_table"],
            starts,
            layout["logical_positions"],
            comp_key_cache,
            layout["comp_slot_mapping"],
            layout["k_work_metadata"],
            compress_ratio=compress_ratio,
            mrope_section=mrope_section,
            rope_pos_offset=None,
            main_qkv=main_qkv,
            main_q_norm_weight=wqn,
            main_k_norm_weight=wkn,
            main_eps=eps,
            main_kv_cache=kv_cache_t,
            main_slot_mapping=layout["main_slot_mapping"],
            main_k_scale=1.0,
            main_v_scale=1.0,
            main_nvfp4=True,
        )

        init_gvr2(max(t, 16384))
        selected = torch.empty((t, block_topk), dtype=torch.int32, device=dev)
        qsa_select_paged_prefill(
            index_q_fp8,
            comp_key_cache,
            layout["comp_block_table"],
            starts,
            layout["visible_blocks"],
            indexer_budget,
            compress_ratio,
            layout["max_seq_len"],
            selected,
            layout["max_seq_len"],
            "auto",
        )
        selected_blocks[:] = [selected]

        # The engine zeroes the cache rows after each sequence's last token before it attends.
        _zero_partial_tail_kernel[(layout["seq_lens"].numel(),)](
            kv_cache,
            layout["main_block_table"],
            layout["seq_lens"],
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            layout["main_block_table"].stride(0),
            PAGE_SIZE=kv_cache.shape[2],
            NUM_KV_HEADS=kv_cache.shape[1],
            ROW=kv_cache.shape[-1],
            ROW_BLOCK=triton.next_power_of_2(kv_cache.shape[-1]),
            KV_BLOCK=compress_ratio,
            launch_pdl=False,
        )

        workspace = _PRIMTS_WORKSPACE.get(dev)
        if workspace is None:
            workspace = _PRIMTS_WORKSPACE[dev] = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
        metadata = build_qsa_nvfp4_primts_metadata(
            layout["bounds"],
            heads,
            kv_heads,
            head_dim,
            _KV_PAGE_SIZE,
            layout["main_block_table"].shape[1] * _KV_PAGE_SIZE,
            block_topk,
            compress_ratio,
            dev,
            True,
            16,
            16,
            num_tokens=t,
            cache_group=("skyrl_bit_exact_qsa",),
            workspace_buffer=workspace,
        )
        k_cache, v_cache = kv_cache_t.split(cache_head, dim=-1)
        out = torch.empty((t, heads, head_dim), dtype=torch.bfloat16, device=dev)
        qsa_nvfp4_primts_attention(
            main_q,
            k_cache,
            v_cache,
            selected,
            layout["main_block_table"],
            layout["token_to_seq"],
            layout["logical_positions"],
            metadata,
            compress_ratio,
            True,
            out,
            gate,
            force_single_query=False,
        )
        if cp_layout is not None:
            out = cp_ops.sequence_to_heads(out[:, :cp_heads].contiguous(), cp_layout)
        return plan.linear(out.reshape(local_rows, num_heads * head_dim), wo, adapters.get("o"))

    def reference(inp, wq, wk, wv, wiqk, wqn, wkn, wiqn, wikn, wo, *factors):
        return qsa_reference(
            inp,
            wq,
            wk,
            wv,
            wqn,
            wkn,
            wo,
            positions,
            cu_seqlens,
            cos_sin_cache,
            selected_blocks[0] if selected_blocks else None,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            compress_ratio=compress_ratio,
            indexer_budget=indexer_budget,
            eps=eps,
            lora=plan.unpack(factors),
            cp_layout=cp_layout,
        )

    return kernel_forward_reference_backward(
        kernel,
        reference,
        (x, w_q, w_k, w_v, w_index_qk, w_q_norm, w_k_norm, w_index_q_norm, w_index_k_norm, w_o, *plan.tensors),
    )


# ------------------------------------------------------------------------------------------------
# MoE
# ------------------------------------------------------------------------------------------------


def _expert_mlp(rows: Tensor, counts: Tensor, w_gate_up: Tensor, w_down: Tensor, *, grouped: bool) -> Tensor:
    """``down_e(silu(gate_e(r)) * up_e(r))`` for rows sorted by expert; expert ``e`` owns the next ``counts[e]`` rows.

    ``grouped`` runs each projection of all experts as one grouped GEMM. The other path runs one GEMM pair per
    expert. Both give the same values.
    """
    if grouped:
        ends = counts.cumsum(0).to(torch.int32)
        gate, up = torch._grouped_mm(rows, w_gate_up.transpose(1, 2), offs=ends).chunk(2, dim=-1)
        return torch._grouped_mm(F.silu(gate) * up, w_down.transpose(1, 2), offs=ends)
    outs = []
    for expert, part in enumerate(rows.split(counts.tolist())):
        if part.shape[0]:
            gate, up = F.linear(part, w_gate_up[expert]).chunk(2, dim=-1)
            outs.append(F.linear(F.silu(gate) * up, w_down[expert]))
    return torch.cat(outs)


def moe_reference(
    x: Tensor,
    w_router: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    w_shared_gate: Tensor,
    w_shared_up: Tensor,
    w_shared_down: Tensor,
    w_shared_expert_gate: Tensor,
    *,
    top_k: int,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    experts: Optional[Tensor] = None,
    ep_group=None,
    ep_counts: Optional[List[int]] = None,
    native_routed: bool = False,
    routed_value: bool = True,
    ep_local_pairs: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """HF ``Qwen4ExpTextSparseMoeBlock``, unmerged: ``(routed, shared, shared_gate)``.

    ``lora`` keys, on the shared expert only: ``shared_gate_up`` (slices gate, up) and ``shared_down``.

    The routing weights are the softmax over the ``top_k`` router logits. ``w_gate_up``: ``[E, 2 * I, C]`` with
    the gate rows first; ``w_down``: ``[E, C, I]``.

    ``experts``: ``[T, top_k]`` expert ids to route to instead of this function's own top-k (the selection is
    straight-through). A row with a negative id uses its own top-k.

    ``ep_group``: with more than one rank, ``w_gate_up`` and ``w_down`` hold this rank's experts only, and
    ``ep_counts`` holds the token count of every rank. ``experts`` then covers the tokens of all ranks.

    ``native_routed``: compute the routed experts with Invariant-kernel's MoE (``native_backward.routed_moe``).

    ``routed_value``: False when the caller differentiates the output and does not read its value. Under expert
    parallel, ``routed`` is then zeros with the correct gradient, and the forward reduce-scatter sends nothing.

    ``ep_local_pairs``: under expert parallel, the number of (token, k) pairs of ``experts`` that this rank's
    experts serve. With it, the reference selects those pairs without a device sync. Requires ``experts``
    without negative ids.
    """
    lora = lora or {}
    t, hidden = x.shape
    gate_up = lora.get("shared_gate_up")
    shared_act = F.silu(lora_linear_reference(x, w_shared_gate, gate_up, 0)) * lora_linear_reference(
        x, w_shared_up, gate_up, 1
    )
    shared = lora_linear_reference(shared_act, w_shared_down, lora.get("shared_down"))
    shared_gate = F.linear(x.float(), w_shared_expert_gate.float()).to(x.dtype)
    if native_routed:
        is_ep = expert_parallel.group_size(ep_group) > 1
        if experts is not None and is_ep:
            experts = native.local_rows(experts, ep_counts, ep_group)
        logits = F.linear(x, w_router).float()
        _, own_experts = torch.topk(logits, k=top_k, dim=-1)
        if experts is None:
            experts = own_experts
        else:
            experts = experts.long()
            experts = torch.where((experts >= 0).all(dim=-1, keepdim=True), experts, own_experts)
        weights = torch.softmax(logits.gather(-1, experts), dim=-1)
        routed = native.routed_moe(x, w_gate_up, w_down, weights, experts, ep_group if is_ep else None)
        return routed.to(x.dtype), shared, shared_gate
    if expert_parallel.group_size(ep_group) > 1:
        routed = _routed_reference_ep(
            x,
            w_router,
            w_gate_up,
            w_down,
            top_k,
            experts,
            ep_group,
            ep_counts,
            value_needed=routed_value,
            local_pairs=ep_local_pairs,
        )
        return routed, shared, shared_gate

    logits = F.linear(x, w_router).float()
    values, own_experts = torch.topk(logits, k=top_k, dim=-1)
    if experts is None:
        experts = own_experts
    else:
        experts = experts.long()
        experts = torch.where((experts >= 0).all(dim=-1, keepdim=True), experts, own_experts)
        values = logits.gather(-1, experts)
    weights = torch.softmax(values, dim=-1)
    # Group the (token, expert) pairs by expert, run the expert MLPs, and put the results back in pair order.
    order = torch.argsort(experts.flatten(), stable=True)
    counts = torch.bincount(experts.flatten(), minlength=w_down.shape[0])
    # ``order`` is a permutation of the pairs, so the backward of this gather adds nothing at one index twice.
    # A gather of token rows by token index would: its backward sums the pairs of a token in a varying order.
    rows = x[:, None, :].expand(t, top_k, hidden).reshape(t * top_k, hidden).index_select(0, order)
    routed_out = _expert_mlp(rows, counts, w_gate_up, w_down, grouped=x.is_cuda and hasattr(torch, "_grouped_mm"))
    pairs = routed_out.index_select(0, torch.argsort(order)).float().view(t, top_k, hidden)
    routed = (pairs * weights[:, :, None]).sum(dim=1)
    return routed.to(x.dtype), shared, shared_gate


def _routed_reference_ep(
    x: Tensor,
    w_router: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    top_k: int,
    experts: Optional[Tensor],
    group,
    counts: List[int],
    *,
    value_needed: bool = True,
    local_pairs: Optional[int] = None,
) -> Tensor:
    """The routed output of this rank's tokens when every rank holds ``E / ep`` experts.

    Every rank gathers all tokens, runs its own experts on the pairs that they serve, and adds the weighted rows
    per token. ``ReduceScatterV`` sums the partial outputs of all ranks on each token's home rank.

    ``value_needed=False`` returns zeros with the same gradient: ``GradientOnlyReduceScatterV`` skips the forward
    reduce-scatter and gathers the gradient in the dtype of ``x``. ``local_pairs``: see ``moe_reference``.
    """
    x_all = expert_parallel.AllGatherV.apply(x, counts, group)
    t, hidden = x_all.shape
    logits = F.linear(x_all, w_router).float()
    _, own_experts = torch.topk(logits, k=top_k, dim=-1)
    if experts is None:
        experts = own_experts
    else:
        experts = experts.long()
        experts = torch.where((experts >= 0).all(dim=-1, keepdim=True), experts, own_experts)
    weights = torch.softmax(logits.gather(-1, experts), dim=-1)

    local_experts = w_down.shape[0]
    offset = dist.get_rank(group) * local_experts
    flat = experts.flatten()
    is_local = (flat >= offset) & (flat < offset + local_experts)
    if local_pairs is None:
        local = is_local.nonzero().squeeze(1)
    else:
        # A stable sort lists the local pairs first, in pair order, as ``nonzero`` does.
        local = torch.argsort((~is_local).to(torch.int8), stable=True)[:local_pairs]
    # The local pairs grouped by expert. Each pair index occurs once, so no backward adds at one index twice.
    order = local.index_select(0, torch.argsort(flat.index_select(0, local), stable=True))
    counts_e = torch.bincount(flat.index_select(0, order) - offset, minlength=local_experts)
    rows = x_all[:, None, :].expand(t, top_k, hidden).reshape(t * top_k, hidden).index_select(0, order)
    out = _expert_mlp(rows, counts_e, w_gate_up, w_down, grouped=x.is_cuda and hasattr(torch, "_grouped_mm"))
    weighted = out.float() * weights.flatten().index_select(0, order)[:, None]
    partial = x_all.new_zeros((t, hidden), dtype=torch.float32).index_add(0, order // top_k, weighted)
    if not value_needed:
        return expert_parallel.GradientOnlyReduceScatterV.apply(partial, counts, group, x.dtype)
    return expert_parallel.ReduceScatterV.apply(partial, counts, group).to(x.dtype)


def _engine_block_output(routed: Tensor, shared: Tensor, shared_gate: Tensor, merge: bool):
    """The triple, or vLLM's in-block shared add: ``shared_out = F.sigmoid(gate) * shared`` then
    ``shared_out + routed``, each op rounded to BF16 (``Qwen3MoeMLP.forward`` and the MoE runner)."""
    if not merge:
        return routed, shared, shared_gate
    return torch.sigmoid(shared_gate) * shared + routed


def _engine_finalize(
    rows: Tensor, weights: Tensor, slots: Tensor, experts: Tensor, num_experts: int, engine_ep_size: int
) -> Tensor:
    """The routed output of an engine at expert parallel size ``engine_ep_size``.

    Args:
        rows: Expert output rows; ``slots[t, k]`` is the row of pair ``(t, k)``.
        weights: ``[T, top_k]`` routing weights.
        experts: ``[T, top_k]`` global expert ids.
    """
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        bi_trtllm_moe_finalize,
    )

    if engine_ep_size == 1:
        return bi_trtllm_moe_finalize(rows, weights, slots)
    if num_experts % engine_ep_size:
        raise ValueError(f"{num_experts} experts do not split over engine EP = {engine_ep_size}")
    owner = experts.long() // (num_experts // engine_ep_size)
    total = None
    for rank in range(engine_ep_size):
        # This engine rank's partial: its own pairs, finalized and rounded as the rank does it.
        part = bi_trtllm_moe_finalize(rows, weights, torch.where(owner == rank, slots, -1).to(slots.dtype)).float()
        total = part if total is None else total + part
    return total.to(rows.dtype)


class FrozenExperts(NamedTuple):
    """Expert weights that get no gradient, for ``moe_op``.

    ``block_layout``: the output of ``moe_block_layout``. ``plain``: returns ``(w_gate_up, w_down)``; the gradient
    reference calls it.
    """

    block_layout: Tuple[Tensor, Tensor]
    plain: Callable[[], Tuple[Tensor, Tensor]]


_MOE_PERMUTE_CACHE: dict = {}
_MOE_BLOCK_BYTES = 128


def moe_block_layout(w_gate_up: Tensor, w_down: Tensor) -> Tuple[Tensor, Tensor]:
    """Copies of the expert weights in FlashInfer's TRT-LLM block layout: ``[E, blocks, rows, block]``.

    Same bytes as vLLM's ``convert_moe_weights_to_flashinfer_trtllm_block_layout``, which converts one expert
    at a time in place. This one moves all experts with one ``index_select`` per weight and leaves the inputs
    as they are.
    """
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    cache = _MOE_PERMUTE_CACHE.setdefault(w_gate_up.device, {})

    def convert(weight: Tensor, rows_order: Tensor) -> Tensor:
        experts, rows, _ = weight.shape
        blocks = weight.contiguous().view(torch.uint8).view(experts, rows, -1, _MOE_BLOCK_BYTES).permute(0, 2, 1, 3)
        return blocks.index_select(2, rows_order.to(weight.device)).view(weight.dtype)

    gate_up_bytes = w_gate_up[0].view(torch.uint8)
    rows = gate_up_bytes.shape[0]
    # FlashInfer's order has the up rows first; these weights have the gate rows first.
    gate_up_order = (
        _maybe_get_cached_w3_w1_permute_indices(cache, gate_up_bytes, _MOE_BLOCK_BYTES, is_gated_act_gemm=True)
        + rows // 2
    ) % rows
    down_order = get_w2_permute_indices_with_cache(cache, w_down[0].view(torch.uint8), _MOE_BLOCK_BYTES)
    return convert(w_gate_up, gate_up_order), convert(w_down, down_order)


def moe_op(
    x: Tensor,
    w_router: Tensor,
    w_gate_up: Optional[Tensor],
    w_down: Optional[Tensor],
    w_shared_gate: Tensor,
    w_shared_up: Tensor,
    w_shared_down: Tensor,
    w_shared_expert_gate: Tensor,
    *,
    top_k: int,
    lora: Optional[Mapping[str, LoRAFactors]] = None,
    lora_kernel: Optional[LoRAKernel] = None,
    max_lora_rank: int = 0,
    frozen_experts: Optional[FrozenExperts] = None,
    ep_group=None,
    ep_counts: Optional[List[int]] = None,
    engine_ep_size: int = 1,
    native_backward: bool = False,
    merge_shared: bool = False,
):
    """MoE block on vLLM's BF16 TRT-LLM expert kernel with the fixed-order finalize.

    ``lora`` holds per-request adapters on the shared expert: ``shared_gate_up`` (slices gate, up) and
    ``shared_down``. vLLM has no LoRA path for the routed experts on this kernel.

    ``frozen_experts`` replaces ``w_gate_up`` and ``w_down`` (pass None for both) when the expert weights get no
    gradient: the kernel takes the converted weights as given, and the reference asks for the plain ones.

    ``ep_group``: with more than one rank, the expert weights hold this rank's experts only, rank ``r`` holding
    experts ``[r * E_local, (r + 1) * E_local)``. See ``expert_parallel.py`` for how the ranks share the work.
    All ranks of the group must call this op together. ``ep_counts``: the token count of every rank of the
    group, in rank order. Pass it to skip the all-gather and the device sync that compute it.

    ``native_backward``: the gradient reference runs the routed experts on Invariant-kernel's MoE
    (``native_backward.routed_moe``).

    ``engine_ep_size``: the expert parallel size of the rollout engine, which changes its bits. An engine at EP
    ``n`` gives each of its ranks the experts of one group of ``E / n``. Each rank sums its own pairs of a token
    in the fixed finalize order and rounds to BF16, and the reduce-scatter adds the rank partials in ascending
    rank order in FP32. The trainer reproduces that sum on each token's home rank, for any trainer EP size.

    Returns ``(routed, shared, shared_gate)``. vLLM merges them inside the next gated-residual write; pass the
    triple to ``hc_combine_and_mix_op`` or ``hc_combine_op``.

    ``merge_shared``: return one ``[T, C]`` tensor, ``sigmoid(shared_gate) * shared + routed`` in BF16 steps, as an
    engine with data or expert parallel > 1 computes it inside its MoE block. Pass it to the gated-residual ops as a
    plain block output.
    """
    import flashinfer
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
        convert_flashinfer_moe_output,
    )
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )

    if frozen_experts is None:
        num_experts, intermediate_size = w_down.shape[0], w_down.shape[-1]
        expert_inputs = (w_gate_up, w_down)
    else:
        down_block = frozen_experts.block_layout[1]
        num_experts, intermediate_size = down_block.shape[0], down_block.shape[1] * down_block.shape[3]
        expert_inputs = ()
    ep_size = expert_parallel.group_size(ep_group)
    ep_rank = dist.get_rank(ep_group) if ep_size > 1 else 0
    local_experts, num_experts = num_experts, num_experts * ep_size
    if ep_size > 1 and ep_counts is None:
        ep_counts = expert_parallel.token_counts(x.shape[0], ep_group, x.device)
    activation = activation_to_flashinfer_int(MoEActivation.SILU)
    plan = _LoRAPlan(lora, lora_kernel, max_lora_rank)
    # The experts the kernel routed each token to. The reference routes to the same ones: its own top-k can
    # differ at the cutoff, because it computes the router logits with another GEMM and breaks ties its own way.
    selected_experts = []
    # The number of (token, k) pairs that this rank's experts serve, from the forward's split sizes.
    local_pairs = []

    def kernel(inp, wr, *rest):
        wsg, wsu, wsd, wseg, *factors = rest[len(expert_inputs) :]
        adapters = plan.unpack(factors)
        gate_up = plan.linear(inp, torch.cat([wsg, wsu], dim=0), adapters.get("shared_gate_up"))
        shared_act = gate_up.new_empty(gate_up.shape[:-1] + (gate_up.shape[-1] // 2,))
        torch.ops._C.silu_and_mul(shared_act, gate_up)
        shared = plan.linear(shared_act, wsd, adapters.get("shared_down"))
        shared_gate = _vllm_linear(inp, wseg)
        tokens = expert_parallel.all_gather_v(inp, ep_counts, ep_group) if ep_size > 1 else inp
        selected = torch.full((tokens.shape[0], top_k), -1, dtype=torch.int16, device=inp.device)
        selected_experts[:] = [selected]

        # The engine converts the expert weights to FlashInfer's block layout in place at load. The trainer's
        # weights can change, so it builds a converted copy on every call, unless the caller holds one.
        w13_block, w2_block = frozen_experts.block_layout if frozen_experts else moe_block_layout(*rest[:2])
        unfinalized = convert_flashinfer_moe_output(
            flashinfer.fused_moe.trtllm_bf16_moe(
                routing_logits=_vllm_linear(tokens, wr),
                routing_bias=None,
                hidden_states=tokens,
                gemm1_weights=w13_block,
                gemm2_weights=w2_block,
                num_experts=num_experts,
                top_k=top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=intermediate_size,
                local_expert_offset=ep_rank * local_experts,
                local_num_experts=local_experts,
                routed_scaling_factor=None,
                routing_method_type=RoutingMethodType.Renormalize,
                activation_type=activation,
                tune_max_num_tokens=16384,
                routing_replay_out=selected,
                do_finalize=False,
            ),
            do_finalize=False,
            num_tokens=tokens.shape[0],
            top_k=top_k,
        )
        if ep_size == 1:
            routed = _engine_finalize(
                unfinalized.gemm2_permuted,
                unfinalized.expert_weights,
                unfinalized.expanded_idx_to_permuted_idx,
                selected,
                num_experts,
                engine_ep_size,
            )
            return _engine_block_output(routed, shared, shared_gate, merge_shared)
        # This rank's rows of the pairs that its experts serve, in (token, k) order, go to the tokens' home ranks.
        # The home rank sums the rows of its tokens in the engine's order.
        splits = expert_parallel.split_sizes(selected, ep_counts, local_experts, ep_group)
        local_pairs[:] = [sum(splits[0])]
        # A stable sort puts this rank's pairs first, in (token, k) order; the split sizes give their number,
        # so no boolean mask (and its device sync) selects them.
        mine = (selected.long() // local_experts == ep_rank).flatten()
        pairs = torch.argsort((~mine).to(torch.int8), stable=True)[: sum(splits[0])]
        permuted = unfinalized.expanded_idx_to_permuted_idx.flatten().index_select(0, pairs).long()
        home_rows = expert_parallel.send_rows_home(
            unfinalized.gemm2_permuted.index_select(0, permuted),
            selected,
            ep_counts,
            local_experts,
            ep_group,
            splits=splits,
        )
        start, count = sum(ep_counts[:ep_rank]), ep_counts[ep_rank]
        slots = torch.arange(count * top_k, dtype=torch.int32, device=inp.device).view(count, top_k)
        routed = _engine_finalize(
            home_rows,
            unfinalized.expert_weights[start : start + count],
            slots,
            selected[start : start + count],
            num_experts,
            engine_ep_size,
        )
        return _engine_block_output(routed, shared, shared_gate, merge_shared)

    def reference(inp, wr, *rest):
        w13, w2 = frozen_experts.plain() if frozen_experts else rest[:2]
        wsg, wsu, wsd, wseg, *factors = rest[len(expert_inputs) :]
        out = moe_reference(
            inp,
            wr,
            w13,
            w2,
            wsg,
            wsu,
            wsd,
            wseg,
            top_k=top_k,
            lora=plan.unpack(factors),
            experts=selected_experts[0] if selected_experts else None,
            ep_local_pairs=local_pairs[0] if local_pairs else None,
            ep_group=ep_group,
            ep_counts=ep_counts,
            native_routed=native_backward,
            routed_value=False,
        )
        return _moe_block_output_reference(out) if merge_shared else out

    return kernel_forward_reference_backward(
        kernel,
        reference,
        (
            x,
            w_router,
            *expert_inputs,
            w_shared_gate,
            w_shared_up,
            w_shared_down,
            w_shared_expert_gate,
            *plan.tensors,
        ),
    )


# ------------------------------------------------------------------------------------------------
# LM head and sampled-token logprobs
# ------------------------------------------------------------------------------------------------


def token_logprobs_reference(hidden: Tensor, w_lm_head: Tensor, token_ids: Tensor, temperature: float = 1.0) -> Tensor:
    """``log_softmax(hidden @ W^T / temperature)[token_ids]`` in FP32."""
    logits = F.linear(hidden, w_lm_head).float() / float(temperature)
    return F.log_softmax(logits, dim=-1).gather(-1, token_ids[:, None]).squeeze(-1)


def token_logprobs_op(
    hidden: Tensor, w_lm_head: Tensor, token_ids: Tensor, *, temperature: float = 1.0, chunk_size: int = 512
) -> Tensor:
    """The logprob vLLM reports for each target token: its LM-head GEMM and its logprob kernel.

    ``hidden`` is the final mixer's output (``[T, C]``). The vocabulary logits exist for ``chunk_size`` tokens
    at a time, in the forward and in the backward.
    """
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    out = []
    for start in range(0, hidden.shape[0], chunk_size):
        ids = token_ids[start : start + chunk_size]

        def kernel(h, w, ids=ids):
            logits = _vllm_linear(h, w)
            if temperature != 1.0:
                logits = logits.float() / float(temperature)
            return compute_token_logprobs(logits, ids[:, None]).squeeze(-1)

        def reference(h, w, ids=ids):
            return token_logprobs_reference(h, w, ids, temperature)

        out.append(
            kernel_forward_reference_backward(kernel, reference, (hidden[start : start + chunk_size], w_lm_head))
        )
    return torch.cat(out, dim=0)

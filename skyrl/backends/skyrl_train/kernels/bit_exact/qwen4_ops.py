"""Qwen4 (``qwen4_moe``) trainer ops whose forward bits are vLLM's under ``VLLM_BATCH_INVARIANT=1``.

Each op runs the kernels the rollout engine runs for one packed prefill, and differentiates a PyTorch
reference of the same math. The kernels need vLLM v0.36.0rc0 with the patch in
``patches/vllm/qwen4_bit_exact/`` and an SM100 GPU. The ``*_reference`` functions run anywhere.

All ops take packed tokens: activations are ``[T, ...]`` and ``cu_seqlens`` (``[num_seqs + 1]``) holds the
sequence boundaries.

Adapted from the ``megatron/qwen4-35b-a3b`` branch of https://github.com/vllm-project/zero-mismatch-rl
(``experimental/lite/megatron/lite/model/qwen4/vllm_ops.py``).
"""

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from skyrl.backends.skyrl_train.kernels.bit_exact.vjp import (
    kernel_forward_reference_backward,
)

# ------------------------------------------------------------------------------------------------
# References (differentiable; FP32 math, rounded to the input dtype where the kernels round)
# ------------------------------------------------------------------------------------------------


def grouped_rmsnorm_reference(x: Tensor, weight: Tensor, eps: float, hc_count: int) -> Tensor:
    """Per-stream ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` over ``hc_count`` streams of ``[T, n*C]``."""
    t, d = x.shape
    xf = x.float().view(t, hc_count, d // hc_count)
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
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
    mixed = (gate * xn.float().view(t, hc_count, -1)).mean(dim=1).to(xn.dtype)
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


def _fla_gated_delta_rule(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """``gated_delta_rule_reference`` on flash-linear-attention's chunked kernels (GPU, with a backward)."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    out, _ = chunk_gated_delta_rule(q[None], k[None], v[None], g[None], beta[None], use_qk_l2norm_in_kernel=False)
    return out[0]


def _l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


def _causal_depthwise_conv(x: Tensor, weight: Tensor, cu_seqlens: Tensor, dilation: int = 1) -> Tensor:
    """SiLU of a causal depthwise conv over each packed sequence. ``x``: ``[T, C]``, ``weight``: ``[C, 1, K]``."""
    pad = (weight.shape[-1] - 1) * dilation
    bounds = cu_seqlens.tolist()
    out = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        seq = F.pad(x[start:end].float().T[None], (pad, 0))
        out.append(F.silu(F.conv1d(seq, weight.float(), dilation=dilation, groups=x.shape[-1]))[0].T)
    return torch.cat(out, dim=0)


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
) -> Tensor:
    """HF ``Qwen4ExpTextGatedDeltaNet`` on packed tokens: projections, short conv, delta rule, gated norm."""
    t = x.shape[0]
    key_dim, val_dim = num_k_heads * head_k_dim, num_v_heads * head_v_dim
    conv = _causal_depthwise_conv(F.linear(x, w_qkv), w_conv, cu_seqlens)
    q, k, v = conv.split([key_dim, key_dim, val_dim], dim=-1)
    repeat = num_v_heads // num_k_heads
    q = _l2norm(q.view(t, num_k_heads, head_k_dim)).repeat_interleave(repeat, dim=1)
    k = _l2norm(k.view(t, num_k_heads, head_k_dim)).repeat_interleave(repeat, dim=1)
    v = v.view(t, num_v_heads, head_v_dim)
    g = -a_log.float().exp() * F.softplus(F.linear(x, w_a).float() + dt_bias.float())
    beta = torch.sigmoid(F.linear(x, w_b).float())

    bounds = cu_seqlens.tolist()
    core = torch.cat(
        [delta_rule(q[s:e], k[s:e], v[s:e], g[s:e], beta[s:e]) for s, e in zip(bounds[:-1], bounds[1:])], dim=0
    ).float()
    normed = core * torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + eps) * w_norm.float()
    gated = normed * torch.sigmoid(F.linear(x, w_z).float().view(t, num_v_heads, head_v_dim))
    return F.linear(gated.reshape(t, val_dim).to(w_out.dtype), w_out)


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
        return (
            z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + weight.float().view(1, hc_count, h))
        )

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


def hc_combine_and_mix_op(
    residual: Tensor,
    block_output: Tensor,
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

    vLLM fuses the write with the next read's norm. Returns ``(new_residual, mixed, injection_logits)``;
    ``injection_logits`` is None when ``w_inject`` is None.
    """
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm

    weights = (norm_weight, w_down, w_up) if w_inject is None else (norm_weight, w_down, w_inject, w_up)

    def unpack(ws):
        return (ws[0], ws[1], None, ws[2]) if w_inject is None else ws

    def kernel(res, blk, inj, *ws):
        nw, wd, wi, wu = unpack(ws)
        new_res, xn = hc_combine_norm(res, blk, inj, nw, eps, hc_count)
        mixed, logits = _hc_read_kernel(xn, wd, wi, wu, hc_count)
        return (new_res, mixed) if wi is None else (new_res, mixed, logits)

    def reference(res, blk, inj, *ws):
        nw, wd, wi, wu = unpack(ws)
        new_res = hc_combine_reference(res, blk, inj, hc_count)
        mixed, logits = hc_mix_reference(new_res, nw, wd, wi, wu, eps, hc_count)
        return (new_res, mixed) if wi is None else (new_res, mixed, logits)

    out = kernel_forward_reference_backward(kernel, reference, (residual, block_output, injection, *weights))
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
) -> Tensor:
    """GDN linear attention (HF ``Qwen4ExpTextGatedDeltaNet``) on vLLM's SM100 chunk-form prefill kernels.

    Args:
        x: ``[T, C]`` sub-layer input.
        w_qkv, w_z, w_b, w_a: The four input projections. vLLM packs them as ``[qkv; z]`` and ``[b; a]``.
        w_conv: ``[2 * key_dim + value_dim, 1, K]`` short conv weight.
        delta_rule_reference: The delta rule the backward differentiates. Defaults to
            flash-linear-attention's chunked kernel.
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

    def kernel(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout):
        t = inp.shape[0]
        mixed_qkv, z = _vllm_linear(inp, torch.cat([wqkv, wz], dim=0)).split([qkv_dim, val_dim], dim=-1)
        b_proj, a_proj = _vllm_linear(inp, torch.cat([wb, wa], dim=0)).split([num_v_heads, num_v_heads], dim=-1)
        # Slot 0 is vLLM's null block; every sequence starts from an empty conv state.
        conv = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            wconv.squeeze(1),
            None,
            activation="silu",
            conv_states=inp.new_zeros((num_seqs + 1, wconv.shape[-1] - 1, qkv_dim)).transpose(1, 2),
            has_initial_state=torch.zeros(num_seqs, dtype=torch.bool, device=inp.device),
            cache_indices=torch.arange(1, num_seqs + 1, dtype=torch.int32, device=inp.device),
            query_start_loc=starts,
        )
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv.transpose(0, 1).contiguous(),
            a=a_proj,
            b=b_proj,
            A_log=alog.float(),
            dt_bias=dtb,
            num_k_heads=num_k_heads,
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
            initial_state=torch.zeros(
                (num_seqs, num_v_heads, head_v_dim, head_k_dim), dtype=torch.float32, device=inp.device
            ),
            output_final_state=False,
            cu_seqlens=cu_seqlens.to(torch.int64),
            use_cp=False,
            backend="flashinfer",
        )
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
        return _vllm_linear(normed.reshape(t, val_dim), wout)

    def reference(inp, wqkv, wz, wb, wa, wconv, alog, dtb, wnorm, wout):
        return gdn_reference(
            inp,
            wqkv,
            wz,
            wb,
            wa,
            wconv,
            alog,
            dtb,
            wnorm,
            wout,
            cu_seqlens,
            delta_rule=delta_rule_reference or _fla_gated_delta_rule,
            **geometry,
        )

    return kernel_forward_reference_backward(
        kernel, reference, (x, w_qkv, w_z, w_b, w_a, w_conv, a_log, dt_bias, w_norm, w_out)
    )

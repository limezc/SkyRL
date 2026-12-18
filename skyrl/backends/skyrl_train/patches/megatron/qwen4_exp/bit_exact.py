"""Bit-exact forward of the Qwen4 Megatron layers: every value comes from the rollout engine's kernels.

With ``qwen4_bit_exact=True`` on the provider, ``Qwen4ExpTransformerLayer`` and ``Qwen4ExpFinalMixer`` run the
ops of ``kernels/bit_exact/qwen4_ops.py`` on views of their own parameters in the Hugging Face layout, which is
the layout vLLM holds after a weight sync. The gradients reach the Megatron parameters through those views.

vLLM merges a sub-layer's output into the residual streams in the same kernel as the next read of the streams.
The MoE output of layer ``i`` is therefore written by layer ``i + 1`` (or by the final mixer), and the layers
pass it along with the residual: the hidden state between layers is the packed row
``[residual (n*C) | routed (C) | shared (C) | shared_gate (1) | injection_logits (n)]``. The first layer receives
the ``[T, 1, C]`` embedding and the final mixer returns ``[T, 1, C]``.

Supported: packed sequences, TP = CP = PP = EP = 1, no sequence parallelism, BF16 parameters. The MoE runs
without Megatron's router, so there is no auxiliary load-balancing loss. The QSA indexer gets no gradient.
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops

# ------------------------------------------------------------------------------------------------
# Carry between layers
# ------------------------------------------------------------------------------------------------


def carry_width(hidden_size: int, hc_count: int) -> int:
    return hc_count * hidden_size + 2 * hidden_size + 1 + hc_count


def pack_carry(residual: Tensor, routed: Tensor, shared: Tensor, shared_gate: Tensor, injection: Tensor) -> Tensor:
    """``[T, n*C]`` residual and the pending MoE write as one ``[T, 1, carry_width]`` hidden state."""
    return torch.cat([residual, routed, shared, shared_gate, injection], dim=-1).unsqueeze(1)


def unpack_carry(
    hidden: Tensor, hidden_size: int, hc_count: int
) -> Tuple[Tensor, Tuple[Tensor, Tensor, Tensor], Tensor]:
    """Inverse of ``pack_carry``: ``(residual, (routed, shared, shared_gate), injection_logits)``."""
    x = hidden.squeeze(1)
    if x.shape[-1] != carry_width(hidden_size, hc_count):
        raise ValueError(
            f"Expected a Qwen4 bit-exact carry of width {carry_width(hidden_size, hc_count)}, got {x.shape}"
        )
    residual, routed, shared, gate, injection = x.split(
        [hc_count * hidden_size, hidden_size, hidden_size, 1, hc_count], dim=-1
    )
    contiguous = [t.contiguous() for t in (residual, routed, shared, gate, injection)]
    return contiguous[0], tuple(contiguous[1:4]), contiguous[4]


# ------------------------------------------------------------------------------------------------
# Megatron parameters in the vLLM (Hugging Face) layout
# ------------------------------------------------------------------------------------------------


def hc_weights(hc) -> Tuple[Tensor, Tensor, Optional[Tensor], Tensor]:
    """``(norm, down, inject or None, up)`` of a ``Qwen4ExpGatedResidual`` (already in the HF layout)."""
    inject = hc.block_inject_weight.weight if hc.block_inject_weight is not None else None
    return hc.hc_norm.weight, hc.input_mix_weight_down.weight, inject, hc.input_mix_weight_up.weight


def gdn_weights(gdn, config) -> Tuple[Tensor, ...]:
    """``(qkv, z, b, a, conv, A_log, dt_bias, norm, out)`` of a megatron-core GatedDeltaNet at TP = 1.

    ``in_proj`` groups its rows by key head (``split_gdn_linear_weights``); the output norm is zero-centered,
    and the weight export adds 1 in the parameter dtype, as here.
    """
    from megatron.bridge.models.conversion.param_mapping import (
        _split_gdn_grouped_to_separate,
        split_gdn_linear_weights,
    )

    qkvz, ba = split_gdn_linear_weights(config, gdn.in_proj.weight, tp_size=1)
    qkv, z, b, a = _split_gdn_grouped_to_separate(config, qkvz, ba)
    return (qkv, z, b, a, gdn.conv1d.weight, gdn.A_log, gdn.dt_bias, gdn.out_norm.weight + 1, gdn.out_proj.weight)


def attention_weights(attention, config) -> Tuple[Tensor, ...]:
    """``(q_and_gate, k, v, index_qk, q_norm, k_norm, index_q_norm, index_k_norm, o)`` of the gated attention.

    ``linear_qkv`` interleaves ``[q, gate, k, v]`` per query group (``split_qkv_weights``); the HF ``q_proj``
    holds ``[q; gate]`` per head.
    """
    from megatron.bridge.models.conversion.param_mapping import split_qkv_weights

    q, k, v = split_qkv_weights(config, attention.linear_qkv.weight)
    indexer = attention.indexer
    return (
        q,
        k,
        v,
        indexer.index_qk_proj.weight,
        attention.q_layernorm.weight,
        attention.k_layernorm.weight,
        indexer.q_layernorm.weight,
        indexer.k_layernorm.weight,
        attention.linear_proj.weight,
    )


def _expert_weights(linear, num_experts: int) -> Tensor:
    """``[E, out, in]`` from a TE grouped linear (``weight0`` .. ``weight{E-1}``)."""
    return torch.stack([getattr(linear, f"weight{i}") for i in range(num_experts)])


def moe_weights(mlp, config) -> Tuple[Tensor, ...]:
    """``(router, gate_up [E, 2I, C], down [E, C, I], shared_gate, shared_up, shared_down, shared_expert_gate)``.

    Megatron's ``linear_fc1`` holds ``[gate; up]`` at TP = 1, as the HF ``gate_up_proj`` does.
    """
    experts, shared = mlp.experts, mlp.shared_experts
    if hasattr(experts, "local_experts"):
        gate_up = torch.stack([e.linear_fc1.weight for e in experts.local_experts])
        down = torch.stack([e.linear_fc2.weight for e in experts.local_experts])
    else:
        gate_up = _expert_weights(experts.linear_fc1, config.num_moe_experts)
        down = _expert_weights(experts.linear_fc2, config.num_moe_experts)
    shared_gate, shared_up = shared.linear_fc1.weight.chunk(2, dim=0)
    return (mlp.router.weight, gate_up, down, shared_gate, shared_up, shared.linear_fc2.weight, shared.gate_weight)


# ------------------------------------------------------------------------------------------------
# Packed-sequence context
# ------------------------------------------------------------------------------------------------

_ROPE_CACHE: dict = {}


def packed_context(packed_seq_params, num_tokens: int, device) -> Tuple[Tensor, Tensor]:
    """``(cu_seqlens, positions)`` of a packed micro-batch; positions restart at 0 in every sequence."""
    if packed_seq_params is None:
        raise NotImplementedError("qwen4_bit_exact needs packed sequences (trainer.remove_microbatch_padding=true).")
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    cu = cu.to(device=device, dtype=torch.int64)
    if int(cu[-1]) != num_tokens:
        raise ValueError(f"cu_seqlens covers {int(cu[-1])} tokens, the hidden state has {num_tokens}")
    lengths = cu[1:] - cu[:-1]
    starts = torch.repeat_interleave(cu[:-1], lengths)
    return cu, torch.arange(num_tokens, device=device) - starts


def rope_table(config, device) -> Tensor:
    """vLLM's RoPE table for the gated attention, built once per device."""
    rotary_dim = int(config.kv_channels * config.rotary_percent)
    key = (device, rotary_dim, float(config.rotary_base))
    table = _ROPE_CACHE.get(key)
    if table is None:
        table = ops.rope_cos_sin_cache(config.qwen4_bit_exact_max_positions, rotary_dim, config.rotary_base, device)
        _ROPE_CACHE[key] = table
    return table


# ------------------------------------------------------------------------------------------------
# Layer and final mixer
# ------------------------------------------------------------------------------------------------


def layer_forward(layer, hidden_states: Tensor, packed_seq_params) -> Tensor:
    """Bit-exact ``Qwen4ExpTransformerLayer.forward``; returns the next layer's carry."""
    config = layer.config
    c, n, eps = config.hidden_size, config.qwen4_hc_count, config.layernorm_epsilon

    if layer.expand_input:
        embedding = hidden_states.squeeze(1)
        residual, pending, injection = embedding.repeat(1, n), None, None
    else:
        residual, pending, injection = unpack_carry(hidden_states, c, n)
    cu, positions = packed_context(packed_seq_params, residual.shape[0], residual.device)

    if layer.ple is not None:
        if pending is not None:
            residual = ops.hc_combine_op(residual, pending, injection, hc_count=n)
            pending = injection = None
        ple = layer.ple
        with torch.no_grad():
            embedding = ple._lookup(ple._ngram_ids(ple._tokens)).to(residual.dtype)
        residual = ops.ple_op(
            residual,
            embedding,
            ple.key_proj.weight,
            ple.value_proj.weight,
            ple.norm_key.weight,
            ple.norm_query.weight,
            ple.norm_conv.weight,
            ple.conv1d.weight,
            cu,
            hc_count=n,
            eps=eps,
            dilation=ple.dilation,
        )

    attn_hc = hc_weights(layer.attn_hyper_connection)
    if pending is None:
        mixed, injection = ops.hc_mix_op(residual, *attn_hc, hc_count=n, eps=eps)
    else:
        residual, mixed, injection = ops.hc_combine_and_mix_op(
            residual, pending, injection, *attn_hc, hc_count=n, eps=eps
        )

    if layer._qwen4_is_gdn:
        attn_out = ops.gdn_op(
            mixed,
            *gdn_weights(layer.self_attention, config),
            cu,
            num_k_heads=config.linear_num_key_heads,
            head_k_dim=config.linear_key_head_dim,
            num_v_heads=config.linear_num_value_heads,
            head_v_dim=config.linear_value_head_dim,
            eps=eps,
        )
    else:
        attn_out = ops.qsa_op(
            mixed,
            *attention_weights(layer.self_attention, config),
            positions,
            cu,
            rope_table(config, mixed.device),
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_query_groups,
            head_dim=config.kv_channels,
            index_heads=config.qwen4_indexer_n_heads,
            index_kv_heads=config.qwen4_indexer_kv_heads,
            index_head_dim=config.qwen4_indexer_head_dim,
            compress_ratio=config.qwen4_indexer_compress_ratio,
            indexer_budget=config.qwen4_indexer_budget,
            mrope_section=tuple(config.qwen4_mrope_section),
            eps=eps,
        )

    residual, mlp_in, injection = ops.hc_combine_and_mix_op(
        residual, attn_out, injection, *hc_weights(layer.mlp_hyper_connection), hc_count=n, eps=eps
    )
    routed, shared, shared_gate = ops.moe_op(mlp_in, *moe_weights(layer.mlp, config), top_k=config.moe_router_topk)
    return pack_carry(residual, routed, shared, shared_gate, injection)


def final_mixer_forward(mixer, hidden_states: Tensor) -> Tensor:
    """Bit-exact ``Qwen4ExpFinalMixer.forward``: writes the last MoE output and contracts the streams."""
    c, n = mixer.hidden_size, mixer.hc_count
    residual, pending, injection = unpack_carry(hidden_states, c, n)
    _, mixed, _ = ops.hc_combine_and_mix_op(
        residual, pending, injection, *hc_weights(mixer), hc_count=n, eps=mixer.hc_norm.eps
    )
    return mixed.unsqueeze(1)


def validate_config(config) -> None:
    """Rejects the parallel layouts and options that the bit-exact forward does not reproduce."""
    unsupported = {
        "tensor_model_parallel_size": config.tensor_model_parallel_size,
        "context_parallel_size": config.context_parallel_size,
        "pipeline_model_parallel_size": config.pipeline_model_parallel_size,
        "expert_model_parallel_size": config.expert_model_parallel_size,
        "expert_tensor_parallel_size": config.expert_tensor_parallel_size or 1,
    }
    bad = {k: v for k, v in unsupported.items() if v != 1}
    if bad:
        raise NotImplementedError(f"qwen4_bit_exact supports only TP = CP = PP = EP = ETP = 1, got {bad}")
    if config.sequence_parallel:
        raise NotImplementedError("qwen4_bit_exact does not support sequence parallelism.")
    if config.params_dtype != torch.bfloat16:
        raise NotImplementedError(f"qwen4_bit_exact needs BF16 parameters, got {config.params_dtype}")
    if len(config.qwen4_mrope_section) != 3:
        raise ValueError(f"qwen4_mrope_section must have 3 entries, got {config.qwen4_mrope_section}")

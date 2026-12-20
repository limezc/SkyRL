"""Bit-exact forward of the Qwen4 Megatron layers: every value comes from the rollout engine's kernels.

With ``qwen4_bit_exact=True`` on the provider, ``Qwen4ExpTransformerLayer`` and ``Qwen4ExpFinalMixer`` run the
ops of ``kernels/bit_exact/qwen4_ops.py`` on views of their own parameters in the Hugging Face layout, which is
the layout vLLM holds after a weight sync. The gradients reach the Megatron parameters through those views.

vLLM merges a sub-layer's output into the residual streams in the same kernel as the next read of the streams.
The MoE output of layer ``i`` is therefore written by layer ``i + 1`` (or by the final mixer), and the layers
pass it along with the residual: the hidden state between layers is the packed row
``[residual (n*C) | routed (C) | shared (C) | shared_gate (1) | injection_logits (n)]``. The first layer receives
the ``[T, 1, C]`` embedding and the final mixer returns ``[T, 1, C]``.

Supported: packed sequences, TP = PP = ETP = 1, any expert parallel (EP) and context parallel (CP) size, no
sequence parallelism, BF16 parameters. Under CP the GDN layers split heads over the CP ranks; the sparse attention
and PLE layers gather the rows of the sequences and run whole sequences on every CP rank. The MoE runs without Megatron's router, so there is no auxiliary load-balancing loss. The QSA indexer gets no gradient.

LoRA has two modes, chosen by ``qwen4_bit_exact_merge_lora`` (copied from ``lora_config.merge_lora``):

- merged: the layers run on merged weights. Each adapter is merged into its base weight with the arithmetic of
  megatron-bridge's weight export, so the engine receives the tensors the trainer ran.
- per request (adapter-only sync): the layers run the base GEMM and then vLLM's LoRA add, as an engine does for a
  request that selects the adapter. Supported on the GDN and attention projections and on the shared expert.
  vLLM has no LoRA path for the routed experts on the bit-exact MoE kernel.
"""

import weakref
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from skyrl.backends.skyrl_train.kernels.bit_exact import context_parallel as cp_ops
from skyrl.backends.skyrl_train.kernels.bit_exact import expert_parallel
from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops
from skyrl.backends.skyrl_train.kernels.bit_exact.qwen4_ops import attach_host_bounds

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


def _unwrap(module):
    """``(base module, adapter or None)`` of a module that megatron-bridge LoRA may have wrapped."""
    adapter = getattr(module, "adapter", None)
    if adapter is None or not hasattr(module, "to_wrap"):
        return module, None
    return module.to_wrap, (adapter if getattr(module, "_adapter_enabled", True) else None)


def _lora_factors(adapter, expert: Optional[int] = None) -> Tuple[Tensor, Tensor, float]:
    """``(A, B, scale)`` of an adapter; per-expert adapters hold ``[E, ...]`` factors."""
    a, b = adapter.linear_in.weight, adapter.linear_out.weight
    if a.ndim > 2 or b.ndim > 2:
        if expert is None or a.ndim != 3 or b.ndim != 3:
            raise NotImplementedError(
                f"qwen4_bit_exact does not support LoRA factors of shapes {tuple(a.shape)} and {tuple(b.shape)}"
            )
        a, b = a[expert], b[expert]
    return a, b, adapter.alpha / adapter.dim


def merge_lora(base: Tensor, a: Tensor, b: Tensor, scale: float) -> Tensor:
    """The merged weight the engine receives for one HF tensor: FP32 merge, rounded once to the base dtype.

    Same arithmetic as megatron-bridge's ``_merge_single_adapter_weight``, which the merged weight sync runs on
    the same slices, so the trainer and the engine hold identical bits. The gradient reaches ``a`` and ``b``.
    """
    return (base.float() + scale * (b.float() @ a.float())).to(base.dtype)


def _merged(module, split=None, merge: bool = True):
    """The base weight of ``module``, split into HF tensors by ``split``, with its adapter merged into each."""
    base, adapter = _unwrap(module)
    parts = split(base.weight, None) if split is not None else (base.weight,)
    if adapter is not None and merge:
        a, b, scale = _lora_factors(adapter)
        b_parts = split(b, b.shape[-1]) if split is not None else (b,)
        parts = tuple(merge_lora(w, a, b_part, scale) for w, b_part in zip(parts, b_parts))
    return parts if split is not None else parts[0]


def hc_weights(hc) -> Tuple[Tensor, Tensor, Optional[Tensor], Tensor]:
    """``(norm, down, inject or None, up)`` of a ``Qwen4ExpGatedResidual`` (already in the HF layout)."""
    inject = hc.block_inject_weight.weight if hc.block_inject_weight is not None else None
    return hc.hc_norm.weight, hc.input_mix_weight_down.weight, inject, hc.input_mix_weight_up.weight


def _factors(module, split=None) -> Optional[ops.LoRAFactors]:
    """The adapter of ``module`` as per-request factors: ``B`` split into vLLM's output slices, ``A`` shared."""
    _, adapter = _unwrap(module)
    if adapter is None:
        return None
    a, b, scale = _lora_factors(adapter)
    b_parts = tuple(split(b, b.shape[-1])) if split is not None else (b,)
    return ops.LoRAFactors((a,) * len(b_parts), b_parts, scale)


def _present(**factors) -> dict:
    return {name: f for name, f in factors.items() if f is not None}


def gdn_weights(gdn, config, merge: bool = True) -> Tuple[Tensor, ...]:
    """``(qkv, z, b, a, conv, A_log, dt_bias, norm, out)`` of a megatron-core GatedDeltaNet at TP = 1.

    ``in_proj`` groups its rows by key head (``split_gdn_linear_weights``); the output norm is zero-centered,
    and the weight export adds 1 in the parameter dtype, as here. An ``in_proj`` adapter is merged the way
    megatron-bridge exports it: the delta of the fused tensor in the adapter dtype, split, then added.
    """
    from megatron.bridge.models.conversion.param_mapping import (
        _split_gdn_grouped_to_separate,
        split_gdn_linear_weights,
    )

    def split(weight, feature_dim=None):
        qkvz, ba = split_gdn_linear_weights(config, weight, tp_size=1, feature_dim=feature_dim)
        return _split_gdn_grouped_to_separate(config, qkvz, ba, feature_dim=feature_dim)

    in_proj, adapter = _unwrap(gdn.in_proj)
    projections = split(in_proj.weight)
    if adapter is not None and merge:
        a, b, scale = _lora_factors(adapter)
        delta = torch.zeros_like(in_proj.weight) + scale * (b @ a)
        projections = tuple((w + d).to(w.dtype) for w, d in zip(projections, split(delta)))
    return (
        *projections,
        gdn.conv1d.weight,
        gdn.A_log,
        gdn.dt_bias,
        gdn.out_norm.weight + 1,
        _merged(gdn.out_proj, merge=merge),
    )


def gdn_lora(gdn, config) -> dict:
    """Per-request adapters of a GatedDeltaNet on vLLM's packed projections ``[qkv; z]`` and ``[b; a]``."""
    from megatron.bridge.models.conversion.param_mapping import (
        _split_gdn_grouped_to_separate,
        split_gdn_linear_weights,
    )

    def split(weight, feature_dim):
        qkvz, ba = split_gdn_linear_weights(config, weight, tp_size=1, feature_dim=feature_dim)
        return _split_gdn_grouped_to_separate(config, qkvz, ba, feature_dim=feature_dim)

    in_proj = _factors(gdn.in_proj, split)
    qkvz = ba = None
    if in_proj is not None:
        qkvz = ops.LoRAFactors(in_proj.a[:2], in_proj.b[:2], in_proj.scaling)
        ba = ops.LoRAFactors(in_proj.a[2:], in_proj.b[2:], in_proj.scaling)
    return _present(qkvz=qkvz, ba=ba, out=_factors(gdn.out_proj))


def attention_weights(attention, config, merge: bool = True) -> Tuple[Tensor, ...]:
    """``(q_and_gate, k, v, index_qk, q_norm, k_norm, index_q_norm, index_k_norm, o)`` of the gated attention.

    ``linear_qkv`` interleaves ``[q, gate, k, v]`` per query group (``split_qkv_weights``); the HF ``q_proj``
    holds ``[q; gate]`` per head.
    """
    from megatron.bridge.models.conversion.param_mapping import split_qkv_weights

    q, k, v = _merged(attention.linear_qkv, lambda w, dim: split_qkv_weights(config, w, feature_dim=dim), merge)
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
        _merged(attention.linear_proj, merge=merge),
    )


def attention_lora(attention, config) -> dict:
    """Per-request adapters of the gated attention on vLLM's packed ``[q; k; v]`` projection and on ``o``."""
    from megatron.bridge.models.conversion.param_mapping import split_qkv_weights

    qkv = _factors(attention.linear_qkv, lambda w, dim: split_qkv_weights(config, w, feature_dim=dim))
    return _present(qkv=qkv, o=_factors(attention.linear_proj))


def _expert_weights(linear, num_experts: int) -> Tensor:
    """``[E, out, in]`` from a TE grouped linear (``weight0`` .. ``weight{E-1}``), with its adapter merged.

    An adapter shared by all experts gives every expert the same delta. megatron-bridge computes it once per
    expert from the same factors, so one product has the same bits.
    """
    base, adapter = _unwrap(linear)
    weights = [getattr(base, f"weight{i}") for i in range(num_experts)]
    if adapter is None:
        return torch.stack(weights)
    if adapter.linear_in.weight.ndim == 2 and adapter.linear_out.weight.ndim == 2:
        a, b, scale = _lora_factors(adapter)
        delta = scale * (b.float() @ a.float())
        return torch.stack([(w.float() + delta).to(w.dtype) for w in weights])
    return torch.stack([merge_lora(w, *_lora_factors(adapter, i)) for i, w in enumerate(weights)])


def moe_weights(mlp, config, merge: bool = True, stack_experts: bool = True) -> Tuple[Optional[Tensor], ...]:
    """``(router, gate_up [E, 2I, C], down [E, C, I], shared_gate, shared_up, shared_down, shared_expert_gate)``.

    Megatron's ``linear_fc1`` holds ``[gate; up]`` at TP = 1, as the HF ``gate_up_proj`` does. The shared
    expert's HF checkpoint stores gate and up separately, so its adapter is merged into each half.
    """
    experts, shared = mlp.experts, mlp.shared_experts
    router, router_adapter = _unwrap(mlp.router)
    if router_adapter is not None:
        raise NotImplementedError("qwen4_bit_exact does not support LoRA on the MoE router")
    expert_linears = (
        [m for e in experts.local_experts for m in (e.linear_fc1, e.linear_fc2)]
        if hasattr(experts, "local_experts")
        else [experts.linear_fc1, experts.linear_fc2]
    )
    if not merge and any(_unwrap(m)[1] is not None for m in expert_linears):
        raise NotImplementedError(
            "qwen4_bit_exact with per-request LoRA does not support adapters on the routed experts: vLLM has no "
            "LoRA path for them on the bit-exact MoE kernel. Exclude them from the LoRA targets, or use "
            "lora_config.merge_lora=true."
        )
    if not stack_experts:
        gate_up = down = None
    elif hasattr(experts, "local_experts"):
        gate_up = torch.stack([_merged(e.linear_fc1) for e in experts.local_experts])
        down = torch.stack([_merged(e.linear_fc2) for e in experts.local_experts])
    else:
        gate_up = _expert_weights(experts.linear_fc1, experts.num_local_experts)
        down = _expert_weights(experts.linear_fc2, experts.num_local_experts)
    shared_gate, shared_up = _merged(shared.linear_fc1, lambda w, dim: w.chunk(2, dim=0), merge)
    shared_down = _merged(shared.linear_fc2, merge=merge)
    return (router.weight, gate_up, down, shared_gate, shared_up, shared_down, shared.gate_weight)


_EXPERT_LAYOUTS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def frozen_experts(mlp, config) -> Optional[ops.FrozenExperts]:
    """The routed expert weights of ``mlp`` in the MoE kernel's layout, kept between calls, or None.

    None when the cache is off, or when an expert weight can change in training: it needs a gradient or has an
    adapter. A weight written in place (a checkpoint load) makes the next call convert again.
    """
    if not getattr(config, "qwen4_bit_exact_cache_expert_layout", False):
        return None
    experts = mlp.experts
    if hasattr(experts, "local_experts"):
        return None
    linears = [_unwrap(experts.linear_fc1), _unwrap(experts.linear_fc2)]
    if any(adapter is not None for _, adapter in linears):
        return None
    weights = [[getattr(base, f"weight{i}") for i in range(experts.num_local_experts)] for base, _ in linears]
    if any(w.requires_grad for group in weights for w in group):
        return None

    def plain():
        return torch.stack(weights[0]), torch.stack(weights[1])

    versions = tuple(w._version for group in weights for w in group)
    entry = _EXPERT_LAYOUTS.get(mlp)
    if entry is None or entry[0] != versions:
        entry = _EXPERT_LAYOUTS[mlp] = (versions, ops.moe_block_layout(*plain()))
    return ops.FrozenExperts(block_layout=entry[1], plain=plain)


def moe_lora(mlp) -> dict:
    """Per-request adapters of the shared expert on vLLM's packed ``[gate; up]`` projection and on ``down``."""
    shared = mlp.shared_experts
    return _present(
        shared_gate_up=_factors(shared.linear_fc1, lambda w, dim: w.chunk(2, dim=0)),
        shared_down=_factors(shared.linear_fc2),
    )


_LORA_KERNELS: dict = {}


def per_request_lora(config, device) -> Optional[dict]:
    """Keyword arguments that put an op in per-request LoRA mode, or None in merged mode or without LoRA."""
    if getattr(config, "qwen4_bit_exact_merge_lora", True):
        return None
    max_rank = int(getattr(config, "qwen4_bit_exact_max_lora_rank", 0))
    if max_rank <= 0:
        raise ValueError("Per-request LoRA needs qwen4_bit_exact_max_lora_rank (the engines' max_lora_rank)")
    kernel = _LORA_KERNELS.get((device, max_rank))
    if kernel is None:
        from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (
            VLLMLoRAKernel,
        )

        kernel = _LORA_KERNELS[(device, max_rank)] = VLLMLoRAKernel(device, max_lora_rank=max_rank)
    return dict(lora_kernel=kernel, max_lora_rank=max_rank)


# ------------------------------------------------------------------------------------------------
# Packed-sequence context
# ------------------------------------------------------------------------------------------------

_ROPE_CACHE: dict = {}


_PACKED_CONTEXT = "_skyrl_bit_exact_context"


def packed_context(packed_seq_params, num_tokens: int, device) -> Tuple[Tensor, Tensor]:
    """``(cu_seqlens, positions)`` of a packed micro-batch; positions restart at 0 in every sequence.

    The first layer of a micro-batch builds them and stores them on ``packed_seq_params``. ``cu_seqlens`` carries
    its bounds as a Python list (``attach_host_bounds``). So the other layers, and the ops, do not sync with
    the device to read them.
    """
    if packed_seq_params is None:
        raise NotImplementedError("qwen4_bit_exact needs packed sequences (trainer.remove_microbatch_padding=true).")
    cached = getattr(packed_seq_params, _PACKED_CONTEXT, None)
    if cached is not None and cached[0] == (num_tokens, torch.device(device)):
        return cached[1], cached[2]
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    bounds = [int(b) for b in cu.tolist()]
    if bounds[-1] != num_tokens:
        raise ValueError(f"cu_seqlens covers {bounds[-1]} tokens, the hidden state has {num_tokens}")
    cu = attach_host_bounds(cu.to(device=device, dtype=torch.int64), bounds)
    lengths = cu[1:] - cu[:-1]
    starts = torch.repeat_interleave(cu[:-1], lengths, output_size=num_tokens)
    positions = torch.arange(num_tokens, device=device) - starts
    setattr(packed_seq_params, _PACKED_CONTEXT, ((num_tokens, torch.device(device)), cu, positions))
    return cu, positions


def expert_parallel_counts(packed_seq_params, group, num_rows: int, device) -> List[int]:
    """The row count of every rank of ``group``, gathered once per micro-batch and stored on ``packed_seq_params``."""
    key = f"_skyrl_bit_exact_ep_counts_{id(group)}_{num_rows}"
    counts = getattr(packed_seq_params, key, None)
    if counts is None:
        counts = expert_parallel.token_counts(num_rows, group, device)
        setattr(packed_seq_params, key, counts)
    return counts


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


def _engine_merges_shared(config) -> bool:
    """An engine with data or expert parallel > 1 adds the shared expert to the routed output in its MoE block."""
    return bool(getattr(config, "qwen4_bit_exact_engine_merges_shared", False))


def _engine_block(pending, merged: bool):
    """The MoE block output of the previous layer as the engine passes it to the next gated-residual write."""
    return pending[0] if merged else pending


def _native_backward(config) -> dict:
    """``native_backward=True`` for the GDN and MoE ops when ``qwen4_bit_exact_native_backward`` is set."""
    if not getattr(config, "qwen4_bit_exact_native_backward", False):
        return {}
    from skyrl.backends.skyrl_train.kernels.bit_exact import native_backward

    native_backward.require()
    return dict(native_backward=True)


def expert_parallel_group():
    from megatron.core import parallel_state

    return parallel_state.get_expert_model_parallel_group()


def layer_forward(layer, hidden_states: Tensor, packed_seq_params) -> Tensor:
    """Bit-exact ``Qwen4ExpTransformerLayer.forward``; returns the next layer's carry."""
    config = layer.config
    c, n, eps = config.hidden_size, config.qwen4_hc_count, config.layernorm_epsilon

    if layer.expand_input:
        embedding = hidden_states.squeeze(1)
        residual, pending, injection = embedding.repeat(1, n), None, None
    else:
        residual, pending, injection = unpack_carry(hidden_states, c, n)
        pending = _engine_block(pending, _engine_merges_shared(config))
    layout = getattr(layer, "cp_layout", None)
    if layout is not None and layout.size == 1:
        layout = None
    # Under context parallel (CP) ``residual`` holds this rank's rows. ``cu`` and ``positions`` cover all rows.
    num_tokens = residual.shape[0] * (layout.size if layout is not None else 1)
    cu, positions = packed_context(packed_seq_params, num_tokens, residual.device)

    def whole_sequences(op, *rows):
        """Runs ``op`` on all rows of the sequences (gathered over CP) and keeps this rank's rows."""
        if layout is None:
            return op(*rows)
        out = op(*(cp_ops.gather_sequence(r, layout) for r in rows))
        return out.index_select(0, layout.positions)

    if layer.ple is not None:
        if pending is not None:
            residual = ops.hc_combine_op(residual, pending, injection, hc_count=n)
            pending = injection = None
        ple = layer.ple
        with torch.no_grad():
            embedding = ple._lookup(ple._ngram_ids(ple._tokens)).to(residual.dtype)
        residual = whole_sequences(
            lambda res: ops.ple_op(
                res,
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
            ),
            residual,
        )

    attn_hc = hc_weights(layer.attn_hyper_connection)
    if pending is None:
        mixed, injection = ops.hc_mix_op(residual, *attn_hc, hc_count=n, eps=eps)
    else:
        residual, mixed, injection = ops.hc_combine_and_mix_op(
            residual, pending, injection, *attn_hc, hc_count=n, eps=eps
        )

    per_request = per_request_lora(config, mixed.device)
    native = _native_backward(config)
    merge = per_request is None

    def adapters(factors):
        return {} if merge else dict(lora=factors(), **per_request)

    if layer._qwen4_is_gdn:
        attn_out = ops.gdn_op(
            mixed,
            *gdn_weights(layer.self_attention, config, merge),
            cu,
            num_k_heads=config.linear_num_key_heads,
            head_k_dim=config.linear_key_head_dim,
            num_v_heads=config.linear_num_value_heads,
            head_v_dim=config.linear_value_head_dim,
            eps=eps,
            **adapters(lambda: gdn_lora(layer.self_attention, config)),
            **(dict(cp_layout=layout) if layout is not None else {}),
            **native,
        )
    else:
        attn_out = ops.qsa_op(
            mixed,
            *attention_weights(layer.self_attention, config, merge),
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
            **adapters(lambda: attention_lora(layer.self_attention, config)),
            **(dict(cp_layout=layout) if layout is not None else {}),
        )

    residual, mlp_in, injection = ops.hc_combine_and_mix_op(
        residual, attn_out, injection, *hc_weights(layer.mlp_hyper_connection), hc_count=n, eps=eps
    )
    frozen = frozen_experts(layer.mlp, config)
    engine_ep = getattr(config, "qwen4_bit_exact_engine_ep_size", 1)
    merge_shared = _engine_merges_shared(config)
    moe_out = ops.moe_op(
        mlp_in,
        *moe_weights(layer.mlp, config, merge, stack_experts=frozen is None),
        **(dict(frozen_experts=frozen) if frozen is not None else {}),
        **(
            dict(
                ep_group=expert_parallel_group(),
                ep_counts=expert_parallel_counts(
                    packed_seq_params, expert_parallel_group(), mlp_in.shape[0], mlp_in.device
                ),
            )
            if config.expert_model_parallel_size > 1
            else {}
        ),
        **(dict(engine_ep_size=engine_ep) if engine_ep > 1 else {}),
        **(dict(merge_shared=True) if merge_shared else {}),
        top_k=config.moe_router_topk,
        **adapters(lambda: moe_lora(layer.mlp)),
        **native,
    )
    if merge_shared:
        # The merged output rides in the routed slot of the carry; the next layer reads that slot alone.
        moe_out = (moe_out, torch.zeros_like(moe_out), moe_out.new_zeros(moe_out.shape[0], 1))
    return pack_carry(residual, *moe_out, injection)


def final_mixer_forward(mixer, hidden_states: Tensor) -> Tensor:
    """Bit-exact ``Qwen4ExpFinalMixer.forward``: writes the last MoE output and contracts the streams."""
    c, n = mixer.hidden_size, mixer.hc_count
    residual, pending, injection = unpack_carry(hidden_states, c, n)
    pending = _engine_block(pending, getattr(mixer, "engine_merges_shared", False))
    _, mixed, _ = ops.hc_combine_and_mix_op(
        residual, pending, injection, *hc_weights(mixer), hc_count=n, eps=mixer.hc_norm.eps
    )
    return mixed.unsqueeze(1)


def validate_config(config) -> None:
    """Rejects the parallel layouts and options that the bit-exact forward does not reproduce."""
    unsupported = {
        "tensor_model_parallel_size": config.tensor_model_parallel_size,
        "pipeline_model_parallel_size": config.pipeline_model_parallel_size,
        "expert_tensor_parallel_size": config.expert_tensor_parallel_size or 1,
    }
    bad = {k: v for k, v in unsupported.items() if v != 1}
    if bad:
        raise NotImplementedError(f"qwen4_bit_exact supports only TP = PP = ETP = 1, got {bad}")
    if config.sequence_parallel:
        raise NotImplementedError("qwen4_bit_exact does not support sequence parallelism.")
    if config.params_dtype != torch.bfloat16:
        raise NotImplementedError(f"qwen4_bit_exact needs BF16 parameters, got {config.params_dtype}")
    if len(config.qwen4_mrope_section) != 3:
        raise ValueError(f"qwen4_mrope_section must have 3 entries, got {config.qwen4_mrope_section}")

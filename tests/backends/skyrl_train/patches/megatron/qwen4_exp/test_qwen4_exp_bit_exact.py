"""The Qwen4 bit-exact wiring (``qwen4_exp/bit_exact.py``) on CPU, with the ops' PyTorch references in place of
the vLLM kernels.

A two-layer GDN + MoE model with a PLE layer, built from an HF ``Qwen4ExpTextModel``: its weights go into the
Megatron layouts through megatron-bridge's own merge functions, and the wired stack (embedding, two layers,
final mixer) must reproduce HF's last hidden state. This checks the weight views, the deferred MoE writes and
the PLE placement. The attention layer's wiring is checked for its weight views only.

Tiny configs, fp32, CPU.
"""

import types

import pytest
import torch

pytest.importorskip("megatron.bridge", reason="requires the megatron extra")
hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from megatron.bridge.models.conversion.param_mapping import (  # noqa: E402
    _fuse_gdn_separate_to_grouped,
    merge_gdn_linear_weights,
    merge_qkv_weights,
)

from skyrl.backends.skyrl_train.kernels.bit_exact import (  # noqa: E402
    qwen4_ops as ops,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp import (  # noqa: E402
    bit_exact,
)

pytestmark = pytest.mark.megatron

H, N, EOS, E, TOP_K = 64, 4, 7, 8, 3


def _hf_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(
        hidden_size=H,
        hc_count=N,
        hc_lowrank=16,
        vocab_size=500,
        ngram_vocab_size_base=1000,
        ngram_size=3,
        heads_per_ngram=8,
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ple_layer_ids=[2],
        eos_token_id=EOS,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        rms_norm_eps=1e-6,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        num_experts=E,
        num_experts_per_tok=TOP_K,
        norm_topk_prob=True,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
    )


def _megatron_config(c):
    return types.SimpleNamespace(
        hidden_size=c.hidden_size,
        layernorm_epsilon=c.rms_norm_eps,
        sequence_parallel=False,
        qwen4_hc_count=c.hc_count,
        qwen4_hc_lowrank=c.hc_lowrank,
        qwen4_ple_embed_dim=c.ple_embed_dim,
        qwen4_ngram_size=c.ngram_size,
        qwen4_heads_per_ngram=c.heads_per_ngram,
        qwen4_eos_token_id=EOS,
        qwen4_ple_conv_kernel_size=c.ple_conv_kernel_size,
        qwen4_hf_path=None,
        qwen4_ple_hf_prefix=None,
        qwen4_bit_exact=True,
        linear_num_key_heads=c.linear_num_key_heads,
        linear_num_value_heads=c.linear_num_value_heads,
        linear_key_head_dim=c.linear_key_head_dim,
        linear_value_head_dim=c.linear_value_head_dim,
        num_attention_heads=c.num_attention_heads,
        num_query_groups=c.num_key_value_heads,
        kv_channels=c.head_dim,
        attention_output_gate=True,
        num_moe_experts=c.num_experts,
        moe_router_topk=c.num_experts_per_tok,
    )


class _ReferenceOps:
    """The ops of ``qwen4_ops`` with their references for the kernels (``bit_exact`` calls these names)."""

    @staticmethod
    def hc_mix_op(residual, norm, down, inject, up, *, hc_count, eps):
        mixed, logits = ops.hc_mix_reference(residual, norm, down, inject, up, eps, hc_count)
        return mixed if inject is None else (mixed, logits)

    @staticmethod
    def hc_combine_op(residual, block_output, injection, *, hc_count):
        return ops.hc_combine_reference(residual, ops._moe_block_output_reference(block_output), injection, hc_count)

    @staticmethod
    def hc_combine_and_mix_op(residual, block_output, injection, norm, down, inject, up, *, hc_count, eps):
        new = ops.hc_combine_reference(residual, ops._moe_block_output_reference(block_output), injection, hc_count)
        mixed, logits = ops.hc_mix_reference(new, norm, down, inject, up, eps, hc_count)
        return new, mixed, logits

    @staticmethod
    def ple_op(residual, embedding, *weights_and_cu, hc_count, eps, dilation):
        return ops.ple_reference(residual, embedding, *weights_and_cu, hc_count=hc_count, eps=eps, dilation=dilation)

    @staticmethod
    def gdn_op(x, *weights_and_cu, **geometry):
        return ops.gdn_reference(x, *weights_and_cu, **geometry)

    @staticmethod
    def moe_op(x, *weights, top_k):
        return ops.moe_reference(x, *weights, top_k=top_k)


def _randomize(module):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.normal_(0, 0.3)
            if name.endswith("A_log"):
                p.uniform_(-2.0, 1.0)


def _gated_residual(ref, cfg, final=False):
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.modules import (
        Qwen4ExpFinalMixer,
        Qwen4ExpGatedResidual,
    )

    module = Qwen4ExpFinalMixer(cfg) if final else Qwen4ExpGatedResidual(cfg)
    module.load_state_dict(ref.state_dict())
    return module


def _megatron_gdn(ref, cfg):
    qkvz, ba = _fuse_gdn_separate_to_grouped(
        cfg, ref.in_proj_qkv.weight, ref.in_proj_z.weight, ref.in_proj_b.weight, ref.in_proj_a.weight
    )
    p = torch.nn.Parameter
    return types.SimpleNamespace(
        in_proj=types.SimpleNamespace(weight=p(merge_gdn_linear_weights(cfg, qkvz, ba, tp_size=1).detach())),
        conv1d=types.SimpleNamespace(weight=ref.conv1d.weight),
        A_log=ref.A_log,
        dt_bias=ref.dt_bias,
        out_norm=types.SimpleNamespace(weight=p((ref.norm.weight - 1).detach())),  # zero-centered in Megatron
        out_proj=types.SimpleNamespace(weight=ref.out_proj.weight),
    )


def _megatron_moe(ref):
    fc1 = types.SimpleNamespace(**{f"weight{i}": ref.experts.gate_up_proj[i] for i in range(E)})
    fc2 = types.SimpleNamespace(**{f"weight{i}": ref.experts.down_proj[i] for i in range(E)})
    shared = ref.shared_expert
    return types.SimpleNamespace(
        router=types.SimpleNamespace(weight=ref.gate.weight),
        experts=types.SimpleNamespace(linear_fc1=fc1, linear_fc2=fc2),
        shared_experts=types.SimpleNamespace(
            linear_fc1=types.SimpleNamespace(weight=torch.cat([shared.gate_proj.weight, shared.up_proj.weight])),
            linear_fc2=types.SimpleNamespace(weight=shared.down_proj.weight),
            gate_weight=ref.shared_expert_gate.weight,
        ),
    )


def _megatron_layer(ref_layer, cfg, index, tokens, cu):
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.modules import (
        Qwen4ExpPLE,
    )

    ple = None
    if ref_layer.ple is not None:
        ple = Qwen4ExpPLE(cfg, ple_layer_index=0)
        ple.load_state_dict({k: v for k, v in ref_layer.ple.state_dict().items() if not k.startswith("ple_embedding.")})
        emb = ref_layer.ple.ple_embedding
        ple.set_table(
            emb.ngram_embedding.weight.detach().clone(),
            0,
            emb.layer_multipliers.clone(),
            emb.ngram_heads_vocab_sizes.clone(),
            emb.ngram_heads_offsets.clone(),
        )
        ple.set_tokens(tokens, cu)
    return types.SimpleNamespace(
        config=cfg,
        expand_input=index == 0,
        ple=ple,
        attn_hyper_connection=_gated_residual(ref_layer.attn_hyper_connection, cfg),
        mlp_hyper_connection=_gated_residual(ref_layer.mlp_hyper_connection, cfg),
        _qwen4_is_gdn=True,
        self_attention=_megatron_gdn(ref_layer.linear_attn, cfg),
        mlp=_megatron_moe(ref_layer.mlp),
    )


def test_wired_stack_matches_hf(monkeypatch):
    monkeypatch.setattr(bit_exact, "ops", _ReferenceOps)
    c = _hf_config()
    ref = hf.Qwen4ExpTextModel(c)
    _randomize(ref)
    cfg = _megatron_config(c)

    torch.manual_seed(1)
    tokens = torch.randint(10, c.vocab_size, (37,))
    tokens[[4, 5, 20]] = EOS
    cu = torch.tensor([0, len(tokens)])
    packed = types.SimpleNamespace(cu_seqlens_q=cu, cu_seqlens_q_padded=None)
    layers = [_megatron_layer(layer, cfg, i, tokens, cu) for i, layer in enumerate(ref.layers)]
    mixer = _gated_residual(ref.hyper_connection_mixer, cfg, final=True)
    mixer.hc_norm.eps = c.rms_norm_eps

    with torch.no_grad():
        # HF's model forward builds the QSA mask, which needs an attention layer: run its layers directly.
        expected = ref.embed_tokens(tokens)[None].repeat(1, 1, N)
        for layer in ref.layers:
            expected = layer(expected, position_embeddings=None, ple_input_ids=tokens[None])
        expected = ref.hyper_connection_mixer(expected)[0]
        hidden = ref.embed_tokens(tokens)[:, None]
        for layer in layers:
            hidden = bit_exact.layer_forward(layer, hidden, packed)
        got = bit_exact.final_mixer_forward(mixer, hidden)[:, 0]
    torch.testing.assert_close(got, expected, rtol=2e-3, atol=2e-4)


def test_attention_weight_views_match_hf():
    c = _hf_config()
    cfg = _megatron_config(c)
    c.layer_types = ["full_attention", "linear_attention"]
    ref = hf.Qwen4ExpTextAttention(c, layer_idx=0)
    _randomize(ref)
    attention = types.SimpleNamespace(
        linear_qkv=types.SimpleNamespace(
            weight=merge_qkv_weights(cfg, ref.q_proj.weight, ref.k_proj.weight, ref.v_proj.weight)
        ),
        q_layernorm=types.SimpleNamespace(weight=ref.q_norm.weight),
        k_layernorm=types.SimpleNamespace(weight=ref.k_norm.weight),
        linear_proj=types.SimpleNamespace(weight=ref.o_proj.weight),
        indexer=types.SimpleNamespace(
            index_qk_proj=types.SimpleNamespace(weight=torch.randn(5, H)),
            q_layernorm=types.SimpleNamespace(weight=torch.randn(16)),
            k_layernorm=types.SimpleNamespace(weight=torch.randn(16)),
        ),
    )
    q, k, v, *_, o = bit_exact.attention_weights(attention, cfg)
    for got, want in ((q, ref.q_proj.weight), (k, ref.k_proj.weight), (v, ref.v_proj.weight), (o, ref.o_proj.weight)):
        assert torch.equal(got, want)


def test_weight_views_pass_gradients_to_the_megatron_parameters():
    c = _hf_config()
    cfg = _megatron_config(c)
    ref = hf.Qwen4ExpTextGatedDeltaNet(c, layer_idx=0)
    _randomize(ref)
    gdn = _megatron_gdn(ref, cfg)
    qkv, z, b, a, *_, norm, _ = bit_exact.gdn_weights(gdn, cfg)
    assert torch.equal(qkv, ref.in_proj_qkv.weight) and torch.equal(z, ref.in_proj_z.weight)
    assert torch.equal(b, ref.in_proj_b.weight) and torch.equal(a, ref.in_proj_a.weight)
    torch.testing.assert_close(norm, ref.norm.weight)

    (qkv.sum() * 2 + z.sum() + b.sum() * 3 + a.sum() * 4).backward()
    grad = gdn.in_proj.weight.grad
    assert sorted(grad.unique().tolist()) == [1.0, 2.0, 3.0, 4.0]


def test_carry_round_trip_and_positions():
    t = 9
    residual, routed, shared = torch.randn(t, N * H), torch.randn(t, H), torch.randn(t, H)
    gate, injection = torch.randn(t, 1), torch.randn(t, N)
    carry = bit_exact.pack_carry(residual, routed, shared, gate, injection)
    assert carry.shape == (t, 1, bit_exact.carry_width(H, N))
    res, (r, s, g), inj = bit_exact.unpack_carry(carry, H, N)
    for got, want in ((res, residual), (r, routed), (s, shared), (g, gate), (inj, injection)):
        assert torch.equal(got, want)

    packed = types.SimpleNamespace(cu_seqlens_q=torch.tensor([0, 2, 7, 9]), cu_seqlens_q_padded=None)
    cu, positions = bit_exact.packed_context(packed, t, torch.device("cpu"))
    assert cu.tolist() == [0, 2, 7, 9]
    assert positions.tolist() == [0, 1, 0, 1, 2, 3, 4, 0, 1]
    with pytest.raises(NotImplementedError, match="packed sequences"):
        bit_exact.packed_context(None, t, torch.device("cpu"))


def test_vllm_bit_exact_lm_head_backend_passes_temperature_and_the_unscaled_weight(monkeypatch):
    from skyrl.backends.skyrl_train.distributed.megatron import model_utils

    seen = {}

    def stand_in(hidden, weight, targets, *, temperature, chunk_size):
        seen.update(weight=weight, temperature=temperature, chunk_size=chunk_size, hidden_dtype=hidden.dtype)
        return ops.token_logprobs_reference(hidden, weight, targets, temperature)

    monkeypatch.setattr(ops, "token_logprobs_op", stand_in)
    torch.manual_seed(0)
    # Megatron hands over FP32 hidden states next to a BF16 weight; the kernel needs one dtype.
    hidden = torch.randn(1, 10, 16).bfloat16().float().requires_grad_()
    weight = torch.randn(50, 16).bfloat16()
    target = torch.randint(0, 50, (1, 10))
    cu = torch.tensor([0, 6, 10])

    logprobs, entropy = model_utils.from_parallel_hidden_to_logprobs_packed_sequences(
        hidden,
        weight,
        target,
        cu,
        unpacked_seqlen=6,
        vocab_start_index=0,
        vocab_end_index=50,
        group=None,
        chunk_size=4,
        temperature=0.7,
        fused_backend="vllm_bit_exact",
        return_entropy=True,
    )
    assert seen["weight"] is weight and seen["temperature"] == 0.7 and seen["chunk_size"] == 4
    assert seen["hidden_dtype"] == torch.bfloat16
    assert logprobs.shape == entropy.shape == (2, 5)  # one logprob per predicted token
    assert entropy.isfinite().all() and not entropy.requires_grad
    logprobs.sum().backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0


def _bit_exact_cfg(kv_cache_dtype="nvfp4", indexer_kv_dtype="fp8"):
    from skyrl.train.config import SkyRLTrainConfig

    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.fused_lm_head_logprob = True
    cfg.trainer.fused_lm_head_logprob_backend = "vllm_bit_exact"
    cfg.trainer.policy.megatron_config.transformer_config_kwargs = {"qwen4_bit_exact": True}
    cfg.generator.sampling_params.additional_kwargs = {"min_tokens": 0}
    cfg.generator.inference_engine.engine_init_kwargs = {
        "kv_cache_dtype": kv_cache_dtype,
        "attention_config": {"indexer_kv_dtype": indexer_kv_dtype},
    }
    return cfg


def test_config_check_requires_the_nvfp4_kv_cache_and_the_bit_exact_lm_head(monkeypatch):
    from skyrl.train.utils.utils import _validate_qwen4_bit_exact_cfg

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    _validate_qwen4_bit_exact_cfg(_bit_exact_cfg())

    with pytest.raises(ValueError, match="kv_cache_dtype=nvfp4"):
        _validate_qwen4_bit_exact_cfg(_bit_exact_cfg(kv_cache_dtype="auto"))
    with pytest.raises(ValueError, match="indexer_kv_dtype=fp8"):
        _validate_qwen4_bit_exact_cfg(_bit_exact_cfg(indexer_kv_dtype="bfloat16"))

    cfg = _bit_exact_cfg()
    cfg.trainer.fused_lm_head_logprob_backend = "torch"
    with pytest.raises(ValueError, match="vllm_bit_exact"):
        _validate_qwen4_bit_exact_cfg(cfg)

    cfg = _bit_exact_cfg()
    cfg.generator.sampling_params.additional_kwargs = None
    with pytest.raises(ValueError, match="min_tokens=0"):
        _validate_qwen4_bit_exact_cfg(cfg)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT=1"):
        _validate_qwen4_bit_exact_cfg(_bit_exact_cfg())

    off = _bit_exact_cfg(kv_cache_dtype="auto")
    off.trainer.policy.megatron_config.transformer_config_kwargs = {}
    _validate_qwen4_bit_exact_cfg(off)


def test_min_tokens_can_be_overridden_for_vllm():
    from skyrl.backends.skyrl_train.inference_servers.engine_utils import (
        get_vllm_sampling_params,
    )
    from skyrl.train.config import SkyRLTrainConfig

    params = SkyRLTrainConfig().generator.sampling_params
    assert get_vllm_sampling_params(params)["min_tokens"] == 1
    params.additional_kwargs = {"min_tokens": 0, "temperature": 0.123}
    out = get_vllm_sampling_params(params)
    assert out["min_tokens"] == 0
    assert out["temperature"] == params.temperature  # other typed keys still win over additional_kwargs

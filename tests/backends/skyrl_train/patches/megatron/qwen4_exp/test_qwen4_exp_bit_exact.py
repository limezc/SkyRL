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
        expert_model_parallel_size=1,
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
    def gdn_op(x, *weights_and_cu, lora=None, lora_kernel=None, max_lora_rank=0, cp_layout=None, **geometry):
        if cp_layout is not None:
            return ops.gdn_reference_cp(x, *weights_and_cu, cp_layout, lora=lora, **geometry)
        return ops.gdn_reference(x, *weights_and_cu, lora=lora, **geometry)

    @staticmethod
    def moe_op(x, *weights, top_k, lora=None, lora_kernel=None, max_lora_rank=0):
        return ops.moe_reference(x, *weights, top_k=top_k, lora=lora)

    LoRAFactors = ops.LoRAFactors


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
        experts=types.SimpleNamespace(linear_fc1=fc1, linear_fc2=fc2, num_local_experts=E),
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


def _tensors_needing_grad(obj, seen=None):
    """Every tensor that needs a gradient under ``obj`` (modules and namespaces), once each."""
    seen = {} if seen is None else seen
    if isinstance(obj, torch.Tensor):
        if obj.requires_grad:
            seen.setdefault(id(obj), obj)
    elif isinstance(obj, torch.nn.Module):
        for p in obj.parameters():
            _tensors_needing_grad(p, seen)
    elif isinstance(obj, types.SimpleNamespace):
        for v in vars(obj).values():
            _tensors_needing_grad(v, seen)
    return list(seen.values())


def _wired_cp_worker(rank, world_size, init_file):
    import torch.distributed as dist

    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        CPLayout,
    )

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    torch.cuda.current_device = lambda: "cpu"  # megatron-core's gather allocates on the current CUDA device
    bit_exact.ops = _ReferenceOps
    c = _hf_config()
    ref = hf.Qwen4ExpTextModel(c)
    _randomize(ref)
    cfg = _megatron_config(c)
    torch.manual_seed(1)
    cu = torch.tensor([0, 16, 40])  # sequence lengths are multiples of 2 * CP
    tokens = torch.randint(10, c.vocab_size, (int(cu[-1]),))
    tokens[[4, 5, 20]] = EOS
    packed = types.SimpleNamespace(cu_seqlens_q=cu, cu_seqlens_q_padded=cu)
    layout = CPLayout.build(cu, dist.group.WORLD)
    grad_out = torch.randn(int(cu[-1]), H)

    def run(cp):
        layers = [_megatron_layer(layer, cfg, i, tokens, cu) for i, layer in enumerate(ref.layers)]
        for layer in layers:
            layer.cp_layout = layout if cp else None
            if cp and layer.ple is not None:
                layer.ple.set_tokens(tokens[layout.positions], cu, layout)
        mixer = _gated_residual(ref.hyper_connection_mixer, cfg, final=True)
        mixer.hc_norm.eps = c.rms_norm_eps
        rows = layout.positions if cp else slice(None)
        hidden = ref.embed_tokens(tokens)[rows][:, None]
        for layer in layers:
            hidden = bit_exact.layer_forward(layer, hidden, packed)
        out = bit_exact.final_mixer_forward(mixer, hidden)[:, 0]
        weights = _tensors_needing_grad(types.SimpleNamespace(ref=ref, layers=layers, mixer=mixer))
        grads = torch.autograd.grad(out, weights, grad_outputs=grad_out[rows], allow_unused=True)
        return out.detach(), {tuple(w.shape) + (i,): g for i, (w, g) in enumerate(zip(weights, grads))}

    out_one, grads_one = run(cp=False)
    out_cp, grads_cp = run(cp=True)
    torch.testing.assert_close(out_cp, out_one[layout.positions], rtol=1e-4, atol=1e-5)
    assert grads_one.keys() == grads_cp.keys()
    for key, g_one in grads_one.items():
        g_cp = grads_cp[key]
        if g_one is None:
            assert g_cp is None, key
            continue
        g_cp = g_cp.clone()
        dist.all_reduce(g_cp)  # data parallel over CP sums the ranks
        # The ranks add their parts in another order than one rank does: compare in norm, not element-wise.
        assert (g_cp - g_one).norm() <= 1e-4 * g_one.norm(), key


def test_wired_stack_under_cp_matches_one_rank(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_wired_cp_worker, args=(2, str(tmp_path / "init")), nprocs=2)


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

    cfg = _bit_exact_cfg()
    cfg.trainer.policy.model.lora.rank = 16
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = False
    _validate_qwen4_bit_exact_cfg(cfg)
    kwargs = cfg.trainer.policy.megatron_config.transformer_config_kwargs
    assert kwargs["qwen4_bit_exact_merge_lora"] is False and kwargs["qwen4_bit_exact_max_lora_rank"] == 16

    # Engines spread over GPUs by data and expert parallel; the trainer learns the engine EP size.
    cfg = _bit_exact_cfg()
    cfg.generator.inference_engine.data_parallel_size = 8
    cfg.generator.inference_engine.expert_parallel_size = 8
    _validate_qwen4_bit_exact_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.transformer_config_kwargs["qwen4_bit_exact_engine_ep_size"] == 8
    assert cfg.trainer.policy.megatron_config.transformer_config_kwargs["qwen4_bit_exact_engine_merges_shared"]
    single = _bit_exact_cfg()
    _validate_qwen4_bit_exact_cfg(single)
    assert not single.trainer.policy.megatron_config.transformer_config_kwargs["qwen4_bit_exact_engine_merges_shared"]
    cfg = _bit_exact_cfg()
    cfg.generator.inference_engine.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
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


# ------------------------------------------------------------------------------------------------
# LoRA: the weight views merge each adapter exactly as megatron-bridge's merged weight export does.
# ------------------------------------------------------------------------------------------------

RANK, ALPHA = 4, 8


def _adapter(out_features, in_features, seed, experts=None):
    g = torch.Generator().manual_seed(seed)
    shape = () if experts is None else (experts,)
    return types.SimpleNamespace(
        linear_in=types.SimpleNamespace(
            weight=torch.nn.Parameter((torch.randn(*shape, RANK, in_features, generator=g) * 0.3).bfloat16())
        ),
        linear_out=types.SimpleNamespace(
            weight=torch.nn.Parameter((torch.randn(*shape, out_features, RANK, generator=g) * 0.3).bfloat16())
        ),
        alpha=ALPHA,
        dim=RANK,
    )


def _wrap(weight_or_module, seed, experts=None):
    """A megatron-bridge ``LoRALinear`` stand-in around a base weight (or a grouped linear)."""
    if isinstance(weight_or_module, torch.Tensor):
        base = types.SimpleNamespace(weight=weight_or_module)
        out_features, in_features = weight_or_module.shape
    else:
        base = weight_or_module
        out_features, in_features = base.weight0.shape
    return types.SimpleNamespace(
        to_wrap=base, adapter=_adapter(out_features, in_features, seed, experts), _adapter_enabled=True
    )


@pytest.fixture
def peft_bridge(monkeypatch):
    """A bridge whose merge functions run as in the weight export, at TP = EP = 1 without a process group."""
    from megatron.bridge.models.conversion import peft_bridge as module
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    monkeypatch.setattr(module.parallel_state, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module.parallel_state, "get_expert_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module, "unwrap_model", lambda m: m)

    class _Bridge(MegatronModelBridge):
        def provider_bridge(self, hf_pretrained):
            raise NotImplementedError

        def mapping_registry(self):
            raise NotImplementedError

    return _Bridge(), module


def _export_merge(peft_bridge, cfg, hf_weights, wrapper, prefix):
    bridge, module = peft_bridge
    weight = module.AdapterWeight(
        global_base_prefix=prefix,
        adapter_key=None,
        alpha=wrapper.adapter.alpha,
        dim=wrapper.adapter.dim,
        linear_in_weight=types.SimpleNamespace(weight=wrapper.adapter.linear_in.weight.detach()),
        linear_out_weight=types.SimpleNamespace(weight=wrapper.adapter.linear_out.weight.detach()),
    )
    model = [types.SimpleNamespace(config=cfg)]
    return bridge._merge_lora_adapter_weights(model, {k: v.detach().clone() for k, v in hf_weights.items()}, [weight])


def test_lora_weight_views_equal_the_bridge_export_merge(peft_bridge):
    c = _hf_config()
    cfg = _megatron_config(c)
    torch.manual_seed(0)

    # GDN in_proj (fused delta in the adapter dtype, split, added) and out_proj (FP32 merge).
    ref = hf.Qwen4ExpTextGatedDeltaNet(c, layer_idx=0).bfloat16()
    _randomize(ref)
    gdn = _megatron_gdn(ref, cfg)
    gdn.in_proj = _wrap(gdn.in_proj.weight, seed=1)
    gdn.out_proj = _wrap(gdn.out_proj.weight, seed=2)
    qkv, z, b, a, *_, out = bit_exact.gdn_weights(gdn, cfg)
    names = {k: f"layers.0.linear_attn.in_proj_{k}.weight" for k in ("qkv", "z", "b", "a")}
    hf_in = {names[k]: getattr(ref, f"in_proj_{k}").weight for k in names}
    want = _export_merge(peft_bridge, cfg, hf_in, gdn.in_proj, "decoder.layers.0.self_attention.in_proj")
    for got, key in ((qkv, "qkv"), (z, "z"), (b, "b"), (a, "a")):
        assert torch.equal(got, want[names[key]]), key
        assert not torch.equal(got, hf_in[names[key]])
    want = _export_merge(
        peft_bridge, cfg, {"layers.0.linear_attn.out_proj.weight": ref.out_proj.weight}, gdn.out_proj, "x.out_proj"
    )
    assert torch.equal(out, want["layers.0.linear_attn.out_proj.weight"])

    # Attention linear_qkv: the adapter's B is split like the base weight.
    c.layer_types = ["full_attention", "linear_attention"]
    att = hf.Qwen4ExpTextAttention(c, layer_idx=0).bfloat16()
    _randomize(att)
    hf_qkv = {f"layers.0.self_attn.{k}_proj.weight": getattr(att, f"{k}_proj").weight for k in "qkv"}
    attention = types.SimpleNamespace(
        linear_qkv=_wrap(merge_qkv_weights(cfg, att.q_proj.weight, att.k_proj.weight, att.v_proj.weight), seed=3),
        q_layernorm=att.q_norm,
        k_layernorm=att.k_norm,
        linear_proj=types.SimpleNamespace(weight=att.o_proj.weight),
        indexer=att.indexer,
    )
    q, k, v, *_ = bit_exact.attention_weights(attention, cfg)
    want = _export_merge(peft_bridge, cfg, hf_qkv, attention.linear_qkv, "decoder.layers.0.self_attention.linear_qkv")
    for got, key in ((q, "q"), (k, "k"), (v, "v")):
        assert torch.equal(got, want[f"layers.0.self_attn.{key}_proj.weight"]), key

    # Shared expert fc1: gate and up are separate HF tensors.
    moe = hf.Qwen4ExpTextSparseMoeBlock(c).bfloat16()
    _randomize(moe)
    mlp = _megatron_moe(moe)
    mlp.shared_experts.linear_fc1 = _wrap(mlp.shared_experts.linear_fc1.weight, seed=4)
    mlp.experts.linear_fc1 = _wrap(mlp.experts.linear_fc1, seed=5)
    mlp.experts.linear_fc2 = _wrap(mlp.experts.linear_fc2, seed=6, experts=E)
    _, gate_up, down, shared_gate, shared_up, *_ = bit_exact.moe_weights(mlp, cfg)
    hf_fc1 = {
        "layers.0.mlp.shared_expert.gate_proj.weight": moe.shared_expert.gate_proj.weight,
        "layers.0.mlp.shared_expert.up_proj.weight": moe.shared_expert.up_proj.weight,
    }
    want = _export_merge(peft_bridge, cfg, hf_fc1, mlp.shared_experts.linear_fc1, "x.mlp.shared_experts.linear_fc1")
    assert torch.equal(shared_gate, want["layers.0.mlp.shared_expert.gate_proj.weight"])
    assert torch.equal(shared_up, want["layers.0.mlp.shared_expert.up_proj.weight"])

    # Routed experts: one adapter shared by all experts (fc1), and one adapter per expert (fc2).
    bridge, _ = peft_bridge
    for i in range(E):
        fc1, fc2 = mlp.experts.linear_fc1.adapter, mlp.experts.linear_fc2.adapter
        want_fc1 = bridge._merge_single_adapter_weight(
            moe.experts.gate_up_proj[i].detach(), ALPHA, RANK, fc1.linear_in.weight, fc1.linear_out.weight
        )
        want_fc2 = bridge._merge_single_adapter_weight(
            moe.experts.down_proj[i].detach(), ALPHA, RANK, fc2.linear_in.weight[i], fc2.linear_out.weight[i]
        )
        assert torch.equal(gate_up[i], want_fc1) and torch.equal(down[i], want_fc2), i


def test_lora_weight_views_pass_gradients_to_the_adapter_only():
    c = _hf_config()
    cfg = _megatron_config(c)
    ref = hf.Qwen4ExpTextGatedDeltaNet(c, layer_idx=0)
    _randomize(ref)
    gdn = _megatron_gdn(ref, cfg)
    gdn.in_proj.weight.requires_grad_(False)
    gdn.in_proj = _wrap(gdn.in_proj.weight, seed=1)
    for p in (gdn.in_proj.adapter.linear_in.weight, gdn.in_proj.adapter.linear_out.weight):
        p.data = p.data.float()

    qkv, z, b, a, *_ = bit_exact.gdn_weights(gdn, cfg)
    (qkv.sum() + z.sum() + b.sum() + a.sum()).backward()
    adapter = gdn.in_proj.adapter
    assert adapter.linear_in.weight.grad.abs().sum() > 0 and adapter.linear_out.weight.grad.abs().sum() > 0
    assert gdn.in_proj.to_wrap.weight.grad is None


def test_disabled_adapter_and_router_adapter():
    cfg = _megatron_config(_hf_config())
    wrapped = _wrap(torch.randn(6, 5).bfloat16(), seed=0)
    assert not torch.equal(bit_exact._merged(wrapped), wrapped.to_wrap.weight)
    wrapped._adapter_enabled = False
    assert bit_exact._merged(wrapped) is wrapped.to_wrap.weight

    moe = hf.Qwen4ExpTextSparseMoeBlock(_hf_config())
    mlp = _megatron_moe(moe)
    mlp.router = _wrap(mlp.router.weight, seed=1)
    with pytest.raises(NotImplementedError, match="router"):
        bit_exact.moe_weights(mlp, cfg)


def _float_adapters(wrapper):
    for linear in (wrapper.adapter.linear_in, wrapper.adapter.linear_out):
        linear.weight.data = linear.weight.data.float()
    return wrapper


def test_per_request_lora_computes_the_same_function_as_merged_lora(monkeypatch):
    """Two wired layers with adapters on the GDN projections and the shared expert, references for the kernels."""
    monkeypatch.setattr(bit_exact, "ops", _ReferenceOps)
    monkeypatch.setattr(
        bit_exact,
        "per_request_lora",
        lambda config, device: (
            None if config.qwen4_bit_exact_merge_lora else dict(lora_kernel=None, max_lora_rank=RANK)
        ),
    )
    c = _hf_config()
    ref = hf.Qwen4ExpTextModel(c)
    _randomize(ref)
    cfg = _megatron_config(c)
    torch.manual_seed(1)
    tokens = torch.randint(10, c.vocab_size, (29,))
    cu = torch.tensor([0, 17, 29])
    packed = types.SimpleNamespace(cu_seqlens_q=cu, cu_seqlens_q_padded=None)
    layers = [_megatron_layer(layer, cfg, i, tokens, cu) for i, layer in enumerate(ref.layers)]
    for i, layer in enumerate(layers):
        gdn, shared = layer.self_attention, layer.mlp.shared_experts
        gdn.in_proj = _float_adapters(_wrap(gdn.in_proj.weight, seed=10 * i + 1))
        gdn.out_proj = _float_adapters(_wrap(gdn.out_proj.weight, seed=10 * i + 2))
        shared.linear_fc1 = _float_adapters(_wrap(shared.linear_fc1.weight, seed=10 * i + 3))
        shared.linear_fc2 = _float_adapters(_wrap(shared.linear_fc2.weight, seed=10 * i + 4))

    def run(merge):
        cfg.qwen4_bit_exact_merge_lora = merge
        hidden = ref.embed_tokens(tokens)[:, None]
        for layer in layers:
            hidden = bit_exact.layer_forward(layer, hidden, packed)
        return hidden

    with torch.no_grad():
        base = run(True)
        merged, per_request = run(True), run(False)
        for layer in layers:
            layer.self_attention.in_proj._adapter_enabled = False
        without_one_adapter = run(False)
    assert torch.equal(base, merged)
    torch.testing.assert_close(per_request, merged, rtol=2e-3, atol=2e-4)
    assert (without_one_adapter - per_request).abs().max() > 1e-2

    # Gradients reach the adapter factors through the per-request path.
    for layer in layers:
        layer.self_attention.in_proj._adapter_enabled = True
    run(False).sum().backward()
    adapter = layers[0].self_attention.in_proj.adapter
    assert adapter.linear_in.weight.grad.abs().sum() > 0 and adapter.linear_out.weight.grad.abs().sum() > 0


def test_per_request_lora_factors_follow_vllm_slices_and_reject_routed_experts():
    c = _hf_config()
    cfg = _megatron_config(c)
    ref = hf.Qwen4ExpTextGatedDeltaNet(c, layer_idx=0)
    _randomize(ref)
    gdn = _megatron_gdn(ref, cfg)
    gdn.in_proj = _wrap(gdn.in_proj.weight, seed=1)
    factors = bit_exact.gdn_lora(gdn, cfg)
    key_dim = c.linear_num_key_heads * c.linear_key_head_dim
    val_dim = c.linear_num_value_heads * c.linear_value_head_dim
    assert set(factors) == {"qkvz", "ba"}
    assert [b.shape[0] for b in factors["qkvz"].b] == [2 * key_dim + val_dim, val_dim]
    assert [b.shape[0] for b in factors["ba"].b] == [c.linear_num_value_heads] * 2
    assert all(a is gdn.in_proj.adapter.linear_in.weight for a in (*factors["qkvz"].a, *factors["ba"].a))
    assert factors["qkvz"].scaling == ALPHA / RANK
    # The base weight views are unmerged in this mode.
    qkv, *_ = bit_exact.gdn_weights(gdn, cfg, merge=False)
    assert torch.equal(qkv, ref.in_proj_qkv.weight)

    moe = hf.Qwen4ExpTextSparseMoeBlock(c)
    mlp = _megatron_moe(moe)
    mlp.experts.linear_fc1 = _wrap(mlp.experts.linear_fc1, seed=2)
    bit_exact.moe_weights(mlp, cfg, merge=True)
    with pytest.raises(NotImplementedError, match="routed experts"):
        bit_exact.moe_weights(mlp, cfg, merge=False)


def test_frozen_experts_keeps_the_layout_until_a_weight_changes():
    pytest.importorskip("flashinfer")

    class _Mlp(torch.nn.Module):
        pass

    def grouped(out_dim, in_dim, seed):
        g = torch.Generator().manual_seed(seed)
        weights = {f"weight{i}": torch.randn(out_dim, in_dim, generator=g).bfloat16() for i in range(3)}
        return types.SimpleNamespace(**weights)

    mlp = _Mlp()
    mlp.experts = types.SimpleNamespace(
        linear_fc1=grouped(512, 256, 0), linear_fc2=grouped(256, 256, 1), num_local_experts=3
    )
    config = types.SimpleNamespace(num_moe_experts=3, qwen4_bit_exact_cache_expert_layout=False)
    assert bit_exact.frozen_experts(mlp, config) is None

    config.qwen4_bit_exact_cache_expert_layout = True
    first = bit_exact.frozen_experts(mlp, config)
    gate_up, down = first.plain()
    assert gate_up.shape == (3, 512, 256) and down.shape == (3, 256, 256)
    for got, want in zip(first.block_layout, ops.moe_block_layout(gate_up, down)):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    assert bit_exact.frozen_experts(mlp, config).block_layout[0] is first.block_layout[0]

    mlp.experts.linear_fc2.weight1.mul_(2.0)
    changed = bit_exact.frozen_experts(mlp, config)
    assert changed.block_layout[1] is not first.block_layout[1]
    assert not torch.equal(changed.block_layout[1], first.block_layout[1])

    mlp.experts.linear_fc1.weight0.requires_grad_()
    assert bit_exact.frozen_experts(mlp, config) is None

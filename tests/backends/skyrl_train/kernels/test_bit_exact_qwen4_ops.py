"""The differentiable references of the Qwen4 bit-exact ops match the HF modules (tiny configs, fp32, CPU).

The rollout kernels themselves need an SM100 GPU; the references are what the ops differentiate.
"""

import pytest
import torch

hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

from skyrl.backends.skyrl_train.kernels.bit_exact import qwen4_ops as ops  # noqa: E402

H, N, EOS = 64, 4, 7


def _hf_config(**overrides):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    kwargs = dict(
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
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rms_norm_eps=1e-6,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
    )
    kwargs.update(overrides)
    return Qwen4ExpTextConfig(**kwargs)


def _randomize(module):
    torch.manual_seed(0)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.3)


@pytest.mark.parametrize("use_combine", [True, False])
def test_gated_residual_reference_matches_hf(use_combine):
    c = _hf_config()
    ref = hf.Qwen4ExpTextGatedResidual(c, use_combine=use_combine)
    _randomize(ref)
    x = torch.randn(11, N * H)
    w_inject = ref.block_inject_weight.weight if use_combine else None

    mixed, logits = ops.hc_mix_reference(
        x, ref.hc_norm.weight, ref.input_mix_weight_down.weight, w_inject, ref.input_mix_weight_up.weight, 1e-6, N
    )
    if not use_combine:
        assert logits is None
        torch.testing.assert_close(mixed, ref(x), rtol=1e-4, atol=1e-5)
        return

    mixed_ref, _, inject_ref = ref(x)
    torch.testing.assert_close(mixed, mixed_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(2 * torch.sigmoid(logits / N), inject_ref, rtol=1e-4, atol=1e-5)

    y = torch.randn(11, H)
    written = ops.hc_combine_reference(x, y, logits, N)
    torch.testing.assert_close(
        written, x + (y.unsqueeze(-2) * inject_ref.unsqueeze(-1)).flatten(-2), rtol=1e-4, atol=1e-5
    )


def test_gdn_reference_matches_hf_per_sequence():
    c = _hf_config()
    ref = hf.Qwen4ExpTextGatedDeltaNet(c, layer_idx=0)
    _randomize(ref)
    with torch.no_grad():
        ref.A_log.uniform_(-2.0, 1.0)
    lengths = [70, 37]  # the first crosses HF's 64-token chunk
    x = torch.randn(sum(lengths), H)
    cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)])

    out = ops.gdn_reference(
        x,
        ref.in_proj_qkv.weight,
        ref.in_proj_z.weight,
        ref.in_proj_b.weight,
        ref.in_proj_a.weight,
        ref.conv1d.weight,
        ref.A_log,
        ref.dt_bias,
        ref.norm.weight,
        ref.out_proj.weight,
        cu_seqlens,
        num_k_heads=c.linear_num_key_heads,
        head_k_dim=c.linear_key_head_dim,
        num_v_heads=c.linear_num_value_heads,
        head_v_dim=c.linear_value_head_dim,
        eps=c.rms_norm_eps,
    )
    expected = torch.cat([ref(seq[None])[0] for seq in x.split(lengths)], dim=0)
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-4)


def test_ple_reference_matches_hf_per_sequence():
    c = _hf_config()
    ref = hf.Qwen4ExpTextPLELayer(c, layer_idx=1, ple_layer_index=0)
    _randomize(ref)
    lengths = [23, 9]
    torch.manual_seed(1)
    ids = torch.randint(8, c.vocab_size, (sum(lengths),))
    x = torch.randn(sum(lengths), N * H)
    cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)])

    expected, embeddings = [], []
    for seq_ids, seq_x in zip(ids.split(lengths), x.split(lengths)):
        embeddings.append(ref.ple_embedding(seq_ids[None], None)[0])
        expected.append(ref(seq_x[None], seq_ids[None], None)[0])

    out = ops.ple_reference(
        x,
        torch.cat(embeddings),
        ref.key_proj.weight,
        ref.value_proj.weight,
        ref.norm_key.weight,
        ref.norm_query.weight,
        ref.norm_conv.weight,
        ref.conv1d.weight,
        cu_seqlens,
        hc_count=N,
        eps=c.rms_norm_eps,
        dilation=c.ngram_size,
    )
    # vLLM's PLE kernel also adds the stream residual; HF's layer leaves that to the decoder layer.
    torch.testing.assert_close(out - x, torch.cat(expected), rtol=1e-3, atol=1e-4)


def test_references_are_differentiable_for_every_weight():
    c = _hf_config()
    ref = hf.Qwen4ExpTextGatedDeltaNet(c, layer_idx=0)
    _randomize(ref)
    x = torch.randn(20, H, requires_grad=True)
    weights = [
        ref.in_proj_qkv.weight,
        ref.in_proj_z.weight,
        ref.in_proj_b.weight,
        ref.in_proj_a.weight,
        ref.conv1d.weight,
        ref.A_log,
        ref.dt_bias,
        ref.norm.weight,
        ref.out_proj.weight,
    ]
    out = ops.gdn_reference(
        x,
        *weights,
        torch.tensor([0, 12, 20]),
        num_k_heads=c.linear_num_key_heads,
        head_k_dim=c.linear_key_head_dim,
        num_v_heads=c.linear_num_value_heads,
        head_v_dim=c.linear_value_head_dim,
        eps=c.rms_norm_eps,
    )
    grads = torch.autograd.grad(out.sum(), [x, *weights])
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)

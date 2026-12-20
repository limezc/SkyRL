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


def test_moe_reference_matches_hf():
    c = _hf_config(num_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, shared_expert_intermediate_size=48)
    ref = hf.Qwen4ExpTextSparseMoeBlock(c)
    _randomize(ref)
    x = torch.randn(29, H)

    triple = ops.moe_reference(
        x,
        ref.gate.weight,
        ref.experts.gate_up_proj,
        ref.experts.down_proj,
        ref.shared_expert.gate_proj.weight,
        ref.shared_expert.up_proj.weight,
        ref.shared_expert.down_proj.weight,
        ref.shared_expert_gate.weight,
        top_k=c.num_experts_per_tok,
    )
    assert triple[2].shape == (29, 1)
    torch.testing.assert_close(ops._moe_block_output_reference(triple), ref(x[None])[0], rtol=1e-4, atol=1e-5)


def test_moe_reference_routes_to_the_given_experts():
    c = _hf_config(num_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, shared_expert_intermediate_size=48)
    ref = hf.Qwen4ExpTextSparseMoeBlock(c)
    _randomize(ref)
    x = torch.randn(11, H)
    w_down = ref.experts.down_proj.detach().clone().requires_grad_()

    def run(experts=None):
        return ops.moe_reference(
            x,
            ref.gate.weight,
            ref.experts.gate_up_proj,
            w_down,
            ref.shared_expert.gate_proj.weight,
            ref.shared_expert.up_proj.weight,
            ref.shared_expert.down_proj.weight,
            ref.shared_expert_gate.weight,
            top_k=c.num_experts_per_tok,
            experts=experts,
        )[0]

    own = torch.topk(torch.nn.functional.linear(x, ref.gate.weight), k=c.num_experts_per_tok, dim=-1).indices
    # The same experts in another order, and as int16 (the kernel's dtype), give the same output up to the
    # rounding of a different summation order.
    torch.testing.assert_close(run(own.flip(-1).to(torch.int16)), run(), rtol=1e-4, atol=1e-5)
    # A row with a negative id keeps its own top-k.
    marked = own.clone()
    marked[3] = -1
    torch.testing.assert_close(run(marked), run(), rtol=1e-4, atol=1e-5)
    # Other experts: only those receive a gradient.
    forced = torch.tensor([[5, 6, 7]]).expand(11, 3)
    (grad,) = torch.autograd.grad(run(forced).sum(), w_down)
    assert grad[:5].abs().sum() == 0 and all(grad[e].abs().sum() > 0 for e in (5, 6, 7))


def _all_visible_blocks(lengths, compress_ratio):
    """Per query, every complete block at or before it (``-1`` padded)."""
    width = max(lengths) // compress_ratio
    rows = []
    for n in lengths:
        visible = (torch.arange(n) + 1) // compress_ratio
        blocks = torch.arange(width).expand(n, width).clone()
        blocks[blocks >= visible[:, None]] = -1
        rows.append(blocks)
    return torch.cat(rows).int()


@pytest.mark.parametrize("compress_ratio", [4, 3])
def test_sparse_attention_over_all_visible_blocks_equals_dense_attention(compress_ratio):
    torch.manual_seed(0)
    lengths = [41, 7, 2]
    t, heads, kv_heads, d = sum(lengths), 4, 2, 16
    q, k, v = torch.randn(t, heads, d), torch.randn(t, kv_heads, d), torch.randn(t, kv_heads, d)
    cu_seqlens = torch.tensor([0, 41, 48, 50])

    dense = ops.sparse_attention_reference(q, k, v, None, cu_seqlens, compress_ratio, indexer_budget=1 << 20)
    sparse = ops.sparse_attention_reference(
        q, k, v, _all_visible_blocks(lengths, compress_ratio), cu_seqlens, compress_ratio, indexer_budget=0
    )
    torch.testing.assert_close(sparse, dense, rtol=1e-4, atol=1e-5)


def _sparse_attention_gather_oracle(q, k, v, selected, compress_ratio):
    """One sequence: each query attends over the gathered tokens of its selected blocks and its open block."""
    heads, kv_heads, d = q.shape[1], k.shape[1], q.shape[2]
    out = []
    for p in range(q.shape[0]):
        tokens = [b * compress_ratio + i for b in selected[p].tolist() if b >= 0 for i in range(compress_ratio)]
        if (p + 1) % compress_ratio:
            tokens += list(range(p - p % compress_ratio, p + 1))
        tokens = torch.tensor([t for t in tokens if t <= p])
        kk = k[tokens].repeat_interleave(heads // kv_heads, dim=1)
        vv = v[tokens].repeat_interleave(heads // kv_heads, dim=1)
        w = torch.softmax(torch.einsum("hd,mhd->hm", q[p], kk) * d**-0.5, dim=-1)
        out.append(torch.einsum("hm,mhd->hd", w, vv))
    return torch.stack(out)


@pytest.mark.parametrize("query_chunk", [5, 512])
def test_sparse_attention_matches_a_per_query_gather(query_chunk):
    torch.manual_seed(0)
    compress_ratio, n, width = 4, 37, 3
    q = torch.randn(n, 4, 8, requires_grad=True)
    k = torch.randn(n, 2, 8, requires_grad=True)
    v = torch.randn(n, 2, 8, requires_grad=True)
    # Distinct visible blocks per query, some entries unused (-1).
    selected = torch.full((n, width), -1, dtype=torch.int32)
    for p in range(n):
        visible = (p + 1) // compress_ratio
        picks = torch.randperm(visible)[: min(width, visible)] if visible else torch.tensor([], dtype=torch.long)
        selected[p, : len(picks)] = picks.int()
    cu_seqlens = torch.tensor([0, n])
    grad = torch.randn(n, 4, 8)

    got = ops.sparse_attention_reference(
        q, k, v, selected, cu_seqlens, compress_ratio, indexer_budget=0, query_chunk=query_chunk
    )
    want = _sparse_attention_gather_oracle(q, k, v, selected, compress_ratio)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    for a, b in zip(torch.autograd.grad(got, (q, k, v), grad), torch.autograd.grad(want, (q, k, v), grad)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_sparse_attention_reads_only_selected_blocks_and_the_open_block():
    torch.manual_seed(0)
    compress_ratio, n = 4, 22
    q = torch.randn(n, 2, 8)
    k = torch.randn(n, 2, 8, requires_grad=True)
    v = torch.randn(n, 2, 8, requires_grad=True)
    selected = torch.full((n, 2), -1, dtype=torch.int32)
    selected[3:7, 0] = 0  # queries 3..6 can see block 0 only
    selected[7:, 0] = 1  # block 1 = tokens 4..7
    cu_seqlens = torch.tensor([0, n])

    out = ops.sparse_attention_reference(q, k, v, selected, cu_seqlens, compress_ratio, indexer_budget=0)
    # Query 18 (open block 16..19) reads tokens 4..7 and 16..18.
    (grad,) = torch.autograd.grad(out[18].sum(), v)
    read = grad.abs().sum(dim=(1, 2)).nonzero().flatten().tolist()
    assert read == [4, 5, 6, 7, 16, 17, 18]


def _layout_oracle(cu_seqlens, compress_ratio, page=16):
    """Token-by-token construction of the paged layout."""
    bounds = cu_seqlens.tolist()
    total = bounds[-1]
    out = {
        k: torch.full((total,), -1, dtype=torch.int64)
        for k in ("main_slot_mapping", "raw_slot_mapping", "comp_slot_mapping")
    }
    out.update(
        {k: torch.zeros(total, dtype=torch.int32) for k in ("token_to_seq", "logical_positions", "visible_blocks")}
    )
    k_work, next_main, next_comp = [], 1, 1
    for r, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        n = e - s
        for pos in range(n):
            tok = s + pos
            out["token_to_seq"][tok] = r
            out["logical_positions"][tok] = pos
            out["visible_blocks"][tok] = min((pos + 1) // compress_ratio, n // compress_ratio)
            out["main_slot_mapping"][tok] = (next_main + pos // page) * page + pos % page
            if tok + compress_ratio >= e:
                out["raw_slot_mapping"][tok] = (r + 1) * compress_ratio + pos % compress_ratio
            if (pos + 1) % compress_ratio == 0:
                cpos = pos // compress_ratio
                out["comp_slot_mapping"][tok] = (next_comp + cpos // page) * page + cpos % page
        k_work += [(r, g) for g in range(n // compress_ratio)]
        next_main += (n + page - 1) // page
        next_comp += max((n // compress_ratio + page - 1) // page, 1)
    out["k_work_metadata"] = torch.tensor(k_work, dtype=torch.int32).reshape(-1, 2)
    out["num_main_blocks"], out["num_comp_blocks"] = next_main, next_comp
    return out


@pytest.mark.parametrize("lengths", [(1,), (3, 200, 16, 64, 65), (2, 1, 2)])
def test_qsa_paged_layout_matches_the_token_by_token_construction(lengths):
    cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    layout = ops.qsa_paged_layout(cu_seqlens, 4, torch.device("cpu"))
    oracle = _layout_oracle(cu_seqlens, 4)
    for key, want in oracle.items():
        got = layout[key]
        assert torch.equal(got, want) if isinstance(want, torch.Tensor) else got == want, key
    assert layout["main_block_table"][:, 0].tolist() == [
        1 + sum((n + 15) // 16 for n in lengths[:i]) for i in range(len(lengths))
    ]
    assert layout["raw_block_table"].flatten().tolist() == list(range(1, len(lengths) + 1))


def test_token_logprobs_reference_and_qsa_reference_gradients():
    torch.manual_seed(0)
    hidden = torch.randn(9, 16, requires_grad=True)
    w = torch.randn(50, 16, requires_grad=True)
    ids = torch.randint(0, 50, (9,))
    lp = ops.token_logprobs_reference(hidden, w, ids, temperature=0.7)
    torch.testing.assert_close(lp, torch.log_softmax(hidden @ w.T / 0.7, -1)[torch.arange(9), ids])

    heads, kv_heads, d, c = 4, 2, 8, 32
    x = torch.randn(30, c, requires_grad=True)
    weights = [
        torch.randn(*s, requires_grad=True) * 0.3
        for s in ((heads * 2 * d, c), (kv_heads * d, c), (kv_heads * d, c), (d,), (d,), (c, heads * d))
    ]
    weights = [w.detach().requires_grad_() for w in weights]
    freqs = torch.outer(torch.arange(64.0), 1.0 / (100.0 ** (torch.arange(2) / 2)))
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], dim=-1)  # rotates the first 4 of 8 dims
    cu_seqlens = torch.tensor([0, 21, 30])
    out = ops.qsa_reference(
        x,
        *weights,
        torch.cat([torch.arange(21), torch.arange(9)]),
        cu_seqlens,
        cos_sin,
        _all_visible_blocks([21, 9], 4),
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=d,
        compress_ratio=4,
        indexer_budget=16,  # the 21-token sequence is sparse, the 9-token one dense
        eps=1e-6,
    )
    assert out.shape == (30, c)
    grads = torch.autograd.grad(out.sum(), [x, *weights])
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)


def test_lora_linear_reference_equals_the_merged_linear():
    torch.manual_seed(0)
    x, w = torch.randn(7, 12), torch.randn(9, 12)
    a = (torch.randn(3, 12), torch.randn(3, 12))
    b = (torch.randn(4, 3), torch.randn(5, 3))
    factors = ops.LoRAFactors(a, b, 0.5)
    merged = w + 0.5 * torch.cat([b[0] @ a[0], b[1] @ a[1]])
    torch.testing.assert_close(ops.lora_linear_reference(x, w, factors), x @ merged.T, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        ops.lora_linear_reference(x, w[4:], factors, part=1), x @ merged[4:].T, rtol=1e-4, atol=1e-5
    )
    assert torch.equal(ops.lora_linear_reference(x, w, None), x @ w.T)

    plan = ops._LoRAPlan({"qkv": factors}, kernel=lambda *args: None, max_rank=4)
    assert plan.enabled and len(plan.tensors) == 4
    rebuilt = plan.unpack(plan.tensors)["qkv"]
    assert rebuilt.scaling == 0.5 and all(x is y for x, y in zip(rebuilt.a + rebuilt.b, a + b))
    assert not ops._LoRAPlan(None, None, 0).enabled and ops._LoRAPlan({}, None, 0).enabled
    with pytest.raises(ValueError, match="lora_kernel"):
        ops._LoRAPlan({"qkv": factors}, None, 0)


def testmoe_block_layout_has_the_same_bytes_as_the_vllm_conversion():
    pytest.importorskip("flashinfer")
    unquantized = pytest.importorskip("vllm.model_executor.layers.fused_moe.oracle.unquantized")
    from skyrl.backends.skyrl_train.kernels.bit_exact.qwen4_ops import moe_block_layout

    g = torch.Generator().manual_seed(0)
    w_gate_up = torch.randn(3, 512, 256, generator=g).bfloat16()
    w_down = torch.randn(3, 256, 256, generator=g).bfloat16()
    before = w_gate_up.clone(), w_down.clone()
    got = moe_block_layout(w_gate_up, w_down)
    assert torch.equal(w_gate_up, before[0]) and torch.equal(w_down, before[1])

    want = unquantized.convert_moe_weights_to_flashinfer_trtllm_block_layout(
        {}, w_gate_up.clone(), w_down.clone(), is_gated_act_gemm=True
    )
    for mine, theirs in zip(got, want):
        assert mine.shape == theirs.shape
        assert torch.equal(mine.view(torch.uint8), theirs.view(torch.uint8))


def test_expert_mlp_grouped_gemm_equals_the_per_expert_gemms():
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("needs torch._grouped_mm")
    from skyrl.backends.skyrl_train.kernels.bit_exact.qwen4_ops import _expert_mlp

    g = torch.Generator().manual_seed(0)
    counts = torch.tensor([3, 0, 9, 1])  # one expert without rows
    rows = torch.randn(int(counts.sum()), 16, generator=g).bfloat16().requires_grad_()
    w_gate_up = torch.randn(4, 32, 16, generator=g).bfloat16()
    w_down = torch.randn(4, 16, 16, generator=g).bfloat16()

    grouped = _expert_mlp(rows, counts, w_gate_up, w_down, grouped=True)
    looped = _expert_mlp(rows, counts, w_gate_up, w_down, grouped=False)
    assert torch.equal(grouped, looped)
    grad_out = torch.randn(looped.shape, generator=g).bfloat16()
    assert torch.equal(torch.autograd.grad(grouped, rows, grad_out)[0], torch.autograd.grad(looped, rows, grad_out)[0])

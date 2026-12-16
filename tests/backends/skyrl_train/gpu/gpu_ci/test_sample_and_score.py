"""GPU tests: the compiled fused sample + score kernels against the vLLM kernels they replace.

Run with:
uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/test_sample_and_score.py

The reference is vLLM's own tail on the same inputs: an fp32 copy, ``-inf`` at the banned tokens (what
``_bias_kernel`` writes for ``min_tokens``), ``apply_temperature``, ``apply_top_k_top_p``, ``gumbel_sample`` and
``compute_topk_scores``. Without top-k / top-p the token and the rank must be equal; the logprob may differ by
fp32 rounding. A vLLM bump that changes the Gumbel noise fails ``test_same_token_as_vllm``: update the copied
helpers in ``kernels/sample_and_score.py`` then.

With top-k / top-p the hard reference is the fp64 kept-set rule (``top_k_top_p_reference``). vLLM 0.33.0 follows
the same rule, with two measured exceptions in its top-p-only kernel for batches above 64: it leaves some fully
peaked rows unmasked (4 of 256 captured rollout rows), and at a cutoff that falls inside a group of equal logits
it can keep the whole group instead of the lowest token ids (32 of 256 random bf16 rows). The comparison with vLLM
therefore skips rows with a tie at the cutoff and allows a small share of the other rows to differ.

The tie, ban and layout rules are also covered on CPU in
``tests/backends/skyrl_train/kernels/test_sample_and_score.py``.
"""

import pytest
import torch

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"), pytest.mark.vllm]

from skyrl.backends.skyrl_train.kernels.sample_and_score import (  # noqa: E402
    gumbel_noise_reference,
    processed_logits_reference,
    sample_and_score,
    top_k_top_p_reference,
)
from skyrl.backends.skyrl_train.kernels.sampled_token_scores import (  # noqa: E402
    sampled_token_scores_reference,
)

VOCAB = 151_936  # Qwen3
STOP_TOKENS = (151_643, 151_645)
# (block_size, programs_per_row); None = the default rule for that value.
LAYOUTS = [(None, None), (1024, 1), (1024, 149), (4096, 8), (4096, 32), (256, 16)]
TEMPERATURES = (1.0, 0.6, 1.3, 0.0, 0.25, 2.0)


def _inputs(batch: int, vocab: int, dtype: torch.dtype, seed: int, scale: float = 4.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = (torch.randn(batch, vocab, device="cuda", generator=g) * scale).to(dtype)
    seeds = torch.randint(-(2**62), 2**62, (batch,), device="cuda", generator=g)
    positions = torch.randint(0, 250_000, (batch,), device="cuda", generator=g)
    temperature = torch.tensor(TEMPERATURES, device="cuda").repeat(batch // len(TEMPERATURES) + 1)[:batch]
    return logits, temperature, seeds, positions


def _vllm_tail(logits, temperature, seeds, positions, banned=None, num_banned=None, top_k=None, top_p=None):
    """vLLM 0.33's sampling tail for ``logprobs=0`` / ``processed_logprobs``: ``(tokens, logprobs, ranks)``."""
    gumbel = pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")
    logprob = pytest.importorskip("vllm.v1.worker.gpu.sample.logprob")
    batch = logits.shape[0]
    processed = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
    if banned is not None:
        for row in range(batch):
            count = banned.shape[1] if num_banned is None else int(num_banned[row])
            processed[row, banned[row, :count].long()] = float("-inf")
    idx_mapping = torch.arange(batch, dtype=torch.int32, device="cuda")
    gumbel.apply_temperature(processed, idx_mapping, temperature)
    if top_k is not None or top_p is not None:
        sampler = pytest.importorskip("vllm.v1.sample.ops.topk_topp_sampler")
        processed = sampler.apply_top_k_top_p(processed, top_k, top_p)
    tokens = gumbel.gumbel_sample(
        processed, idx_mapping, temperature, seeds, positions, apply_temperature=False, is_drafting=False
    )
    scores = logprob.compute_topk_scores(processed, 0, tokens)
    return tokens, scores.logprobs, scores.selected_token_ranks


@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batch", [1, 16, 256])
def test_same_token_as_vllm(block_size, programs_per_row, dtype, batch):
    """Mixed temperatures (including greedy), random seeds and positions, the stop tokens banned in half the rows."""
    logits, temperature, seeds, positions = _inputs(batch, VOCAB, dtype, seed=batch)
    logits[:, list(STOP_TOKENS)] += 12.0  # likely tokens, so the ban changes the outcome
    banned = torch.tensor([STOP_TOKENS] * batch, dtype=torch.int32, device="cuda")
    num_banned = (torch.arange(batch, device="cuda") % 2 * 2).to(torch.int32)
    expected = _vllm_tail(logits, temperature, seeds, positions, banned, num_banned)
    tokens, logprobs, ranks = sample_and_score(
        logits, temperature, seeds, positions, banned, num_banned,
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    assert torch.equal(tokens, expected[0])
    assert torch.equal(ranks, expected[2])
    assert logprobs.shape == expected[1].shape and logprobs.dtype == expected[1].dtype
    torch.testing.assert_close(logprobs, expected[1], atol=5e-5, rtol=0)
    assert not torch.isin(tokens[num_banned > 0], torch.tensor(STOP_TOKENS, device="cuda")).any()


@pytest.mark.parametrize("vocab", [1, 1023, 1025, 50_257, 262_144])
@pytest.mark.parametrize("programs_per_row", [1, 3, 16])
def test_vocabulary_sizes(vocab, programs_per_row):
    logits, temperature, seeds, positions = _inputs(12, vocab, torch.bfloat16, seed=vocab)
    expected = _vllm_tail(logits, temperature, seeds, positions)
    tokens, logprobs, ranks = sample_and_score(
        logits, temperature, seeds, positions, block_size=1024, programs_per_row=programs_per_row
    )
    assert torch.equal(tokens, expected[0])
    assert torch.equal(ranks, expected[2])
    torch.testing.assert_close(logprobs, expected[1], atol=5e-5, rtol=0)


@pytest.mark.parametrize("scale,temp", [(4.0, 1.0), (0.05, 5.0), (12.0, 0.3)])
def test_rank_for_flat_and_peaked_rows(scale, temp):
    """Flat rows sample deep in the tail (the rank pass reads most tiles again); peaked rows sample the top."""
    logits, _, seeds, positions = _inputs(64, VOCAB, torch.bfloat16, seed=3, scale=scale)
    temperature = torch.full((64,), temp, device="cuda")
    expected = _vllm_tail(logits, temperature, seeds, positions)
    tokens, logprobs, ranks = sample_and_score(logits, temperature, seeds, positions)
    assert torch.equal(tokens, expected[0])
    assert torch.equal(ranks, expected[2])
    torch.testing.assert_close(logprobs, expected[1], atol=5e-5, rtol=0)


def test_fp64_reference_and_strided_rows():
    """Against the PyTorch reference (no vLLM): logprob and rank from fp64, token from the reference noise."""
    big, temperature, seeds, positions = _inputs(64, VOCAB, torch.bfloat16, seed=5)
    logits = big[::2]
    temperature, seeds, positions = temperature[::2], seeds[::2], positions[::2]
    tokens, logprobs, ranks = sample_and_score(logits, temperature, seeds, positions)
    processed = processed_logits_reference(logits, temperature)
    noised = processed.double() + gumbel_noise_reference(seeds, positions, VOCAB).cuda()
    noised = torch.where((temperature == 0).unsqueeze(-1), processed.double(), noised)
    picked = noised.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    assert torch.all(picked >= noised.max(dim=-1).values - 1e-4)
    ref_logprobs, ref_ranks = sampled_token_scores_reference(processed, tokens)
    assert torch.equal(ranks, ref_ranks)
    torch.testing.assert_close(logprobs.double(), ref_logprobs, atol=5e-5, rtol=0)


def test_input_logits_are_not_modified():
    logits, temperature, seeds, positions = _inputs(8, VOCAB, torch.bfloat16, seed=7)
    before = logits.clone()
    banned = torch.tensor([STOP_TOKENS] * 8, dtype=torch.int32, device="cuda")
    sample_and_score(logits, temperature, seeds, positions, banned)
    assert torch.equal(logits, before)


# ---- Two-pass layout and top-k / top-p.


@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("scale", [0.05, 4.0, 12.0])
@pytest.mark.parametrize("batch", [1, 64])
def test_two_pass_same_token_as_vllm(block_size, programs_per_row, scale, batch):
    """The noise only in the tiles that can win: flat rows skip no tile, peaked rows nearly all. Same result."""
    logits, temperature, seeds, positions = _inputs(batch, VOCAB, torch.bfloat16, seed=batch + 1, scale=scale)
    banned = torch.tensor([STOP_TOKENS] * batch, dtype=torch.int32, device="cuda")
    expected = _vllm_tail(logits, temperature, seeds, positions, banned)
    tokens, logprobs, ranks = sample_and_score(
        logits, temperature, seeds, positions, banned,
        two_pass=True, block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    assert torch.equal(tokens, expected[0])
    assert torch.equal(ranks, expected[2])
    torch.testing.assert_close(logprobs, expected[1], atol=5e-5, rtol=0)


def _filters(batch: int, top_k: int, top_p: float):
    k = torch.full((batch,), top_k if top_k else VOCAB, dtype=torch.int32, device="cuda")
    p = torch.full((batch,), top_p, dtype=torch.float32, device="cuda")
    return k, p


# The last two have more candidates than the scratch row of the kernel holds, on every row.
FILTERS = [(0, 0.95), (20, 0.95), (20, 1.0), (1, 1.0), (200, 0.5), (0, 0.3), (1000, 1.0), (5000, 0.9)]


@pytest.mark.parametrize("block_size,programs_per_row", [(None, None), (1024, 16), (4096, 8)])
@pytest.mark.parametrize("top_k,top_p", FILTERS)
@pytest.mark.parametrize("dtype,scale", [(torch.bfloat16, 4.0), (torch.float32, 4.0), (torch.bfloat16, 0.3)])
def test_top_k_top_p_matches_fp64_reference(block_size, programs_per_row, top_k, top_p, dtype, scale):
    """Kept set by a stable fp64 sort; token from the reference noise; logprob and rank from fp64."""
    batch = 48
    logits, temperature, seeds, positions = _inputs(batch, VOCAB, dtype, seed=top_k + 7, scale=scale)
    k, p = _filters(batch, top_k, top_p)
    tokens, logprobs, ranks = sample_and_score(
        logits, temperature, seeds, positions, top_k=k, top_p=p,
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    filtered, margin = top_k_top_p_reference(processed_logits_reference(logits, temperature), k, p)
    noised = filtered.double() + gumbel_noise_reference(seeds, positions, VOCAB).cuda()
    noised = torch.where((temperature == 0).unsqueeze(-1), filtered.double(), noised)
    picked = noised.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    assert torch.all(picked >= noised.max(dim=-1).values - 1e-4)
    ref_logprobs, ref_ranks = sampled_token_scores_reference(filtered, tokens)
    # A wide kept set has thousands of tokens that each hold less than 2e-5 of the mass, so the top-p target is
    # always near a prefix mass there and the fp32 kernel may keep one token more or less than the fp64 rule.
    # Such rows get one rank and 1e-4 of logprob as tolerance; the others must match.
    clear = (margin > 2e-5).cuda()
    assert torch.equal(ranks[clear], ref_ranks[clear])
    assert torch.all((ranks - ref_ranks).abs() <= 1)
    torch.testing.assert_close(logprobs.double()[clear], ref_logprobs[clear], atol=5e-5, rtol=0)
    torch.testing.assert_close(logprobs.double(), ref_logprobs, atol=1e-4, rtol=0)


@pytest.mark.parametrize("top_k,top_p", FILTERS)
@pytest.mark.parametrize("batch", [16, 256])
def test_top_k_top_p_agrees_with_vllm(top_k, top_p, batch):
    """Batch 16 takes vLLM's split top-p pipeline, batch 256 its monolithic kernel."""
    logits, _, seeds, positions = _inputs(batch, VOCAB, torch.bfloat16, seed=top_k + batch)
    temperature = torch.full((batch,), 0.6, device="cuda")
    k, p = _filters(batch, top_k, top_p)
    expected = _vllm_tail(
        logits, temperature, seeds, positions, top_k=k if top_k else None, top_p=p if top_p < 1.0 else None
    )
    tokens, logprobs, ranks = sample_and_score(logits, temperature, seeds, positions, top_k=k, top_p=p)
    same = (tokens == expected[0]) & (ranks == expected[2]) & ((logprobs - expected[1]).abs().squeeze(-1) < 1e-4)
    if top_p < 1.0:
        # Skip rows where more than one token holds the cutoff logit (see the module docstring).
        processed = processed_logits_reference(logits, temperature)
        filtered, _ = top_k_top_p_reference(processed, k, p)
        cutoff = torch.where(filtered > -float("inf"), filtered, float("inf")).min(dim=-1, keepdim=True).values
        same = same | ((processed == cutoff).sum(dim=-1) > 1)
    assert same.float().mean() >= 0.97, f"{int((~same).sum())} of {batch} rows differ from vLLM"

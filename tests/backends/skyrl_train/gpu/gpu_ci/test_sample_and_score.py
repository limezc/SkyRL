"""GPU tests: the compiled fused sample + score kernels against the vLLM kernels they replace.

Run with:
uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/test_sample_and_score.py

The reference is vLLM's own tail on the same inputs: an fp32 copy, ``-inf`` at the banned tokens (what
``_bias_kernel`` writes for ``min_tokens``), ``apply_temperature``, ``gumbel_sample`` and ``compute_topk_scores``.
The token and the rank must be equal; the logprob may differ by fp32 rounding. A vLLM bump that changes the Gumbel
noise fails ``test_same_token_as_vllm``: update the copied helpers in ``kernels/sample_and_score.py`` then.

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


def _vllm_tail(logits, temperature, seeds, positions, banned=None, num_banned=None):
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

"""The fused sample + score kernels (``kernels.sample_and_score``), run on CPU by Triton's interpreter.

These tests cover the arithmetic, the tie and ban rules and the independence from the layout. They compare with a
PyTorch reference that uses the same hash. They do not compare with vLLM and do not cover the compiled GPU code;
both are in ``tests/backends/skyrl_train/gpu/gpu_ci/test_sample_and_score.py``.

Triton picks compiled or interpreted mode from ``TRITON_INTERPRET`` when it is first imported, so the kernel tests
only run in a process started with ``TRITON_INTERPRET=1``. In a normal run they are skipped and
``test_kernels_under_the_triton_interpreter`` starts that process for them.

Run with:
uv run --isolated --extra skyrl-train --extra dev pytest tests/backends/skyrl_train/kernels/test_sample_and_score.py
"""

import math
import os
import subprocess
import sys

import pytest
import torch

pytest.importorskip("triton")

_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted_only = pytest.mark.skipif(not _INTERPRETED, reason="runs in the TRITON_INTERPRET=1 child process")
INF = float("inf")
# (block_size, programs_per_row)
LAYOUTS = [(16, 1), (16, 2), (16, 5), (64, 1), (64, 8), (256, 3)]


@pytest.mark.skipif(_INTERPRETED, reason="this is the child process")
def test_kernels_under_the_triton_interpreter():
    """Run this file again with ``TRITON_INTERPRET=1``; ``--noconftest`` keeps Ray out of the child."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "--noconftest", "-p", "no:cacheprovider", __file__],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert " passed" in result.stdout and "skipped" in result.stdout  # only this launcher is skipped there


@pytest.fixture(scope="module")
def sas():
    from skyrl.backends.skyrl_train.kernels import sample_and_score

    return sample_and_score


@pytest.fixture(scope="module")
def scores_reference():
    from skyrl.backends.skyrl_train.kernels.sampled_token_scores import (
        sampled_token_scores_reference,
    )

    return sampled_token_scores_reference


def _inputs(batch, vocab, dtype=torch.float32, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(batch, vocab, generator=g) * scale).to(dtype)
    seeds = torch.randint(-(2**62), 2**62, (batch,), generator=g)
    positions = torch.randint(0, 100_000, (batch,), generator=g)
    return logits, seeds, positions


def _check(sas, scores_reference, logits, temperature, seeds, positions, banned=None, num_banned=None, **layout):
    """Token = argmax of the reference noised values; logprob and rank = the fp64 reference on the processed row."""
    tokens, logprobs, ranks = sas.sample_and_score(logits, temperature, seeds, positions, banned, num_banned, **layout)
    batch, vocab = logits.shape
    assert tokens.shape == (batch,) and tokens.dtype == torch.int64
    assert logprobs.shape == (batch, 1) and logprobs.dtype == torch.float32
    assert ranks.shape == (batch,) and ranks.dtype == torch.int64

    processed = sas.processed_logits_reference(logits, temperature, banned, num_banned)
    noised = processed.double() + sas.gumbel_noise_reference(seeds, positions, vocab)
    noised = torch.where((temperature == 0).unsqueeze(-1), processed.double(), noised)
    # The kernel's noise is fp32 with a series for one logarithm, so allow a near-tie to resolve either way.
    picked = noised.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    assert torch.all(picked >= noised.max(dim=-1).values - 1e-4), (tokens, noised.argmax(dim=-1))

    ref_logprobs, ref_ranks = scores_reference(processed, tokens)
    assert torch.equal(ranks, ref_ranks)
    torch.testing.assert_close(logprobs.double(), ref_logprobs, atol=2e-5, rtol=0, equal_nan=True)
    return tokens, logprobs, ranks


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("vocab", [1, 7, 127, 1024, 1025])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_matches_reference(sas, scores_reference, block_size, programs_per_row, vocab, dtype):
    logits, seeds, positions = _inputs(6, vocab, dtype, seed=vocab + block_size)
    temperature = torch.tensor([1.0, 0.6, 1.3, 0.0, 1.0, 0.25])
    _check(
        sas, scores_reference, logits, temperature, seeds, positions,
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip


@interpreted_only
def test_token_does_not_depend_on_the_layout(sas):
    """The noise of a lane is a hash of (seed, position, token id), so every layout draws the same token."""
    logits, seeds, positions = _inputs(6, 1500, seed=1)
    temperature = torch.full((6,), 0.8)
    results = [
        sas.sample_and_score(logits, temperature, seeds, positions, block_size=b, programs_per_row=p)
        for b, p in [(32, 5), (64, 7), (256, 3), (1024, 2), (4096, 1)]
    ]
    for tokens, logprobs, ranks in results[1:]:
        assert torch.equal(tokens, results[0][0])
        assert torch.equal(ranks, results[0][2])
        torch.testing.assert_close(logprobs, results[0][1], atol=2e-5, rtol=0)


@interpreted_only
def test_seed_and_position_select_the_draw(sas):
    logits, seeds, positions = _inputs(32, 200, seed=2, scale=1.0)
    temperature = torch.ones(32)
    kwargs = dict(block_size=64, programs_per_row=2)
    tokens, _, _ = sas.sample_and_score(logits, temperature, seeds, positions, **kwargs)
    again, _, _ = sas.sample_and_score(logits, temperature, seeds, positions, **kwargs)
    other_seed, _, _ = sas.sample_and_score(logits, temperature, seeds + 1, positions, **kwargs)
    other_pos, _, _ = sas.sample_and_score(logits, temperature, seeds, positions + 1, **kwargs)
    assert torch.equal(tokens, again)
    assert (tokens != other_seed).float().mean() > 0.5
    assert (tokens != other_pos).float().mean() > 0.5


@interpreted_only
def test_draws_follow_the_softmax(sas):
    """1,500 rows with the same logits and different seeds: token frequencies match softmax(logits / T)."""
    rows, vocab, temp = 1500, 12, 0.7
    row = torch.tensor([2.0, 1.0, 0.5, 0.0, -0.5, -1.0, 1.5, -3.0, 0.2, -0.2, 0.8, -8.0])
    logits = row.expand(rows, vocab).contiguous()
    g = torch.Generator().manual_seed(4)
    seeds = torch.randint(-(2**62), 2**62, (rows,), generator=g)
    positions = torch.randint(0, 50_000, (rows,), generator=g)
    tokens, logprobs, _ = sas.sample_and_score(
        logits, torch.full((rows,), temp), seeds, positions, block_size=16, programs_per_row=1
    )
    probs = torch.softmax(row / temp, dim=-1)
    freq = torch.bincount(tokens, minlength=vocab).double() / rows
    sigma = torch.sqrt(probs * (1 - probs) / rows).double()
    assert torch.all((freq - probs).abs() <= 4.5 * sigma + 1e-9), (freq, probs)
    torch.testing.assert_close(logprobs.squeeze(-1), torch.log(probs)[tokens], atol=2e-5, rtol=0)


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_greedy_rows_take_the_lowest_argmax(sas, scores_reference, block_size, programs_per_row):
    logits, seeds, positions = _inputs(3, 300, seed=5)
    logits[0, [17, 250]] = 40.0  # tie in different tiles: the lower token id wins
    logits[1, 299] = 40.0
    tokens, _, ranks = _check(
        sas, scores_reference, logits, torch.zeros(3), seeds, positions,
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    assert tokens.tolist() == [17, 299, int(logits[2].argmax())]
    assert ranks.tolist() == [2, 1, 1]


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_banned_tokens_are_never_sampled(sas, scores_reference, block_size, programs_per_row):
    """min_tokens: the stop tokens hold almost all the mass, are banned in rows 0-2, and are free again in row 3."""
    logits, seeds, positions = _inputs(4, 500, seed=6, scale=1.0)
    stop = torch.tensor([3, 130, 499], dtype=torch.int32)
    logits[:, stop.long()] = 30.0
    banned = stop.expand(4, 3).contiguous()
    num_banned = torch.tensor([3, 3, 2, 0])
    temperature = torch.tensor([1.0, 0.0, 1.0, 1.0])
    tokens, logprobs, _ = _check(
        sas, scores_reference, logits, temperature, seeds, positions, banned, num_banned,
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    assert all(t not in (3, 130, 499) for t in tokens[:2].tolist())
    assert tokens[2] == 499  # the only stop token still allowed in row 2
    assert tokens[3] in (3, 130, 499)
    # The logprob is under the distribution without the banned tokens.
    assert logprobs[0, 0] > math.log(1 / 500) - 5


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_rank_of_a_token_deep_in_the_tail(sas, scores_reference, block_size, programs_per_row):
    """A flat row at high temperature samples far from the top, so the rank pass reads most tiles again."""
    logits, seeds, positions = _inputs(8, 400, seed=7, scale=0.05)
    _, _, ranks = _check(
        sas, scores_reference, logits, torch.full((8,), 5.0), seeds, positions,
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    assert ranks.max() > 50


@interpreted_only
def test_filtered_and_invalid_rows(sas, scores_reference):
    """Rows that already hold -inf (a grammar mask): the draw stays in the support. An all -inf row gives NaN."""
    logits, seeds, positions = _inputs(3, 400, seed=8)
    logits[0, :390] = -INF
    logits[1] = -INF
    logits[1, 222] = 0.5
    logits[2] = -INF
    tokens, logprobs, ranks = sas.sample_and_score(
        logits, torch.ones(3), seeds, positions, block_size=64, programs_per_row=3
    )
    assert tokens[0] >= 390 and tokens[1] == 222
    assert logprobs[1, 0] == 0.0 and ranks[1] == 1
    assert tokens[2] == 0 and math.isnan(logprobs[2, 0])
    _check(
        sas, scores_reference, logits[:2], torch.ones(2), seeds[:2], positions[:2], block_size=64, programs_per_row=3
    )


@interpreted_only
def test_default_layout_strided_rows_and_deployed_vocabulary(sas, scores_reference):
    """No layout arguments, every second row of a larger buffer, Qwen3's vocabulary size (151,936)."""
    big, seeds, positions = _inputs(4, 151_936, torch.bfloat16, seed=9)
    logits = big[::2]
    stop = torch.tensor([[151_643, 151_645]] * 2, dtype=torch.int32)
    _check(sas, scores_reference, logits, torch.tensor([1.0, 0.6]), seeds[:2], positions[:2], stop)


@interpreted_only
def test_rejects_unsupported_inputs(sas):
    logits, seeds, positions = _inputs(2, 10)
    temperature = torch.ones(2)
    with pytest.raises(ValueError, match="dtype"):
        sas.sample_and_score(logits.double(), temperature, seeds, positions)
    with pytest.raises(ValueError, match="temperature"):
        sas.sample_and_score(logits, torch.ones(3), seeds, positions)
    with pytest.raises(ValueError, match="banned tokens"):
        sas.sample_and_score(logits, temperature, seeds, positions, torch.zeros(2, 9, dtype=torch.int32))
    with pytest.raises(ValueError, match="num_banned needs"):
        sas.sample_and_score(logits, temperature, seeds, positions, None, torch.zeros(2))
    with pytest.raises(ValueError, match="power of two"):
        sas.sample_and_score(logits, temperature, seeds, positions, block_size=48)
    tokens, logprobs, ranks = sas.sample_and_score(logits[:0], temperature[:0], seeds[:0], positions[:0])
    assert tokens.shape == (0,) and logprobs.shape == (0, 1) and ranks.shape == (0,)

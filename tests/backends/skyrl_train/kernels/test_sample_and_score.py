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


def _check(
    sas, scores_reference, logits, temperature, seeds, positions, banned=None, num_banned=None,
    top_k=None, top_p=None, **kwargs,
):  # fmt: skip
    """Token = argmax of the reference noised values; logprob and rank = the fp64 reference on the processed row.

    With top-k / top-p the processed row is the reference kept set. Rows whose top-p target is within ``2e-5`` of a
    prefix mass are not compared: there the fp32 kernel may keep one token more or less than the fp64 reference.
    """
    tokens, logprobs, ranks = sas.sample_and_score(
        logits, temperature, seeds, positions, banned, num_banned, top_k=top_k, top_p=top_p, **kwargs
    )
    batch, vocab = logits.shape
    assert tokens.shape == (batch,) and tokens.dtype == torch.int64
    assert logprobs.shape == (batch, 1) and logprobs.dtype == torch.float32
    assert ranks.shape == (batch,) and ranks.dtype == torch.int64

    processed = sas.processed_logits_reference(logits, temperature, banned, num_banned)
    clear = torch.ones(batch, dtype=torch.bool)
    if top_k is not None or top_p is not None:
        processed, margin = sas.top_k_top_p_reference(processed, top_k, top_p)
        clear = margin > 2e-5
        assert clear.float().mean() >= 0.5
    noised = processed.double() + sas.gumbel_noise_reference(seeds, positions, vocab)
    noised = torch.where((temperature == 0).unsqueeze(-1), processed.double(), noised)
    # The kernel's noise is fp32 with a series for one logarithm, so allow a near-tie to resolve either way.
    picked = noised.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    assert torch.all((picked >= noised.max(dim=-1).values - 1e-4)[clear]), (tokens, noised.argmax(dim=-1))

    ref_logprobs, ref_ranks = scores_reference(processed, tokens)
    assert torch.equal(ranks[clear], ref_ranks[clear])
    torch.testing.assert_close(logprobs.double()[clear], ref_logprobs[clear], atol=2e-5, rtol=0, equal_nan=True)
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


# ---- Two-pass layout: the noise only in the tiles that can win.


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("scale", [0.05, 3.0, 12.0])
def test_two_pass_draws_the_same_token(sas, scores_reference, block_size, programs_per_row, scale):
    """Flat rows skip no tile, peaked rows skip nearly all: the token, the rank and the logprob do not change."""
    logits, seeds, positions = _inputs(6, 600, seed=int(scale * 100) + block_size, scale=scale)
    logits[4, [100, 550]] = logits[4].max() + 1.0  # a tie for the row max in different tiles
    temperature = torch.tensor([1.0, 0.6, 1.3, 0.0, 0.0, 2.5])
    stop = torch.tensor([[int(logits[r].argmax()), 7] for r in range(6)], dtype=torch.int32)
    num_banned = torch.tensor([2, 0, 1, 2, 0, 1])
    layout = dict(block_size=block_size, programs_per_row=programs_per_row)
    one = sas.sample_and_score(logits, temperature, seeds, positions, stop, num_banned, **layout)
    two = _check(
        sas, scores_reference, logits, temperature, seeds, positions, stop, num_banned, two_pass=True, **layout
    )
    assert torch.equal(two[0], one[0])
    assert torch.equal(two[2], one[2])
    torch.testing.assert_close(two[1], one[1], atol=2e-5, rtol=0)


@interpreted_only
def test_noise_bound_covers_the_largest_noise(sas):
    """The skip rule is exact only if no lane can draw more noise than ``GUMBEL_NOISE_MAX``."""
    smallest_uniform = 0.5 * 2.0**-32
    assert -math.log(-math.log1p(-smallest_uniform)) < sas.GUMBEL_NOISE_MAX - 1e-3
    noise = sas.gumbel_noise_reference(torch.arange(40) * 7919, torch.arange(40) * 31, 50_000)
    assert noise.max() < sas.GUMBEL_NOISE_MAX


# ---- Top-k / top-p.

FILTERS = [  # (top_k, top_p) per row; 0 and 1.0 mean "off"
    ([1, 5, 40, 0, 0, 0], [1.0, 1.0, 1.0, 0.5, 0.9, 0.99]),
    ([20, 20, 3, 200, 50, 0], [0.95, 0.5, 0.99, 0.9, 0.3, 1.0]),
]


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", [(16, 2), (64, 1), (64, 8), (256, 3)])
@pytest.mark.parametrize("filters", FILTERS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_top_k_top_p_matches_reference(sas, scores_reference, block_size, programs_per_row, filters, dtype):
    """bf16 rows have many equal logits, so the cutoff often falls inside a group of ties."""
    logits, seeds, positions = _inputs(6, 700, dtype, seed=block_size + len(filters[0]), scale=2.0)
    temperature = torch.tensor([1.0, 0.6, 1.3, 0.0, 1.0, 0.8])
    _check(
        sas, scores_reference, logits, temperature, seeds, positions,
        top_k=torch.tensor(filters[0]), top_p=torch.tensor(filters[1]),
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", [(32, 2), (64, 8)])
def test_top_k_keeps_the_lowest_ids_of_a_tie(sas, block_size, programs_per_row):
    """Ten tokens share the cutoff logit, spread over the tiles. Top-k = 5 keeps 2 above them and the first 3."""
    rows = 60
    row = torch.full((300,), -5.0)
    row[[20, 250]] = 2.5
    tied = [3, 17, 40, 41, 90, 133, 180, 222, 260, 299]
    row[tied] = 2.0
    logits = row.expand(rows, 300).contiguous()
    g = torch.Generator().manual_seed(1)
    seeds = torch.randint(-(2**62), 2**62, (rows,), generator=g)
    positions = torch.randint(0, 9999, (rows,), generator=g)
    tokens, logprobs, ranks = sas.sample_and_score(
        logits, torch.ones(rows), seeds, positions, top_k=torch.full((rows,), 5),
        block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    assert set(tokens.tolist()) == {20, 250, 3, 17, 40}
    total = 2 * math.exp(2.5) + 3 * math.exp(2.0)
    at_cutoff = torch.isin(tokens, torch.tensor([3, 17, 40]))
    torch.testing.assert_close(
        logprobs[at_cutoff, 0], torch.full((int(at_cutoff.sum()),), 2.0 - math.log(total)), atol=2e-5, rtol=0
    )
    assert set(ranks[at_cutoff].tolist()) == {5}  # 2 above + the 3 kept copies, not all 10
    assert set(ranks[~at_cutoff].tolist()) == {2}


@interpreted_only
def test_top_p_keeps_the_fewest_copies_of_a_tie(sas):
    """Mass 0.5 on one token and 0.05 on each of ten tied tokens. Top-p 0.62 needs 3 of the ten: the lowest ids."""
    rows = 60
    row = torch.full((200,), -INF)
    row[77] = math.log(0.5)
    tied = [5, 30, 31, 64, 100, 120, 150, 160, 190, 199]
    row[tied] = math.log(0.05)
    logits = row.expand(rows, 200).contiguous()
    g = torch.Generator().manual_seed(2)
    seeds = torch.randint(-(2**62), 2**62, (rows,), generator=g)
    positions = torch.randint(0, 9999, (rows,), generator=g)
    tokens, logprobs, _ = sas.sample_and_score(
        logits, torch.ones(rows), seeds, positions, top_p=torch.full((rows,), 0.62),
        block_size=32, programs_per_row=3,
    )  # fmt: skip
    assert set(tokens.tolist()) == {77, 5, 30, 31}
    assert logprobs[tokens == 77, 0][0].item() == pytest.approx(math.log(0.5 / 0.65), abs=2e-5)


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", [(64, 4), (256, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wide_kept_sets_are_narrowed(sas, scores_reference, block_size, programs_per_row, dtype):
    """More candidates than the scratch row holds: flat rows with top-p, and top-k above the tile count.

    Rows 2 and 4 have a wide top-k and a top-p cut far above its end, outside the bracket of the k-th token.
    """
    logits, seeds, positions = _inputs(6, 3000, dtype, seed=21, scale=0.5)
    temperature = torch.tensor([1.0, 1.0, 0.7, 1.3, 1.0, 0.9])
    top_k = torch.tensor([0, 600, 600, 0, 2500, 2999])
    top_p = torch.tensor([0.9, 1.0, 0.8, 0.5, 0.3, 1.0])
    _check(
        sas, scores_reference, logits, temperature, seeds, positions,
        top_k=top_k, top_p=top_p, block_size=block_size, programs_per_row=programs_per_row,
    )  # fmt: skip
    processed = sas.processed_logits_reference(logits, temperature)
    kept = (sas.top_k_top_p_reference(processed, top_k, top_p)[0] > -INF).sum(dim=-1)
    assert torch.all(kept > sas._CANDIDATE_CAPACITY)


@interpreted_only
def test_a_wide_tie_at_the_cutoff(sas):
    """1,000 tokens share one logit, more than the scratch row holds, so no sort can split them.

    One token has mass 0.2 and each tied token 0.0008. Top-k 301 keeps the first 300 of the tie. Top-p 0.61 needs
    mass 0.41 from the tie: 513 copies. Top-k 301 with top-p 0.51 needs 0.51 * 0.44 - 0.2 = 0.0244: 31 copies.
    """
    rows = 24
    row = torch.full((1500,), -INF)
    row[700] = math.log(0.2)
    tied = torch.arange(1100) + torch.arange(1100) // 3  # ids with gaps
    tied = tied[tied != 700][:1000]
    row[tied] = math.log(0.0008)
    logits = row.expand(rows, 1500).contiguous()
    g = torch.Generator().manual_seed(4)
    seeds = torch.randint(-(2**62), 2**62, (rows,), generator=g)
    positions = torch.randint(0, 9999, (rows,), generator=g)
    for top_k, top_p, copies in [(301, 1.0, 300), (0, 0.61, 513), (301, 0.51, 31)]:
        tokens, logprobs, ranks = sas.sample_and_score(
            logits, torch.ones(rows), seeds, positions,
            top_k=torch.full((rows,), top_k), top_p=torch.full((rows,), top_p), block_size=128, programs_per_row=4,
        )  # fmt: skip
        assert set(tokens.tolist()) <= set(tied[:copies].tolist()) | {700}
        in_tie = tokens != 700
        assert in_tie.any()
        assert set(ranks[in_tie].tolist()) == {1 + copies}
        expected = math.log(0.0008 / (0.2 + copies * 0.0008))
        torch.testing.assert_close(logprobs[in_tie, 0], torch.full((int(in_tie.sum()),), expected), atol=2e-5, rtol=0)


@interpreted_only
def test_a_row_of_equal_logits(sas):
    """Every token ties. Top-k keeps the first k ids; top-p keeps the fewest ids that reach the mass."""
    rows, vocab = 50, 900
    logits = torch.zeros(rows, vocab)
    g = torch.Generator().manual_seed(6)
    seeds = torch.randint(-(2**62), 2**62, (rows,), generator=g)
    positions = torch.randint(0, 9999, (rows,), generator=g)
    for top_k, top_p, kept in [(400, 1.0, 400), (0, 0.5, 450), (400, 0.75, 300)]:
        tokens, logprobs, ranks = sas.sample_and_score(
            logits, torch.ones(rows), seeds, positions,
            top_k=torch.full((rows,), top_k), top_p=torch.full((rows,), top_p), block_size=128, programs_per_row=2,
        )  # fmt: skip
        assert tokens.max() < kept and tokens.unique().numel() > 10
        assert set(ranks.tolist()) == {kept}
        torch.testing.assert_close(logprobs[:, 0], torch.full((rows,), -math.log(kept)), atol=2e-5, rtol=0)


@interpreted_only
def test_top_k_one_and_tiny_top_p_are_greedy(sas):
    logits, seeds, positions = _inputs(4, 500, seed=11)
    for kwargs in (dict(top_k=torch.ones(4, dtype=torch.int64)), dict(top_p=torch.full((4,), 1e-6))):
        tokens, logprobs, ranks = sas.sample_and_score(
            logits, torch.ones(4), seeds, positions, block_size=64, programs_per_row=2, **kwargs
        )
        assert torch.equal(tokens, logits.argmax(dim=-1))
        assert torch.all(logprobs == 0.0) and torch.all(ranks == 1)


@interpreted_only
def test_rows_with_the_filter_off_match_the_unfiltered_draw(sas):
    """top_k 0 or >= V and top_p >= 1 mean "off", also when other rows of the batch use a filter."""
    logits, seeds, positions = _inputs(4, 500, seed=12)
    temperature = torch.tensor([1.0, 0.7, 0.0, 1.0])
    layout = dict(block_size=64, programs_per_row=2)
    plain = sas.sample_and_score(logits, temperature, seeds, positions, two_pass=True, **layout)
    mixed = sas.sample_and_score(
        logits, temperature, seeds, positions,
        top_k=torch.tensor([0, 500, 9999, 3]), top_p=torch.tensor([1.0, 1.0, 1.5, 0.9]), **layout,
    )  # fmt: skip
    assert torch.equal(mixed[0][:3], plain[0][:3]) and torch.equal(mixed[2][:3], plain[2][:3])
    torch.testing.assert_close(mixed[1][:3], plain[1][:3], atol=2e-5, rtol=0)


@interpreted_only
def test_top_k_top_p_with_bans_and_peaked_rows(sas, scores_reference):
    """The stop tokens hold most of the mass and are banned: the kept set is built from what is left."""
    logits, seeds, positions = _inputs(6, 900, torch.bfloat16, seed=13, scale=6.0)
    stop = torch.tensor([[11, 600]] * 6, dtype=torch.int32)
    logits[:, [11, 600]] = 60.0
    _check(
        sas, scores_reference, logits, torch.tensor([1.0, 0.6, 0.6, 0.0, 1.0, 0.6]), seeds, positions, stop,
        torch.tensor([2, 2, 0, 2, 1, 2]),
        top_k=torch.tensor([20, 20, 20, 20, 0, 0]), top_p=torch.tensor([0.95, 0.95, 0.95, 0.95, 0.95, 1.0]),
        block_size=64, programs_per_row=4,
    )  # fmt: skip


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
    with pytest.raises(ValueError, match="two_pass"):
        sas.sample_and_score(logits, temperature, seeds, positions, top_p=torch.ones(2), two_pass=False)
    with pytest.raises(ValueError, match="top_k"):
        sas.sample_and_score(logits, temperature, seeds, positions, top_k=torch.ones(3))
    tokens, logprobs, ranks = sas.sample_and_score(logits[:0], temperature[:0], seeds[:0], positions[:0])
    assert tokens.shape == (0,) and logprobs.shape == (0, 1) and ranks.shape == (0,)

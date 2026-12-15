"""The sampled-token logprob + rank kernels (``kernels.sampled_token_scores``), run on CPU by Triton's interpreter.

The interpreter executes the same ``@triton.jit`` source with NumPy, so these tests cover the arithmetic and the
edge-case contract. They do not cover the compiled GPU code; see
``tests/backends/skyrl_train/gpu/gpu_ci/test_sampled_token_scores.py``.

Triton picks compiled or interpreted mode from ``TRITON_INTERPRET`` when it is first imported, so the kernel tests
only run in a process started with ``TRITON_INTERPRET=1``. In a normal run they are skipped and
``test_kernels_under_the_triton_interpreter`` starts that process for them.

Run with:
uv run --isolated --extra skyrl-train --extra dev pytest tests/backends/skyrl_train/kernels/test_sampled_token_scores.py
"""

import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("triton")

_MODULE_PATH = Path(__file__).parents[4] / "skyrl/backends/skyrl_train/kernels/sampled_token_scores.py"
_INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted_only = pytest.mark.skipif(not _INTERPRETED, reason="runs in the TRITON_INTERPRET=1 child process")
INF = float("inf")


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
def sts():
    """The kernel module, loaded by path so the child process does not import the rest of ``skyrl``."""
    spec = importlib.util.spec_from_file_location("_sampled_token_scores_interpreted", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(sts, logits, token_ids, *, block_size, programs_per_row, atol=2e-5):
    """Kernel output equals the fp64 reference: ranks exactly, logprobs within ``atol`` (NaN and -inf must match)."""
    logprobs, ranks = sts.sampled_token_scores(
        logits, token_ids, block_size=block_size, programs_per_row=programs_per_row
    )
    ref_logprobs, ref_ranks = sts.sampled_token_scores_reference(logits, token_ids)
    assert logprobs.shape == (logits.shape[0], 1) and logprobs.dtype == torch.float32
    assert ranks.shape == (logits.shape[0],) and ranks.dtype == torch.int64
    assert torch.equal(ranks, ref_ranks)
    torch.testing.assert_close(logprobs.double(), ref_logprobs, atol=atol, rtol=0, equal_nan=True)
    return logprobs, ranks


LAYOUTS = [(16, 1), (16, 2), (16, 5), (64, 1), (64, 8), (256, 3)]  # (block_size, programs_per_row)


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("vocab_size", [1, 7, 127, 1024, 1025])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_matches_fp64_reference(sts, block_size, programs_per_row, vocab_size, dtype):
    """Odd vocabulary sizes leave a partly filled last tile and, when split, programs with no tiles."""
    g = torch.Generator().manual_seed(vocab_size * 31 + block_size)
    logits = (torch.randn(5, vocab_size, generator=g) * 6).to(dtype)
    token_ids = torch.randint(0, vocab_size, (5,), generator=g)
    token_ids[0], token_ids[-1] = 0, vocab_size - 1
    # bf16 / fp16 logits are exact in fp64, so the bound is the fp32 arithmetic of the kernel, not the input dtype.
    _check(sts, logits, token_ids, block_size=block_size, programs_per_row=programs_per_row)


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_ties_count_in_the_rank(sts, block_size, programs_per_row):
    logits = torch.tensor([[3.0, 3.0, -1.0, 3.0] + [0.5] * 70, [2.0] * 74])
    _, ranks = _check(sts, logits, torch.tensor([3, 40]), block_size=block_size, programs_per_row=programs_per_row)
    assert ranks.tolist() == [3, 74]


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_truncated_support_and_fully_masked_tiles(sts, block_size, programs_per_row):
    """Top-k style rows: -inf everywhere except a few lanes, so most tiles are all -inf, including the first ones."""
    logits = torch.full((3, 700), -INF)
    logits[0, 699] = 0.0  # one survivor in the last tile: logprob 0, rank 1
    logits[1, [5, 300, 650]] = torch.tensor([1.0, 2.0, 3.0])
    logits[2, 0] = 4.0  # survivor in the first tile only
    logits[2, 400:420] = 3.5
    token_ids = torch.tensor([699, 300, 410])
    logprobs, ranks = _check(sts, logits, token_ids, block_size=block_size, programs_per_row=programs_per_row)
    assert logprobs[0, 0] == 0.0
    assert ranks.tolist() == [1, 2, 21]


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_extreme_logits_do_not_overflow(sts, block_size, programs_per_row):
    """exp() of the raw values overflows fp32; the shift by the running max keeps every term in [0, 1].

    The max sits late in the row, so the running sum is rescaled after it has collected terms.
    """
    logits = torch.full((2, 300), -1000.0)
    logits[0, 10], logits[0, 200], logits[0, 290] = 999.0, 1000.0, 1000.0
    logits[1, 0], logits[1, 299] = -80.0, 80.0
    token_ids = torch.tensor([10, 0])
    logprobs, ranks = _check(sts, logits, token_ids, block_size=block_size, programs_per_row=programs_per_row)
    assert ranks.tolist() == [3, 2]
    assert logprobs[0, 0].item() == pytest.approx(-1.0 - math.log(2 + math.exp(-1.0)), abs=1e-5)
    assert logprobs[1, 0].item() == pytest.approx(-160.0, abs=1e-4)


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_sampled_token_outside_the_support(sts, block_size, programs_per_row):
    """A forced token whose processed logit is -inf: logprob -inf, rank = vocab_size (no padding lanes counted)."""
    logits = torch.randn(2, 100, generator=torch.Generator().manual_seed(3))
    logits[:, 50] = -INF
    logprobs, ranks = _check(
        sts, logits, torch.tensor([50, 50]), block_size=block_size, programs_per_row=programs_per_row
    )
    assert torch.all(logprobs == -INF)
    assert ranks.tolist() == [100, 100]


@interpreted_only
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
def test_invalid_rows_give_nan_and_leave_other_rows_alone(sts, block_size, programs_per_row):
    """An all -inf row and a row with +inf have no distribution: NaN logprob, and the valid row is unaffected."""
    g = torch.Generator().manual_seed(11)
    logits = torch.randn(3, 90, generator=g)
    logits[0] = -INF
    logits[2, 17] = INF
    logprobs, ranks = sts.sampled_token_scores(
        logits, torch.tensor([4, 4, 4]), block_size=block_size, programs_per_row=programs_per_row
    )
    assert math.isnan(logprobs[0, 0]) and math.isnan(logprobs[2, 0])
    assert ranks[0] == 90
    ref_logprobs, ref_ranks = sts.sampled_token_scores_reference(logits[1:2], torch.tensor([4]))
    assert ranks[1] == ref_ranks[0]
    assert logprobs[1, 0].item() == pytest.approx(ref_logprobs[0, 0].item(), abs=2e-5)


@interpreted_only
def test_strided_rows_and_non_dense_columns(sts):
    """Every second row of a larger buffer (row stride 2V), and a view with column stride 2 (copied by the wrapper)."""
    g = torch.Generator().manual_seed(5)
    big = torch.randn(8, 200, generator=g)
    token_ids = torch.randint(0, 200, (4,), generator=g)
    _check(sts, big[::2], token_ids, block_size=64, programs_per_row=1)
    _check(sts, big[::2], token_ids, block_size=64, programs_per_row=3)
    cols = big[:4, ::2]
    token_ids = torch.randint(0, 100, (4,), generator=g)
    _check(sts, cols, token_ids, block_size=64, programs_per_row=2)


@interpreted_only
def test_layouts_agree_at_a_deployed_vocabulary_size(sts):
    """Qwen3's vocabulary (151,936 = 148 full tiles of 1,024 + 384): default tile size, 1 and 8 programs per row."""
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(2, 151_936, generator=g) * 4
    token_ids = torch.tensor([0, 151_935])
    _check(sts, logits, token_ids, block_size=1024, programs_per_row=1)
    _check(sts, logits, token_ids, block_size=1024, programs_per_row=8)


@interpreted_only
def test_default_layout(sts):
    """The rule fitted to the H100 sweep: tile 4,096 (1,024 for fp32 above 16 rows), 8 to 32 programs per row."""
    assert sts.default_block_size(512, torch.bfloat16) == 4096
    assert sts.default_block_size(1, torch.float16) == 4096
    assert sts.default_block_size(16, torch.float32) == 4096
    assert sts.default_block_size(17, torch.float32) == 1024
    assert sts.default_block_size(1024, torch.float32) == 1024
    tiles = 38  # 151,936 logits in tiles of 4,096
    assert [sts.default_programs_per_row(b, tiles) for b in (1, 64, 128, 256, 1024, 4096)] == [32, 32, 16, 8, 8, 8]
    assert sts.default_programs_per_row(1, 5) == 5  # at most one program per tile
    assert sts.default_programs_per_row(1, 1) == 1


@interpreted_only
def test_default_layout_is_used_and_correct(sts):
    """No layout arguments. 12,000 logits: 3 tiles of 4,096 at 3 rows; 12 tiles of 1,024 for fp32 at 17 rows."""
    g = torch.Generator().manual_seed(13)
    logits = torch.randn(17, 12_000, generator=g) * 4
    token_ids = torch.randint(0, 12_000, (17,), generator=g)
    token_ids[0], token_ids[-1] = 0, 11_999
    _check(sts, logits, token_ids, block_size=None, programs_per_row=None)
    _check(sts, logits[:3], token_ids[:3], block_size=None, programs_per_row=None)
    _check(sts, logits[:3].bfloat16(), token_ids[:3], block_size=None, programs_per_row=None)


@interpreted_only
def test_rejects_unsupported_inputs(sts):
    logits = torch.randn(2, 10)
    with pytest.raises(ValueError, match="dtype"):
        sts.sampled_token_scores(logits.double(), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="token_ids"):
        sts.sampled_token_scores(logits, torch.tensor([[0], [1]]))
    with pytest.raises(ValueError, match="power of two"):
        sts.sampled_token_scores(logits, torch.tensor([0, 1]), block_size=48)
    with pytest.raises(ValueError, match=r"\[batch, vocab\]"):
        sts.sampled_token_scores(logits[0], torch.tensor([0]))
    logprobs, ranks = sts.sampled_token_scores(logits[:0], torch.tensor([], dtype=torch.int64))
    assert logprobs.shape == (0, 1) and ranks.shape == (0,)

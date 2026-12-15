"""GPU tests: the compiled sampled-token logprob + rank kernels against an fp64 reference and vLLM's own kernels.

Run with:
uv run --isolated --extra dev --extra fsdp pytest tests/backends/skyrl_train/gpu/gpu_ci/test_sampled_token_scores.py

The edge-case contract (ties, masked tiles, invalid rows, input checks) is in the CPU interpreter tests,
``tests/backends/skyrl_train/kernels/test_sampled_token_scores.py``. The cases here repeat the ones where compiled
code can differ from the interpreter: dtypes, the partly filled last tile, row strides and large shapes.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

from skyrl.backends.skyrl_train.kernels.sampled_token_scores import (  # noqa: E402
    sampled_token_scores,
    sampled_token_scores_reference,
)

VOCAB = 151_936  # Qwen3: 148 full tiles of 1,024 + 384
INF = float("inf")
# (block_size, programs_per_row); None = the default rule for that value.
LAYOUTS = [(None, None), (1024, 1), (1024, 8), (1024, 149), (1024, None), (4096, 4), (256, 32)]


def _logits(batch: int, vocab: int, dtype: torch.dtype, seed: int, keep: float = 1.0) -> torch.Tensor:
    """Random logits; ``keep < 1`` sets the rest to -inf, as top-k / top-p filtering does."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(batch, vocab, device="cuda", generator=g) * 4
    if keep < 1.0:
        logits = logits.masked_fill(torch.rand(batch, vocab, device="cuda", generator=g) >= keep, -INF)
    return logits.to(dtype)


def _sample(logits: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.multinomial(torch.softmax(logits.float(), dim=-1), 1, generator=g).squeeze(-1)


def _check(logits, token_ids, block_size, programs_per_row, atol=5e-5):
    logprobs, ranks = sampled_token_scores(logits, token_ids, block_size=block_size, programs_per_row=programs_per_row)
    ref_logprobs, ref_ranks = sampled_token_scores_reference(logits, token_ids)
    assert logprobs.shape == (logits.shape[0], 1) and logprobs.dtype == torch.float32
    assert ranks.shape == (logits.shape[0],) and ranks.dtype == torch.int64
    assert torch.equal(ranks, ref_ranks)
    torch.testing.assert_close(logprobs.double(), ref_logprobs, atol=atol, rtol=0, equal_nan=True)
    return logprobs, ranks


@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch", [1, 16, 256])
def test_matches_fp64_reference(block_size, programs_per_row, dtype, batch):
    logits = _logits(batch, VOCAB, dtype, seed=batch)
    token_ids = _sample(logits, seed=1)
    token_ids[0] = VOCAB - 1  # last lane of the partly filled last tile
    _check(logits, token_ids, block_size, programs_per_row)


@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("keep", [0.5, 1e-3, 2e-5])
def test_filtered_support(block_size, programs_per_row, keep):
    """Top-p / top-k style rows. At ``keep=2e-5`` about 3 logits per row survive, so most tiles are all -inf."""
    logits = _logits(64, VOCAB, torch.float32, seed=3, keep=keep)
    logits[:, 77] = 1.0  # every row keeps at least one token
    _check(logits, _sample(logits, seed=4), block_size, programs_per_row)


@pytest.mark.parametrize("vocab", [1, 1023, 1025, 50_257, 262_144])
@pytest.mark.parametrize("programs_per_row", [1, 3, 16])
def test_vocabulary_sizes(vocab, programs_per_row):
    logits = _logits(8, vocab, torch.float32, seed=vocab)
    _check(logits, _sample(logits, seed=5), 1024, programs_per_row)


@pytest.mark.parametrize("programs_per_row", [1, 8])
def test_edge_rows(programs_per_row):
    """Ties, a sampled token at -inf, an all -inf row, extreme values: same answers as the interpreter tests."""
    logits = _logits(5, 5000, torch.float32, seed=9)
    logits[0, :3] = 50.0  # three-way tie at the top
    logits[1, 4000] = -INF  # sampled token outside the support
    logits[2] = -INF  # no distribution
    logits[3] = -1000.0
    logits[3, 4999] = 1000.0
    token_ids = torch.tensor([1, 4000, 10, 0, 123], device="cuda")
    logprobs, ranks = _check(logits, token_ids, 1024, programs_per_row)
    assert ranks[0] == 3
    assert logprobs[1, 0] == -INF and ranks[1] == 5000
    assert torch.isnan(logprobs[2, 0])
    assert logprobs[3, 0].item() == pytest.approx(-2000.0, abs=1e-3)


@pytest.mark.parametrize("programs_per_row", [1, 8])
def test_strided_rows(programs_per_row):
    big = _logits(32, VOCAB, torch.bfloat16, seed=11)
    rows = big[::2]
    assert rows.stride(0) == 2 * VOCAB
    _check(rows, _sample(rows, seed=12), 1024, programs_per_row)


@pytest.mark.vllm
@pytest.mark.parametrize("block_size,programs_per_row", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("keep", [1.0, 1e-3])
def test_matches_vllm_compute_topk_scores(block_size, programs_per_row, dtype, keep):
    """Same result as the pinned vLLM path for ``logprobs=0``: equal ranks, logprobs equal up to fp32 rounding."""
    logprob = pytest.importorskip("vllm.v1.worker.gpu.sample.logprob")
    logits = _logits(128, VOCAB, dtype, seed=21, keep=keep)
    logits[:, 77] = 1.0
    token_ids = _sample(logits, seed=22)
    stock = logprob.compute_topk_scores(logits, 0, token_ids)
    logprobs, ranks = sampled_token_scores(logits, token_ids, block_size=block_size, programs_per_row=programs_per_row)
    assert logprobs.shape == stock.logprobs.shape and logprobs.dtype == stock.logprobs.dtype
    assert ranks.shape == stock.selected_token_ranks.shape and ranks.dtype == stock.selected_token_ranks.dtype
    assert torch.equal(ranks, stock.selected_token_ranks)
    torch.testing.assert_close(logprobs, stock.logprobs, atol=5e-5, rtol=0)

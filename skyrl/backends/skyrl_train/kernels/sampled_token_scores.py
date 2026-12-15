"""Sampled-token logprob and rank from processed logits, in one read of each row.

SkyRL rollouts ask vLLM for the logprob of the sampled token only (``logprobs=0``, ``processed_logprobs``). For a row
``x`` of processed logits and its sampled index ``j`` the contract is:

    logprob = x[j] - logsumexp(x)
    rank    = count(x >= x[j])          (inclusive, so ties count; the sampled token itself gives rank >= 1)

vLLM 0.33 (``vllm/v1/worker/gpu/sample/logprob.py``, ``compute_topk_scores``) computes this with two kernel launches
that read each row three times: ``_topk_log_softmax_kernel`` scans for the max, scans again for ``sum(exp(x - max))``,
and ``_ranks_kernel`` scans a third time for the count. Both run one program per row.

This module reads each row once. A row is cut into tiles of ``block_size`` logits. Every tile updates three running
values (``_scan_tiles``):

    m = max so far
    s = sum(exp(x - m)) so far
    r = count(x >= x[j]) so far

The max is not known before the scan, so ``s`` is kept relative to the running max and rescaled when a tile raises
it: with ``u = max(m, max(tile))``, ``s <- s * exp(m - u) + sum(exp(tile - u))``. That costs one scalar ``exp`` per
tile next to ``block_size`` vector ones. At the end ``logprob = (x[j] - m) - log(s)``.

Two launch layouts (``programs_per_row``):

- ``1``: one program per row walks all tiles (``_scores_row_kernel``). One launch, no temporary memory. With few
  rows only a few of the GPU's streaming multiprocessors (SMs) have work.
- ``P > 1``: ``P`` programs per row each walk a contiguous slice of the tiles and write their ``(m, s, r)`` to a
  ``[B, P]`` workspace (``_scores_partial_kernel``); a second launch merges the ``P`` partials of each row
  (``_scores_reduce_kernel``) with the same rescaling rule. Two launches and ``12 * B * P`` bytes of workspace, but
  ``B * P`` programs to spread over the SMs.

Differences from vLLM's kernels, all at the edges:

- The exp-sum is added in a different order, so logprobs differ from vLLM's by fp32 rounding (not bit-identical).
  Ranks are integers and are identical for finite ``x[j]``.
- ``x[j] == -inf`` (a forced token outside the filtered support): logprob is ``-inf`` as in vLLM. The rank here is
  ``vocab_size``; vLLM's kernel also counts its out-of-row padding lanes, so it returns more than ``vocab_size``.
- A row that is all ``-inf``, or that holds ``+inf`` or NaN, has no valid distribution. The logprob is NaN, as in
  vLLM. Callers that can produce such rows must handle them before sampling.

Measured on one H100 at ``V = 151,936`` (``skyrl/benchmarks/bench_sampled_token_scores.py``, GPU kernel time, bf16):
4.1 us against vLLM's 116.4 us at ``B = 1``, 59.3 against 261.6 us at ``B = 512``, 113.6 against 361.3 us at
``B = 1024``. At ``B = 1024`` the scan moves about 2.7 TB/s, close to the memory bandwidth of the GPU. Splitting rows
wins on GPU time at every batch size measured, by 7% at ``B = 1024``; it costs one more launch and the workspace
allocation on the host. Other GPUs are not measured.

Nothing in the inference path calls this module yet. Tests: ``tests/backends/skyrl_train/kernels`` (Triton's CPU
interpreter) and ``tests/backends/skyrl_train/gpu/gpu_ci/test_sampled_token_scores.py``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Default layout, fitted to the H100 sweep in the module docstring (within 3% of the best measured layout at every
# batch size from 1 to 1,024 for bf16). Other GPUs and vocabulary sizes are not measured.
_WIDE_BLOCK_SIZE = 4096
_FP32_SMALL_BATCH_BLOCK_SIZE = 1024
_FP32_SMALL_BATCH_MAX = 512
_TARGET_PROGRAMS = 2048
_MIN_PROGRAMS_PER_ROW = 8
_MAX_PROGRAMS_PER_ROW = 32
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _scan_tiles(row_ptr, x, first_tile, last_tile, vocab_size, BLOCK: tl.constexpr):
    """Running ``(max, sum(exp(v - max)), count(v >= x))`` over tiles ``[first_tile, last_tile)`` of one row.

    ``x`` is the sampled logit as fp32. Every logit is widened to fp32 before use; fp16 / bf16 -> fp32 is exact and
    keeps order, so the rank equals the count on the stored values.
    """
    m = float("-inf")
    s = 0.0
    r = 0
    for tile in range(first_tile, last_tile):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        in_row = offs < vocab_size
        # The one read of this tile. Lanes past the end of the row become -inf: they add exp(-inf) = 0 to the sum
        # and cannot raise the max.
        v = tl.load(row_ptr + offs, mask=in_row, other=0.0).to(tl.float32)
        v = tl.where(in_row, v, float("-inf"))
        # `& in_row` keeps those padding lanes out of the count when x itself is -inf.
        r += tl.sum(((v >= x) & in_row).to(tl.int32))
        u = tl.maximum(m, tl.max(v))
        # While everything seen is -inf, shift by 0 instead: exp(-inf - (-inf)) would be NaN.
        shift = tl.where(u == float("-inf"), 0.0, u)
        s = s * tl.exp(m - shift) + tl.sum(tl.exp(v - shift))
        m = u
    return m, s, r


@triton.jit
def _scores_row_kernel(
    logprob_ptr,  # [B] fp32
    rank_ptr,  # [B] int64
    logits_ptr,  # [B, V]
    logits_stride,
    token_ids_ptr,  # [B] int64
    vocab_size,
    num_tiles,
    BLOCK: tl.constexpr,
):
    """Grid ``(B,)``: one program scans one whole row."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    token_id = tl.load(token_ids_ptr + row)
    x = tl.load(row_ptr + token_id).to(tl.float32)

    m, s, r = _scan_tiles(row_ptr, x, 0, num_tiles, vocab_size, BLOCK)

    tl.store(logprob_ptr + row, (x - m) - tl.log(s))
    tl.store(rank_ptr + row, r.to(tl.int64))


@triton.jit
def _scores_partial_kernel(
    m_ptr,  # [B, P] fp32
    s_ptr,  # [B, P] fp32
    r_ptr,  # [B, P] int32
    logits_ptr,  # [B, V]
    logits_stride,
    token_ids_ptr,  # [B] int64
    vocab_size,
    num_tiles,
    tiles_per_program,
    programs_per_row,
    BLOCK: tl.constexpr,
):
    """Grid ``(B, P)``: program ``(row, part)`` scans tiles ``[part * tiles_per_program, ...)`` of its row."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    row_ptr = logits_ptr + row * logits_stride
    token_id = tl.load(token_ids_ptr + row)
    x = tl.load(row_ptr + token_id).to(tl.float32)

    first_tile = part * tiles_per_program
    last_tile = tl.minimum(first_tile + tiles_per_program, num_tiles)
    m, s, r = _scan_tiles(row_ptr, x, first_tile, last_tile, vocab_size, BLOCK)

    out = row * programs_per_row + part
    tl.store(m_ptr + out, m)
    tl.store(s_ptr + out, s)
    tl.store(r_ptr + out, r)


@triton.jit
def _scores_reduce_kernel(
    logprob_ptr,  # [B] fp32
    rank_ptr,  # [B] int64
    m_ptr,  # [B, P] fp32
    s_ptr,  # [B, P] fp32
    r_ptr,  # [B, P] int32
    logits_ptr,  # [B, V]
    logits_stride,
    token_ids_ptr,  # [B] int64
    programs_per_row,
    PADDED_PROGRAMS: tl.constexpr,
):
    """Grid ``(B,)``: merge the ``P`` partials of one row. Same rule as the tile update in ``_scan_tiles``."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, PADDED_PROGRAMS)
    valid = part < programs_per_row
    base = row * programs_per_row
    m = tl.load(m_ptr + base + part, mask=valid, other=float("-inf"))
    s = tl.load(s_ptr + base + part, mask=valid, other=0.0)
    r = tl.load(r_ptr + base + part, mask=valid, other=0)

    row_max = tl.max(m)
    shift = tl.where(row_max == float("-inf"), 0.0, row_max)
    # A partial whose slice was all -inf has (m, s) = (-inf, 0): it adds 0 * exp(-inf) = 0.
    total = tl.sum(s * tl.exp(m - shift))

    row_ptr = logits_ptr + row * logits_stride
    token_id = tl.load(token_ids_ptr + row)
    x = tl.load(row_ptr + token_id).to(tl.float32)
    tl.store(logprob_ptr + row, (x - row_max) - tl.log(total))
    tl.store(rank_ptr + row, tl.sum(r).to(tl.int64))


def default_block_size(batch_size: int, dtype: torch.dtype) -> int:
    """Logits per tile: 4,096, except 1,024 for fp32 at ``batch_size <= 512``.

    A tile is one vector load, so a larger tile keeps more bytes in flight per program. fp32 rows are twice the
    bytes of bf16 / fp16 rows, and at small and medium batch the narrower tile measured faster for them. The fp32
    value above 512 rows rests on one measured batch size (1,024).
    """
    if dtype == torch.float32 and batch_size <= _FP32_SMALL_BATCH_MAX:
        return _FP32_SMALL_BATCH_BLOCK_SIZE
    return _WIDE_BLOCK_SIZE


def default_programs_per_row(batch_size: int, num_tiles: int) -> int:
    """Programs per row: about 2,048 programs in total, between 8 and 32 per row, at most one per tile."""
    wanted = triton.next_power_of_2(triton.cdiv(_TARGET_PROGRAMS, batch_size))
    wanted = max(_MIN_PROGRAMS_PER_ROW, min(wanted, _MAX_PROGRAMS_PER_ROW))
    return max(1, min(wanted, num_tiles))


def sampled_token_scores(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    programs_per_row: int | None = None,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logprob and rank of one sampled token per row of processed logits.

    Args:
        logits: ``[B, V]`` processed logits (after temperature, penalties and filtering), fp16, bf16 or fp32. Rows
            may be strided; a tensor whose last dimension is not dense is copied first.
        token_ids: ``[B]`` sampled token index per row, each in ``[0, V)``. Out-of-range indices are not checked.
        programs_per_row: ``1`` for one program per row, ``P > 1`` to split each row over ``P`` programs plus a
            reduction, ``None`` for ``default_programs_per_row``.
        block_size: logits per tile, a power of two, ``None`` for ``default_block_size``.

    Returns:
        ``(logprobs, ranks)``: ``[B, 1]`` fp32 and ``[B]`` int64, the shapes and dtypes of the ``logprobs`` and
        ``selected_token_ranks`` fields vLLM's ``compute_topk_scores`` returns for ``num_logprobs=0``.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be [batch, vocab], got shape {tuple(logits.shape)}")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"logits dtype must be one of {_SUPPORTED_DTYPES}, got {logits.dtype}")
    batch_size, vocab_size = logits.shape
    if token_ids.shape != (batch_size,):
        raise ValueError(f"token_ids must have shape ({batch_size},), got {tuple(token_ids.shape)}")
    if block_size is None:
        block_size = default_block_size(batch_size, logits.dtype)
    if block_size < 1 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of two, got {block_size}")

    logprobs = torch.empty(batch_size, dtype=torch.float32, device=logits.device)
    ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    if batch_size == 0 or vocab_size == 0:
        return logprobs.fill_(float("nan")).unsqueeze(-1), ranks.zero_()

    if logits.stride(1) != 1:
        logits = logits.contiguous()
    token_ids = token_ids.to(torch.int64).contiguous()

    num_tiles = triton.cdiv(vocab_size, block_size)
    if programs_per_row is None:
        programs_per_row = default_programs_per_row(batch_size, num_tiles)
    if programs_per_row < 1:
        raise ValueError(f"programs_per_row must be >= 1, got {programs_per_row}")
    programs_per_row = min(programs_per_row, num_tiles)

    if programs_per_row == 1:
        _scores_row_kernel[(batch_size,)](
            logprobs, ranks, logits, logits.stride(0), token_ids, vocab_size, num_tiles, BLOCK=block_size
        )
        return logprobs.unsqueeze(-1), ranks

    tiles_per_program = triton.cdiv(num_tiles, programs_per_row)
    part_max = torch.empty((batch_size, programs_per_row), dtype=torch.float32, device=logits.device)
    part_sum = torch.empty_like(part_max)
    part_rank = torch.empty((batch_size, programs_per_row), dtype=torch.int32, device=logits.device)
    _scores_partial_kernel[(batch_size, programs_per_row)](
        part_max,
        part_sum,
        part_rank,
        logits,
        logits.stride(0),
        token_ids,
        vocab_size,
        num_tiles,
        tiles_per_program,
        programs_per_row,
        BLOCK=block_size,
    )
    _scores_reduce_kernel[(batch_size,)](
        logprobs,
        ranks,
        part_max,
        part_sum,
        part_rank,
        logits,
        logits.stride(0),
        token_ids,
        programs_per_row,
        PADDED_PROGRAMS=triton.next_power_of_2(programs_per_row),
    )
    return logprobs.unsqueeze(-1), ranks


def sampled_token_scores_reference(
    logits: torch.Tensor, token_ids: torch.Tensor, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    """The contract in plain PyTorch, on any device: ``(logprobs [B, 1] in dtype, ranks [B] int64)``.

    The logprob is computed in ``dtype`` (fp64 by default, the accuracy reference). The rank compares the stored
    values.
    """
    index = token_ids.to(torch.int64).unsqueeze(-1)
    selected = logits.gather(-1, index)
    ranks = (logits >= selected).sum(dim=-1)
    wide = logits.to(dtype)
    logprobs = wide.gather(-1, index) - torch.logsumexp(wide, dim=-1, keepdim=True)
    return logprobs, ranks

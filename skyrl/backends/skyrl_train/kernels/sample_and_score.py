"""Sample one token per row and score it, in one read of the raw logits.

For SkyRL rollouts (``logprobs=0``, ``processed_logprobs``, ``min_tokens=1``, no top-k / top-p) vLLM 0.33 runs this
tail on the ``[B, V]`` logits every decode step:

1. copy the logits to a new fp32 tensor (``Sampler.apply_sampling_params``);
2. write ``-inf`` at the stop tokens while ``min_tokens`` is active (``_bias_kernel``);
3. divide the tensor by the temperature in place (``_temperature_kernel``, skipped at temperature 0 and 1);
4. add Gumbel noise and take the argmax (``gumbel_sample``: one program per 1,024 logits, then two PyTorch calls);
5. read the tensor three more times for the logprob and the rank (``compute_topk_scores``).

``sample_and_score`` returns the same token, logprob and rank without writing the processed logits. One launch of
``_sample_partial_kernel`` reads every tile once and, in registers, masks the banned tokens, divides by the
temperature, adds the noise, and updates the running logsumexp values and the best noised value. A second launch,
``_sample_reduce_kernel``, merges the partial results of each row into the token and its logprob, then computes
the rank.

The rank ``count(x >= x[token])`` needs the token, which is known only after the scan. The first launch therefore
stores the max of every tile, and the reduction reads again only the tiles whose max reaches ``x[token]``. For a
sampled token near the top of the distribution that is a few tiles; for a token deep in the tail it is the whole
row. The result is exact in both cases.

Same token as vLLM: the noise of a lane is a hash of ``(seed, position, token id)``, not a stream, so it does not
depend on how the row is cut into tiles and programs. ``_murmur3_*`` and ``_log1p_neg_stable`` below are copies of
vLLM 0.33.0's helpers (``vllm/v1/worker/gpu/sample/gumbel.py``, Apache-2.0), kept here so that the module imports
and runs under Triton's CPU interpreter without vLLM. The GPU test compares tokens with vLLM's ``gumbel_sample``;
a vLLM bump that changes the noise fails that test. Ties in the noised value go to the lowest token id, as in vLLM.

Two layouts:

- One-pass (``two_pass=False``, the default without a filter): the first launch adds the noise to every lane, as
  described above.
- Two-pass (``two_pass=True``): the first launch (``_stats_partial_kernel``) reads the logits once for the
  logsumexp values and the tile maxes, without noise. Then one program per row (``_select_kernel``) reads again
  only the tiles that can matter. It starts from the noised value of the row-max token and skips every tile whose
  max plus the largest possible noise (``GUMBEL_NOISE_MAX``) is below the best value so far. On rollout rows most
  tiles are skipped; on a flat row none is, and that row costs a second full read in one program.

Top-k / top-p (two-pass only) are applied in ``_select_kernel`` before the draw. The kept set is a prefix of the
tokens ordered by (logit descending, token id ascending): the first ``k``, then the shortest prefix of those whose
mass reaches ``p`` times the mass of the first ``k``. The kernel copies the largest logits of the row to a scratch
row (``_gather_candidates``), sorts them in registers and reads the prefix off the sorted values. The tile maxes
say which tiles hold those logits: for top-k the tiles at or above the k-th largest tile max, for top-p the tiles
found by walking down the sorted tile maxes (``_raise_lower_bound``). A row with more than 256 candidates (a wide
kept set) falls back to ``_search_cutoff``, which halves the candidate values with one sweep per step; that path
is slow, and on such rows vLLM's filter is faster. This is vLLM's rule with a different search, so a row
whose prefix mass is within fp32 rounding of the target can keep one token more or less than vLLM. The logprob is
under the kept set; the rank counts kept tokens only.

Not supported; the caller must use the stock path: min-p, logit bias, allowed token ids, custom logits processors,
structured output, speculative decoding, sampling-mask capture, fp64 noise, more than ``MAX_BANNED_TOKENS`` banned
tokens in a row.

Status: the one-pass layout is measured on one H100 (2.5x faster than the vLLM tail at 512 to 1,024 rows, same
tokens). The two-pass layout and top-k / top-p run under Triton's CPU interpreter and compile for ``sm_90``; they
are not run on a GPU yet. Nothing in the inference path calls this module.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from skyrl.backends.skyrl_train.kernels.sampled_token_scores import (
    default_block_size,
    default_programs_per_row,
)

MAX_BANNED_TOKENS = 8
# Upper bound of the Gumbel noise the helpers below can produce. The smallest uniform is 0.5 * 2**-32, which gives
# -log(-log1p(-u)) = 22.8739; the rest is margin for fp32 rounding. A lane whose logit is more than this below the
# best noised value found so far cannot win.
GUMBEL_NOISE_MAX = 22.876
# Cap on the sweeps of one cutoff search. A search halves the distinct candidate values each sweep, so real rows
# need a few sweeps; the cap only bounds the loop on adversarial data.
_MAX_SEARCH_SWEEPS = 64
# With top-k / top-p the cutoff is found among the few largest logits of a row. Up to this many of them are copied
# to a scratch row and sorted in registers; a row with more candidates takes the sweep-based search. A power of two.
_CANDIDATE_CAPACITY = 256
# Tile size when a filter is set. The second launch reads whole tiles around the kept tokens, so small tiles cost
# less there (measured on H100: 2x faster than 4,096 for top-k 20 at 512 rows and above).
_FILTER_BLOCK_SIZE = 1024
# Triton reads module globals inside a kernel only when they are constexpr.
_GUMBEL_NOISE_MAX = tl.constexpr(GUMBEL_NOISE_MAX)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT32_MAX = 2**31 - 1

# ---- Copied from vLLM 0.33.0, vllm/v1/worker/gpu/sample/gumbel.py (Apache-2.0). Do not edit: the sampled token
# ---- equals vLLM's only while these match. `domain` and the fp64 path are left out; both are unused here.


@triton.jit
def _murmur3_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _murmur3_rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _murmur3_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_fmix32(h):
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def _murmur3_hash32(seed, pos, offset):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    # Keep the request-wide prefix scalar until the token offset is mixed in.
    h = (seed ^ seed).to(tl.uint32)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, offset)
    return _murmur3_fmix32(h ^ 16)


@triton.jit
def _murmur3_uniform32(seed, pos, offset):
    random32 = _murmur3_hash32(seed, pos, offset)
    # Both 16-bit halves convert to fp32 exactly; their sum is the correctly rounded fp32 value of
    # (random32 + 0.5) * 2**-32.
    hi16 = (random32 >> 16).to(tl.int32)
    lo16 = (random32 & 0xFFFF).to(tl.int32)
    return hi16.to(tl.float32) * 1.52587890625e-05 + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10


@triton.jit
def _log1p_neg_stable(value):
    # log(1 - value): a degree-8 series below 0.25, the direct form elsewhere.
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial

    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


# ---- End of the copied helpers.


@triton.jit
def _processed_tile(row_ptr, tile, vocab_size, temp_div, banned_ptr, num_banned, BLOCK: tl.constexpr):
    """One tile of the processed row, in fp32: banned tokens and lanes past the row are -inf, the rest ``v / T``.

    Returns ``(x, in_row, offs)``. Both kernels build the processed values with this function, so the value the
    rank pass compares is the value the scan saw.
    """
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    in_row = offs < vocab_size
    v = tl.load(row_ptr + offs, mask=in_row, other=0.0).to(tl.float32)
    v = tl.where(in_row, v, float("-inf"))
    for k in range(num_banned):
        v = tl.where(offs == tl.load(banned_ptr + k), float("-inf"), v)
    return v / temp_div, in_row, offs


@triton.jit
def _sample_partial_kernel(
    m_ptr,  # [B, P] fp32: max of the processed logits in this program's slice
    s_ptr,  # [B, P] fp32: sum(exp(x - m)) over the slice
    best_ptr,  # [B, P] fp32: largest noised value in the slice
    best_idx_ptr,  # [B, P] int32: its token id (the lowest id on a tie)
    tile_max_ptr,  # [B, num_tiles] fp32: max of the processed logits per tile, for the rank pass
    logits_ptr,  # [B, V]
    logits_stride,
    temperature_ptr,  # [B] fp32
    seeds_ptr,  # [B] int64
    pos_ptr,  # [B] int64
    banned_ptr,  # [B, MAX_BANNED] int32
    num_banned_ptr,  # [B] int32
    vocab_size,
    num_tiles,
    tiles_per_program,
    programs_per_row,
    BLOCK: tl.constexpr,
    MAX_BANNED: tl.constexpr,
):
    """Grid ``(B, P)``: program ``(row, part)`` scans tiles ``[part * tiles_per_program, ...)`` of its row once."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    row_ptr = logits_ptr + row * logits_stride
    temp = tl.load(temperature_ptr + row)
    # vLLM leaves the logits as they are at temperature 0 (greedy) and 1.
    temp_div = tl.where(temp == 0.0, 1.0, temp)
    seed = tl.load(seeds_ptr + row)
    pos = tl.load(pos_ptr + row)
    row_banned_ptr = banned_ptr + row * MAX_BANNED
    num_banned = tl.load(num_banned_ptr + row)

    m = float("-inf")
    s = 0.0
    best = float("-inf")
    best_idx = 0
    first_tile = part * tiles_per_program
    last_tile = tl.minimum(first_tile + tiles_per_program, num_tiles)
    for tile in range(first_tile, last_tile):
        x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, row_banned_ptr, num_banned, BLOCK)

        # Running logsumexp, as in sampled_token_scores._scan_tiles.
        tile_max = tl.max(x)
        tl.store(tile_max_ptr + row * num_tiles + tile, tile_max)
        u = tl.maximum(m, tile_max)
        shift = tl.where(u == float("-inf"), 0.0, u)
        s = s * tl.exp(m - shift) + tl.sum(tl.exp(x - shift))
        m = u

        # Gumbel-max: argmax(x + noise) is a draw from softmax(x). Greedy rows take the plain argmax.
        noised = x
        if temp != 0.0:
            uniform = _murmur3_uniform32(seed, pos, offs)
            noised = tl.where(in_row, x - tl.log(-_log1p_neg_stable(uniform)), float("-inf"))
        value, lane = tl.max(noised, axis=0, return_indices=True)
        # Strictly greater: tiles are visited in ascending order, so a tie keeps the lower token id.
        better = value > best
        best_idx = tl.where(better, tile * BLOCK + lane, best_idx)
        best = tl.where(better, value, best)

    out = row * programs_per_row + part
    tl.store(m_ptr + out, m)
    tl.store(s_ptr + out, s)
    tl.store(best_ptr + out, best)
    tl.store(best_idx_ptr + out, best_idx)


@triton.jit
def _sample_reduce_kernel(
    token_ptr,  # [B] int64
    logprob_ptr,  # [B] fp32
    rank_ptr,  # [B] int64
    m_ptr,
    s_ptr,
    best_ptr,
    best_idx_ptr,
    tile_max_ptr,
    logits_ptr,
    logits_stride,
    temperature_ptr,
    banned_ptr,
    num_banned_ptr,
    vocab_size,
    num_tiles,
    programs_per_row,
    BLOCK: tl.constexpr,
    MAX_BANNED: tl.constexpr,
    PADDED_PROGRAMS: tl.constexpr,
):
    """Grid ``(B,)``: merge the ``P`` partials of one row, then count the rank from the tiles that can hold it."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, PADDED_PROGRAMS)
    valid = part < programs_per_row
    base = row * programs_per_row
    m = tl.load(m_ptr + base + part, mask=valid, other=float("-inf"))
    s = tl.load(s_ptr + base + part, mask=valid, other=0.0)
    best = tl.load(best_ptr + base + part, mask=valid, other=float("-inf"))
    best_idx = tl.load(best_idx_ptr + base + part, mask=valid, other=0)

    row_max = tl.max(m)
    shift = tl.where(row_max == float("-inf"), 0.0, row_max)
    total = tl.sum(s * tl.exp(m - shift))

    # The winner is the largest noised value; among equal values the lowest token id.
    is_winner = (best == tl.max(best)) & valid
    token = tl.min(tl.where(is_winner, best_idx, 2147483647))

    # The processed logit of the winner, built the same way as in the scan.
    row_ptr = logits_ptr + row * logits_stride
    temp = tl.load(temperature_ptr + row)
    temp_div = tl.where(temp == 0.0, 1.0, temp)
    row_banned_ptr = banned_ptr + row * MAX_BANNED
    num_banned = tl.load(num_banned_ptr + row)
    v = tl.load(row_ptr + token).to(tl.float32)
    for k in range(num_banned):
        v = tl.where(token == tl.load(row_banned_ptr + k), float("-inf"), v)
    x_token = v / temp_div

    # Rank = count(x >= x_token). A tile whose max is below x_token adds nothing, so it is not read again.
    rank = 0
    for tile in range(0, num_tiles):
        if tl.load(tile_max_ptr + row * num_tiles + tile) >= x_token:
            x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, row_banned_ptr, num_banned, BLOCK)
            rank += tl.sum(((x >= x_token) & in_row).to(tl.int32))

    tl.store(token_ptr + row, token.to(tl.int64))
    tl.store(logprob_ptr + row, (x_token - row_max) - tl.log(total))
    tl.store(rank_ptr + row, rank.to(tl.int64))


@triton.jit
def _stats_partial_kernel(
    m_ptr,  # [B, P] fp32
    s_ptr,  # [B, P] fp32
    tile_max_ptr,  # [B, num_tiles] fp32
    logits_ptr,
    logits_stride,
    temperature_ptr,
    banned_ptr,
    num_banned_ptr,
    vocab_size,
    num_tiles,
    tiles_per_program,
    programs_per_row,
    BLOCK: tl.constexpr,
    MAX_BANNED: tl.constexpr,
):
    """Grid ``(B, P)``, first launch of the two-pass layout: the logsumexp partials and the max of every tile.

    This is ``_sample_partial_kernel`` without the noise. It is the only full read of the logits.
    """
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    row_ptr = logits_ptr + row * logits_stride
    temp = tl.load(temperature_ptr + row)
    temp_div = tl.where(temp == 0.0, 1.0, temp)
    row_banned_ptr = banned_ptr + row * MAX_BANNED
    num_banned = tl.load(num_banned_ptr + row)

    m = float("-inf")
    s = 0.0
    first_tile = part * tiles_per_program
    last_tile = tl.minimum(first_tile + tiles_per_program, num_tiles)
    for tile in range(first_tile, last_tile):
        x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, row_banned_ptr, num_banned, BLOCK)
        tile_max = tl.max(x)
        tl.store(tile_max_ptr + row * num_tiles + tile, tile_max)
        u = tl.maximum(m, tile_max)
        shift = tl.where(u == float("-inf"), 0.0, u)
        s = s * tl.exp(m - shift) + tl.sum(tl.exp(x - shift))
        m = u

    out = row * programs_per_row + part
    tl.store(m_ptr + out, m)
    tl.store(s_ptr + out, s)


@triton.jit
def _bracket_sweep(
    row_ptr,
    row_tile_max_ptr,
    num_tiles,
    vocab_size,
    temp_div,
    banned_ptr,
    num_banned,
    floor,
    lo,
    mid,
    hi,
    shift,
    USE_MASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One sweep for a cutoff search, over the tiles that hold candidates.

    Candidates are the values ``>= floor`` in the bracket ``(lo, hi]``, so a tile is read only if its max is above
    ``lo`` and at least ``floor``. Returns the statistic of the lanes above ``mid`` (their count, or with
    ``USE_MASS`` their ``sum(exp(x - shift))``) and the min and max of the candidates in ``(lo, mid]`` and in
    ``(mid, hi]``. ``mid >= lo``, so the tiles that are not read hold no lane above ``mid``.
    """
    stat = tl.zeros((), dtype=tl.float32)
    low_min = tl.full((), float("inf"), tl.float32)
    low_max = tl.full((), float("-inf"), tl.float32)
    high_min = tl.full((), float("inf"), tl.float32)
    high_max = tl.full((), float("-inf"), tl.float32)
    for tile in range(0, num_tiles):
        tile_max = tl.load(row_tile_max_ptr + tile)
        if (tile_max > lo) & (tile_max >= floor):
            x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, banned_ptr, num_banned, BLOCK)
            above = in_row & (x > mid)
            if USE_MASS:
                stat += tl.sum(tl.where(above, tl.exp(x - shift), 0.0))
            else:
                stat += tl.sum(above.to(tl.float32))
            candidate = in_row & (x >= floor) & (x > lo) & (x <= hi)
            low = candidate & (x <= mid)
            high = candidate & (x > mid)
            low_min = tl.minimum(low_min, tl.min(tl.where(low, x, float("inf"))))
            low_max = tl.maximum(low_max, tl.max(tl.where(low, x, float("-inf"))))
            high_min = tl.minimum(high_min, tl.min(tl.where(high, x, float("inf"))))
            high_max = tl.maximum(high_max, tl.max(tl.where(high, x, float("-inf"))))
    return stat, low_min, low_max, high_min, high_max


@triton.jit
def _raise_lower_bound(
    row_ptr,
    row_tile_max_ptr,
    ordered,  # the tile maxes of the row, sorted descending, padded with -inf to PADDED_TILES
    num_tiles,
    vocab_size,
    temp_div,
    banned_ptr,
    num_banned,
    floor,
    target,
    row_max,
    shift,
    BLOCK: tl.constexpr,
    PADDED_TILES: tl.constexpr,
):
    """A value ``lo`` with ``mass(x > lo) >= target``, found without reading the whole row; ``-inf`` if none is.

    Every kept token of top-p is then above ``lo``. The function tests the 2nd, 3rd, 5th, 9th, ... largest tile
    max. Testing the j-th one reads only the j - 1 tiles above it. The first one whose mass above reaches the
    target is returned; for a row whose kept tokens sit in a few tiles that happens within the first tests.
    """
    lo = tl.full((), float("-inf"), tl.float32)
    tiles = tl.arange(0, PADDED_TILES)
    probe_index = tl.zeros((), dtype=tl.int32) + 1
    searching = tl.zeros((), dtype=tl.int32) + 1
    while (searching != 0) and (probe_index < num_tiles):
        probe = tl.max(tl.where(tiles == probe_index, ordered, float("-inf")))
        # Below the floor there are no candidates; a probe equal to the row max tests nothing new.
        if (probe >= floor) & (probe < row_max):
            stat, unused_a, unused_b, unused_c, unused_d = _bracket_sweep(
                row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, banned_ptr, num_banned,
                probe, probe, probe, row_max, shift, True, BLOCK,
            )  # fmt: skip
            if stat >= target:
                lo = probe
                searching = searching - 1
        else:
            if probe < floor:
                searching = searching - 1
        probe_index = probe_index * 2
    return lo


@triton.jit
def _gather_candidates(
    scratch_ptr,  # [CAPACITY] fp32, this row's scratch
    row_ptr,
    row_tile_max_ptr,
    num_tiles,
    vocab_size,
    temp_div,
    banned_ptr,
    num_banned,
    floor,
    lo,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    """Copy the values ``>= floor`` and ``> lo`` to the scratch row, in token id order. Returns how many there are.

    Only the first ``CAPACITY`` are stored; a larger count tells the caller that the scratch row is not complete.
    """
    count = tl.zeros((), dtype=tl.int32)
    for tile in range(0, num_tiles):
        tile_max = tl.load(row_tile_max_ptr + tile)
        if (tile_max > lo) & (tile_max >= floor):
            x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, banned_ptr, num_banned, BLOCK)
            candidate = in_row & (x > lo) & (x >= floor)
            slot = tl.cumsum(candidate.to(tl.int32), axis=0) - 1 + count
            tl.store(scratch_ptr + slot, x, mask=candidate & (slot < CAPACITY))
            count += tl.sum(candidate.to(tl.int32))
    return count


@triton.jit
def _search_cutoff(
    row_ptr,
    row_tile_max_ptr,
    num_tiles,
    vocab_size,
    temp_div,
    banned_ptr,
    num_banned,
    floor,
    lo,
    target,
    row_max,
    shift,
    USE_MASS: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_SWEEPS: tl.constexpr,
):
    """The smallest candidate value ``v`` with ``stat(x > v) < target``, by sweeps. Candidates are ``>= floor``.

    This is the path for rows with more candidates than the scratch row holds. ``stat`` is the count of the lanes
    above ``v`` (top-k: ``target = k``) or their mass (top-p). It only grows as ``v`` falls, so the answer is a
    boundary. The bracket ``(lo, hi]`` always holds it: ``hi`` passes the test and every candidate ``<= lo`` fails
    it. Each sweep tests the midpoint of the candidate values still in the bracket and keeps the half that holds
    the boundary, with the min and max of the candidates in that half. When one distinct value is left, it is the
    answer. Each sweep reads only the tiles whose max is above ``lo``.
    """
    hi = row_max
    # The candidate range in the bracket. stat(x > row_max) = 0 < target, so `hi = row_max` passes the test.
    unused, value_min, value_max, unused_min, unused_max = _bracket_sweep(
        row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, banned_ptr, num_banned,
        floor, lo, row_max, hi, shift, USE_MASS, BLOCK,
    )  # fmt: skip
    sweeps = tl.zeros((), dtype=tl.int32)
    while (value_min < value_max) and (sweeps < MAX_SWEEPS):
        mid = value_min + (value_max - value_min) * 0.5
        # Two adjacent floats: the midpoint can round up to value_max, which would leave the upper half empty.
        mid = tl.where(mid >= value_max, value_min, mid)
        stat, low_min, low_max, high_min, high_max = _bracket_sweep(
            row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, banned_ptr, num_banned,
            floor, lo, mid, hi, shift, USE_MASS, BLOCK,
        )  # fmt: skip
        passes = stat < target
        hi = tl.where(passes, mid, hi)
        lo = tl.where(passes, lo, mid)
        value_min = tl.where(passes, low_min, high_min)
        value_max = tl.where(passes, low_max, high_max)
        sweeps += 1
    return value_max


@triton.jit
def _class_stats(
    row_ptr,
    row_tile_max_ptr,
    num_tiles,
    vocab_size,
    temp_div,
    banned_ptr,
    num_banned,
    value,
    shift,
    BLOCK: tl.constexpr,
):
    """Count and mass of the lanes above ``value`` and the count of the lanes equal to it."""
    count_above = tl.zeros((), dtype=tl.float32)
    mass_above = tl.zeros((), dtype=tl.float32)
    count_equal = tl.zeros((), dtype=tl.float32)
    for tile in range(0, num_tiles):
        if tl.load(row_tile_max_ptr + tile) >= value:
            x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, banned_ptr, num_banned, BLOCK)
            above = in_row & (x > value)
            count_above += tl.sum(above.to(tl.float32))
            mass_above += tl.sum(tl.where(above, tl.exp(x - shift), 0.0))
            count_equal += tl.sum((in_row & (x == value)).to(tl.float32))
    return count_above, mass_above, count_equal


@triton.jit
def _select_kernel(
    token_ptr,  # [B] int64
    logprob_ptr,  # [B] fp32
    rank_ptr,  # [B] int64
    m_ptr,
    s_ptr,
    tile_max_ptr,
    logits_ptr,
    logits_stride,
    temperature_ptr,
    seeds_ptr,
    pos_ptr,
    banned_ptr,
    num_banned_ptr,
    top_k_ptr,  # [B] int32; a row has no top-k when the value is <= 0 or >= vocab_size
    top_p_ptr,  # [B] fp32; a row has no top-p when the value is >= 1
    scratch_ptr,  # [B, CAPACITY] fp32 workspace for the candidate values (read only with FILTER)
    vocab_size,
    num_tiles,
    programs_per_row,
    BLOCK: tl.constexpr,
    MAX_BANNED: tl.constexpr,
    PADDED_PROGRAMS: tl.constexpr,
    PADDED_TILES: tl.constexpr,
    FILTER: tl.constexpr,
    CAPACITY: tl.constexpr,
    MAX_SWEEPS: tl.constexpr,
):
    """Grid ``(B,)``, second launch of the two-pass layout: one program finishes one row.

    It reads again only the tiles that can matter, chosen by the tile maxes from the first launch:

    1. With top-k / top-p (``FILTER``): find the cutoff. The kept set is a prefix of the tokens in the order
       (logit descending, token id ascending): the first ``k``, then the shortest prefix of those whose mass
       reaches ``p`` times the mass of the first ``k``. It is described by ``cutoff``, the logit of its last token,
       and ``tie_budget``, how many tokens equal to ``cutoff`` it holds (the lowest ids). The largest logits of
       the row are copied to a scratch row and sorted in registers; the prefix is read off the sorted values. A
       row with more than ``CAPACITY`` candidates takes the sweep-based search instead.
    2. Draw the token: Gumbel-max over the kept lanes. Without a filter, a tile is skipped when its max plus the
       largest possible noise is below the best noised value found so far.
    3. Count the rank from the tiles whose max reaches the token's logit.
    """
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, PADDED_PROGRAMS)
    valid = part < programs_per_row
    base = row * programs_per_row
    m = tl.load(m_ptr + base + part, mask=valid, other=float("-inf"))
    s = tl.load(s_ptr + base + part, mask=valid, other=0.0)
    row_max = tl.max(m)
    shift = tl.where(row_max == float("-inf"), 0.0, row_max)
    total = tl.sum(s * tl.exp(m - shift))

    row_ptr = logits_ptr + row * logits_stride
    temp = tl.load(temperature_ptr + row)
    temp_div = tl.where(temp == 0.0, 1.0, temp)
    seed = tl.load(seeds_ptr + row)
    pos = tl.load(pos_ptr + row)
    row_banned_ptr = banned_ptr + row * MAX_BANNED
    num_banned = tl.load(num_banned_ptr + row)
    row_tile_max_ptr = tile_max_ptr + row * num_tiles
    tiles = tl.arange(0, PADDED_TILES)
    tile_maxes = tl.load(row_tile_max_ptr + tiles, mask=tiles < num_tiles, other=float("-inf"))

    # ---- 1. The cutoff of top-k / top-p.
    filtered = tl.zeros((), dtype=tl.int32)
    cutoff = tl.full((), float("-inf"), tl.float32)
    tie_budget = tl.zeros((), dtype=tl.float32)
    if FILTER:
        k = tl.load(top_k_ptr + row)
        p = tl.load(top_p_ptr + row)
        k_active = (k > 0) & (k < vocab_size)
        p_active = p < 1.0
        if k_active | p_active:
            filtered = filtered + 1
            ordered = tl.sort(tile_maxes, descending=True)
            # Candidates: a set of the largest logits that is sure to hold the kept set.
            # - Top-k: each tile max is one token, so a token below the k-th largest tile max has k tokens ahead
            #   of it. The candidates are the values at or above that tile max (`floor`).
            # - Top-p only: the candidates are the values above `lo`, where the mass above `lo` reaches the target.
            floor = tl.full((), float("-inf"), tl.float32)
            lo = tl.full((), float("-inf"), tl.float32)
            if k_active:
                floor = tl.max(tl.where(tiles == k - 1, ordered, float("-inf")))
            else:
                lo = _raise_lower_bound(
                    row_ptr, row_tile_max_ptr, ordered, num_tiles, vocab_size, temp_div, row_banned_ptr,
                    num_banned, floor, p * total, row_max, shift, BLOCK, PADDED_TILES,
                )  # fmt: skip
            row_scratch_ptr = scratch_ptr + row * CAPACITY
            count = _gather_candidates(
                row_scratch_ptr, row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, row_banned_ptr,
                num_banned, floor, lo, BLOCK, CAPACITY,
            )  # fmt: skip
            if (count > 0) & (count <= CAPACITY):
                # All candidates fit. Sorted descending, slot i holds the (i + 1)-th token of the kept order.
                slot = tl.arange(0, CAPACITY)
                values = tl.load(row_scratch_ptr + slot, mask=slot < count, other=float("-inf"))
                values = tl.sort(values, descending=True)
                probs = tl.exp(values - shift)
                limit = count
                if k_active:
                    limit = tl.minimum(limit, k)
                in_top_k = slot < limit
                kept = limit
                if p_active:
                    mass_k = total
                    if k_active:
                        mass_k = tl.sum(tl.where(in_top_k, probs, 0.0))
                    reached = in_top_k & (tl.cumsum(tl.where(in_top_k, probs, 0.0), axis=0) >= p * mass_k)
                    kept = tl.minimum(tl.min(tl.where(reached, slot, CAPACITY - 1)) + 1, limit)
                cutoff = tl.max(tl.where(slot == kept - 1, values, float("-inf")))
                tie_budget = tl.sum(((values == cutoff) & (slot < kept)).to(tl.float32))
            else:
                # Too many candidates for the scratch row (a wide kept set, or k above the tile count).
                k_float = k.to(tl.float32)
                mass_k = total
                if k_active:
                    cutoff = _search_cutoff(
                        row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, row_banned_ptr, num_banned,
                        floor, lo, k_float, row_max, shift, False, BLOCK, MAX_SWEEPS,
                    )  # fmt: skip
                    count_above, mass_above, count_equal = _class_stats(
                        row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, row_banned_ptr, num_banned,
                        cutoff, shift, BLOCK,
                    )  # fmt: skip
                    tie_budget = tl.minimum(count_equal, k_float - count_above)
                    mass_k = mass_above + tie_budget * tl.exp(cutoff - shift)
                if p_active:
                    # The top-p cutoff is at or above the top-k cutoff.
                    target = p * mass_k
                    if k_active:
                        lo = _raise_lower_bound(
                            row_ptr, row_tile_max_ptr, ordered, num_tiles, vocab_size, temp_div, row_banned_ptr,
                            num_banned, cutoff, target, row_max, shift, BLOCK, PADDED_TILES,
                        )  # fmt: skip
                    cutoff = _search_cutoff(
                        row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, row_banned_ptr, num_banned,
                        cutoff, lo, target, row_max, shift, True, BLOCK, MAX_SWEEPS,
                    )  # fmt: skip
                    count_above, mass_above, count_equal = _class_stats(
                        row_ptr, row_tile_max_ptr, num_tiles, vocab_size, temp_div, row_banned_ptr, num_banned,
                        cutoff, shift, BLOCK,
                    )  # fmt: skip
                    # The fewest copies of the cutoff that bring the mass to the target; mass_above < target.
                    copies = tl.minimum(count_equal, tl.ceil((target - mass_above) / tl.exp(cutoff - shift)))
                    if k_active:
                        copies = tl.minimum(copies, k_float - count_above)
                    tie_budget = tl.maximum(copies, 1.0)

    # ---- 2. The draw.
    # Start from the first lane that holds the row max. It is the first token in the kept order, so it is always
    # kept, and its noised value is a lower bound of the winner's.
    first_tile = tl.argmax(tile_maxes, axis=0)
    x, in_row, offs = _processed_tile(row_ptr, first_tile, vocab_size, temp_div, row_banned_ptr, num_banned, BLOCK)
    best_idx = first_tile * BLOCK + tl.argmax(x, axis=0)
    best = row_max
    noise_max = tl.zeros((), dtype=tl.float32)
    if temp != 0.0:
        best = row_max - tl.log(-_log1p_neg_stable(_murmur3_uniform32(seed, pos, best_idx)))
        noise_max = noise_max + _GUMBEL_NOISE_MAX

    kept_sum = tl.zeros((), dtype=tl.float32)
    seen_ties = tl.zeros((), dtype=tl.float32)
    for tile in range(0, num_tiles):
        tile_max = tl.load(row_tile_max_ptr + tile)
        # Filtered: the tiles that hold kept lanes. Unfiltered: the tiles that can still beat `best`.
        if ((filtered != 0) & (tile_max >= cutoff)) | ((filtered == 0) & (tile_max + noise_max >= best)):
            x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, row_banned_ptr, num_banned, BLOCK)
            keep = in_row
            if FILTER:
                # Tokens equal to the cutoff are kept in token id order until the budget is used.
                tie = in_row & (x == cutoff)
                tie_order = tl.cumsum(tie.to(tl.int32), axis=0).to(tl.float32) + seen_ties
                keep_filtered = in_row & ((x > cutoff) | (tie & (tie_order <= tie_budget)))
                seen_ties += tl.sum(tie.to(tl.float32))
                kept_sum += tl.sum(tl.where(keep_filtered, tl.exp(x - shift), 0.0))
                keep = (keep_filtered & (filtered != 0)) | (in_row & (filtered == 0))
            noised = x
            if temp != 0.0:
                noised = x - tl.log(-_log1p_neg_stable(_murmur3_uniform32(seed, pos, offs)))
            noised = tl.where(keep, noised, float("-inf"))
            value, lane = tl.max(noised, axis=0, return_indices=True)
            idx = tile * BLOCK + lane
            # Tiles are not all visited, and the start lane can sit in any tile, so the tie rule is explicit.
            better = (value > best) | ((value == best) & (idx < best_idx))
            best_idx = tl.where(better, idx, best_idx)
            best = tl.where(better, value, best)

    kept_total = total
    if FILTER:
        kept_total = tl.where(filtered != 0, kept_sum, total)

    # ---- 3. The logprob and the rank of the token.
    v = tl.load(row_ptr + best_idx).to(tl.float32)
    for k_ban in range(num_banned):
        v = tl.where(best_idx == tl.load(row_banned_ptr + k_ban), float("-inf"), v)
    x_token = v / temp_div

    count_greater = tl.zeros((), dtype=tl.int32)
    count_equal_token = tl.zeros((), dtype=tl.int32)
    for tile in range(0, num_tiles):
        if tl.load(row_tile_max_ptr + tile) >= x_token:
            x, in_row, offs = _processed_tile(row_ptr, tile, vocab_size, temp_div, row_banned_ptr, num_banned, BLOCK)
            count_greater += tl.sum(((x > x_token) & in_row).to(tl.int32))
            count_equal_token += tl.sum(((x == x_token) & in_row).to(tl.int32))
    rank = count_greater + count_equal_token
    if FILTER:
        # At the cutoff only `tie_budget` of the equal tokens are in the distribution.
        at_cutoff = (filtered != 0) & (x_token == cutoff)
        rank = tl.where(at_cutoff, count_greater + tie_budget.to(tl.int32), rank)

    tl.store(token_ptr + row, best_idx.to(tl.int64))
    tl.store(logprob_ptr + row, (x_token - row_max) - tl.log(kept_total))
    tl.store(rank_ptr + row, rank.to(tl.int64))


def sample_and_score(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    banned_token_ids: torch.Tensor | None = None,
    num_banned: torch.Tensor | None = None,
    *,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
    two_pass: bool | None = None,
    programs_per_row: int | None = None,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one token per row from ``softmax(processed logits)`` and return its logprob and rank.

    The processed logits of a row are ``logits / temperature`` (unchanged at temperature 0 and 1) with ``-inf`` at
    the banned tokens and, with top-k / top-p, at the tokens outside the kept set. They are never written to memory.

    Kept set of top-k / top-p: order the tokens by (processed logit descending, token id ascending). Top-k keeps
    the first ``k``. Top-p then keeps the shortest prefix of those whose probability mass is at least ``p`` times
    the mass of the first ``k``. This is the rule of vLLM's Triton filter. The cutoff search here is a different
    algorithm, so a row whose prefix mass is within fp32 rounding of the target can keep one token more or less
    than vLLM does.

    Args:
        logits: ``[B, V]`` raw logits from the LM head, fp16, bf16 or fp32. Not modified.
        temperature: ``[B]``. A row at temperature 0 takes the argmax (greedy).
        seeds: ``[B]`` int64, the request seed of each row (vLLM's ``sampling_states.seeds``).
        positions: ``[B]`` int64, the position of the token each row samples (vLLM's ``pos``).
        banned_token_ids: ``[B, n]`` token ids to exclude, ``n <= MAX_BANNED_TOKENS``; for ``min_tokens`` these
            are the stop token ids. ``None`` bans nothing.
        num_banned: ``[B]``, how many leading entries of each ``banned_token_ids`` row apply at this step (0 once
            the request is past ``min_tokens``). ``None`` applies all of them.
        top_k: ``[B]`` int. A row with a value ``<= 0`` or ``>= V`` has no top-k. ``None`` for no top-k.
        top_p: ``[B]`` float. A row with a value ``>= 1`` has no top-p. ``None`` for no top-p.
        two_pass: ``False`` adds the noise to every lane in the first launch (``_sample_partial_kernel``).
            ``True`` reads the logits once without noise (``_stats_partial_kernel``) and finishes each row in
            ``_select_kernel``, which adds noise only in the tiles that can win. Top-k / top-p need ``True``.
            ``None``: ``True`` with top-k / top-p, else ``False``.
        programs_per_row: programs that share one row in the first launch, ``None`` for the measured default.
        block_size: logits per tile, a power of two. ``None``: 1,024 with top-k / top-p, else the measured default.

    Returns:
        ``(token_ids, logprobs, ranks)``: ``[B]`` int64, ``[B, 1]`` fp32, ``[B]`` int64.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be [batch, vocab], got shape {tuple(logits.shape)}")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"logits dtype must be one of {_SUPPORTED_DTYPES}, got {logits.dtype}")
    batch_size, vocab_size = logits.shape
    if vocab_size == 0 or vocab_size > _INT32_MAX:
        raise ValueError(f"vocab size must be in [1, 2**31), got {vocab_size}")
    per_row = [("temperature", temperature), ("seeds", seeds), ("positions", positions)]
    per_row += [(name, value) for name, value in (("top_k", top_k), ("top_p", top_p)) if value is not None]
    for name, value in per_row:
        if value.shape != (batch_size,):
            raise ValueError(f"{name} must have shape ({batch_size},), got {tuple(value.shape)}")
    use_filter = top_k is not None or top_p is not None
    if two_pass is None:
        two_pass = use_filter
    if use_filter and not two_pass:
        raise ValueError("top_k / top_p need two_pass=True")
    if block_size is None:
        block_size = _FILTER_BLOCK_SIZE if use_filter else default_block_size(batch_size, logits.dtype)
    if block_size < 1 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of two, got {block_size}")

    device = logits.device
    banned = torch.zeros((batch_size, MAX_BANNED_TOKENS), dtype=torch.int32, device=device)
    if banned_token_ids is None:
        if num_banned is not None:
            raise ValueError("num_banned needs banned_token_ids")
        banned_count = torch.zeros(batch_size, dtype=torch.int32, device=device)
    else:
        if banned_token_ids.dim() != 2 or banned_token_ids.shape[0] != batch_size:
            raise ValueError(f"banned_token_ids must be [{batch_size}, n], got {tuple(banned_token_ids.shape)}")
        width = banned_token_ids.shape[1]
        if width > MAX_BANNED_TOKENS:
            raise ValueError(f"at most {MAX_BANNED_TOKENS} banned tokens per row, got {width}")
        banned[:, :width] = banned_token_ids
        if num_banned is None:
            banned_count = torch.full((batch_size,), width, dtype=torch.int32, device=device)
        else:
            if num_banned.shape != (batch_size,):
                raise ValueError(f"num_banned must have shape ({batch_size},), got {tuple(num_banned.shape)}")
            banned_count = num_banned.to(torch.int32).clamp(0, width).contiguous()

    tokens = torch.empty(batch_size, dtype=torch.int64, device=device)
    logprobs = torch.empty(batch_size, dtype=torch.float32, device=device)
    ranks = torch.empty(batch_size, dtype=torch.int64, device=device)
    if batch_size == 0:
        return tokens, logprobs.unsqueeze(-1), ranks

    if logits.stride(1) != 1:
        logits = logits.contiguous()
    temperature = temperature.to(torch.float32).contiguous()
    seeds = seeds.to(torch.int64).contiguous()
    positions = positions.to(torch.int64).contiguous()

    num_tiles = triton.cdiv(vocab_size, block_size)
    if programs_per_row is None:
        programs_per_row = default_programs_per_row(batch_size, num_tiles)
    if programs_per_row < 1:
        raise ValueError(f"programs_per_row must be >= 1, got {programs_per_row}")
    programs_per_row = min(programs_per_row, num_tiles)
    tiles_per_program = triton.cdiv(num_tiles, programs_per_row)

    part_max = torch.empty((batch_size, programs_per_row), dtype=torch.float32, device=device)
    part_sum = torch.empty_like(part_max)
    tile_max = torch.empty((batch_size, num_tiles), dtype=torch.float32, device=device)

    if two_pass:
        # A tensor that is not given is a dummy pointer; the kernel variant without FILTER does not read it.
        k_arg = top_k.to(torch.int32).contiguous() if top_k is not None else banned_count
        if top_p is not None:
            p_arg = top_p.to(torch.float32).contiguous()
        else:
            p_arg = torch.ones(batch_size, dtype=torch.float32, device=device) if use_filter else temperature
        if use_filter and top_k is None:
            k_arg = torch.zeros(batch_size, dtype=torch.int32, device=device)
        if use_filter:
            scratch = torch.empty((batch_size, _CANDIDATE_CAPACITY), dtype=torch.float32, device=device)
        else:
            scratch = part_max
        _stats_partial_kernel[(batch_size, programs_per_row)](
            part_max,
            part_sum,
            tile_max,
            logits,
            logits.stride(0),
            temperature,
            banned,
            banned_count,
            vocab_size,
            num_tiles,
            tiles_per_program,
            programs_per_row,
            BLOCK=block_size,
            MAX_BANNED=MAX_BANNED_TOKENS,
        )
        _select_kernel[(batch_size,)](
            tokens,
            logprobs,
            ranks,
            part_max,
            part_sum,
            tile_max,
            logits,
            logits.stride(0),
            temperature,
            seeds,
            positions,
            banned,
            banned_count,
            k_arg,
            p_arg,
            scratch,
            vocab_size,
            num_tiles,
            programs_per_row,
            BLOCK=block_size,
            MAX_BANNED=MAX_BANNED_TOKENS,
            PADDED_PROGRAMS=triton.next_power_of_2(programs_per_row),
            PADDED_TILES=triton.next_power_of_2(num_tiles),
            FILTER=use_filter,
            CAPACITY=_CANDIDATE_CAPACITY,
            MAX_SWEEPS=_MAX_SEARCH_SWEEPS,
        )
        return tokens, logprobs.unsqueeze(-1), ranks

    part_best = torch.empty_like(part_max)
    part_best_idx = torch.empty((batch_size, programs_per_row), dtype=torch.int32, device=device)
    _sample_partial_kernel[(batch_size, programs_per_row)](
        part_max,
        part_sum,
        part_best,
        part_best_idx,
        tile_max,
        logits,
        logits.stride(0),
        temperature,
        seeds,
        positions,
        banned,
        banned_count,
        vocab_size,
        num_tiles,
        tiles_per_program,
        programs_per_row,
        BLOCK=block_size,
        MAX_BANNED=MAX_BANNED_TOKENS,
    )
    _sample_reduce_kernel[(batch_size,)](
        tokens,
        logprobs,
        ranks,
        part_max,
        part_sum,
        part_best,
        part_best_idx,
        tile_max,
        logits,
        logits.stride(0),
        temperature,
        banned,
        banned_count,
        vocab_size,
        num_tiles,
        programs_per_row,
        BLOCK=block_size,
        MAX_BANNED=MAX_BANNED_TOKENS,
        PADDED_PROGRAMS=triton.next_power_of_2(programs_per_row),
    )
    return tokens, logprobs.unsqueeze(-1), ranks


def processed_logits_reference(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    banned_token_ids: torch.Tensor | None = None,
    num_banned: torch.Tensor | None = None,
) -> torch.Tensor:
    """The fp32 tensor vLLM builds before sampling: ``-inf`` at the banned tokens, then ``/ temperature``."""
    processed = logits.to(torch.float32).clone()
    if banned_token_ids is not None:
        width = banned_token_ids.shape[1]
        count = torch.full((logits.shape[0],), width) if num_banned is None else num_banned.cpu()
        for row in range(logits.shape[0]):
            ids = banned_token_ids[row, : int(count[row])].long()
            processed[row, ids] = float("-inf")
    temp_div = torch.where(temperature == 0, torch.ones_like(temperature), temperature).to(torch.float32)
    return processed / temp_div.unsqueeze(-1).to(processed.device)


def gumbel_noise_reference(seeds: torch.Tensor, positions: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """``[B, V]`` fp64 Gumbel noise of every lane, from the same hash and the same fp32 uniform as the kernel.

    The uniform is built with the kernel's fp32 steps; the two logarithms are exact fp64 here, where the kernel
    uses fp32 and a series. Values agree with the kernel's to about ``1e-6``.
    """
    mask = 0xFFFFFFFF

    def rotl(value: torch.Tensor, shift: int) -> torch.Tensor:
        return ((value << shift) | (value >> (32 - shift))) & mask

    def mix(h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        key = (key * 0xCC9E2D51) & mask
        key = rotl(key, 15)
        key = (key * 0x1B873593) & mask
        h = rotl(h ^ key, 13)
        return (h * 5 + 0xE6546B64) & mask

    seeds = seeds.to(torch.int64).cpu().unsqueeze(-1)
    positions = positions.to(torch.int64).cpu().unsqueeze(-1)
    offsets = torch.arange(vocab_size, dtype=torch.int64).unsqueeze(0)
    h = torch.zeros_like(seeds)
    h = mix(h, seeds & mask)
    h = mix(h, (seeds >> 32) & mask)
    h = mix(h, positions & mask)
    h = mix(h, offsets)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & mask
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & mask
    h = h ^ (h >> 16)

    hi16 = (h >> 16).to(torch.float32)
    lo16 = (h & 0xFFFF).to(torch.float32)
    uniform = hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10
    one_minus = torch.clamp(1.0 - uniform, min=5.960464477539063e-08).double()
    log1p_neg = torch.where(uniform < 0.25, torch.log1p(-uniform.double()), torch.log(one_minus))
    return -torch.log(-log1p_neg)


def top_k_top_p_reference(
    processed: torch.Tensor, top_k: torch.Tensor | None = None, top_p: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kept-set rule of ``sample_and_score`` by a stable sort in fp64: ``(filtered, margin)``.

    ``filtered`` is ``processed`` with ``-inf`` outside the kept set. ``margin[row]`` is the distance between the
    top-p target and the nearest prefix mass, as a fraction of the top-k mass (``inf`` without top-p). A row with
    a margin near fp32 rounding (about ``1e-6``) can legitimately keep one token more or less in the kernel.
    """
    batch_size, vocab_size = processed.shape
    filtered = torch.full_like(processed, float("-inf"))
    margin = torch.full((batch_size,), float("inf"), dtype=torch.float64)
    for row in range(batch_size):
        values, order = torch.sort(processed[row].double().cpu(), descending=True, stable=True)
        k = int(top_k[row]) if top_k is not None else 0
        kept = k if 0 < k < vocab_size else vocab_size
        p = float(top_p[row]) if top_p is not None else 1.0
        if p < 1.0:
            prefix = torch.cumsum(torch.exp(values[:kept] - values[0]), dim=0)
            target = p * prefix[-1]
            kept = int(torch.searchsorted(prefix, target).item()) + 1  # the first prefix mass >= target
            kept = min(kept, prefix.numel())
            near = prefix[max(kept - 2, 0) : kept]
            margin[row] = ((near - target).abs().min() / prefix[-1]).item()
        ids = order[:kept].to(processed.device)
        filtered[row, ids] = processed[row, ids]
    return filtered, margin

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

Not supported; the caller must use the stock path: top-k, top-p, min-p, logit bias, allowed token ids, custom
logits processors, structured output, speculative decoding, fp64 noise, more than ``MAX_BANNED_TOKENS`` banned
tokens in a row.

Status: runs under Triton's CPU interpreter (``tests/backends/skyrl_train/kernels``) and compiles for ``sm_90``.
Not run on a GPU yet. Nothing in the inference path calls this module.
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


def sample_and_score(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    banned_token_ids: torch.Tensor | None = None,
    num_banned: torch.Tensor | None = None,
    *,
    programs_per_row: int | None = None,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one token per row from ``softmax(processed logits)`` and return its logprob and rank.

    The processed logits of a row are ``logits / temperature`` (unchanged at temperature 0 and 1) with ``-inf`` at
    the banned tokens. They are never written to memory.

    Args:
        logits: ``[B, V]`` raw logits from the LM head, fp16, bf16 or fp32. Not modified.
        temperature: ``[B]``. A row at temperature 0 takes the argmax (greedy).
        seeds: ``[B]`` int64, the request seed of each row (vLLM's ``sampling_states.seeds``).
        positions: ``[B]`` int64, the position of the token each row samples (vLLM's ``pos``).
        banned_token_ids: ``[B, n]`` token ids to exclude, ``n <= MAX_BANNED_TOKENS``; for ``min_tokens`` these
            are the stop token ids. ``None`` bans nothing.
        num_banned: ``[B]``, how many leading entries of each ``banned_token_ids`` row apply at this step (0 once
            the request is past ``min_tokens``). ``None`` applies all of them.
        programs_per_row: programs that share one row, ``None`` for the measured default.
        block_size: logits per tile, a power of two, ``None`` for the measured default.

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
    for name, value in (("temperature", temperature), ("seeds", seeds), ("positions", positions)):
        if value.shape != (batch_size,):
            raise ValueError(f"{name} must have shape ({batch_size},), got {tuple(value.shape)}")
    if block_size is None:
        block_size = default_block_size(batch_size, logits.dtype)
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
    part_best = torch.empty_like(part_max)
    part_best_idx = torch.empty((batch_size, programs_per_row), dtype=torch.int32, device=device)
    tile_max = torch.empty((batch_size, num_tiles), dtype=torch.float32, device=device)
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

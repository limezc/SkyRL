"""Expert parallelism (EP) for the bit-exact MoE: every rank holds ``E / ep`` experts.

The rollout engine runs all experts on one GPU and sums the ``top_k`` expert rows of a token in a fixed order.
The EP forward keeps that sum on the token's own rank (its home rank):

1. Every rank gathers the tokens of all ranks and runs the MoE kernel on its own experts only. The kernel gives
   the expert output row of every (token, k) pair that one of its experts serves. A row depends only on its token
   and its expert, so it has the same bits as in the engine.
2. Every rank sends each row to the home rank of its token.
3. The home rank sums the ``top_k`` rows of each token in the engine's order.

Every rank routes every token with the same kernel on the same rows, so all ranks know which rank holds each
(token, k) row. The ranks send rows without index metadata.

The gradient path (``AllGatherV`` and ``ReduceScatterV``) gathers the tokens and sums the partial expert outputs
on the home rank. Its sum order is free, because only the gradient comes from it.
"""

import functools
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor


def group_size(group: Optional[dist.ProcessGroup]) -> int:
    return dist.get_world_size(group) if group is not None else 1


def _labelled(fn):
    """Runs ``fn`` inside a profiler range ``bit_exact/comm/<name>``."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.profiler.record_function(f"bit_exact/comm/{fn.__name__}"):
            return fn(*args, **kwargs)

    return wrapper


@_labelled
def token_counts(num_tokens: int, group: dist.ProcessGroup, device) -> List[int]:
    """The token count of every rank in ``group``, in rank order."""
    mine = torch.tensor([num_tokens], dtype=torch.int64, device=device)
    every = [torch.empty_like(mine) for _ in range(group_size(group))]
    dist.all_gather(every, mine, group=group)
    return [int(c) for c in torch.cat(every).tolist()]


@_labelled
def all_gather_v(x: Tensor, counts: List[int], group: dist.ProcessGroup) -> Tensor:
    """The rows of every rank, rank after rank: ``[sum(counts), ...]``. Ranks can hold different row counts."""
    longest = max(counts)
    padded = x.new_zeros((longest,) + tuple(x.shape[1:]))
    padded[: x.shape[0]] = x
    parts = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(parts, padded.contiguous(), group=group)
    return torch.cat([p[:n] for p, n in zip(parts, counts)])


@_labelled
def reduce_scatter_v(y: Tensor, counts: List[int], group: dist.ProcessGroup) -> Tensor:
    """Each rank's rows of ``y`` (``[sum(counts), ...]``), summed over the ranks in rank order."""
    rank = dist.get_rank(group)
    received = y.new_empty((len(counts) * counts[rank],) + tuple(y.shape[1:]))
    dist.all_to_all_single(
        received, y.contiguous(), output_split_sizes=[counts[rank]] * len(counts), input_split_sizes=counts, group=group
    )
    return received.view(len(counts), counts[rank], *y.shape[1:]).sum(dim=0)


class AllGatherV(torch.autograd.Function):
    """``all_gather_v`` whose backward sums the gradient of each rank's rows on that rank."""

    @staticmethod
    def forward(ctx, x: Tensor, counts: List[int], group: dist.ProcessGroup) -> Tensor:
        ctx.counts, ctx.group = counts, group
        return all_gather_v(x, counts, group)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return reduce_scatter_v(grad, ctx.counts, ctx.group), None, None


class ReduceScatterV(torch.autograd.Function):
    """``reduce_scatter_v`` whose backward gives every rank the gradient of all rows."""

    @staticmethod
    def forward(ctx, y: Tensor, counts: List[int], group: dist.ProcessGroup) -> Tensor:
        ctx.counts, ctx.group = counts, group
        return reduce_scatter_v(y, counts, group)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return all_gather_v(grad, ctx.counts, ctx.group), None, None


class GradientOnlyReduceScatterV(torch.autograd.Function):
    """``ReduceScatterV`` for a caller that uses only the gradient, cast to ``dtype``.

    The forward sends nothing and returns zeros of the output shape in ``dtype``. The backward gathers the
    gradient in ``dtype`` and casts it to the dtype of ``y``. That gives the same gradient as
    ``ReduceScatterV.apply(y, ...).to(dtype)``, whose backward casts first and gathers in the wider dtype.
    """

    @staticmethod
    def forward(ctx, y: Tensor, counts: List[int], group: dist.ProcessGroup, dtype: torch.dtype) -> Tensor:
        ctx.counts, ctx.group, ctx.y_dtype = counts, group, y.dtype
        return y.new_zeros((counts[dist.get_rank(group)],) + tuple(y.shape[1:]), dtype=dtype)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return all_gather_v(grad, ctx.counts, ctx.group).to(ctx.y_dtype), None, None, None


@functools.lru_cache(maxsize=8)
def _token_ranks(counts: Tuple[int, ...], device: torch.device) -> Tensor:
    """The rank of every gathered token, ``[sum(counts)]``. The MoE layers of one micro-batch share it, so the
    host-to-device copy of ``counts`` runs once."""
    return torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts)).to(device)


@_labelled
def split_sizes(
    experts: Tensor, counts: List[int], experts_per_rank: int, group: dist.ProcessGroup
) -> Tuple[List[int], List[int]]:
    """The ``send_rows_home`` split sizes of this rank, with one device-to-host copy.

    Returns ``(send, recv)``. ``send[r]``: the (token, k) pairs of rank ``r``'s tokens that this rank's experts
    serve. ``recv[r]``: the (token, k) pairs of this rank's tokens that rank ``r``'s experts serve. Arguments
    as in ``send_rows_home``.
    """
    rank, size = dist.get_rank(group), group_size(group)
    owner = (experts.long() // experts_per_rank).view(len(experts), -1)
    token_rank = _token_ranks(tuple(counts), experts.device)
    send = torch.bincount(token_rank, weights=(owner == rank).sum(dim=1).double(), minlength=size)
    start = sum(counts[:rank])
    recv = torch.bincount(owner[start : start + counts[rank]].flatten(), minlength=size)
    both = torch.cat([send.long(), recv]).tolist()
    return both[:size], both[size:]


@_labelled
def send_rows_home(
    rows: Tensor,
    experts: Tensor,
    counts: List[int],
    experts_per_rank: int,
    group: dist.ProcessGroup,
    splits: Optional[Tuple[List[int], List[int]]] = None,
) -> Tensor:
    """The expert output rows of this rank's tokens, in (token, k) order: ``[counts[rank] * top_k, C]``.

    Args:
        rows: This rank's rows for the (token, k) pairs of all ranks that its experts serve, in (token, k) order
            over the gathered tokens.
        experts: ``[sum(counts), top_k]`` global expert ids of the gathered tokens. All ranks hold the same ids.
        counts: Token count of every rank.
        experts_per_rank: Experts on one rank; rank ``r`` holds experts ``[r * experts_per_rank, ...)``.
        splits: ``split_sizes(experts, counts, experts_per_rank, group)``, when the caller already has it.
    """
    rank = dist.get_rank(group)
    owner = (experts.long() // experts_per_rank).view(len(experts), -1)
    start = sum(counts[:rank])
    own = owner[start : start + counts[rank]].flatten()
    send_splits, recv_splits = splits if splits is not None else split_sizes(experts, counts, experts_per_rank, group)
    received = rows.new_empty((own.numel(), rows.shape[-1]))
    dist.all_to_all_single(
        received, rows.contiguous(), output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group
    )
    # ``received`` holds the rows of source rank 0 first, each source in (token, k) order. A stable sort of the
    # owners lists the (token, k) slots in the same order.
    out = torch.empty_like(received)
    out[torch.argsort(own, stable=True)] = received
    return out

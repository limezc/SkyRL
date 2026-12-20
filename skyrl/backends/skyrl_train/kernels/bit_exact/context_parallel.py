"""Context parallelism (CP) for the bit-exact ops: every CP rank holds ``1 / cp`` of the rows of each sequence.

The rollout engine runs each sequence whole on one GPU. Row-wise ops (projections, norms, the MoE) give the same
bits for a row on any rank. Ops that mix rows of a sequence (the short conv, the delta rule, attention) need the
whole sequence. The CP path follows the head split of Ulysses-style attention:

1. Every rank runs the input projections on its own rows.
2. ``heads_to_sequence`` (all-to-all) gives every rank all rows of the sequences for ``H / cp`` of the heads.
3. The sequence-mixing kernels run per head on whole sequences, so each head has the engine's bits.
4. ``sequence_to_heads`` (all-to-all) gives every rank all heads of its own rows back.

``layout`` is any object with the attributes of megatron's ``CPLayout``: ``group``, ``size``, ``rank``,
``all_positions`` (the global position of each row of a rank-major gather) and ``inverse`` (the rank-major row of
each global position). All ranks hold the same number of rows.
"""

import functools

import torch
import torch.distributed as dist
from torch import Tensor


def _labelled(fn):
    """Runs ``fn`` inside a profiler range ``bit_exact/comm/<name>``."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.profiler.record_function(f"bit_exact/comm/{fn.__name__}"):
            return fn(*args, **kwargs)

    return wrapper


@_labelled
def _all_to_all(chunks: Tensor, group) -> Tensor:
    """``out[s]`` = chunk ``rank`` of source rank ``s``, for ``chunks`` of shape ``[size, ...]``."""
    # ``empty_like`` keeps the strides of its input: make ``chunks`` contiguous first, so ``out`` is too.
    chunks = chunks.contiguous()
    out = torch.empty_like(chunks)
    dist.all_to_all_single(out, chunks, group=group)
    return out


class _AllToAll(torch.autograd.Function):
    """The block transpose of ``_all_to_all`` is its own adjoint: the backward runs the same exchange."""

    @staticmethod
    def forward(ctx, chunks: Tensor, group) -> Tensor:
        ctx.group = group
        return _all_to_all(chunks, group)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return _all_to_all(grad, ctx.group), None


def heads_to_sequence(x: Tensor, layout) -> Tensor:
    """``[T_local, H, ...]`` (this rank's rows, all heads) to ``[T, H / cp, ...]`` (all rows in global order,
    head group ``rank``). Differentiable."""
    t_local, heads = x.shape[0], x.shape[1]
    if heads % layout.size:
        raise ValueError(f"{heads} heads do not split over CP = {layout.size}")
    tail = tuple(x.shape[2:])
    chunks = x.reshape(t_local, layout.size, heads // layout.size, *tail).transpose(0, 1)
    received = _AllToAll.apply(chunks, layout.group)  # [source rank, T_local, H / cp, ...]
    rank_major = received.reshape(layout.size * t_local, heads // layout.size, *tail)
    return rank_major.index_select(0, layout.inverse)


def sequence_to_heads(y: Tensor, layout) -> Tensor:
    """Inverse of ``heads_to_sequence``: ``[T, H / cp, ...]`` to ``[T_local, H, ...]``. Differentiable."""
    t, local_heads = y.shape[0], y.shape[1]
    tail = tuple(y.shape[2:])
    t_local = t // layout.size
    rank_major = y.index_select(0, layout.all_positions).reshape(layout.size, t_local, local_heads, *tail)
    received = _AllToAll.apply(rank_major, layout.group)  # [head group, T_local, H / cp, ...]
    return received.transpose(0, 1).reshape(t_local, layout.size * local_heads, *tail)


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, group, size: int) -> Tensor:
        ctx.group, ctx.size = group, size
        out = x.new_empty((size * x.shape[0],) + tuple(x.shape[1:]))
        dist.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out.view(size, *x.shape)

    @staticmethod
    def backward(ctx, grad: Tensor):
        # Rank ``s`` gets the sum over ranks of their gradient for its rows, added in rank order.
        return _all_to_all(grad, ctx.group).sum(dim=0), None, None


class _ReduceRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y: Tensor, group, size: int) -> Tensor:
        ctx.group, ctx.size = group, size
        return _all_to_all(y, group).sum(dim=0)

    @staticmethod
    def backward(ctx, grad: Tensor):
        out = grad.new_empty((ctx.size * grad.shape[0],) + tuple(grad.shape[1:]))
        dist.all_gather_into_tensor(out, grad.contiguous(), group=ctx.group)
        return out.view(ctx.size, *grad.shape), None, None


@_labelled
def gather_sequence(x: Tensor, layout) -> Tensor:
    """``[T_local, ...]`` to all rows in global order, ``[T, ...]``. The backward sums each row's gradient on the
    rank that holds the row."""
    gathered = _GatherRows.apply(x, layout.group, layout.size)
    return gathered.reshape(-1, *x.shape[1:]).index_select(0, layout.inverse)


@_labelled
def reduce_sequence(y: Tensor, layout) -> Tensor:
    """``[T, ...]`` in global order to this rank's rows, ``[T_local, ...]``, summed over the ranks."""
    t_local = y.shape[0] // layout.size
    rank_major = y.index_select(0, layout.all_positions).reshape(layout.size, t_local, *y.shape[1:])
    return _ReduceRows.apply(rank_major, layout.group, layout.size)


def head_range(num_heads: int, layout) -> slice:
    """The heads of this rank's group after ``heads_to_sequence``."""
    per_rank = num_heads // layout.size
    return slice(layout.rank * per_rank, (layout.rank + 1) * per_rank)

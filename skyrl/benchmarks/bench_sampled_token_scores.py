"""
Benchmark: sampled-token logprob + rank on processed logits ``[B, V]``.

SkyRL rollouts request ``logprobs=0`` with ``processed_logprobs``, so every decode step scores one sampled token per
row. Arms, all on identical tensors:

  vllm        : the pinned vLLM path, ``compute_topk_scores(logits, 0, token_ids)``. Two Triton launches, three
                reads of each row (max, exp-sum, rank), one program per row.
  torch       : plain PyTorch in fp32 (``logsumexp`` + ``gather`` + ``(x >= x_j).sum``). Several launches and
                full-size temporaries. Shown for scale only.
  fused default: ``sampled_token_scores`` with its default layout for the batch size and dtype.
  fused p=1   : ``sampled_token_scores`` with one program per row. One launch, one read.
  fused p=P   : ``sampled_token_scores`` with each row split over ``P`` programs plus a reduction launch.

Two times per arm, both after warmup (which also covers Triton compilation):

  gpu us   : GPU time of one call, the summed durations of its kernels and device memory operations as
             ``torch.profiler`` records them. In the engine the sampler is queued behind the forward pass, so this is
             the part that adds to the decode step. ``vs vllm`` is computed from this column.
  event us : CUDA-event time around one Python call, median and p95. It includes the host side of each launch and
             the output and workspace allocations. Below about 256 rows it is mostly that host cost.

``temp`` is the peak extra GPU memory during one call. ``err`` columns compare against an fp64 reference; ``rank!=``
counts rows whose rank differs from it.

Usage (one GPU):
    uv run --isolated --extra fsdp python skyrl/benchmarks/bench_sampled_token_scores.py
    uv run --isolated --extra fsdp python skyrl/benchmarks/bench_sampled_token_scores.py \\
        --batch-sizes 512 1024 --dtype bfloat16 --keep 0.001 --block-sizes 1024 2048 4096 --json /tmp/scores.json

The vllm arm is skipped when vLLM is not installed.
"""

from __future__ import annotations

import argparse
import json
import statistics
from typing import Callable

import torch

from skyrl.backends.skyrl_train.kernels.sampled_token_scores import (
    sampled_token_scores,
    sampled_token_scores_reference,
)

VOCAB = 151_936  # Qwen3
BATCH_SIZES = [1, 4, 16, 64, 256, 512, 1024]
PROGRAMS_PER_ROW = [1, 2, 4, 8, 16, 32]
BLOCK_SIZES = [1024]
WARMUP_REPS = 20
BENCH_REPS = 200
PROFILE_REPS = 50

Scores = tuple[torch.Tensor, torch.Tensor]


def _torch_fp32(logits: torch.Tensor, token_ids: torch.Tensor) -> Scores:
    return sampled_token_scores_reference(logits, token_ids, dtype=torch.float32)


def _vllm_arm() -> Callable[[torch.Tensor, torch.Tensor], Scores] | None:
    try:
        from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
    except ImportError:
        return None

    def run(logits: torch.Tensor, token_ids: torch.Tensor) -> Scores:
        out = compute_topk_scores(logits, 0, token_ids)
        return out.logprobs, out.selected_token_ranks

    return run


def make_inputs(
    batch: int, vocab: int, dtype: torch.dtype, keep: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random logits (``keep < 1`` masks the rest to -inf, as top-k / top-p does) and one sampled token per row."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(batch, vocab, device="cuda", generator=g) * 4
    if keep < 1.0:
        logits = logits.masked_fill(torch.rand(batch, vocab, device="cuda", generator=g) >= keep, float("-inf"))
        logits[:, 0] = 1.0  # every row keeps at least one token
    logits = logits.to(dtype)
    token_ids = torch.multinomial(torch.softmax(logits.float(), dim=-1), 1, generator=g).squeeze(-1)
    return logits, token_ids


def time_arm(fn: Callable[[], Scores], warmup: int, reps: int) -> dict:
    """Median / p95 microseconds of one call and the peak extra bytes it allocates."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    temp_bytes = torch.cuda.max_memory_allocated() - base
    del out

    times_us = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        times_us.append(start.elapsed_time(end) * 1e3)
        del out
    times_us.sort()
    return {
        "median_us": statistics.median(times_us),
        "p95_us": times_us[min(len(times_us) - 1, int(0.95 * len(times_us)))],
        "temp_bytes": temp_bytes,
    }


def gpu_time_us(fn: Callable[[], Scores], reps: int) -> float:
    """Mean GPU time of one call: every device-side activity ``torch.profiler`` records, summed over ``reps`` calls."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    total_us = 0.0
    for event in prof.events():
        if event.device_type == DeviceType.CUDA:
            total_us += event.time_range.elapsed_us()
    return total_us / reps


def accuracy(out: Scores, ref: Scores) -> dict:
    logprobs, ranks = out
    ref_logprobs, ref_ranks = ref
    finite = torch.isfinite(ref_logprobs)
    err = (logprobs.double() - ref_logprobs)[finite].abs()
    return {
        "max_abs_err": err.max().item() if err.numel() else 0.0,
        "p99_abs_err": torch.quantile(err, 0.99).item() if err.numel() else 0.0,
        "rank_mismatches": int((ranks != ref_ranks).sum().item()),
    }


def bench_batch(batch: int, dtype: torch.dtype, vllm, args: argparse.Namespace) -> list[dict]:
    """Time and check every arm at one batch size; print its table and return its rows."""
    logits, token_ids = make_inputs(batch, args.vocab, dtype, args.keep, seed=batch)
    ref = sampled_token_scores_reference(logits, token_ids)

    arms: list[tuple[str, int, Callable[[], Scores]]] = []  # (name, launches, call)
    if vllm is not None:
        arms.append(("vllm", 2, lambda: vllm(logits, token_ids)))
    arms.append(("torch", -1, lambda: _torch_fp32(logits, token_ids)))
    arms.append(("fused default", 2, lambda: sampled_token_scores(logits, token_ids)))
    for block in args.block_sizes:
        for programs in args.programs_per_row:
            if programs > -(-args.vocab // block):
                continue

            def call(p=programs, b=block) -> Scores:
                return sampled_token_scores(logits, token_ids, programs_per_row=p, block_size=b)

            arms.append((f"fused p={programs} blk={block}", 1 if programs == 1 else 2, call))

    print(f"\nB={batch}")
    print(f"  {'arm':<24}{'gpu us':>9}{'vs vllm':>9}{'event us':>10}{'p95 us':>9}{'launches':>10}{'temp':>12}"
          f"{'max err':>10}{'p99 err':>10}{'rank!=':>8}")  # fmt: skip
    rows = []
    baseline_us = None
    for name, launches, call in arms:
        row = {"batch": batch, "arm": name, "launches": launches, **time_arm(call, args.warmup, args.reps)}
        row["gpu_us"] = gpu_time_us(call, args.profile_reps)
        row.update(accuracy(call(), ref))
        if name == "vllm":
            baseline_us = row["gpu_us"]
        speedup = f"{baseline_us / row['gpu_us']:.2f}x" if baseline_us and row["gpu_us"] else "-"
        print(f"  {name:<24}{row['gpu_us']:>9.1f}{speedup:>9}{row['median_us']:>10.1f}{row['p95_us']:>9.1f}"
              f"{launches if launches > 0 else 'many':>10}{row['temp_bytes']:>12,}"
              f"{row['max_abs_err']:>10.1e}{row['p99_abs_err']:>10.1e}{row['rank_mismatches']:>8}")  # fmt: skip
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=BATCH_SIZES)
    parser.add_argument("--vocab", type=int, default=VOCAB)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--keep", type=float, default=1.0, help="fraction of logits left finite (1.0 = no filtering)")
    parser.add_argument("--programs-per-row", type=int, nargs="+", default=PROGRAMS_PER_ROW)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=BLOCK_SIZES)
    parser.add_argument("--warmup", type=int, default=WARMUP_REPS)
    parser.add_argument("--reps", type=int, default=BENCH_REPS)
    parser.add_argument("--profile-reps", type=int, default=PROFILE_REPS, help="calls per arm under torch.profiler")
    parser.add_argument("--json", type=str, default=None, help="write all rows to this file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("bench_sampled_token_scores.py needs a CUDA GPU")
    dtype = getattr(torch, args.dtype)
    vllm = _vllm_arm()
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__} vocab={args.vocab} dtype={args.dtype} "
          f"keep={args.keep} reps={args.reps} vllm={'yes' if vllm else 'not installed, arm skipped'}")  # fmt: skip

    rows = []
    for batch in args.batch_sizes:
        rows.extend(bench_batch(batch, dtype, vllm, args))
        torch.cuda.empty_cache()

    if args.json:
        meta = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, **vars(args)}
        with open(args.json, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()

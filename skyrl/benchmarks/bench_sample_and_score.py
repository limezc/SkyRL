"""
Benchmark: the sampling tail of a decode step on raw logits ``[B, V]``, for ``logprobs=0`` / ``processed_logprobs``
/ ``min_tokens=1``, with or without top-k / top-p.

Arms, all on identical tensors, all returning (token, logprob, rank):

  vllm tail      : what vLLM 0.33 runs: an fp32 copy of the logits, ``-inf`` at the stop tokens, the in-place
                   temperature kernel, ``apply_top_k_top_p`` when a filter is set, ``gumbel_sample`` and
                   ``compute_topk_scores``.
  vllm + scores  : the same, with ``compute_topk_scores`` replaced by ``sampled_token_scores`` (stage 1).
  fused default  : ``sample_and_score`` with its default layout. One-pass without a filter, two-pass with one.
  fused 2-pass   : ``sample_and_score(two_pass=True)``: the noise only in the tiles that can win. Listed only
                   without a filter (with a filter every fused arm is two-pass).
  fused ... p=P blk=T: ``P`` programs per row in the first launch and tiles of ``T`` logits.

The stop-token write in the vllm arms is one PyTorch indexed write, not vLLM's ``_bias_kernel``; both write a few
values per row, so the cost is close. ``same tok`` counts rows where the arm's token equals the vllm tail's. With
top-p only and more than 64 rows, vLLM 0.33.0 leaves some fully peaked rows unmasked; such rows can differ.

Columns and the two timing phases are as in ``bench_sampled_token_scores.py``: ``gpu us`` is the GPU time of one
call from ``torch.profiler``; ``event us`` is the CUDA-event time around one Python call. All event timing runs
before the first profiler pass.

Usage (one GPU):
    uv run --isolated --extra fsdp python skyrl/benchmarks/bench_sample_and_score.py
    uv run --isolated --extra fsdp python skyrl/benchmarks/bench_sample_and_score.py \\
        --temperature 0.6 --top-p 0.95 --top-k 20 --logits /path/to/captured_logits.pt --json /tmp/sample.json

``--logits`` takes a ``.pt`` file holding a ``[N, V]`` tensor (or a dict with key ``logits``) of captured rollout
logits. Rows are repeated to fill each batch size. Random logits are flatter than a model's: the rank pass, the
noise skipping and the cutoff search all read more tiles on them than they do in a rollout.
"""

from __future__ import annotations

import argparse
import json
from typing import Callable

import torch

from skyrl.backends.skyrl_train.kernels.sample_and_score import sample_and_score
from skyrl.backends.skyrl_train.kernels.sampled_token_scores import sampled_token_scores
from skyrl.benchmarks.bench_sampled_token_scores import gpu_time_us, time_arm

VOCAB = 151_936  # Qwen3
STOP_TOKENS = (151_643, 151_645)
BATCH_SIZES = [1, 4, 16, 64, 256, 512, 1024]
PROGRAMS_PER_ROW = [1, 8, 16, 32]
BLOCK_SIZES = [1024, 4096]

Result = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def make_inputs(batch: int, dtype: torch.dtype, args: argparse.Namespace, captured: torch.Tensor | None) -> dict:
    g = torch.Generator(device="cuda").manual_seed(batch)
    if captured is None:
        logits = (torch.randn(batch, args.vocab, device="cuda", generator=g) * 4).to(dtype)
    else:
        rows = torch.arange(batch, device="cuda") % captured.shape[0]
        logits = captured[rows].to(dtype).contiguous()
    stop = [t for t in STOP_TOKENS if t < logits.shape[1]]
    return {
        "logits": logits,
        "temperature": torch.full((batch,), args.temperature, device="cuda"),
        "seeds": torch.randint(-(2**62), 2**62, (batch,), device="cuda", generator=g),
        "positions": torch.randint(0, 250_000, (batch,), device="cuda", generator=g),
        "banned": torch.tensor([stop] * batch, dtype=torch.int32, device="cuda"),
        "top_k": torch.full((batch,), args.top_k, dtype=torch.int32, device="cuda") if args.top_k else None,
        "top_p": torch.full((batch,), args.top_p, device="cuda") if args.top_p < 1.0 else None,
        "idx_mapping": torch.arange(batch, dtype=torch.int32, device="cuda"),
    }


def _vllm_tail(inp: dict, fused_scores: bool) -> Result:
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature, gumbel_sample
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

    processed = torch.empty_like(inp["logits"], dtype=torch.float32).copy_(inp["logits"])
    if inp["banned"].shape[1]:
        processed.scatter_(1, inp["banned"].long(), float("-inf"))
    apply_temperature(processed, inp["idx_mapping"], inp["temperature"])
    if inp["top_k"] is not None or inp["top_p"] is not None:
        processed = apply_top_k_top_p(processed, inp["top_k"], inp["top_p"])
    tokens = gumbel_sample(
        processed,
        inp["idx_mapping"],
        inp["temperature"],
        inp["seeds"],
        inp["positions"],
        apply_temperature=False,
        is_drafting=False,
    )
    if fused_scores:
        logprobs, ranks = sampled_token_scores(processed, tokens)
    else:
        scores = compute_topk_scores(processed, 0, tokens)
        logprobs, ranks = scores.logprobs, scores.selected_token_ranks
    return tokens, logprobs, ranks


def build_arms(inp: dict, has_vllm: bool, args: argparse.Namespace) -> list[tuple[str, Callable[[], Result]]]:
    def fused(**layout) -> Result:
        banned = inp["banned"] if inp["banned"].shape[1] else None
        return sample_and_score(
            inp["logits"], inp["temperature"], inp["seeds"], inp["positions"], banned,
            top_k=inp["top_k"], top_p=inp["top_p"], **layout,
        )  # fmt: skip

    arms: list[tuple[str, Callable[[], Result]]] = []
    if has_vllm:
        arms.append(("vllm tail", lambda: _vllm_tail(inp, fused_scores=False)))
        arms.append(("vllm + scores", lambda: _vllm_tail(inp, fused_scores=True)))
    arms.append(("fused default", fused))
    filtered = inp["top_k"] is not None or inp["top_p"] is not None
    modes = [("", {})] if filtered else [("", {}), ("2-pass ", {"two_pass": True})]
    if not filtered:
        arms.append(("fused 2-pass", lambda: fused(two_pass=True)))
    vocab = inp["logits"].shape[1]
    for label, mode in modes:
        for block in args.block_sizes:
            for programs in args.programs_per_row:
                if programs > -(-vocab // block):
                    continue

                def call(p=programs, b=block, mode=mode) -> Result:
                    return fused(programs_per_row=p, block_size=b, **mode)

                arms.append((f"fused {label}p={programs} blk={block}", call))
    return arms


def event_phase(batch: int, dtype: torch.dtype, has_vllm: bool, args, captured) -> list[dict]:
    inp = make_inputs(batch, dtype, args, captured)
    arms = build_arms(inp, has_vllm, args)
    reference = arms[0][1]()  # the vllm tail when vLLM is installed, else the default fused layout
    rows = []
    for name, call in arms:
        row = {"batch": batch, "arm": name, **time_arm(call, args.warmup, args.reps)}
        tokens, logprobs, ranks = call()
        same = tokens == reference[0]
        row["same_tokens"] = int(same.sum().item())
        row["rank_mismatches"] = int((ranks != reference[2])[same].sum().item())
        diff = (logprobs - reference[1])[same].abs()
        diff = diff[torch.isfinite(diff)]
        row["max_logprob_diff"] = diff.max().item() if diff.numel() else 0.0
        row["median_rank"] = ranks.float().median().item()
        rows.append(row)
    return rows


def gpu_phase(batch: int, rows: list[dict], dtype: torch.dtype, has_vllm: bool, args, captured) -> None:
    inp = make_inputs(batch, dtype, args, captured)
    for row, (name, call) in zip(rows, build_arms(inp, has_vllm, args), strict=True):
        assert row["arm"] == name
        row["gpu_us"] = gpu_time_us(call, args.profile_reps)


def print_table(batch: int, rows: list[dict]) -> None:
    print(f"\nB={batch}  (median rank of the sampled token: {rows[0]['median_rank']:.0f})")
    print(f"  {'arm':<28}{'gpu us':>9}{'vs vllm':>9}{'event us':>10}{'p95 us':>9}{'temp':>14}"
          f"{'same tok':>10}{'rank!=':>8}{'lp diff':>10}")  # fmt: skip
    baseline_us = next((row["gpu_us"] for row in rows if row["arm"] == "vllm tail"), None)
    for row in rows:
        speedup = f"{baseline_us / row['gpu_us']:.2f}x" if baseline_us and row["gpu_us"] else "-"
        print(f"  {row['arm']:<28}{row['gpu_us']:>9.1f}{speedup:>9}{row['median_us']:>10.1f}{row['p95_us']:>9.1f}"
              f"{row['temp_bytes']:>14,}{row['same_tokens']:>7}/{batch:<2}{row['rank_mismatches']:>8}"
              f"{row['max_logprob_diff']:>10.1e}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=BATCH_SIZES)
    parser.add_argument("--vocab", type=int, default=VOCAB)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0, help="1.0 = no top-p")
    parser.add_argument("--top-k", type=int, default=0, help="0 = no top-k")
    parser.add_argument("--logits", type=str, default=None, help=".pt file with captured [N, V] logits")
    parser.add_argument("--programs-per-row", type=int, nargs="+", default=PROGRAMS_PER_ROW)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=BLOCK_SIZES)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--profile-reps", type=int, default=50)
    parser.add_argument("--json", type=str, default=None, help="write all rows to this file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("bench_sample_and_score.py needs a CUDA GPU")
    dtype = getattr(torch, args.dtype)
    captured = None
    if args.logits:
        loaded = torch.load(args.logits, map_location="cuda")
        captured = loaded["logits"] if isinstance(loaded, dict) else loaded
    try:
        import vllm.v1.worker.gpu.sample.gumbel  # noqa: F401

        has_vllm = True
    except ImportError:
        has_vllm = False
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__} dtype={args.dtype} "
          f"temperature={args.temperature} top_p={args.top_p} top_k={args.top_k} logits={'captured ' + args.logits if args.logits else 'random'} "
          f"vllm={'yes' if has_vllm else 'not installed, arms skipped'}")  # fmt: skip

    by_batch = {}
    for batch in args.batch_sizes:
        by_batch[batch] = event_phase(batch, dtype, has_vllm, args, captured)
        torch.cuda.empty_cache()
    rows = []
    for batch, batch_rows in by_batch.items():
        gpu_phase(batch, batch_rows, dtype, has_vllm, args, captured)
        torch.cuda.empty_cache()
        print_table(batch, batch_rows)
        rows.extend(batch_rows)

    if args.json:
        meta = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, **vars(args)}
        with open(args.json, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()

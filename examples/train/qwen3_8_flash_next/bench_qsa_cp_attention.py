"""Benchmark Qwen4Exp QSA sparse attention under context parallelism, one CP rank at a time.

Times ``qsa_sparse_attention``'s CP path (local queries against the CP-gathered keys) forward and
forward + backward for every CP rank's share of one packed sequence, on a single GPU: the keys
are handed over already gathered, so no process group is needed and the timings exclude the K/V
all-gather. A CP step is bounded by its slowest rank, so the summary reports the max over ranks.

Backends: ``flex`` (FlexAttention, any CUDA GPU) and ``cudnn`` (split-K cuDNN QSA: Blackwell,
cudnn-frontend >= 1.32, and only for 24Q/2KV, 12Q/1KV, 16Q/2KV or 8Q/1KV heads at head dim 256;
the Qwen4 shapes need cudnn-frontend >= 1.35). ``--cp 1`` times
the non-CP path of the same backend.

The QSA selection is synthetic but deterministic (``--seed``): every query keeps its causally
visible complete 4-token blocks when there are at most ``budget / 4`` of them, else a uniformly
random ``budget / 4`` of them (the indexer's top-k shape, not its locality; FlexAttention skips a
128x128 tile only when no query in it selects any key in it, so scattered selections are its
worst case). Runs on different GPUs with the same arguments time the same workload.

    # Qwen3.8-Flash-Next and Qwen4-35B-A3B heads (both cuDNN-eligible on Blackwell):
    uv run --isolated --extra megatron python examples/train/qwen3_8_flash_next/bench_qsa_cp_attention.py \
        --heads 24,2 --heads 16,2 --configs 32768:1 32768:2 131072:4 --backend flex [--backend cudnn]
"""

import argparse
import json

import torch

from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp import modules as M
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
    CPLayout,
    cp_global_positions,
)

R = 4  # QSA compress ratio (tokens per block)


def make_selection(positions: torch.Tensor, nb: int, topk: int, seed: int) -> torch.Tensor:
    """[n, nb] block mask for queries at sequence ``positions``: all visible complete blocks, or a
    random ``topk`` of them. Seeded per query position, so every CP split of a sequence sees the
    same selection."""
    n, dev = positions.shape[0], positions.device
    out = torch.empty(n, nb, dtype=torch.bool, device=dev)
    blocks = torch.arange(nb, device=dev)
    g = torch.Generator(device=dev)
    chunk = 1024
    for c0 in range(0, n, chunk):
        pos = positions[c0 : c0 + chunk]
        visible = (pos + 1) // R
        complete = blocks[None] < visible[:, None]
        # Scores from a hash of (query position, block): position-keyed, so CP-split independent.
        g.manual_seed(seed)
        noise = torch.rand(nb, device=dev, generator=g)
        scores = torch.frac(noise[None] * 9973.0 + (pos[:, None].float() * 0.6180339887))
        scores = scores.masked_fill(~complete, -1.0)
        top = scores.topk(min(topk, nb), dim=-1).indices
        sel = torch.zeros_like(complete).scatter_(-1, top, True) & complete
        out[c0 : c0 + chunk] = torch.where((visible > topk)[:, None], sel, complete)
    return out


def time_fn(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bench_rank(q_heads, kv_heads, seq_len, cp, rank, backend, args):
    dev, d = "cuda", 256
    scale = d**-0.5
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    q_all = torch.randn(seq_len, q_heads, d, device=dev, dtype=torch.bfloat16, generator=gen)
    k_all = torch.randn(seq_len, kv_heads, d, device=dev, dtype=torch.bfloat16, generator=gen)
    v_all = torch.randn(seq_len, kv_heads, d, device=dev, dtype=torch.bfloat16, generator=gen)
    cu = torch.tensor([0, seq_len], device=dev)
    nb, topk = seq_len // R, args.budget // R
    M._QSA_CUDNN = backend == "cudnn"
    M._cudnn_qsa_ops = None
    if backend == "cudnn" and not M._cudnn_qsa_usable(q_all, k_all, v_all, R):
        return None
    if cp == 1:
        positions = torch.arange(seq_len, device=dev)
        sel = M.QSASelection([M.QSASequenceSelection(0, seq_len, make_selection(positions, nb, topk, args.seed))], R)
        q = q_all
    else:
        all_pos = torch.cat([cp_global_positions(cu, r, cp) for r in range(cp)])
        inverse = torch.empty_like(all_pos)
        inverse[all_pos] = torch.arange(seq_len, device=dev)
        n = seq_len // cp
        positions = all_pos[rank * n : (rank + 1) * n]
        layout = CPLayout(None, cp, rank, cu, positions, all_pos, inverse)
        sel = M.QSASelection(
            [M.QSASequenceSelection(0, n, make_selection(positions, nb, topk, args.seed))], R, cp_layout=layout
        )
        q = q_all[positions].contiguous()
    q.requires_grad_(True)
    k_all.requires_grad_(True)
    v_all.requires_grad_(True)

    if cp == 1:

        def fwd():
            return M.qsa_sparse_attention(q, k_all, v_all, sel, scale)

    elif backend == "cudnn":

        def fwd():
            return M._CudnnQSAContextParallel.apply(q, k_all, v_all, scale, sel)

    else:

        def fwd():
            return M._flex_cp_qsa_attention(q, k_all, v_all, sel, scale)

    grad = torch.randn(q.shape[0], q_heads * d, device=dev, dtype=torch.bfloat16, generator=gen)

    def fwd_bwd():
        out = fwd().reshape(q.shape[0], -1)
        torch.autograd.grad(out, (q, k_all, v_all), grad)

    with torch.no_grad():
        t_fwd = time_fn(fwd, args.warmup, args.iters)
    t_fb = time_fn(fwd_bwd, args.warmup, args.iters)
    torch.cuda.reset_peak_memory_stats()
    fwd_bwd()
    peak = torch.cuda.max_memory_allocated() / 2**30
    return t_fwd, t_fb, peak


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heads", action="append", default=None, help="Q,KV heads per rank, e.g. 24,2 (repeatable)")
    p.add_argument("--configs", nargs="+", default=["32768:1", "32768:2", "131072:4"], help="seq_len:cp")
    p.add_argument("--backend", action="append", default=None, choices=["flex", "cudnn"])
    p.add_argument("--budget", type=int, default=2048, help="indexer budget in tokens")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None, help="also write the results here")
    args = p.parse_args()
    heads = [tuple(int(x) for x in h.split(",")) for h in (args.heads or ["24,2", "16,2"])]
    backends = args.backend or ["flex"]
    print(f"device: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    rows = []
    for qh, kh in heads:
        for cfg in args.configs:
            seq_len, cp = (int(x) for x in cfg.split(":"))
            assert seq_len % (2 * cp * R) == 0, f"seq_len must be a multiple of 2 * cp * {R}"
            for backend in backends:
                per_rank = []
                for rank in range(cp):
                    res = bench_rank(qh, kh, seq_len, cp, rank, backend, args)
                    if res is None:
                        break
                    per_rank.append(res)
                    torch.cuda.empty_cache()
                if not per_rank:
                    print(f"heads {qh}/{kh} L={seq_len} cp={cp} {backend}: not supported here, skipped")
                    continue
                row = dict(
                    heads=f"{qh}/{kh}",
                    seq_len=seq_len,
                    cp=cp,
                    backend=backend,
                    fwd_ms_per_rank=[round(r[0], 2) for r in per_rank],
                    fwd_bwd_ms_per_rank=[round(r[1], 2) for r in per_rank],
                    fwd_ms_max=round(max(r[0] for r in per_rank), 2),
                    fwd_bwd_ms_max=round(max(r[1] for r in per_rank), 2),
                    peak_gib_max=round(max(r[2] for r in per_rank), 2),
                )
                rows.append(row)
                print(
                    f"heads {qh}/{kh} L={seq_len} cp={cp} {backend}: fwd max {row['fwd_ms_max']} ms, "
                    f"fwd+bwd max {row['fwd_bwd_ms_max']} ms (per rank {row['fwd_bwd_ms_per_rank']}), "
                    f"peak {row['peak_gib_max']} GiB",
                    flush=True,
                )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"device": torch.cuda.get_device_name(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()

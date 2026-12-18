"""Check that one vLLM engine gives bit-identical logprobs for decode, prefill and any batch size.

    VLLM_BATCH_INVARIANT=1 python examples/train/qwen4/check_vllm_self_consistency.py <model> <out.json> \
        --engine-json '{"kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}}'

1. Samples ``--n`` prompts of about ``--in-tokens`` tokens (packed GSM8K questions) at temperature 1.0 with a seed
   per request, and keeps the sampled-token logprobs (the decode path).
2. Scores each prompt + response again in one prefill pass (``prompt_logprobs``), at concurrency 32 and 1.
3. Compares the response-token logprobs as FP32 bit patterns: decode vs prefill, and prefill at 1 vs 32.

The script calls vLLM directly, so no ``min_tokens`` mask applies. For Qwen4 the engine needs the patch in
``skyrl/backends/skyrl_train/patches/vllm/qwen4_bit_exact/``; that README has reference results.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--in-tokens", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--engine-json", default="{}", help="extra vllm.LLM arguments")
    p.add_argument("--gen-conc", type=int, default=0, help="sample in batches of this many requests (0: all at once)")
    p.add_argument("--gsm8k", default=os.path.expanduser("~/data/gsm8k/validation.parquet"))
    return p.parse_args()


def _prompts(tokenizer, questions, n, in_tokens):
    """``n`` token-id prompts, each packing distinct questions up to about ``in_tokens`` tokens."""
    prompts, qi = [], 0
    for i in range(n):
        text = f"Request {i}. Here are some math problems.\n"
        while len(tokenizer.encode(text)) < in_tokens - 64:
            text += f"\nProblem: {questions[qi % len(questions)]}"
            qi += 1
        text += "\n\nSolve the last problem step by step and explain your reasoning in detail."
        prompts.append(tokenizer.encode(text)[:in_tokens])
    return prompts


def _compare(x, y, responses):
    """Bit mismatches between two lists of per-sequence logprob lists, with the first mismatch located."""
    fx = np.array([v for s in x for v in s], dtype=np.float32)
    fy = np.array([v for s in y for v in s], dtype=np.float32)
    diff = np.abs(fx.astype(np.float64) - fy.astype(np.float64))
    seqs, first = 0, None
    for si, (s1, s2) in enumerate(zip(x, y)):
        b1, b2 = np.array(s1, np.float32), np.array(s2, np.float32)
        bad = np.nonzero(b1.view(np.int32) != b2.view(np.int32))[0]
        if len(bad):
            seqs += 1
            if first is None:
                j = int(bad[0])
                first = dict(seq=si, resp_pos=j, token_id=int(responses[si][j]), a=float(b1[j]), b=float(b2[j]))
    return dict(
        tokens=len(fx),
        bit_mismatches=int((fx.view(np.int32) != fy.view(np.int32)).sum()),
        seqs_with_mismatch=seqs,
        max_abs=float(diff.max()) if len(diff) else 0.0,
        mean_abs=float(diff.mean()) if len(diff) else 0.0,
        first_mismatch=first,
    )


def main():
    args = _parse_args()
    # vLLM reads VLLM_BATCH_INVARIANT when it is imported.
    from vllm import LLM, SamplingParams, TokensPrompt

    engine = dict(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        language_model_only=True,
        enable_prefix_caching=False,
        max_model_len=args.in_tokens + args.max_tokens + 256,
        gpu_memory_utilization=0.85,
        seed=0,
        trust_remote_code=True,
    )
    engine.update(json.loads(args.engine_json))
    print("VLLM_BATCH_INVARIANT", os.environ.get("VLLM_BATCH_INVARIANT"), "ENGINE", engine, flush=True)
    t0 = time.time()
    llm = LLM(**engine)
    engine_start_s = time.time() - t0
    tokenizer = llm.get_tokenizer()

    rows = pd.read_parquet(args.gsm8k)["prompt"]
    questions = [p[-1]["content"] if isinstance(p, (list, np.ndarray)) else str(p) for p in rows]
    prompts = _prompts(tokenizer, questions, args.n, args.in_tokens)

    sampling = [
        SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=args.max_tokens, logprobs=0, seed=1000 + i)
        for i in range(args.n)
    ]
    requests = [TokensPrompt(prompt_token_ids=p) for p in prompts]
    step = args.gen_conc or args.n
    t0 = time.time()
    generated = []
    for s in range(0, args.n, step):
        generated += llm.generate(requests[s : s + step], sampling[s : s + step], use_tqdm=False)
    gen_s = time.time() - t0
    responses = [list(o.outputs[0].token_ids) for o in generated]
    decode = [[lps[t].logprob for t, lps in zip(r, o.outputs[0].logprobs)] for r, o in zip(responses, generated)]
    sampled = sum(len(r) for r in responses)
    print(f"SAMPLED {sampled} tokens, {sampled / gen_s:.1f} tok/s: {tokenizer.decode(responses[0][:80])!r}", flush=True)

    score_params = SamplingParams(temperature=1.0, max_tokens=1, prompt_logprobs=0)
    full = [TokensPrompt(prompt_token_ids=p + r) for p, r in zip(prompts, responses)]

    def score(concurrency):
        out = []
        for s in range(0, len(full), concurrency):
            batch = full[s : s + concurrency]
            for k, o in enumerate(llm.generate(batch, [score_params] * len(batch), use_tqdm=False)):
                prompt, response = prompts[s + k], responses[s + k]
                # prompt_logprobs is aligned with the input tokens; its first entry is None.
                out.append([o.prompt_logprobs[len(prompt) + j][t].logprob for j, t in enumerate(response)])
        return out

    prefill_32, prefill_1 = score(32), score(1)
    result = dict(
        model=args.model,
        vllm_batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"),
        engine={k: str(v) for k, v in engine.items()},
        n=args.n,
        sampled_tokens=sampled,
        sample_tok_s=sampled / gen_s,
        engine_start_s=engine_start_s,
        decode_vs_prefill_32=_compare(decode, prefill_32, responses),
        decode_vs_prefill_1=_compare(decode, prefill_1, responses),
        prefill_1_vs_prefill_32=_compare(prefill_1, prefill_32, responses),
        sample_text=tokenizer.decode(responses[0][:200]),
    )
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print("RESULT", json.dumps({k: v for k, v in result.items() if k not in ("engine", "sample_text")}), flush=True)


if __name__ == "__main__":
    main()

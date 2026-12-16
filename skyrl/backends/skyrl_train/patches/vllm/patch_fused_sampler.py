"""``vllm.general_plugins`` entry point: sample and score with ``sample_and_score`` inside vLLM. Experimental.

vLLM's Model Runner V2 builds one ``Sampler`` per worker and calls it once per decode step. With
``SKYRL_FUSED_SAMPLER=1`` this module replaces that class with ``FusedSampler``, a subclass that sends a step to
``skyrl.backends.skyrl_train.kernels.sample_and_score`` when every request in the batch is one the kernel covers,
and to the stock ``Sampler.__call__`` otherwise. The decision is made again at each step, so one request with an
unsupported parameter moves only the steps it is part of.

A step takes the kernel path when all of these are true:

- the engine reports processed logprobs (``logprobs_mode="processed_logprobs"``), has no custom logits
  processor, no sampling-mask capture, no trace replay and no fp64 noise;
- the step has one logit row per request (no speculative decoding);
- the requests ask for no logprobs or for ``logprobs=0`` (the sampled token only), and no ``logprob_token_ids``;
- no request uses min-p, logit bias, allowed token ids, penalties, bad words, a thinking budget or structured
  output, and no request has more than ``MAX_BANNED_TOKENS`` stop tokens together with ``min_tokens``.

Temperature (greedy rows too), top-k, top-p, seeds and ``min_tokens`` are covered. The sampled token is the one
the stock sampler draws: both use the same hash of ``(seed, position, token id)`` for the noise.

The module is written for vLLM 0.33; the plugin does nothing on another version.
"""

from __future__ import annotations

import os
from typing import Any

from loguru import logger

FUSED_SAMPLER_ENV = "SKYRL_FUSED_SAMPLER"
_SUPPORTED_VLLM = "0.33."
_PATCHED = False


def build_fused_sampler_class() -> type[Any]:
    """Return ``FusedSampler``. The class is built here because its base class needs vLLM, and vLLM is imported
    only in the processes that install the patch."""
    import numpy as np
    import torch
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.metrics.logits import get_num_nans
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    from skyrl.backends.skyrl_train.kernels.sample_and_score import (
        MAX_BANNED_TOKENS,
        sample_and_score,
    )

    class FusedSampler(Sampler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # Stock pipeline order is [logit bias, penalties, bad words, *custom]; see `Sampler.__init__`.
            bias_state = self.logits_processors[0]
            reasons = []
            if not isinstance(bias_state, LogitBiasState) or len(self.logits_processors) != 3:
                reasons.append("custom logits processors")
            if self.logprobs_mode != "processed_logprobs":
                reasons.append(f"logprobs_mode={self.logprobs_mode}")
            if self.use_fp64_gumbel:
                reasons.append("fp64 noise")
            if self.trace_replay_state is not None:
                reasons.append("trace replay")
            if self.return_sampling_mask:
                reasons.append("sampling-mask capture")
            self._bias_state = bias_state
            self._engine_is_fusable = not reasons
            # Per request slot: every sampling parameter of the request is one the kernel covers.
            self._request_is_fusable = np.zeros(self.sampling_states.max_num_reqs, dtype=bool)
            self.num_fused_steps = 0
            self.num_stock_steps = 0
            if reasons:
                logger.warning(f"FusedSampler: every step takes the stock sampler ({', '.join(reasons)})")
            else:
                logger.info("FusedSampler: installed")

        def add_request(self, req_idx: int, sampling_params: Any) -> None:
            super().add_request(req_idx, sampling_params)
            bias = self._bias_state
            thinking = self.thinking_budget_state
            self._request_is_fusable[req_idx] = not (
                sampling_params.min_p != 0.0
                or sampling_params.allowed_token_ids
                or sampling_params.logit_bias
                or sampling_params.structured_outputs is not None
                or self.penalties_state.use_penalty[req_idx]
                or sampling_params.bad_words_token_ids
                or (thinking.enabled and thinking.use_thinking_budget[req_idx])
                or bias.num_stop_token_ids.np[req_idx] > MAX_BANNED_TOKENS
            )

        def __call__(self, logits: torch.Tensor, input_batch: Any) -> SamplerOutput:
            idx_mapping_np = input_batch.idx_mapping_np
            logprobs_dims = self.get_logprobs_dims(idx_mapping_np)
            fusable = (
                self._engine_is_fusable
                and logits.shape[0] == idx_mapping_np.shape[0]
                and (logprobs_dims is None or logprobs_dims == (0, 0))
                and bool(self._request_is_fusable[idx_mapping_np].all())
            )
            if not fusable:
                if self.num_stock_steps == 0:
                    logger.info("FusedSampler: first step on the stock sampler")
                self.num_stock_steps += 1
                return super().__call__(logits, input_batch)
            if self.num_fused_steps == 0:
                logger.info("FusedSampler: first step on sample_and_score")
            self.num_fused_steps += 1

            # One logit row per request, so the expanded mapping is the request slot of each row.
            slots = input_batch.expanded_idx_mapping
            pos = input_batch.positions[input_batch.logits_indices]
            states = self.sampling_states
            num_nans = get_num_nans(logits) if self.compute_nans else None
            top_k, top_p, _ = states.get_top_k_top_p(slots, idx_mapping_np, logits.shape[-1])

            # `min_tokens`: the stop tokens are banned while the request is shorter than its min length. This is
            # the condition of vLLM's `_bias_kernel`.
            banned = num_banned = None
            bias = self._bias_state
            if np.any(bias.num_stop_token_ids.np[idx_mapping_np] > 0):
                banned = bias.stop_token_ids.gpu[slots, :MAX_BANNED_TOKENS]
                active = pos + 1 < bias.min_lens.gpu[slots]
                num_banned = torch.where(active, bias.num_stop_token_ids.gpu[slots], 0)

            sampled, logprobs, ranks = sample_and_score(
                logits,
                states.temperature.gpu[slots],
                states.seeds.gpu[slots],
                pos,
                banned,
                num_banned,
                top_k=top_k,
                top_p=top_p,
            )

            logprobs_tensors = None
            if logprobs_dims is not None:
                logprobs_tensors = LogprobsTensors(
                    logprob_token_ids=sampled.unsqueeze(-1),
                    logprobs=logprobs,
                    selected_token_ranks=ranks,
                )
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                input_batch.seq_lens.new_ones(input_batch.num_reqs),
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
            )
            return SamplerOutput(
                sampled_token_ids=sampled.view(-1, 1),
                logprobs_tensors=logprobs_tensors,
                num_nans=num_nans,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sampling_mask_tensors=None,
            )

    return FusedSampler


def apply_fused_sampler_patch() -> bool:
    """Make vLLM's Model Runner V2 build ``FusedSampler`` in this process. Returns whether the patch is in."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        import vllm
        from vllm.v1.worker.gpu import model_runner
    except ImportError:
        return False
    if not vllm.__version__.startswith(_SUPPORTED_VLLM):
        logger.warning(f"FusedSampler supports vLLM {_SUPPORTED_VLLM}x, found {vllm.__version__}; not installed")
        return False
    model_runner.Sampler = build_fused_sampler_class()
    _PATCHED = True
    return True


def vllm_general_plugin() -> None:
    """``vllm.general_plugins`` entry point. A no-op unless ``SKYRL_FUSED_SAMPLER=1``.

    vLLM loads general plugins in every process. The worker that builds the sampler is one of them, and it
    inherits the variable from the process that starts the engine.
    """
    if os.environ.get(FUSED_SAMPLER_ENV) == "1":
        apply_fused_sampler_patch()

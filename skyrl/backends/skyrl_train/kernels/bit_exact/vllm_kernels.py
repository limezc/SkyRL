"""vLLM's batch-invariant kernels, called from the trainer process.

Importing this module does not import vLLM. ``init_vllm_batch_invariance`` must run before the first
kernel call. It has process-wide effects: vLLM replaces the CUDA ``softmax``, ``log_softmax``, ``bmm``
and ``mean`` kernels, turns TF32 off, and pins NCCL to one channel with a fixed algorithm.
"""

import os
import sys
from typing import Tuple

import torch
from torch import Tensor

_ENV = "VLLM_BATCH_INVARIANT"
_initialized = False


def init_vllm_batch_invariance() -> None:
    """Turns on vLLM's batch-invariant mode in this process.

    Raises:
        RuntimeError: ``VLLM_BATCH_INVARIANT`` is not ``1``, or vLLM's LoRA kernels were imported while
            it was unset. vLLM reads the variable once when those modules load.
    """
    global _initialized
    if _initialized:
        return
    if os.environ.get(_ENV) != "1":
        raise RuntimeError(f"Bit-exact trainer ops need {_ENV}=1 in the trainer process environment.")
    lora_utils = sys.modules.get("vllm.lora.ops.triton_ops.utils")
    if lora_utils is not None and not lora_utils.is_batch_invariant:
        raise RuntimeError(f"vLLM's LoRA kernels were imported before {_ENV}=1 was set.")
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    init_batch_invariance()
    _initialized = True


def vllm_linear(x: Tensor, weight: Tensor) -> Tensor:
    """vLLM's unquantized linear under batch-invariant mode: the persistent Triton GEMM, no split-K."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight, None)


class VLLMLoRAKernel:
    """vLLM's GPU LoRA path (punica shrink + expand) with every token on one adapter.

    Builds the same ``PunicaWrapperGPU`` a vLLM worker builds and maps all tokens to adapter slot 0.
    ``max_lora_rank`` must equal the engines' ``max_lora_rank``: the kernels' launch config depends on
    the stacked factor shapes.

    vLLM caches kernel arguments per factor address and never drops them. An engine's factors keep their
    addresses. The trainer's factors are new tensors in each forward, so each call drops its own entries.
    """

    def __init__(self, device: torch.device, max_lora_rank: int, max_tokens: int = 8192):
        self.device = device
        self.max_lora_rank = max_lora_rank
        self._wrapper = None
        self._capacity = 0
        self._mapped_tokens = -1
        self._grow(max_tokens)

    def _grow(self, max_tokens: int) -> None:
        from vllm.config.lora import LoRAConfig
        from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

        lora_config = LoRAConfig(max_lora_rank=self.max_lora_rank, max_loras=1, lora_dtype=torch.bfloat16)
        self._wrapper = PunicaWrapperGPU(max_tokens, max_tokens, self.device, lora_config=lora_config)
        self._capacity = max_tokens
        self._mapped_tokens = -1

    def _map_tokens(self, num_tokens: int) -> None:
        from vllm.lora.layers.utils import LoRAMapping

        if num_tokens > self._capacity:
            self._grow(max(num_tokens, 2 * self._capacity))
        if num_tokens != self._mapped_tokens:
            mapping = LoRAMapping(index_mapping=(1,) * num_tokens, prompt_mapping=(1,), is_prefill=True)
            self._wrapper.update_metadata(mapping, [1], 1, 1)
            self._mapped_tokens = num_tokens

    def __call__(
        self,
        y: Tensor,
        x: Tensor,
        lora_a_stacked: Tuple[Tensor, ...],
        lora_b_stacked: Tuple[Tensor, ...],
        output_slices: Tuple[int, ...],
    ) -> None:
        from vllm.lora.ops.triton_ops import utils as lora_utils

        self._map_tokens(x.shape[0])
        try:
            self._wrapper.add_lora_linear(y, x, lora_a_stacked, lora_b_stacked, 1.0, output_slices)
        finally:
            # The cache entries hold the factors (or their addresses), which do not outlive this call.
            lora_utils._LORA_A_PTR_DICT.pop(tuple(t.data_ptr() for t in lora_a_stacked), None)
            lora_utils._LORA_B_PTR_DICT.pop(tuple(t.data_ptr() for t in lora_b_stacked), None)

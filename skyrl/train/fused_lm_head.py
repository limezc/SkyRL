from enum import StrEnum


class FusedLmHeadBackend(StrEnum):
    TORCH = "torch"
    TRITON = "triton"
    TRITON_BLOCK_SPARSE = "triton_block_sparse"
    # vLLM's LM-head GEMM and logprob kernel (kernels/bit_exact): trainer logprobs equal the rollout's, bit
    # for bit, under VLLM_BATCH_INVARIANT=1. TP = 1, no softcap.
    VLLM_BIT_EXACT = "vllm_bit_exact"


FUSED_LM_HEAD_BACKENDS = tuple(backend.value for backend in FusedLmHeadBackend)

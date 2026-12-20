"""Model provider for Qwen3.8-Flash-Next (``qwen4_exp``)."""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

import torch
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core import parallel_state
from megatron.core.transformer.spec_utils import ModuleSpec

from skyrl.backends.skyrl_train.distributed.megatron.packing_utils import (
    set_cp_chunk_token_align,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
    CPLayout,
)
from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.layer_specs import (
    Qwen4ExpTransformerLayer,
    build_qwen4_exp_layer_spec,
)


@dataclass
class Qwen4ExpModelProvider(GPTModelProvider):
    """Megatron configuration and provider for the Qwen4Exp language model.

    On top of the Qwen3.5 hybrid GDN / gated-attention MoE configuration (set by the bridge),
    the ``qwen4_*`` fields describe the gated hyper-connections, the PLE n-gram embedding and
    the QSA indexer. Supported parallelism: any TP with sequence parallelism, any CP
    (packed sequences; see ``context_parallel.py``), PP=1, any EP
    (the PLE table is row-sharded over the expert-parallel group).
    """

    transformer_layer_spec: Union[ModuleSpec, Callable] = build_qwen4_exp_layer_spec

    qwen4_hc_count: int = 4
    qwen4_hc_lowrank: int = 320
    qwen4_ple_layer_ids: List[int] = field(default_factory=list)
    qwen4_ple_embed_dim: int = 2560
    qwen4_ple_conv_kernel_size: int = 4
    qwen4_ngram_size: int = 3
    qwen4_heads_per_ngram: int = 8
    qwen4_eos_token_id: int = 248044
    qwen4_indexer_n_heads: int = 4
    qwen4_indexer_kv_heads: int = 1
    qwen4_indexer_head_dim: int = 128
    qwen4_indexer_budget: int = 2048
    qwen4_indexer_compress_ratio: int = 4
    # Where the PLE n-gram table is read from, and the HF prefix of the PLE layer
    # (``model.language_model.layers.<i>.ple.``); set by the bridge.
    qwen4_hf_path: Optional[str] = None
    qwen4_ple_hf_prefix: Optional[str] = None
    # mRoPE sections of the attention's rotary dims (text tokens use one position for all three).
    qwen4_mrope_section: List[int] = field(default_factory=lambda: [11, 11, 10])
    # Run every layer on the rollout engine's kernels (``bit_exact.py``): trainer logprobs equal vLLM's bit
    # for bit. Needs VLLM_BATCH_INVARIANT=1, the patched vLLM of ``patches/vllm/qwen4_bit_exact/`` and an
    # SM100 GPU, at TP = PP = ETP = 1 (any EP and CP).
    qwen4_bit_exact: bool = False
    # LoRA in the bit-exact forward: True runs merged weights (merged weight sync), False runs vLLM's per-request
    # LoRA path (adapter-only sync). The config check copies ``lora_config.merge_lora`` and the engines'
    # ``max_lora_rank`` here.
    qwen4_bit_exact_merge_lora: bool = True
    # Expert parallel size of the rollout engines: their MoE output sums per-rank partials (see ``moe_op``).
    # The config check copies ``generator.inference_engine.expert_parallel_size`` here.
    qwen4_bit_exact_engine_ep_size: int = 1
    # True when the engines run data or expert parallel > 1: vLLM then adds the shared expert to the routed output
    # inside the MoE block. Copied by the config check.
    qwen4_bit_exact_engine_merges_shared: bool = False
    # The GDN and MoE gradient references run on Invariant-kernel's SM100 kernels (kernels/bit_exact/native_backward.py).
    qwen4_bit_exact_native_backward: bool = False
    qwen4_bit_exact_max_lora_rank: int = 0
    # Rows of the RoPE table of the bit-exact forward: the longest sequence it can run.
    qwen4_bit_exact_max_positions: int = 262144
    # Keep the routed expert weights of every layer in the MoE kernel's layout between calls, while they are
    # frozen and have no adapter (LoRA that leaves out the routed experts). It saves the conversion in every
    # forward and costs a second copy of those weights on the trainer GPU (about 64 GB for Qwen4-35B-A3B).
    qwen4_bit_exact_cache_expert_layout: bool = False

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        if self.qwen4_bit_exact:
            from skyrl.backends.skyrl_train.kernels.bit_exact.vllm_kernels import (
                init_vllm_batch_invariance,
            )
            from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.bit_exact import (
                validate_config,
            )

            validate_config(self)
            init_vllm_batch_invariance()
        if self.tensor_model_parallel_size > 1 and not self.sequence_parallel:
            # Without SP every TP rank would run the hyper-connections and PLE on all tokens.
            raise NotImplementedError("Qwen4Exp on Megatron needs sequence_parallel=True with TP > 1.")
        if self.pipeline_model_parallel_size != 1:
            raise NotImplementedError("Qwen4Exp on Megatron does not support pipeline parallelism yet.")
        if self.context_parallel_size > 1:
            # QSA pools 4-token key blocks per CP chunk: pad sequences so chunks hold whole blocks.
            set_cp_chunk_token_align(self.qwen4_indexer_compress_ratio)
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)

        ples = [m.ple for m in model.modules() if isinstance(m, Qwen4ExpTransformerLayer) and m.ple is not None]
        group = parallel_state.get_expert_model_parallel_group() if torch.distributed.is_initialized() else None
        for ple in ples:
            ple.load_table(group)

        layers = [m for m in model.modules() if isinstance(m, Qwen4ExpTransformerLayer)]
        cp_group = parallel_state.get_context_parallel_group() if self.context_parallel_size > 1 else None

        def _stash_tokens(module, args, kwargs):
            input_ids = args[0] if args else kwargs.get("input_ids")
            packed = kwargs.get("packed_seq_params")
            cu = None
            if packed is not None:
                cu = packed.cu_seqlens_q_padded if packed.cu_seqlens_q_padded is not None else packed.cu_seqlens_q
            layout = None
            if cp_group is not None:
                if cu is None:
                    raise NotImplementedError("Qwen4Exp under context parallelism needs packed sequences.")
                layout = CPLayout.build(cu, cp_group)
            for layer in layers:
                layer.cp_layout = layout
            for ple in ples:
                ple.set_tokens(input_ids, cu, layout)

        model.register_forward_pre_hook(_stash_tokens, with_kwargs=True)
        return model

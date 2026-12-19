"""``vllm.general_plugins`` entry point: serve Qwen4 (HF ``qwen4_moe``, e.g. ``Qwen/Qwen4-35B-A3B``).

transformers 5.26 defines ``Qwen4Moe*`` as plain subclasses of ``Qwen4Exp*`` (Qwen3.8-Flash-Next): same
modules and checkpoint layout, only the config defaults and the MTP layer-type names differ. The pinned vLLM
registers ``Qwen4MoeForConditionalGeneration`` and its ``MODELS_CONFIG_MAP`` entry. It does not register
``Qwen4MoeForCausalLM`` (``language_model_only``) or warm up the ``qwen4_moe`` model types. This plugin, in every
vLLM process, fills in whatever the installed vLLM lacks:

- registers ``Qwen4MoeForConditionalGeneration`` / ``Qwen4MoeForCausalLM`` to vLLM's ``Qwen4Exp`` classes
  (``ctx.get_hf_config(Qwen4ExpConfig)`` accepts a ``Qwen4MoeConfig``, which subclasses it);
- gives them the ``Qwen4Exp`` entry of ``MODELS_CONFIG_MAP``, which sets the hybrid GDN / PLE cache layout and
  rejects unsupported parallelism. Without it vLLM sizes the Mamba state for the wrong layout;
- adds them to the tables vLLM keys on the architecture name. ``_NGRAM_LAYER_FIELDS`` names the config field
  that lists the PLE (n-gram embedding) layers: without it vLLM resolves no Engram configuration, so the PLE
  tables stay on the GPU instead of in host memory. ``DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`` selects
  breakable CUDA graphs, which the GDN layers need to keep their kernel selection during graph capture;
- adds the ``qwen4_moe`` model types to the GDN Triton warmup (performance only).

Not covered: MTP speculative decoding (``Qwen4ExpMTP`` and its arch-config convertor), which SkyRL does not use.
Also not covered: two checks that compare the architecture with the ``Qwen4Exp`` names inline, for the Engram
options ``peer_group_size`` and ``dp_shared_memory``. SkyRL sets neither.

TODO: remove once the pinned vLLM registers ``Qwen4MoeForCausalLM`` and warms up ``qwen4_moe`` (drop this module
and its entry point in ``pyproject.toml``).
"""

from __future__ import annotations

_ARCHS = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}
_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")


def vllm_general_plugin() -> None:
    try:
        from vllm import ModelRegistry
    except ImportError:
        return
    supported = ModelRegistry.get_supported_archs()
    for arch, exp_arch in _ARCHS.items():
        if exp_arch not in supported or arch in supported:
            # Either a vLLM without Qwen4Exp, or one that already serves Qwen4 natively.
            continue
        ModelRegistry.register_model(arch, f"vllm.models.qwen4_exp:{exp_arch}")

    try:
        from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    except ImportError:
        MODELS_CONFIG_MAP = {}
    for arch, exp_arch in _ARCHS.items():
        if exp_arch in MODELS_CONFIG_MAP:
            MODELS_CONFIG_MAP.setdefault(arch, MODELS_CONFIG_MAP[exp_arch])

    _alias_architecture_tables()

    try:
        from vllm.model_executor.warmup import qwen_triton_warmup
    except ImportError:
        return
    types = getattr(qwen_triton_warmup, "_QWEN_MODEL_TYPES", None)
    if isinstance(types, frozenset) and "qwen4_exp" in types:
        qwen_triton_warmup._QWEN_MODEL_TYPES = types | set(_MODEL_TYPES)


def _alias_architecture_tables() -> None:
    """Give the Qwen4 architecture names the ``Qwen4Exp`` entries of vLLM's per-architecture tables."""
    try:
        from vllm.config import engram
    except ImportError:
        engram = None
    fields = getattr(engram, "_NGRAM_LAYER_FIELDS", None)
    if isinstance(fields, dict):
        for arch, exp_arch in _ARCHS.items():
            if exp_arch in fields:
                fields.setdefault(arch, fields[exp_arch])

    try:
        from vllm.config import vllm as vllm_config_module
    except ImportError:
        return
    breakable = getattr(vllm_config_module, "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES", None)
    if isinstance(breakable, frozenset):
        added = {arch for arch, exp_arch in _ARCHS.items() if exp_arch in breakable}
        if added - breakable:
            vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = breakable | added
            # The platform default is cached on first use.
            cached = getattr(vllm_config_module, "default_breakable_cudagraph_architectures", None)
            if hasattr(cached, "cache_clear"):
                cached.cache_clear()

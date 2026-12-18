"""``vllm.general_plugins`` entry point: serve Qwen4 (HF ``qwen4_moe``, e.g. ``Qwen/Qwen4-35B-A3B``).

transformers 5.26 defines ``Qwen4Moe*`` as plain subclasses of ``Qwen4Exp*`` (Qwen3.8-Flash-Next): same
modules and checkpoint layout, only the config defaults and the MTP layer-type names differ. vLLM v0.36.0rc0
registers ``Qwen4MoeForConditionalGeneration`` and its ``MODELS_CONFIG_MAP`` entry. It does not register
``Qwen4MoeForCausalLM`` (``language_model_only``) or warm up the ``qwen4_moe`` model types. This plugin, in every
vLLM process, fills in whatever the installed vLLM lacks:

- registers ``Qwen4MoeForConditionalGeneration`` / ``Qwen4MoeForCausalLM`` to vLLM's ``Qwen4Exp`` classes
  (``ctx.get_hf_config(Qwen4ExpConfig)`` accepts a ``Qwen4MoeConfig``, which subclasses it);
- gives them the ``Qwen4Exp`` entry of ``MODELS_CONFIG_MAP``, which sets the hybrid GDN / PLE cache layout and
  rejects unsupported parallelism. Without it vLLM sizes the Mamba state for the wrong layout;
- adds the ``qwen4_moe`` model types to the GDN Triton warmup (performance only).

Not covered: MTP speculative decoding (``Qwen4ExpMTP`` and its arch-config convertor), which SkyRL does not use.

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

    try:
        from vllm.model_executor.warmup import qwen_triton_warmup
    except ImportError:
        return
    types = getattr(qwen_triton_warmup, "_QWEN_MODEL_TYPES", None)
    if isinstance(types, frozenset) and "qwen4_exp" in types:
        qwen_triton_warmup._QWEN_MODEL_TYPES = types | set(_MODEL_TYPES)

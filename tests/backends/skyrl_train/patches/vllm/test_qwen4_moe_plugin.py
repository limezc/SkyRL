"""CPU tests for the Qwen4 (``qwen4_moe``) vLLM plugin."""

import pytest

pytest.importorskip("vllm")

pytestmark = pytest.mark.vllm

_QWEN4_ARCHS = ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")


@pytest.fixture
def plugin():
    from skyrl.backends.skyrl_train.patches.vllm import patch_qwen4_moe

    patch_qwen4_moe.vllm_general_plugin()
    return patch_qwen4_moe


def test_qwen4_archs_are_registered_with_the_qwen4_exp_config(plugin):
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    supported = ModelRegistry.get_supported_archs()
    for arch in _QWEN4_ARCHS:
        assert arch in supported
        assert MODELS_CONFIG_MAP[arch] is MODELS_CONFIG_MAP[plugin._ARCHS[arch]]


def test_qwen4_archs_resolve_the_engram_config_like_qwen4_exp(plugin):
    """Without the alias vLLM finds no PLE layers and leaves ``engram_config`` unset."""
    from types import SimpleNamespace

    from vllm.config.engram import _NGRAM_LAYER_FIELDS, model_has_engram_layers

    for arch in _QWEN4_ARCHS:
        assert _NGRAM_LAYER_FIELDS[arch] == "ple_layer_ids"
        config = SimpleNamespace(architecture=arch, hf_text_config=SimpleNamespace(ple_layer_ids=[0, 1]))
        assert model_has_engram_layers(config)


def test_qwen4_archs_default_to_breakable_cuda_graphs(plugin):
    from vllm.config import vllm as vllm_config_module

    for arch in _QWEN4_ARCHS:
        assert arch in vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
        assert arch in vllm_config_module.default_breakable_cudagraph_architectures()


def test_plugin_is_idempotent(plugin):
    from vllm.config import vllm as vllm_config_module

    before = vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    plugin.vllm_general_plugin()
    assert vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES is before

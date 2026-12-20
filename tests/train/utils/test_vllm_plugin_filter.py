"""``vllm_plugins_without_invariant_kernel`` keeps every vLLM general plugin except Invariant-kernel's."""

from importlib.metadata import EntryPoint

from skyrl.train.utils import utils


def _plugins(*pairs):
    return [EntryPoint(name=n, value=v, group="vllm.general_plugins") for n, v in pairs]


def test_no_invariant_kernel_plugin_keeps_the_default(monkeypatch):
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group: _plugins(("skyrl_qwen4_moe", "skyrl.patches:plugin"))
    )
    assert utils.vllm_plugins_without_invariant_kernel() is None


def test_invariant_kernel_plugins_are_left_out(monkeypatch):
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: _plugins(
            ("skyrl_qwen4_moe", "skyrl.patches:plugin"),
            ("invariant_kernel", "invariant_kernel.integrations.vllm:register"),
            ("invariant_kernel_qwen38_moe", "invariant_kernel.integrations.vllm.qwen3_8:register"),
            ("lora_filesystem_resolver", "vllm.plugins.lora_resolvers.filesystem_resolver:register"),
        ),
    )
    assert utils.vllm_plugins_without_invariant_kernel() == "lora_filesystem_resolver,skyrl_qwen4_moe"

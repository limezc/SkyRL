"""CPU tests for the extensible KV cache handling in SkyRL's weight-sync sleep path.

uv run --isolated --extra fsdp --extra dev pytest -m vllm tests/backends/skyrl_train/inference_servers/test_extensible_kv_sleep.py
"""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.vllm


class _Allocator:
    def __init__(self):
        self.calls = []

    def sleep(self, offload_tags):
        self.calls.append(("sleep", tuple(offload_tags)))

    def wake_up(self, tags):
        self.calls.append(("wake_up", tuple(tags)))


class _ExtensibleKV:
    def __init__(self):
        self.calls = []

    def release_physical(self):
        self.calls.append("release_physical")

    def recommit(self):
        self.calls.append("recommit")


@pytest.fixture
def wrap(monkeypatch):
    import torch
    import vllm.device_allocator as device_allocator

    from skyrl.backends.skyrl_train.inference_servers import (
        new_inference_worker_wrap as module,
    )

    allocator = _Allocator()
    monkeypatch.setattr(device_allocator, "get_mem_allocator_instance", lambda: allocator, raising=False)
    monkeypatch.setattr(module, "save_model_state_tensors", lambda runner: {})
    monkeypatch.setattr(module, "restore_model_state_tensors", lambda runner, saved: None)
    monkeypatch.setattr(module, "normalize_fp8_kv_scales_after_wake", lambda runner: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def make(extensible_kv, model=None, preserve=()):
        runner = SimpleNamespace(model=model if model is not None else torch.nn.Linear(1, 1))
        if extensible_kv is not None:
            runner.extensible_kv_cache = extensible_kv
        worker = SimpleNamespace(model_runner=runner, _skyrl_draft_model=lambda: None)
        worker._skyrl_restore_buffers = lambda model, attr: None
        worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=list(preserve))
        worker._skyrl_preserved_parameters = lambda: module.NewInferenceWorkerWrap._skyrl_preserved_parameters(worker)
        return worker

    return module.NewInferenceWorkerWrap, make, allocator


def test_discarded_kv_releases_and_recommits_the_extensible_cache(wrap):
    cls, make, allocator = wrap
    kv = _ExtensibleKV()
    worker = make(kv)

    cls.skyrl_sleep_for_weight_sync(worker, offload_kv=False)
    assert allocator.calls == [("sleep", ("runtime", "cudagraph"))]
    assert kv.calls == ["release_physical"]

    cls.skyrl_wake_for_weight_sync(worker, ["weights"])
    assert kv.calls == ["release_physical"]  # only the kv_cache wake maps it again
    cls.skyrl_wake_for_weight_sync(worker, ["kv_cache"])
    assert kv.calls == ["release_physical", "recommit"]
    cls.skyrl_wake_for_weight_sync(worker, ["kv_cache"])
    assert kv.calls == ["release_physical", "recommit"]  # once per release


def test_offloaded_kv_keeps_the_extensible_cache_resident(wrap):
    cls, make, allocator = wrap
    kv = _ExtensibleKV()
    worker = make(kv)

    cls.skyrl_sleep_for_weight_sync(worker, offload_kv=True)
    assert allocator.calls == [("sleep", ("runtime", "cudagraph", "kv_cache"))]
    cls.skyrl_wake_for_weight_sync(worker, ["kv_cache"])
    assert kv.calls == []


def test_runner_without_an_extensible_cache_is_unaffected(wrap):
    cls, make, allocator = wrap
    worker = make(None)

    cls.skyrl_sleep_for_weight_sync(worker, offload_kv=False)
    cls.skyrl_wake_for_weight_sync(worker, ["kv_cache"])
    assert allocator.calls == [("sleep", ("runtime", "cudagraph")), ("wake_up", ("kv_cache",))]


def test_preserved_parameters_survive_the_weights_discard(wrap):
    """A parameter named by sleep_preserve_parameter_names (frozen, never resent) is restored on wake."""
    import torch

    cls, make, allocator = wrap
    model = torch.nn.ModuleDict({"ple": torch.nn.Linear(2, 2), "other": torch.nn.Linear(2, 2)})
    worker = make(None, model=model, preserve=["ple.*"])
    before = {name: param.detach().clone() for name, param in model.named_parameters()}

    cls.skyrl_sleep_for_weight_sync(worker, offload_kv=False)
    with torch.no_grad():  # the allocator's discard brings every weight back zeroed
        for param in model.parameters():
            param.zero_()
    cls.skyrl_wake_for_weight_sync(worker, ["weights"])

    after = dict(model.named_parameters())
    assert torch.equal(after["ple.weight"], before["ple.weight"])
    assert torch.equal(after["ple.bias"], before["ple.bias"])
    assert torch.count_nonzero(after["other.weight"]) == 0  # the weight sync rewrites these
    assert worker._skyrl_saved_preserved_params == {}


def test_offloaded_weights_need_no_preserved_copy(wrap):
    """A LoRA sync offloads the whole weights pool to CPU, so nothing is saved separately."""
    import torch

    cls, make, allocator = wrap
    model = torch.nn.ModuleDict({"ple": torch.nn.Linear(2, 2)})
    worker = make(None, model=model, preserve=["ple.*"])

    cls.skyrl_sleep_for_weight_sync(worker, offload_kv=True, offload_weights=True)
    assert worker._skyrl_saved_preserved_params == {}
    assert allocator.calls == [("sleep", ("runtime", "cudagraph", "kv_cache", "weights"))]

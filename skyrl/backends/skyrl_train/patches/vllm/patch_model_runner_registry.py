"""Record this process's ``GPUModelRunner`` for receive-side sync hooks.

vLLM constructs ``WeightTransferEngine`` instances with the model, not the
worker or runner. SkyRL's receive-side finish hooks need the runner to repair
state that lives outside plain model weights, such as serialized-FP8 KV scale
mirrors. Record the process-local runner after ``GPUModelRunner.load_model`` so
engine hooks can find it later in the same worker process.
"""

from __future__ import annotations

import weakref
from typing import Any

_PATCHED = False
_CURRENT_MODEL_RUNNER: weakref.ReferenceType[Any] | None = None


def apply_model_runner_registry_patch() -> None:
    """Install the process-local runner recorder on every ``GPUModelRunner.load_model``.

    vLLM up to 0.33 ships two runners and picks one per engine (``VllmConfig.use_v2_model_runner``,
    the default in vLLM 0.30), so both classes are wrapped. vLLM 0.35 removed the V1 runner
    (``vllm.v1.worker.gpu_model_runner``).
    """
    global _PATCHED
    if _PATCHED:
        return

    runner_classes = []
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except ImportError as exc:
        if getattr(exc, "name", None) == "vllm":
            raise  # no vLLM at all: callers treat this ModuleNotFoundError as "no vLLM here"
    else:
        runner_classes.append(GPUModelRunner)
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
    except ImportError:
        pass
    else:
        runner_classes.append(GPUModelRunnerV2)
    if not runner_classes:
        raise ImportError("Found neither vLLM's V1 nor V2 GPUModelRunner to record on load.")

    for runner_cls in runner_classes:
        _record_runner_on_load(runner_cls)
    _PATCHED = True


def _record_runner_on_load(runner_cls: type[Any]) -> None:
    original = runner_cls.load_model

    def load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        global _CURRENT_MODEL_RUNNER
        _CURRENT_MODEL_RUNNER = weakref.ref(self)
        return result

    load_model.__wrapped__ = original
    runner_cls.load_model = load_model


def current_model_runner() -> Any | None:
    """Return this worker process's ``GPUModelRunner``, if it has loaded."""
    if _CURRENT_MODEL_RUNNER is None:
        return None
    return _CURRENT_MODEL_RUNNER()

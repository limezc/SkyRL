# Must precede the first transformer_engine import in the process, and every SkyRL
# module that imports TE or Megatron lives under this package. See the module docstring.
from skyrl.backends.skyrl_train.patches.te.pin_nvrtc import pin_te_nvrtc_to_pip_cuda

pin_te_nvrtc_to_pip_cuda()

# Must precede vLLM's bundled FlashMLA in Megatron processes (see the module docstring).
from skyrl.backends.skyrl_train.patches.flash_mla.preload import (  # noqa: E402
    preload_flash_mla,
)

preload_flash_mla()

# Must precede the first cuDNN op, so cuDNN's sublibraries come from torch's wheel rather than
# an older cuDNN on LD_LIBRARY_PATH (see the module docstring).
from skyrl.backends.skyrl_train.patches.cudnn.preload import preload_cudnn  # noqa: E402

preload_cudnn()

# Must precede FlashInfer's first import, so its JIT header symlinks point at a stable copy rather than this
# process's `uv run --isolated` venv (see the module docstring). Does not import FlashInfer.
from skyrl.backends.skyrl_train.patches.flashinfer.stable_export_headers import (  # noqa: E402
    install_stable_flashinfer_export_headers,
)

install_stable_flashinfer_export_headers()

# The pinned transformers has no Beam config; register SkyRL's so `AutoConfig` resolves
# `model_type="beam"` in every SkyRL process (see the module docstring).
from skyrl.backends.skyrl_train.patches.transformers.configuration_beam import (  # noqa: E402
    register_beam_config,
)

register_beam_config()

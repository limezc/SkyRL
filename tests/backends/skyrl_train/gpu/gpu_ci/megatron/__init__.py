# Importing the package runs SkyRL's process-wide library patches (cuDNN preload, TE NVRTC pin, ...).
# They must run before Transformer Engine is first imported, and these test modules import Megatron/TE
# ahead of any skyrl module. Ray workers import them by this package path too, so do it here.
import skyrl.backends.skyrl_train  # noqa: F401

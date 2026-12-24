"""Let Transformer Engine find the ``nvidia-cudnn`` wheel when ``uv run --with`` hides it.

Transformer Engine (TE) loads cuDNN at ``import transformer_engine``. It searches ``CUDNN_HOME``,
``CUDNN_PATH``, ``CUDA_HOME``, ``CUDA_PATH``, ``/usr/local/cuda`` and ``LD_LIBRARY_PATH`` first, and then
only ``<purelib>/nvidia``, where ``purelib`` is ``sysconfig.get_path("purelib")``. Under
``uv run --with <pkg>``, Python runs from an overlay env: ``purelib`` is the overlay's site-packages, which
holds only the ``--with`` packages, and the project env (with the cuDNN wheel) is reachable only through
``sys.path``. On a host with no system cuDNN (e.g. the SkyRL Megatron image), the import then fails with
``RuntimeError: cudnn shared object not found.``

In that case, this sets ``CUDNN_HOME`` to the wheel's directory, so that TE's first search finds it, and
loads every ``libcudnn*.so.9`` of the wheel with ``RTLD_GLOBAL``. ``CUDNN_HOME`` alone is not enough: TE
then loads only ``libcudnn.so.9``, and ``libtransformer_engine.so`` fails to load ``libcudnn_graph.so.9``.
torch loads the same wheel, so the process holds one cuDNN. ``skyrl.backends.skyrl_train`` calls this on
package import, before the first TE import in the driver and in every Ray worker.

Child processes inherit ``CUDNN_HOME``, but a child can run from a different env. So this records the value
it set in ``SKYRL_CUDNN_HOME_FROM_WHEEL``, and a child drops an inherited ``CUDNN_HOME`` that equals it
before it decides again. A ``CUDNN_HOME`` or ``CUDNN_PATH`` that the user set is never changed.

TEMPORARY: delete this module (and its call in ``skyrl.backends.skyrl_train``) when TE searches
``sys.path`` for the cuDNN wheel (check ``_load_cuda_library_from_python`` in
``transformer_engine/common/__init__.py``).
"""

import ctypes
import glob
import importlib.util
import logging
import os
import sys
import sysconfig

logger = logging.getLogger(__name__)

# Records the CUDNN_HOME value that this module set, so a child process can tell it from a user's value.
MARKER_ENV = "SKYRL_CUDNN_HOME_FROM_WHEEL"

# libcudnn first, then the graph library the others depend on, then the engines.
_LOAD_ORDER = (
    "libcudnn.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_engines_tensor_ir.so.9",
    "libcudnn_heuristic.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
)

# The layouts that TE's `_load_cuda_library_from_python("cudnn")` globs under `<purelib>/nvidia`.
_TE_PURELIB_PATTERNS = (
    "cu13/cudnn/lib/lib*.so.*[0-9]",
    "cu13/lib/libcudnn*.so.*[0-9]",
    "cudnn/lib/lib*.so.*[0-9]",
    "cuda_cudnn/lib/lib*.so.*[0-9]",
)


def _is_linux() -> bool:
    return sys.platform.startswith("linux")


def _wheel_cudnn_lib_dir() -> str | None:
    """The ``lib`` directory of the ``nvidia-cudnn`` wheel on ``sys.path``, if any."""
    spec = importlib.util.find_spec("nvidia.cudnn") if importlib.util.find_spec("nvidia") else None
    if spec is None or not spec.submodule_search_locations:
        return None
    for location in spec.submodule_search_locations:
        lib_dir = os.path.join(location, "lib")
        if os.path.isfile(os.path.join(lib_dir, "libcudnn.so.9")):
            return lib_dir
    return None


def _te_finds_cudnn_in_purelib() -> bool:
    """Whether TE's own wheel search (under ``purelib`` only) finds a cuDNN."""
    nvidia_dir = os.path.join(sysconfig.get_path("purelib"), "nvidia")
    return any(glob.glob(os.path.join(nvidia_dir, pattern)) for pattern in _TE_PURELIB_PATTERNS)


def _wheel_libraries(lib_dir: str) -> list[str]:
    """The wheel's ``libcudnn*.so.9`` in load order."""
    present = {os.path.basename(p): p for p in glob.glob(os.path.join(lib_dir, "libcudnn*.so.9"))}
    ordered = [present.pop(name) for name in _LOAD_ORDER if name in present]
    return ordered + sorted(present.values())


def _loaded_cudnn_dirs(maps_path: str = "/proc/self/maps") -> set[str]:
    """Directories of the ``libcudnn*`` objects already mapped into this process."""
    try:
        with open(maps_path) as maps:
            fields = (line.rstrip("\n").split(None, 5) for line in maps if "libcudnn" in line)
            paths = {f[5].removesuffix(" (deleted)") for f in fields if len(f) == 6}
    except OSError:
        return set()
    return {os.path.dirname(p) for p in paths if p.startswith("/")}


def _drop_inherited_cudnn_home() -> None:
    """Remove a ``CUDNN_HOME`` that this module set in a parent process."""
    inherited = os.environ.pop(MARKER_ENV, None)
    if inherited is not None and os.environ.get("CUDNN_HOME") == inherited:
        del os.environ["CUDNN_HOME"]


def preload_cudnn() -> list[str]:
    """Point TE at the cuDNN wheel and load it with ``RTLD_GLOBAL`` if TE cannot find it. Returns the paths loaded.

    A no-op off Linux, after TE is imported, without the ``nvidia-cudnn`` wheel, when the user set
    ``CUDNN_HOME`` or ``CUDNN_PATH``, when TE's own search finds the wheel (a plain ``uv run``), and when
    cuDNN is already loaded from outside the wheel.
    """
    if not _is_linux() or "transformer_engine" in sys.modules:
        return []
    _drop_inherited_cudnn_home()
    lib_dir = _wheel_cudnn_lib_dir()
    if lib_dir is None:
        return []
    if os.environ.get("CUDNN_HOME") or os.environ.get("CUDNN_PATH"):
        return []
    if _te_finds_cudnn_in_purelib():
        return []
    libraries = _wheel_libraries(lib_dir)
    wheel_dirs = {os.path.dirname(os.path.realpath(p)) for p in libraries} | {os.path.realpath(lib_dir)}
    other_loaded = {os.path.realpath(d) for d in _loaded_cudnn_dirs()} - wheel_dirs
    if other_loaded:
        logger.warning(f"cuDNN is already loaded from {sorted(other_loaded)}; not preloading {lib_dir}")
        return []
    cudnn_home = os.path.dirname(lib_dir)
    os.environ["CUDNN_HOME"] = cudnn_home
    os.environ[MARKER_ENV] = cudnn_home
    loaded = []
    for path in libraries:
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError as e:  # a missing driver or a broken install must not break package import
            logger.warning(f"Could not preload {path}: {e}")
            continue
        loaded.append(path)
    logger.info(f"Set CUDNN_HOME={cudnn_home} and preloaded {len(loaded)} cuDNN libraries (not under purelib)")
    return loaded

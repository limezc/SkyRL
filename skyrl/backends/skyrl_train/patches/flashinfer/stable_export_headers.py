"""Point FlashInfer's JIT header symlinks at a stable copy instead of the calling process's venv.

FlashInfer JIT-compiles its trtllm-gen MoE modules (``gen_moe_utils_module`` in ``jit/moe_utils.py`` and the
``fused_moe.py`` generators) against the ``trtllmGen_bmm_export`` headers of the ``flashinfer-cubin`` wheel.
``cubin_loader.ensure_symlink`` links ``<workspace>/generated/.../trtllmGen_bmm_export`` to that wheel
directory, then ``verify_symlinked_headers`` and nvcc read the headers through the link, outside its lock.

The workspace (``~/.cache/flashinfer/<version>/<arch>``) is shared by every process on the node, but the wheel
lives in each process's own venv: SkyRL's Ray workers, vLLM engine processes and Megatron workers each start
through ``uv run --isolated``, which builds a private venv and deletes it when the process exits. Each
``ensure_symlink`` call repoints the shared link at the caller's venv, so the link follows whichever process
ran last and dangles once that process exits. Another process verifying or compiling in that window fails
with ``Header GemmOptions.h not found at .../trtllmGen_bmm_export/GemmOptions.h. Try clearing the cache``
(seen on H100 CI in ``test_router_replay.py::test_logprobs[tp2_pp2_ep2_ray]``).

This wraps ``ensure_symlink`` so it links to a content-addressed copy of the header directory under
``~/.cache/flashinfer/<version>/stable_export_headers/<sha256>``, created atomically (copy to a temp dir,
then ``rename``; a process that loses the race drops its copy). Every process then links to the same
path, which no process exit removes.

FlashInfer costs seconds to import, so this does not import it: ``install_stable_flashinfer_export_headers``
patches ``flashinfer.jit.cubin_loader`` if it is already imported, and otherwise patches it right after its
first import, before ``fused_moe.py`` binds ``ensure_symlink`` with ``from .cubin_loader import ...``.
``skyrl.backends.skyrl_train`` calls it on package import (trainer and vLLM server processes) and the
``vllm.general_plugins`` entry point calls it in every vLLM process. A missing function or a changed
signature logs a warning and leaves FlashInfer alone.

TEMPORARY: delete this module, its call in ``skyrl.backends.skyrl_train`` and its entry point once FlashInfer
links a path that outlives the calling process (upstream issue: https://github.com/flashinfer-ai/flashinfer/issues/11126).
"""

import functools
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import logging
import os
import pathlib
import shutil
import sys
import uuid

logger = logging.getLogger(__name__)

_CUBIN_LOADER = "flashinfer.jit.cubin_loader"
# Modules that bind ``ensure_symlink`` from ``cubin_loader`` at import time.
_BINDING_MODULES = ("flashinfer.jit.fused_moe",)
_EXPECTED_PARAMETERS = ("link", "target")
_PATCHED_MARKER = "_skyrl_stable_export_headers"


def _stable_root() -> pathlib.Path:
    """``~/.cache/flashinfer/<version>/stable_export_headers`` (FlashInfer's workspace, one level up)."""
    from flashinfer.jit.env import FLASHINFER_WORKSPACE_DIR

    return pathlib.Path(FLASHINFER_WORKSPACE_DIR).parent / "stable_export_headers"


def _directory_digest(directory: pathlib.Path) -> str:
    """SHA-256 over the relative paths and bytes of every file under ``directory``."""
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def stable_copy(target: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    """A content-addressed copy of the directory ``target`` under ``root``, created atomically if missing."""
    final = root / _directory_digest(target)
    if final.is_dir():
        return final
    root.mkdir(parents=True, exist_ok=True)
    temp = root / f".{final.name}.{uuid.uuid4().hex}.tmp"
    try:
        shutil.copytree(target, temp, symlinks=False)
        try:
            os.rename(temp, final)
        except OSError:
            if not final.is_dir():  # not a concurrent winner: a real failure
                raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return final


def _wrap(ensure_symlink):
    @functools.wraps(ensure_symlink)
    def stable_ensure_symlink(link, target):
        target_path = pathlib.Path(target)
        if target_path.is_dir():
            try:
                target = stable_copy(target_path, _stable_root())
            except Exception as e:  # never worse than FlashInfer's own behaviour
                logger.warning(f"Could not make a stable copy of {target_path}; linking it directly: {e}")
        return ensure_symlink(link, target)

    setattr(stable_ensure_symlink, _PATCHED_MARKER, True)
    return stable_ensure_symlink


def _patch_cubin_loader(module) -> bool:
    """Replace ``module.ensure_symlink`` and its already-imported bindings. Returns whether it did."""
    original = getattr(module, "ensure_symlink", None)
    if original is None:
        logger.warning(f"{_CUBIN_LOADER}.ensure_symlink not found; FlashInfer header links stay per-venv")
        return False
    if getattr(original, _PATCHED_MARKER, False):
        return True
    try:
        parameters = tuple(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        parameters = ()
    if parameters != _EXPECTED_PARAMETERS:
        logger.warning(
            f"{_CUBIN_LOADER}.ensure_symlink{parameters} is not ensure_symlink{_EXPECTED_PARAMETERS}; "
            "FlashInfer header links stay per-venv"
        )
        return False
    patched = _wrap(original)
    module.ensure_symlink = patched
    for name in _BINDING_MODULES:
        bound = sys.modules.get(name)
        if bound is not None and getattr(bound, "ensure_symlink", None) is original:
            bound.ensure_symlink = patched
    return True


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """Patches ``flashinfer.jit.cubin_loader`` as soon as it has executed, then removes itself."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _CUBIN_LOADER:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            try:
                _patch_cubin_loader(module)
            except Exception as e:  # never break the import
                logger.warning(f"Could not patch {_CUBIN_LOADER}: {e}")
            finally:
                if self in sys.meta_path:
                    sys.meta_path.remove(self)

        spec.loader.exec_module = exec_and_patch
        return spec


def install_stable_flashinfer_export_headers() -> bool:
    """Patch FlashInfer now if it is imported, else on its import. Returns whether a patch is in place or pending."""
    try:
        module = sys.modules.get(_CUBIN_LOADER)
        if module is not None:
            return _patch_cubin_loader(module)
        if any(isinstance(finder, _PatchAfterImport) for finder in sys.meta_path):
            return True
        sys.meta_path.insert(0, _PatchAfterImport())
        return True
    except Exception as e:  # never break package import
        logger.warning(f"Could not install the FlashInfer header patch: {e}")
        return False


def vllm_general_plugin() -> None:
    install_stable_flashinfer_export_headers()

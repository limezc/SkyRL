"""CPU tests for linking FlashInfer's JIT headers to a stable copy instead of the calling process's venv.

FlashInfer's ``ensure_symlink`` repoints a node-shared link at the caller's ``flashinfer-cubin`` directory,
which lives in a ``uv run --isolated`` venv that is deleted when that process exits. Fake venvs and a fake
``flashinfer.jit.cubin_loader`` stand in for FlashInfer.
"""

import multiprocessing
import pathlib
import shutil
import sys
import types

import pytest

from skyrl.backends.skyrl_train.patches.flashinfer import stable_export_headers as patch

HEADERS = {"GemmOptions.h": b"// options\n", "BatchedGemmEnums.h": b"// enums\n", "detail/Inner.h": b"// inner\n"}


def _fake_venv(root: pathlib.Path, name: str) -> pathlib.Path:
    """``<venv>/flashinfer_cubin/cubins/.../trtllmGen_bmm_export`` holding the same headers in every venv."""
    export = root / name / "site-packages" / "flashinfer_cubin" / "cubins" / "abc" / "include" / "trtllmGen_bmm_export"
    for rel, data in HEADERS.items():
        (export / rel).parent.mkdir(parents=True, exist_ok=True)
        (export / rel).write_bytes(data)
    return export


def _flashinfer_ensure_symlink(link, target):
    """FlashInfer 0.7.6's behaviour, minus its file lock: repoint ``link`` at ``target``."""
    link, target = pathlib.Path(link), pathlib.Path(target)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        if link.is_symlink() or link.is_file():
            link.unlink()
        else:
            shutil.rmtree(link)
    link.symlink_to(target)


@pytest.fixture
def fake_flashinfer(tmp_path, monkeypatch):
    """A fake ``flashinfer.jit.cubin_loader`` (and ``fused_moe`` binding it) with a stable root under tmp_path."""
    loader = types.ModuleType(patch._CUBIN_LOADER)
    loader.ensure_symlink = _flashinfer_ensure_symlink
    fused_moe = types.ModuleType("flashinfer.jit.fused_moe")
    fused_moe.ensure_symlink = loader.ensure_symlink  # `from .cubin_loader import ensure_symlink`
    monkeypatch.setitem(sys.modules, patch._CUBIN_LOADER, loader)
    monkeypatch.setitem(sys.modules, "flashinfer.jit.fused_moe", fused_moe)
    monkeypatch.setattr(patch, "_stable_root", lambda: tmp_path / "workspace" / "stable_export_headers")
    return loader, fused_moe


def test_link_outlives_the_venv_that_last_set_it(tmp_path, fake_flashinfer):
    loader, fused_moe = fake_flashinfer
    assert patch.install_stable_flashinfer_export_headers()
    link = tmp_path / "workspace" / "generated" / "flashinfer" / "trtllm" / "batched_gemm" / "trtllmGen_bmm_export"
    venv_a, venv_b = _fake_venv(tmp_path, "venv_a"), _fake_venv(tmp_path, "venv_b")

    loader.ensure_symlink(link, venv_a)  # process A
    fused_moe.ensure_symlink(link, venv_b)  # process B, through the fused_moe.py binding
    shutil.rmtree(tmp_path / "venv_a")
    shutil.rmtree(tmp_path / "venv_b")  # B exited: uv deleted its venv

    resolved = link.resolve()
    assert resolved.is_dir()
    assert tmp_path / "workspace" / "stable_export_headers" in resolved.parents
    for rel, data in HEADERS.items():
        assert (link / rel).read_bytes() == data


def test_without_the_patch_the_link_dangles(tmp_path):
    """The failure this exists for: the shared link follows the last caller into its deleted venv."""
    link = tmp_path / "generated" / "trtllmGen_bmm_export"
    _flashinfer_ensure_symlink(link, _fake_venv(tmp_path, "venv_a"))
    _flashinfer_ensure_symlink(link, _fake_venv(tmp_path, "venv_b"))
    shutil.rmtree(tmp_path / "venv_b")
    assert not (link / "GemmOptions.h").exists()


def test_different_headers_get_different_copies(tmp_path):
    root = tmp_path / "stable"
    first = patch.stable_copy(_fake_venv(tmp_path, "v1"), root)
    changed = _fake_venv(tmp_path, "v2")
    (changed / "GemmOptions.h").write_bytes(b"// other\n")
    second = patch.stable_copy(changed, root)
    assert first != second
    assert patch.stable_copy(_fake_venv(tmp_path, "v3"), root) == first


def _copy_in_process(args):
    target, root = args
    return str(patch.stable_copy(pathlib.Path(target), pathlib.Path(root)))


def test_concurrent_copies_agree_and_leave_no_temp_dirs(tmp_path):
    root = tmp_path / "stable"
    targets = [(str(_fake_venv(tmp_path, f"venv_{i}")), str(root)) for i in range(8)]
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        results = pool.map(_copy_in_process, targets)
    assert len(set(results)) == 1
    assert [p.name for p in root.iterdir()] == [pathlib.Path(results[0]).name]


def test_a_changed_signature_leaves_flashinfer_alone(monkeypatch, caplog):
    loader = types.ModuleType(patch._CUBIN_LOADER)

    def ensure_symlink(link, target, mode):  # a future FlashInfer
        return None

    loader.ensure_symlink = ensure_symlink
    monkeypatch.setitem(sys.modules, patch._CUBIN_LOADER, loader)
    assert not patch.install_stable_flashinfer_export_headers()
    assert loader.ensure_symlink is ensure_symlink
    assert "stay per-venv" in caplog.text


def test_a_missing_function_leaves_flashinfer_alone(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, patch._CUBIN_LOADER, types.ModuleType(patch._CUBIN_LOADER))
    assert not patch.install_stable_flashinfer_export_headers()
    assert "not found" in caplog.text


def test_copy_failure_falls_back_to_the_original_target(tmp_path, fake_flashinfer, monkeypatch):
    loader, _ = fake_flashinfer
    patch.install_stable_flashinfer_export_headers()
    monkeypatch.setattr(patch, "_stable_root", lambda: (_ for _ in ()).throw(OSError("read-only")))
    venv = _fake_venv(tmp_path, "venv")
    link = tmp_path / "link"
    loader.ensure_symlink(link, venv)
    assert link.resolve() == venv.resolve()


def test_patch_is_installed_once(fake_flashinfer):
    loader, _ = fake_flashinfer
    patch.install_stable_flashinfer_export_headers()
    first = loader.ensure_symlink
    patch.install_stable_flashinfer_export_headers()
    assert loader.ensure_symlink is first


def test_patches_on_first_import_before_fused_moe_binds_it(tmp_path, monkeypatch):
    """FlashInfer not imported yet: the hook patches cubin_loader, so fused_moe's import-time binding is patched."""
    package = tmp_path / "site" / "flashinfer"
    (package / "jit").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "jit" / "__init__.py").write_text("")
    (package / "jit" / "cubin_loader.py").write_text("def ensure_symlink(link, target):\n    return ('orig', target)\n")
    (package / "jit" / "fused_moe.py").write_text("from .cubin_loader import ensure_symlink\n")
    for name in [n for n in sys.modules if n == "flashinfer" or n.startswith("flashinfer.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setattr(sys, "meta_path", [f for f in sys.meta_path if not isinstance(f, patch._PatchAfterImport)])

    assert patch.install_stable_flashinfer_export_headers()
    import flashinfer.jit.fused_moe as fused_moe  # imports cubin_loader first

    assert getattr(fused_moe.ensure_symlink, patch._PATCHED_MARKER, False)
    assert not any(isinstance(f, patch._PatchAfterImport) for f in sys.meta_path)
    for name in [n for n in sys.modules if n == "flashinfer" or n.startswith("flashinfer.")]:
        del sys.modules[name]

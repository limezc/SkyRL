"""CPU tests for the cuDNN preload patch.

uv run --isolated --extra dev --extra skyrl-train pytest tests/backends/skyrl_train/patches/cudnn/test_preload.py
"""

import subprocess
import sys
import types

from skyrl.backends.skyrl_train.patches.cudnn import preload

LDCONFIG_LISTING = """\
1234 libs found in cache `/etc/ld.so.cache'
\tlibcudnn_ops.so.9 (libc6,x86-64) => {system}/libcudnn_ops.so.9
\tlibcudnn.so.9 (libc6,x86-64) => {wheel}/libcudnn.so.9
\tlibcudnn.so (libc6,x86-64) => {system}/libcudnn.so
\tlibc.so.6 (libc6,x86-64) => /lib/x86_64-linux-gnu/libc.so.6
"""


def _fake_ldconfig(monkeypatch, stdout):
    def run(cmd, **kwargs):
        assert cmd == ["ldconfig", "-p"]
        return types.SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(preload.subprocess, "run", run)


def test_foreign_cudnn_in_ld_cache_lists_only_copies_outside_the_wheel(monkeypatch, tmp_path):
    wheel, system = tmp_path / "wheel", tmp_path / "system"
    _fake_ldconfig(monkeypatch, LDCONFIG_LISTING.format(wheel=wheel, system=system))

    foreign = preload._foreign_cudnn_in_ld_cache({str(wheel)})

    assert foreign == [f"{system}/libcudnn.so", f"{system}/libcudnn_ops.so.9"]


def test_foreign_cudnn_in_ld_cache_is_empty_when_ldconfig_fails(monkeypatch):
    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr(preload.subprocess, "run", run)

    assert preload._foreign_cudnn_in_ld_cache(set()) == []


def _wheel_with_foreign_cache_copy(monkeypatch, tmp_path):
    """A fake wheel with one library, and a loader cache that also holds a system cuDNN."""
    lib_dir = tmp_path / "nvidia" / "cudnn" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libcudnn.so.9").touch()
    monkeypatch.setattr(preload, "_is_linux", lambda: True)
    monkeypatch.setattr(preload, "_wheel_cudnn_lib_dir", lambda: str(lib_dir))
    monkeypatch.setattr(preload, "_loaded_cudnn_dirs", lambda: set())
    monkeypatch.setattr(preload.ctypes, "CDLL", lambda path, mode=0: None)
    monkeypatch.setattr(preload.os, "environ", {})  # preload_cudnn writes CUDNN_HOME: keep it out of the real env
    _fake_ldconfig(monkeypatch, LDCONFIG_LISTING.format(wheel=lib_dir, system=tmp_path / "system"))
    return lib_dir


def test_preload_fires_for_a_cudnn_in_the_loader_cache_and_sets_cudnn_home(monkeypatch, tmp_path):
    lib_dir = _wheel_with_foreign_cache_copy(monkeypatch, tmp_path)
    monkeypatch.delitem(sys.modules, "transformer_engine", raising=False)

    loaded = preload.preload_cudnn()

    assert loaded == [str(lib_dir / "libcudnn.so.9")]
    assert preload.os.environ["CUDNN_HOME"] == str(lib_dir.parent)


def test_preload_keeps_an_existing_cudnn_home(monkeypatch, tmp_path):
    _wheel_with_foreign_cache_copy(monkeypatch, tmp_path)
    monkeypatch.delitem(sys.modules, "transformer_engine", raising=False)
    preload.os.environ["CUDNN_HOME"] = "/opt/other"

    preload.preload_cudnn()

    assert preload.os.environ["CUDNN_HOME"] == "/opt/other"


def test_preload_does_not_set_cudnn_home_after_transformer_engine_is_imported(monkeypatch, tmp_path):
    _wheel_with_foreign_cache_copy(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "transformer_engine", types.ModuleType("transformer_engine"))

    preload.preload_cudnn()

    assert "CUDNN_HOME" not in preload.os.environ


def test_preload_is_a_no_op_without_a_foreign_cudnn(monkeypatch, tmp_path):
    lib_dir = _wheel_with_foreign_cache_copy(monkeypatch, tmp_path)
    _fake_ldconfig(monkeypatch, f"\tlibcudnn.so.9 (libc6,x86-64) => {lib_dir}/libcudnn.so.9\n")

    assert preload.preload_cudnn() == []
    assert "CUDNN_HOME" not in preload.os.environ

"""CPU tests for pointing Transformer Engine at the cuDNN wheel under ``uv run --with``.

TE searches only ``<purelib>/nvidia`` for the cuDNN wheel. Under ``uv run --with``, ``purelib`` is an
overlay env without the wheel, so ``import transformer_engine`` fails on a host with no system cuDNN.
A fake wheel tree and a fake ``purelib`` stand in for the two envs, and ``ctypes.CDLL`` is recorded.
"""

import os
import sys
import types

import pytest

from skyrl.backends.skyrl_train.patches.cudnn import preload

_LIBS = ("libcudnn_ops.so.9", "libcudnn_graph.so.9", "libcudnn.so.9", "libcudnn_adv.so.9")


def _fake_wheel(root):
    lib = root / "nvidia" / "cudnn" / "lib"
    lib.mkdir(parents=True)
    for name in _LIBS:
        (lib / name).touch()
    return lib


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Linux, no TE imported, clean cuDNN env vars, wheel in the project env, empty overlay purelib."""
    for var in ("CUDNN_HOME", "CUDNN_PATH", preload.MARKER_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delitem(sys.modules, "transformer_engine", raising=False)
    monkeypatch.setattr(preload, "_is_linux", lambda: True)
    monkeypatch.setattr(preload, "_loaded_cudnn_dirs", lambda: set())

    project = tmp_path / "project"
    lib = _fake_wheel(project)
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    purelib = {"path": str(overlay)}
    monkeypatch.setattr(preload.sysconfig, "get_path", lambda name: purelib["path"])

    def fake_find_spec(name):
        locations = {"nvidia": project / "nvidia", "nvidia.cudnn": project / "nvidia" / "cudnn"}
        return types.SimpleNamespace(submodule_search_locations=[str(locations[name])])

    monkeypatch.setattr(preload.importlib.util, "find_spec", fake_find_spec)
    loaded = []
    monkeypatch.setattr(preload.ctypes, "CDLL", lambda path, mode: loaded.append(path))
    return types.SimpleNamespace(lib=lib, project=project, purelib=purelib, loaded=loaded)


def test_under_uv_with_sets_cudnn_home_and_preloads_in_order(env):
    result = preload.preload_cudnn()
    names = [os.path.basename(p) for p in result]
    assert names == ["libcudnn.so.9", "libcudnn_graph.so.9", "libcudnn_ops.so.9", "libcudnn_adv.so.9"]
    assert env.loaded == result
    assert os.environ["CUDNN_HOME"] == str(env.lib.parent)
    assert os.environ[preload.MARKER_ENV] == str(env.lib.parent)


def test_plain_uv_run_is_a_noop(env):
    # TE's own search finds the wheel when purelib is the project env.
    env.purelib["path"] = str(env.project)
    assert preload.preload_cudnn() == []
    assert "CUDNN_HOME" not in os.environ
    assert env.loaded == []


@pytest.mark.parametrize("var", ["CUDNN_HOME", "CUDNN_PATH"])
def test_user_cudnn_choice_is_kept(env, monkeypatch, var):
    monkeypatch.setenv(var, "/opt/user-cudnn")
    assert preload.preload_cudnn() == []
    assert os.environ[var] == "/opt/user-cudnn"
    assert env.loaded == []


def test_child_recomputes_cudnn_home_inherited_from_a_parent(env, monkeypatch):
    # A Ray worker inherits the driver's CUDNN_HOME, which can point at another env.
    monkeypatch.setenv("CUDNN_HOME", "/tmp/driver-env/nvidia/cudnn")
    monkeypatch.setenv(preload.MARKER_ENV, "/tmp/driver-env/nvidia/cudnn")
    assert len(preload.preload_cudnn()) == len(_LIBS)
    assert os.environ["CUDNN_HOME"] == str(env.lib.parent)


def test_child_drops_inherited_cudnn_home_when_te_finds_the_wheel(env, monkeypatch):
    env.purelib["path"] = str(env.project)
    monkeypatch.setenv("CUDNN_HOME", "/tmp/driver-env/nvidia/cudnn")
    monkeypatch.setenv(preload.MARKER_ENV, "/tmp/driver-env/nvidia/cudnn")
    assert preload.preload_cudnn() == []
    assert "CUDNN_HOME" not in os.environ
    assert preload.MARKER_ENV not in os.environ


def test_user_cudnn_home_that_differs_from_the_marker_is_kept(env, monkeypatch):
    monkeypatch.setenv("CUDNN_HOME", "/opt/user-cudnn")
    monkeypatch.setenv(preload.MARKER_ENV, "/tmp/driver-env/nvidia/cudnn")
    assert preload.preload_cudnn() == []
    assert os.environ["CUDNN_HOME"] == "/opt/user-cudnn"


def test_noop_without_the_wheel(env, monkeypatch):
    monkeypatch.setattr(preload, "_wheel_cudnn_lib_dir", lambda: None)
    assert preload.preload_cudnn() == []
    assert "CUDNN_HOME" not in os.environ


def test_noop_once_te_is_imported(env, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformer_engine", types.ModuleType("transformer_engine"))
    assert preload.preload_cudnn() == []
    assert "CUDNN_HOME" not in os.environ


def test_noop_when_another_cudnn_is_loaded(env, monkeypatch):
    monkeypatch.setattr(preload, "_loaded_cudnn_dirs", lambda: {"/usr/lib/x86_64-linux-gnu"})
    assert preload.preload_cudnn() == []
    assert "CUDNN_HOME" not in os.environ
    assert env.loaded == []


def test_noop_off_linux(env, monkeypatch):
    monkeypatch.setattr(preload, "_is_linux", lambda: False)
    assert preload.preload_cudnn() == []

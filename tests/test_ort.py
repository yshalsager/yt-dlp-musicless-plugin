from __future__ import annotations

import builtins
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from yt_dlp_plugins.postprocessor import _musicless_ort as ort_ctypes
from yt_dlp_plugins.postprocessor._musicless_dsp import (
    RATE,
    StreamingSeparator,
    _find_sherpa_ort_lib,
    load_session,
)

try:
    import resource
except ImportError:
    resource = None


def _find_desktop_ort_lib() -> Path:
    try:
        import onnxruntime
    except ImportError as exc:
        pytest.skip(f"onnxruntime not installed: {exc}")
    capi = Path(onnxruntime.__file__).resolve().parent / "capi"
    for pattern in ("libonnxruntime*.dylib", "libonnxruntime*.so*"):
        matches = sorted(capi.glob(pattern))
        if matches:
            return matches[0]
    pytest.skip(f"No libonnxruntime shared library found in {capi}")


@pytest.fixture(scope="module")
def desktop_ort_lib() -> Path:
    return _find_desktop_ort_lib()


def _build_identity_onnx(dims: tuple[int, ...] = (2, 1, 4, 4)) -> bytes:
    """Build a minimal valid ONNX opset-13 model: Identity(x) -> mask (float32)."""

    def _varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def _field_varint(num: int, val: int) -> bytes:
        return _varint((num << 3) | 0) + _varint(val)

    def _field_bytes(num: int, data: bytes) -> bytes:
        return _varint((num << 3) | 2) + _varint(len(data)) + data

    def _value_info(name: str, shape_dims: tuple[int, ...]) -> bytes:
        shape = b"".join(_field_bytes(1, _field_varint(1, d)) for d in shape_dims)
        tensor_type = _field_varint(1, 1) + _field_bytes(2, shape)  # FLOAT = 1
        type_proto = _field_bytes(1, tensor_type)
        return _field_bytes(1, name.encode()) + _field_bytes(2, type_proto)

    node = (
        _field_bytes(1, b"x")
        + _field_bytes(2, b"mask")
        + _field_bytes(4, b"Identity")
    )
    graph = (
        _field_bytes(1, node)
        + _field_bytes(2, b"id_graph")
        + _field_bytes(11, _value_info("x", dims))
        + _field_bytes(12, _value_info("mask", dims))
    )
    opset = _field_bytes(1, b"") + _field_varint(2, 13)
    return _field_varint(1, 7) + _field_bytes(7, graph) + _field_bytes(8, opset)


@pytest.mark.model
def test_ctypes_session_matches_onnxruntime_mask(desktop_ort_lib: Path, cached_model_path: Path):
    import onnxruntime as ort

    rng = np.random.default_rng(12345)
    mag = rng.random((2, 1, 512, 1024), dtype=np.float32)

    py_sess = ort.InferenceSession(str(cached_model_path), providers=["CPUExecutionProvider"])
    py_mask = py_sess.run(None, {"x": mag})[0]

    with ort_ctypes.Session(desktop_ort_lib, cached_model_path) as c_sess:
        c_mask = c_sess.run(None, {"x": mag})[0]

    assert c_mask.shape == py_mask.shape
    assert c_mask.dtype == np.float32
    max_diff = float(np.max(np.abs(c_mask - py_mask)))
    assert max_diff <= 1e-6, f"ctypes vs onnxruntime mask max diff {max_diff} > 1e-6"


@pytest.mark.model
def test_streaming_separator_ctypes_matches_onnxruntime(
    desktop_ort_lib: Path, cached_model_path: Path
):
    import onnxruntime as ort

    # ~15 s stereo signal spanning 2 windows across an overlap boundary.
    n = 15 * RATE
    t = np.arange(n, dtype=np.float64) / RATE
    rng = np.random.default_rng(99)
    stereo = (
        np.stack(
            [
                0.3 * np.sin(2 * np.pi * 440.0 * t),
                0.3 * np.cos(2 * np.pi * 660.0 * t),
            ],
            axis=1,
        )
        + rng.standard_normal((n, 2)) * 0.05
    ).astype(np.float32)

    py_sess = ort.InferenceSession(str(cached_model_path), providers=["CPUExecutionProvider"])
    py_sep = StreamingSeparator(py_sess)
    py_out = np.concatenate([py_sep.feed(stereo), py_sep.flush()], axis=0)

    with ort_ctypes.Session(desktop_ort_lib, cached_model_path) as c_sess:
        c_sep = StreamingSeparator(c_sess)
        c_out = np.concatenate([c_sep.feed(stereo), c_sep.flush()], axis=0)

    assert c_out.shape == py_out.shape == (n, 2)
    max_diff = float(np.max(np.abs(c_out - py_out)))
    assert max_diff <= 1e-6, f"StreamingSeparator ctypes vs ort max diff {max_diff} > 1e-6"


def test_ctypes_bad_model_path_raises(desktop_ort_lib: Path, tmp_path: Path):
    missing = tmp_path / "does-not-exist.onnx"
    with pytest.raises(RuntimeError):
        ort_ctypes.Session(desktop_ort_lib, missing)


def test_ctypes_old_ort_api_raises(monkeypatch: pytest.MonkeyPatch):
    fake_base = SimpleNamespace(GetVersionString=lambda: b"0.5.0", GetApi=lambda _ver: 0)

    def _get_api_base():
        return SimpleNamespace(contents=fake_base)

    class FakeLib:
        OrtGetApiBase = staticmethod(_get_api_base)

    monkeypatch.setattr(ort_ctypes.C, "CDLL", lambda _p: FakeLib())
    with pytest.raises(RuntimeError, match="too old"):
        ort_ctypes.Session("/fake/libonnxruntime.so", "/fake/model.onnx")


def test_ctypes_run_after_close_and_failing_run_releases_handles(
    desktop_ort_lib: Path, tmp_path: Path
):
    model_path = tmp_path / "identity.onnx"
    model_path.write_bytes(_build_identity_onnx((2, 1, 4, 4)))

    sess = ort_ctypes.Session(desktop_ort_lib, model_path)
    orig_release_value = sess._release_value
    orig_release_status = sess._release_status
    released_values = 0
    released_statuses = 0

    def spy_release_value(handle):
        nonlocal released_values
        released_values += 1
        orig_release_value(handle)

    def spy_release_status(handle):
        nonlocal released_statuses
        released_statuses += 1
        orig_release_status(handle)

    sess._release_value = spy_release_value
    sess._release_status = spy_release_status

    # Wrong input shape triggers an ORT Run error; status and input OrtValue must both be released.
    bad = np.ones((1, 1, 1, 1), dtype=np.float32)
    with pytest.raises(RuntimeError):
        sess.run(None, {"x": bad})
    assert released_statuses == 1
    assert released_values == 1

    sess.close()
    sess.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        sess.run(None, {"x": np.ones((2, 1, 4, 4), dtype=np.float32)})


def test_ctypes_close_releases_all_handles_even_if_one_fails(
    desktop_ort_lib: Path, tmp_path: Path
):
    model_path = tmp_path / "identity.onnx"
    model_path.write_bytes(_build_identity_onnx((2, 1, 4, 4)))
    sess = ort_ctypes.Session(desktop_ort_lib, model_path)

    orig_release_mem = sess._release_mem
    orig_release_env = sess._release_env
    env_released = False

    def failing_release_mem(handle):
        orig_release_mem(handle)
        raise RuntimeError("simulated releaser failure")

    def spy_release_env(handle):
        nonlocal env_released
        env_released = True
        orig_release_env(handle)

    sess._release_mem = failing_release_mem
    sess._release_env = spy_release_env
    sess.close()

    assert env_released
    assert sess._mem is None and sess._sess is None and sess._opts is None and sess._env is None


def test_ctypes_del_at_interpreter_shutdown_is_silent(desktop_ort_lib: Path, tmp_path: Path):
    model_path = tmp_path / "identity.onnx"
    model_path.write_bytes(_build_identity_onnx((2, 1, 4, 4)))
    script = (
        "import numpy as np\n"
        "from yt_dlp_plugins.postprocessor import _musicless_ort as m\n"
        f"sess = m.Session({str(desktop_ort_lib)!r}, {str(model_path)!r})\n"
        "sess.run(None, {'x': np.ones((2, 1, 4, 4), dtype=np.float32)})\n"
        "# Leave sess alive so __del__ runs during interpreter shutdown.\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert res.stderr == "", f"Unexpected stderr on shutdown: {res.stderr!r}"


def test_load_session_falls_back_to_ctypes(
    desktop_ort_lib: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_path = tmp_path / "identity.onnx"
    model_path.write_bytes(_build_identity_onnx())

    # Fake sherpa_onnx/lib/libonnxruntime.so without __init__.py (matching sherpa-onnx-core).
    fake_site = tmp_path / "site"
    lib_dir = fake_site / "sherpa_onnx" / "lib"
    lib_dir.mkdir(parents=True)
    os.symlink(desktop_ort_lib, lib_dir / "libonnxruntime.so")

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.syspath_prepend(str(fake_site))

    sess = load_session(model_path)
    try:
        assert isinstance(sess, ort_ctypes.Session)
        x = np.arange(32, dtype=np.float32).reshape(2, 1, 4, 4)
        out = sess.run(None, {"x": x})[0]
        np.testing.assert_array_equal(out, x)
    finally:
        sess.close()


def test_find_sherpa_ort_lib_ignores_empty_and_relative_sys_path(
    desktop_ort_lib: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lib_dir = tmp_path / "sherpa_onnx" / "lib"
    lib_dir.mkdir(parents=True)
    os.symlink(desktop_ort_lib, lib_dir / "libonnxruntime.so")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", ["", ".", "./"])
    assert _find_sherpa_ort_lib() is None


def test_load_session_missing_both_backends_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    with pytest.raises(
        RuntimeError, match=r"yt-dlp-musicless\[desktop\].*yt-dlp-musicless\[android\]"
    ) as exc_info:
        load_session(tmp_path / "model.onnx")
    assert exc_info.value.__cause__ is None


def test_load_session_chains_broken_onnxruntime_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real_import = builtins.__import__
    broken = ImportError("libstdc++.so.6: cannot open shared object file")

    def fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            raise broken
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(sys, "path", [str(tmp_path)])

    with pytest.raises(RuntimeError, match=r"yt-dlp-musicless\[desktop\]") as exc_info:
        load_session(tmp_path / "model.onnx")
    assert exc_info.value.__cause__ is broken


def test_ctypes_repeated_runs_no_memory_leak(desktop_ort_lib: Path, tmp_path: Path):
    if resource is None:
        pytest.skip("resource.getrusage unavailable on this platform")

    # Realistic (2, 1, 512, 1024) float32 tensor = 4 MiB per run; 50 leaked runs = 200 MiB >> 40 MiB.
    dims = (2, 1, 512, 1024)
    model_path = tmp_path / "identity_window.onnx"
    model_path.write_bytes(_build_identity_onnx(dims))
    x = np.ones(dims, dtype=np.float32)

    with ort_ctypes.Session(desktop_ort_lib, model_path) as sess:
        for _ in range(5):
            sess.run(None, {"x": x})
        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(50):
            out = sess.run(None, {"x": x})[0]
            assert out.shape == dims
            del out
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # ru_maxrss is bytes on macOS, KiB on Linux.
    limit = 40 * 1024 * 1024 if sys.platform == "darwin" else 40 * 1024
    assert rss_after - rss_before < limit, f"RSS grew by {rss_after - rss_before}: {rss_before} -> {rss_after}"

"""Minimal ONNX Runtime C API loader via ctypes for Android (YTDLnis).

Loads libonnxruntime.so (e.g. from sherpa-onnx-core) directly so the plugin runs
without the PyPI onnxruntime Python binding. Function-table indices are verified
against ONNX Runtime 1.28.2's onnxruntime_c_api.h.
"""

from __future__ import annotations

import ctypes as C
import os
from typing import Any

import numpy as np

P = C.c_void_p
# OrtApi is append-only across ORT 1.x; highest index used (ReleaseSessionOptions=100) shipped in ORT 1.0.
API_VERSION = 1
INPUT_NAME = "x"
OUTPUT_NAME = "mask"

_LOG_ERROR = 3
_TENSOR_FLOAT = 1
_ARENA_ALLOCATOR = 1
_MEM_DEFAULT = 0

_IDX = {
    "GetErrorMessage": 2, "CreateEnv": 3, "CreateSession": 7, "Run": 9,
    "CreateSessionOptions": 10, "SetIntraOpNumThreads": 24, "CreateTensorWithDataAsOrtValue": 49,
    "GetTensorMutableData": 51, "CreateCpuMemoryInfo": 69, "ReleaseEnv": 92,
    "ReleaseStatus": 93, "ReleaseMemoryInfo": 94, "ReleaseSession": 95,
    "ReleaseValue": 96, "ReleaseSessionOptions": 100,
}

_INPUT_NAMES = (C.c_char_p * 1)(INPUT_NAME.encode())
_OUTPUT_NAMES = (C.c_char_p * 1)(OUTPUT_NAME.encode())


class _OrtApiBase(C.Structure):
    _fields_ = [
        ("GetApi", C.CFUNCTYPE(P, C.c_uint32)),
        ("GetVersionString", C.CFUNCTYPE(C.c_char_p)),
    ]


class Session:
    """ONNX Runtime session over the C API matching InferenceSession.run()."""

    def __init__(
        self,
        lib_path: str | os.PathLike[str],
        model_path: str | os.PathLike[str],
    ) -> None:
        self._closed = False
        self._env, self._opts, self._sess, self._mem = P(), P(), P(), P()

        lib = C.CDLL(os.fspath(lib_path))
        self._lib = lib
        lib.OrtGetApiBase.restype = C.POINTER(_OrtApiBase)
        base = lib.OrtGetApiBase().contents
        self.version = base.GetVersionString().decode(errors="replace")
        api = base.GetApi(API_VERSION)
        if not api:
            raise RuntimeError(
                f"ONNX Runtime {self.version} is too old (requires C API >= {API_VERSION})"
            )

        table = C.cast(api, C.POINTER(P))
        fn = lambda name, *args, res=P: C.CFUNCTYPE(res, *args)(table[_IDX[name]])

        self._msg = fn("GetErrorMessage", P, res=C.c_char_p)
        self._release_env = fn("ReleaseEnv", P, res=None)
        self._release_status = fn("ReleaseStatus", P, res=None)
        self._release_mem = fn("ReleaseMemoryInfo", P, res=None)
        self._release_sess = fn("ReleaseSession", P, res=None)
        self._release_value = fn("ReleaseValue", P, res=None)
        self._release_opts = fn("ReleaseSessionOptions", P, res=None)
        self._create_tensor = fn(
            "CreateTensorWithDataAsOrtValue",
            P, P, C.c_size_t, C.POINTER(C.c_int64), C.c_size_t, C.c_int, C.POINTER(P),
        )
        self._get_data = fn("GetTensorMutableData", P, C.POINTER(P))
        self._run = fn(
            "Run", P, P, C.POINTER(C.c_char_p), C.POINTER(P), C.c_size_t,
            C.POINTER(C.c_char_p), C.c_size_t, C.POINTER(P),
        )

        try:
            self._ok(fn("CreateEnv", C.c_int, C.c_char_p, C.POINTER(P))(
                _LOG_ERROR, b"musicless", C.byref(self._env)
            ))
            self._ok(fn("CreateSessionOptions", C.POINTER(P))(C.byref(self._opts)))
            # ORT picks 2 threads on a 4-core Mi Box 4 (6.0 s/window vs 3.95 s at 4); 6-8 on big.LITTLE phones are slower.
            self._ok(fn("SetIntraOpNumThreads", P, C.c_int)(self._opts, min(os.cpu_count() or 1, 4)))
            self._ok(fn("CreateSession", P, C.c_char_p, P, C.POINTER(P))(
                self._env, os.fsencode(os.fspath(model_path)), self._opts, C.byref(self._sess)
            ))
            self._ok(fn("CreateCpuMemoryInfo", C.c_int, C.c_int, C.POINTER(P))(
                _ARENA_ALLOCATOR, _MEM_DEFAULT, C.byref(self._mem)
            ))
        except BaseException:
            self.close()
            raise

    def _ok(self, status: int | None) -> None:
        if status:
            try:
                msg = self._msg(status).decode(errors="replace")
            finally:
                self._release_status(status)
            raise RuntimeError(msg)

    def run(self, _outputs: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
        if self._closed:
            raise RuntimeError("ONNX Runtime session is closed")
        x = np.ascontiguousarray(feeds[INPUT_NAME], np.float32)
        shape = (C.c_int64 * x.ndim)(*x.shape)
        inp, out = P(), P()
        self._ok(self._create_tensor(
            self._mem, x.ctypes.data, x.nbytes, shape, x.ndim, _TENSOR_FLOAT, C.byref(inp)
        ))
        try:
            self._ok(self._run(
                self._sess, None, _INPUT_NAMES, (P * 1)(inp), 1, _OUTPUT_NAMES, 1, C.byref(out)
            ))
            ptr = P()
            self._ok(self._get_data(out, C.byref(ptr)))
            # The vocal mask has the input's shape; copy before releasing out.
            return [np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_float)), shape=x.shape).copy()]
        finally:
            if inp:
                self._release_value(inp)
            if out:
                self._release_value(out)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr, releaser in (
            ("_mem", getattr(self, "_release_mem", None)),
            ("_sess", getattr(self, "_release_sess", None)),
            ("_opts", getattr(self, "_release_opts", None)),
            ("_env", getattr(self, "_release_env", None)),
        ):
            handle = getattr(self, attr, None)
            if handle and releaser is not None:
                setattr(self, attr, None)
                try:
                    releaser(handle)
                except Exception:
                    pass

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

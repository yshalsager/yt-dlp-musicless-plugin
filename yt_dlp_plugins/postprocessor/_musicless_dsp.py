"""Streaming port of the Musicless vocal separation DSP pipeline.

Ported from ieasybooks/musicless tests/reference.py (MIT License,
Copyright (c) 2026 الكتب المُيسّرة) at commit
8c66d98e84e75b7052a0a706510bc7cb1baed6a7.

Processes stereo 44.1 kHz audio one fixed-grid window at a time so memory stays
bounded regardless of media duration.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

RATE = 44100
N_FFT, HOP, BINS, FRAMES = 4096, 1024, 1024, 512
WINDOW = FRAMES * HOP  # 524288 samples (~11.89 s)
OVERLAP = 2 * HOP  # 2048 samples
STRIDE = WINDOW - OVERLAP  # 522240 samples
INPUT_RMS = 10 ** (-24 / 20)
MAX_INPUT_GAIN = 10 ** (30 / 20)

HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
RISE = (np.arange(OVERLAP) + 0.5) / OVERLAP
FALL = 1.0 - RISE

_INDEX = np.arange(FRAMES + 1)[:, None] * HOP + np.arange(N_FFT)[None, :]
_weight: np.ndarray | None = None


def stft(block: np.ndarray) -> np.ndarray:
    """(2, WINDOW) samples -> (2, FRAMES + 1, BINS) complex spectrum."""
    padded = np.pad(block, ((0, 0), (N_FFT // 2, N_FFT // 2)), mode="reflect")
    return np.fft.rfft(padded[:, _INDEX] * HANN, axis=-1)[..., :BINS]


def _istft_weight() -> np.ndarray:
    global _weight
    if _weight is None:
        weight = np.zeros(WINDOW + N_FFT, dtype=np.float64)
        hann_sq = HANN**2
        for f in range(FRAMES + 1):
            weight[f * HOP : f * HOP + N_FFT] += hann_sq
        w = weight[N_FFT // 2 : N_FFT // 2 + WINDOW]
        _weight = np.where(w > 1e-11, w, 1.0)
    return _weight


def istft(spec: np.ndarray) -> np.ndarray:
    """(2, FRAMES + 1, BINS) -> (2, WINDOW), overlap-added with window^2 normalization."""
    full = np.zeros(spec.shape[:-1] + (N_FFT // 2 + 1,), dtype=np.complex128)
    full[..., :BINS] = spec
    frames = np.fft.irfft(full, n=N_FFT, axis=-1) * HANN
    out = np.zeros((2, WINDOW + N_FFT), dtype=np.float64)
    for f in range(FRAMES + 1):
        out[:, f * HOP : f * HOP + N_FFT] += frames[:, f]
    return out[:, N_FFT // 2 : N_FFT // 2 + WINDOW] / _istft_weight()


def _find_sherpa_ort_lib() -> Path | None:
    """Locate libonnxruntime.so from sherpa-onnx-core without importing sherpa_onnx."""
    for entry in sys.path:
        if not entry:
            continue
        base = Path(entry)
        if not base.is_absolute():
            continue
        lib = base / "sherpa_onnx" / "lib" / "libonnxruntime.so"
        if lib.is_file():
            return lib
    return None


def load_session(model_path: str | os.PathLike[str]) -> Any:
    """Load the Musicless ONNX model via onnxruntime (desktop) or ctypes (Android)."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        lib_path = _find_sherpa_ort_lib()
        if lib_path is not None:
            from ._musicless_ort import Session

            return Session(lib_path, model_path)
        cause = None if isinstance(exc, ModuleNotFoundError) and exc.name == "onnxruntime" else exc
        raise RuntimeError(
            "ONNX Runtime is required for Musicless. "
            "Install 'yt-dlp-musicless[desktop]' or 'yt-dlp-musicless[android]'."
        ) from cause
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


class StreamingSeparator:
    """Fixed-grid streaming vocal separator matching reference.vocals()."""

    def __init__(
        self,
        session: Any,
        *,
        on_window: Callable[[int], None] | None = None,
    ) -> None:
        self._session = session
        self._on_window = on_window
        self._window_index = 0
        self._chunks: list[np.ndarray] = []
        self._buf_len = 0
        self._prev_tail: np.ndarray | None = None

    def _process_window(self, block: np.ndarray) -> np.ndarray:
        k = self._window_index
        if self._on_window is not None:
            self._on_window(k)
        spec = stft(block)
        gain = np.clip(
            INPUT_RMS / (np.sqrt((block**2).mean()) + 1e-9),
            1.0 / MAX_INPUT_GAIN,
            MAX_INPUT_GAIN,
        )
        magnitude = (np.abs(spec[:, None, :FRAMES]) * gain).astype(np.float32)
        mask = self._session.run(None, {"x": magnitude})[0][:, 0]
        # Last STFT frame reuses the previous frame's mask (512 model frames -> 513 STFT frames).
        mask = np.concatenate([mask, mask[:, -1:]], axis=1)
        y = istft(spec * mask)
        if k > 0:
            assert self._prev_tail is not None
            y[:, :OVERLAP] *= RISE
            y[:, :OVERLAP] += self._prev_tail
        y[:, -OVERLAP:] *= FALL
        self._prev_tail = y[:, STRIDE:].copy()
        self._window_index = k + 1
        return y

    def iter_feed(self, stereo_chunk: np.ndarray) -> Iterator[np.ndarray]:
        """Feed a (samples, 2) float chunk and yield finalized (samples, 2) float64 chunks."""
        arr = np.asarray(stereo_chunk, dtype=np.float64)
        if arr.size == 0:
            return
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected stereo audio of shape (samples, 2), got {arr.shape}")

        self._chunks.append(arr.T)
        self._buf_len += arr.shape[0]
        if self._buf_len < WINDOW:
            return

        buf = (
            np.concatenate(self._chunks, axis=1)
            if len(self._chunks) > 1
            else self._chunks[0]
        )
        self._chunks = []
        self._buf_len = 0
        total = buf.shape[1]
        offset = 0
        try:
            while total - offset >= WINDOW:
                block = buf[:, offset : offset + WINDOW]
                offset += STRIDE
                y = self._process_window(block)
                yield y[:, :STRIDE].T
        finally:
            if offset < total:
                # Copy only the final < WINDOW tail so the larger buffer can be freed.
                rem = buf[:, offset:].copy()
                self._chunks = [rem]
                self._buf_len = rem.shape[1]

    def iter_flush(self) -> Iterator[np.ndarray]:
        """Flush buffered tail samples at EOF, yielding remaining (samples, 2) float64 chunks."""
        if self._buf_len == 0:
            self._prev_tail = None
            return

        buf = (
            np.concatenate(self._chunks, axis=1)
            if len(self._chunks) > 1
            else self._chunks[0]
        )
        self._chunks = []
        self._buf_len = 0

        offset = 0
        total = buf.shape[1]
        while offset < total:
            rem = total - offset
            block = np.zeros((2, WINDOW), dtype=np.float64)
            take = min(rem, WINDOW)
            block[:, :take] = buf[:, offset : offset + take]
            y = self._process_window(block)
            if rem > STRIDE:
                yield y[:, :STRIDE].T
                offset += STRIDE
            else:
                yield y[:, :rem].T
                offset = total

        self._prev_tail = None

    def feed(self, stereo_chunk: np.ndarray) -> np.ndarray:
        """Feed a (samples, 2) chunk and return concatenated finalized samples."""
        parts = list(self.iter_feed(stereo_chunk))
        if not parts:
            return np.empty((0, 2), dtype=np.float64)
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def flush(self) -> np.ndarray:
        """Flush at EOF and return concatenated remaining samples."""
        parts = list(self.iter_flush())
        if not parts:
            return np.empty((0, 2), dtype=np.float64)
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

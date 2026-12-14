from __future__ import annotations

import numpy as np
import pytest

from tests import reference
from yt_dlp_plugins.postprocessor._musicless_dsp import (
    FALL,
    OVERLAP,
    RATE,
    RISE,
    STRIDE,
    WINDOW,
    StreamingSeparator,
    load_session,
)


class OnesMaskSession:
    """Fake ONNX session returning an all-ones vocal mask."""

    def run(self, output_names, inputs):
        mag = inputs["x"]
        assert mag.dtype == np.float32
        assert mag.shape == (2, 1, 512, 1024)
        return [np.ones_like(mag, dtype=np.float32)]


def _stream_in_chunks(audio: np.ndarray, session, chunk_sizes: list[int]) -> np.ndarray:
    sep = StreamingSeparator(session)
    parts: list[np.ndarray] = []
    pos = 0
    idx = 0
    n = audio.shape[0]
    while pos < n:
        size = chunk_sizes[idx % len(chunk_sizes)]
        idx += 1
        chunk = audio[pos : pos + size]
        pos += size
        out = sep.feed(chunk)
        if out.shape[0] > 0:
            parts.append(out)
    tail = sep.flush()
    if tail.shape[0] > 0:
        parts.append(tail)
    if not parts:
        return np.empty((0, 2), dtype=np.float64)
    return np.concatenate(parts, axis=0)


def test_crossfade_weights_sum_to_one():
    assert RISE.shape == (OVERLAP,)
    assert FALL.shape == (OVERLAP,)
    np.testing.assert_allclose(FALL + RISE, np.ones(OVERLAP), atol=1e-15, rtol=0)
    assert np.all(RISE > 0) and np.all(RISE < 1)
    assert np.all(FALL > 0) and np.all(FALL < 1)

    # Verify the accumulated envelope across 3 neighbouring windows is 1 over every overlap.
    n_windows = 3
    total = (n_windows - 1) * STRIDE + WINDOW
    env = np.zeros(total, dtype=np.float64)
    for k in range(n_windows):
        start = k * STRIDE
        w = np.ones(WINDOW, dtype=np.float64)
        if k > 0:
            w[:OVERLAP] *= RISE
        w[-OVERLAP:] *= FALL
        env[start : start + WINDOW] += w

    # Everywhere before the trailing fall of the final window must sum to exactly 1.
    np.testing.assert_allclose(env[: n_windows * STRIDE], 1.0, atol=1e-15, rtol=0)


def test_ones_mask_reproduces_bandlimited_input():
    # Smoothly bounded band-limited signal spanning 3 windows (~25 s) across 2 overlaps.
    # Frequencies stay well below the BINS=1024 (~11 kHz) STFT cutoff, and smooth fades
    # at start/end avoid step/slope discontinuities from reflect/zero padding.
    n = 2 * STRIDE + 100_000
    t = np.arange(n, dtype=np.float64) / RATE
    left = 0.4 * np.sin(2 * np.pi * 440.0 * t) + 0.25 * np.sin(2 * np.pi * 880.0 * t)
    right = 0.35 * np.cos(2 * np.pi * 330.0 * t) + 0.2 * np.sin(2 * np.pi * 660.0 * t)
    audio = np.stack([left, right], axis=1)
    fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(4096) / 4096))
    audio[:4096] *= fade[:, None]
    audio[-4096:] *= fade[::-1, None]

    session = OnesMaskSession()
    streamed = _stream_in_chunks(audio, session, [13_333, 65_536, 7_919, 300_000])

    assert streamed.shape == audio.shape
    max_err = float(np.max(np.abs(streamed - audio)))
    assert max_err < 1e-5, f"Expected max error < 1e-5, got {max_err}"

    # Also matches reference.vocals() identically (window 0 has no fade-in in reference.py).
    orig_session = reference._session
    try:
        reference._session = session
        ref_out = reference.vocals(audio)
    finally:
        reference._session = orig_session
    np.testing.assert_allclose(streamed, ref_out, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "length",
    [
        0,
        1024,
        STRIDE,
        STRIDE + 500,  # between STRIDE and WINDOW: triggers 2 windows during flush
        WINDOW,
        WINDOW + 777,
    ],
)
def test_streaming_matches_reference_edge_lengths(length: int):
    rng = np.random.default_rng(42 + length)
    audio = rng.standard_normal((length, 2)).astype(np.float32) * 0.2
    session = OnesMaskSession()

    streamed = _stream_in_chunks(audio, session, [500, 17_000, 123_456, 7])

    orig_session = reference._session
    try:
        reference._session = session
        ref_out = reference.vocals(audio)
    finally:
        reference._session = orig_session

    assert streamed.shape == ref_out.shape == (length, 2)
    if length > 0:
        np.testing.assert_allclose(streamed, ref_out, atol=1e-12, rtol=0)


@pytest.mark.model
def test_streaming_matches_reference_real_model(cached_model_path):
    # ~30 s synthetic stereo signal (tones + noise) fed in uneven chunk sizes.
    n = 30 * RATE
    t = np.arange(n, dtype=np.float64) / RATE
    rng = np.random.default_rng(2026)

    # Speech-like modulated tones + broadband noise.
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t)
    tones_l = env * (0.3 * np.sin(2 * np.pi * 220.0 * t) + 0.2 * np.sin(2 * np.pi * 880.0 * t))
    tones_r = env * (0.25 * np.sin(2 * np.pi * 330.0 * t) + 0.15 * np.sin(2 * np.pi * 1320.0 * t))
    noise = rng.standard_normal((n, 2)) * 0.05
    stereo = (np.stack([tones_l, tones_r], axis=1) + noise).astype(np.float32)

    ort_session = load_session(cached_model_path)
    chunk_sizes = [1, 13, 4096, 100_000, 7_777, 524_289, 31_337, 65_536]
    streamed = _stream_in_chunks(stereo, ort_session, chunk_sizes)

    orig_session = reference._session
    orig_model = reference.MODEL
    try:
        reference.MODEL = cached_model_path
        reference._session = ort_session
        expected = reference.vocals(stereo)
    finally:
        reference._session = orig_session
        reference.MODEL = orig_model

    assert streamed.shape == expected.shape == (n, 2)
    max_diff = float(np.max(np.abs(streamed - expected)))
    assert max_diff < 1e-4, f"Streaming vs reference max diff {max_diff} >= 1e-4"

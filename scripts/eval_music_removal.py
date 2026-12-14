#!/usr/bin/env python3
"""Music-removal evaluation script for yt-dlp-musicless.

Usage:
    uv run python scripts/eval_music_removal.py [--bbb /path/to/bbb.mp4] [--download-bbb]

Note on benchmarks:
    Exact parity with ieasybooks/musicless is already proven by tests/test_dsp.py
    (same SHA-256-pinned spleeter-2stems.onnx model, streaming output matches
    reference.py within 1e-4). This script runs sanity checks on synthetic voice/music
    mixes and inspects real clips such as Big Buck Bunny 60-90 s. Because the synthetic
    music is simple additive synthesis (no reverb or dense acoustic instruments), its
    music-only attenuation (~68 dB) is much higher than ieasybooks' ~43 dB average
    measured across 42 real Creative Commons tracks.

Synthetic voice/music generators are adapted from ieasybooks/musicless
tests/synth.py (MIT License, Copyright (c) 2026 الكتب المُيسّرة).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from yt_dlp_plugins.postprocessor._musicless_dsp import RATE, StreamingSeparator, load_session
from yt_dlp_plugins.postprocessor._musicless_models import ensure_model

_VOWELS = {
    "a": ((730, 1090, 2440), (90, 110, 160)),
    "e": ((530, 1840, 2480), (60, 100, 150)),
    "i": ((290, 2290, 3010), (50, 100, 160)),
    "o": ((570, 840, 2410), (70, 90, 150)),
    "u": ((320, 870, 2240), (50, 80, 140)),
}


def _synth_voice(seconds: float, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = int(seconds * RATE)
    out = np.zeros(total, dtype=np.float64)
    at = int(0.5 * RATE)
    vowels = list(_VOWELS.values())
    while at < total - RATE:
        words = int(rng.integers(4, 10))
        base = float(rng.uniform(105, 150))
        for word in range(words):
            for _ in range(int(rng.integers(1, 4))):
                if rng.random() < 0.3:
                    n = int(rng.uniform(0.06, 0.12) * RATE)
                    if at + n < total:
                        spec = np.fft.rfft(rng.standard_normal(n))
                        freq = np.fft.rfftfreq(n, 1 / RATE)
                        noise = np.fft.irfft(spec * np.exp(-(((freq - 5500) / 1500) ** 2)), n)
                        out[at : at + n] += noise / (np.abs(noise).max() + 1e-9) * 0.25 * np.hanning(n)
                    at += n
                n = int(rng.uniform(0.12, 0.28) * RATE)
                if at + n >= total:
                    break
                start = base * (1.0 - 0.25 * word / words) * float(rng.uniform(0.95, 1.15))
                end = start * float(rng.uniform(0.85, 1.05))
                f0 = np.linspace(start, end, n) * (1.0 + 0.01 * np.sin(2 * np.pi * 5.5 * np.arange(n) / RATE))
                phase = 2 * np.pi * np.cumsum(f0) / RATE
                formants, bws = vowels[int(rng.integers(0, len(vowels)))]
                syl = np.zeros(n, dtype=np.float64)
                for k in range(1, int(5000 / start)):
                    gain = sum(lvl / (1.0 + ((k * f0 - c) / w) ** 2) for lvl, c, w in zip((1.0, 0.6, 0.3), formants, bws))
                    syl += (k**-1.0) * gain * np.sin(k * phase)
                env = np.ones(n, dtype=np.float64)
                a, r = int(0.02 * RATE), int(0.05 * RATE)
                env[:a], env[-r:] = np.linspace(0, 1, a), np.linspace(1, 0, r)
                out[at : at + n] += syl * env
                at += n
            at += int(rng.uniform(0.05, 0.15) * RATE)
        at += int(rng.uniform(0.4, 0.9) * RATE)
    mono = out / (np.abs(out).max() + 1e-9)
    return np.stack([mono, mono], axis=1)


def _synth_music(seconds: float, seed: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = int(seconds * RATE)
    left, right = np.zeros(total, dtype=np.float64), np.zeros(total, dtype=np.float64)
    beat = 60.0 / 96.0
    chords = [(220.0, 277.18, 329.63), (164.81, 207.65, 246.94), (185.0, 220.0, 277.18), (146.83, 185.0, 220.0)]

    def note(freq: float, n: int, decay: float, harmonics: int = 8) -> np.ndarray:
        t = np.arange(n) / RATE
        y = np.zeros(n, dtype=np.float64)
        for k in range(1, harmonics + 1):
            f = k * freq * np.sqrt(1.0 + 0.0003 * k * k)
            if f > 9000:
                break
            y += (k**-1.4) * np.sin(2 * np.pi * f * t) * np.exp(-t * decay * (1.0 + 0.3 * k))
        return y * np.minimum(1.0, t / 0.005)

    for b in range(int(seconds / beat)):
        at = int(b * beat * RATE)
        n = min(int(1.6 * RATE), total - at)
        if n <= 0:
            break
        chord = chords[(b // 4) % len(chords)]
        for i, freq in enumerate(chord):
            tone = 0.22 * note(freq * 2, n, 2.5)
            left[at : at + n] += tone * (0.4 + 0.3 * i)
            right[at : at + n] += tone * (1.0 - 0.3 * i)
        if b % 2 == 0:
            bass = 0.35 * note(chord[0] / 2, n, 3.0, harmonics=3)
            left[at : at + n] += bass
            right[at : at + n] += bass
            klen = min(int(0.25 * RATE), total - at)
            t = np.arange(klen) / RATE
            kick = 0.6 * np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
            left[at : at + klen] += kick
            right[at : at + klen] += kick
        else:
            slen = min(int(0.18 * RATE), total - at)
            t = np.arange(slen) / RATE
            snare = (0.25 * rng.standard_normal(slen) + 0.2 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 25)
            left[at : at + slen] += snare
            right[at : at + slen] += snare
        for half in (0.0, 0.5):
            hat_at = at + int(half * beat * RATE)
            hlen = min(int(0.05 * RATE), total - hat_at)
            if hlen > 0:
                hat = np.diff(rng.standard_normal(hlen + 1)) * 0.06 * np.exp(-np.arange(hlen) / RATE * 80)
                left[hat_at : hat_at + hlen] += hat * 0.8
                right[hat_at : hat_at + hlen] += hat
    peak = max(float(np.abs(left).max()), float(np.abs(right).max())) + 1e-9
    return np.stack([left, right], axis=1) / peak


def rms_db(x: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(x**2) + 1e-12))


def sdr_db(est: np.ndarray, ref: np.ndarray) -> float:
    return float(10.0 * np.log10(np.sum(ref**2) / (np.sum((est - ref) ** 2) + 1e-12)))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.ravel(), b.ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def normalize_rms(x: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    return x * (10.0 ** (target_db / 20.0) / (np.sqrt(np.mean(x**2)) + 1e-12))


def separate_streaming(session: Any, stereo: np.ndarray) -> np.ndarray:
    sep = StreamingSeparator(session)
    return np.concatenate(list(sep.iter_feed(stereo)) + list(sep.iter_flush()), axis=0)


class _MaskRecorder:
    """Wraps an ORT session to record per-window masks without running inference twice."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self.masks: list[np.ndarray] = []

    def run(self, outputs: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
        res = self._session.run(outputs, feeds)
        self.masks.append(res[0])
        return res


class _MaskReplayer:
    """Replays recorded masks through StreamingSeparator onto an isolated stem."""

    def __init__(self, masks: list[np.ndarray]) -> None:
        self._iter = iter(masks)

    def run(self, _outputs: Any, _feeds: dict[str, Any]) -> list[np.ndarray]:
        return [next(self._iter)]


def evaluate_pair(session: Any, label: str, speech: np.ndarray, music: np.ndarray) -> str:
    n = min(len(speech), len(music))
    speech, music = normalize_rms(speech[:n]), normalize_rms(music[:n])
    music_out = separate_streaming(session, music)
    speech_out = separate_streaming(session, speech)

    frame = int(0.05 * RATE)
    nf = n // frame
    active = 10.0 * np.log10(np.mean(speech[: nf * frame].reshape(nf, frame, 2) ** 2, axis=(1, 2)) + 1e-12) > -45.0
    sample_active = np.repeat(active, frame)

    lines = [
        f"\n=== {label} ===",
        f"  Music-only attenuation : {rms_db(music) - rms_db(music_out):.2f} dB",
        f"  Speech-only level delta: {rms_db(speech_out) - rms_db(speech):+.2f} dB (corr={corr(speech_out, speech):.4f})",
        "  Mixes (music level relative to speech):",
        "    rel   | in SDR -> out SDR | resid(out-v) | music atten (all / speech / pause) | corr",
    ]
    for rel_db in (0, -10, -20):
        m = music * (10.0 ** (rel_db / 20.0))
        mix = speech + m
        recorder = _MaskRecorder(session)
        out = separate_streaming(recorder, mix)
        music_leak = separate_streaming(_MaskReplayer(recorder.masks), m)

        ma, ml = m[: len(sample_active)], music_leak[: len(sample_active)]
        att_speech = rms_db(ma[sample_active]) - rms_db(ml[sample_active])
        att_pause = rms_db(ma[~sample_active]) - rms_db(ml[~sample_active]) if np.any(~sample_active) else float("nan")
        lines.append(
            f"    {rel_db:+3d} dB | {sdr_db(mix, speech):5.2f} -> {sdr_db(out, speech):6.2f} dB "
            f"| {rms_db(out - speech):7.2f} dB   "
            f"| {rms_db(m) - rms_db(music_leak):5.2f} / {att_speech:5.2f} / {att_pause:5.2f} dB"
            f"            | {corr(out, speech):.4f}"
        )
    return "\n".join(lines)


def _decode_f32(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, "<f4").astype(np.float64).reshape(-1, 2)


def analyze_media_clip(session: Any, media_path: Path, start_s: float = 0.0) -> str:
    orig = _decode_f32(media_path)
    proc = separate_streaming(session, orig)
    n = min(len(orig), len(proc))
    orig, proc = orig[:n], proc[:n]

    lines = [
        f"\nMedia clip: {media_path.name} ({n / RATE:.1f}s)",
        f"  Overall: orig={rms_db(orig):.2f} dB, proc={rms_db(proc):.2f} dB, drop={rms_db(orig) - rms_db(proc):.2f} dB",
        "  Per-2s timeline:",
    ]
    step = 2 * RATE
    for i in range(0, n - step + 1, step):
        t0 = start_s + i / RATE
        da, db_ = rms_db(orig[i : i + step]), rms_db(proc[i : i + step])
        lines.append(f"    {t0:5.0f}-{t0 + 2:4.0f}s: orig={da:6.2f} dB  proc={db_:6.2f} dB  drop={da - db_:5.2f} dB")

    spec_a = np.abs(np.fft.rfft(orig.mean(axis=1))) ** 2
    spec_b = np.abs(np.fft.rfft(proc.mean(axis=1))) ** 2
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    lines.append("  Frequency bands:")
    for lo, hi in [(20, 150), (150, 400), (400, 1200), (1200, 3500), (3500, 8000), (8000, 11025), (11025, 22050)]:
        mask = (freqs >= lo) & (freqs < hi)
        ea, eb = float(10.0 * np.log10(np.mean(spec_a[mask]) + 1e-12)), float(10.0 * np.log10(np.mean(spec_b[mask]) + 1e-12))
        share = float(np.sum(spec_b[mask]) / (np.sum(spec_b) + 1e-12) * 100.0)
        lines.append(f"    {lo:5d}-{hi:5d} Hz: orig={ea:6.1f}  proc={eb:6.1f}  drop={ea - eb:5.1f} dB  (proc share: {share:5.1f}%)")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Musicless vocal separation quality.")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--no-say", action="store_true", help="Skip macOS 'say' speech check")
    parser.add_argument("--bbb", type=Path, help="Path to Big Buck Bunny 60-90s clip")
    parser.add_argument("--download-bbb", action="store_true", help="Download BBB 60-90s via yt-dlp")
    args = parser.parse_args()

    sess = load_session(ensure_model())
    print(evaluate_pair(sess, f"synth voice + synth music ({args.seconds:.0f}s, synthetic)", _synth_voice(args.seconds), _synth_music(args.seconds)))

    if not args.no_say and shutil.which("say"):
        text = (
            "Welcome to the Musicless evaluation test. This spoken passage measures how well "
            "vocal separation preserves natural human speech while removing background "
            "instrumental music. We mix this voice with music at zero, minus ten, and minus "
            "twenty decibels, checking residual music and speech quality across windows. "
            "Clear pauses between sentences also reveal how deeply background music is "
            "attenuated when nobody is speaking. Let us read one more sentence to span "
            "multiple separation windows with varied vowels and consonants."
        )
        with tempfile.TemporaryDirectory() as td:
            aiff = Path(td) / "speech.aiff"
            subprocess.run(["say", "-o", str(aiff), text], check=True)
            say_audio = _decode_f32(aiff)
        print(evaluate_pair(sess, f"macOS say speech + synth music ({len(say_audio)/RATE:.1f}s)", say_audio, _synth_music(len(say_audio) / RATE)))

    bbb_path = args.bbb
    with tempfile.TemporaryDirectory() as td:
        if args.download_bbb and bbb_path is None:
            bbb_path = Path(td) / "bbb_60_90.mp4"
            subprocess.run(
                [sys.executable, "-m", "yt_dlp", "-f", "18", "--download-sections", "*60-90", "-o", str(bbb_path), "https://www.youtube.com/watch?v=aqz-KE-bpKQ"],
                check=True,
            )
        if bbb_path is not None:
            print(analyze_media_clip(sess, bbb_path, start_s=60.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

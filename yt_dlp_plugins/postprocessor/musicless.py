"""yt-dlp postprocessor plugin that removes music and keeps voices via Musicless."""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
from yt_dlp.utils import PostProcessingError

from ._musicless_dsp import RATE, STRIDE, StreamingSeparator, load_session
from ._musicless_models import ensure_model

_CODEC_ENCODERS = {
    "aac": "aac",
    "opus": "libopus",
    "mp3": "libmp3lame",
    "vorbis": "libvorbis",
}

_FRAME_BYTES = 8  # 2 channels * float32 (4 bytes)
_READ_BYTES = 65536 * _FRAME_BYTES  # 512 KiB (~1.49 s at 44.1 kHz stereo)


def _parse_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _read_stderr(tmp_file: Any) -> str:
    tmp_file.seek(0)
    return tmp_file.read().decode("utf-8", errors="replace").strip()


class MusiclessPP(FFmpegPostProcessor):
    """Replace the audio track with Musicless-separated vocals, keeping video intact."""

    def __init__(self, downloader: Any = None) -> None:
        super().__init__(downloader)
        self._session: Any = None

    def _get_session(self) -> Any:
        if self._session is None:
            try:
                model_path = ensure_model(ydl=self._downloader, log=self.to_screen)
                self._session = load_session(model_path)
            except Exception as exc:
                raise PostProcessingError(f"Failed to initialize Musicless model: {exc}") from exc
        return self._session

    def _probe_audio(self, filepath: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        metadata = self.get_metadata_object(filepath)
        streams = metadata.get("streams") or []
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
        if not audio_streams:
            return None, metadata
        if len(audio_streams) > 1:
            self.to_screen(
                f"Found {len(audio_streams)} audio streams; keeping only the first audio stream"
            )
        return audio_streams[0], metadata

    def run(self, info: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
        filepath = info.get("filepath")
        if not filepath or not os.path.exists(filepath):
            return [], info

        audio_stream, metadata = self._probe_audio(filepath)
        if audio_stream is None:
            self.to_screen(f"No audio stream found in {filepath}; skipping")
            return [], info

        codec_name = (audio_stream.get("codec_name") or "").lower()
        encoder = _CODEC_ENCODERS.get(codec_name, "aac")

        streams = metadata.get("streams") or []
        has_video = any(s.get("codec_type") == "video" for s in streams)
        bitrate = _parse_positive_int(audio_stream.get("bit_rate"))
        if bitrate is None and not has_video:
            bitrate = _parse_positive_int((metadata.get("format") or {}).get("bit_rate"))

        duration = (
            _parse_positive_float(audio_stream.get("duration"))
            or _parse_positive_float((metadata.get("format") or {}).get("duration"))
            or _parse_positive_float(info.get("duration"))
        )
        total_windows = (
            max(1, math.ceil(round(duration * RATE) / STRIDE)) if duration is not None else None
        )

        session = self._get_session()

        src = Path(filepath)
        fd, tmp_str = tempfile.mkstemp(
            dir=src.parent,
            prefix=".musicless.",
            suffix=f".tmp{src.suffix}",
        )
        os.close(fd)
        tmp_path = Path(tmp_str)

        in_arg = self._ffmpeg_filename_argument(str(src))
        out_arg = self._ffmpeg_filename_argument(str(tmp_path))

        decode_cmd = [
            self.executable,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            in_arg,
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "pipe:1",
        ]

        encode_cmd = [
            self.executable,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            in_arg,
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-map",
            "0",
            "-map",
            "-0:a",
            # m4a chapter text tracks probe as data and the ipod muxer refuses them; -map_chapters rebuilds them
            "-map",
            "-0:d?",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-c:a",
            encoder,
        ]
        if bitrate is not None:
            encode_cmd.extend(["-b:a", str(bitrate)])
        encode_cmd.extend(["-map_metadata", "0", "-map_chapters", "0", out_arg])

        def on_window(idx: int) -> None:
            win_num = idx + 1
            if total_windows is not None:
                self.to_screen(f"Processing window {win_num}/{max(total_windows, win_num)}")
            else:
                self.to_screen(f"Processing window {win_num}")

        separator = StreamingSeparator(session, on_window=on_window)

        decode_proc: subprocess.Popen[bytes] | None = None
        encode_proc: subprocess.Popen[bytes] | None = None

        with contextlib.ExitStack() as stack:
            dec_err_file = stack.enter_context(tempfile.TemporaryFile())
            enc_err_file = stack.enter_context(tempfile.TemporaryFile())

            def _raise_encode_error(write_exc: OSError) -> None:
                assert encode_proc is not None and encode_proc.stdin is not None
                with contextlib.suppress(OSError):
                    encode_proc.stdin.close()
                try:
                    enc_rc = encode_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    encode_proc.kill()
                    enc_rc = encode_proc.wait()
                enc_stderr = _read_stderr(enc_err_file)
                raise PostProcessingError(
                    f"ffmpeg encode failed (exit {enc_rc}): {enc_stderr or write_exc}"
                ) from write_exc

            def _write_chunks(chunks: Any) -> None:
                assert encode_proc is not None and encode_proc.stdin is not None
                for out_chunk in chunks:
                    payload = np.ascontiguousarray(out_chunk, dtype="<f4").tobytes()
                    try:
                        encode_proc.stdin.write(payload)
                    except OSError as exc:
                        _raise_encode_error(exc)

            try:
                decode_proc = subprocess.Popen(
                    decode_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=dec_err_file,
                )
                encode_proc = subprocess.Popen(
                    encode_cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=enc_err_file,
                )
                assert decode_proc.stdout is not None and encode_proc.stdin is not None

                rem_bytes = b""
                while raw := decode_proc.stdout.read(_READ_BYTES):
                    if rem_bytes:
                        raw = rem_bytes + raw
                    valid = (len(raw) // _FRAME_BYTES) * _FRAME_BYTES
                    rem_bytes = raw[valid:]
                    if valid == 0:
                        continue
                    samples = np.frombuffer(raw, dtype="<f4", count=valid // 4).reshape(-1, 2)
                    _write_chunks(separator.iter_feed(samples))

                decode_proc.stdout.close()
                dec_rc = decode_proc.wait()
                if dec_rc != 0:
                    dec_stderr = _read_stderr(dec_err_file)
                    raise PostProcessingError(
                        f"ffmpeg decode failed (exit {dec_rc}): {dec_stderr or 'no details'}"
                    )
                if rem_bytes:
                    raise PostProcessingError(
                        f"ffmpeg decode ended mid-frame ({len(rem_bytes)} trailing bytes)"
                    )

                _write_chunks(separator.iter_flush())
                try:
                    encode_proc.stdin.close()
                except OSError as exc:
                    _raise_encode_error(exc)

                enc_rc = encode_proc.wait()
                if enc_rc != 0:
                    enc_stderr = _read_stderr(enc_err_file)
                    raise PostProcessingError(
                        f"ffmpeg encode failed (exit {enc_rc}): {enc_stderr or 'no details'}"
                    )

                with contextlib.suppress(OSError):
                    shutil.copymode(src, tmp_path)
                os.replace(tmp_path, src)
                return [], info
            except BaseException as exc:
                for proc in (decode_proc, encode_proc):
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                if encode_proc is not None and encode_proc.stdin is not None:
                    with contextlib.suppress(OSError):
                        encode_proc.stdin.close()
                if decode_proc is not None and decode_proc.stdout is not None:
                    with contextlib.suppress(OSError):
                        decode_proc.stdout.close()
                for proc in (decode_proc, encode_proc):
                    if proc is not None and proc.poll() is None:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                if isinstance(exc, PostProcessingError) or not isinstance(exc, Exception):
                    raise
                raise PostProcessingError(f"Musicless postprocessing failed: {exc}") from exc

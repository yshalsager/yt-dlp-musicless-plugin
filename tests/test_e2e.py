from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yt_dlp
from yt_dlp.utils import PostProcessingError

from tests.test_dsp import OnesMaskSession
from yt_dlp_plugins.postprocessor import musicless as musicless_mod
from yt_dlp_plugins.postprocessor.musicless import MusiclessPP


def _ffprobe(path: Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe",
            "-hide_banner",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-print_format",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(res.stdout)


def _video_md5(path: Path) -> str:
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v",
            "-c",
            "copy",
            "-f",
            "md5",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _duration(probe: dict) -> float:
    return float(probe["format"]["duration"])


def _audio_codec(probe: dict) -> str:
    for s in probe["streams"]:
        if s.get("codec_type") == "audio":
            return s["codec_name"]
    raise AssertionError("No audio stream found")


def _generate_fixture(path: Path, fmt: str, duration: int = 25) -> None:
    if fmt == "mp4":
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(path),
        ]
    elif fmt == "webm":
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-c:v",
            "libvpx-vp9",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            str(path),
        ]
    elif fmt == "mp3":
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(path),
        ]
    else:
        raise ValueError(fmt)
    subprocess.run(cmd, check=True)


@pytest.mark.model
@pytest.mark.parametrize(
    ("fmt", "expected_codec", "has_video"),
    [
        ("mp4", "aac", True),
        ("webm", "opus", True),
        ("mp3", "mp3", False),
    ],
)
def test_end_to_end_musicless_pp(
    tmp_path: Path,
    cached_model_path: Path,
    fmt: str,
    expected_codec: str,
    has_video: bool,
):
    media_path = tmp_path / f"sample.{fmt}"
    _generate_fixture(media_path, fmt, duration=25)

    before_probe = _ffprobe(media_path)
    before_dur = _duration(before_probe)
    assert _audio_codec(before_probe) == expected_codec
    before_vmd5 = _video_md5(media_path) if has_video else None

    with yt_dlp.YoutubeDL({"quiet": True, "cachedir": str(cached_model_path.parent.parent)}) as ydl:
        pp = MusiclessPP(ydl)
        files_to_delete, info = pp.run({"filepath": str(media_path), "duration": before_dur})

    assert files_to_delete == []
    assert info["filepath"] == str(media_path)
    assert media_path.exists()

    # No leftover .tmp files in the output directory.
    assert [p.name for p in tmp_path.iterdir()] == [media_path.name]

    after_probe = _ffprobe(media_path)
    after_dur = _duration(after_probe)
    assert abs(after_dur - before_dur) <= 0.1, f"Duration drifted: {before_dur} -> {after_dur}"
    assert _audio_codec(after_probe) == expected_codec
    if has_video:
        assert _video_md5(media_path) == before_vmd5


def test_video_only_file_is_skipped(tmp_path: Path):
    media_path = tmp_path / "video_only.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            str(media_path),
        ],
        check=True,
    )
    before_bytes = media_path.read_bytes()

    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        pp = MusiclessPP(ydl)
        files_to_delete, _ = pp.run({"filepath": str(media_path)})

    assert files_to_delete == []
    assert media_path.read_bytes() == before_bytes
    assert [p.name for p in tmp_path.iterdir()] == [media_path.name]


def test_failure_removes_tmp_and_preserves_original(tmp_path: Path):
    media_path = tmp_path / "sample.mp3"
    _generate_fixture(media_path, "mp3", duration=2)
    before_bytes = media_path.read_bytes()

    class FailingSession:
        def run(self, output_names, inputs):
            raise RuntimeError("boom during inference")

    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        pp = MusiclessPP(ydl)
        pp._session = FailingSession()
        with pytest.raises(PostProcessingError, match="boom during inference"):
            pp.run({"filepath": str(media_path)})

    assert media_path.read_bytes() == before_bytes
    assert [p.name for p in tmp_path.iterdir()] == [media_path.name]


def test_encode_failure_surfaces_encoder_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 15 s spans 2 windows so iter_feed writes mid-stream into a failing WebM/AAC muxer.
    media_path = tmp_path / "sample.webm"
    _generate_fixture(media_path, "webm", duration=15)
    before_bytes = media_path.read_bytes()

    monkeypatch.setitem(musicless_mod._CODEC_ENCODERS, "opus", "aac")

    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        pp = MusiclessPP(ydl)
        pp._session = OnesMaskSession()
        with pytest.raises(PostProcessingError, match="ffmpeg encode failed") as exc_info:
            pp.run({"filepath": str(media_path)})

    assert "ffmpeg decode failed" not in str(exc_info.value)
    assert media_path.read_bytes() == before_bytes
    assert [p.name for p in tmp_path.iterdir()] == [media_path.name]


def test_decode_failure_preserves_original_and_skips_flush(tmp_path: Path):
    media_path = tmp_path / "corrupt.mp3"
    media_path.write_bytes(b"not valid mp3 audio bytes" * 64)
    before_bytes = media_path.read_bytes()
    calls = 0

    class CountingSession:
        def run(self, output_names, inputs):
            nonlocal calls
            calls += 1
            return OnesMaskSession().run(output_names, inputs)

    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        pp = MusiclessPP(ydl)
        pp._session = CountingSession()
        pp.get_metadata_object = lambda _p, opts=[]: {
            "streams": [{"codec_type": "audio", "codec_name": "mp3", "bit_rate": "128000"}],
            "format": {"duration": "2.0"},
        }
        with pytest.raises(PostProcessingError, match="ffmpeg decode failed"):
            pp.run({"filepath": str(media_path)})

    assert calls == 0
    assert media_path.read_bytes() == before_bytes
    assert [p.name for p in tmp_path.iterdir()] == [media_path.name]


def test_m4a_with_chapters_and_cover(tmp_path: Path):
    # Shape of YTDLnis `-x --audio-format m4a --embed-thumbnail --embed-metadata` output:
    # aac + chapter text track (probes as a data stream) + attached cover.
    chapters = tmp_path / "chapters.txt"
    chapters.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=a\n")
    media_path = tmp_path / "sample.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2",
         "-i", str(chapters),
         "-f", "lavfi", "-i", "color=red:s=32x32:d=1",
         "-map", "0:a", "-map", "2:v", "-frames:v", "1", "-c:a", "aac", "-c:v", "mjpeg",
         "-disposition:v", "attached_pic", "-map_chapters", "1", str(media_path)],
        check=True,
    )  # fmt: skip
    chapters.unlink()
    assert {s["codec_type"] for s in _ffprobe(media_path)["streams"]} == {"audio", "data", "video"}

    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        pp = MusiclessPP(ydl)
        pp._session = OnesMaskSession()
        pp.run({"filepath": str(media_path)})

    after = _ffprobe(media_path)
    assert _audio_codec(after) == "aac"
    assert any(s.get("disposition", {}).get("attached_pic") for s in after["streams"])
    assert [p.name for p in tmp_path.iterdir()] == [media_path.name]

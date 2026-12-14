from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from yt_dlp.networking import Request

from yt_dlp_plugins.postprocessor._musicless_models import (
    MODEL_FILENAME,
    MODEL_ZIP_MEMBER,
    ModelVerificationError,
    ensure_model,
    get_cache_dir,
)


def _make_fake_release_zip(tmp_path: Path, payload: bytes) -> tuple[Path, str, str]:
    zip_path = tmp_path / "release.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(MODEL_ZIP_MEMBER, payload)
        zf.writestr("README.txt", b"extra file that should not be extracted")
    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    model_sha = hashlib.sha256(payload).hexdigest()
    return zip_path, zip_sha, model_sha


def test_ensure_model_downloads_extracts_and_removes_zip(tmp_path: Path):
    payload = b"fake-onnx-model-bytes-1234567890" * 100
    zip_path, zip_sha, model_sha = _make_fake_release_zip(tmp_path, payload)
    cache_dir = tmp_path / "cache"

    out = ensure_model(
        cache_dir=cache_dir,
        url=zip_path.as_uri(),
        zip_sha256=zip_sha,
        model_sha256=model_sha,
    )

    assert out == cache_dir / MODEL_FILENAME
    assert out.read_bytes() == payload
    # Only the extracted .onnx remains (no zip, no .tmp leftovers).
    assert sorted(p.name for p in cache_dir.iterdir()) == [MODEL_FILENAME]

    # Second call uses cache without touching the URL.
    out2 = ensure_model(
        cache_dir=cache_dir,
        url="file:///nonexistent/should-not-be-fetched.zip",
        zip_sha256=zip_sha,
        model_sha256=model_sha,
    )
    assert out2 == out


def test_ensure_model_zip_hash_mismatch_cleans_up(tmp_path: Path):
    payload = b"fake-onnx-payload"
    zip_path, _zip_sha, model_sha = _make_fake_release_zip(tmp_path, payload)
    cache_dir = tmp_path / "cache"

    with pytest.raises(ModelVerificationError, match="release zip failed SHA-256"):
        ensure_model(
            cache_dir=cache_dir,
            url=zip_path.as_uri(),
            zip_sha256="0" * 64,
            model_sha256=model_sha,
        )

    assert not (cache_dir / MODEL_FILENAME).exists()
    assert list(cache_dir.iterdir()) == []


def test_ensure_model_onnx_hash_mismatch_cleans_up(tmp_path: Path):
    payload = b"fake-onnx-payload"
    zip_path, zip_sha, _model_sha = _make_fake_release_zip(tmp_path, payload)
    cache_dir = tmp_path / "cache"

    with pytest.raises(ModelVerificationError, match="Extracted model.*failed SHA-256"):
        ensure_model(
            cache_dir=cache_dir,
            url=zip_path.as_uri(),
            zip_sha256=zip_sha,
            model_sha256="f" * 64,
        )

    assert not (cache_dir / MODEL_FILENAME).exists()
    assert list(cache_dir.iterdir()) == []


def test_ensure_model_corrupted_cached_file_removed(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    bad_file = cache_dir / MODEL_FILENAME
    bad_file.write_bytes(b"corrupted-model-data")

    with pytest.raises(ModelVerificationError, match="Cached model.*failed SHA-256"):
        ensure_model(cache_dir=cache_dir, model_sha256="a" * 64)

    assert not bad_file.exists()


def test_ensure_model_missing_zip_entry_cleans_up(tmp_path: Path):
    zip_path = tmp_path / "missing_member.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("other/file.txt", b"not the model")
    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    cache_dir = tmp_path / "cache"

    with pytest.raises(ModelVerificationError, match="does not contain expected entry"):
        ensure_model(
            cache_dir=cache_dir,
            url=zip_path.as_uri(),
            zip_sha256=zip_sha,
            model_sha256="0" * 64,
        )

    assert list(cache_dir.iterdir()) == []


def test_ensure_model_corrupt_zip_cleans_up(tmp_path: Path):
    bad_zip = tmp_path / "not_a_zip.zip"
    bad_zip.write_bytes(b"definitely not a zip archive")
    zip_sha = hashlib.sha256(bad_zip.read_bytes()).hexdigest()
    cache_dir = tmp_path / "cache"

    with pytest.raises(zipfile.BadZipFile):
        ensure_model(
            cache_dir=cache_dir,
            url=bad_zip.as_uri(),
            zip_sha256=zip_sha,
            model_sha256="0" * 64,
        )

    assert list(cache_dir.iterdir()) == []


def test_ensure_model_uses_ydl_urlopen(tmp_path: Path):
    payload = b"model-served-through-ydl-urlopen" * 50
    zip_path, zip_sha, model_sha = _make_fake_release_zip(tmp_path, payload)
    zip_bytes = zip_path.read_bytes()
    cache_dir = tmp_path / "cache"
    seen_requests: list[Request] = []

    class FakeYDL:
        params = {"cachedir": str(cache_dir)}

        def urlopen(self, req: Request):
            seen_requests.append(req)
            return io.BytesIO(zip_bytes)

    url = "https://example.invalid/musicless-1.1.3.zip"
    out = ensure_model(
        ydl=FakeYDL(),
        url=url,
        zip_sha256=zip_sha,
        model_sha256=model_sha,
    )

    assert len(seen_requests) == 1
    assert isinstance(seen_requests[0], Request)
    assert seen_requests[0].url == url
    assert out == cache_dir / "musicless" / MODEL_FILENAME
    assert out.read_bytes() == payload
    assert sorted(p.name for p in (cache_dir / "musicless").iterdir()) == [MODEL_FILENAME]


def test_get_cache_dir_prefers_ydl_params_and_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))

    ydl_custom = SimpleNamespace(params={"cachedir": str(tmp_path / "custom")})
    assert get_cache_dir(ydl_custom) == tmp_path / "custom" / "musicless"

    # --no-cache-dir sets cachedir=False; fall back to XDG_CACHE_HOME/yt-dlp/musicless.
    ydl_disabled = SimpleNamespace(params={"cachedir": False})
    assert get_cache_dir(ydl_disabled) == xdg / "yt-dlp" / "musicless"

    assert get_cache_dir(None) == xdg / "yt-dlp" / "musicless"

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert get_cache_dir(None) == Path.home() / ".cache" / "yt-dlp" / "musicless"

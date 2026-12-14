"""Download, verify, and cache the official Musicless ONNX model."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

MODEL_VERSION = "1.1.3"
MODEL_ZIP_URL = (
    "https://github.com/ieasybooks/musicless/releases/download/"
    f"v{MODEL_VERSION}/musicless-{MODEL_VERSION}.zip"
)
MODEL_ZIP_SHA256 = "fa022899aaa37bc5cb8bdba3a406f723f85b9c8f8b3f411ae1b070a87d533eb5"
MODEL_ZIP_MEMBER = "model/spleeter-2stems.onnx"
MODEL_FILENAME = "spleeter-2stems.onnx"
MODEL_SHA256 = "3dc5eaf764fc3c12daa4b69a295be426eb0870dbd400afe09c18d0f66e3a50de"

_CHUNK_SIZE = 1024 * 1024
_USER_AGENT = "yt-dlp-musicless/0.1.0"


class ModelVerificationError(RuntimeError):
    """Raised when a downloaded or cached model fails integrity verification."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def get_cache_dir(ydl: Any = None) -> Path:
    """Resolve the Musicless cache directory from yt-dlp's cache settings."""
    params = getattr(ydl, "params", None)
    cachedir = params.get("cachedir") if isinstance(params, dict) else None
    if isinstance(cachedir, (str, os.PathLike)) and str(cachedir):
        base = Path(cachedir).expanduser()
    else:
        cache_root = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
        base = Path(cache_root).expanduser() / "yt-dlp"
    return base / "musicless"


def _unlink_quiet(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _open_url(url: str, *, ydl: Any = None, timeout: float = 60.0) -> Any:
    headers = {"User-Agent": _USER_AGENT}
    if ydl is not None:
        from yt_dlp.networking import Request

        return ydl.urlopen(Request(url, headers=headers))
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def ensure_model(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    ydl: Any = None,
    url: str = MODEL_ZIP_URL,
    zip_sha256: str = MODEL_ZIP_SHA256,
    model_sha256: str = MODEL_SHA256,
    member: str = MODEL_ZIP_MEMBER,
    filename: str = MODEL_FILENAME,
    log: Callable[[str], None] | None = None,
    timeout: float = 60.0,
) -> Path:
    """Return the path to the verified cached ONNX model, downloading it if needed."""
    target_dir = Path(cache_dir).expanduser() if cache_dir is not None else get_cache_dir(ydl)
    target_path = target_dir / filename

    if target_path.exists():
        actual = sha256_file(target_path)
        if actual == model_sha256.lower():
            return target_path
        _unlink_quiet(target_path)
        raise ModelVerificationError(
            f"Cached model {target_path} failed SHA-256 verification "
            f"(expected {model_sha256}, got {actual}); removed corrupted file."
        )

    target_dir.mkdir(parents=True, exist_ok=True)

    zip_tmp: Path | None = None
    onnx_tmp: Path | None = None
    try:
        if log:
            log(f"Downloading Musicless model v{MODEL_VERSION} from {url}")

        zip_hasher = hashlib.sha256()
        with _open_url(url, ydl=ydl, timeout=timeout) as resp:
            fd, zip_tmp_str = tempfile.mkstemp(
                dir=target_dir, prefix=".musicless-zip-", suffix=".tmp"
            )
            with os.fdopen(fd, "wb") as out_f:
                zip_tmp = Path(zip_tmp_str)
                while chunk := resp.read(_CHUNK_SIZE):
                    out_f.write(chunk)
                    zip_hasher.update(chunk)

        actual_zip = zip_hasher.hexdigest()
        if actual_zip != zip_sha256.lower():
            raise ModelVerificationError(
                f"Musicless release zip failed SHA-256 verification "
                f"(expected {zip_sha256}, got {actual_zip})."
            )

        onnx_hasher = hashlib.sha256()
        with zipfile.ZipFile(zip_tmp) as zf:
            try:
                member_info = zf.getinfo(member)
            except KeyError as exc:
                raise ModelVerificationError(
                    f"Release archive does not contain expected entry {member!r}."
                ) from exc
            with zf.open(member_info) as src_f:
                fd, onnx_tmp_str = tempfile.mkstemp(
                    dir=target_dir, prefix=".musicless-onnx-", suffix=".tmp"
                )
                with os.fdopen(fd, "wb") as dst_f:
                    onnx_tmp = Path(onnx_tmp_str)
                    while chunk := src_f.read(_CHUNK_SIZE):
                        dst_f.write(chunk)
                        onnx_hasher.update(chunk)

        actual_model = onnx_hasher.hexdigest()
        if actual_model != model_sha256.lower():
            raise ModelVerificationError(
                f"Extracted model {member!r} failed SHA-256 verification "
                f"(expected {model_sha256}, got {actual_model})."
            )

        os.replace(onnx_tmp, target_path)
        onnx_tmp = None
        return target_path
    finally:
        _unlink_quiet(zip_tmp)
        _unlink_quiet(onnx_tmp)

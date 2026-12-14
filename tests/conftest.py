from __future__ import annotations

import urllib.error
from pathlib import Path

import pytest

from yt_dlp_plugins.postprocessor._musicless_models import ensure_model


@pytest.fixture(scope="session")
def cached_model_path() -> Path:
    """Download once into the yt-dlp cache dir; skip cleanly if offline."""
    try:
        return ensure_model()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        pytest.skip(f"Offline or unable to download Musicless model: {exc}")

# yt-dlp-musicless

A [yt-dlp](https://github.com/yt-dlp/yt-dlp) postprocessor plugin that removes background music and keeps voices using the [Musicless](https://github.com/ieasybooks/musicless) vocal separation pipeline (Spleeter 2-stem ONNX model), keeping the original video stream untouched.

[![PyPI version](https://img.shields.io/pypi/v/yt-dlp-musicless.svg)](https://pypi.org/project/yt-dlp-musicless/)
[![GitHub release](https://img.shields.io/github/release/yshalsager/yt-dlp-musicless-plugin.svg)](https://github.com/yshalsager/yt-dlp-musicless-plugin/releases/)
[![GitHub Downloads](https://img.shields.io/github/downloads/yshalsager/yt-dlp-musicless-plugin/total.svg)](https://github.com/yshalsager/yt-dlp-musicless-plugin/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/yshalsager/yt-dlp-musicless-plugin/python.yml?branch=master)](https://github.com/yshalsager/yt-dlp-musicless-plugin/actions/workflows/python.yml)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/GitHub-Sponsor-EA4AAA?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/yshalsager)

## Installation

Requires Python 3.10+ and `ffmpeg`/`ffprobe` on your `PATH`.

```bash
pip install "yt-dlp-musicless[desktop]"
```

Or run directly from a checkout with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run yt-dlp --plugin-dirs . --use-postprocessor Musicless "<url>"
```

## Usage

Enable the postprocessor with `--use-postprocessor Musicless`:

```bash
yt-dlp --use-postprocessor Musicless "<url>"
```

When extracting audio with `-x` (e.g. `-x --audio-format mp3`), plugin postprocessors run before `FFmpegExtractAudio` by default (`when=post_process`). Pass `when=after_move` to separate vocals after extraction instead:

```bash
yt-dlp -x --audio-format mp3 --use-postprocessor Musicless:when=after_move "<url>"
```

On first run, the plugin downloads and SHA-256 verifies `spleeter-2stems.onnx` (~39 MB) from the official [ieasybooks/musicless](https://github.com/ieasybooks/musicless) release into yt-dlp's cache directory (`~/.cache/yt-dlp/musicless/`).

## Android / YTDLnis

Verified on Android 14 (Galaxy A52s) with YTDLnis's bundled Python 3.14. In YTDLnis (**More → Terminal**), install with the `android` extra (which pulls `sherpa-onnx-core` for `libonnxruntime.so`) and our `android_24` NumPy wheel:

```bash
# The plugin comes from PyPI; --find-links supplies the Android NumPy wheel from the release:
pip install --find-links https://github.com/yshalsager/yt-dlp-musicless-plugin/releases/expanded_assets/v0.1.0 "yt-dlp-musicless[android]"

# Manual fallback (download the NumPy wheel for your ABI and the plugin wheel first):
pip install numpy-2.5.5-cp314-cp314-android_24_<abi>.whl
pip install "yt_dlp_musicless-0.1.0-py3-none-any.whl[android]"
```

Enable it per download via **Add extra commands** in the download sheet, or save it as a command template:

```text
--use-postprocessor Musicless:when=after_move
```

- **Choosing an ABI:** `arm64_v8a` for most phones, `armeabi_v7a` for older 32-bit phones/TVs, `x86_64` for emulators/ChromeOS.
- **Why `when=after_move`:** the default `when=post_process` runs before audio extraction and re-encodes twice.
- **App downloads work:** pip-installed plugins are picked up by downloads started from the YTDLnis UI, not just the terminal.
- **Model cache (~39 MB, downloaded once per context):** terminal runs cache under `Download/YTDLnis/Terminal/.cache/yt-dlp/musicless/`, while app downloads cache under `Android/data/com.deniscerri.ytdl/files/downloads/yt-dlp/musicless/`.
- **After YTDLnis updates its Python package, run the install again:** pip installs into that package's folder, and an update replaces the folder.
- **Performance:** ~0.8 s per 11.8 s window on a Galaxy A52s (arm64, ~15× real time); ~6.6 s per window on a Mi Box 4 (armeabi-v7a, ~1.8× real time).

## Releasing

1. Bump `version` in `pyproject.toml` and the tag in the Android `--find-links` URL above.
2. Commit, then tag and push: `git tag vX.Y.Z && git push origin master vX.Y.Z`.

The `Publish` workflow fails if the tag and version differ. It runs the tests, builds the Android NumPy wheels, publishes the plugin to PyPI through trusted publishing, and creates the GitHub Release with all wheels and `SHA256SUMS`.

## Credits & License

- MIT License — see [LICENSE](LICENSE).
- Powered by [Musicless](https://github.com/ieasybooks/musicless) (MIT), [Spleeter](https://github.com/deezer/spleeter) (MIT), and [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) — see [NOTICE](NOTICE).

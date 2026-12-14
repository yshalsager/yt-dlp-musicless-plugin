# yt-dlp Musicless plugin: research and plan

Goal: a yt-dlp **postprocessor plugin** that removes music from downloaded audio/video
(keeps voices) with the same method as [ieasybooks/musicless](https://github.com/ieasybooks/musicless)
and [NewTube Musicless](https://github.com/yshalsager/newtube-musicless/blob/musicless/docs/musicless/HANDOFF.md),
and that also runs inside [YTDLnis](https://github.com/deniscerri/ytdlnis) on Android
(Python from [ytdlnis-packages](https://github.com/deniscerri/ytdlnis-packages)).

## What was found (Dec 2026)

### The method (ieasybooks/musicless)

- Spleeter 2-stem (Deezer, MIT), as exported to ONNX by sherpa-onnx
  (`sherpa-onnx-spleeter-2stems.tar.bz2`, sha256 `e26401d9…`): two U-Nets, `vocals` (v) and
  `accompaniment` (a), input `(2, 1, 512, 1024)` magnitudes.
- Musicless changes vs. Spleeter: mask `v / (v + 2a)` instead of `v² / (v² + a²)`, and each window
  is shown to the model at -24 dBFS RMS (gain clamped ±30 dB), the mask applied to the original level.
  Measured: 1.2–2 dB more music removed under speech, PESQ +0.2.
- Fixed grid from t=0: windows of 524288 samples (512 frames × hop 1024, 44.1 kHz, n_fft 4096,
  periodic Hann, reflect pad), stride 522240, linear crossfade over 2048 samples.
- **`tests/reference.py` in ieasybooks/musicless is already the whole offline algorithm in 84 lines
  of numpy + onnxruntime** (MIT). The plugin's core is a streaming port of that file.

### Models

- **Official upstream, the exact model the extension runs:** ieasybooks' GitHub release
  `musicless-<ver>.zip` contains `model/spleeter-2stems.onnx` (39.4 MB; built by their
  `build_model.py`: both nets merged, outputs the mask directly). In v1.1.3 its sha256 is
  `3dc5eaf764fc3c12daa4b69a295be426eb0870dbd400afe09c18d0f66e3a50de`, equal to the pin in their
  `tools/dependencies.json`; the zip itself is `fa022899…` in the release's `SHA256SUMS`, with a GitHub
  attestation.
- The plugin downloads that zip once (pinned tag + zip sha256), extracts only the model, checks the
  model hash, and caches it. Then `reference.py` runs unchanged: one session, `run(None, {"x": mag})`
  returns the mask. Upgrading = bumping the tag and two hashes.
- NewTube's `musicless-models-v1` (`vocals.onnx` + `accompaniment.onnx`, mask in Java) is the same
  model: same sherpa source, same fp16 weights, same mask and -24 dBFS gain. Checked with onnxruntime
  on random and speech-like input: mask mean |diff| ≈ 5e-6–6e-5, max 0.002 (float op-order noise,
  inaudible). Not used, so the plugin follows ieasybooks' releases directly. (sherpa-onnx's fp32
  tarball, 74.7 MB, is not used either.)

### yt-dlp plugin contract

- File `yt_dlp_plugins/postprocessor/musicless.py`, class `MusiclessPP(FFmpegPostProcessor)`,
  enabled with `--use-postprocessor Musicless[:when=...]`.
- Installs via pip (namespace package), a `.zip` in `~/.config/yt-dlp/plugins/`, or `--plugin-dirs`.
  Plugin module filenames must be unique across packages; helper modules start with `_`.

### YTDLnis / ytdlnis-packages

- Python is **3.14, built with termux** (`scripts/build_python.sh`), bundles only pycryptodomex,
  brotli, cffi/curl-cffi (arm64) and pure-python deps; **pip is included and works**.
- Android-tagged wheels already work: it ships `curl_cffi-…-cp314-cp314-android_24_arm64_v8a.whl`,
  and libpython keeps its plain name so pip-installed native wheels link.
- YTDLnis bundles its own plugins in `app/src/main/assets/yt_dlp_plugins/<name>/yt_dlp_plugins/…`
  (dearrow, burnsubs, lyrics…) and always passes `--plugin-dirs`; enables them with
  `--use-postprocessor`. It already pip-installs a plugin at runtime
  (`BgUtilsPoTokenGeneratorUtil`: `-m pip install -U bgutil-ytdlp-pot-provider`).
- Per-download **"extra commands"** and a **terminal** with `pip` exist, so a user can try the
  plugin with no app change.

### Android runtime availability (the hard part)

| Package | Android cp314 wheel? | Notes |
|:--|:--|:--|
| `onnxruntime` | **no** (PyPI has manylinux only; termux has the C lib, no Python binding) | |
| `sherpa-onnx` 2.0.4 | **yes**: arm64-v8a, armeabi-v7a, x86_64 (no x86) | `sherpa-onnx-core` bundles `libonnxruntime.so` (22 MB) + C API; ≈19 MB download |
| `numpy` | **not on PyPI**. GitHub search: only [canestudios/numpy-android-wheels](https://github.com/canestudios/numpy-android-wheels) (MIT recipe, created 2026-12-06, 0 stars): numpy 2.5.5 cp314 `android_26` arm64 + x86_64, cibuildwheel, fallback BLAS. Also numpy nightlies (`2.7.0.dev0`, arm64/x86_64). | Nobody builds armeabi-v7a: official CPython on Android (and so cibuildwheel) is 64-bit only. termux `python-numpy` 2.5.5 builds for every arch. |

- numpy is needed on every path (a pure-Python STFT is not viable).
- sherpa-onnx's Python API only exposes whole Spleeter separation with **Spleeter's own mask**, not
  the raw model outputs, so it is **not** used as a separator. But its `sherpa-onnx-core` wheel ships a
  stock `libonnxruntime.so` (ORT **1.28.2**, exports `OrtGetApiBase`): loaded with `ctypes`, it runs the
  two models exactly as the browser extension (ORT Web) and NewTube (ORT Android) do.
- YTDLnis' package list is hard-coded (Python, FFmpeg, Node, Deno, Aria2c), so a third-party helper
  APK is not possible. **We ship our plugin ourselves** (no upstream PRs): users install it with pip in
  YTDLnis' terminal and enable it with an extra command.

## Design

```
yt-dlp download ──▶ MusiclessPP.run(info)
   ffmpeg -i in -map 0:a:0 -f f32le -ac 2 -ar 44100 pipe:1      (decode; ffmpeg resamples)
      ──▶ windows on the fixed grid (one window in memory + overlap)
          ──▶ backend: mask per window ──▶ iSTFT, crossfade
      ──▶ ffmpeg -i in -f f32le -ar 44100 -ac 2 -i pipe:0
                 -map 0 -map -0:a -map 1:a -c copy -c:a <encoder for original codec>
                 -map_metadata 0 -map_chapters 0  tmp ──▶ replace in
```

- Two pipes, bounded memory (a few MB of numpy), video stream copied untouched.
- Re-encode with the original audio codec (aac→`aac`, opus→`libopus`, mp3→`libmp3lame`,
  vorbis→`libvorbis`) at the original bitrate; container unchanged.
- v1: first audio stream only; other audio tracks are dropped (logged).
- Checked in M1: with the default `when=post_process`, Musicless runs **before** FFmpegExtractAudio
  (`-x`), so audio is re-encoded twice. Use `--use-postprocessor Musicless:when=after_move` (README);
  YTDLnis should pass the same, as its ContainerTags plugin does.
- The model download goes through `ydl.urlopen`, so `--proxy` and yt-dlp's certificate handling apply.

Files:

| File | Job |
|:--|:--|
| `yt_dlp_plugins/postprocessor/musicless.py` | `MusiclessPP`: ffprobe, the two ffmpeg pipes, progress (`self.to_screen`), atomic replace |
| `yt_dlp_plugins/postprocessor/_musicless_dsp.py` | streaming port of `reference.py`: grid, gain, STFT/iSTFT, crossfade; `load_session` (onnxruntime) |
| `yt_dlp_plugins/postprocessor/_musicless_models.py` | download ieasybooks' release zip, extract `model/spleeter-2stems.onnx`, verify both hashes, cache under yt-dlp's cache dir |
| `yt_dlp_plugins/postprocessor/_musicless_ort.py` | ctypes loader for Android (below; M2) |

One method everywhere: Musicless as is (grid, -24 dBFS gain, `(v + ε/2) / (v + 2a + ε)` mask,
crossfade), numpy for the DSP, ONNX Runtime for ieasybooks' merged model (mask computed inside it). Only how ORT is loaded differs:

1. **Desktop / CI:** `import onnxruntime` (PyPI wheels).
2. **Android / YTDLnis:** no ORT Python wheel exists, so a ~80-line `ctypes` shim
   (`_musicless_ort.py`) over the ORT C API (`OrtGetApiBase` → `CreateEnv`, `CreateSession`,
   `CreateTensorWithDataAsOrtValue`, `Run`, `GetTensorMutableData`, `Release*`) with the same
   `run(None, {"x": ...})` call as `ort.InferenceSession`. The library comes from the
   `sherpa-onnx-core` wheel (only its `libonnxruntime.so` is used). The C API is append-only and
   versioned, so pin the API version to 1.28's and check at load.

Golden test: both loaders give the same mask as `reference.py` (float tolerance). The model file is
ieasybooks' own, so results match the extension.

Packaging: `pyproject.toml` (hatchling), name `yt-dlp-musicless`, deps `numpy`; extras
`[desktop]` → `onnxruntime`, `[android]` → `sherpa-onnx-core` (no `sherpa-onnx` Python package
needed). Also a release `.zip` for drop-in plugin dirs.
License MIT (ported from ieasybooks' MIT reference, not NewTube's Java). Ship NOTICE crediting
Musicless (MIT), Spleeter (MIT), sherpa-onnx (Apache-2.0), ONNX Runtime (MIT).

## Milestones

**M0 — Android spike. Done: go** (2026-12-13, Galaxy A52s, Android 14, YTDLnis with yt-dlp nightly
2026.12.12, ffmpeg 7.0.1, Python 3.14.6). Driven over adb: the app can't read files adb pushes to
shared storage, so scripts were served from the Mac through `adb reverse` and run from YTDLnis' terminal.
- pip tags: `sys.platform == "android"`, tags `cp314-cp314-android_24_arm64_v8a` and lower only.
  **A wheel tagged `android_26` (canestudios numpy) is refused by pip**; it works when unzipped into
  site-packages. Our numpy wheels must be tagged `android_24` or lower.
- `pip install sherpa-onnx-core==2.0.4` works (android_24 wheel, 11.2 MB, 10 s).
- canestudios numpy 2.5.5 imports and runs (links `libpython3.14.so`, bundles its own `libc++_shared`);
  rfft of one window 0.08 s.
- `ctypes` loads sherpa-onnx-core's `libonnxruntime.so` (ORT 1.28.2) from the app's data dir;
  `GetApi(24…28)` works. A minimal ctypes session (scratch spike, not committed) gives the same mask
  as desktop onnxruntime (identical on the Mac; on the phone the mask sum differs by 2e-7 relative).
- Speed: model 0.38 s/window, full pipeline 0.78 s/window (≈15× real time; a 1 h video ≈ 4 min).
- HTTPS from YTDLnis' Python to GitHub works; the plugin's model download through `ydl.urlopen` worked.
- End to end in the YTDLnis terminal: pip-installed plugin is discovered from site-packages
  (`Post-Processor Plugins: MusiclessPP`), `-f 18 --use-postprocessor Musicless:when=after_move` exits 0;
  video stream bit-identical to an unprocessed download, same duration, AAC at the same bitrate.
  (onnxruntime was a spike-only stand-in over the ctypes session, removed afterwards.)
- Gotchas: `subprocess(..., shell=True)` fails (looks for termux's `/data/data/com.termux/.../sh`), so
  never use a shell; in the terminal `HOME` is `Download/YTDLnis/Terminal`, so yt-dlp's cache (and the
  39 MB model) lands in shared storage at `.cache/yt-dlp/musicless/`, while app-started downloads
  cache it under `Android/data/com.deniscerri.ytdl/files/downloads/yt-dlp/musicless/` (checked in M3).

**M1 — core + desktop. Done** (commits `e7d325e`…`ab95681`, 24 tests; 0.41 s/window on the dev Mac; reviewed with ponytail-review and all 10 findings fixed). `_musicless_dsp.py`, `_musicless_models.py`, `MusiclessPP`, onnxruntime loader.
Tests: crossfade weights sum to 1; mask≡1 reproduces input; streaming output equals `reference.py`
on a synthetic signal fed in uneven chunks; MP4/WebM/MP3 keep duration, codec and video packets;
encoder/decoder failures and bad zips leave no temp file and the original untouched; download via
`ydl.urlopen`. Real run on YouTube `jNQXAC9IVRw` passed.

**M2 — ctypes loader. Done, verified on desktop and phone.** `_musicless_ort.py` (ctypes C API session with status/handle cleanup);
`load_session` uses `onnxruntime` when importable, else sherpa-onnx-core's `libonnxruntime.so`.
Golden tests pass on desktop against PyPI onnxruntime (`capi/libonnxruntime.<ver>.dylib`/`.so`).
Phone (A52s, YTDLnis terminal, no `onnxruntime` package): pip-installed wheel, `-f 18
--use-postprocessor Musicless:when=after_move` on `jNQXAC9IVRw` and on 30 s of Big Buck Bunny
(`--download-sections '*60-90'`) both exit 0, video bit-identical to unprocessed downloads. The phone's
output matches the desktop plugin's on the same file (same volume, correlation 0.9997 after AAC).
Open: Big Buck Bunny (music plus animal sounds) only drops 10 dB, on desktop too, so that is the
method on this clip, not Android; measure music removal on a clean music-only and a speech-over-music clip.

**M3 — YTDLnis (our own distribution). Done locally + arm64 verified on phone** (commits `921258b`…`9d35df4`, plus `aae49df`).
- **Build & checker:** `scripts/build_numpy_android.sh` builds `numpy-2.5.5-cp314-cp314-android_24_{arm64_v8a,armeabi_v7a,x86_64}.whl` (x86 skipped: no `sherpa-onnx-core` wheel) using `ghcr.io/termux/package-builder` pinned by sha256 digest at ytdlnis-packages' `termux-packages` ref (`8782a533…`), Android NDK r29, fallback BLAS/LAPACK (`-Dblas=none -Dlapack=none`), 16 KiB 64-bit alignment, vendored `libc++_shared`, and deterministic zip timestamps. `scripts/check_android_wheel.py` verifies ELF arch, 16 KiB alignment/congruence, `DT_RUNPATH` (rejecting `DT_RPATH`), vendored `DT_SONAME`, tag/filename match, and `RECORD` integrity on all three wheels. Note: builds are not fully bit-reproducible across runs because `libc++_shared.so` comes from Termux's live apt repo (its hash changed on `arm64_v8a` between builds: `e09c2f45` → `c4c2fe5c`, while the other 920 files in the wheel were byte-identical).
- **Phone verification (Galaxy A52s, Android 14, YTDLnis):**
  - Both `arm64_v8a` builds (`f9ac8ce8…` and rebuilt `df802ee0…`) `pip install` directly on the phone; `numpy.fft.rfft` sum (`168419264.0`) matches desktop.
  - `-f 18 --use-postprocessor Musicless:when=after_move` on `jNQXAC9IVRw` exits 0 in ~35 s (~0.8 s/window, ~15× real time); video stream bit-identical, audio `-28.9 dB` like the M2 run, and both runs' audio are identical (difference `-91 dB`).
  - App-started downloads pick up pip-installed plugins and cache the ~39 MB model under `Android/data/com.deniscerri.ytdl/files/downloads/yt-dlp/musicless/` (separate from terminal's `Download/YTDLnis/Terminal/.cache/yt-dlp/musicless/`).
  - Found and fixed via the app: `.m4a` with chapters (QuickTime chapter text track probes as a data stream) failed in the `ipod` muxer; fixed by `-map -0:d?` in `aae49df` with a regression test.
- **Music-removal evaluation (`scripts/eval_music_removal.py`):** standalone script reusing `StreamingSeparator`. On synthetic voice + synthetic additive music (30 s) and macOS `say` + synthetic music (31 s), synthetic music-only attenuation is `67.6–67.7 dB` (expectedly higher on simple additive synthesis — not claimed to reproduce ieasybooks' `~43 dB` real-track average; parity with ieasybooks is proven by `tests/test_dsp.py` against `reference.py` with the pinned model), speech-only delta `-0.04..-0.05 dB` (`corr >= 0.9966`), and `0 dB` mix SDR improves `0 → 11.7..12.1 dB`. Big Buck Bunny `60–90 s` drops `9.70 dB` overall because `60–78 s` orchestral music is attenuated `35–66 dB` (median `50.8 dB`) while `82–88 s` vocal-like animal sounds are preserved (`88.5%` of remaining energy in `400–1200 Hz`), closing M2's open question.
- **README:** updated `README.md` with YTDLnis install (`--find-links <RELEASE_URL>` placeholder + manual wheel fallback), ABI guidance, `--use-postprocessor Musicless:when=after_move`, cache paths, and timing.
- **`armeabi-v7a`: verified on real hardware.** Xiaomi Mi Box 4 (Android 9, 32-bit-only `armeabi-v7a`, 4 cores) with YTDLnis 1.9.1.1 `armeabi-v7a` from GitHub (sha256 matches the release digest). In its terminal, `pip install` of our armv7 numpy wheel, then `pip install "yt_dlp_musicless-0.1.0-py3-none-any.whl[android]"`, which pulled `sherpa_onnx_core-2.0.4-py3-none-android_24_armeabi_v7a.whl` from PyPI. `yt-dlp -f 18 --use-postprocessor Musicless:when=after_move` on `jNQXAC9IVRw` exits 0, `Post-Processor Plugins: MusiclessPP`, model downloaded on first run; video bit-identical, audio -28.9 dB like the phone; TV vs phone audio differ by -68 dB RMS (correlation 0.99994: 32-bit float and AAC re-encode). Timing: the plugin cost ~8.5 s per 11.8 s window (model ~6 s: ORT's default used 2 of 4 cores; STFT+iSTFT ~2 s). Setting intra-op threads to `min(cpu_count, 4)` cut the model to 3.95 s (bit-identical mask) and the pipeline to ~6.6 s per window; on the A52s (4 big + 4 little cores) ORT's default already uses 4 (0.38 s), and 6 or 8 threads are slower (0.44, 0.48 s). Before that change: ~24 s of plugin time for the 19 s clip; yt-dlp alone takes 2 m 42 s on this box (quickjs JS challenge), 3 m 5 s with the plugin. Earlier the FFT sum `168419264.0` and a model window (mask sum within 7e-7 of desktop) were checked over adb with termux's arm python. Emulation on an x86_64 Linux build host had failed first (qemu-user vs bionic's `pid <= 65535` mutex limit, AppArmor, `personality()` EPERM).
- **Remaining after M3:** GitHub Actions wheel-build workflow + GitHub Release (needs a git remote, and replacing `<RELEASE_URL>` in `README.md`), and a runtime check of the `x86_64` wheel.

## Open questions

- armeabi-v7a speed: settled. NewTube already plays in real time on slow Android TVs with the same
  model on ORT, and the plugin works on downloaded files, so it doesn't even need real time (slower
  hardware only means a longer wait). numpy's FFT is C (pocketfft), so the STFT is no slower than
  NewTube's Java one.
- Fallback ORT source if sherpa-onnx-core's `libonnxruntime.so` fails to load: the official
  `onnxruntime-android` AAR from Maven Central (the one NewTube uses; 59 MB, all four ABIs incl. x86),
  extracting `jni/<abi>/libonnxruntime.so`. Bigger download, not pip-installable, so second choice.

# Third-Party Dependencies & Model Licenses

> Review all licenses carefully before redistributing binaries or bundles. Package metadata below was read from the local Python 3.13 environment used during development.

## Python Packages (`requirements.txt`)

| Package | Version | License (Metadata / Source) | Notes |
| --- | --- | --- | --- |
| `openwakeword` | `0.6.0` | Apache-2.0 (`OSI Approved :: Apache Software License`) | Bundles `hey_jarvis_v0.1` & `silero_vad` ONNX/TFLite files (see Model flag below). |
| `sounddevice` | `0.5.6` | MIT | PortAudio Python bindings for mic & speaker I/O. |
| `soundfile` | `0.14.0` | BSD-3-Clause | WAV/audio read/write (`libsndfile` LGPL/BSD runtime binary inside wheel on Windows). |
| `faster-whisper` | `1.2.1` | MIT | CTranslate2-based Whisper STT. |
| `ctranslate2` | `4.7.1` | MIT | Transitive dependency of `faster-whisper`. |
| `huggingface-hub` | `1.33.0` | Apache-2.0 | Transitive dependency for model hub cache/download. |
| `tokenizers` | `0.23.2` | Apache-2.0 | Transitive dependency of `faster-whisper`. |
| `av` | `18.1.1` | BSD-3-Clause | Transitive dependency of `faster-whisper` (bundles FFmpeg; verify FFmpeg LGPL/GPL build flags if redistributing binaries). |
| `onnxruntime` | `1.23.2` | MIT | CPU ONNX inference engine. |
| `numpy` | `2.2.6` | BSD-3-Clause (NumPy Developers) | Array math & cosine similarity. |
| `scipy` | `1.18.1` | BSD-3-Clause (SciPy Developers) | 80 Hz high-pass & resampling. |
| `scikit-learn` | `1.10.0` | BSD-3-Clause | Runtime dependency of `openwakeword`. |
| `joblib` | `1.6.0` | BSD-3-Clause | Runtime dependency of `scikit-learn`. |
| `threadpoolctl` | `3.8.0` | BSD-3-Clause | Runtime dependency of `scikit-learn`. |
| `cloudpickle` | `3.1.3` | BSD-3-Clause | Runtime dependency. |
| `narwhals` | `2.31.0` | MIT | Runtime dependency. |
| `requests` | `2.33.0` | Apache-2.0 | HTTP client. |
| `tqdm` | `4.67.3` | MPL-2.0 AND MIT | Progress bars. |
| `playwright` | `1.65.3` | Apache-2.0 | Edge browser automation (`channel='msedge'`). |
| `greenlet` | `3.5.6` | MIT AND PSF-2.0 | Playwright sync API fiber dependency. |
| `kokoro-onnx` | `0.6.1` | MIT (per bundled `dist-info/licenses/LICENSE`, `Copyright (c) 2025 github.com/thewh1teagle`; wheel `License` metadata field is UNSPECIFIED) | CPU ONNX wrapper for Kokoro-82M. |
| `dlinfo` | `2.0.0` | MIT | Shared library inspection helper. |
| `pathvalidate` | `3.3.1` | MIT | Filename sanitization helper. |
| `pytest` | `9.2.0` | MIT | Optional dev/test runner. |

## Flagged Optional Packages (GPL-3.0 / Grey Area)

Per project policy, these packages are **excluded** from the required core `requirements.txt` install, not bundled in this repository, and kept strictly optional:

| Package | Version | License Flag | Plain-Language Note |
| --- | --- | --- | --- |
| `piper-tts` | `1.9.1` | **GPL-3.0-or-later** (`COPYING` + `g2pW Apache-2.0`) | Optional fallback TTS engine only (`tts_engine="piper"`). |
| `phonemizer` | `3.6.0` | **GPL-3.0** | Optional phonemizer backend. |
| `espeakng-loader` | `0.2.4` | **UNSPECIFIED** wrapper loading **eSpeak NG (`GPL-3.0-or-later`)** | Used by `kokoro-onnx` / `phonemizer` when espeak shared library is loaded in-process. |

> **GPL / MIT Legal Grey Area Notice:** This repository is MIT-licensed and contains no GPL source code. However, importing GPL-3.0 Python packages (`piper-tts`, `phonemizer`) or loading GPL-3.0 native shared libraries (`espeakng-loader`) into the same Python process is a legal grey area regarding whether the combined runtime triggers GPL copyleft obligations if redistributed together. For personal local use, install optionally only if you accept GPL-3.0 terms; for commercial or bundled redistribution, replace or isolate those components via a separate subprocess / permissible phonemizer.

## Models & Runtime Artifacts (Downloaded Separately)

| Artifact | Upstream Source | License / Flag | Expected SHA-256 / Size |
| --- | --- | --- | --- |
| **OpenJarvis** | [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) (base `7eea87d17475d6078a6bea33a2e9fbc585961971`) | Apache-2.0 | Local install via official installer + `patches/openjarvis/` |
| `hey_jarvis_v0.1.onnx` (+ `silero_vad.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`) | Bundled inside `openwakeword==0.6.0` (`openwakeword/resources/models/`) | Package is Apache-2.0; **UNCLEAR / REVIEW**: pre-trained `hey_jarvis` wake-word model training data provenance & synthetic voice/trademark status (`Silero VAD` is MIT) | Bundled (`1.27 MB` / `1.81 MB`) |
| `kokoro-v1.0.onnx` & `voices-v1.0.bin` | `hexgrad/Kokoro-82M` / `thewh1teagle/kokoro-onnx` GitHub Releases (`model-files-v1.0`) | **Apache-2.0** (Kokoro-82M weights) | `kokoro-v1.0.onnx`: `beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a` (~310 MiB); `voices-v1.0.bin`: `bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d` (~27 MiB) |
| `faster-whisper-small.en` / `base` / `tiny` | `Systran/faster-whisper-*` on Hugging Face | **MIT** (OpenAI Whisper + CTranslate2 conversion) | Cached automatically by `faster-whisper` (~75–480 MB) |
| `Systran/faster-distil-whisper-small.en` (optional) | Hugging Face (`Systran/faster-distil-whisper-small.en`, commit `ef77d90526ccd62cde3808ee70626a01e5cf83e4`) | **MIT** | `model.bin`: `1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7` (~320 MB total) |
| Ollama models (`qwen3.5:4b`, `qwen3.5:9b`, `nomic-embed-text`) | Local Ollama library | Upstream model licenses (`Apache-2.0` for `qwen3.5` / `nomic-embed-text`; verify current Ollama library tags before commercial use) | `qwen3.5:4b` (~3.3 GB), `nomic-embed-text` (~274 MB) |

# Jarvis Voice Assistant (Local Windows Add-On)

A modular, fully local hands-free voice assistant, HUD web interface, and deterministic automation suite built as an **unofficial add-on** for [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) + [Ollama](https://ollama.com) on Windows 11.

> **Disclaimer & Attribution:**
> - This is an **unofficial add-on** and is **not affiliated with, endorsed by, or maintained by** the OpenJarvis authors or Stanford.
> - It does **not** include or use any Marvel logos, images, or character voices (`"Jarvis"` is simply a configurable assistant name matching the bundled `openWakeWord` trigger).
> - **Experimental software:** Built largely with AI coding agents, **not independently security audited**, and provided as-is under the MIT License with **no warranty — use at your own risk**. See [SECURITY.md](SECURITY.md) and [THIRD-PARTY.md](THIRD-PARTY.md) before running.



---

## Features
- **Hands-Free Voice + Conversation Mode:** `openWakeWord` (`hey_jarvis_v0.1`), live Windows default microphone auto-switching, `faster-whisper` CPU STT, follow-up listening (`12s` after questions, `6s` otherwise), stop/mute phrases, and Push-to-Talk (`Ctrl+Alt+Space`).
- **Low-Latency CPU TTS & Audio Cues:** Sentence-streamed `kokoro-onnx` CPU synthesis (`bm_daniel` English + Hindi Kokoro voices for Hindi translations) with static phrase caching, Windows SAPI fallback, synthesized UI cues, quiet-hours attenuation, and `<10 ms` speech interrupt (`Ctrl+Alt+X` / Esc / `Stop Now`).
- **Local HUD (`127.0.0.1:8765`):** Self-contained single-HTML dark interface (`ui/hud.html` & fallback `ui/index.html`) with live audio-reactive orb, CPU/RAM/GPU/VRAM/Temp gauges, `Authorization required` UI-only approval cards, `To-Do List`, `Browser tabs`, reminders, and typed command box (`Ctrl+K`).
- **Think Toggle & Web Lookup:** `voice_think: false` keeps everyday replies fast on `qwen3.5:4b`; `"think hard about this ..."` switches to `qwen3.5:9b` with capped thinking time; `"search the web for ..."` summarizes SSRF-checked pages using `tool_choice="none"`.
- **Multi-Tab Browsing & Site Shortcuts:** `"open example.com and news"`, `"search YouTube for ..."`, plus Playwright Edge multi-tab control (`new_tab`, `list`, `switch`, `close`, `back`, `refresh`, `summarize this tab`) via the included OpenJarvis patch.
- **Local Automations:** Saved routines (`open_urls`, apps, volume), persistent memory, timers & alarms, to-do list, local calendar + `.ics` export, append-only daily journal & end-of-day summary, idle scheduled routines, allowlisted read-only file helpers, Win+Left/Right window snapping, unit conversions, date math, stopwatch, Start Menu app discovery, and safe allowlisted backups (`jarvis_backup.py`).
- **Obsidian Vault Search:** Fast read-only FTS5 BM25 search (`?mode=ro`) plus optional hybrid semantic vector search (`jarvis_notes_embed.py`) via local `nomic-embed-text` into a separate SQLite sidecar.

## Hardware & Software Requirements
- **OS:** Windows 11 (normal non-admin PowerShell; Win32 helpers use standard Windows APIs & Edge).
- **Software:** Microsoft Edge installed, local [Ollama](https://ollama.com), and [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) (Python 3.13 `.venv`).
- **RAM / GPU (8 GB VRAM note):** Designed around a **16 GB RAM / 8 GB VRAM GPU** budget:
  - Loading `qwen3.5:4b` uses ~3.7–5.5 GB VRAM total on desktop, leaving **~2.4 GB VRAM free**.
  - Loading `qwen3.5:9b` for `"think hard"` fills nearly all 8 GB VRAM (~330 MiB free).
  - Therefore **STT (`faster-whisper`), TTS (`kokoro-onnx`), and wake word (`openwakeword`) stay on CPU**, and semantic note embeddings enforce a **`>= 1200 MiB` free VRAM guard** before calling Ollama `nomic-embed-text`.

## Honest Limitations
- **Mid-generation cancel:** `Stop Now` (`Ctrl+Alt+X` / Esc) silences local audio immediately and closes the voice HTTP wait, but unmodified OpenJarvis does not abort an in-flight Ollama generation on disconnect.
- **Normal browser tabs vs Jarvis tabs:** Tabs opened in your normal Windows default browser (`"open_site_mode": "default"`) cannot be listed or closed individually by Jarvis; live tab listing/switching/closing applies to Jarvis's Playwright Edge session.
- **No GPU Whisper out of the box on CUDA 13 drivers:** `ctranslate2==4.7.1` targets CUDA 12 runtime DLLs; CPU `int8` is the tested reliable path.
- **Echo & barge-in:** `barge_in_voice` defaults to `false` because speaker playback can trigger `"Hey Jarvis"` through open microphones; use headphones if enabling barge-in.
- **Small local model translations & briefings:** Translations from a 4B local model are only a rough guide. Reminders and scheduled routines only trigger while the voice assistant is open.
- **Experimental status:** Built iteratively with AI agents; review [SECURITY.md](SECURITY.md) before enabling optional features like `screen_look_enabled`, `obsidian_inbox_enabled`, or `news_enabled`.

---

## Step-by-Step Windows Install

### 1. Install OpenJarvis (Official Installer)
Follow the official [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) installation instructions so the backend and Python 3.13 `.venv` live under `%LOCALAPPDATA%\OpenJarvis\src` and `openjarvis-desktop` / Ollama are ready.

- **Tested upstream OpenJarvis base commit:** `7eea87d17475d6078a6bea33a2e9fbc585961971`

### 2. Clone This Repository & Apply the OpenJarvis Patch
```powershell
cd "$env:USERPROFILE\Desktop"
git clone https://github.com/Cipher-0017/Jarvis-Voice-Assistant.git Jarvis
```
To add approval-token protection, protected `~/.openjarvis` file rules, maximized Edge auto-relaunch, and Playwright multi-tab support to OpenJarvis:
```powershell
cd "$env:LOCALAPPDATA\OpenJarvis\src"
git apply "$env:USERPROFILE\Desktop\Jarvis\patches\openjarvis\openjarvis-local-modifications.patch"
```
See [patches/openjarvis/MODIFIED-FILES.md](patches/openjarvis/MODIFIED-FILES.md) for the full list of patched files (Apache-2.0 notice).

### 3. Install Pinned Python Dependencies
Install directly into OpenJarvis's `.venv` without running `uv sync` (which prunes packages not listed in OpenJarvis's `pyproject.toml`):
```powershell
cd "$env:LOCALAPPDATA\OpenJarvis\src"
uv pip install --python .venv\Scripts\python.exe -r "$env:USERPROFILE\Desktop\Jarvis\requirements.txt"
```
> **Important:** Always invoke OpenJarvis CLI with `uv run --no-sync` or `.venv\Scripts\jarvis.exe`, never plain `uv sync`.

### 4. Download Official Models & Verify Checksums
1. **Local LLM & Embeddings (via Ollama):**
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   # Optional for "think hard":
   ollama pull qwen3.5:9b
   ```
2. **Kokoro-82M Neural TTS (Apache-2.0 weights):**
   Create `models\` inside your cloned `Jarvis` folder and download `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the official `thewh1teagle/kokoro-onnx` `model-files-v1.0` GitHub release. Verify SHA-256 checksums before use:
   ```powershell
   Get-FileHash .\models\kokoro-v1.0.onnx -Algorithm SHA256
   # Expected: BEB0D1848DEE9A49DA392CC3DF26958D46CFA35D321EDF434F52949153F0DF3A
   Get-FileHash .\models\voices-v1.0.bin -Algorithm SHA256
   # Expected: BCA610B8308E8D99F32E6FE4197E7EC01679264EFED0CAC9140FE9C29F1FBF7D
   ```
3. **Speech-to-Text (`faster-whisper`):**
   Default `small.en` downloads automatically on first run from `Systran/faster-whisper-small.en` (Hugging Face). Optional distilled variant `Systran/faster-distil-whisper-small.en` (`model.bin` SHA-256 `1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7`).

### 5. Create Your Safe Config
Copy the safe template and customize personal fields (`address_as`, `weather_city`, optional `notes_vault_path`) in `voice_config.json` (which is gitignored):
```powershell
Copy-Item .\voice_config.example.json .\voice_config.json
```
*(Optionally inspect `scripts\Start-Jarvis.ps1` for launching Ollama + backend + desktop app cleanly with stale-PID verification.)*

### 6. Test, Start, and Stop
1. **Self-test:** Double-click `Test-Jarvis-Voice.cmd` (or run `.venv\Scripts\python.exe jarvis_voice.py --test-mode`).
2. **Start assistant + HUD:** Start the OpenJarvis backend (`jarvis.exe start`), then double-click `Start-Jarvis-Voice.cmd`.
3. **Stop cleanly:** Double-click `Stop-Jarvis-Voice.cmd` (stops only the tracked voice process tree via `voice.pid`).
4. **Optional semantic notes sidecar (read-only on `knowledge.db`):**
   ```powershell
   & "$env:LOCALAPPDATA\OpenJarvis\src\.venv\Scripts\python.exe" .\jarvis_notes_embed.py --build
   ```

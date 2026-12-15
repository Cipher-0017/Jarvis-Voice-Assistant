# Development Notes (Sanitized Summary)

This repository packages a modular Windows voice-assistant layer built iteratively on top of local [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) and local [Ollama](https://ollama.com).

## Architecture Overview
- **Main Loop (`jarvis_voice.py`):** Continuous 16 kHz audio capture (`sounddevice`) with live Windows default microphone switching, noise calibration, `openWakeWord` (`hey_jarvis_v0.1`), conversation follow-up window (`12s` question / `6s` statement), stop & mute phrases, global hotkeys (`Ctrl+Alt+J` mute, `Ctrl+Alt+X` interrupt, `Ctrl+Alt+Space` push-to-talk), and self-test suite (`--test-mode`, `--stt-bench --real`, `--llm-bench`, `--list-mics`).
- **Local Web UI (`jarvis_ui.py`, `ui/hud.html`, `ui/index.html`):** Self-contained `127.0.0.1:8765` SSE server with `aurora`/`arc`/`ember`/`minimal` themes, audio-reactive orb, system telemetry gauges, `To-Do List` & `Browser tabs` cards, and server-truth `Authorization required` cards.
- **Speech I/O (`jarvis_stt.py`, `jarvis_tts.py`, `jarvis_cues.py`):**
  - STT runs `faster-whisper` (`small.en`, `cpu`, `int8`, `beam=5`) with 80 Hz high-pass, loudness normalization, mis-hearing corrections, and auto-bypass of `initial_prompt`/`hotwords` on `distil-*` models (avoiding decoder repetition loops).
  - TTS streams sentence-by-sentence via `kokoro-onnx` on CPU ONNXRuntime (`CPUExecutionProvider`) with Windows SAPI fallback and Job-Object child tracking for `<10 ms` interruptibility.
- **Knowledge & Web (`jarvis_notes.py`, `jarvis_notes_embed.py`, `jarvis_web.py`, `jarvis_tabs.py`):**
  - Read-only SQLite (`?mode=ro`) FTS5 BM25 notes search combined via Reciprocal Rank Fusion with an optional `nomic-embed-text` vector sidecar (`notes_vectors.sqlite`, guarded at `>= 1200 MiB` free VRAM).
  - SSRF-guarded public web lookup and multi-tab browsing (`open_site_mode="default"` vs Playwright `"jarvis"`).
- **Deterministic Automations (`jarvis_fast.py`, `jarvis_shortcuts.py`, `jarvis_todo.py`, `jarvis_calendar.py`, `jarvis_journal.py`, `jarvis_schedules.py`, `jarvis_files.py`, `jarvis_helpers.py`, `jarvis_apps.py`, `jarvis_reminders.py`, `jarvis_status.py`, `jarvis_backup.py`, etc.):** Code-first intent handlers minimize 4B/9B LLM calls and restrict untrusted-text summaries to `tool_choice="none"`.

## OpenJarvis Patch History
- Upstream base commit: `7eea87d17475d6078a6bea33a2e9fbc585961971` (`origin/main`).
- Exported changes live in `patches/openjarvis/openjarvis-local-modifications.patch` (restricted to `src/` and `tests/`, `.bak*` files excluded).

# Contributing to Jarvis-Voice-Assistant

Thank you for your interest in improving **Jarvis-Voice-Assistant**.

> **Status:** Experimental add-on built largely with AI coding agents. Do not trust PRs or code without careful review.

## Guidelines
1. **Safety first:** Never bypass or weaken `X-Jarvis-Approval-Token`, `"confirm action"` gating, `.openjarvis` read/write protections, SSRF/loopback guards, or the UI's `Host`/`Origin`/CSP/`textContent` protections.
2. **Local-first & zero secrets:** Keep audio, transcripts, notes, memory, and personal logs 100% local unless a feature explicitly queries a user-initiated public web/weather lookup. Never commit personal configs, `*.db`, `*.wav`, logs, or tokens.
3. **Code formatting & verification:** Keep modules small and focused (`jarvis_<feature>.py`). Before opening a PR:
   - Run `python -m py_compile *.py`
   - Run `python jarvis_voice.py --test-mode` (without committing personal outputs)
   - Verify UI files (`ui/hud.html`, `ui/index.html`) pass `jarvis_ui.verify_html_security(...)`
   - Check third-party dependency licenses (`THIRD-PARTY.md`); avoid introducing GPL dependencies into required imports.
4. **OpenJarvis patches:** Keep modifications in `patches/openjarvis/` minimal, clearly documented in `MODIFIED-FILES.md` per Apache-2.0 Section 4(b), and tested with `git apply --check`.

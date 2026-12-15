# OpenJarvis Modifications Notice (Apache-2.0 Section 4(b))

In accordance with Section 4(b) of the Apache License, Version 2.0, this notice
documents local modifications made on top of upstream OpenJarvis base commit:

- Upstream base commit (`origin/main`): `7eea87d17475d6078a6bea33a2e9fbc585961971`
- Patch file: `openjarvis-local-modifications.patch` (restricted to `src/` and `tests/`, excluding backups)
- Verified with `git archive 7eea87d17475d6078a6bea33a2e9fbc585961971 src tests` + `git apply --check`.

## Modified and Added Files

- `src/openjarvis/security/approval_token.py` (added) — local secret token generation/verification helper for approval endpoints.
- `src/openjarvis/security/tiered_approval.py` (added) — tiered approval policy rules.
- `src/openjarvis/security/file_policy.py` (modified) — protect `~/.openjarvis`, OpenJarvis install dir, Windows system dirs, and secret files.
- `src/openjarvis/server/approval_routes.py` (modified) — enforce `X-Jarvis-Approval-Token` / desktop UI `Origin` on approval and Jarvis-browser close endpoints.
- `src/openjarvis/server/agent_manager_routes.py` (modified) — agent route updates compatible with local runtime and approval guard.
- `src/openjarvis/agents/_stubs.py`, `src/openjarvis/agents/orchestrator.py` (modified) — approval flow and tool resolution compatibility.
- `src/openjarvis/cli/_runtime_panel.py`, `src/openjarvis/cli/chat_cmd.py`, `src/openjarvis/cli/serve.py` (modified) — CLI startup/chat/panel compatibility on Windows.
- `src/openjarvis/core/config.py` (modified) — config defaults/loading compatibility.
- `src/openjarvis/tools/_stubs.py`, `apply_patch.py`, `file_read.py`, `file_write.py`, `http_request.py`, `shell_exec.py` (modified) — tool security/approval/SSRF enforcement.
- `src/openjarvis/tools/browser.py`, `src/openjarvis/tools/browser_axtree.py` (modified) — Microsoft Edge launch (`channel='msedge'`), maximized auto-relaunch, loopback UI/backend port block, `close_jarvis_browser`, multi-tab `_BrowserSession` (max 8 owned tabs), and `BrowserExtractTool` `tab_action` support.
- `tests/server/test_approval_routes.py`, `tests/tools/test_browser.py` (modified) — updated token auth and multi-tab Playwright unit tests.

## Applying the Patch

From a clean checkout of OpenJarvis at `7eea87d17475d6078a6bea33a2e9fbc585961971`:

```powershell
cd "$env:LOCALAPPDATA\OpenJarvis\src"
git apply C:\path\to\Jarvis-Voice-Assistant\patches\openjarvis\openjarvis-local-modifications.patch
```

"""A9: Read-only allowlist display and Start-Menu-only app discovery."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import jarvis_routines


def _strip_wake(text: str) -> str:
    s = re.sub(r"^\s*(?:hey\s+jarvis|jarvis)[,:\s]*", "", (text or "").strip(), flags=re.I)
    s = re.sub(r"[\s,.!?]+please[\s,.!?]*$", "", s, flags=re.I)
    return s.strip()


def _norm(text: str) -> str:
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", cleaned)).strip()


def start_menu_roots() -> List[Path]:
    roots: List[Path] = []
    appdata = os.environ.get("APPDATA")
    progdata = os.environ.get("ProgramData")
    if appdata:
        roots.append(Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    if progdata:
        roots.append(Path(progdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return roots


def search_start_menu_apps(query: str, roots: Optional[List[Path]] = None) -> List[Dict[str, str]]:
    """Search ONLY Start Menu program shortcut folders for .lnk/.url/.exe matches."""
    q = _norm(query)
    if not q:
        return []
    hits: List[Dict[str, str]] = []
    seen: set[str] = set()
    for root in (roots if roots is not None else start_menu_roots()):
        if not root.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                low_fn = fn.lower()
                if not low_fn.endswith((".lnk", ".url", ".exe")):
                    continue
                stem = Path(fn).stem
                stem_norm = _norm(stem)
                if q in stem_norm:
                    if "uninstall" in stem_norm:
                        continue
                    full = str((Path(dirpath) / fn).resolve())
                    key = stem_norm
                    if key not in seen:
                        seen.add(key)
                        hits.append({"name": stem, "path": full})
    hits.sort(key=lambda h: (0 if _norm(h["name"]) == q else 1, len(h["name"])))
    return hits[:8]


def handle_apps_command(
    text: str,
    config: Dict[str, Any],
    routine_store: Any,
    *,
    confirm_fn: Optional[Callable[[str], bool]] = None,
    menu_roots: Optional[List[Path]] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("app_discovery_enabled", True):
        return None
    tail = _strip_wake(text)
    if not tail:
        return None
    low = _norm(tail)

    if low in ("what apps can you open", "list allowed apps", "which apps can you open", "what apps are allowed"):
        doc = routine_store.load() if routine_store is not None else {}
        apps = sorted(str(k) for k in (doc.get("apps") or {}).keys())
        if not apps:
            return {"reply": "No apps are currently in your allowlist.", "spoken": False}
        return {"reply": f"Allowed apps ({len(apps)}): " + ", ".join(apps) + ".", "spoken": False}

    m_add = re.match(r"^add\s+(.+?)\s+to\s+(?:my\s+)?(?:allowed\s+)?apps$", tail, flags=re.I)
    if m_add:
        raw_name = m_add.group(1).strip(" .!?\"'")
        if not raw_name:
            return {"reply": "Which app should I look for in the Start Menu?", "spoken": False}
        matches = search_start_menu_apps(raw_name, roots=menu_roots)
        if not matches:
            return {"reply": f"I couldn't find '{raw_name}' in your Start Menu program shortcuts.", "spoken": False}
        best = matches[0]
        app_key = _norm(raw_name) or _norm(best["name"])
        if confirm_fn is not None and not confirm_fn(
            f"add {best['name']} to your allowed apps ({best['path']})"
        ):
            return {"reply": f"Cancelled adding {best['name']}.", "spoken": False}
        if routine_store is None:
            return {"reply": "Routine storage is unavailable.", "spoken": False}
        doc = routine_store.load()
        doc.setdefault("apps", {})[app_key] = best["path"]
        routine_store.save(doc)
        return {"reply": f"Added {best['name']} ('{app_key}') to your allowed apps.", "spoken": False}

    return None


__all__ = ["handle_apps_command", "search_start_menu_apps", "start_menu_roots"]

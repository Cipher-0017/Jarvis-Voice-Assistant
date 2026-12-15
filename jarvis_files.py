"""A6: Read-only code-only file helpers strictly restricted to allowed_folders.

Allowed defaults: Downloads, Documents, Desktop\\Jarvis. Always refuses
.openjarvis and anything under AppData. Never reads file contents, never
deletes, moves, or renames.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_FORBIDDEN_PARTS = (".openjarvis", "appdata")
_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "models", "voice-cache", ".pytest_cache"})


def _strip_wake(text: str) -> str:
    s = re.sub(r"^\s*(?:hey\s+jarvis|jarvis)[,:\s]*", "", (text or "").strip(), flags=re.I)
    s = re.sub(r"[\s,.!?]+please[\s,.!?]*$", "", s, flags=re.I)
    return s.strip()


def _norm(text: str) -> str:
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", cleaned)).strip()


def default_allowed_folders() -> List[Path]:
    home = Path.home()
    return [
        home / "Downloads",
        home / "Documents",
        home / "Desktop" / "Jarvis",
    ]


def is_allowed_path(path: Path, allowed_roots: Sequence_like) -> bool:
    try:
        resolved = path.expanduser().resolve()
    except Exception:
        return False
    low_str = str(resolved).lower().replace("/", "\\")
    if "\\.openjarvis" in low_str or low_str.endswith("\\.openjarvis") or "\\appdata\\" in low_str or low_str.endswith("\\appdata"):
        return False
    for root in allowed_roots:
        try:
            r_res = Path(root).expanduser().resolve()
            r_low = str(r_res).lower().replace("/", "\\")
            if "\\.openjarvis" in r_low or "\\appdata" in r_low:
                continue
            if resolved == r_res or resolved.is_relative_to(r_res):
                return True
        except Exception:
            continue
    return False


Sequence_like = Any


def get_allowed_folders(config: Dict[str, Any]) -> List[Path]:
    raw = config.get("allowed_folders")
    if isinstance(raw, list) and raw:
        out: List[Path] = []
        for entry in raw:
            p = Path(str(entry)).expanduser()
            low = str(p).lower().replace("/", "\\")
            if "\\.openjarvis" in low or "\\appdata" in low:
                continue
            out.append(p)
        return out
    return default_allowed_folders()


def _safe_open_path(path: Path, opener: Optional[Callable[[str], Any]] = None) -> Tuple[bool, str]:
    try:
        if opener is not None:
            opener(str(path))
        else:
            os.startfile(str(path))  # type: ignore[attr-defined]
        return True, ""
    except Exception as exc:
        return False, str(exc)


class FileHelperSession:
    """Tracks the last search results per session so 'open number 2' works cleanly."""

    def __init__(self) -> None:
        self.last_results: List[Path] = []

    def newest_in_folder(
        self,
        folder: Path,
        allowed: List[Path],
        *,
        pattern: str = "*",
    ) -> Optional[Path]:
        if not folder.is_dir() or not is_allowed_path(folder, allowed):
            return None
        candidates: List[Tuple[float, Path]] = []
        try:
            for item in folder.iterdir():
                if item.is_file() and is_allowed_path(item, allowed):
                    if pattern != "*" and not item.name.lower().endswith(pattern.lstrip("*").lower()):
                        continue
                    candidates.append((item.stat().st_mtime, item))
        except Exception:
            return None
        if not candidates:
            return None
        candidates.sort(key=lambda t: t[0], reverse=True)
        return candidates[0][1]

    def list_folder_names(self, folder: Path, allowed: List[Path], *, limit: int = 10) -> List[str]:
        if not folder.is_dir() or not is_allowed_path(folder, allowed):
            return []
        entries: List[Tuple[float, str]] = []
        try:
            for item in folder.iterdir():
                if is_allowed_path(item, allowed):
                    try:
                        entries.append((item.stat().st_mtime, item.name))
                    except OSError:
                        entries.append((0.0, item.name))
        except Exception:
            return []
        entries.sort(key=lambda t: t[0], reverse=True)
        return [name for _, name in entries[:limit]]

    def search_by_name(self, query: str, allowed: List[Path], *, limit: int = 5) -> List[Path]:
        q = str(query or "").strip().lower()
        if not q:
            return []
        hits: List[Tuple[float, Path]] = []
        for root in allowed:
            if not root.is_dir() or not is_allowed_path(root, allowed):
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dp = Path(dirpath)
                dirnames[:] = [
                    d for d in dirnames
                    if d.lower() not in _SKIP_DIRS and is_allowed_path(dp / d, allowed)
                ]
                for fn in filenames:
                    if q in fn.lower():
                        cand = dp / fn
                        if is_allowed_path(cand, allowed):
                            try:
                                hits.append((cand.stat().st_mtime, cand))
                            except OSError:
                                hits.append((0.0, cand))
                        if len(hits) >= 40:
                            break
                if len(hits) >= 40:
                    break
        hits.sort(key=lambda t: t[0], reverse=True)
        results = [p for _, p in hits[:limit]]
        self.last_results = results
        return results


def handle_file_command(
    text: str,
    config: Dict[str, Any],
    session: Optional[FileHelperSession] = None,
    *,
    downloads_dir: Optional[Path] = None,
    screenshots_dir: Optional[Path] = None,
    opener: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("files_enabled", True):
        return None
    sess = session or FileHelperSession()
    allowed = get_allowed_folders(config)
    tail = _strip_wake(text)
    if not tail:
        return None
    low = _norm(tail)

    dl_dir = downloads_dir or (Path.home() / "Downloads")
    ss_dir = screenshots_dir or (Path(__file__).resolve().parent / "screenshots")

    # Refuse explicit forbidden targets
    if any(bad in tail.lower() for bad in (".openjarvis", "\\appdata", "/appdata", "approval_token")):
        return {"reply": "Refused: access to .openjarvis and AppData folders is strictly blocked.", "spoken": False}

    # 1. Open last/latest download
    if low in ("open my last download", "open latest download", "open my latest download", "open last download"):
        p = sess.newest_in_folder(dl_dir, allowed)
        if not p:
            return {"reply": "I couldn't find any files in your Downloads folder.", "spoken": False}
        ok, err = _safe_open_path(p, opener=opener)
        return {"reply": f"Opened your latest download: {p.name}." if ok else f"Couldn't open {p.name}: {err}", "spoken": False}

    # 2. Open latest/last screenshot
    if low in ("open my latest screenshot", "open my last screenshot", "open latest screenshot", "open last screenshot"):
        p = sess.newest_in_folder(ss_dir, allowed, pattern="*.png")
        if not p:
            return {"reply": "No screenshots found in Desktop Jarvis screenshots.", "spoken": False}
        ok, err = _safe_open_path(p, opener=opener)
        return {"reply": f"Opened your latest screenshot: {p.name}." if ok else f"Couldn't open {p.name}: {err}", "spoken": False}

    # 3. What's in my downloads (names only, max 10)
    if low in ("whats in my downloads", "what is in my downloads", "list my downloads", "show my downloads"):
        names = sess.list_folder_names(dl_dir, allowed, limit=10)
        if not names:
            return {"reply": "Your Downloads folder appears empty.", "spoken": False}
        return {"reply": f"Recent downloads ({len(names)}): " + ", ".join(names) + ".", "spoken": False}

    # 4. Open number N from last file search
    m_num = re.fullmatch(r"open\s+(?:number|result|file)\s+(\d+)", low)
    if m_num and sess.last_results:
        idx = int(m_num.group(1)) - 1
        if 0 <= idx < len(sess.last_results):
            p = sess.last_results[idx]
            if not is_allowed_path(p, allowed):
                return {"reply": "Refused: that path is outside allowed folders.", "spoken": False}
            ok, err = _safe_open_path(p, opener=opener)
            return {"reply": f"Opened {p.name}." if ok else f"Couldn't open {p.name}: {err}", "spoken": False}
        return {"reply": f"Pick a number between 1 and {len(sess.last_results)}.", "spoken": False}

    # 5. Find a file called X
    m_find = re.match(r"^(?:find|search\s+for|locate)\s+(?:a\s+)?files?\s+(?:called|named)\s+(.+)$", tail, flags=re.I)
    if m_find:
        q = m_find.group(1).strip(" .!?\"'")
        if any(bad in q.lower() for bad in (".openjarvis", "appdata", "approval_token")):
            return {"reply": "Refused: that folder is blocked.", "spoken": False}
        hits = sess.search_by_name(q, allowed, limit=5)
        if not hits:
            return {"reply": f"I couldn't find a file matching {q} in Downloads, Documents, or Desktop Jarvis.", "spoken": False}
        lines = [f"{i}. {p.name} ({p})" for i, p in enumerate(hits, 1)]
        spoken_names = ", ".join(f"{i}: {p.name}" for i, p in enumerate(hits, 1))
        return {
            "reply": "Found files:\n" + "\n".join(lines),
            "spoken_override": f"Found {len(hits)} file{'s' if len(hits) != 1 else ''}: {spoken_names}. Say open number 1 to open the first one.",
            "spoken": False,
        }

    return None


__all__ = [
    "FileHelperSession",
    "default_allowed_folders",
    "get_allowed_folders",
    "handle_file_command",
    "is_allowed_path",
]

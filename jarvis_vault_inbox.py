"""C9: Append-only Obsidian 'Jarvis Inbox' note writer (OFF by default; synced by Google Drive)."""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, Optional

logger = logging.getLogger("jarvis_vault_inbox")

INBOX_FOLDER_NAME = "Jarvis Inbox"
MAX_FILE_BYTES = 65_536
MAX_ENTRY_CHARS = 1200


def detect_vault_inbox_command(text: str) -> Optional[str]:
    raw = re.sub(r"\s+", " ", (text or "").strip())
    low = raw.lower()
    for p in ("hey jarvis ", "hey jarvis, ", "jarvis ", "jarvis, "):
        if low.startswith(p):
            raw = raw[len(p) :].strip()
            low = raw.lower()
            break
    m = re.match(r"^(?:add to my inbox|save to my inbox|obsidian inbox)\s*[:,-]?\s*(.+)$", raw, re.I)
    if m:
        content = m.group(1).strip()
        return content or None
    return None


def _sanitize_entry(entry: str) -> str:
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", entry or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:MAX_ENTRY_CHARS]


def append_obsidian_inbox(
    entry_text: str,
    vault_path: Path,
    *,
    now: Optional[datetime] = None,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> Dict[str, Any]:
    """Append dated bullet ONLY inside <vault_path>\\Jarvis Inbox\\YYYY-MM-DD.md (never overwrite/delete)."""
    v_root = Path(vault_path)
    if not v_root.is_dir():
        return {"ok": False, "reason": "Vault folder not found."}

    inbox_dir = v_root / INBOX_FOLDER_NAME
    # Refuse symlinks or path traversal outside vault root
    if inbox_dir.is_symlink():
        return {"ok": False, "reason": "Refused symlinked Jarvis Inbox folder."}
    inbox_dir.mkdir(exist_ok=True)
    inbox_resolved = inbox_dir.resolve()
    v_resolved = v_root.resolve()
    if not inbox_resolved.is_relative_to(v_resolved) or inbox_resolved == v_resolved:
        return {"ok": False, "reason": "Refused invalid Jarvis Inbox path."}

    ref = now or datetime.now()
    date_name = ref.strftime("%Y-%m-%d")
    target = inbox_dir / f"{date_name}.md"
    if target.exists() and target.stat().st_size >= max_file_bytes:
        part = 2
        while (inbox_dir / f"{date_name}-part{part}.md").exists() and (inbox_dir / f"{date_name}-part{part}.md").stat().st_size >= max_file_bytes:
            part += 1
        target = inbox_dir / f"{date_name}-part{part}.md"

    target_resolved = target.resolve() if target.exists() else (inbox_resolved / target.name)
    if not target_resolved.is_relative_to(inbox_resolved):
        return {"ok": False, "reason": "Refused path outside Jarvis Inbox."}
    if target.is_symlink():
        return {"ok": False, "reason": "Refused symlink target note."}

    sanitized = _sanitize_entry(entry_text)
    if not sanitized:
        return {"ok": False, "reason": "Empty entry."}

    line = f"- [{ref.strftime('%H:%M')}] {sanitized}\n"
    if not target.exists():
        header = f"# Jarvis Inbox — {date_name}\n\n"
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(header + line)
    else:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(line)

    logger.info("Obsidian Jarvis Inbox appended (%s, %d chars).", target.name, len(sanitized))
    return {"ok": True, "file": target.name, "chars": len(sanitized)}


def handle_vault_inbox_command(text: str, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    content = detect_vault_inbox_command(text)
    if content is None:
        return None
    if not config.get("obsidian_inbox_enabled", False):
        return {
            "reply": (
                "Obsidian Inbox is off by default. Set 'obsidian_inbox_enabled' to true "
                "in voice_config.json to allow appending to Jarvis Inbox."
            ),
            "spoken": False,
        }
    vault = Path(str(config.get("notes_vault_path") or ""))
    res = append_obsidian_inbox(content, vault)
    if not res.get("ok"):
        return {"reply": f"Could not add to Obsidian Inbox: {res.get('reason')}", "spoken": False}
    return {"reply": f"Added to your Obsidian Jarvis Inbox ({res['file']}).", "spoken": False}


__all__ = [
    "INBOX_FOLDER_NAME",
    "append_obsidian_inbox",
    "detect_vault_inbox_command",
    "handle_vault_inbox_command",
]

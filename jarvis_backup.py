"""C8: Safe allowlist-only Jarvis backup command (never copies tokens, keys, *.db, or logs)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis_backup")

DEFAULT_BACKUP_ROOT = Path.home() / "Desktop" / "Jarvis-backups"
_MARKER_NAME = ".jarvis_auto_backup"
_MAX_AUTO_BACKUPS = 10

_NEVER_COPY_NAMES = frozenset({"approval_token", "server.json"})


def detect_backup_command(text: str) -> bool:
    raw = re.sub(r"[^a-z0-9\s']+", " ", (text or "").lower()).strip()
    raw = re.sub(r"^(?:hey\s+jarvis|jarvis)\s+", "", raw).strip()
    raw = re.sub(r"\s+please$", "", raw).strip()
    return raw in (
        "back up jarvis",
        "backup jarvis",
        "create a jarvis backup",
        "make a jarvis backup",
    )


def _prune_old_auto_backups(root: Path, keep: int = _MAX_AUTO_BACKUPS) -> int:
    if not root.is_dir():
        return 0
    autos: List[Path] = []
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith("auto-") and (p / _MARKER_NAME).is_file():
            autos.append(p)
    autos.sort(key=lambda d: d.name)
    removed = 0
    while len(autos) > max(1, int(keep)):
        victim = autos.pop(0)
        try:
            shutil.rmtree(victim)
            removed += 1
        except Exception as exc:
            logger.warning("Could not prune old backup %s: %s", victim.name, exc)
    return removed


def run_jarvis_backup(
    config: Dict[str, Any],
    *,
    backup_root: Path = DEFAULT_BACKUP_ROOT,
    openjarvis_dir: Path = Path.home() / ".openjarvis",
    jarvis_dir: Path = Path(__file__).resolve().parent,
    keep: int = _MAX_AUTO_BACKUPS,
) -> Dict[str, Any]:
    """Copy ONLY the fixed config/data allowlist into Desktop\\Jarvis-backups\\auto-<ts>."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = backup_root / f"auto-{stamp}"
    suffix_idx = 1
    while dest.exists():
        suffix_idx += 1
        dest = backup_root / f"auto-{stamp}-{suffix_idx}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / _MARKER_NAME).write_text("created by jarvis_backup.py\n", encoding="utf-8")

    # Strict explicit file allowlist (no approval_token, no server.json, no *.db, no logs)
    candidates: List[Tuple[Path, str]] = [
        (Path(str(config.get("routines_path") or (openjarvis_dir / "routines.json"))), "routines.json"),
        (Path(str(config.get("memory_path") or (openjarvis_dir / "jarvis_memory.jsonl"))), "jarvis_memory.jsonl"),
        (openjarvis_dir / "reminders.json", "reminders.json"),
        (openjarvis_dir / "todo.json", "todo.json"),
        (openjarvis_dir / "events.json", "events.json"),
        (openjarvis_dir / "schedules.json", "schedules.json"),
        (Path(str(config.get("stt_corrections_path") or (openjarvis_dir / "stt_corrections.json"))), "stt_corrections.json"),
        (jarvis_dir / "voice_config.json", "voice_config.json"),
        (jarvis_dir / "notes-inbox.md", "notes-inbox.md"),
        (openjarvis_dir / "config.toml", "config.toml"),
    ]

    copied: List[str] = []
    for src, out_name in candidates:
        low_name = src.name.lower()
        if low_name in _NEVER_COPY_NAMES or low_name.endswith((".db", ".log", ".key")):
            continue
        if src.is_file():
            shutil.copy2(src, dest / out_name)
            copied.append(out_name)

    journal_src = openjarvis_dir / "journal"
    if journal_src.is_dir():
        j_dest = dest / "journal"
        for jp in sorted(journal_src.glob("*.md")):
            if jp.is_file():
                j_dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(jp, j_dest / jp.name)
                copied.append(f"journal/{jp.name}")

    pruned = _prune_old_auto_backups(backup_root, keep=keep)
    logger.info("Jarvis backup created (%s): %d files copied, %d old auto-backups pruned.", dest.name, len(copied), pruned)
    return {
        "ok": True,
        "folder": dest.name,
        "path": str(dest),
        "copied": copied,
        "pruned": pruned,
        "reply": f"Backed up {len(copied)} Jarvis files to Desktop Jarvis-backups ({dest.name}).",
    }


def handle_backup_command(text: str, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not config.get("backup_enabled", True):
        return None
    if not detect_backup_command(text):
        return None
    res = run_jarvis_backup(config)
    return {"reply": res["reply"], "spoken": False}


__all__ = [
    "DEFAULT_BACKUP_ROOT",
    "detect_backup_command",
    "handle_backup_command",
    "run_jarvis_backup",
]

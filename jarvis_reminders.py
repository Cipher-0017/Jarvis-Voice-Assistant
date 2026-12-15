"""Deterministic reminders, timers, alarms, and separate Notes Inbox.

- Persistence: atomic writes to ``~/.openjarvis/reminders.json`` (owned by
  the voice process itself so agent tools remain blocked from ~/.openjarvis).
- Notes Inbox: ``Desktop\\Jarvis\\notes-inbox.md`` (completely separate from
  the Obsidian vault and ``remember that`` memory).
- Reminders only fire while the voice assistant is running; missed items are
  surfaced once at startup and answered items repeat once after 2 minutes.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import tempfile
import threading
import time
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis_reminders")

SCRIPT_DIR = Path(__file__).resolve().parent
REMINDERS_PATH = Path.home() / ".openjarvis" / "reminders.json"
NOTES_INBOX_PATH = SCRIPT_DIR / "notes-inbox.md"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _strip_lead(text: str) -> str:
    raw = (text or "").strip()
    low = raw.lower()
    for pfx in ("hey jarvis,", "hey jarvis", "jarvis,", "jarvis"):
        if low.startswith(pfx):
            raw = raw[len(pfx) :].strip(" ,:")
            break
    return raw.strip()


def _parse_clock_time(hour_s: str, min_s: Optional[str], ampm_s: Optional[str]) -> Tuple[int, int]:
    h = int(hour_s)
    m = int(min_s) if min_s else 0
    if m < 0 or m > 59:
        raise ValueError("Invalid minute")
    ap = (ampm_s or "").replace(".", "").strip().lower()
    if ap in ("pm", "p"):
        if h == 12:
            pass
        elif 1 <= h <= 11:
            h += 12
        else:
            raise ValueError("Invalid hour")
    elif ap in ("am", "a"):
        if h == 12:
            h = 0
        elif h > 12:
            raise ValueError("Invalid hour")
    if h < 0 or h > 23:
        raise ValueError("Invalid hour")
    return h, m


def _parse_relative_delta(qty_s: str, unit_s: str) -> timedelta:
    qty = max(1, int(qty_s))
    u = unit_s.lower()
    if u.startswith("sec"):
        return timedelta(seconds=qty)
    if u.startswith("min"):
        return timedelta(minutes=qty)
    if u.startswith("h"):
        return timedelta(hours=qty)
    if u.startswith("day"):
        return timedelta(days=qty)
    raise ValueError("Unsupported unit")


def parse_reminder_request(
    text: str, *, now: Optional[datetime] = None
) -> Optional[Dict[str, Any]]:
    """Deterministically parse reminder, timer, alarm, list, and cancel intents."""
    raw = _strip_lead(text)
    if not raw:
        return None
    ref = now or datetime.now()
    norm = re.sub(r"\s+", " ", raw).strip().rstrip("?.!")
    low = norm.lower()

    # 1. List reminders / timers / alarms
    if re.fullmatch(
        r"(?:what\s+)?(?:reminders?|timers?|alarms?)\s+(?:do\s+i\s+have|are\s+set|list)|"
        r"(?:list|show|check|read)\s+(?:my\s+)?(?:active\s+)?(?:reminders?|timers?|alarms?)|"
        r"any\s+active\s+(?:reminders?|timers?|alarms?)",
        low,
    ):
        return {"intent": "list"}

    # 2. Cancel reminder / timer / alarm X
    m_can = re.fullmatch(
        r"(?:cancel|delete|remove|stop|clear)\s+(?:my\s+|the\s+)?(reminder|timer|alarm)(?:\s+(?:to|for|called|named))?\s*(.*)",
        low,
    )
    if m_can:
        return {
            "intent": "cancel",
            "kind": m_can.group(1),
            "query": m_can.group(2).strip(),
        }

    # 3. Timer: "set a timer for 10 minutes [called tea]" / "set timer for 30 seconds"
    m_tmr = re.fullmatch(
        r"(?:set\s+(?:a\s+)?)?timer\s+(?:for\s+)?(\d+)\s+(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\s+(?:for|called|named)\s+(.+))?",
        low,
    )
    if m_tmr:
        delta = _parse_relative_delta(m_tmr.group(1), m_tmr.group(2))
        label = (m_tmr.group(3) or "Timer").strip()
        due = ref + delta
        return {
            "intent": "create",
            "kind": "timer",
            "title": label,
            "due_at": due.timestamp(),
        }

    # 4. Alarm: "set an alarm for 7 am" / "set alarm at 6:30 pm"
    m_alm = re.fullmatch(
        r"(?:set\s+(?:an\s+)?)?alarm\s+(?:for|at)\s+(tomorrow\s+(?:at\s+)?)?(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?:\s+(?:called|for)\s+(.+))?",
        low,
    )
    if m_alm:
        try:
            h, m = _parse_clock_time(m_alm.group(2), m_alm.group(3), m_alm.group(4))
        except ValueError:
            return None
        due = ref.replace(hour=h, minute=m, second=0, microsecond=0)
        if m_alm.group(1) or due <= ref:
            due += timedelta(days=1)
        label = (m_alm.group(5) or f"Alarm {due.strftime('%I:%M %p').lstrip('0')}").strip()
        return {
            "intent": "create",
            "kind": "alarm",
            "title": label,
            "due_at": due.timestamp(),
        }

    # 5. Remind me: "... in N minutes/hours" / "... tomorrow [at H[:MM] am/pm]" / "... at H[:MM] am/pm"
    m_rem_in = re.fullmatch(
        r"remind\s+me\s+(?:to\s+)?(.+?)\s+in\s+(\d+)\s+(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)",
        low,
    )
    if m_rem_in:
        task = norm[m_rem_in.start(1) : m_rem_in.end(1)].strip()
        delta = _parse_relative_delta(m_rem_in.group(2), m_rem_in.group(3))
        due = ref + delta
        return {
            "intent": "create",
            "kind": "reminder",
            "title": task,
            "due_at": due.timestamp(),
        }

    m_rem_tmr = re.fullmatch(
        r"remind\s+me\s+(?:to\s+)?(.+?)\s+tomorrow(?:\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?)?",
        low,
    )
    if m_rem_tmr:
        task = norm[m_rem_tmr.start(1) : m_rem_tmr.end(1)].strip()
        if m_rem_tmr.group(2):
            try:
                h, m = _parse_clock_time(m_rem_tmr.group(2), m_rem_tmr.group(3), m_rem_tmr.group(4))
            except ValueError:
                return None
        else:
            h, m = 9, 0
        due = (ref + timedelta(days=1)).replace(hour=h, minute=m, second=0, microsecond=0)
        return {
            "intent": "create",
            "kind": "reminder",
            "title": task,
            "due_at": due.timestamp(),
        }

    m_rem_at = re.fullmatch(
        r"remind\s+me\s+(?:to\s+)?(.+?)\s+(?:today\s+)?at\s+(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?",
        low,
    )
    if m_rem_at:
        try:
            h, m = _parse_clock_time(m_rem_at.group(2), m_rem_at.group(3), m_rem_at.group(4))
        except ValueError:
            return None
        task = norm[m_rem_at.start(1) : m_rem_at.end(1)].strip()
        due = ref.replace(hour=h, minute=m, second=0, microsecond=0)
        if due <= ref:
            due += timedelta(days=1)
        return {
            "intent": "create",
            "kind": "reminder",
            "title": task,
            "due_at": due.timestamp(),
        }

    return None


def format_due_label(ts: float, now: Optional[datetime] = None) -> str:
    ref = now or datetime.now()
    dt = datetime.fromtimestamp(float(ts))
    t_str = dt.strftime("%I:%M %p").lstrip("0")
    if dt.date() == ref.date():
        return f"today at {t_str}"
    if dt.date() == (ref + timedelta(days=1)).date():
        return f"tomorrow at {t_str}"
    return f"{dt.strftime('%b')} {dt.day} at {t_str}"


class ReminderStore:
    """Thread-safe atomic JSON reminder store."""

    def __init__(self, path: Path = REMINDERS_PATH) -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def _load_unlocked(self) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return list(data["items"])
            if isinstance(data, list):
                return list(data)
        except Exception as exc:
            logger.warning("Could not read reminders from %s: %s", self.path, exc)
        return []

    def _save_unlocked(self, items: List[Dict[str, Any]]) -> None:
        _atomic_write_json(self.path, {"items": items, "updated_at": time.time()})

    def list_active(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = self._load_unlocked()
        active = [x for x in items if x.get("status", "active") in ("active", "due")]
        active.sort(key=lambda x: float(x.get("due_at", 0.0)))
        return active

    def add(self, kind: str, title: str, due_at: float) -> Dict[str, Any]:
        entry = {
            "id": f"rem-{secrets.token_hex(4)}",
            "kind": str(kind),
            "title": str(title).strip(),
            "due_at": float(due_at),
            "created_at": time.time(),
            "status": "active",  # active | due | done | cancelled
            "fired_count": 0,
            "last_fired_at": 0.0,
        }
        with self._lock:
            items = self._load_unlocked()
            items.append(entry)
            self._save_unlocked(items)
        return entry

    def mark_done(self, item_id: str) -> bool:
        with self._lock:
            items = self._load_unlocked()
            changed = False
            for it in items:
                if it.get("id") == item_id:
                    it["status"] = "done"
                    changed = True
            if changed:
                self._save_unlocked(items)
            return changed

    def snooze(self, item_id: str, minutes: int = 10) -> Optional[Dict[str, Any]]:
        new_due = time.time() + max(1, int(minutes)) * 60.0
        with self._lock:
            items = self._load_unlocked()
            target = None
            for it in items:
                if it.get("id") == item_id:
                    it["due_at"] = new_due
                    it["status"] = "active"
                    it["fired_count"] = 0
                    it["last_fired_at"] = 0.0
                    target = dict(it)
            if target is not None:
                self._save_unlocked(items)
            return target

    def cancel_by_query(self, query: str, kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
        q_low = (query or "").strip().lower()
        with self._lock:
            items = self._load_unlocked()
            active = [x for x in items if x.get("status", "active") in ("active", "due")]
            if kind:
                by_kind = [x for x in active if x.get("kind") == kind]
                if by_kind:
                    active = by_kind
            match = None
            if q_low:
                for it in active:
                    if q_low in str(it.get("title", "")).lower():
                        match = it
                        break
            elif active:
                active.sort(key=lambda x: float(x.get("due_at", 0.0)))
                match = active[0]
            if match is None:
                return None
            for it in items:
                if it.get("id") == match["id"]:
                    it["status"] = "cancelled"
            self._save_unlocked(items)
            return dict(match)

    def poll_due(self, now_ts: Optional[float] = None, *, repeat_after_s: float = 120.0) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return ``(first_time_due, repeat_due)`` items needing spoken alert."""
        now_val = time.time() if now_ts is None else float(now_ts)
        first_due: List[Dict[str, Any]] = []
        repeat_due: List[Dict[str, Any]] = []
        with self._lock:
            items = self._load_unlocked()
            changed = False
            for it in items:
                st = it.get("status", "active")
                if st not in ("active", "due"):
                    continue
                due_at = float(it.get("due_at", 0.0))
                fired = int(it.get("fired_count", 0))
                last_fired = float(it.get("last_fired_at", 0.0))
                if st == "active" and due_at <= now_val:
                    it["status"] = "due"
                    it["fired_count"] = 1
                    it["last_fired_at"] = now_val
                    first_due.append(dict(it))
                    changed = True
                elif st == "due" and fired == 1 and (now_val - last_fired) >= repeat_after_s:
                    it["fired_count"] = 2
                    it["last_fired_at"] = now_val
                    repeat_due.append(dict(it))
                    changed = True
            if changed:
                self._save_unlocked(items)
        return first_due, repeat_due

    def take_missed_at_startup(self, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        """Collect overdue items from when voice assistant was closed; mark fired once."""
        now_val = time.time() if now_ts is None else float(now_ts)
        missed: List[Dict[str, Any]] = []
        with self._lock:
            items = self._load_unlocked()
            changed = False
            for it in items:
                if it.get("status", "active") == "active" and float(it.get("due_at", 0.0)) < (now_val - 30.0):
                    it["status"] = "due"
                    it["fired_count"] = 1
                    it["last_fired_at"] = now_val
                    missed.append(dict(it))
                    changed = True
            if changed:
                self._save_unlocked(items)
        return missed

    def due_today(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        ref = now or datetime.now()
        return [
            it
            for it in self.list_active()
            if datetime.fromtimestamp(float(it.get("due_at", 0.0))).date() <= ref.date()
        ]


# ---------------------------------------------------------------------------
# Separate Notes Inbox (Desktop\Jarvis\notes-inbox.md)
# ---------------------------------------------------------------------------


def parse_notes_inbox_command(text: str) -> Optional[Dict[str, Any]]:
    """Detect separate notes-inbox commands without colliding with 'remember that'."""
    raw = _strip_lead(text)
    if not raw:
        return None
    low = re.sub(r"\s+", " ", raw).strip().rstrip("?.!").lower()

    if low in ("read my notes inbox", "check my notes inbox", "whats in my notes inbox", "what is in my notes inbox"):
        return {"action": "read"}
    if low in ("clear my notes inbox", "empty my notes inbox", "delete my notes inbox"):
        return {"action": "clear"}

    m_take = re.match(
        r"^(?:take a note|note this down|add to my notes inbox|save to my notes inbox)\s*[:,-]?\s*(.*)$",
        raw,
        re.IGNORECASE,
    )
    if m_take:
        return {"action": "append", "text": m_take.group(1).strip()}
    return None


def append_notes_inbox(note_text: str, path: Path = NOTES_INBOX_PATH) -> int:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"- [{stamp}] {note_text.strip()}\n"
    existing = path.read_text(encoding="utf-8") if path.is_file() else "# Jarvis Notes Inbox\n\n"
    if existing and not existing.endswith("\n"):
        existing += "\n"
    _atomic_write_text(path, existing + line)
    return sum(1 for ln in (existing + line).splitlines() if ln.strip().startswith("- "))


def read_notes_inbox(path: Path = NOTES_INBOX_PATH) -> List[str]:
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("- ")]


def clear_notes_inbox(path: Path = NOTES_INBOX_PATH) -> None:
    _atomic_write_text(path, "# Jarvis Notes Inbox\n\n")


__all__ = [
    "NOTES_INBOX_PATH",
    "REMINDERS_PATH",
    "ReminderStore",
    "append_notes_inbox",
    "clear_notes_inbox",
    "format_due_label",
    "parse_notes_inbox_command",
    "parse_reminder_request",
    "read_notes_inbox",
]

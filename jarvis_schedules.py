"""A5: Scheduled routines stored in %USERPROFILE%\\.openjarvis\\schedules.json (max 10).

Runs only while the voice assistant is running and idle (never during conversation,
mute, focus, or quiet hours). Missed runs are announced once cleanly (not replayed).
Scheduled routine runs SKIP any step requiring 'confirm action' and report skipped steps.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEDULES_PATH = Path.home() / ".openjarvis" / "schedules.json"
MAX_SCHEDULES = 10

_DAY_WORDS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_RISKY_ACTIONS = frozenset({"close_app", "sleep_pc", "shutdown_pc", "forget", "clear_inbox"})


def _strip_wake(text: str) -> str:
    s = re.sub(r"^\s*(?:hey\s+jarvis|jarvis)[,:\s]*", "", (text or "").strip(), flags=re.I)
    s = re.sub(r"[\s,.!?]+please[\s,.!?]*$", "", s, flags=re.I)
    return s.strip()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())).strip()


def _parse_clock(text: str) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text.strip(), flags=re.I)
    if not m:
        return None
    h = int(m.group(1))
    mn = int(m.group(2) or 0)
    ap = (m.group(3) or "").lower()
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    if not (0 <= h <= 23 and 0 <= mn <= 59):
        return None
    return h, mn


class ScheduleStore:
    def __init__(self, path: Any = SCHEDULES_PATH) -> None:
        self.path = Path(path)

    def _load_raw(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {"version": 1, "schedules": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("schedules"), list):
                return data
        except Exception:
            pass
        return {"version": 1, "schedules": []}

    def _save_raw(self, doc: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def list_schedules(self) -> List[Dict[str, Any]]:
        return list(self._load_raw().get("schedules", []))

    def add_schedule(self, days: List[int], hour: int, minute: int, routine_name: str, label: str) -> Dict[str, Any]:
        doc = self._load_raw()
        if len(doc["schedules"]) >= MAX_SCHEDULES:
            raise ValueError(f"You can have at most {MAX_SCHEDULES} saved schedules.")
        item = {
            "id": uuid.uuid4().hex[:8],
            "days": sorted(set(int(d) for d in days)),
            "hour": int(hour),
            "minute": int(minute),
            "routine": str(routine_name).strip(),
            "label": label,
            "last_triggered_date": "",
            "last_missed_announced_date": "",
            "created_at": time.time(),
        }
        doc["schedules"].append(item)
        self._save_raw(doc)
        return item

    def cancel_schedule(self, sched_id: str) -> bool:
        doc = self._load_raw()
        before = len(doc["schedules"])
        doc["schedules"] = [s for s in doc["schedules"] if s.get("id") != sched_id]
        if len(doc["schedules"]) != before:
            self._save_raw(doc)
            return True
        return False

    def find_schedule(self, query: str) -> Optional[Dict[str, Any]]:
        qn = _norm(query)
        if not qn:
            return None
        items = self.list_schedules()
        for s in items:
            if _norm(s.get("routine", "")) == qn or qn in _norm(s.get("routine", "")) or qn in _norm(s.get("label", "")):
                return s
        best = None
        for s in items:
            r = difflib.SequenceMatcher(None, qn, _norm(s.get("routine", ""))).ratio()
            if r >= 0.65 and (best is None or r > best[0]):
                best = (r, s)
        return best[1] if best else None

    def check_due_or_missed(
        self,
        *,
        now: Optional[datetime] = None,
        idle_ok: bool = True,
        grace_seconds: int = 120,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return (due_now, missed_once) schedules and record triggered/missed date."""
        ref = now or datetime.now()
        today_str = ref.strftime("%Y-%m-%d")
        doc = self._load_raw()
        changed = False
        due_now: List[Dict[str, Any]] = []
        missed: List[Dict[str, Any]] = []

        for s in doc["schedules"]:
            if ref.weekday() not in (s.get("days") or []):
                continue
            if s.get("last_triggered_date") == today_str:
                continue
            sched_dt = ref.replace(hour=int(s.get("hour", 0)), minute=int(s.get("minute", 0)), second=0, microsecond=0)
            diff_sec = (ref - sched_dt).total_seconds()
            if 0 <= diff_sec <= grace_seconds:
                if idle_ok:
                    s["last_triggered_date"] = today_str
                    due_now.append(dict(s))
                    changed = True
            elif diff_sec > grace_seconds:
                if s.get("last_missed_announced_date") != today_str and idle_ok:
                    s["last_missed_announced_date"] = today_str
                    missed.append(dict(s))
                    changed = True

        if changed:
            self._save_raw(doc)
        return due_now, missed


def filter_safe_routine_steps(routine: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Strip any step requiring 'confirm action' for scheduled autonomous runs."""
    safe_steps: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for step in routine.get("steps", []):
        act = str(step.get("action") or "")
        if act in _RISKY_ACTIONS:
            skipped.append(act)
        else:
            safe_steps.append(step)
    filtered = dict(routine)
    filtered["steps"] = safe_steps
    return filtered, skipped


def handle_schedule_command(
    text: str,
    config: Dict[str, Any],
    store: ScheduleStore,
    *,
    confirm_fn: Optional[Callable[[str], bool]] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("schedules_enabled", True):
        return None
    tail = _strip_wake(text)
    if not tail:
        return None
    low = _norm(tail)

    if low in ("list my schedules", "what schedules do i have", "show my schedules", "my schedules"):
        items = store.list_schedules()
        if not items:
            return {"reply": "You have no scheduled routines.", "spoken": False}
        desc = [f"{s['label']} -> {s['routine']}" for s in items]
        return {"reply": f"You have {len(items)} scheduled routine{'s' if len(items) != 1 else ''}: " + "; ".join(desc) + ".", "spoken": False}

    m_can = re.match(r"^(?:cancel|delete|remove)\s+schedule\s+(.+)$", tail, flags=re.I)
    if m_can:
        q = m_can.group(1).strip()
        hit = store.find_schedule(q)
        if not hit:
            return {"reply": f"I couldn't find a schedule matching {q}.", "spoken": False}
        if confirm_fn is not None and not confirm_fn(f"cancel schedule '{hit['routine']}' ({hit['label']})"):
            return {"reply": f"Kept schedule '{hit['routine']}'.", "spoken": False}
        store.cancel_schedule(str(hit["id"]))
        return {"reply": f"Cancelled schedule for {hit['routine']}.", "spoken": False}

    m_add = re.match(
        r"^every\s+(weekday|weekdays|day|daily|weekend|weekends|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+at\s+([0-9:]+\s*(?:am|pm)?)\s+(?:run|start|trigger)\s+(.+)$",
        tail,
        flags=re.I,
    )
    if m_add:
        freq = m_add.group(1).lower()
        clk = _parse_clock(m_add.group(2))
        routine_name = m_add.group(3).strip(" .!?")
        if clk is None or not routine_name:
            return {"reply": "Could not understand that schedule time or routine name.", "spoken": False}
        if freq in ("weekday", "weekdays"):
            days = [0, 1, 2, 3, 4]
            freq_lbl = "weekdays"
        elif freq in ("day", "daily"):
            days = [0, 1, 2, 3, 4, 5, 6]
            freq_lbl = "every day"
        elif freq in ("weekend", "weekends"):
            days = [5, 6]
            freq_lbl = "weekends"
        else:
            days = [_DAY_WORDS[freq]]
            freq_lbl = f"every {freq.title()}"
        hour, minute = clk
        label = f"{freq_lbl} at {hour:02d}:{minute:02d}"
        try:
            item = store.add_schedule(days, hour, minute, routine_name, label)
            return {"reply": f"Scheduled {item['routine']} {label}. Runs only when Jarvis is open and idle.", "spoken": False}
        except ValueError as exc:
            return {"reply": str(exc), "spoken": False}

    return None


__all__ = [
    "MAX_SCHEDULES",
    "SCHEDULES_PATH",
    "ScheduleStore",
    "filter_safe_routine_steps",
    "handle_schedule_command",
]

"""A3: Local Calendar with deterministic date parsing, optional pre-event reminders, and .ics export.

Stored atomically in %USERPROFILE%\\.openjarvis\\events.json (replaces linking a Google account).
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

EVENTS_PATH = Path.home() / ".openjarvis" / "events.json"
DEFAULT_ICS_PATH = Path(__file__).resolve().parent / "calendar-export.ics"

_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _strip_wake(text: str) -> str:
    s = re.sub(r"^\s*(?:hey\s+jarvis|jarvis)[,:\s]*", "", (text or "").strip(), flags=re.I)
    s = re.sub(r"[\s,.!?]+please[\s,.!?]*$", "", s, flags=re.I)
    return s.strip()


def _norm(text: str) -> str:
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", cleaned)).strip()


def parse_event_datetime(text: str, now: Optional[datetime] = None) -> Tuple[Optional[datetime], str]:
    """Deterministically parse date + optional time from text, returning (dt, remaining_title)."""
    ref = now or datetime.now()
    work = str(text or "").strip()

    # 1. Parse time first
    hour, minute = 9, 0
    has_time = False
    m_time = re.search(
        r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b",
        work,
        flags=re.I,
    )
    # Require either 'at ', ':', or am/pm so numbers like '5 March' aren't read as 5:00
    m_at_time = re.search(
        r"(?:\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b|\b(\d{1,2}):(\d{2})\s*(am|pm)?\b|\b(\d{1,2})\s*(am|pm)\b)",
        work,
        flags=re.I,
    )
    if m_at_time:
        has_time = True
        if m_at_time.group(1):
            h_s, m_s, ap = m_at_time.group(1), m_at_time.group(2), m_at_time.group(3)
        elif m_at_time.group(4):
            h_s, m_s, ap = m_at_time.group(4), m_at_time.group(5), m_at_time.group(6)
        else:
            h_s, m_s, ap = m_at_time.group(7), None, m_at_time.group(8)
        hour = int(h_s)
        minute = int(m_s or 0)
        if ap:
            apl = ap.lower()
            if "p" in apl and hour < 12:
                hour += 12
            elif "a" in apl and hour == 12:
                hour = 0
        work = (work[:m_at_time.start()] + " " + work[m_at_time.end():]).strip()

    target_date = None
    # Explicit YYYY-MM-DD
    m_iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", work)
    if m_iso:
        try:
            target_date = datetime(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))).date()
            work = (work[:m_iso.start()] + " " + work[m_iso.end():]).strip()
        except ValueError:
            pass

    # Day Month / Month Day (e.g. '14 February' or 'March 5')
    if target_date is None:
        mon_pat = "|".join(_MONTHS.keys())
        m_dm = re.search(rf"\b(?:on\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+({mon_pat})(?:\s+(\d{{4}}))?\b", work, flags=re.I)
        m_md = re.search(rf"\b(?:on\s+)?({mon_pat})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", work, flags=re.I)
        if m_dm:
            day = int(m_dm.group(1))
            mon = _MONTHS[m_dm.group(2).lower()]
            yr = int(m_dm.group(3)) if m_dm.group(3) else ref.year
            try:
                cand = datetime(yr, mon, day).date()
                if not m_dm.group(3) and cand < ref.date():
                    cand = datetime(yr + 1, mon, day).date()
                target_date = cand
                work = (work[:m_dm.start()] + " " + work[m_dm.end():]).strip()
            except ValueError:
                pass
        elif m_md:
            mon = _MONTHS[m_md.group(1).lower()]
            day = int(m_md.group(2))
            yr = int(m_md.group(3)) if m_md.group(3) else ref.year
            try:
                cand = datetime(yr, mon, day).date()
                if not m_md.group(3) and cand < ref.date():
                    cand = datetime(yr + 1, mon, day).date()
                target_date = cand
                work = (work[:m_md.start()] + " " + work[m_md.end():]).strip()
            except ValueError:
                pass

    # tomorrow / today / next weekday
    if target_date is None:
        m_dayword = re.search(r"\b(today|tomorrow)\b", work, flags=re.I)
        if m_dayword:
            wd = m_dayword.group(1).lower()
            target_date = ref.date() if wd == "today" else (ref.date() + timedelta(days=1))
            work = (work[:m_dayword.start()] + " " + work[m_dayword.end():]).strip()

    if target_date is None:
        wk_pat = "|".join(_WEEKDAYS.keys())
        m_wk = re.search(rf"\b(?:(next|this|on)\s+)?({wk_pat})\b", work, flags=re.I)
        if m_wk:
            wanted = _WEEKDAYS[m_wk.group(2).lower()]
            delta = (wanted - ref.weekday()) % 7
            if m_wk.group(1) and m_wk.group(1).lower() == "next":
                delta = delta + 7 if delta == 0 else delta
            elif delta == 0 and has_time and datetime.combine(ref.date(), datetime.min.time()).replace(hour=hour, minute=minute) <= ref:
                delta = 7
            target_date = ref.date() + timedelta(days=delta)
            work = (work[:m_wk.start()] + " " + work[m_wk.end():]).strip()

    if target_date is None and has_time:
        cand_dt = ref.replace(hour=max(0, min(23, hour)), minute=max(0, min(59, minute)), second=0, microsecond=0)
        if cand_dt <= ref:
            cand_dt += timedelta(days=1)
        return cand_dt, re.sub(r"\s+", " ", work).strip(" ,.-")

    if target_date is None:
        return None, re.sub(r"\s+", " ", work).strip(" ,.-")

    dt = datetime(target_date.year, target_date.month, target_date.day, max(0, min(23, hour)), max(0, min(59, minute)))
    cleaned_title = re.sub(r"\s+", " ", re.sub(r"\b(?:on|at|for)\s*$", "", work, flags=re.I)).strip(" ,.-")
    return dt, cleaned_title


class CalendarStore:
    def __init__(self, path: Any = EVENTS_PATH) -> None:
        self.path = Path(path)

    def _load_raw(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {"version": 1, "events": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("events"), list):
                return data
        except Exception:
            pass
        return {"version": 1, "events": []}

    def _save_raw(self, doc: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def list_events(self) -> List[Dict[str, Any]]:
        ev = list(self._load_raw().get("events", []))
        ev.sort(key=lambda e: float(e.get("start_ts", 0.0)))
        return ev

    def add_event(self, title: str, start_dt: datetime, duration_minutes: int = 60) -> Dict[str, Any]:
        doc = self._load_raw()
        item = {
            "id": uuid.uuid4().hex[:8],
            "title": str(title or "").strip()[:200],
            "start_ts": start_dt.timestamp(),
            "start_iso": start_dt.strftime("%Y-%m-%d %H:%M"),
            "duration_minutes": max(5, int(duration_minutes)),
            "created_at": time.time(),
        }
        doc["events"].append(item)
        self._save_raw(doc)
        return item

    def events_in_range(self, start_dt: datetime, end_dt: datetime) -> List[Dict[str, Any]]:
        lo, hi = start_dt.timestamp(), end_dt.timestamp()
        return [e for e in self.list_events() if lo <= float(e.get("start_ts", 0.0)) < hi]

    def find_event(self, query: str) -> Optional[Dict[str, Any]]:
        qn = _norm(query)
        if not qn:
            return None
        evs = self.list_events()
        for e in evs:
            if _norm(e.get("title", "")) == qn:
                return e
        for e in evs:
            if qn in _norm(e.get("title", "")):
                return e
        best = None
        for e in evs:
            r = difflib.SequenceMatcher(None, qn, _norm(e.get("title", ""))).ratio()
            if r >= 0.65 and (best is None or r > best[0]):
                best = (r, e)
        return best[1] if best else None

    def move_event(self, query: str, new_dt: datetime) -> Optional[Dict[str, Any]]:
        hit = self.find_event(query)
        if not hit:
            return None
        doc = self._load_raw()
        for e in doc["events"]:
            if e.get("id") == hit.get("id"):
                # Preserve previous time-of-day if new_dt defaulted to 09:00? Caller passes parsed time or old time.
                e["start_ts"] = new_dt.timestamp()
                e["start_iso"] = new_dt.strftime("%Y-%m-%d %H:%M")
                self._save_raw(doc)
                return e
        return None

    def cancel_event(self, event_id: str) -> bool:
        doc = self._load_raw()
        before = len(doc["events"])
        doc["events"] = [e for e in doc["events"] if e.get("id") != event_id]
        if len(doc["events"]) != before:
            self._save_raw(doc)
            return True
        return False

    def export_ics(self, out_path: Path = DEFAULT_ICS_PATH) -> Tuple[Path, int]:
        evs = self.list_events()
        lines = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//OpenJarvis Local//Jarvis Calendar//EN",
        ]
        for e in evs:
            dt = datetime.fromtimestamp(float(e.get("start_ts", 0.0)))
            end_dt = dt + timedelta(minutes=int(e.get("duration_minutes", 60)))
            title = str(e.get("title") or "Event").replace("\n", " ").replace(",", "\\,").replace(";", "\\;")
            lines.extend([
                "BEGIN:VEVENT",
                f"UID:{e.get('id', uuid.uuid4().hex)}@jarvis.local",
                f"DTSTAMP:{datetime.now().strftime('%Y%m%dT%H%M%S')}",
                f"DTSTART:{dt.strftime('%Y%m%dT%H%M%S')}",
                f"DTEND:{end_dt.strftime('%Y%m%dT%H%M%S')}",
                f"SUMMARY:{title}",
                "END:VEVENT",
            ])
        lines.append("END:VCALENDAR")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp.ics")
        tmp.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path, len(evs)


def _fmt_event(e: Dict[str, Any]) -> str:
    dt = datetime.fromtimestamp(float(e.get("start_ts", 0.0)))
    t_str = dt.strftime("%I:%M %p").lstrip("0")
    return f"{e.get('title')} on {dt.strftime('%A, %B')} {dt.day} at {t_str}"


def handle_calendar_command(
    text: str,
    config: Dict[str, Any],
    store: CalendarStore,
    *,
    confirm_fn: Optional[Callable[[str], bool]] = None,
    reminders_store: Any = None,
    ics_path: Path = DEFAULT_ICS_PATH,
    now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("calendar_enabled", True):
        return None
    ref = now or datetime.now()
    tail = _strip_wake(text)
    if not tail:
        return None
    low = _norm(tail)

    # Export .ics
    if any(p in low for p in ("export calendar", "export my calendar", "export events", "export my events")):
        out_p, cnt = store.export_ics(ics_path)
        return {"reply": f"Exported {cnt} event{'s' if cnt != 1 else ''} to {out_p.name} in Desktop Jarvis.", "spoken": False}

    # Add event
    m_add = re.match(r"^(?:add\s+event|schedule\s+event|new\s+event)[:\s]+(.+)$", tail, flags=re.I)
    if m_add:
        body = m_add.group(1).strip()
        dt, title = parse_event_datetime(body, now=ref)
        if dt is None or not title:
            return {"reply": "Please specify the event name and when it happens, for example 'add event: dentist Friday at 4 pm'.", "spoken": False}
        ev = store.add_event(title, dt)
        lead_min = max(0, int(config.get("calendar_reminder_minutes", 30) or 30))
        if reminders_store is not None and lead_min > 0:
            rem_ts = dt.timestamp() - (lead_min * 60)
            if rem_ts > ref.timestamp():
                try:
                    reminders_store.add("reminder", f"Upcoming event: {ev['title']}", rem_ts)
                except Exception:
                    pass
        return {"reply": f"Added event {_fmt_event(ev)}.", "spoken": False}

    # What's on today / tomorrow / this week
    if re.fullmatch(r"(?:whats|what is|show|list)\s+(?:my\s+)?(?:calendar\s+|schedule\s+)?(?:on\s+)?today", low):
        start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        evs = store.events_in_range(start, start + timedelta(days=1))
        if not evs:
            return {"reply": "You have no events scheduled for today.", "spoken": False}
        return {"reply": "Today: " + "; ".join(_fmt_event(e) for e in evs[:6]) + ".", "spoken": False}

    if re.fullmatch(r"(?:whats|what is|show|list)\s+(?:my\s+)?(?:calendar\s+|schedule\s+)?(?:on\s+)?tomorrow", low):
        start = (ref + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        evs = store.events_in_range(start, start + timedelta(days=1))
        if not evs:
            return {"reply": "You have nothing scheduled for tomorrow.", "spoken": False}
        return {"reply": "Tomorrow: " + "; ".join(_fmt_event(e) for e in evs[:6]) + ".", "spoken": False}

    if re.fullmatch(r"(?:whats|what is|show|list)\s+(?:my\s+)?(?:calendar\s+|schedule\s+)?(?:on\s+)?this\s+week", low):
        start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        evs = store.events_in_range(start, start + timedelta(days=7))
        if not evs:
            return {"reply": "You have no events scheduled this week.", "spoken": False}
        return {"reply": "This week: " + "; ".join(_fmt_event(e) for e in evs[:8]) + ".", "spoken": False}

    # Move event
    m_mv = re.match(r"^(?:move|reschedule)\s+(?:event\s+)?(.+?)\s+to\s+(.+)$", tail, flags=re.I)
    if m_mv:
        q = m_mv.group(1).strip()
        when_str = m_mv.group(2).strip()
        existing = store.find_event(q)
        if not existing:
            return {"reply": f"I couldn't find an event matching {q}.", "spoken": False}
        dt_new, _ = parse_event_datetime(when_str, now=ref)
        if dt_new is None:
            return {"reply": f"I didn't understand the new date or time '{when_str}'.", "spoken": False}
        # Preserve original time-of-day if caller didn't give an explicit clock time
        if not re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", when_str, flags=re.I):
            old_dt = datetime.fromtimestamp(float(existing.get("start_ts", 0.0)))
            dt_new = dt_new.replace(hour=old_dt.hour, minute=old_dt.minute)
        moved = store.move_event(q, dt_new)
        if not moved:
            return {"reply": f"Could not move {q}.", "spoken": False}
        return {"reply": f"Moved {_fmt_event(moved)}.", "spoken": False}

    # Cancel event (requires 'confirm action')
    m_can = re.match(r"^(?:cancel|delete|remove)\s+event\s+(.+)$", tail, flags=re.I)
    if m_can:
        q = m_can.group(1).strip()
        hit = store.find_event(q)
        if not hit:
            return {"reply": f"I couldn't find an event matching {q}.", "spoken": False}
        if confirm_fn is not None and not confirm_fn(f"cancel the event '{hit['title']}'"):
            return {"reply": f"Kept the event '{hit['title']}'.", "spoken": False}
        store.cancel_event(str(hit["id"]))
        return {"reply": f"Cancelled event '{hit['title']}'.", "spoken": False}

    return None


__all__ = ["CalendarStore", "DEFAULT_ICS_PATH", "EVENTS_PATH", "handle_calendar_command", "parse_event_datetime"]

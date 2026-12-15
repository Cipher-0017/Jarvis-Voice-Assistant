"""C3: Focus sessions (quiet cues, screen-only alerts, countdown state, optional end routine)."""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, Optional


def parse_focus_command(text: str) -> Optional[Dict[str, Any]]:
    raw = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower()).strip()
    raw = re.sub(r"^(?:hey\s+jarvis|jarvis)\s+", "", raw).strip()
    if not raw:
        return None
    if raw in (
        "end focus",
        "end focus session",
        "stop focus",
        "stop focus session",
        "cancel focus",
        "exit focus mode",
    ):
        return {"action": "stop"}
    m = re.fullmatch(
        r"(?:start|begin|set)\s+(?:a\s+)?(?:(\d+)\s*(?:minute|minutes|min|mins|hour|hours|hr|hrs)\s+)?focus(?:\s+session|\s+mode)?(?:\s+(?:for\s+)?(\d+)\s*(minute|minutes|min|mins|hour|hours|hr|hrs))?",
        raw,
    )
    if m:
        mins = 25
        if m.group(1):
            mins = int(m.group(1))
        elif m.group(2):
            qty = int(m.group(2))
            unit = m.group(3) or "min"
            mins = qty * 60 if unit.startswith("h") else qty
        mins = max(1, min(240, mins))
        return {"action": "start", "minutes": mins}
    return None


class FocusManager:
    """Thread-safe timed focus session state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.active = False
        self.started_at = 0.0
        self.ends_at = 0.0
        self.minutes = 25
        self.label = ""

    def start(self, minutes: int = 25, label: str = "Focus session") -> Dict[str, Any]:
        now = time.time()
        mins = max(1, min(240, int(minutes)))
        with self._lock:
            self.active = True
            self.started_at = now
            self.ends_at = now + mins * 60.0
            self.minutes = mins
            self.label = label
            return self.status(now_ts=now)

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            was_active = self.active
            self.active = False
            self.ends_at = 0.0
            return {"was_active": was_active, "active": False}

    def is_active(self, now_ts: Optional[float] = None) -> bool:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            return self.active and now < self.ends_at

    def check_finished(self, now_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            if not self.active:
                return None
            if now >= self.ends_at:
                mins = self.minutes
                lbl = self.label
                self.active = False
                self.ends_at = 0.0
                return {"finished": True, "minutes": mins, "label": lbl}
            return None

    def status(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            rem = max(0, int(round(self.ends_at - now))) if self.active else 0
            return {
                "active": bool(self.active and rem > 0),
                "ends_at": self.ends_at,
                "remaining_sec": rem,
                "minutes": self.minutes,
                "label": self.label,
            }


__all__ = ["FocusManager", "parse_focus_command"]

"""Diagnostics, Good Morning briefing, read-only proactive alerts, and live HUD metrics.

- Uses lightweight Windows ctypes APIs (GetSystemTimes, GlobalMemoryStatusEx)
  and shutil.disk_usage so 2-5 s HUD polling adds near-zero CPU overhead, plus
  read-only `nvidia-smi` queries capped with a short TTL.
- Proactive alerts never run commands, never interrupt speech/conversation,
  never speak while muted or inside quiet hours (screen-only during quiet hours).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import jarvis_cues

logger = logging.getLogger("jarvis_status")

# Track previous Windows idle/kernel/user ticks for lightweight CPU% measurement
_PREV_CPU_TICKS: Optional[Tuple[int, int, int]] = None


def read_cpu_percent() -> float:
    """Fast CPU utilization percent using Windows GetSystemTimes (no subprocess)."""
    global _PREV_CPU_TICKS
    if os.name != "nt":
        return 0.0
    try:
        import ctypes
        from ctypes import wintypes

        idle = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return 0.0

        def _ft(ft: Any) -> int:
            return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

        cur = (_ft(idle), _ft(kernel), _ft(user))
        prev = _PREV_CPU_TICKS
        _PREV_CPU_TICKS = cur
        if prev is None:
            return 0.0
        d_idle = cur[0] - prev[0]
        d_total = (cur[1] - prev[1]) + (cur[2] - prev[2])
        if d_total <= 0:
            return 0.0
        busy = max(0.0, 1.0 - (d_idle / float(d_total)))
        return round(min(100.0, busy * 100.0), 1)
    except Exception:
        return 0.0


def read_ram_stats() -> Dict[str, Any]:
    """Fast RAM stats using Windows GlobalMemoryStatusEx."""
    if os.name != "nt":
        return {"used_gb": 0.0, "total_gb": 0.0, "percent": 0}
    try:
        import ctypes
        from ctypes import wintypes

        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("sullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        ms = _MEMSTAT()
        ms.dwLength = ctypes.sizeof(ms)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return {"used_gb": 0.0, "total_gb": 0.0, "percent": 0}
        tot_gb = round(ms.ullTotalPhys / (1024.0 ** 3), 1)
        avail_gb = round(ms.ullAvailPhys / (1024.0 ** 3), 1)
        return {
            "used_gb": round(max(0.0, tot_gb - avail_gb), 1),
            "free_gb": avail_gb,
            "total_gb": tot_gb,
            "percent": int(ms.dwMemoryLoad),
        }
    except Exception:
        return {"used_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0, "percent": 0}


_GPU_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def read_gpu_stats(ttl_seconds: float = 2.0) -> Dict[str, Any]:
    """Read-only GPU stats via nvidia-smi with short cache."""
    now = time.monotonic()
    if _GPU_CACHE["data"] is not None and (now - _GPU_CACHE["ts"]) < ttl_seconds:
        return dict(_GPU_CACHE["data"])
    res: Dict[str, Any] = {
        "ok": False,
        "gpu_util": None,
        "gpu_temp_c": None,
        "vram_used_mb": None,
        "vram_free_mb": None,
        "vram_total_mb": None,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 5:
            res = {
                "ok": True,
                "gpu_util": int(round(float(parts[0]))),
                "gpu_temp_c": int(round(float(parts[1]))),
                "vram_used_mb": int(round(float(parts[2]))),
                "vram_free_mb": int(round(float(parts[3]))),
                "vram_total_mb": int(round(float(parts[4]))),
            }
    except Exception:
        pass
    _GPU_CACHE["ts"] = now
    _GPU_CACHE["data"] = dict(res)
    return res


def read_disk_free_gb(drive: str = "C:\\") -> float:
    try:
        usage = shutil.disk_usage(drive)
        return round(usage.free / (1024.0 ** 3), 1)
    except Exception:
        return 0.0


def read_recent_log_errors(log_path: Path, *, limit: int = 4) -> List[str]:
    """Return recent ERROR/WARNING summaries without leaking transcripts or quotes."""
    if not log_path.is_file():
        return []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-250:]
    except Exception:
        return []
    out: List[str] = []
    for ln in reversed(lines):
        if " ERROR " in ln or " WARNING " in ln:
            # Redact anything inside single/double quotes (never expose transcripts/notes).
            sanitized = re.sub(r"(['\"]).*?\1", "[redacted]", ln)
            out.append(sanitized[:180])
            if len(out) >= limit:
                break
    out.reverse()
    return out


def collect_hud_snapshot(
    *,
    reminders_store: Any = None,
    todo_store: Any = None,
) -> Dict[str, Any]:
    ram = read_ram_stats()
    gpu = read_gpu_stats(ttl_seconds=2.5)
    disk_gb = read_disk_free_gb("C:\\")
    upcoming: List[Dict[str, Any]] = []
    if reminders_store is not None:
        try:
            for item in reminders_store.list_active()[:4]:
                upcoming.append(
                    {
                        "id": item.get("id", ""),
                        "kind": item.get("kind", "reminder"),
                        "title": item.get("title", ""),
                        "due_at": float(item.get("due_at", 0.0)),
                        "status": item.get("status", "active"),
                    }
                )
        except Exception:
            pass
    return {
        "cpu_pct": read_cpu_percent(),
        "ram_used_gb": ram.get("used_gb", 0.0),
        "ram_total_gb": ram.get("total_gb", 0.0),
        "ram_pct": ram.get("percent", 0),
        "gpu_util": gpu.get("gpu_util"),
        "gpu_temp_c": gpu.get("gpu_temp_c"),
        "vram_used_mb": gpu.get("vram_used_mb"),
        "vram_free_mb": gpu.get("vram_free_mb"),
        "vram_total_mb": gpu.get("vram_total_mb"),
        "disk_free_gb": disk_gb,
        "upcoming_reminders": upcoming,
        "todo_items": (todo_store.hud_summary(limit=8) if todo_store is not None else []),
    }


def _today_daily_note_titles(db_path: Path, now: datetime) -> List[str]:
    if not db_path.is_file():
        return []
    import sqlite3

    stamp_variants = (now.strftime("%Y-%m-%d"), now.strftime("%Y.%m.%d"))
    try:
        uri = f"file:///{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT DISTINCT title, source_id FROM knowledge_chunks WHERE deleted_at IS NULL AND source = 'obsidian'"
        ).fetchall()
        conn.close()
        titles: List[str] = []
        for r in rows:
            t = str(r["title"] or r["source_id"] or "").strip()
            if any(sv in t or sv in str(r["source_id"] or "") for sv in stamp_variants):
                if t and t not in titles:
                    titles.append(t)
        return titles[:5]
    except Exception:
        return []


def build_morning_briefing(
    config: Dict[str, Any],
    *,
    reminders_store: Any = None,
    todo_store: Any = None,
    calendar_store: Any = None,
    weather_fetcher: Optional[Callable[[str], Tuple[bool, str, Dict[str, Any]]]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, str]:
    ref = now or datetime.now()
    call = str(config.get("address_as") or "sir").strip() or "sir"
    city = str(config.get("weather_city") or "").strip()

    date_str = f"{ref.strftime('%A, %B')} {ref.day}, {ref.year}"
    time_str = ref.strftime("%I:%M %p").lstrip("0")

    wx_spoken = ""
    if weather_fetcher is not None and city:
        ok_wx, wx_txt, _ = weather_fetcher(city)
        if ok_wx:
            wx_spoken = wx_txt

    due_today = reminders_store.due_today(now=ref) if reminders_store is not None else []
    rem_lines: List[str] = []
    for it in due_today[:6]:
        dt = datetime.fromtimestamp(float(it.get("due_at", 0.0)))
        rem_lines.append(f"- {it.get('title')} ({dt.strftime('%I:%M %p').lstrip('0')})")

    todos_open = todo_store.list_items(include_done=False) if todo_store is not None else []
    cal_today = []
    if calendar_store is not None:
        from datetime import timedelta as _td
        s_day = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        cal_today = calendar_store.events_in_range(s_day, s_day + _td(days=1))

    note_titles: List[str] = []
    if config.get("briefing_include_daily_notes", False):
        db_p = Path(str(config.get("notes_db_path") or (Path.home() / ".openjarvis" / "knowledge.db")))
        note_titles = _today_daily_note_titles(db_p, ref)

    spoken_parts = [f"Good morning, {call}. It is {time_str} on {date_str}."]
    if wx_spoken:
        spoken_parts.append(wx_spoken)
    if cal_today:
        nc = len(cal_today)
        first_c = cal_today[0]
        c_dt = datetime.fromtimestamp(float(first_c.get("start_ts", 0.0)))
        spoken_parts.append(
            f"You have {nc} calendar event{'s' if nc != 1 else ''} today, "
            f"starting with {first_c.get('title')} at {c_dt.strftime('%I:%M %p').lstrip('0')}."
        )
    if due_today:
        n = len(due_today)
        noun = "reminder" if n == 1 else "reminders"
        spoken_parts.append(f"You have {n} {noun} due today, starting with {due_today[0].get('title')}.")
    else:
        spoken_parts.append("You have no reminders scheduled for today.")
    if todos_open:
        top3 = ", ".join(str(t.get("title") or "") for t in todos_open[:3])
        spoken_parts.append(f"To-do list: {len(todos_open)} open, top items: {top3}.")
    if note_titles:
        spoken_parts.append("Daily notes for today: " + ", ".join(note_titles) + ".")

    screen_lines = [f"Good morning, {call}.", f"Time: {time_str} | Date: {date_str}"]
    if wx_spoken:
        screen_lines.append(f"Weather ({city}): {wx_spoken}")
    if cal_today:
        ev_strs = [
            f"- {e.get('title')} ({datetime.fromtimestamp(float(e.get('start_ts', 0.0))).strftime('%I:%M %p').lstrip('0')})"
            for e in cal_today[:6]
        ]
        screen_lines.append("Calendar today:\n" + "\n".join(ev_strs))
    else:
        screen_lines.append("Calendar today: none")
    if rem_lines:
        screen_lines.append("Reminders today:\n" + "\n".join(rem_lines))
    else:
        screen_lines.append("Reminders today: none")
    if todos_open:
        t_lines = [f"- {t.get('title')}" for t in todos_open[:6]]
        screen_lines.append(f"To-do list ({len(todos_open)} open):\n" + "\n".join(t_lines))
    if note_titles:
        screen_lines.append("Today's daily notes: " + ", ".join(note_titles))

    return {
        "spoken": " ".join(spoken_parts),
        "screen": "\n".join(screen_lines),
    }


def build_diagnostics_report(
    config: Dict[str, Any],
    *,
    mic_snapshot: Optional[Dict[str, Any]] = None,
    backend_ok: bool = False,
    ui_connected: bool = False,
    log_path: Path = Path(__file__).resolve().parent / "voice.log",
) -> Dict[str, str]:
    hud = collect_hud_snapshot()
    mic_name = str((mic_snapshot or {}).get("name") or "unknown")
    model = str(config.get("model") or "qwen3.5:9b")
    errors = read_recent_log_errors(log_path, limit=3)

    gpu_s = (
        f"{hud['gpu_temp_c']} C, VRAM {hud['vram_used_mb']}/{hud['vram_total_mb']} MB ({hud['vram_free_mb']} MB free)"
        if hud.get("gpu_temp_c") is not None
        else "GPU unavailable"
    )
    spoken = (
        f"System status: backend is {'online' if backend_ok else 'offline'}, "
        f"microphone is {mic_name}, CPU is {hud['cpu_pct']} percent, "
        f"RAM {hud['ram_used_gb']} of {hud['ram_total_gb']} gigabytes"
        + (f", GPU {hud['gpu_temp_c']} degrees Celsius with {hud['vram_free_mb']} megabytes free VRAM." if hud.get("gpu_temp_c") is not None else ".")
    )
    screen = "\n".join(
        [
            f"Backend: {'Connected' if backend_ok else 'Offline'} | Model: {model}",
            f"Mic: {mic_name} | UI: {'Connected' if ui_connected else 'Not connected'}",
            f"CPU: {hud['cpu_pct']}% | RAM: {hud['ram_used_gb']}/{hud['ram_total_gb']} GB ({hud['ram_pct']}%)",
            f"GPU: {gpu_s} | Disk C free: {hud['disk_free_gb']} GB",
            "Recent log warnings/errors: " + ("; ".join(errors) if errors else "none"),
        ]
    )
    return {"spoken": spoken, "screen": screen}


class ProactiveAlertMonitor:
    """Read-only periodic health monitor with per-alert cooldowns and quiet hours."""

    def __init__(self) -> None:
        self._last_sent: Dict[str, float] = {}

    def evaluate(
        self,
        config: Dict[str, Any],
        *,
        hud: Dict[str, Any],
        backend_ok: bool,
        mic_flat_seconds_active: float = 0.0,
        now_ts: Optional[float] = None,
    ) -> List[Dict[str, str]]:
        if not config.get("alerts_enabled", True):
            return []
        now_v = time.time() if now_ts is None else float(now_ts)
        cooldown = max(60.0, float(config.get("alert_cooldown_seconds", 600.0) or 600.0))

        triggered: List[Tuple[str, str]] = []
        temp = hud.get("gpu_temp_c")
        if temp is not None and int(temp) >= int(config.get("alert_gpu_temp_c", 83)):
            triggered.append(("gpu_temp", f"Warning: GPU temperature is {temp} degrees Celsius."))
        vram_free = hud.get("vram_free_mb")
        if vram_free is not None and int(vram_free) <= int(config.get("alert_vram_free_mb", 120)):
            triggered.append(("vram_low", f"Warning: free video memory is down to {vram_free} megabytes."))
        disk_gb = hud.get("disk_free_gb", 999.0)
        if float(disk_gb) <= float(config.get("alert_disk_free_gb", 10.0)):
            triggered.append(("disk_low", f"Warning: free space on drive C is low at {disk_gb} gigabytes."))
        if not backend_ok:
            triggered.append(("backend_down", "The local Jarvis backend appears offline."))
        if mic_flat_seconds_active >= float(config.get("alert_mic_flat_seconds", 90.0)):
            triggered.append(("mic_silent", "Your microphone signal has been flat for a while."))

        out: List[Dict[str, str]] = []
        quiet = jarvis_cues.in_quiet_hours(str(config.get("quiet_hours", "23:00-07:00")))
        for key, msg in triggered:
            last = self._last_sent.get(key, 0.0)
            if (now_v - last) < cooldown:
                continue
            self._last_sent[key] = now_v
            out.append({"key": key, "message": msg, "quiet_hours": quiet})
        return out


__all__ = [
    "ProactiveAlertMonitor",
    "build_diagnostics_report",
    "build_morning_briefing",
    "collect_hud_snapshot",
    "read_cpu_percent",
    "read_disk_free_gb",
    "read_gpu_stats",
    "read_ram_stats",
    "read_recent_log_errors",
]

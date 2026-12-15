"""Local-only visual interface hub and web server for Jarvis voice assistant.

Security properties:
- Binds exclusively to ``127.0.0.1:<ui_port>``.
- Validates ``Host`` (strictly ``127.0.0.1:<port>`` or ``localhost:<port>``),
  ``Origin`` (strict same-origin on state changes, rejected whenever foreign),
  and ``Sec-Fetch-Site`` (rejects cross-site).
- Serves a single self-contained HTML file with zero external hosts/requests,
  strict per-response nonce CSP (no ``unsafe-inline``, no ``unsafe-eval``),
  no CORS headers, and ``X-Frame-Options: DENY``.
- State-changing endpoints (``POST /api/*``: approve, deny, mute, stop, input)
  require an authenticated session obtained by exchanging a single-use launch
  ticket (``?ticket=...`` -> ``HttpOnly; SameSite=Strict`` cookie + CSRF token
  stripped via ``302 /`` redirect). Any sessionless viewer is read-only.
- Never writes transcripts, note text, or secrets to disk or logs.
"""

from __future__ import annotations

import collections
import hashlib
import hmac
import json
import logging
import os
import queue
import secrets
import shutil
import subprocess
import sys
import threading
import time
from http import cookies as http_cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, urlsplit

SCRIPT_DIR = Path(__file__).resolve().parent
HTML_PATH = SCRIPT_DIR / "ui" / "index.html"
HUD_HTML_PATH = SCRIPT_DIR / "ui" / "hud.html"
UI_PREFS_PATH = SCRIPT_DIR / "ui_prefs.json"
DEFAULT_UI_PORT = 8765
DEFAULT_MAX_EVENTS = 200


def resolve_ui_html_path(style: str = "hud") -> Path:
    st = str(style or "hud").strip().lower()
    if st == "classic":
        return HTML_PATH
    return HUD_HTML_PATH if HUD_HTML_PATH.is_file() else HTML_PATH


def query_free_vram_mb() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        ).strip()
        if out:
            return int(float(out.splitlines()[0].strip()))
    except Exception:
        pass
    return None


def resolve_render_mode(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve ui_render_mode ('auto'|'cpu'|'gpu') against free VRAM >= 1500 MiB."""
    req = str(config.get("ui_render_mode", "auto") or "auto").strip().lower()
    if req not in ("auto", "cpu", "gpu"):
        req = "auto"
    free_mb = query_free_vram_mb()
    if req == "cpu":
        return {"requested": req, "resolved": "cpu", "disable_gpu": True, "free_vram_mb": free_mb}
    if req == "gpu":
        return {"requested": req, "resolved": "gpu", "disable_gpu": False, "free_vram_mb": free_mb}
    use_gpu = free_mb is not None and free_mb >= 1500
    return {
        "requested": "auto",
        "resolved": "gpu" if use_gpu else "cpu",
        "disable_gpu": not use_gpu,
        "free_vram_mb": free_mb,
    }


def load_ui_prefs(path: Path = UI_PREFS_PATH) -> Dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_ui_prefs(prefs: Dict[str, Any], path: Path = UI_PREFS_PATH) -> bool:
    try:
        cur = load_ui_prefs(path)
        cur.update(prefs)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception:
        return False

logger = logging.getLogger("jarvis_ui")

_REDACT_KEYS = frozenset(
    {"token", "approval_token", "launch_ticket", "ticket", "csrf", "cookie", "authorization", "api_key"}
)

STATE_LABELS: Dict[str, str] = {
    "waiting": "Waiting for 'Hey Jarvis'",
    "listening": "Listening...",
    "thinking": "Thinking...",
    "thinking_hard": "Thinking hard...",
    "using_tool": "Using tool",
    "speaking": "Speaking",
    "needs_approval": "Permission required",
    "stopped": "Stopped",
    "muted": "Muted — press Ctrl+Alt+J to resume",
    "error": "Disconnected / Error",
}


def _find_msedge() -> Optional[str]:
    for name in ("msedge", "msedge.exe"):
        hit = shutil.which(name)
        if hit:
            return hit
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _sanitize_data(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in data.items():
        if str(key).lower() in _REDACT_KEYS:
            continue
        if isinstance(val, dict):
            out[key] = _sanitize_data(val)
        elif isinstance(val, (str, int, float, bool)) or val is None:
            out[key] = val
        elif isinstance(val, list):
            clean_list: List[Any] = []
            for item in val[:50]:
                if isinstance(item, dict):
                    clean_list.append(_sanitize_data(item))
                elif isinstance(item, (str, int, float, bool)) or item is None:
                    clean_list.append(item)
                else:
                    clean_list.append(str(item))
            out[key] = clean_list
        else:
            out[key] = str(val)
    return out


class JarvisUIHub:
    """Thread-safe in-memory ring buffer and SSE pub/sub hub."""

    def __init__(
        self,
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
        keep_history: bool = False,
        history_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._events: "collections.deque[Dict[str, Any]]" = collections.deque(
            maxlen=max(20, int(max_events))
        )
        self._next_id = 1
        self._keep_history = bool(keep_history)
        self._history_path = history_path or (SCRIPT_DIR / "ui_history.jsonl")
        self._subscribers: Set["queue.Queue[Dict[str, Any]]"] = set()
        self._last_mic_emit = 0.0

        self._snapshot: Dict[str, Any] = {
            "state": "waiting",
            "state_label": STATE_LABELS["waiting"],
            "state_detail": "",
            "tool_name": "",
            "mic_name": "",
            "mic_level": 0.0,
            "mic_flat": False,
            "stt_model": "",
            "backend_ok": False,
            "backend_reason": "",
            "muted": False,
            "you_said": "",
            "you_said_note": "",
            "jarvis_says": "",
            "spoken_prefix": "",
            "reply_shortened": False,
            "web_used": False,
            "action_warning": "",
            "pending_approvals": [],
            "due_reminders": [],
            "hud": {},
            "ui_theme": "aurora",
            "render_mode": "auto",
            "fps_cap": 30,
            "lite_mode": False,
            "lite_reason": "",
            "boot_checks": [],
            "routines": [],
            "focus_active": False,
            "focus_ends_at": 0.0,
            "focus_label": "",
            "screen_looking": False,
            "browser_tabs": [],
            "error_reason": "",
            "error_hint": "",
        }
        self._approvals_map: Dict[str, Dict[str, Any]] = {}
        self._approval_waiters: Dict[str, Dict[str, Any]] = {}
        self._due_reminders_map: Dict[str, Dict[str, Any]] = {}
        self._active_tools: List[str] = []
        self._last_speech_emit = 0.0

    def register_approval(
        self,
        action_id: str,
        *,
        tool: str = "",
        command: str = "",
        cwd: str = "",
        requester: str = "",
        description: str = "",
        summary: str = "",
        timeout_seconds: float = 60.0,
        ui_only: bool = False,
    ) -> Tuple[threading.Event, float]:
        """Register a pending approval so UI buttons can resolve it thread-safely."""
        ev = threading.Event()
        ttl = max(5.0, float(timeout_seconds))
        expires_at = time.time() + ttl
        with self._lock:
            self._approval_waiters[str(action_id)] = {
                "event": ev,
                "decision": None,
                "source": "",
                "ui_only": bool(ui_only),
            }
        self.emit(
            "approval_asked",
            id=str(action_id),
            tool=str(tool or ""),
            command=str(command or description or ""),
            cwd=str(cwd or ""),
            requester=str(requester or ""),
            description=str(description or ""),
            summary=str(summary or tool or "Permission required"),
            expires_at=expires_at,
            ui_only=bool(ui_only),
        )
        return ev, expires_at

    def resolve_approval(
        self, action_id: str, allowed: bool, *, source: str = "ui"
    ) -> bool:
        """Resolve an active approval (idempotent; first decision wins)."""
        aid = str(action_id or "")
        if not aid:
            return False
        with self._lock:
            waiter = self._approval_waiters.get(aid)
            if waiter is None:
                return False
            if waiter["event"].is_set():
                return False
            waiter["decision"] = bool(allowed)
            waiter["source"] = str(source or "ui")
            waiter["event"].set()
        self.emit("approval_resolved", id=aid, allowed=bool(allowed), source=source)
        return True

    def get_approval_decision(self, action_id: str) -> Optional[bool]:
        with self._lock:
            waiter = self._approval_waiters.get(str(action_id))
            return waiter.get("decision") if waiter is not None else None

    def get_active_tools(self) -> List[str]:
        with self._lock:
            return list(self._active_tools)

    def deny_all_approvals(self, *, source: str = "interrupt") -> int:
        """Deny all pending approvals cleanly (used on interrupt)."""
        with self._lock:
            pending_ids = list(self._approval_waiters.keys())
        denied = 0
        for aid in pending_ids:
            if self.resolve_approval(aid, False, source=source):
                denied += 1
        return denied

    def clear_approval(self, action_id: str) -> None:
        with self._lock:
            self._approval_waiters.pop(str(action_id), None)
            self._approvals_map.pop(str(action_id), None)

    def connected_clients(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def has_connected_clients(self) -> bool:
        return self.connected_clients() > 0

    def subscribe(self) -> "queue.Queue[Dict[str, Any]]":
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: "queue.Queue[Dict[str, Any]]") -> None:
        with self._lock:
            self._subscribers.discard(q)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._snapshot)
            snap["pending_approvals"] = [dict(v) for v in self._approvals_map.values()]
            snap["due_reminders"] = [dict(v) for v in self._due_reminders_map.values()]
            snap["connected_clients"] = len(self._subscribers)
            events = list(self._events)
        return {"snapshot": snap, "events": events}

    def emit_mic_level(
        self,
        level: float,
        mic_name: str = "",
        flat: Optional[bool] = None,
        bins: Optional[List[int]] = None,
    ) -> None:
        """Emit live mic level at ~10 Hz, ONLY while at least one page is connected."""
        now = time.monotonic()
        with self._lock:
            if not self._subscribers:
                return
            if (now - self._last_mic_emit) < 0.095:
                return
            self._last_mic_emit = now
            self._snapshot["mic_level"] = round(float(level), 1)
            if flat is not None:
                self._snapshot["mic_flat"] = bool(flat)
            if mic_name:
                self._snapshot["mic_name"] = str(mic_name)
            subs = list(self._subscribers)
            cur_flat = bool(self._snapshot["mic_flat"])
        pkt = {
            "event": "mic_level",
            "data": {
                "ts": time.time(),
                "level": round(float(level), 1),
                "mic_name": str(mic_name),
                "flat": cur_flat,
                "source": "mic",
                "bins": list(bins[:16]) if isinstance(bins, list) else [],
            },
        }
        self._fanout(subs, pkt)

    def emit_speech_level(self, level: float, bins: Optional[List[int]] = None) -> None:
        """Emit live TTS audio envelope at ~18 Hz while speaking (when UI connected)."""
        now = time.monotonic()
        with self._lock:
            if not self._subscribers:
                return
            if (now - self._last_speech_emit) < 0.055:
                return
            self._last_speech_emit = now
            subs = list(self._subscribers)
        pkt = {
            "event": "audio_level",
            "data": {
                "ts": time.time(),
                "source": "speech",
                "level": round(float(level), 1),
                "bins": list(bins[:16]) if isinstance(bins, list) else [],
            },
        }
        self._fanout(subs, pkt)

    def emit(self, event_type: str, **raw_data: Any) -> Dict[str, Any]:
        clean = _sanitize_data(raw_data)
        ts = time.time()
        with self._lock:
            ev_id = self._next_id
            self._next_id += 1
            entry: Dict[str, Any] = {
                "id": ev_id,
                "ts": ts,
                "type": str(event_type),
                "data": clean,
            }
            self._apply_snapshot_locked(str(event_type), clean)
            # High-frequency / internal UI sync events are never buffered into the activity ring.
            if event_type not in (
                "mic_level",
                "audio_level",
                "hud",
                "routines_list",
                "browser_tabs",
                "boot_status",
                "ui_prefs",
                "visual_quality",
            ):
                self._events.append(entry)
                if self._keep_history:
                    self._append_history_locked(entry)
            subs = list(self._subscribers)
            snap = dict(self._snapshot)
            snap["pending_approvals"] = [dict(v) for v in self._approvals_map.values()]
            snap["due_reminders"] = [dict(v) for v in self._due_reminders_map.values()]
            snap["connected_clients"] = len(self._subscribers)

        pkt = {"event": "hub_event", "data": {"entry": entry, "snapshot": snap}}
        self._fanout(subs, pkt)
        return entry

    def _apply_snapshot_locked(self, etype: str, data: Dict[str, Any]) -> None:
        s = self._snapshot
        if etype == "state":
            st = str(data.get("state") or "waiting")
            # Keep amber needs_approval visible while any approval awaits action (e.g. during prompt speech).
            if self._approvals_map and st not in ("needs_approval", "error", "stopped", "muted"):
                return
            s["state"] = st
            s["state_label"] = str(data.get("label") or STATE_LABELS.get(st, st))
            s["state_detail"] = str(data.get("detail") or "")
            if st == "using_tool":
                s["tool_name"] = str(data.get("tool") or data.get("tool_name") or "")
            elif st != "needs_approval":
                s["tool_name"] = ""
            if st == "muted":
                s["muted"] = True
            elif st in ("waiting", "listening"):
                s["muted"] = False
            if st == "error":
                s["error_reason"] = str(data.get("reason") or data.get("detail") or "")
                s["error_hint"] = str(data.get("hint") or "")
            elif st in ("waiting", "listening", "thinking", "speaking"):
                s["error_reason"] = ""
                s["error_hint"] = ""
        elif etype == "mic":
            if "name" in data:
                s["mic_name"] = str(data["name"])
            if "flat" in data:
                s["mic_flat"] = bool(data["flat"])
        elif etype == "stt":
            if "model" in data:
                s["stt_model"] = str(data["model"])
        elif etype == "backend_health":
            s["backend_ok"] = bool(data.get("ok"))
            s["backend_reason"] = str(data.get("reason") or "")
        elif etype == "heard":
            s["you_said"] = str(data.get("text") or "")
            notes: List[str] = []
            if data.get("corrected"):
                notes.append("corrected")
            if data.get("low_confidence"):
                notes.append("low-confidence checked")
            conf = data.get("confidence")
            if isinstance(conf, (int, float)):
                notes.append(f"conf {float(conf):.2f}")
            s["you_said_note"] = " · ".join(notes)
        elif etype == "reply":
            s["jarvis_says"] = str(data.get("text") or "")
            s["spoken_prefix"] = str(data.get("spoken_prefix") or "")
            s["reply_shortened"] = bool(data.get("shortened", False))
            s["web_used"] = bool(data.get("web_used", False))
            s["action_warning"] = str(data.get("action_warning") or "")
        elif etype == "action_warning":
            s["action_warning"] = str(data.get("warning") or "")
        elif etype == "hud":
            s["hud"] = dict(data)
        elif etype == "visual_quality":
            if "lite" in data:
                s["lite_mode"] = bool(data["lite"])
            if "reason" in data:
                s["lite_reason"] = str(data.get("reason") or "")
            if "render_mode" in data:
                s["render_mode"] = str(data["render_mode"])
            if "fps_cap" in data:
                s["fps_cap"] = int(data["fps_cap"])
        elif etype == "ui_prefs":
            if "theme" in data:
                s["ui_theme"] = str(data["theme"])
            if "fps_cap" in data:
                s["fps_cap"] = int(data["fps_cap"])
        elif etype == "boot_status":
            if isinstance(data.get("checks"), list):
                s["boot_checks"] = list(data["checks"])
        elif etype == "routines_list":
            if isinstance(data.get("routines"), list):
                s["routines"] = list(data["routines"])
        elif etype == "focus_state":
            s["focus_active"] = bool(data.get("active", False))
            s["focus_ends_at"] = float(data.get("ends_at", 0.0) or 0.0)
            s["focus_label"] = str(data.get("label") or "")
        elif etype == "screen_looking":
            s["screen_looking"] = bool(data.get("active", False))
        elif etype == "browser_tabs":
            tabs = data.get("tabs")
            s["browser_tabs"] = list(tabs[:8]) if isinstance(tabs, list) else []
        elif etype == "reminder_due":
            rid = str(data.get("id") or "")
            if rid:
                self._due_reminders_map[rid] = dict(data)
        elif etype == "reminder_cleared":
            rid = str(data.get("id") or "")
            if rid:
                self._due_reminders_map.pop(rid, None)
        elif etype == "mute":
            s["muted"] = bool(data.get("muted", False))
            if s["muted"]:
                s["state"] = "muted"
                s["state_label"] = STATE_LABELS["muted"]
            elif s["state"] == "muted":
                s["state"] = "waiting"
                s["state_label"] = STATE_LABELS["waiting"]
        elif etype == "approval_asked":
            aid = str(data.get("id") or "")
            if aid:
                self._approvals_map[aid] = dict(data)
            s["state"] = "needs_approval"
            s["state_label"] = STATE_LABELS["needs_approval"]
            s["state_detail"] = str(data.get("summary") or data.get("tool") or "")
        elif etype == "approval_resolved":
            aid = str(data.get("id") or "")
            if aid:
                self._approvals_map.pop(aid, None)
            if not self._approvals_map and s.get("state") == "needs_approval":
                s["state"] = "thinking"
                s["state_label"] = STATE_LABELS.get("thinking", "Thinking")
        elif etype == "tool_start":
            tname = str(data.get("tool") or "").strip()
            if tname and tname not in self._active_tools:
                self._active_tools.append(tname)
        elif etype == "tool_end":
            tname = str(data.get("tool") or "").strip()
            if tname in self._active_tools:
                self._active_tools.remove(tname)
        elif etype == "interrupted":
            self._active_tools.clear()
            s["tool_name"] = ""
            s["state"] = "stopped"
            s["state_label"] = STATE_LABELS["stopped"]
            s["state_detail"] = str(data.get("reason") or "")
        elif etype == "error":
            s["state"] = "error"
            s["state_label"] = STATE_LABELS["error"]
            s["error_reason"] = str(data.get("reason") or "Unknown error")
            s["error_hint"] = str(data.get("hint") or "")

    def _append_history_locked(self, entry: Dict[str, Any]) -> None:
        # Never persist user transcript/reply/notes bodies even when ui_keep_history is enabled.
        redacted = {
            "id": entry["id"],
            "ts": entry["ts"],
            "type": entry["type"],
        }
        try:
            with self._history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(redacted) + "\n")
        except Exception:
            pass

    @staticmethod
    def _fanout(subs: List["queue.Queue[Dict[str, Any]]"], pkt: Dict[str, Any]) -> None:
        for q in subs:
            try:
                q.put_nowait(pkt)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(pkt)
                except Exception:
                    pass


class JarvisUIServer:
    """Localhost-only HTTP + SSE server with ticket->cookie auth and strict Host/Origin/CSP."""

    def __init__(
        self,
        hub: JarvisUIHub,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_UI_PORT,
        html_path: Path = HTML_PATH,
        on_approval: Optional[Callable[[str, bool], bool]] = None,
        on_mute: Optional[Callable[[], bool]] = None,
        on_stop: Optional[Callable[[], bool]] = None,
        on_interrupt: Optional[Callable[[str], Dict[str, Any]]] = None,
        on_reminder: Optional[Callable[[str, str, int], Tuple[bool, str]]] = None,
        on_input: Optional[Callable[[str], Tuple[bool, str]]] = None,
        on_ui_prefs: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_ptt: Optional[Callable[[str], Tuple[bool, str]]] = None,
        get_server_approvals: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError(f"Jarvis UI must bind to 127.0.0.1 only, got {host!r}")
        self.hub = hub
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self.html_path = Path(html_path)

        self.on_approval = on_approval
        self.on_mute = on_mute
        self.on_stop = on_stop
        self.on_interrupt = on_interrupt
        self.on_reminder = on_reminder
        self.on_input = on_input
        self.on_ui_prefs = on_ui_prefs
        self.on_ptt = on_ptt
        self.get_server_approvals = get_server_approvals

        self._auth_lock = threading.Lock()
        self._launch_ticket: Optional[str] = secrets.token_urlsafe(32)
        self._sessions: Dict[str, str] = {}  # session_id -> csrf_token
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    def issue_launch_ticket(self) -> str:
        with self._auth_lock:
            self._launch_ticket = secrets.token_urlsafe(32)
            return self._launch_ticket

    def launch_url(self) -> str:
        ticket = self.issue_launch_ticket()
        return f"http://127.0.0.1:{self.port}/?ticket={ticket}"

    def _consume_ticket(self, candidate: str) -> Optional[Tuple[str, str]]:
        if not candidate:
            return None
        with self._auth_lock:
            expected = self._launch_ticket
            if not expected or not hmac.compare_digest(candidate, expected):
                return None
            # Single-use: invalidate immediately on first exchange.
            self._launch_ticket = None
            sid = secrets.token_urlsafe(32)
            csrf = secrets.token_urlsafe(32)
            self._sessions[sid] = csrf
            return sid, csrf

    def _session_csrf(self, sid: str) -> Optional[str]:
        if not sid:
            return None
        with self._auth_lock:
            return self._sessions.get(sid)

    def _allowed_hosts(self) -> Set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def _allowed_origins(self) -> Set[str]:
        return {f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"}

    def start(self) -> int:
        server = self
        hub = self.hub

        class _UIHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                # Never write URL query params or client payloads to stdout/logs.
                return

            def _check_security(self, *, require_origin: bool = False) -> bool:
                host_hdr = (self.headers.get("Host") or "").strip().lower()
                if host_hdr not in server._allowed_hosts():
                    self._send_json(403, {"error": "forbidden_host"})
                    return False

                origin_hdr = (self.headers.get("Origin") or "").strip()
                if origin_hdr:
                    if origin_hdr.lower() not in server._allowed_origins():
                        self._send_json(403, {"error": "forbidden_origin"})
                        return False
                elif require_origin:
                    self._send_json(403, {"error": "missing_origin"})
                    return False

                fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if fetch_site and fetch_site not in ("same-origin", "none"):
                    self._send_json(403, {"error": "forbidden_fetch_site"})
                    return False
                return True

            def _cookie_session_id(self) -> str:
                raw = self.headers.get("Cookie") or ""
                if not raw:
                    return ""
                jar = http_cookies.SimpleCookie()
                try:
                    jar.load(raw)
                except Exception:
                    return ""
                m = jar.get("jarvis_ui_session")
                return m.value if m is not None else ""

            def _require_auth(self, *, require_csrf: bool) -> bool:
                sid = self._cookie_session_id()
                expected_csrf = server._session_csrf(sid)
                if not expected_csrf:
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                if require_csrf:
                    got_csrf = (self.headers.get("X-Jarvis-CSRF") or "").strip()
                    if not got_csrf or not hmac.compare_digest(got_csrf, expected_csrf):
                        self._send_json(403, {"error": "invalid_csrf"})
                        return False
                return True

            def _common_headers(self, csp: Optional[str] = None) -> None:
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                if csp:
                    self.send_header("Content-Security-Policy", csp)

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self._common_headers("default-src 'self'; frame-ancestors 'none'")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> Optional[Dict[str, Any]]:
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    return None
                if length < 0 or length > 65536:
                    return None
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:
                    return None
                return parsed if isinstance(parsed, dict) else None

            def do_GET(self) -> None:
                if not self._check_security(require_origin=False):
                    return
                parts = urlsplit(self.path)
                path = parts.path

                if path == "/favicon.ico":
                    self.send_response(204)
                    self._common_headers("default-src 'self'")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if path == "/api/session":
                    sid = self._cookie_session_id()
                    csrf = server._session_csrf(sid)
                    if not csrf:
                        self._send_json(200, {"authenticated": False})
                    else:
                        self._send_json(
                            200, {"authenticated": True, "csrf_token": csrf}
                        )
                    return

                if path == "/api/state":
                    self._send_json(200, hub.snapshot())
                    return

                if path == "/api/approvals":
                    sid = self._cookie_session_id()
                    csrf = server._session_csrf(sid)
                    snap_items = hub.snapshot().get("snapshot", {}).get("pending_approvals", [])
                    merged: Dict[str, Dict[str, Any]] = {}
                    for it in snap_items:
                        aid_k = str(it.get("id") or "")
                        if aid_k:
                            merged[aid_k] = dict(it)
                    if server.get_server_approvals:
                        try:
                            for raw in (server.get_server_approvals() or []):
                                aid_k = str(raw.get("id") or "")
                                if not aid_k:
                                    continue
                                existing = merged.get(aid_k, {})
                                merged[aid_k] = {**raw, **existing} if existing else dict(raw)
                        except Exception:
                            pass
                    pending_list = list(merged.values())
                    self._send_json(
                        200,
                        {
                            "pending": pending_list,
                            "count": len(pending_list),
                            "authenticated": bool(csrf),
                        },
                    )
                    return

                if path == "/events":
                    self._serve_sse()
                    return

                if path == "/" or path == "/index.html":
                    qs = parse_qs(parts.query)
                    tickets = qs.get("ticket")
                    if tickets:
                        exchanged = server._consume_ticket(tickets[0])
                        if exchanged is None:
                            self._send_json(403, {"error": "invalid_or_used_ticket"})
                            return
                        sid, _csrf = exchanged
                        self.send_response(302)
                        self._common_headers("default-src 'self'; frame-ancestors 'none'")
                        self.send_header("Location", "/")
                        self.send_header(
                            "Set-Cookie",
                            f"jarvis_ui_session={sid}; Path=/; HttpOnly; SameSite=Strict",
                        )
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self._serve_html()
                    return

                self._send_json(404, {"error": "not_found"})

            def _serve_html(self) -> None:
                try:
                    raw_html = server.html_path.read_text(encoding="utf-8")
                except Exception as exc:
                    self._send_json(500, {"error": f"ui_html_missing: {exc}"})
                    return
                nonce = secrets.token_urlsafe(16)
                html = raw_html.replace("__CSP_NONCE__", nonce)
                body = html.encode("utf-8")
                csp = (
                    "default-src 'self'; "
                    f"script-src 'nonce-{nonce}'; "
                    f"style-src 'nonce-{nonce}'; "
                    "img-src 'self' data:; "
                    "connect-src 'self'; "
                    "font-src 'self'; "
                    "object-src 'none'; "
                    "frame-ancestors 'none'; "
                    "base-uri 'none'; "
                    "form-action 'self'"
                )
                self.send_response(200)
                self._common_headers(csp)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _serve_sse(self) -> None:
                q = hub.subscribe()
                try:
                    self.send_response(200)
                    self._common_headers("default-src 'self'; frame-ancestors 'none'")
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    initial = json.dumps(hub.snapshot()).encode("utf-8")
                    self.wfile.write(b"event: snapshot\ndata: " + initial + b"\n\n")
                    self.wfile.flush()

                    while not server._stopping.is_set():
                        try:
                            pkt = q.get(timeout=15.0)
                            ev_name = str(pkt.get("event") or "message")
                            payload = json.dumps(pkt.get("data") or {}).encode("utf-8")
                            chunk = (
                                f"event: {ev_name}\n".encode("utf-8")
                                + b"data: "
                                + payload
                                + b"\n\n"
                            )
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    hub.unsubscribe(q)

            def do_POST(self) -> None:
                if not self._check_security(require_origin=True):
                    return
                if not self._require_auth(require_csrf=True):
                    return
                parts = urlsplit(self.path)
                path = parts.path
                body = self._read_json_body()
                if body is None:
                    self._send_json(400, {"error": "invalid_json"})
                    return

                if path == "/api/approval":
                    aid = str(body.get("id") or "").strip()
                    decision = str(body.get("decision") or "").strip().lower()
                    if not aid or decision not in ("approve", "deny"):
                        self._send_json(400, {"error": "invalid_approval_payload"})
                        return
                    allowed = decision == "approve"
                    if server.on_approval:
                        ok = server.on_approval(aid, allowed)
                    else:
                        ok = hub.resolve_approval(aid, allowed, source="ui")
                    if ok:
                        hub.emit("approval_resolved", id=aid, allowed=allowed, source="ui")
                    self._send_json(200 if ok else 404, {"ok": bool(ok), "id": aid, "decision": decision})
                    return

                if path == "/api/mute":
                    ok = server.on_mute() if server.on_mute else False
                    self._send_json(200, {"ok": bool(ok)})
                    return

                if path == "/api/stop":
                    ok = server.on_stop() if server.on_stop else False
                    self._send_json(200, {"ok": bool(ok)})
                    return

                if path == "/api/interrupt":
                    reason = str(body.get("reason") or "ui_button").strip()[:64] or "ui_button"
                    if server.on_interrupt:
                        res = server.on_interrupt(reason)
                        self._send_json(200, {"ok": True, "result": res})
                    else:
                        hub.deny_all_approvals(source="interrupt")
                        hub.emit("interrupted", reason=reason, interrupted_tools=[])
                        self._send_json(200, {"ok": True, "result": {"reason": reason}})
                    return

                if path == "/api/reminder":
                    rid = str(body.get("id") or "").strip()
                    act = str(body.get("action") or "").strip().lower()
                    mins = max(1, min(120, int(body.get("minutes") or 10)))
                    if not rid or act not in ("done", "snooze"):
                        self._send_json(400, {"error": "invalid_reminder_payload"})
                        return
                    if server.on_reminder:
                        ok, msg = server.on_reminder(rid, act, mins)
                        hub.emit("reminder_cleared", id=rid, action=act)
                        self._send_json(200 if ok else 404, {"ok": bool(ok), "message": msg})
                    else:
                        hub.emit("reminder_cleared", id=rid, action=act)
                        self._send_json(200, {"ok": True, "message": act})
                    return

                if path == "/api/input":
                    text = str(body.get("text") or "").strip()
                    if not text or len(text) > 1000:
                        self._send_json(400, {"error": "invalid_text"})
                        return
                    if server.on_input:
                        ok, msg = server.on_input(text)
                        self._send_json(200 if ok else 409, {"ok": bool(ok), "message": msg})
                    else:
                        self._send_json(503, {"ok": False, "message": "Voice loop unavailable"})
                    return

                if path == "/api/ui_prefs":
                    theme = str(body.get("theme") or "").strip().lower()
                    allowed_themes = {"aurora", "arc", "ember", "minimal"}
                    prefs: Dict[str, Any] = {}
                    if theme in allowed_themes:
                        prefs["ui_theme"] = theme
                        hub.emit("ui_prefs", theme=theme)
                    if "compact" in body:
                        prefs["compact"] = bool(body["compact"])
                    if "ambient" in body:
                        prefs["ambient"] = bool(body["ambient"])
                    if prefs:
                        if server.on_ui_prefs:
                            server.on_ui_prefs(prefs)
                        else:
                            save_ui_prefs(prefs)
                    self._send_json(200, {"ok": True, "prefs": prefs})
                    return

                if path == "/api/ptt":
                    act = str(body.get("action") or "").strip().lower()
                    if act not in ("start", "stop"):
                        self._send_json(400, {"error": "invalid_ptt_action"})
                        return
                    if server.on_ptt:
                        ok, msg = server.on_ptt(act)
                        self._send_json(200 if ok else 409, {"ok": bool(ok), "message": msg})
                    else:
                        self._send_json(503, {"ok": False, "message": "PTT unavailable"})
                    return

                self._send_json(404, {"error": "not_found"})

            def do_OPTIONS(self) -> None:
                self._send_json(405, {"error": "method_not_allowed"})

        class _LocalThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

            def handle_error(self, request, client_address) -> None:
                exc_val = sys.exc_info()[1]
                if isinstance(exc_val, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
                    return
                super().handle_error(request, client_address)

        self._stopping.clear()
        self._httpd = _LocalThreadingHTTPServer((self.host, self.requested_port), _UIHandler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.4},
            name="jarvis-ui-server",
            daemon=True,
        )
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._stopping.set()
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def open_ui_window(
    url: str,
    *,
    window_size: str = "460x820",
    disable_gpu: bool = True,
) -> bool:
    """Open the UI as an Edge app-mode window on the user's normal Edge profile."""
    exe = _find_msedge()
    if not exe:
        logger.warning("Microsoft Edge executable not found; open UI manually at 127.0.0.1.")
        return False
    size = str(window_size or "460x820").lower().replace("x", ",")
    if not any(ch.isdigit() for ch in size) or "," not in size:
        size = "460,820"
    cmd = [exe, f"--app={url}", f"--window-size={size}"]
    if disable_gpu:
        cmd.append("--disable-gpu")
    try:
        creationflags = int(getattr(subprocess, "DETACHED_PROCESS", 0)) | int(
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        return True
    except Exception as exc:
        logger.warning("Could not launch Edge UI window: %s", exc)
        return False


def verify_html_security(html_path: Path = HTML_PATH) -> Tuple[bool, str]:
    """Static security check for UI HTML (no external hosts, no innerHTML, no eval)."""
    if not html_path.is_file():
        return False, f"HTML missing at {html_path}"
    text = html_path.read_text(encoding="utf-8")
    lower = text.lower()
    if "innerhtml" in lower or "outerhtml" in lower or "insertadjacenthtml" in lower:
        return False, "forbidden HTML DOM sink found"
    if "eval(" in lower or "new function(" in lower:
        return False, "forbidden eval/Function sink found"
    for scheme in ("http://", "https://", "ws://", "wss://", "//cdn", "fonts.googleapis"):
        if scheme in lower:
            return False, f"external scheme/host reference found ({scheme})"
    if "__CSP_NONCE__" not in text:
        return False, "missing __CSP_NONCE__ placeholders"
    return True, "self-contained, textContent-only, zero external requests"


def start_backend_tool_listener(
    hub: JarvisUIHub,
    server_url: str = "http://127.0.0.1:8000",
    stop_event: Optional[threading.Event] = None,
) -> threading.Thread:
    """Subscribe to OpenJarvis `/v1/agents/events` WebSocket without blocking voice."""
    import asyncio
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(server_url.rstrip("/"))
    ws_scheme = "wss" if parts.scheme == "https" else "ws"
    ws_url = urlunsplit((ws_scheme, parts.netloc, "/v1/agents/events", "", ""))
    stop = stop_event or threading.Event()

    def _runner() -> None:
        try:
            import websockets
        except Exception as exc:
            logger.debug("websockets unavailable; live tool stream disabled (%s).", exc)
            return

        async def _loop() -> None:
            while not stop.is_set():
                try:
                    async with websockets.connect(
                        ws_url, open_timeout=3, ping_interval=20, ping_timeout=10
                    ) as ws:
                        hub.emit("backend_health", ok=True, reason="")
                        while not stop.is_set():
                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=1.5)
                            except asyncio.TimeoutError:
                                continue
                            try:
                                msg = json.loads(raw)
                            except Exception:
                                continue
                            mtype = str(msg.get("type") or "")
                            data = msg.get("data") or {}
                            if mtype == "tool_call_start":
                                tool_name = str(data.get("tool") or "tool")
                                args = data.get("arguments")
                                if isinstance(args, dict):
                                    clean_args = _sanitize_data(args)
                                    args_str = json.dumps(clean_args, indent=2)
                                else:
                                    args_str = str(args or "")
                                hub.emit("state", state="using_tool", tool=tool_name)
                                hub.emit(
                                    "tool_start",
                                    tool=tool_name,
                                    args=args_str[:4000],
                                )
                            elif mtype == "tool_call_end":
                                tool_name = str(data.get("tool") or "tool")
                                ok = bool(data.get("success", True))
                                latency = round(float(data.get("latency", 0.0) or 0.0), 3)
                                result_txt = str(data.get("result") or "")[:1200]
                                hub.emit(
                                    "tool_end",
                                    tool=tool_name,
                                    ok=ok,
                                    latency=latency,
                                    output=result_txt,
                                )
                                snap = hub.snapshot().get("snapshot", {})
                                if not snap.get("pending_approvals") and snap.get("state") == "using_tool":
                                    hub.emit("state", state="thinking")
                except Exception:
                    if not stop.is_set():
                        await asyncio.sleep(3.0)

        try:
            asyncio.run(_loop())
        except Exception:
            pass

    t = threading.Thread(target=_runner, name="jarvis-tool-events", daemon=True)
    t.start()
    return t


__all__ = [
    "DEFAULT_MAX_EVENTS",
    "DEFAULT_UI_PORT",
    "HTML_PATH",
    "HUD_HTML_PATH",
    "STATE_LABELS",
    "UI_PREFS_PATH",
    "JarvisUIHub",
    "JarvisUIServer",
    "load_ui_prefs",
    "open_ui_window",
    "query_free_vram_mb",
    "resolve_render_mode",
    "resolve_ui_html_path",
    "save_ui_prefs",
    "start_backend_tool_listener",
    "verify_html_security",
]

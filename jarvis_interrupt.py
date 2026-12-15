"""Central interrupt, process-tree cleanup, and HTTP cancellation for Jarvis.

Guarantees:
- Speech subprocesses (Windows SAPI PowerShell workers) are tracked by handle
  and assigned to a Windows Job Object with KILL_ON_JOB_CLOSE so they never
  outlive an interrupt, mute, stop, normal exit, or parent crash.
- One central ``InterruptController.interrupt(reason)`` stops speech (<300 ms),
  clears upcoming speech epochs, closes the in-flight model HTTP connection,
  aborts running routines (100 ms step/wait check), denies pending approvals,
  terminates any active notes-refresh child subprocess, records partial tool
  activity ("may be partly done"), plays the soft cue, and shows a transient
  "Stopped" state before returning to listen or wake mode.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import select
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

logger = logging.getLogger("jarvis_interrupt")


class ParentDeathJob:
    """Windows Job Object that kills assigned children if this parent closes."""

    def __init__(self) -> None:
        self._handle: Any = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000) | BREAKAWAY_OK (0x800)
            info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0800
            JobObjectExtendedLimitInformation = 9
            ok = k32.SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._k32 = k32
                self._handle = job
            else:
                k32.CloseHandle(job)
        except Exception as exc:
            logger.debug("Job object init skipped: %s", exc)
            self._handle = None

    def assign(self, proc: Any) -> bool:
        """Assign *proc* (subprocess.Popen) to this Job Object."""
        if not self._handle or os.name != "nt":
            return False
        raw_handle = getattr(proc, "_handle", None)
        if not raw_handle:
            return False
        try:
            return bool(self._k32.AssignProcessToJobObject(self._handle, int(raw_handle)))
        except Exception:
            return False

    def close(self) -> None:
        if self._handle and os.name == "nt":
            try:
                self._k32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def terminate_proc(proc: Any, *, timeout: float = 0.25) -> bool:
    """Terminate a tracked child Popen handle cleanly and quickly (<300 ms)."""
    if proc is None:
        return False
    try:
        if proc.poll() is not None:
            return False
    except Exception:
        return False

    try:
        proc.kill()
        proc.wait(timeout=timeout)
        return True
    except Exception:
        pass

    pid = getattr(proc, "pid", None)
    if pid and os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            proc.wait(timeout=0.5)
        except Exception:
            pass
    return True


class SpeechController:
    """Tracks the active TTS subprocess and epoch so interrupts silence output fast."""

    def __init__(self, job: Optional[ParentDeathJob] = None) -> None:
        self._lock = threading.Lock()
        self._job = job or ParentDeathJob()
        self._epoch = 0
        self._active_proc: Any = None
        self._cancel_event = threading.Event()

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def is_speaking(self) -> bool:
        with self._lock:
            p = self._active_proc
        if p is None:
            return False
        try:
            return p.poll() is None
        except Exception:
            return False

    def stop_all(self) -> bool:
        """Cancel any queued or active speech process immediately."""
        with self._lock:
            self._epoch += 1
            self._cancel_event.set()
            proc = self._active_proc
            self._active_proc = None
        killed = False
        if proc is not None:
            killed = terminate_proc(proc, timeout=0.15)
        return killed

    def run_popen_tts(
        self,
        cmd: List[str],
        *,
        input_text: str,
        env: Dict[str, str],
        creationflags: int = 0,
        timeout: float = 180.0,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
        popen_factory: Any = None,
    ) -> bool:
        """Spawn a tracked SAPI TTS child process that aborts promptly on stop_all()."""
        factory = popen_factory or subprocess.Popen
        with self._lock:
            my_epoch = self._epoch
            self._cancel_event.clear()

        if on_start is not None:
            on_start()

        proc: Any = None
        aborted = False
        ok = False
        try:
            proc = factory(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
                creationflags=creationflags,
            )
            self._job.assign(proc)
            with self._lock:
                if self._epoch != my_epoch:
                    aborted = True
                else:
                    self._active_proc = proc

            if aborted:
                terminate_proc(proc, timeout=0.1)
                return False

            if proc.stdin is not None:
                try:
                    proc.stdin.write(input_text)
                    proc.stdin.close()
                except Exception:
                    pass

            deadline = time.monotonic() + max(1.0, float(timeout))
            while True:
                if self._epoch != my_epoch:
                    terminate_proc(proc, timeout=0.15)
                    aborted = True
                    break
                rc = proc.poll()
                if rc is not None:
                    ok = rc == 0
                    break
                if time.monotonic() >= deadline:
                    terminate_proc(proc, timeout=0.2)
                    break
                # Wait in short steps so stop_all() wakes us almost instantly.
                self._cancel_event.wait(timeout=0.025)
        except Exception as exc:
            logger.warning("Tracked speech process error: %s", exc)
        finally:
            with self._lock:
                if self._active_proc is proc:
                    self._active_proc = None
            if not aborted:
                # Let speaker tail decay slightly only on normal completion.
                time.sleep(0.25)
            if on_end is not None:
                on_end()
        return ok and not aborted


class HttpCancelRegistry:
    """Tracks open HTTPConnection objects so interrupt() closes sockets immediately."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conns: Dict[int, Dict[str, Any]] = {}

    def register(self, conn: Any) -> Tuple[int, threading.Event]:
        token = id(conn)
        ev = threading.Event()
        with self._lock:
            self._conns[token] = {"conn": conn, "cancelled": False, "event": ev}
        return token, ev

    def unregister(self, token: int) -> bool:
        with self._lock:
            entry = self._conns.pop(token, None)
            return bool(entry and entry.get("cancelled"))

    def was_cancelled(self, token: int) -> bool:
        with self._lock:
            entry = self._conns.get(token)
            return bool(entry and entry.get("cancelled"))

    def cancel_all(self) -> int:
        with self._lock:
            items = list(self._conns.values())
            for entry in items:
                entry["cancelled"] = True
                entry["event"].set()
        closed = 0
        for entry in items:
            conn = entry["conn"]
            try:
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                conn.close()
                closed += 1
            except Exception:
                pass
        return closed


def post_json_cancellable(
    url: str,
    payload: Dict[str, Any],
    *,
    timeout: float = 300.0,
    headers: Optional[Dict[str, str]] = None,
    registry: Optional[HttpCancelRegistry] = None,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """POST JSON via ``http.client`` with 50 ms socket-wait abort support.

    Returns ``(parsed_json, was_cancelled)``.
    """
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"

    conn_cls = (
        http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout)
    reg_id, cancel_ev = registry.register(conn) if registry is not None else (0, threading.Event())
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Connection": "close", **(headers or {})}
    try:
        conn.connect()
        conn.request("POST", path, body=body, headers=req_headers)
        deadline = time.monotonic() + max(1.0, float(timeout))
        while True:
            if cancel_ev.is_set() or (registry is not None and registry.was_cancelled(reg_id)):
                return None, True
            sock = getattr(conn, "sock", None)
            if sock is None:
                return None, True
            try:
                ready, _, _ = select.select([sock], [], [], 0.05)
            except (OSError, ValueError):
                if cancel_ev.is_set() or (registry is not None and registry.was_cancelled(reg_id)):
                    return None, True
                raise
            if cancel_ev.is_set() or (registry is not None and registry.was_cancelled(reg_id)):
                return None, True
            if ready:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Request timed out after {timeout}s")

        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
        parsed = json.loads(raw) if raw.strip() else {}
        was_cancelled = registry.was_cancelled(reg_id) if registry is not None else False
        return parsed, was_cancelled
    except Exception:
        if cancel_ev.is_set() or (registry is not None and registry.was_cancelled(reg_id)):
            return None, True
        raise
    finally:
        if registry is not None:
            registry.unregister(reg_id)
        try:
            conn.close()
        except Exception:
            pass


_VK_MAP: Dict[str, int] = {
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "SPACE": 0x20,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): ord(str(d)) for d in range(0, 10)},
    **{f"F{n}": 0x6F + n for n in range(1, 13)},
}


def parse_hotkey(spec: str, default: Tuple[int, int] = (0x0003, 0x58)) -> Tuple[int, int]:
    """Parse ``Ctrl+Alt+X`` into Windows ``(modifiers, vk)`` flags."""
    mods = 0
    vk: Optional[int] = None
    for raw_part in (spec or "").split("+"):
        tok = raw_part.strip().upper()
        if not tok:
            continue
        if tok in ("CTRL", "CONTROL"):
            mods |= 0x0002
        elif tok == "ALT":
            mods |= 0x0001
        elif tok == "SHIFT":
            mods |= 0x0004
        elif tok in ("WIN", "META", "SUPER"):
            mods |= 0x0008
        elif tok in _VK_MAP:
            vk = _VK_MAP[tok]
    if vk is None:
        return default
    return mods, vk


class InterruptController:
    """Single entry point ``interrupt(reason)`` stopping every active Jarvis operation."""

    def __init__(
        self,
        *,
        speech: SpeechController,
        http_canceller: HttpCancelRegistry,
        abort_event: threading.Event,
        routine_cancel_event: threading.Event,
        deny_approvals: Optional[Callable[[], int]] = None,
        stop_notes_refresh: Optional[Callable[[], bool]] = None,
        get_active_tools: Optional[Callable[[], List[str]]] = None,
        on_interrupted: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.speech = speech
        self.http_canceller = http_canceller
        self.abort_event = abort_event
        self.routine_cancel_event = routine_cancel_event
        self.deny_approvals = deny_approvals
        self.stop_notes_refresh = stop_notes_refresh
        self.get_active_tools = get_active_tools
        self.on_interrupted = on_interrupted
        self.interrupt_requested = threading.Event()

    def clear_turn_flags(self) -> None:
        self.interrupt_requested.clear()
        self.routine_cancel_event.clear()

    def interrupt(self, reason: str = "user") -> Dict[str, Any]:
        started = time.perf_counter()
        with self._lock:
            self.interrupt_requested.set()
            self.abort_event.set()
            self.routine_cancel_event.set()

            active_tools: List[str] = []
            if self.get_active_tools is not None:
                try:
                    active_tools = list(self.get_active_tools())
                except Exception:
                    active_tools = []

            stopped_speech = self.speech.stop_all()
            stopped_http = self.http_canceller.cancel_all()
            denied_approvals = 0
            if self.deny_approvals is not None:
                try:
                    denied_approvals = int(self.deny_approvals())
                except Exception:
                    denied_approvals = 0

            stopped_refresh = False
            if self.stop_notes_refresh is not None:
                try:
                    stopped_refresh = bool(self.stop_notes_refresh())
                except Exception:
                    stopped_refresh = False

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            summary = {
                "reason": str(reason or "user"),
                "stopped_speech": stopped_speech,
                "stopped_http": stopped_http,
                "denied_approvals": denied_approvals,
                "stopped_refresh": stopped_refresh,
                "interrupted_tools": active_tools,
                "elapsed_ms": elapsed_ms,
            }

        if self.on_interrupted is not None:
            try:
                self.on_interrupted(summary)
            except Exception:
                pass
        return summary


def resolve_jarvis_html_path() -> Path:
    return Path(__file__).resolve().parent / "ui" / "index.html"


__all__ = [
    "HttpCancelRegistry",
    "InterruptController",
    "ParentDeathJob",
    "SpeechController",
    "parse_hotkey",
    "post_json_cancellable",
    "terminate_proc",
]

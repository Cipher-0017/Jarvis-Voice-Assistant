"""Routines engine for the local Jarvis voice assistant.

A routine is an ordered list of declarative steps stored in
``~/.openjarvis/routines.json``.  The voice process owns that file (the
agent's file tools cannot write there because it is a protected path), and it
is hot-reloaded on every use so hand edits take effect without a restart.

Supported steps:
    say, open_url, open_app, close_app, close_jarvis_browser, ask, wait,
    lock_screen, set_volume, mute, sleep_pc, shutdown_pc

Power steps (sleep_pc / shutdown_pc) are only accepted when
``routine_allow_power_actions`` is true and always require spoken
confirmation at run time.  ``close_app`` also confirms before killing.
Nothing here can run arbitrary shell commands.
"""

from __future__ import annotations

import copy
import difflib
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis_routines")

ROUTINES_PATH = Path.home() / ".openjarvis" / "routines.json"

MAX_ROUTINES = 50
MAX_STEPS = 20

ALLOWED_ACTIONS = {
    "say",
    "open_url",
    "open_urls",
    "open_app",
    "close_app",
    "close_jarvis_browser",
    "ask",
    "wait",
    "lock_screen",
    "set_volume",
    "mute",
    "sleep_pc",
    "shutdown_pc",
}

POWER_ACTIONS = {"sleep_pc", "shutdown_pc"}

CREATE_PHRASES = (
    "make a routine",
    "create a routine",
    "add a routine",
    "new routine",
    "set up a routine",
    "record a routine",
)
LIST_PHRASES = (
    "list routines",
    "list my routines",
    "what routines do i have",
    "what are my routines",
    "show my routines",
    "show routines",
)
DELETE_PHRASES = (
    "delete routine",
    "remove routine",
    "delete the routine",
    "remove the routine",
    "forget routine",
    "forget the routine",
)

DEFAULT_APPS: Dict[str, str] = {
    "edge": "microsoft-edge:",
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "file explorer": "explorer.exe",
    "settings": "ms-settings:",
    "task manager": "taskmgr.exe",
    "control panel": "control.exe",
}

DEFAULT_DOC: Dict[str, Any] = {
    "version": 1,
    "apps": dict(DEFAULT_APPS),
    "routines": [
        {
            "name": "Morning routine",
            "trigger": "morning routine",
            "steps": [
                {"action": "say", "text": "Good morning, sir."},
                {"action": "open_url", "url": "https://www.google.com"},
                {"action": "wait", "seconds": 1.0},
            ],
        },
        {
            "name": "Good night routine",
            "trigger": "good night routine",
            "steps": [
                {"action": "say", "text": "Good night, sir. Locking the screen."},
                {"action": "set_volume", "level": 20},
                {"action": "lock_screen"},
            ],
        },
    ],
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_action(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s-]+", "_", text)
    return re.sub(r"[^a-z0-9_]", "", text)


def _strip_leading_wake(words: List[str]) -> List[str]:
    if words[:2] == ["hey", "jarvis"]:
        return words[2:]
    if words[:1] == ["jarvis"]:
        return words[1:]
    return words


def _strip_prefix(words: List[str], prefix: str) -> List[str]:
    p_words = normalize(prefix).split()
    if p_words and words[: len(p_words)] == p_words:
        return words[len(p_words) :]
    return words


def _word_prefix_match(words: Sequence[str], trigger_words: Sequence[str]) -> Optional[str]:
    """Return the trigger's match kind ("exact"/"fuzzy") or None."""
    n = len(trigger_words)
    if n == 0:
        return None
    if list(words[:n]) == list(trigger_words):
        return "exact"
    # Fuzzy only for small transcription slips: close length, high ratio.
    for k in (n - 1, n, n + 1):
        if k <= 0 or len(words) < k:
            continue
        candidate = " ".join(words[:k])
        target = " ".join(trigger_words)
        if not target or len(target) < 5:
            continue
        ratio = difflib.SequenceMatcher(None, candidate, target).ratio()
        threshold = 0.9 if k == n else 0.86
        if ratio >= threshold:
            return "fuzzy"
    return None


def _phrase_tail(text: str, phrases: Iterable[str]) -> Optional[str]:
    """If *text* starts with one of *phrases*, return the remaining words."""
    raw_words = (text or "").strip().split()
    words = _normalize_words(text)
    words = _strip_leading_wake(words)
    for phrase in phrases:
        p_words = normalize(phrase).split()
        if p_words and words[: len(p_words)] == p_words:
            # Keep the user's original casing/words after the matched prefix.
            n = len(p_words)
            # Account for a stripped wake word in the raw word list.
            raw_n = n + (len((text or "").strip().split()) - len(words))
            return " ".join(raw_words[raw_n:]).strip()
    return None


def detect_create(text: str) -> Optional[str]:
    """Return the request after 'make a routine', or None."""
    return _phrase_tail(text, CREATE_PHRASES)


def detect_list(text: str) -> bool:
    return _phrase_tail(text, LIST_PHRASES) is not None


def detect_delete(text: str) -> Optional[str]:
    return _phrase_tail(text, DELETE_PHRASES)


def _normalize_words(text: str) -> List[str]:
    return normalize(text).split()


# ---------------------------------------------------------------------------
# Persistent store with hot reload
# ---------------------------------------------------------------------------


class RoutineStore:
    """Load/save ``routines.json`` and notice external edits automatically."""

    def __init__(self, path: Path | str = ROUTINES_PATH) -> None:
        self.path = Path(path).expanduser()
        self._doc: Optional[Dict[str, Any]] = None
        self._key: Optional[Tuple[int, int]] = None

    def _stat_key(self) -> Optional[Tuple[int, int]]:
        try:
            stat = self.path.stat()
            return (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None

    def ensure_seeded(self) -> Dict[str, Any]:
        if not self.path.exists():
            self.save(copy.deepcopy(DEFAULT_DOC))
        return self.load(force=True)

    def load(self, force: bool = False) -> Dict[str, Any]:
        key = self._stat_key()
        if not force and self._doc is not None and key == self._key:
            return self._doc
        if key is None:
            self._doc = copy.deepcopy(DEFAULT_DOC)
            self.save(self._doc)
            self._key = self._stat_key()
            return self._doc
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            doc = _coerce_document(raw)
        except Exception as exc:
            logger.warning("Could not read %s (%s); keeping previous routines.", self.path, exc)
            if self._doc is None:
                self._doc = copy.deepcopy(DEFAULT_DOC)
            self._key = key
            return self._doc
        self._doc = doc
        self._key = key
        return doc

    def save(self, doc: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=self.path.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            if self.path.exists():
                try:
                    (self.path.parent / (self.path.name + ".prev")).write_text(
                        self.path.read_text(encoding="utf-8"), encoding="utf-8"
                    )
                except OSError:
                    pass
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._doc = doc
        self._key = self._stat_key()
        logger.info("Saved routines to %s", self.path)


def _coerce_document(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, list):
        raw = {"routines": raw}
    if not isinstance(raw, dict):
        raise ValueError("routines.json must contain a JSON object")
    doc: Dict[str, Any] = {
        "version": int(raw.get("version", 1) or 1),
        "apps": {},
        "routines": [],
    }
    apps = raw.get("apps", {})
    if isinstance(apps, dict):
        for key, value in apps.items():
            if isinstance(value, str) and value.strip():
                doc["apps"][normalize(str(key))] = value.strip()
    for key, value in DEFAULT_APPS.items():
        doc["apps"].setdefault(normalize(key), value)

    routines = raw.get("routines", [])
    if not isinstance(routines, list):
        routines = []
    for item in routines[:MAX_ROUTINES]:
        try:
            validated, _ = validate_draft(
                item, doc, allow_power=True, resolve_missing_apps=False
            )
            if validated:
                doc["routines"].append(validated)
        except Exception as exc:
            logger.warning("Skipping invalid routine in %s: %s", ROUTINES_PATH, exc)
    return doc


# ---------------------------------------------------------------------------
# Routine matching
# ---------------------------------------------------------------------------


def match_routine(
    doc: Dict[str, Any],
    text: str,
    prefix: str = "run",
    allow_trailing: bool = True,
) -> Optional[Tuple[Dict[str, Any], str, str]]:
    """Return ``(routine, remainder, kind)`` when *text* starts a routine."""
    words = _strip_leading_wake(_normalize_words(text))
    if not words:
        return None
    candidates: List[Tuple[int, Dict[str, Any], List[str]]] = []
    for routine in doc.get("routines", []):
        trigger_words = _normalize_words(str(routine.get("trigger", "")))
        if trigger_words:
            candidates.append((len(trigger_words), routine, trigger_words))
    # Longest trigger first so "morning routine" beats "morning".
    candidates.sort(key=lambda item: item[0], reverse=True)
    prefixed = _strip_prefix(words, prefix)
    word_sets = [prefixed, words] if prefixed != words else [words]
    for candidate_words in word_sets:
        for n, routine, trigger_words in candidates:
            kind = _word_prefix_match(candidate_words, trigger_words)
            if not kind:
                continue
            remainder_words = candidate_words[n:]
            if remainder_words and not allow_trailing:
                continue
            return routine, " ".join(remainder_words), kind
    return None


def find_routine(doc: Dict[str, Any], query: str) -> Optional[Dict[str, Any]]:
    target = normalize(query)
    if not target:
        return None
    routines = doc.get("routines", [])
    for routine in routines:
        if normalize(routine.get("name", "")) == target:
            return routine
    for routine in routines:
        if normalize(routine.get("trigger", "")) == target:
            return routine
    best: Optional[Tuple[float, Dict[str, Any]]] = None
    for routine in routines:
        for field in ("name", "trigger"):
            ratio = difflib.SequenceMatcher(
                None, target, normalize(routine.get(field, ""))
            ).ratio()
            if best is None or ratio > best[0]:
                best = (ratio, routine)
    if best and best[0] >= 0.72:
        return best[1]
    return None


def describe_routine(routine: Dict[str, Any], max_steps: int = 6) -> str:
    parts: List[str] = []
    for step in routine.get("steps", [])[:max_steps]:
        action = step.get("action")
        if action == "say":
            parts.append(f"say {step.get('text', '')}")
        elif action == "open_url":
            url = str(step.get("url", ""))
            host = re.sub(r"^https?://", "", url).split("/")[0]
            parts.append(f"open {host or url}")
        elif action == "open_urls":
            urls = [str(u) for u in (step.get("urls") or [])]
            hosts = [re.sub(r"^https?://", "", u).split("/")[0] or u for u in urls]
            parts.append(f"open {' and '.join(hosts) if hosts else 'websites'}")
        elif action == "open_app":
            parts.append(f"open {step.get('app', '')}")
        elif action == "close_app":
            parts.append(f"close {step.get('app', '')}")
        elif action == "ask":
            parts.append(f"ask {step.get('text', '')}")
        elif action == "wait":
            parts.append(f"wait {step.get('seconds', 1)} seconds")
        elif action == "lock_screen":
            parts.append("lock the screen")
        elif action == "set_volume":
            parts.append(f"set the volume to {step.get('level', 50)} percent")
        elif action == "mute":
            parts.append("mute the sound" if step.get("muted", True) else "unmute the sound")
        elif action == "sleep_pc":
            parts.append("put the computer to sleep")
        elif action == "shutdown_pc":
            parts.append("shut the computer down")
    if len(routine.get("steps", [])) > max_steps:
        parts.append("and more")
    if not parts:
        return "do nothing"
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


# ---------------------------------------------------------------------------
# App discovery (Start Menu + standard install folders only)
# ---------------------------------------------------------------------------

_APP_CACHE: Dict[str, List[Dict[str, str]]] = {}

_SKIP_DIRS = {
    "windowsapps",
    "common files",
    "installer",
    "uninstall",
    "node_modules",
    "__pycache__",
    "temp",
    "tmp",
    "cache",
    "logs",
}


def _app_roots() -> List[Path]:
    roots: List[Path] = []
    for env in ("ProgramData", "APPDATA"):
        base = os.environ.get(env)
        if base:
            roots.append(
                Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            )
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        roots.append(Path(program_files))
    program_files_x86 = os.environ.get("ProgramFiles(x86)")
    if program_files_x86:
        roots.append(Path(program_files_x86))
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        roots.append(Path(local_appdata) / "Programs")
    return roots


def _iter_app_files(limit: int = 20000) -> Iterable[Path]:
    seen: set[str] = set()
    count = 0
    for root in _app_roots():
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                name for name in dirnames if normalize(name) not in _SKIP_DIRS
            ]
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth >= 4:
                dirnames[:] = []
            for filename in filenames:
                lowered = filename.lower()
                if not lowered.endswith((".lnk", ".exe")):
                    continue
                path = Path(dirpath) / filename
                key = str(path).lower()
                if key in seen:
                    continue
                seen.add(key)
                count += 1
                if count > limit:
                    return
                yield path


def _app_score(name: str, path: Path) -> int:
    target = normalize(name)
    if not target:
        return 0
    stem = normalize(path.stem)
    if not stem:
        return 0
    if stem == target:
        return 100
    if stem.startswith(target):
        return 88
    if target in stem:
        return 78
    target_words = set(target.split())
    stem_words = set(stem.split())
    if target_words and target_words <= stem_words:
        return 72
    return 0


def search_apps(name: str, limit: int = 8) -> List[Dict[str, str]]:
    """Search only Start Menu shortcuts and standard install folders."""
    key = normalize(name)
    if key in _APP_CACHE:
        return _APP_CACHE[key]
    scored: List[Tuple[int, Path]] = []
    for path in _iter_app_files():
        score = _app_score(name, path)
        if score:
            scored.append((score, path))
    scored.sort(key=lambda item: (-item[0], len(str(item[1])), str(item[1]).lower()))
    results: List[Dict[str, str]] = []
    for score, path in scored[:limit]:
        results.append({"name": path.stem, "path": str(path), "score": str(score)})
    _APP_CACHE[key] = results
    return results


def resolve_app(name: str, apps: Dict[str, str]) -> Optional[str]:
    key = normalize(name)
    if key in apps:
        return apps[key]
    # Try a simple singular/plural or "the X app" cleanup.
    cleaned = re.sub(r"\b(the|app|application|program)\b", " ", key)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in apps:
        return apps[cleaned]
    return None


def _launch_target(target: str) -> None:
    value = (target or "").strip()
    if not value:
        raise ValueError("empty app target")
    # URI schemes (ms-settings:, microsoft-edge:, https://...) use the shell.
    is_drive_path = bool(re.match(r"^[A-Za-z]:[\\/]", value))
    if not is_drive_path and re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value):
        os.startfile(value)  # type: ignore[attr-defined]
        return
    path = Path(value)
    if path.is_absolute():
        os.startfile(str(path))  # type: ignore[attr-defined]
        return
    subprocess.Popen([value], close_fds=True)


def _image_name(target: str) -> Optional[str]:
    value = (target or "").strip()
    if not value:
        return None
    is_drive_path = bool(re.match(r"^[A-Za-z]:[\\/]", value))
    if not is_drive_path and re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value):
        return None  # URI target: nothing to kill
    name = Path(value).name
    if name and not name.lower().endswith(".exe"):
        name += ".exe"
    return name or None


def close_app(target: str, timeout: float = 10.0) -> Tuple[bool, str]:
    image = _image_name(target)
    if not image:
        return False, "That app cannot be closed this way."
    try:
        result = subprocess.run(
            ["taskkill", "/IM", image, "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return False, f"Could not close {image}: {exc}"
    output = (result.stdout or result.stderr or "").strip()
    if result.returncode == 0:
        return True, f"Closed {image}."
    if "not found" in output.lower() or "no running instance" in output.lower():
        return False, f"{image} is not running."
    return False, output or f"Could not close {image}."


# ---------------------------------------------------------------------------
# Windows Core Audio (volume + system mute) without extra dependencies
# ---------------------------------------------------------------------------


class _AudioUnavailable(RuntimeError):
    pass


def _set_audio(level: Optional[float] = None, muted: Optional[bool] = None) -> None:
    if os.name != "nt":
        raise _AudioUnavailable("Windows audio is only available on Windows.")
    import ctypes
    import uuid
    from ctypes import POINTER, byref, c_float, c_uint, c_ubyte, c_ushort, c_ulong, c_void_p
    from ctypes.wintypes import BOOL, DWORD

    HRESULT = ctypes.c_long
    QI = ctypes.WINFUNCTYPE(HRESULT, c_void_p, c_void_p, POINTER(c_void_p))
    AR = ctypes.WINFUNCTYPE(c_ulong, c_void_p)
    REL = ctypes.WINFUNCTYPE(c_ulong, c_void_p)

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", c_uint),
            ("Data2", c_ushort),
            ("Data3", c_ushort),
            ("Data4", c_ubyte * 8),
        ]

    def make_guid(text: str) -> GUID:
        value = uuid.UUID(text)
        result = GUID()
        result.Data1 = value.time_low
        result.Data2 = value.time_mid
        result.Data3 = value.time_hi_version
        for index, byte in enumerate(value.bytes[8:]):
            result.Data4[index] = byte
        return result

    clsid = make_guid("BCDE0395-E52F-467C-8E3D-C4579291692E")
    iid_enumerator = make_guid("A95664D2-9614-4F35-A746-DE8DB63617E6")
    iid_volume = make_guid("5CDF2C82-841E-4546-9722-0CF74078229A")

    class IMMDevice(ctypes.Structure):
        pass

    class IMMDeviceVtbl(ctypes.Structure):
        _fields_ = [
            ("QueryInterface", QI),
            ("AddRef", AR),
            ("Release", REL),
            ("Activate", ctypes.WINFUNCTYPE(HRESULT, c_void_p, POINTER(GUID), DWORD, c_void_p, POINTER(c_void_p))),
            ("OpenPropertyStore", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetId", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetState", ctypes.WINFUNCTYPE(HRESULT)),
        ]

    IMMDevice._fields_ = [("lpVtbl", POINTER(IMMDeviceVtbl))]

    class IMMDeviceEnumeratorVtbl(ctypes.Structure):
        _fields_ = [
            ("QueryInterface", QI),
            ("AddRef", AR),
            ("Release", REL),
            ("EnumAudioEndpoints", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetDefaultAudioEndpoint", ctypes.WINFUNCTYPE(HRESULT, c_void_p, c_uint, c_uint, POINTER(POINTER(IMMDevice)))),
            ("GetDevice", ctypes.WINFUNCTYPE(HRESULT)),
            ("RegisterEndpointNotificationCallback", ctypes.WINFUNCTYPE(HRESULT)),
            ("UnregisterEndpointNotificationCallback", ctypes.WINFUNCTYPE(HRESULT)),
        ]

    class IMMDeviceEnumerator(ctypes.Structure):
        _fields_ = [("lpVtbl", POINTER(IMMDeviceEnumeratorVtbl))]

    class IAudioEndpointVolumeVtbl(ctypes.Structure):
        _fields_ = [
            ("QueryInterface", QI),
            ("AddRef", AR),
            ("Release", REL),
            ("RegisterControlChangeNotify", ctypes.WINFUNCTYPE(HRESULT)),
            ("UnregisterControlChangeNotify", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetChannelCount", ctypes.WINFUNCTYPE(HRESULT)),
            ("SetMasterVolumeLevel", ctypes.WINFUNCTYPE(HRESULT)),
            ("SetMasterVolumeLevelScalar", ctypes.WINFUNCTYPE(HRESULT, c_void_p, c_float, c_void_p)),
            ("GetMasterVolumeLevel", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetMasterVolumeLevelScalar", ctypes.WINFUNCTYPE(HRESULT, c_void_p, POINTER(c_float))),
            ("SetChannelVolumeLevel", ctypes.WINFUNCTYPE(HRESULT)),
            ("SetChannelVolumeLevelScalar", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetChannelVolumeLevel", ctypes.WINFUNCTYPE(HRESULT)),
            ("GetChannelVolumeLevelScalar", ctypes.WINFUNCTYPE(HRESULT)),
            ("SetMute", ctypes.WINFUNCTYPE(HRESULT, c_void_p, BOOL, c_void_p)),
            ("GetMute", ctypes.WINFUNCTYPE(HRESULT, c_void_p, POINTER(BOOL))),
        ]

    class IAudioEndpointVolume(ctypes.Structure):
        _fields_ = [("lpVtbl", POINTER(IAudioEndpointVolumeVtbl))]

    ole32 = ctypes.windll.ole32
    initialized = ole32.CoInitialize(None)
    enum = None
    device = None
    volume = None
    try:
        enum_ptr = c_void_p()
        hr = ole32.CoCreateInstance(
            byref(clsid), None, 1, byref(iid_enumerator), byref(enum_ptr)
        )
        if hr < 0:
            raise _AudioUnavailable(f"CoCreateInstance failed (0x{hr & 0xFFFFFFFF:08x})")
        enum = ctypes.cast(enum_ptr, POINTER(IMMDeviceEnumerator))
        device_ptr = POINTER(IMMDevice)()
        hr = enum.contents.lpVtbl.contents.GetDefaultAudioEndpoint(
            ctypes.cast(enum, c_void_p), 0, 0, byref(device_ptr)
        )
        if hr < 0:
            raise _AudioUnavailable(f"GetDefaultAudioEndpoint failed (0x{hr & 0xFFFFFFFF:08x})")
        device = device_ptr
        volume_ptr = c_void_p()
        hr = device.contents.lpVtbl.contents.Activate(
            ctypes.cast(device, c_void_p), byref(iid_volume), 23, None, byref(volume_ptr)
        )
        if hr < 0:
            raise _AudioUnavailable(f"Activate failed (0x{hr & 0xFFFFFFFF:08x})")
        volume = ctypes.cast(volume_ptr, POINTER(IAudioEndpointVolume))
        vtable = volume.contents.lpVtbl.contents
        if level is not None:
            clamped = max(0.0, min(100.0, float(level)))
            hr = vtable.SetMasterVolumeLevelScalar(
                ctypes.cast(volume, c_void_p), c_float(clamped / 100.0), None
            )
            if hr < 0:
                raise _AudioUnavailable(f"SetMasterVolumeLevelScalar failed (0x{hr & 0xFFFFFFFF:08x})")
        if muted is not None:
            hr = vtable.SetMute(
                ctypes.cast(volume, c_void_p), BOOL(bool(muted)), None
            )
            if hr < 0:
                raise _AudioUnavailable(f"SetMute failed (0x{hr & 0xFFFFFFFF:08x})")
    finally:
        try:
            if volume is not None:
                volume.contents.lpVtbl.contents.Release(ctypes.cast(volume, c_void_p))
            if device is not None:
                device.contents.lpVtbl.contents.Release(ctypes.cast(device, c_void_p))
            if enum is not None:
                enum.contents.lpVtbl.contents.Release(ctypes.cast(enum, c_void_p))
        finally:
            if initialized in (0, 1):
                ole32.CoUninitialize()


def set_system_volume(percent: float) -> None:
    _set_audio(level=percent)


def set_system_mute(muted: bool = True) -> None:
    _set_audio(muted=muted)


def lock_workstation() -> None:
    if os.name != "nt":
        raise _AudioUnavailable("Locking the screen is only available on Windows.")
    import ctypes

    if not ctypes.windll.user32.LockWorkStation():
        raise OSError("LockWorkStation failed")


# ---------------------------------------------------------------------------
# Draft validation (model output -> safe routine)
# ---------------------------------------------------------------------------


class RoutineError(Exception):
    """A draft cannot be turned into a safe routine."""


class NeedsClarification(RoutineError):
    """Ask the user one short question, then try again."""

    def __init__(self, question: str) -> None:
        super().__init__(question)
        self.question = question


_ACTION_ALIASES = {
    "speak": "say",
    "tell": "say",
    "open": "open_url",
    "openurl": "open_url",
    "open_website": "open_url",
    "navigate": "open_url",
    "launch": "open_app",
    "launch_app": "open_app",
    "start_app": "open_app",
    "run_app": "open_app",
    "kill_app": "close_app",
    "close": "close_app",
    "question": "ask",
    "pause": "wait",
    "delay": "wait",
    "sleep": "sleep_pc",
    "sleep_pc": "sleep_pc",
    "shutdown": "shutdown_pc",
    "shut_down": "shutdown_pc",
    "shutdown_pc": "shutdown_pc",
    "lock": "lock_screen",
    "lock_screen": "lock_screen",
    "volume": "set_volume",
    "setvolume": "set_volume",
    "set_volume": "set_volume",
    "unmute": "unmute",
    "mute_sound": "mute",
}


def _first(params: Dict[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in params and params[name] not in (None, ""):
            return params[name]
    return default


def _validate_url(url: str) -> str:
    value = (url or "").strip()
    if not re.match(r"^https?://", value, re.IGNORECASE):
        raise NeedsClarification(
            "Which web address should I open? Please say the full address."
        )
    if re.search(r"[;&|`><\r\n]", value) or any(ch.isspace() for ch in value):
        raise RoutineError("That URL contains forbidden characters.")
    if len(value) > 2000:
        raise RoutineError("That URL is too long.")
    try:
        import jarvis_tabs

        ok, err = jarvis_tabs.is_safe_public_url(value)
        if not ok:
            raise RoutineError(err)
    except ImportError:
        pass
    return value


def validate_draft(
    draft: Any,
    doc: Dict[str, Any],
    *,
    allow_power: bool = False,
    resolve_missing_apps: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Validate a model draft.  Returns (routine, new app entries)."""
    if not isinstance(draft, dict):
        raise NeedsClarification("What should the routine do, step by step?")
    if isinstance(draft.get("routine"), dict):
        draft = draft["routine"]

    name = str(_first(draft, "name", "title", default="") or "").strip()
    trigger = str(_first(draft, "trigger", "keyword", "phrase", default="") or "").strip()
    steps_raw = _first(draft, "steps", "actions", default=[])
    if not isinstance(steps_raw, list) or not steps_raw:
        raise NeedsClarification("What should the routine do, step by step?")
    if len(steps_raw) > MAX_STEPS:
        raise RoutineError(f"A routine can have at most {MAX_STEPS} steps.")
    if not trigger:
        trigger = name
    if not name:
        name = trigger
    if not normalize(trigger):
        raise NeedsClarification("What phrase should start this routine?")
    if len(trigger.split()) > 6:
        raise NeedsClarification(
            "What short phrase should start this routine, in six words or fewer?"
        )
    if len(name) > 60 or len(trigger) > 60:
        raise RoutineError("That routine name or trigger is too long.")
    trigger_norm = normalize(trigger)
    if trigger_norm.startswith("jarvis "):
        trigger_norm = trigger_norm[len("jarvis ") :]
    if not trigger_norm:
        raise NeedsClarification("What phrase should start this routine?")

    apps = dict(doc.get("apps", {}))
    new_apps: Dict[str, str] = {}
    steps: List[Dict[str, Any]] = []

    def resolve_or_search(app_name: str) -> str:
        key = normalize(app_name)
        if not key:
            raise NeedsClarification("Which app should the routine use?")
        target = resolve_app(app_name, apps)
        if target:
            return key
        if not resolve_missing_apps:
            # Loading a hand-edited file: keep the name and let run time decide.
            if key:
                apps[key] = key
                return key
            raise RoutineError("An app step has no app name.")
        matches = search_apps(app_name)
        if len(matches) == 1:
            new_apps[key] = matches[0]["path"]
            apps[key] = matches[0]["path"]
            return key
        if len(matches) > 1:
            choices = ", ".join(match["name"] for match in matches[:3])
            raise NeedsClarification(
                f"I found more than one app matching {app_name}: {choices}. "
                "Which one did you mean?"
            )
        raise NeedsClarification(
            f"I could not find an app called {app_name}. What is it called?"
        )

    for raw in steps_raw:
        if not isinstance(raw, dict):
            raise NeedsClarification("Please say the routine steps one at a time.")
        action = _normalize_action(_first(raw, "action", "type", "do", default=""))
        action = _ACTION_ALIASES.get(action, action)
        if action == "unmute":
            steps.append({"action": "mute", "muted": False})
            continue
        if action not in ALLOWED_ACTIONS:
            raise NeedsClarification(
                "I can only say something, open a web address or app, close an "
                "app or Jarvis's browser, ask a question, wait, lock the screen, "
                "change volume, or mute."
            )
        if action == "close_jarvis_browser":
            steps.append({"action": "close_jarvis_browser"})
            continue
        if action == "say":
            text = str(_first(raw, "text", "message", "say", default="")).strip()
            if not text:
                raise NeedsClarification("What should I say?")
            steps.append({"action": "say", "text": text[:500]})
        elif action == "ask":
            text = str(_first(raw, "text", "question", "message", default="")).strip()
            if not text:
                raise NeedsClarification("What should I ask?")
            steps.append({"action": "ask", "text": text[:500]})
        elif action == "open_url":
            url = _validate_url(str(_first(raw, "url", "address", "link", default="")))
            steps.append({"action": "open_url", "url": url})
        elif action == "open_urls":
            raw_urls = _first(raw, "urls", "links", "sites", default=[])
            if isinstance(raw_urls, str):
                raw_urls = [x.strip() for x in raw_urls.split(",") if x.strip()]
            if not isinstance(raw_urls, list) or not raw_urls:
                raise NeedsClarification("Which web addresses should this routine open?")
            if len(raw_urls) > 8:
                raise RoutineError("An open_urls step can open at most 8 addresses.")
            validated_urls = [_validate_url(str(u)) for u in raw_urls]
            steps.append({"action": "open_urls", "urls": validated_urls})
        elif action in ("open_app", "close_app"):
            app = str(_first(raw, "app", "name", "application", default="")).strip()
            key = resolve_or_search(app)
            steps.append({"action": action, "app": key})
        elif action == "wait":
            try:
                seconds = float(_first(raw, "seconds", "duration", "time", default=1.0))
            except (TypeError, ValueError):
                raise NeedsClarification("How many seconds should I wait?")
            seconds = max(0.1, min(60.0, seconds))
            steps.append({"action": "wait", "seconds": round(seconds, 2)})
        elif action == "set_volume":
            try:
                level = int(
                    float(_first(raw, "level", "volume", "percent", "value", default=50))
                )
            except (TypeError, ValueError):
                raise NeedsClarification("What volume level, from zero to one hundred?")
            level = max(0, min(100, level))
            steps.append({"action": "set_volume", "level": level})
        elif action == "mute":
            muted = _first(raw, "muted", "mute", "state", default=True)
            if isinstance(muted, str):
                muted = normalize(muted) not in ("off", "false", "unmuted", "0")
            steps.append({"action": "mute", "muted": bool(muted)})
        elif action == "lock_screen":
            steps.append({"action": "lock_screen"})
        elif action in POWER_ACTIONS:
            if not allow_power:
                raise RoutineError(
                    "Power actions are turned off. Ask the user to enable "
                    "routine_allow_power_actions in voice_config.json first."
                )
            steps.append({"action": action})

    if not steps:
        raise NeedsClarification("What should the routine do, step by step?")

    routine = {"name": name, "trigger": trigger_norm, "steps": steps}
    return routine, new_apps


def add_routine(
    doc: Dict[str, Any],
    routine: Dict[str, Any],
    new_apps: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Return a new document with *routine* added or replaced."""
    updated = copy.deepcopy(doc)
    updated.setdefault("apps", {})
    for key, value in (new_apps or {}).items():
        updated["apps"][normalize(key)] = value
    trigger_norm = normalize(routine.get("trigger", ""))
    name_norm = normalize(routine.get("name", ""))
    routines = [
        item
        for item in updated.get("routines", [])
        if normalize(item.get("trigger", "")) != trigger_norm
        and normalize(item.get("name", "")) != name_norm
    ]
    routines.append(routine)
    updated["routines"] = routines[-MAX_ROUTINES:]
    return updated


def remove_routine(doc: Dict[str, Any], routine: Dict[str, Any]) -> Dict[str, Any]:
    updated = copy.deepcopy(doc)
    target_name = normalize(routine.get("name", ""))
    target_trigger = normalize(routine.get("trigger", ""))
    updated["routines"] = [
        item
        for item in updated.get("routines", [])
        if not (
            normalize(item.get("name", "")) == target_name
            and normalize(item.get("trigger", "")) == target_trigger
        )
    ]
    return updated


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model reply."""
    value = (text or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    start = min(
        [index for index in (value.find("{"), value.find("[")) if index >= 0],
        default=-1,
    )
    if start < 0:
        raise ValueError("No JSON found in model reply")
    end = max(value.rfind("}"), value.rfind("]"))
    if end <= start:
        raise ValueError("Unbalanced JSON in model reply")
    return json.loads(value[start : end + 1])


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class RoutineRunner:
    """Execute validated steps with callbacks supplied by the voice loop."""

    def __init__(
        self,
        *,
        speak: Callable[[str], Any],
        ask: Callable[[str], str],
        confirm: Callable[[str], bool],
        apps: Optional[Dict[str, str]] = None,
        allow_power: bool = False,
        should_stop: Optional[Callable[[], bool]] = None,
        close_jarvis_browser: Optional[Callable[[], Tuple[bool, str]]] = None,
    ) -> None:
        self.speak = speak
        self.ask = ask
        self.confirm = confirm
        self.apps = dict(apps or {})
        self.allow_power = allow_power
        self.should_stop = should_stop or (lambda: False)
        self.close_jarvis_browser = close_jarvis_browser

    def _wait(self, seconds: float) -> bool:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            if self.should_stop():
                return False
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        return not self.should_stop()

    def run(self, routine: Dict[str, Any], remainder: str = "") -> str:
        spoke = False
        try:
            for step in routine.get("steps", []):
                if self.should_stop():
                    return "Stopped."
                action = step.get("action")
                if action == "say":
                    self.speak(str(step.get("text", "")))
                    spoke = True
                elif action == "ask":
                    question = str(step.get("text", "")).replace("{remainder}", remainder)
                    reply = self.ask(question)
                    if reply:
                        spoke = True
                elif action == "open_url":
                    os.startfile(str(step.get("url", "")))  # type: ignore[attr-defined]
                elif action == "open_urls":
                    import webbrowser

                    urls = [str(u) for u in (step.get("urls") or [])]
                    for idx_u, target_u in enumerate(urls):
                        _validate_url(target_u)
                        webbrowser.open_new_tab(target_u)
                        if idx_u + 1 < len(urls):
                            if not self._wait(0.15):
                                return "Stopped."
                elif action == "open_app":
                    app = str(step.get("app", ""))
                    target = resolve_app(app, self.apps)
                    if not target:
                        message = f"I do not have an allowed app called {app}."
                        self.speak(message)
                        return message
                    _launch_target(target)
                elif action == "close_app":
                    app = str(step.get("app", ""))
                    if not self.confirm(f"close {app}"):
                        self.speak("Cancelled.")
                        return "Cancelled."
                    target = resolve_app(app, self.apps)
                    ok, message = close_app(target or app)
                    if not ok:
                        logger.warning("close_app %r: %s", app, message)
                elif action == "close_jarvis_browser":
                    if self.close_jarvis_browser is None:
                        message = "Closing Jarvis's browser is not available."
                        self.speak(message)
                        return message
                    ok, message = self.close_jarvis_browser()
                    if not ok:
                        logger.warning("close_jarvis_browser: %s", message)
                elif action == "wait":
                    if not self._wait(float(step.get("seconds", 1.0))):
                        return "Stopped."
                elif action == "lock_screen":
                    lock_workstation()
                elif action == "set_volume":
                    set_system_volume(float(step.get("level", 50)))
                elif action == "mute":
                    set_system_mute(bool(step.get("muted", True)))
                elif action in POWER_ACTIONS:
                    if not self.allow_power:
                        message = "Power actions are disabled."
                        self.speak(message)
                        return message
                    description = (
                        "put the computer to sleep"
                        if action == "sleep_pc"
                        else "shut the computer down"
                    )
                    if not self.confirm(description):
                        self.speak("Cancelled.")
                        return "Cancelled."
                    if action == "sleep_pc":
                        import ctypes

                        ctypes.windll.powrprof.SetSuspendState(False, True, False)
                    else:
                        subprocess.Popen(["shutdown", "/s", "/t", "0"], close_fds=True)
        except Exception as exc:
            logger.exception("Routine failed: %s", exc)
            message = f"I had trouble with that routine: {exc}"
            self.speak(message)
            return message
        if not spoke:
            self.speak("Done, sir.")
        return "Done."

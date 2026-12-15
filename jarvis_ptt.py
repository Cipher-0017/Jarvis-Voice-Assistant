"""C2: Push-to-Talk hotkey polling & UI Hold-to-Talk helper (no external packages)."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("jarvis_ptt")

_MOD_VKS = {
    "ctrl": (0x11,),      # VK_CONTROL
    "control": (0x11,),
    "alt": (0x12,),       # VK_MENU
    "shift": (0x10,),     # VK_SHIFT
    "win": (0x5B, 0x5C),
}

_KEY_VKS = {
    "space": 0x20,
    "spacebar": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "caps": 0x14,
    "capslock": 0x14,
    "insert": 0x2D,
    "pause": 0x13,
    "scrolllock": 0x91,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}


def parse_ptt_combo(spec: str = "Ctrl+Alt+Space") -> Tuple[List[Tuple[int, ...]], int]:
    """Parse hotkey chord into (modifier_vk_tuples, trigger_vk)."""
    parts = [p.strip().lower() for p in (spec or "Ctrl+Alt+Space").split("+") if p.strip()]
    mods: List[Tuple[int, ...]] = []
    key_vk = 0
    for p in parts:
        if p in _MOD_VKS:
            mods.append(_MOD_VKS[p])
        elif p in _KEY_VKS:
            key_vk = _KEY_VKS[p]
        elif len(p) == 1 and ("a" <= p <= "z" or "0" <= p <= "9"):
            key_vk = ord(p.upper())
    if not key_vk:
        key_vk = 0x20  # default Space
    return mods, key_vk


def is_combo_pressed(mods: List[Tuple[int, ...]], key_vk: int) -> bool:
    """Return True if all modifier VKs + trigger VK are currently held down (Win32)."""
    try:
        user32 = ctypes.windll.user32
        for group in mods:
            if not any((user32.GetAsyncKeyState(vk) & 0x8000) != 0 for vk in group):
                return False
        return (user32.GetAsyncKeyState(key_vk) & 0x8000) != 0
    except Exception:
        return False


class PushToTalkController:
    """Tracks PTT state from either Ctrl+Alt+Space hold or UI Hold-to-Talk button."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ui_held = False
        self.hotkey_held = False
        self.active_event = threading.Event()
        self.pending_frames: List[bytes] = []
        self._stop_flag = threading.Event()

    def is_holding(self) -> bool:
        return self.active_event.is_set()

    def set_ui_hold(self, held: bool) -> None:
        with self._lock:
            self.ui_held = bool(held)
            if self.ui_held or self.hotkey_held:
                self.active_event.set()
            else:
                self.active_event.clear()

    def start_hotkey_poller(
        self,
        combo_spec: str,
        *,
        is_enabled_fn: Callable[[], bool],
        is_muted_fn: Callable[[], bool],
        on_start: Callable[[], None],
        on_release: Callable[[], None],
        stop_event: Optional[threading.Event] = None,
    ) -> threading.Thread:
        mods, key_vk = parse_ptt_combo(combo_spec)
        stop_ev = stop_event or self._stop_flag

        def _worker() -> None:
            was_pressed = False
            while not stop_ev.is_set():
                if not is_enabled_fn() or is_muted_fn():
                    if was_pressed:
                        was_pressed = False
                        with self._lock:
                            self.hotkey_held = False
                            if not self.ui_held:
                                self.active_event.clear()
                    time.sleep(0.12)
                    continue
                down = is_combo_pressed(mods, key_vk)
                if down and not was_pressed:
                    was_pressed = True
                    with self._lock:
                        self.hotkey_held = True
                        self.active_event.set()
                    try:
                        on_start()
                    except Exception:
                        pass
                elif not down and was_pressed:
                    was_pressed = False
                    with self._lock:
                        self.hotkey_held = False
                        if not self.ui_held:
                            self.active_event.clear()
                    try:
                        on_release()
                    except Exception:
                        pass
                time.sleep(0.04)

        t = threading.Thread(target=_worker, name="jarvis-ptt-poll", daemon=True)
        t.start()
        return t


__all__ = ["PushToTalkController", "is_combo_pressed", "parse_ptt_combo"]

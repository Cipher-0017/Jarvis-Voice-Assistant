"""C6: Code-only deterministic Windows desktop actions (Win32 API, no model decisions)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import os
from pathlib import Path
import re
import struct
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import jarvis_routines

logger = logging.getLogger("jarvis_desktop")

SCREENSHOTS_DIR = Path(__file__).resolve().parent / "screenshots"

DEFAULT_SWITCH_ALIASES: Dict[str, str] = {
    "edge": "msedge",
    "microsoft edge": "msedge",
    "browser": "msedge",
    "notepad": "notepad",
    "obsidian": "obsidian",
    "calculator": "calculator",
    "explorer": "explorer",
    "file explorer": "explorer",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "terminal": "windowsterminal",
    "powershell": "powershell",
}


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


def capture_screen_png_bytes(*, downscale: int = 1) -> Tuple[bytes, int, int]:
    """Capture primary virtual desktop via Win32 GDI into local PNG bytes."""
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass
    w = int(user32.GetSystemMetrics(0))
    h = int(user32.GetSystemMetrics(1))
    hdc_scr = user32.GetDC(0)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_scr)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_scr, w, h)
    gdi32.SelectObject(hdc_mem, hbmp)
    gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_scr, 0, 0, 0x00CC0020)
    bmi = _BITMAPINFOHEADER(ctypes.sizeof(_BITMAPINFOHEADER), w, -h, 1, 24, 0, 0, 0, 0, 0, 0)
    stride = ((w * 3 + 3) // 4) * 4
    buf = ctypes.create_string_buffer(stride * h)
    gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), 0)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(0, hdc_scr)

    arr = np.frombuffer(buf.raw, dtype=np.uint8).reshape(h, stride)[:, : w * 3].reshape(h, w, 3)[:, :, ::-1]
    if downscale > 1:
        arr = arr[::downscale, ::downscale, :]
    sh, sw, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(sh))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!IIBBBBB", sw, sh, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_rows, 3))
        + chunk(b"IEND", b"")
    )
    return png, sw, sh


def take_screenshot(out_dir: Path = SCREENSHOTS_DIR) -> Tuple[bool, str]:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        png, w, h = capture_screen_png_bytes(downscale=1)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_path = out_dir / f"shot-{stamp}.png"
        tmp = out_path.with_suffix(".tmp.png")
        tmp.write_bytes(png)
        os.replace(tmp, out_path)
        logger.info("Saved local screenshot (%dx%d) to %s", w, h, out_path.name)
        return True, f"Saved screenshot to Desktop Jarvis screenshots ({out_path.name})."
    except Exception as exc:
        logger.warning("Screenshot failed: %s", exc)
        return False, "I couldn't take a screenshot right now."


def show_desktop() -> bool:
    try:
        import subprocess
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", "(New-Object -ComObject Shell.Application).ToggleDesktop()"],
            timeout=4,
            creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        )
        return res.returncode == 0
    except Exception:
        return False


def snap_window(direction: str) -> bool:
    """A7: Snap foreground window left or right using fixed Win+Left / Win+Right chord."""
    if os.name != "nt":
        return False
    dir_l = (direction or "").strip().lower()
    vk_arrow = 0x25 if dir_l == "left" else (0x27 if dir_l == "right" else 0)
    if not vk_arrow:
        return False
    try:
        user32 = ctypes.windll.user32
        VK_LWIN = 0x5B
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_LWIN, 0, 0, 0)
        user32.keybd_event(vk_arrow, 0, 0, 0)
        user32.keybd_event(vk_arrow, 0, KEYEVENTF_KEYUP, 0)
        user32.keybd_event(VK_LWIN, 0, KEYEVENTF_KEYUP, 0)
        return True
    except Exception:
        return False


def _foreground_action(sw_cmd: int) -> bool:
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        return bool(user32.ShowWindow(hwnd, sw_cmd))
    except Exception:
        return False


def _find_and_focus_window(needle: str) -> Tuple[bool, str]:
    user32 = ctypes.windll.user32
    needle_low = needle.lower()
    matched_hwnds: List[int] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value or ""
        if needle_low in title.lower():
            matched_hwnds.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    if not matched_hwnds:
        return False, f"I didn't find an open window matching {needle}."
    hwnd = matched_hwnds[0]
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    return True, f"Switched to {needle}."


def handle_desktop_command(
    text: str,
    config: Dict[str, Any],
    *,
    routines_doc: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("desktop_actions_enabled", True):
        return None
    norm = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower()).strip()
    norm = re.sub(r"^(?:hey\s+jarvis|jarvis)\s+", "", norm).strip()
    norm = re.sub(r"\s+please$", "", norm).strip()

    if norm in ("take a screenshot", "capture the screen", "take screenshot"):
        _ok, msg = take_screenshot()
        return {"reply": msg, "spoken": False}
    if norm in ("show the desktop", "show desktop", "minimize all windows"):
        ok = show_desktop()
        return {"reply": "Showing the desktop." if ok else "Couldn't toggle desktop.", "spoken": False}
    if norm in ("minimize this window", "minimize active window", "minimize window"):
        ok = _foreground_action(6)  # SW_MINIMIZE
        return {"reply": "Minimized the active window." if ok else "No active window to minimize.", "spoken": False}
    if norm in ("maximize this window", "maximize active window", "maximize window"):
        ok = _foreground_action(3)  # SW_MAXIMIZE
        return {"reply": "Maximized the active window." if ok else "No active window to maximize.", "spoken": False}
    if norm in ("snap this window left", "snap window left", "snap left"):
        ok = snap_window("left")
        return {"reply": "Snapped the active window left." if ok else "Could not snap the window left.", "spoken": False}
    if norm in ("snap this window right", "snap window right", "snap right"):
        ok = snap_window("right")
        return {"reply": "Snapped the active window right." if ok else "Could not snap the window right.", "spoken": False}
    if norm in ("open my downloads folder", "open downloads folder", "open downloads"):
        dl = Path.home() / "Downloads"
        if dl.is_dir():
            os.startfile(str(dl))  # nosec B606 -- user-requested fixed Downloads folder
            return {"reply": "Opened your Downloads folder.", "spoken": False}
        return {"reply": "I couldn't find your Downloads folder.", "spoken": False}

    m_sw = re.fullmatch(r"(?:switch to|focus|bring up)\s+(.+)", norm)
    if m_sw:
        target = jarvis_routines.normalize(m_sw.group(1))
        allowed_apps = dict((routines_doc or {}).get("apps", {}))
        aliases = dict(DEFAULT_SWITCH_ALIASES)
        aliases.update({jarvis_routines.normalize(k): k for k in allowed_apps})
        if target in aliases:
            _ok, msg = _find_and_focus_window(aliases[target] if target in DEFAULT_SWITCH_ALIASES else target)
            return {"reply": msg, "spoken": False}
        return {"reply": f"Switching is limited to allowlisted apps, and {target} is not allowlisted.", "spoken": False}

    return None


__all__ = [
    "DEFAULT_SWITCH_ALIASES",
    "SCREENSHOTS_DIR",
    "capture_screen_png_bytes",
    "handle_desktop_command",
    "show_desktop",
    "snap_window",
    "take_screenshot",
]

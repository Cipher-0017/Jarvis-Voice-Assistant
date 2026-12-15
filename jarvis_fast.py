"""Deterministic fast-command router and action receipts (code first, model last).

Handles zero-LLM-latency local intents right after stop/mute/memory/routines:
- Time and date
- System volume (up, down, set level, mute/unmute audio)
- Media transport keys (play/pause, next track, previous track)
- Open allowlisted apps & curated sites (strictly verified, real receipts)
- Close allowlisted apps (preserves 'confirm action' & browser disambiguation)
- Weather (uses OpenJarvis WeatherTool first, falling back to keyless Open-Meteo)
- Safe AST arithmetic ("what is 24 times 17", "15 percent of 240")
- Capabilities ("what can you do")
- Model action-claim guard: detects when an LLM reply claims it performed a
  tool action that did not run on the backend and warns the UI cleanly.
"""

from __future__ import annotations

import ast
import ctypes
import difflib
import json
import logging
import operator
import os
import re
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jarvis_routines

logger = logging.getLogger("jarvis_fast")

DEFAULT_FAST_SITES: Dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "calendar": "https://calendar.google.com",
    "wikipedia": "https://www.wikipedia.org",
}

DEFAULT_FAST_PHRASES: Dict[str, List[str]] = {
    "time": ["what time is it", "whats the time", "what is the time", "tell me the time", "current time"],
    "date": ["what day is it", "whats the date", "what is todays date", "what is the date", "todays date"],
    "capabilities": ["what can you do", "help me", "your capabilities", "list your commands"],
    "media_play_pause": ["play pause", "pause music", "resume music", "play music", "pause media", "pause video", "resume playback"],
    "media_next": ["next track", "next song", "skip track", "skip song"],
    "media_prev": ["previous track", "previous song", "last track", "last song"],
    "mute_audio": ["mute audio", "mute sound", "mute speakers", "mute volume"],
    "unmute_audio": ["unmute audio", "unmute sound", "unmute speakers", "unmute volume"],
}

_NUMBER_WORDS: Dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_WMO_CODES: Dict[int, str] = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "rime fog", 51: "light drizzle", 53: "drizzle",
    55: "dense drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers",
    81: "moderate showers", 82: "heavy showers", 95: "thunderstorm",
}


def _strip_wake(text: str) -> str:
    raw = jarvis_routines.normalize(text)
    words = raw.split()
    if words[:2] == ["hey", "jarvis"]:
        words = words[2:]
    elif words[:1] == ["jarvis"]:
        words = words[1:]
    if words and words[-1] == "please":
        words = words[:-1]
    return " ".join(words)


def _match_any(tail: str, candidates: Sequence[str], *, threshold: float = 0.86) -> bool:
    if not tail:
        return False
    for c in candidates:
        nc = jarvis_routines.normalize(c)
        if not nc:
            continue
        if tail == nc:
            return True
        if len(tail.split()) <= len(nc.split()) + 1:
            if difflib.SequenceMatcher(None, tail, nc).ratio() >= threshold:
                return True
    return False


def _send_media_key(vk: int) -> bool:
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, 2, 0)  # KEYEVENTF_KEYUP
        return True
    except Exception:
        return False


def _safe_eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("Unsupported expression")


def try_evaluate_math(text: str) -> Optional[str]:
    """Deterministically evaluate spoken or symbolic arithmetic like '19 * 7 + 3' or '15% of 240'."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    cleaned = re.sub(r"^(?:hey\s+jarvis|jarvis)[,:\s]+", "", cleaned).strip()
    cleaned = re.sub(r"[\s?!.,]+please$", "", cleaned).strip()
    cleaned = cleaned.rstrip("?!., ")
    if not cleaned:
        return None
    for prefix in ("what is ", "what's ", "whats ", "calculate ", "compute ", "how much is ", "eval "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break

    # Convert simple percent phrasing: "15 percent of 240" or "15% of 240"
    m_pct = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:\.\d+)?)", cleaned)
    if m_pct:
        val = (float(m_pct.group(1)) / 100.0) * float(m_pct.group(2))
        return f"{val:g}"

    # Token replacements for math operators
    expr = cleaned
    expr = expr.replace("divided by", "/").replace("multiplied by", "*")
    expr = expr.replace("times", "*").replace("plus", "+").replace("minus", "-")
    expr = expr.replace("mod", "%").replace("x", "*") if re.search(r"\d\s+x\s+\d", expr) else expr
    tokens = expr.split()
    mapped = [_NUMBER_WORDS.get(t, t) for t in tokens]
    candidate = " ".join(mapped)
    if not re.fullmatch(r"[\d\s+\-*/%().]+", candidate):
        return None
    if not any(op in candidate for op in "+-*/%"):
        return None
    if not re.search(r"\d", candidate):
        return None
    try:
        res = _safe_eval_ast(ast.parse(candidate, mode="eval"))
        if abs(res - round(res)) < 1e-9:
            return str(int(round(res)))
        return f"{res:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return None


def fetch_weather(city: str = "") -> Tuple[bool, str, Dict[str, Any]]:
    """Fetch current weather via OpenJarvis WeatherTool first, then Open-Meteo fallback."""
    loc = (city or "").strip()
    if not loc:
        return False, "No weather_city is configured in voice_config.json.", {"city": ""}
    # 1. Try existing OpenJarvis WeatherTool when an API key is configured.
    try:
        from openjarvis.tools.weather import WeatherTool

        tool = WeatherTool()
        res = tool.execute(location=loc, units="metric", days=0)
        if res.success and res.content:
            try:
                data = json.loads(res.content)
                cur = data.get("current") or {}
                temp = cur.get("temperature")
                desc = cur.get("description") or ""
                hum = cur.get("humidity_percent")
                if temp is not None:
                    spoken = f"In {loc}, it is {round(float(temp))} degrees Celsius"
                    if desc:
                        spoken += f" with {desc}"
                    if hum is not None:
                        spoken += f" and {hum} percent humidity"
                    spoken += "."
                    return True, spoken, {"city": loc, "source": "openweathermap", "data": data}
            except Exception:
                return True, res.content[:240], {"city": loc, "source": "openweathermap"}
    except Exception:
        pass

    # 2. Zero-key Open-Meteo geocoding + current weather fallback.
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(loc)
            + "&count=1&language=en&format=json"
        )
        with urllib.request.urlopen(geo_url, timeout=6) as r:
            geo = json.loads(r.read().decode("utf-8"))
        results = geo.get("results") or []
        if not results:
            return False, f"I couldn't find weather data for {loc}.", {"city": loc}
        top = results[0]
        lat = float(top["latitude"])
        lon = float(top["longitude"])
        place = str(top.get("name") or loc)
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
        )
        with urllib.request.urlopen(wx_url, timeout=6) as r:
            wx = json.loads(r.read().decode("utf-8"))
        cur = wx.get("current") or {}
        temp = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        hum = cur.get("relative_humidity_2m")
        code = int(cur.get("weather_code", -1))
        cond = _WMO_CODES.get(code, "")
        if temp is None:
            return False, f"Weather data for {place} was empty.", {"city": place}
        spoken = f"In {place} right now it is {round(float(temp))} degrees Celsius"
        if cond:
            spoken += f" with {cond}"
        if feels is not None:
            spoken += f", feels like {round(float(feels))}"
        if hum is not None:
            spoken += f", humidity {int(round(float(hum)))} percent"
        spoken += "."
        return True, spoken, {"city": place, "source": "open-meteo", "current": cur}
    except Exception as exc:
        logger.warning("Weather lookup failed for %r: %s", loc, exc)
        return False, f"I couldn't reach the weather service for {loc}.", {"city": loc}


def _current_volume_percent() -> Optional[int]:
    """Read current Windows master volume percent (0-100) via pycaw/CoreAudio if available."""
    try:
        from ctypes import POINTER, cast
        from openjarvis import __name__  # noqa: F401
    except Exception:
        pass
    try:
        # Reuse jarvis_routines private CoreAudio loader cleanly if comtypes is present.
        vol_fn = getattr(jarvis_routines, "_coreaudio_endpoint", None)
        if vol_fn is not None:
            ep = vol_fn()
            return int(round(ep.GetMasterVolumeLevelScalar() * 100.0))
    except Exception:
        pass
    return None


def _open_url_safe(url: str) -> Tuple[bool, str]:
    try:
        os.startfile(url)  # type: ignore[attr-defined]
        return True, ""
    except Exception as exc:
        return False, str(exc)


def _open_app_safe(target: str) -> Tuple[bool, str]:
    try:
        jarvis_routines._launch_target(target)
        return True, ""
    except Exception as exc:
        return False, str(exc)


def handle_fast_command(
    text: str,
    config: Dict[str, Any],
    *,
    routines_doc: Optional[Dict[str, Any]] = None,
    confirm_fn: Optional[Callable[[str], bool]] = None,
    call_name: str = "sir",
    weather_fetcher: Optional[Callable[[str], Tuple[bool, str, Dict[str, Any]]]] = None,
    approval_headers_fn: Optional[Callable[[], Dict[str, str]]] = None,
    backend_tool_prompt_fn: Optional[Callable[[str], str]] = None,
    browser_opener: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Return ``{'reply': str, 'spoken': bool, 'action': str, 'verified': bool}`` or None."""
    tail = _strip_wake(text)
    if not tail:
        return None

    phrases = config.get("fast_phrases") or DEFAULT_FAST_PHRASES
    call = (call_name or config.get("address_as") or "sir").strip()

    # 1. Time & Date
    if _match_any(tail, phrases.get("time", DEFAULT_FAST_PHRASES["time"])):
        now = datetime.now()
        return {
            "reply": f"It is {now.strftime('%I:%M %p').lstrip('0')}.",
            "spoken": False,
            "action": "fast_time",
            "verified": True,
        }
    if _match_any(tail, phrases.get("date", DEFAULT_FAST_PHRASES["date"])):
        now = datetime.now()
        return {
            "reply": f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}.",
            "spoken": False,
            "action": "fast_date",
            "verified": True,
        }

    # 2. Capabilities
    if _match_any(tail, phrases.get("capabilities", DEFAULT_FAST_PHRASES["capabilities"])):
        return {
            "reply": (
                f"Here is what I can do locally, {call}: "
                "tell time and date, check local weather, control volume and media, "
                "do quick math, manage timers and reminders, add to your notes inbox, "
                "search your Obsidian notes, run your saved routines, run safe web lookups, "
                "and open allowed apps or sites."
            ),
            "spoken": False,
            "action": "fast_capabilities",
            "verified": True,
        }

    # 3. Media transport keys
    if _match_any(tail, phrases.get("media_play_pause", DEFAULT_FAST_PHRASES["media_play_pause"])):
        ok = _send_media_key(0xB3)
        return {
            "reply": "Toggled media playback." if ok else "I could not send the media key on this system.",
            "spoken": False,
            "action": "fast_media_play_pause",
            "verified": ok,
        }
    if _match_any(tail, phrases.get("media_next", DEFAULT_FAST_PHRASES["media_next"])):
        ok = _send_media_key(0xB0)
        return {
            "reply": "Skipped to the next track." if ok else "I could not send the next-track key.",
            "spoken": False,
            "action": "fast_media_next",
            "verified": ok,
        }
    if _match_any(tail, phrases.get("media_prev", DEFAULT_FAST_PHRASES["media_prev"])):
        ok = _send_media_key(0xB1)
        return {
            "reply": "Went to the previous track." if ok else "I could not send the previous-track key.",
            "spoken": False,
            "action": "fast_media_prev",
            "verified": ok,
        }

    # 4. System volume
    if _match_any(tail, phrases.get("mute_audio", DEFAULT_FAST_PHRASES["mute_audio"])):
        try:
            jarvis_routines.set_system_mute(True)
            return {"reply": "Muted system audio.", "spoken": False, "action": "fast_mute_audio", "verified": True}
        except Exception as exc:
            return {"reply": f"Couldn't mute audio: {exc}", "spoken": False, "action": "fast_mute_audio", "verified": False}
    if _match_any(tail, phrases.get("unmute_audio", DEFAULT_FAST_PHRASES["unmute_audio"])):
        try:
            jarvis_routines.set_system_mute(False)
            return {"reply": "Unmuted system audio.", "spoken": False, "action": "fast_unmute_audio", "verified": True}
        except Exception as exc:
            return {"reply": f"Couldn't unmute audio: {exc}", "spoken": False, "action": "fast_unmute_audio", "verified": False}

    m_set_vol = re.fullmatch(r"(?:set|turn|put)?\s*(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:percent)?", tail)
    if m_set_vol:
        lvl = max(0, min(100, int(m_set_vol.group(1))))
        try:
            jarvis_routines.set_system_volume(lvl)
            return {"reply": f"Set volume to {lvl} percent.", "spoken": False, "action": "fast_volume", "verified": True}
        except Exception as exc:
            return {"reply": f"Couldn't change volume: {exc}", "spoken": False, "action": "fast_volume", "verified": False}

    if tail in ("volume up", "turn up volume", "turn volume up", "turn up the volume", "louder", "increase volume"):
        cur = _current_volume_percent()
        new_lvl = min(100, (cur if cur is not None else 50) + 10)
        try:
            jarvis_routines.set_system_volume(new_lvl)
            return {"reply": f"Turned volume up to {new_lvl} percent.", "spoken": False, "action": "fast_volume", "verified": True}
        except Exception as exc:
            return {"reply": f"Couldn't raise volume: {exc}", "spoken": False, "action": "fast_volume", "verified": False}

    if tail in ("volume down", "turn down volume", "turn volume down", "turn down the volume", "quieter", "lower volume", "decrease volume"):
        cur = _current_volume_percent()
        new_lvl = max(0, (cur if cur is not None else 50) - 10)
        try:
            jarvis_routines.set_system_volume(new_lvl)
            return {"reply": f"Turned volume down to {new_lvl} percent.", "spoken": False, "action": "fast_volume", "verified": True}
        except Exception as exc:
            return {"reply": f"Couldn't lower volume: {exc}", "spoken": False, "action": "fast_volume", "verified": False}

    # 5. Weather (route only direct weather asks here)
    m_wx = re.fullmatch(
        r"(?:whats|what is|how is|hows|check)?\s*(?:the\s+)?weather(?:\s+forecast)?(?:\s+today)?(?:\s+(?:in|for|at)\s+([a-z0-9\s]+))?",
        tail,
    )
    if m_wx:
        wx_city = (m_wx.group(1) or config.get("weather_city") or "").strip()
        if not wx_city:
            return {"reply": "Set weather_city in voice_config.json or ask for weather in a specific city.", "spoken": False, "action": "fast_weather", "verified": False}
        fn = weather_fetcher or fetch_weather
        ok, spoken, _meta = fn(wx_city)
        return {"reply": spoken, "spoken": False, "action": "fast_weather", "verified": ok}

    # 6. Simple arithmetic
    math_ans = try_evaluate_math(text)
    if math_ans is not None:
        return {
            "reply": f"That equals {math_ans}.",
            "spoken": False,
            "action": "fast_math",
            "verified": True,
        }

    # 7. Open allowlisted app / single or multi-site ("open X", "open X and Y", "go to X")
    m_open = re.fullmatch(r"(?:open|launch|start|go\s+to|visit|navigate\s+to)\s+(.+)", tail)
    if m_open:
        target_name = m_open.group(1).strip()
        apps = dict((routines_doc or {}).get("apps", {}))
        sites = dict(config.get("site_map") or config.get("fast_sites") or DEFAULT_FAST_SITES)
        resolved_app = jarvis_routines.resolve_app(target_name, apps)
        if resolved_app and not tail.startswith(("go to ", "visit ", "navigate to ")):
            ok, err = _open_app_safe(resolved_app)
            pretty = target_name.title() if target_name.islower() else target_name
            return {
                "reply": f"Opened {pretty}." if ok else f"Couldn't open {pretty}: {err}",
                "spoken": False,
                "action": "fast_open_app",
                "verified": ok,
            }
        try:
            import jarvis_tabs

            merged_sites = dict(jarvis_tabs.DEFAULT_SITE_MAP)
            merged_sites.update(sites)
            targets = jarvis_tabs.parse_multi_site_request(
                text, site_map=merged_sites, apps=apps
            )
            if targets:
                ok, msg = jarvis_tabs.open_sites(
                    targets,
                    config,
                    approval_headers_fn=approval_headers_fn,
                    backend_tool_prompt_fn=backend_tool_prompt_fn,
                    browser_opener=browser_opener,
                )
                return {
                    "reply": msg,
                    "spoken": False,
                    "action": "fast_open_site",
                    "verified": ok,
                }
        except ImportError:
            pass
        norm_site = jarvis_routines.normalize(target_name)
        for s_key, s_url in sites.items():
            if jarvis_routines.normalize(s_key) == norm_site:
                if not str(s_url).lower().startswith(("http://", "https://")):
                    break
                ok, err = _open_url_safe(str(s_url))
                pretty = s_key.title()
                return {
                    "reply": f"Opened {pretty}." if ok else f"Couldn't open {pretty}: {err}",
                    "spoken": False,
                    "action": "fast_open_site",
                    "verified": ok,
                }
        return None

    # 8. Close allowlisted app (keeps 'confirm action'; leaves Edge/browser phrases for _handle_browser_close_turn)
    m_close = re.fullmatch(r"(?:close|quit|exit)\s+(.+)", tail)
    if m_close:
        target_name = m_close.group(1).strip()
        if any(tok in target_name for tok in ("edge", "browser", "jarvis")):
            return None
        apps = dict((routines_doc or {}).get("apps", {}))
        resolved_app = jarvis_routines.resolve_app(target_name, apps)
        if resolved_app:
            pretty = target_name.title() if target_name.islower() else target_name
            if confirm_fn is not None and not confirm_fn(f"close {pretty}"):
                return {"reply": f"Cancelled closing {pretty}.", "spoken": False, "action": "fast_close_app", "verified": False}
            ok, msg = jarvis_routines.close_app(resolved_app)
            return {
                "reply": f"Closed {pretty}." if ok else msg,
                "spoken": False,
                "action": "fast_close_app",
                "verified": ok,
            }

    return None


_UNVERIFIED_ACTION_CLAIM_RE = re.compile(
    r"\b(?:i(?:'ve| have)?\s+(?:opened|launched|started|closed|killed|deleted|removed|created|wrote|written|saved|executed|ran|sent|emailed|booked|installed|restarted|muted|set)|done,\s+i\s+(?:opened|ran|deleted|closed))\b",
    re.IGNORECASE,
)


def detect_unverified_action_claim(reply: str, tools_executed: Sequence[str]) -> Optional[str]:
    """Return a warning message if the LLM claimed an action when NO tool executed."""
    if tools_executed:
        return None
    txt = (reply or "").strip()
    if not txt:
        return None
    if _UNVERIFIED_ACTION_CLAIM_RE.search(txt):
        return (
            "Unverified claim: model reply sounds like it took an action, "
            "but no backend tool ran on this turn."
        )
    return None


__all__ = [
    "DEFAULT_FAST_PHRASES",
    "DEFAULT_FAST_SITES",
    "detect_unverified_action_claim",
    "fetch_weather",
    "handle_fast_command",
    "try_evaluate_math",
]

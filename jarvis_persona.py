"""Configurable calm, concise persona & response-variant phrasing (no film-character claims)."""

from __future__ import annotations

import itertools
import threading
from typing import Any, Dict, List

_LOCK = threading.Lock()
_COUNTERS: Dict[str, Any] = {}


def build_persona_prompt(config: Dict[str, Any]) -> str:
    """Short (~130 token) system prompt preserving local LLM speed."""
    call = str(config.get("address_as") or "sir").strip() or "sir"
    custom = str(config.get("system_prompt") or "").strip()
    if custom and "{address_as}" in custom:
        return custom.format(address_as=call)
    return (
        f"You are Jarvis, {call}'s calm, concise local Windows assistant (simply named Jarvis, not a fictional persona). "
        "Be polite, dry, and direct; use light dry humor only rarely. "
        "Reply in one to three short spoken sentences with no markdown, lists, code fences, or URLs unless asked for detail. "
        "If unsure or missing information, say you don't know plainly. Ask one brief clarifying question if a request is ambiguous. "
        "Never claim you performed an action unless a tool actually ran and succeeded."
    )


def pick_variant(kind: str, config: Dict[str, Any]) -> str:
    """Cycle gently through varied phrasings to avoid repetitive canned speech."""
    call = str(config.get("address_as") or "sir").strip() or "sir"
    banks: Dict[str, List[str]] = {
        "acknowledge": [
            f"Yes, {call}?",
            "Listening.",
            "Go ahead.",
            "How can I help?",
        ],
        "done": [
            f"Done, {call}.",
            "All set.",
            "Sorted.",
            "Finished.",
        ],
        "goodbye": [
            f"Standing by, {call}.",
            "Goodbye for now.",
            "Returning to wake mode.",
        ],
        "think_hard": [
            "Thinking carefully about that.",
            "Give me a moment to work through that carefully.",
        ],
        "unclear": [
            "Sorry, I didn't catch that.",
            "That didn't come through clearly.",
        ],
        "no_speech": [
            "I didn't hear anything.",
            "Standing by when you're ready.",
        ],
    }
    choices = banks.get(kind)
    if not choices:
        return ""
    with _LOCK:
        it = _COUNTERS.get(kind)
        if it is None:
            it = itertools.cycle(range(len(choices)))
            _COUNTERS[kind] = it
        idx = next(it)
    return choices[idx]


__all__ = ["build_persona_prompt", "pick_variant"]

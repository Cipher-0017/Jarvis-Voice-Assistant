"""A1: Site shortcuts ('search YouTube/Google/Wikipedia/Amazon for X', 'play X on YouTube').

Deterministic URL-encoded template expansion, validated via jarvis_tabs
(http/https only, no chaining, SSRF protected), opens in a new tab of default
browser or Jarvis Playwright Edge ('open_site_mode'). Never auto-submits forms,
logs in, or buys.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
from typing import Any, Callable, Dict, Optional, Tuple

import jarvis_tabs

logger = logging.getLogger("jarvis_shortcuts")

DEFAULT_SHORTCUT_TEMPLATES: Dict[str, str] = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "google": "https://www.google.com/search?q={q}",
    "wikipedia": "https://en.wikipedia.org/wiki/Special:Search?search={q}",
    "amazon": "https://www.amazon.in/s?k={q}",
}

DEFAULT_SHORTCUT_PHRASES: Dict[str, Any] = {
    "youtube_play": r"(?:play|watch)\s+(.+?)\s+on\s+youtube",
    "youtube_search": r"search\s+youtube\s+(?:for\s+)?(.+)",
    "google_search": r"search\s+google\s+(?:for\s+)?(.+)",
    "wikipedia_search": r"(?:open\s+(?:the\s+)?wikipedia\s+(?:article|page)\s+(?:on|about|for)|search\s+wikipedia\s+(?:for|about)?)\s+(.+)",
    "amazon_search": r"search\s+amazon\s+(?:for\s+)?(.+)",
}


def _strip_wake(text: str) -> str:
    s = re.sub(r"^\s*(?:hey\s+jarvis|jarvis)[,:\s]*", "", (text or "").strip(), flags=re.I)
    s = re.sub(r"[\s,.!?]+please[\s,.!?]*$", "", s, flags=re.I)
    return s.strip(" .!?,")


def parse_shortcut_command(text: str, config: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, str]]:
    """Parse site shortcut phrase -> {'site': str, 'query': str, 'action': str} or None."""
    tail = _strip_wake(text)
    if not tail:
        return None
    phrases = (config or {}).get("site_shortcut_phrases") or DEFAULT_SHORTCUT_PHRASES

    checks = (
        ("youtube", "play", phrases.get("youtube_play", DEFAULT_SHORTCUT_PHRASES["youtube_play"])),
        ("youtube", "search", phrases.get("youtube_search", DEFAULT_SHORTCUT_PHRASES["youtube_search"])),
        ("google", "search", phrases.get("google_search", DEFAULT_SHORTCUT_PHRASES["google_search"])),
        ("wikipedia", "search", phrases.get("wikipedia_search", DEFAULT_SHORTCUT_PHRASES["wikipedia_search"])),
        ("amazon", "search", phrases.get("amazon_search", DEFAULT_SHORTCUT_PHRASES["amazon_search"])),
    )
    for site, act, pattern in checks:
        m = re.fullmatch(str(pattern), tail, flags=re.I)
        if m:
            q = m.group(1).strip(" .,!?")
            if q:
                return {"site": site, "query": q, "action": act}
    return None


def build_shortcut_url(
    site: str,
    query: str,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    templates = dict(DEFAULT_SHORTCUT_TEMPLATES)
    custom = (config or {}).get("site_shortcut_templates")
    if isinstance(custom, dict):
        for k, v in custom.items():
            if isinstance(k, str) and isinstance(v, str) and "{q}" in v:
                templates[k.lower().strip()] = v
    tmpl = templates.get(site.lower())
    if not tmpl:
        return False, f"No template configured for {site}."
    encoded = urllib.parse.quote_plus(query.strip()[:300])
    url = tmpl.replace("{q}", encoded)
    ok, err = jarvis_tabs.is_safe_public_url(url)
    if not ok:
        return False, err
    return True, url


def handle_shortcut_command(
    text: str,
    config: Dict[str, Any],
    *,
    approval_headers_fn: Optional[Callable[[], Dict[str, str]]] = None,
    backend_tool_prompt_fn: Optional[Callable[[str], str]] = None,
    browser_opener: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("site_shortcuts_enabled", True):
        return None
    parsed = parse_shortcut_command(text, config)
    if not parsed:
        return None
    site = parsed["site"]
    query = parsed["query"]
    ok_u, url_or_err = build_shortcut_url(site, query, config)
    if not ok_u:
        return {"reply": f"Refused unsafe shortcut URL: {url_or_err}", "spoken": False}

    label = f"{site.title()} search for {query}"
    ok, msg = jarvis_tabs.open_sites(
        [(label, url_or_err)],
        config,
        approval_headers_fn=approval_headers_fn,
        backend_tool_prompt_fn=backend_tool_prompt_fn,
        browser_opener=browser_opener,
    )
    # In Jarvis's Playwright mode, 'play X on YouTube' may click the first result (never auto-buy/submit).
    if (
        ok
        and site == "youtube"
        and parsed["action"] == "play"
        and str(config.get("open_site_mode") or "default").lower() == "jarvis"
        and backend_tool_prompt_fn is not None
    ):
        try:
            backend_tool_prompt_fn("Call browser_click with selector='first video result'. Reply briefly.")
            return {"reply": f"Opened YouTube results for {query} and clicked the first video.", "spoken": False}
        except Exception:
            pass
    return {"reply": msg if ok else f"Couldn't open {site.title()}: {msg}", "spoken": False}


__all__ = [
    "DEFAULT_SHORTCUT_PHRASES",
    "DEFAULT_SHORTCUT_TEMPLATES",
    "build_shortcut_url",
    "handle_shortcut_command",
    "parse_shortcut_command",
]

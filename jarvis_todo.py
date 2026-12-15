"""A2: Persistent local to-do list stored in %USERPROFILE%\\.openjarvis\\todo.json."""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

TODO_PATH = Path.home() / ".openjarvis" / "todo.json"


def _strip_wake(text: str) -> str:
    s = re.sub(r"^\s*(?:hey\s+jarvis|jarvis)[,:\s]*", "", (text or "").strip(), flags=re.I)
    s = re.sub(r"[\s,.!?]+please[\s,.!?]*$", "", s, flags=re.I)
    return s.strip()


def _norm(text: str) -> str:
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", cleaned)).strip()


class TodoStore:
    def __init__(self, path: Any = TODO_PATH) -> None:
        self.path = Path(path)

    def _load_raw(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {"version": 1, "items": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return data
        except Exception:
            pass
        return {"version": 1, "items": []}

    def _save_raw(self, doc: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def list_items(self, *, include_done: bool = True) -> List[Dict[str, Any]]:
        items = list(self._load_raw().get("items", []))
        if include_done:
            return items
        return [it for it in items if not it.get("done")]

    def add(self, title: str) -> Dict[str, Any]:
        clean = str(title or "").strip()[:200]
        doc = self._load_raw()
        item = {
            "id": uuid.uuid4().hex[:8],
            "title": clean,
            "done": False,
            "created_at": time.time(),
            "done_at": None,
        }
        doc["items"].append(item)
        self._save_raw(doc)
        return item

    def _find_best(self, query: str, *, only_open: bool = False) -> Optional[Dict[str, Any]]:
        qn = _norm(query)
        if not qn:
            return None
        items = self.list_items(include_done=not only_open)
        if qn.isdigit():
            idx = int(qn) - 1
            if 0 <= idx < len(items):
                return items[idx]
        for it in items:
            if _norm(it.get("title", "")) == qn:
                return it
        for it in items:
            if qn in _norm(it.get("title", "")):
                return it
        best = None
        for it in items:
            r = difflib.SequenceMatcher(None, qn, _norm(it.get("title", ""))).ratio()
            if r >= 0.68 and (best is None or r > best[0]):
                best = (r, it)
        return best[1] if best else None

    def mark_done(self, query: str) -> Optional[Dict[str, Any]]:
        doc = self._load_raw()
        hit = self._find_best(query, only_open=True)
        if not hit:
            return None
        for it in doc["items"]:
            if it.get("id") == hit.get("id"):
                it["done"] = True
                it["done_at"] = time.time()
                self._save_raw(doc)
                return it
        return None

    def remove(self, item_id: str) -> bool:
        doc = self._load_raw()
        before = len(doc["items"])
        doc["items"] = [it for it in doc["items"] if it.get("id") != item_id]
        if len(doc["items"]) != before:
            self._save_raw(doc)
            return True
        return False

    def clear_done(self) -> int:
        doc = self._load_raw()
        kept = [it for it in doc["items"] if not it.get("done")]
        removed = len(doc["items"]) - len(kept)
        if removed:
            doc["items"] = kept
            self._save_raw(doc)
        return removed

    def done_today_count(self, now_ts: Optional[float] = None) -> int:
        now_v = time.time() if now_ts is None else float(now_ts)
        lt = time.localtime(now_v)
        start_day = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, lt.tm_wday, lt.tm_yday, lt.tm_isdst))
        return sum(
            1 for it in self.list_items(include_done=True)
            if it.get("done") and float(it.get("done_at") or 0.0) >= start_day
        )

    def hud_summary(self, limit: int = 8) -> List[Dict[str, Any]]:
        return [
            {"id": it.get("id", ""), "title": it.get("title", "")}
            for it in self.list_items(include_done=False)[:limit]
        ]


def handle_todo_command(
    text: str,
    config: Dict[str, Any],
    store: TodoStore,
    *,
    confirm_fn: Optional[Callable[[str], bool]] = None,
) -> Optional[Dict[str, Any]]:
    if not config.get("todo_enabled", True):
        return None
    tail = _strip_wake(text)
    if not tail:
        return None
    low = _norm(tail)

    # Add
    m_add = re.match(r"^(?:add\s+to\s+my\s+to[\-\s]?do\s+list[:\s]+|add\s+to[\-\s]?do[:\s]+)(.+)$", tail, flags=re.I)
    if not m_add:
        m_add = re.match(r"^add\s+(.+?)\s+to\s+(?:my\s+)?to[\-\s]?do\s+list$", tail, flags=re.I)
    if m_add:
        title = m_add.group(1).strip(" .!?")
        if not title:
            return {"reply": "What should I add to your to-do list?", "spoken": False}
        item = store.add(title)
        return {"reply": f"Added '{item['title']}' to your to-do list.", "spoken": False, "todo_changed": True}

    # List
    if low in (
        "whats on my list", "what is on my list", "whats on my to do list",
        "what is on my to do list", "read my to do list", "show my to do list",
        "list my to dos", "list my todos",
    ):
        open_items = store.list_items(include_done=False)
        if not open_items:
            return {"reply": "Your to-do list is empty.", "spoken": False}
        lines = [f"{i}. {it['title']}" for i, it in enumerate(open_items[:8], 1)]
        extra = f" (plus {len(open_items) - 8} more)" if len(open_items) > 8 else ""
        return {
            "reply": f"You have {len(open_items)} item{'s' if len(open_items) != 1 else ''} on your to-do list: " + "; ".join(lines) + extra + ".",
            "spoken": False,
        }

    # Clear done items (requires 'confirm action')
    if low in ("clear my done items", "clear done items", "clear completed items", "clear my completed items", "clear my done to dos"):
        done_cnt = sum(1 for it in store.list_items(include_done=True) if it.get("done"))
        if not done_cnt:
            return {"reply": "There are no completed items to clear.", "spoken": False}
        if confirm_fn is not None and not confirm_fn(f"clear {done_cnt} completed to-do item{'s' if done_cnt != 1 else ''}"):
            return {"reply": "Cancelled. Your completed items were kept.", "spoken": False}
        removed = store.clear_done()
        return {"reply": f"Cleared {removed} completed to-do item{'s' if removed != 1 else ''}.", "spoken": False, "todo_changed": True}

    # Mark done
    m_done = re.match(r"^(?:mark\s+(.+?)\s+(?:as\s+)?done|complete\s+to[\-\s]?do\s+(.+)|finish\s+to[\-\s]?do\s+(.+))$", tail, flags=re.I)
    if m_done:
        q = (m_done.group(1) or m_done.group(2) or m_done.group(3) or "").strip()
        if any(w in _norm(q) for w in ("event", "reminder", "alarm", "schedule")):
            return None
        updated = store.mark_done(q)
        if not updated:
            return {"reply": f"I couldn't find an open to-do matching {q}.", "spoken": False}
        return {"reply": f"Marked '{updated['title']}' done.", "spoken": False, "todo_changed": True}

    # Remove item (requires 'confirm action')
    m_rem = re.match(r"^(?:remove|delete)\s+(.+?)(?:\s+from\s+(?:my\s+)?to[\-\s]?do\s+list)?$", tail, flags=re.I)
    if m_rem:
        q = m_rem.group(1).strip()
        ql = _norm(q)
        # Let calendar/reminder/routine/memory handlers handle their own explicit nouns.
        if any(w in ql.split() for w in ("event", "reminder", "schedule", "routine", "alarm", "file", "tab")):
            return None
        explicit_todo = "to do" in low or "todo" in low or "list" in low
        hit = store._find_best(q, only_open=False)
        if not hit:
            if explicit_todo:
                return {"reply": f"I couldn't find '{q}' on your to-do list.", "spoken": False}
            return None
        if confirm_fn is not None and not confirm_fn(f"remove '{hit['title']}' from your to-do list"):
            return {"reply": f"Kept '{hit['title']}' on your to-do list.", "spoken": False}
        store.remove(str(hit["id"]))
        return {"reply": f"Removed '{hit['title']}' from your to-do list.", "spoken": False, "todo_changed": True}

    return None


__all__ = ["TODO_PATH", "TodoStore", "handle_todo_command"]

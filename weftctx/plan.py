"""The plan an agent keeps for itself: the steps of the task at hand.

A plan is ``{"title": str|None, "items": [{"id": str|None, "text": str,
"status": "pending"|"in_progress"|"completed"}]}``. A plan update is the
``plan`` field of a canonical ``plan_update`` event (``weftctx.hosts``):

  {"op": "replace", "title": str|None, "items": [...]}
      the whole plan;
  {"op": "add", "items": [...]}
      items appended; an item whose non-empty id already exists replaces it;
  {"op": "update", "items": [{"id": str, "text": str|None, "status": str|None}]}
      items changed by id: ``status: "deleted"`` removes, None keeps.

Updates come from an agent's own task tool, so anything malformed is skipped
instead of raised: a bad shape must never cost the queue.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

STATUSES = ("pending", "in_progress", "completed")
DELETED = "deleted"
GOAL_MAX_CHARS = 500

_MARKS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]"}


def _clean(value: Any) -> Optional[str]:
    """The stripped text of a usable string, else None."""
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _status(value: Any) -> str:
    """One of the three statuses; anything else is pending."""
    return value if value in STATUSES else "pending"


def _item(raw: Any) -> Optional[Dict[str, Any]]:
    """A normalized plan item; None when there is no usable text."""
    if not isinstance(raw, dict):
        return None
    text = _clean(raw.get("text"))
    if text is None:
        return None
    return {"id": _clean(raw.get("id")), "text": text, "status": _status(raw.get("status"))}


def _items(raw: Any) -> List[Dict[str, Any]]:
    """Normalized items of a list; entries without usable text are dropped."""
    if not isinstance(raw, list):
        return []
    return [item for item in (_item(entry) for entry in raw) if item]


def _copy(plan: Any) -> Dict[str, Any]:
    """Our own normalized plan; anything unreadable becomes the empty plan."""
    if not isinstance(plan, dict):
        return {"title": None, "items": []}
    return {"title": _clean(plan.get("title")), "items": _items(plan.get("items"))}


def _add(items: List[Dict[str, Any]], raw: Any) -> None:
    item = _item(raw)
    if item is None:
        return
    if item["id"]:
        for position, existing in enumerate(items):
            if existing["id"] == item["id"]:
                items[position] = item
                return
    items.append(item)


def _change(items: List[Dict[str, Any]], raw: Any) -> None:
    if not isinstance(raw, dict):
        return
    item_id = _clean(raw.get("id"))
    if item_id is None:
        return
    status = raw.get("status")
    position = next((index for index, item in enumerate(items) if item["id"] == item_id), None)
    if status == DELETED:
        if position is not None:
            items.pop(position)
        return
    text = _clean(raw.get("text"))
    if position is not None:
        if text is not None:
            items[position]["text"] = text
        if status is not None:
            items[position]["status"] = _status(status)
    elif text is not None:
        items.append({"id": item_id, "text": text, "status": _status(status)})


def apply(plan: Any, update: Any) -> Dict[str, Any]:
    """A new plan with ``update`` applied; ``plan`` itself is never changed."""
    current = _copy(plan)
    if not isinstance(update, dict):
        return current
    raw_items = update.get("items")
    if not isinstance(raw_items, list):
        return current
    op = update.get("op")
    if op == "replace":
        return {"title": _clean(update.get("title")), "items": _items(raw_items)}
    if op == "add":
        for raw in raw_items:
            _add(current["items"], raw)
    elif op == "update":
        for raw in raw_items:
            _change(current["items"], raw)
    return current


def goal(plan: Any) -> Optional[str]:
    """What the plan is working on: the in-progress item, else the first pending."""
    current = _copy(plan)
    item = next((entry["text"] for entry in current["items"]
                 if entry["status"] == "in_progress"), None)
    if item is None:
        item = next((entry["text"] for entry in current["items"]
                     if entry["status"] == "pending"), None)
    title = current["title"]
    text = f"{title} — {item}" if title and item else title or item
    return text[:GOAL_MAX_CHARS] if text else None


def lines(plan: Any) -> List[str]:
    """One line per item, for a prompt or a session brief."""
    return [f"{_MARKS[entry['status']]} {entry['text']}" for entry in _copy(plan)["items"]]

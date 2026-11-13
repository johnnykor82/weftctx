"""Topic awareness for sawtooth rebuilds (ТЗ §4.4, owner requirement ПТ-4).

At a rebuild the verbatim history (P2 seed) should hold the CURRENT topic only:
if the conversation moved from fishing to microcontrollers, the long fishing
tail is not carried along. Earlier turns of the current topic that lie beyond
an off-topic stretch (the conversation returned to a topic) go into the memory
block as "topic history" instead — the seed must stay contiguous for the
append-only cache.

Signal: cosine similarity of a user message embedding to the centroid of the
last few substantive user messages. Calibrated on the owner's real sessions
(44 sessions, 12k messages, jina-embeddings-v5): other sessions score ~0.25 on
median against a 3-message centroid; at 0.3 only ~6% of same-session messages
fall below (at 0.4: 10%, and sub-tasks of one project already split). A topic
boundary also needs several substantive off-topic messages in a row. Short replies
("ок", "разрешаю") and host-injected prompts ("Review the conversation above…",
"[IMPORTANT: Background process…]") are not topic evidence and are skipped.
"""
from __future__ import annotations

import logging
import math
import re
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_TIMESTAMP_PREFIX = re.compile(r"^\[[A-Z][a-z]{2} \d{4}-\d{2}-\d{2} [\d:]+ [A-Z]+\]\s*")


def message_text(message: Dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return _TIMESTAMP_PREFIX.sub("", str(content or "")).strip()


def _normalize(vec: Sequence[float]) -> Optional[List[float]]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else None


def _centroid(vectors: List[List[float]]) -> Optional[List[float]]:
    if not vectors:
        return None
    dim = len(vectors[0])
    return _normalize([sum(v[i] for v in vectors) / len(vectors) for i in range(dim)])


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


class TopicTracker:
    """Classifies user turns as on/off the current topic using cached embeddings."""

    def __init__(self, engine: Any):
        self.engine = engine
        self._vectors: "OrderedDict[str, Optional[List[float]]]" = OrderedDict()

    def _cfg(self, key: str) -> Any:
        return self.engine.config.get(key)

    def substantive(self, message: Dict[str, Any]) -> bool:
        text = message_text(message)
        if len(text) < int(self._cfg("topic_min_chars") or 0):
            return False
        return not any(text.startswith(p) for p in (self._cfg("topic_ignore_prefixes") or []))

    def vectors(self, keys: List[str], messages: List[Dict[str, Any]]) -> Dict[str, Optional[List[float]]]:
        """Embeddings for the given user messages (cached by message key; one batch call for misses)."""
        missing = [(k, m) for k, m in zip(keys, messages) if k not in self._vectors]
        if missing:
            try:
                raw = self.engine.indexer.get_embeddings_batch([message_text(m)[:4000] for _, m in missing]) or []
            except Exception as e:
                logger.warning(f"topic: embedding batch failed: {e}")
                raw = []
            for i, (k, _m) in enumerate(missing):
                vec = raw[i] if i < len(raw) else None
                self._vectors[k] = _normalize(vec) if vec else None
            while len(self._vectors) > 20_000:
                self._vectors.popitem(last=False)
        return {k: self._vectors.get(k) for k in keys}

    def plan(self, messages: List[Dict[str, Any]], keys: List[str], current_start: int,
             earliest: int) -> Dict[str, Any]:
        """Topic plan for the history before `current_start` (the current turn), looking back no
        further than `earliest`.

        Returns {"boundary": index the seed must not start before (or None: no topic switch
        found), "history_turns": [(start, end)] earlier turns of the current topic beyond the
        boundary, newest first, "centroid_messages": n}."""
        result: Dict[str, Any] = {"boundary": None, "history_turns": [], "centroid_messages": 0}
        window = int(self._cfg("topic_window_messages") or 0)
        threshold = float(self._cfg("topic_similarity_threshold") or 0)
        run_needed = int(self._cfg("topic_boundary_run") or 0)
        if window <= 0 or run_needed <= 0:
            return result

        # user-turn spans, newest first: (start_index, end_index_exclusive)
        user_idx = [i for i in range(earliest, len(messages)) if messages[i].get("role") == "user"]
        spans = []
        for n, i in enumerate(user_idx):
            end = user_idx[n + 1] if n + 1 < len(user_idx) else len(messages)
            spans.append((i, end))
        spans.reverse()
        subst = [(s, e) for s, e in spans if self.substantive(messages[s])]
        if len(subst) <= window:
            return result
        vecs = self.vectors([keys[s] for s, _ in subst], [messages[s] for s, _ in subst])

        recent = [vecs[keys[s]] for s, _ in subst[:window] if vecs[keys[s]] is not None]
        centroid = _centroid(recent)
        result["centroid_messages"] = len(recent)
        if centroid is None:
            return result

        older = subst[window:]
        run, boundary_pos = 0, None
        for pos, (s, e) in enumerate(older):
            vec = vecs[keys[s]]
            on_topic = vec is None or _cos(vec, centroid) >= threshold
            run = 0 if on_topic else run + 1
            if run >= run_needed:
                boundary_pos = pos - run_needed + 1  # first off-topic message of the run
                break
        if boundary_pos is None:
            return result
        # The new topic must be established before the old one is dropped: right
        # after a switch the previous turns are the context of the transition.
        established = int(self._cfg("topic_min_new_topic_messages") or 0)
        if window + boundary_pos < established:
            return result
        # the seed may not reach back past the newest off-topic turn of the run
        first_off_start = older[boundary_pos][0]
        first_off_end = next(e for s, e in spans if s == first_off_start)
        result["boundary"] = first_off_end
        if self._cfg("topic_history_enabled"):
            result["history_turns"] = [
                (s, e) for s, e in older[boundary_pos + run_needed:]
                if vecs[keys[s]] is not None and _cos(vecs[keys[s]], centroid) >= threshold]
        return result

    def switched(self, messages: List[Dict[str, Any]], keys: List[str]) -> bool:
        """True when the last `topic_boundary_run` substantive user messages are all off the
        topic of the `topic_window_messages` substantive messages before them."""
        window = int(self._cfg("topic_window_messages") or 0)
        run_needed = int(self._cfg("topic_boundary_run") or 0)
        threshold = float(self._cfg("topic_similarity_threshold") or 0)
        idx = [i for i in range(len(messages) - 1, -1, -1)
               if messages[i].get("role") == "user" and self.substantive(messages[i])][: run_needed + window]
        if run_needed <= 0 or window <= 0 or len(idx) < run_needed + window:
            return False
        vecs = self.vectors([keys[i] for i in idx], [messages[i] for i in idx])
        before = _centroid([vecs[keys[i]] for i in idx[run_needed:] if vecs[keys[i]] is not None])
        if before is None:
            return False
        latest = [vecs[keys[i]] for i in idx[:run_needed]]
        return all(v is not None and _cos(v, before) < threshold for v in latest)

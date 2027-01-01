import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import requests
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

from . import classifier
from . import index
from . import store
from . import graph
from . import health
from . import slots
from .config import DEFAULT_CONFIG, cfg_value

logger = logging.getLogger(__name__)

# Strip our own [RETRIEVED CONTEXT] block when it leaks back as a "user message"
# from the previous turn — otherwise we keep searching for what we just retrieved.
_RETRIEVED_PREFIX_RE = re.compile(r"^\s*\[RETRIEVED CONTEXT\][\s\S]*?(?:\n\n|\Z)")

# Budget defaults (single source: config.DEFAULT_CONFIG; no config key for total tokens)
DEFAULT_TOTAL_TOKENS = 16000
DEFAULT_PROTECTED_TAIL = DEFAULT_CONFIG["protected_tail_turns"]
DEFAULT_STATE_BUDGET_RATIO = DEFAULT_CONFIG["state_budget_ratio"]
DEFAULT_RETRIEVED_BUDGET_RATIO = DEFAULT_CONFIG["retrieved_budget_ratio"]

# Mode-dependent weights. Stage 7 enables non-zero dependency weights now that
# execution-graph propagation is implemented (see _calculate_dependency_score).
# CLARIFICATION/debugging benefit most from graph context — those queries are
# almost always about the immediately-prior causal chain.
MODE_WEIGHTS = {
    'general':       {'similarity': 0.6,  'recency': 0.2,  'dependency': 0.1,  'type': 0.1},
    'reasoning':     {'similarity': 0.7,  'recency': 0.15, 'dependency': 0.05, 'type': 0.1},
    'factual':       {'similarity': 0.55, 'recency': 0.3,  'dependency': 0.05, 'type': 0.1},
    'debugging':     {'similarity': 0.35, 'recency': 0.35, 'dependency': 0.2,  'type': 0.1},
    'clarification': {'similarity': 0.4,  'recency': 0.35, 'dependency': 0.15, 'type': 0.1},
}

# Type weights
TYPE_WEIGHTS = {
    'decision': 1.0,
    'user_message': 0.8,
    'tool_output': 0.6,
    'assistant_message': 0.5,
}

@dataclass
class RouterInput:
    message: str
    execution_state: Dict[str, Any]
    segment_id: str
    recent_events: List[Dict[str, Any]] # Raw events from DB
    token_budget: int
    session_id: str
    # Clean-query fallback pass: build the query from the user anchor only
    # (last `query_anchor_user_messages` user messages), without the
    # goal/current_step/summary state glue.
    anchor_only: bool = False
    # FIX-1 anchor snapshot: the core's bounded, session-scoped selection of
    # the last user events (pure history -- the core removes the current
    # message's own event when its identity is known). None = no snapshot was
    # taken (legacy path); the anchor then falls back to recent_events.
    anchor_events: Optional[List[Dict[str, Any]]] = None

# Previous anchor messages are truncated to this many characters so a long
# old notification cannot drown the query vector; the current message is
# always taken whole.
ANCHOR_PREVIOUS_MESSAGE_MAX_CHARS = 500

@dataclass
class RetrievalCandidate:
    event_id: str
    score: float
    content: str
    type: str
    timestamp: str
    embedding_model_id: str = ""
    segment_id: str = ""
    dependency_bonus: float = 0.0
    # Score components, kept so a reranker can replace relevance without losing the rest.
    similarity: float = 0.0
    recency: float = 0.0
    type_weight: float = 0.0
    weights: Dict[str, float] = field(default_factory=dict)

@dataclass
class RouterResult:
    intent: str
    signals: Any # ClassifierSignals
    query: str
    candidates_retrieved: int
    candidates_selected: List[RetrievalCandidate]
    mode: str = "general"
    budget: Dict[str, Any] = field(default_factory=dict)

_TS_RE = re.compile(r"\[(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{4}-\d\d-\d\d \d\d:\d\d(?::\d\d)?(?: [A-Z]{2,5})?\]")
_PROC_RE = re.compile(r"proc_[0-9a-f]{6,}")
_WS_RE = re.compile(r"\s+")


def text_key(text: str) -> str:
    """Normalized text for "same content" checks: host timestamps, background
    process ids and whitespace differences do not make two events different."""
    t = _TS_RE.sub("", text or "")
    t = _PROC_RE.sub("proc_X", t)
    return _WS_RE.sub(" ", t).strip()


def dedup_same_text(candidates: List["RetrievalCandidate"]) -> List["RetrievalCandidate"]:
    """One candidate per identical (normalized) text: the newest copy survives and
    carries the best score of its group, so a fact seen many times is shown once."""
    groups: Dict[str, List["RetrievalCandidate"]] = {}
    order: List[str] = []
    for c in candidates:
        k = text_key(str(c.content or ""))
        if not k:
            k = "\0" + c.event_id
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(c)
    out = []
    for k in order:
        g = groups[k]
        keep = max(g, key=lambda c: (str(c.timestamp or ""), c.event_id))
        keep.score = max(c.score for c in g)
        out.append(keep)
    out.sort(key=lambda x: (-x.score, x.event_id))
    return out


def rank_recency_scores(items, plateau: float = 0.05, mid: float = 0.25,
                        floor: float = 0.05, shape: str = "exp") -> Dict[str, float]:
    """Recency by position, not by clock: items (event_id, timestamp) are ordered
    newest first; the newest `plateau` share gets 1.0, then the value falls along a
    curve that passes `mid` at the middle of the list and never goes below `floor`.
    A pause in work therefore ages nothing; only newer matching events do."""
    n = len(items)
    if n == 0:
        return {}
    order = sorted(items, key=lambda it: (str(it[1] or ""), str(it[0])), reverse=True)
    plateau = min(max(plateau, 0.0), 0.49)
    floor = min(max(floor, 0.0), 0.99)
    target = min(max((mid - floor) / (1.0 - floor), 1e-6), 0.999999)
    span = 0.5 - plateau
    out = {}
    for i, (event_id, _ts) in enumerate(order):
        x = i / (n - 1) if n > 1 else 0.0
        if x <= plateau:
            f = 1.0
        elif shape == "power":
            c = (target ** -0.5 - 1.0) / span
            f = (1.0 + c * (x - plateau)) ** -2
        else:
            k = -math.log(target) / span
            f = math.exp(-k * (x - plateau))
        out[event_id] = floor + (1.0 - floor) * f
    return out


def rerank_slices(documents: List[str], max_chars: int) -> List[Tuple[int, int]]:
    """Consecutive ``[(start, end), …]`` slices whose characters sum to ≤ max_chars.

    ``max_chars <= 0`` (or a pool that fits) is one slice; a single document
    longer than the limit goes alone. Each document lands in exactly one slice.
    """
    total = len(documents)
    if total == 0:
        return []
    if not max_chars or max_chars <= 0:
        return [(0, total)]
    slices: List[Tuple[int, int]] = []
    start = 0
    size = 0
    for index, document in enumerate(documents):
        length = len(document)
        if length > max_chars:
            if start < index:
                slices.append((start, index))
            slices.append((index, index + 1))
            start = index + 1
            size = 0
            continue
        if start < index and size + length > max_chars:
            slices.append((start, index))
            start = index
            size = 0
        size += length
    if start < total:
        slices.append((start, total))
    return slices


# §22: the reranker's safety filter rejects some real texts from memory with a
# 422 ("input rejected by content safety screening") — the free NVIDIA endpoint
# and the OpenRouter fallback alike. A rejected text is remembered, so later
# searches neither send it again nor repeat the split that found it.
# §22.1: the memory is shared through `reranker-rejected.txt` next to the
# database, one sha1 per line. The Hermes gateway and one MCP server per agent
# session are separate processes, and without the file every new session would
# pay for the same search again.
REJECTION_MEMORY_SIZE = 2000
REJECTION_FILE_NAME = "reranker-rejected.txt"
# Rejected pieces split at once per round after the first (smallest first).
REJECTION_SPLIT_FOCUS = 4


class RejectionMemory:
    """Fingerprints of the texts the reranker's filter refused, per database folder.

    The in-process LRU is the cache; the file is what processes and restarts
    share. A line is one `_rejection_key`. Nothing here raises: a missing or
    unreadable file just leaves the in-process cache working.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = path or None
        self._lock = threading.Lock()
        self._keys: "OrderedDict[str, None]" = OrderedDict()
        self._stamp: Optional[Tuple[int, int]] = None

    def known(self, key: str) -> bool:
        """True when this text was rejected before; counts as a fresh use (LRU)."""
        with self._lock:
            self._refresh_locked()
            if key not in self._keys:
                return False
            self._keys.move_to_end(key)
            return True

    def remember(self, key: str) -> None:
        """Remember one rejected text: in memory at once, then one line in the file."""
        with self._lock:
            self._refresh_locked()
            self._keys[key] = None
            self._keys.move_to_end(key)
            self._trim_locked()
            self._append_locked(key)

    def count(self) -> int:
        with self._lock:
            self._refresh_locked()
            return len(self._keys)

    def forget(self) -> None:
        """Drop the in-process memory; the file stays and is read again on the next look."""
        with self._lock:
            self._keys.clear()
            self._stamp = None

    # --- persistence -------------------------------------------------------

    def _refresh_locked(self) -> None:
        """Re-read the file only when its mtime (or size) changed since the last read."""
        if not self.path:
            return
        try:
            stat = os.stat(self.path)
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.debug("Rejected reranker texts %s: %s", self.path, exc)
            return
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._stamp:
            return
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as handle:
                lines = handle.read().splitlines()
        except OSError as exc:
            logger.debug("Rejected reranker texts %s: %s", self.path, exc)
            return
        for line in lines:
            key = line.strip()
            if key:
                self._keys[key] = None
                self._keys.move_to_end(key)
        self._trim_locked()
        self._stamp = stamp

    def _trim_locked(self) -> None:
        while len(self._keys) > REJECTION_MEMORY_SIZE:
            self._keys.popitem(last=False)

    def _append_locked(self, key: str) -> None:
        """One line per rejection in a single append; a grown file is rewritten."""
        if not self.path:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(key + "\n")
            # The file changed under us (another process may have written too):
            # read it again on the next look rather than trust this process.
            self._stamp = None
            stat = os.stat(self.path)
            # A line is 40 hex digits plus a newline, so the size is the line count.
            if stat.st_size > 2 * REJECTION_MEMORY_SIZE * 41:
                self._rewrite_locked()
        except OSError as exc:
            logger.debug("Rejected reranker texts %s: %s", self.path, exc)

    def _rewrite_locked(self) -> None:
        """Keep the newest REJECTION_MEMORY_SIZE lines: temp file plus os.replace."""
        path = self.path
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                lines = [line.strip() for line in handle.read().splitlines() if line.strip()]
            kept = lines[-REJECTION_MEMORY_SIZE:]
            handle_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                                                   prefix=".reranker-rejected.", suffix=".tmp")
            try:
                with os.fdopen(handle_fd, "w", encoding="utf-8") as out:
                    out.write("".join(key + "\n" for key in kept))
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp_path, path)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            stat = os.stat(path)
            self._stamp = (stat.st_mtime_ns, stat.st_size)
        except OSError as exc:
            logger.debug("Rejected reranker texts %s: %s", path, exc)


_memories: Dict[str, RejectionMemory] = {}
_memories_lock = threading.Lock()


def rejection_path_for_db(db_path: Optional[str]) -> Optional[str]:
    """`reranker-rejected.txt` in the database folder; None for in-memory databases."""
    if not db_path or db_path == ":memory:":
        return None
    return os.path.join(os.path.dirname(os.path.abspath(db_path)), REJECTION_FILE_NAME)


def rejection_memory(path: Optional[str] = None) -> RejectionMemory:
    """Process-wide instance per path — one memory object per database folder."""
    key = path or "<memory>"
    with _memories_lock:
        instance = _memories.get(key)
        if instance is None:
            instance = RejectionMemory(path)
            _memories[key] = instance
        return instance


def _rejection_key(endpoint: str, model: str, document: str) -> str:
    """Fingerprint of one text as sent: its endpoint, model and the text itself."""
    text = "\n".join((str(endpoint), str(model), str(document)))
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def _rejection_known(endpoint: str, model: str, document: str,
                     memory: Optional[RejectionMemory] = None) -> bool:
    """True when this text was rejected before; counts as a fresh use (LRU)."""
    key = _rejection_key(endpoint, model, document)
    return (memory or rejection_memory()).known(key)


def _remember_rejection(endpoint: str, model: str, document: str,
                        memory: Optional[RejectionMemory] = None) -> None:
    """Remember one rejected text: in memory and in the shared file."""
    key = _rejection_key(endpoint, model, document)
    (memory or rejection_memory()).remember(key)


def _rejection_count(memory: Optional[RejectionMemory] = None) -> int:
    return (memory or rejection_memory()).count()


def _forget_rejections() -> None:
    """Drop the in-process memory of every database (tests); the files stay."""
    with _memories_lock:
        instances = list(_memories.values())
    for instance in instances:
        instance.forget()


def _capacity_detail(error: BaseException) -> str:
    """Status + a short body fragment for the capacity log line (REQ-083-11).

    A transport timeout has no response and therefore no body.
    """
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        return type(error).__name__
    body = str(getattr(response, "text", "") or "")[:200]
    return f"HTTP {status}: {body}" if body else f"HTTP {status}"


def _missing_positions(length: int, data: Any) -> List[int]:
    """Part-local positions an HTTP 200 answer carries no score for.

    SPEC-WEFTCTX-04 REQ-083-12: an incomplete set means at least one position
    of the part without a score — index coverage, not a count of scores. An
    answer of the same size with duplicate or out-of-range indexes is invalid,
    not partial: it reports no missing position and stays for the callers'
    validation (strict in ``rerank_search``, unchanged in ``_rerank``).
    """
    if not isinstance(data, dict):
        return []
    results = data.get("results")
    if isinstance(results, list):
        if len(results) >= length:
            return []
        covered = set()
        for item in results:
            idx = item.get("index") if isinstance(item, dict) else None
            if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < length:
                covered.add(idx)
        return [position for position in range(length) if position not in covered]
    scores = data.get("scores")
    if isinstance(scores, list) and len(scores) < length:
        return list(range(len(scores), length))
    return []


def _answered_part(indexes: List[int], data: Any, missing: List[int]
                   ) -> Tuple[List[int], Any]:
    """``(indexes, data)`` trimmed to the positions the answer covers.

    The renumbering keeps the part-local indexes of the callers valid. On a
    duplicate index the first entry wins: the duplicate itself is the callers'
    business and must not be re-sent.
    """
    if not isinstance(data, dict):
        return indexes, data
    missing_set = set(missing)
    results = data.get("results")
    if isinstance(results, list):
        kept_indexes: List[int] = []
        kept_results: List[Any] = []
        seen = set()
        for item in results:
            idx = item.get("index") if isinstance(item, dict) else None
            if (isinstance(idx, int) and not isinstance(idx, bool)
                    and 0 <= idx < len(indexes)
                    and idx not in missing_set and idx not in seen):
                seen.add(idx)
                kept_results.append(dict(item, index=len(kept_indexes)))
                kept_indexes.append(indexes[idx])
        return kept_indexes, dict(data, results=kept_results)
    scores = data.get("scores")
    if isinstance(scores, list):
        count = len(indexes) - len(missing_set)
        return list(indexes[:count]), dict(data, scores=list(scores[:count]))
    return indexes, data


# §22.1: one scale for every part. NVIDIA returns the model's raw logit; the
# same model behind OpenRouter returns sigmoid(logit) in 0..1. Merged parts
# from both providers would rank −2.2 below 0.02, so every answer that is
# NVIDIA's (LiteLLM names the base in a header) or holds a score outside 0..1
# has all its scores put through the same sigmoid. Inside one part the order
# never changes; the callers see only 0..1.
NVIDIA_BASE_MARK = "nvidia.com"


def _sigmoid(value: float) -> float:
    """1/(1+e^-x) without an overflowing exponent at either end."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    return math.exp(value) / (1.0 + math.exp(value))


def _number(value: Any) -> Optional[float]:
    """The value as a finite float, or None (booleans are not scores)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _one_scale(data: Any, headers: Any) -> None:
    """Put one answered part on the 0..1 scale, in place (the parsed json is ours)."""
    if not isinstance(data, dict):
        return
    cells: List[Tuple[Any, Any]] = []
    results = data.get("results")
    if isinstance(results, list):
        for item in results:
            if not isinstance(item, dict):
                continue
            for name in ("relevance_score", "score"):
                if name in item:
                    cells.append((item, name))
                    break
    elif isinstance(data.get("scores"), list):
        scores = data["scores"]
        cells = [(scores, index) for index in range(len(scores))]
    else:
        return
    values = [number for number in (_number(cell[key]) for cell, key in cells)
              if number is not None]
    if not values:
        return
    base = ""
    if headers is not None:
        try:
            base = str(headers.get("x-litellm-model-api-base") or "")
        except Exception:
            base = ""
    if NVIDIA_BASE_MARK not in base.lower() and all(0.0 <= value <= 1.0 for value in values):
        return
    for cell, key in cells:
        number = _number(cell[key])
        if number is not None:
            cell[key] = _sigmoid(number)


class ContextRouter:
    """Assembles context package for the next LLM call."""

    def __init__(self, store: store.ContextStore, indexer: index.EmbeddingIndex,
                 config: Optional[Any] = None, segmenter=None):
        self.store = store
        self.indexer = indexer
        self.graph = graph.ExecutionGraph(store.db_path)
        self.config = config
        self.segmenter = segmenter
        # Optional fixed "now" for recency scoring (datetime, tz-aware); None = wall clock.
        self.reference_time = None
        self._rerank_spent = 0.0
        logger.info("ContextRouter initialized")

    def _service_health(self) -> health.ServiceHealth:
        """The shared breaker for the reranker.

        Built lazily: the router is sometimes constructed without `__init__`
        (tests) and the indexer may only appear after construction.
        """
        cached = getattr(self, "_health_instance", None)
        if cached is None:
            db_path = getattr(getattr(self, "indexer", None), "db_path", None)
            cached = health.for_db(db_path) if db_path else health.ServiceHealth(None)
            self._health_instance = cached
        return cached

    def _rejection_memory(self) -> RejectionMemory:
        """The rejection memory of this router's database folder (§22.1).

        Built lazily like `_service_health`: the router is sometimes built
        without `__init__`, and without an indexer there is no database folder
        — then the memory lives in the process only.
        """
        cached = getattr(self, "_rejection_memory_instance", None)
        if cached is None:
            db_path = getattr(getattr(self, "indexer", None), "db_path", None)
            cached = rejection_memory(rejection_path_for_db(db_path))
            self._rejection_memory_instance = cached
        return cached

    def _rerank_slots(self):
        """The machine-wide rerank slot manager for this router's database.

        SPEC-WEFTCTX-03: built per call — the limit is read per request, and
        a router built without an indexer has no database folder, so the
        limit is off there (existing parallelism measurements stay as they
        were). The slot folder lives next to the database, so every WeftCtx
        process on this machine shares it.
        """
        db_path = getattr(getattr(self, "indexer", None), "db_path", None)
        try:
            limit = int(self._cfg("reranker_global_max_parallel") or 0)
        except (TypeError, ValueError):
            limit = 0
        return slots.RerankSlots(slots.slot_dir_for_db(db_path), limit)

    def _cfg(self, key: str, default=None):
        """Registry keys fall back to DEFAULT_CONFIG; `default` is for other keys."""
        if key in DEFAULT_CONFIG:
            return cfg_value(self.config, key)
        if self.config is None:
            return default
        if hasattr(self.config, "get"):
            return self.config.get(key, default)
        return getattr(self.config, key, default)

    def run(self, router_input: RouterInput) -> RouterResult:
        """
        Main routing logic:
        1. Classify intent
        2. Build query
        3. Retrieve candidates
        4. Score and rank
        Returns RouterResult containing intent, signals, query, and candidates.
        """

        # 1. Intent Classification
        signals = self._get_signals(router_input)
        intent = classifier.resolve_intent(signals)
        # Intent overrides the heuristic mode picker — a CLARIFICATION question
        # always wants the clarification weights regardless of keyword matches.
        if intent == classifier.INTENT_CLARIFICATION:
            mode = "clarification"
        else:
            mode = self._get_retrieval_mode(router_input)

        logger.info(f"Intent classified: {intent}, mode={mode}")

        # 2. Build Query
        # anchor_only (clean-query fallback): user anchor only, no state glue.
        # Weighted mode (query_anchor_user_messages > 0 AND query_user_weight
        # > 0): two normalized embeddings mixed by the weight, searched as one
        # vector; the reranker text is the user anchor (state stays out of the
        # final ranking). Otherwise: the historical combined-string query.
        anchor_only = bool(getattr(router_input, "anchor_only", False))
        anchor_n = self._anchor_user_messages()
        user_weight = self._query_user_weight()
        weighted_vector = None
        if anchor_only:
            query = self._build_user_anchor(router_input, anchor_n if anchor_n > 0 else 1)
        elif anchor_n > 0 and user_weight > 0:
            user_anchor = self._build_user_anchor(router_input, anchor_n)
            state_text = self._build_state_text(router_input)
            # Reranker text: the user anchor (without the old goal); state text
            # only when there is no anchor at all.
            query = user_anchor or state_text
            if user_anchor or state_text:
                weighted_vector = self._weighted_query_vector(
                    user_anchor, state_text, user_weight)
                if weighted_vector is None:
                    # Embeddings unavailable or both components empty: nothing
                    # to search by — retrieval is skipped, like an empty query.
                    query = ""
        else:
            query = self._build_query(router_input, intent)
        if not query:
            logger.warning("Empty query, skipping retrieval.")
            return RouterResult(
                intent=intent, signals=signals, query="",
                candidates_retrieved=0, candidates_selected=[], mode=mode
            )

        # 3. Retrieve Candidates
        # router_top_k: 0 / missing → unlimited (return everything semantically close).
        top_k_cfg = self._cfg("router_top_k")
        try:
            top_k_int = int(top_k_cfg) if top_k_cfg else 0
        except (TypeError, ValueError):
            top_k_int = 0
        top_k_arg = top_k_int if top_k_int > 0 else None
        if weighted_vector is not None:
            # One retrieval pass; two embeddings are batched inside
            # _weighted_query_vector, not a second search.
            raw_candidates = self.indexer.search_vector(
                weighted_vector, router_input.session_id, router_input.segment_id,
                top_k=top_k_arg
            )
        else:
            raw_candidates = self.indexer.search(
                query, router_input.session_id, router_input.segment_id, top_k=top_k_arg
            )

        # Cross-segment fallback: when the current segment is too small (cold
        # start, RESUME-shred, drift-happy session) the per-segment KNN returns
        # almost the same events that already sit in protected_tail. Widen to
        # the whole session so retrieval can pull in older topics.
        min_candidates = int(self._cfg("router_min_candidates") or 0)
        if min_candidates > 0 and len(raw_candidates) < min_candidates:
            if weighted_vector is not None:
                raw_all = self.indexer.search_vector(
                    weighted_vector, router_input.session_id, "all", top_k=top_k_arg
                )
            else:
                raw_all = self.indexer.search(
                    query, router_input.session_id, "all", top_k=top_k_arg
                )
            if raw_all:
                seen = {r.get("event_id") for r in raw_candidates}
                added = [r for r in raw_all if r.get("event_id") not in seen]
                if added:
                    raw_candidates = list(raw_candidates) + added
                    logger.info(
                        f"Cross-segment fallback: +{len(added)} candidates "
                        f"(total {len(raw_candidates)}, min_required={min_candidates})"
                    )

        raw_candidates = self._relevance_gate(raw_candidates)

        if not raw_candidates:
            logger.info("No candidates found.")
            return RouterResult(
                intent=intent, signals=signals, query=query,
                candidates_retrieved=0, candidates_selected=[], mode=mode
            )

        # 4. Score and Rank
        dep_bonuses = self._build_dependency_bonuses(router_input)
        scored = self._score_candidates(
            raw_candidates, router_input, mode=mode, dep_bonuses=dep_bonuses
        )

        # 5. Optional reranker (second-stage). `query` is the reranker text:
        # the combined string in legacy mode, the user anchor in weighted and
        # anchor-only modes.
        if self._cfg("reranker_enabled") and scored:
            scored = self._rerank(query, scored)

        return RouterResult(
            intent=intent,
            signals=signals,
            query=query,
            candidates_retrieved=len(raw_candidates),
            candidates_selected=scored,
            mode=mode,
        )

    def _get_signals(self, inp: RouterInput) -> classifier.ClassifierSignals:
        """Extract classifier signals from input and state."""
        state = inp.execution_state
        msg = inp.message

        signals = classifier.ClassifierSignals()
        signals.explicit_switch = classifier.classify_explicit_switch(msg)
        signals.entity_contradiction = classifier.classify_entity_contradiction(
            msg, state.get("active_entities", [])
        )
        # Use segmenter drift score if available
        signals.embedding_drift = self._get_embedding_drift_score(inp)
        # Per spec, question_about_output checks entities from the LAST assistant
        # turn specifically — not the running aggregate. Pull them out of
        # recent_events on the fly (cheap regex extraction, no LLM).
        last_assistant_entities = self._extract_last_assistant_entities(inp.recent_events or [])
        signals.question_about_output = classifier.classify_question_about_output(
            msg, last_assistant_entities
        )
        return signals

    def _extract_last_assistant_entities(self, recent_events: List[Dict[str, Any]]) -> List[str]:
        """Find the most recent assistant_message in recent_events and pull
        deterministic entities out of its content. Returns [] if there is no
        such event yet (cold start)."""
        for ev in reversed(recent_events):
            if ev.get("type") != "assistant_message":
                continue
            content = ev.get("content") or ""
            if not content:
                continue
            return classifier.extract_entities(content)
        return []

    def _get_embedding_drift_score(self, inp: RouterInput) -> float:
        """Cosine drift between message and current segment centroid.
        Falls back to 0.0 on cold start or when segmenter is unavailable."""
        if self.segmenter is None:
            return 0.0
        try:
            return self.segmenter.calculate_embedding_drift(inp.message or "", inp.segment_id)
        except Exception as e:
            logger.warning(f"Drift score failed: {e}")
            return 0.0

    def _build_query(self, inp: RouterInput, intent: str) -> str:
        """Construct the retrieval query string."""
        state = inp.execution_state
        # Strip our own [RETRIEVED CONTEXT] block — without this, the message
        # we just retrieved gets fed back as the next query and the search
        # collapses into "find what's similar to my last retrieval".
        msg_clean = _RETRIEVED_PREFIX_RE.sub("", inp.message or "").strip()

        # Always include message if available — even for CONTINUATION.
        # The spec says "don't use message for query" but that assumes
        # goal/current_step are populated. In practice, without message
        # the query is often empty and retrieval never fires.
        query_parts = [
            state.get("goal", ""),
            state.get("current_step", ""),
        ]
        if intent != classifier.INTENT_CONTINUATION:
            query_parts.append(state.get("last_tool_output_summary", ""))
        # CLARIFICATION: pull entities from the last assistant turn into the
        # query. The user is asking about *that* output, so the retrieval
        # query needs to anchor on what was said, not just on the current
        # message ("why?", "how come?" alone give no signal).
        if intent == classifier.INTENT_CLARIFICATION:
            last_assistant_entities = self._extract_last_assistant_entities(
                inp.recent_events or []
            )
            if last_assistant_entities:
                query_parts.append(" ".join(last_assistant_entities[:10]))
        if msg_clean:
            query_parts.append(msg_clean)

        query = " ".join(filter(None, query_parts)).strip()
        if not query:
            # Fallback: pull last user message from recent_events so retrieval
            # still fires even when execution state is empty (fresh session,
            # post-/reset, etc.). Skip events whose content is our own
            # [RETRIEVED CONTEXT] envelope.
            for ev in reversed(inp.recent_events or []):
                if ev.get("role") != "user":
                    continue
                content = str(ev.get("content") or "")
                content = _RETRIEVED_PREFIX_RE.sub("", content).strip()
                if content:
                    query = content
                    logger.info("Using fallback query from recent user event.")
                    break
        if not query:
            logger.warning("Empty query built from state+message. Retrieval will be skipped.")
        return query

    def _anchor_user_messages(self) -> int:
        """`query_anchor_user_messages` as a non-negative int (0 / invalid → 0)."""
        try:
            value = self._cfg("query_anchor_user_messages")
            n = int(value) if value is not None and not isinstance(value, bool) else 0
        except (TypeError, ValueError):
            return 0
        return n if n > 0 else 0

    def _query_user_weight(self) -> float:
        """`query_user_weight` in (0, 1] or 0.0 (= legacy) for invalid values."""
        try:
            value = self._cfg("query_user_weight")
            if value is None or isinstance(value, bool):
                return 0.0
            weight = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(weight) or weight <= 0.0 or weight > 1.0:
            return 0.0
        return weight

    def _build_user_anchor(self, inp: RouterInput, n: int) -> str:
        """The last `n` user messages as one anchor text, chronological.

        Source: `inp.anchor_events` — the core's bounded session-scoped
        snapshot of the last user events (pure history: the core removes the
        current message's own event when its identity is known). Falls back
        to recent_events for callers without a snapshot.

        The current message enters whole (its [RETRIEVED CONTEXT] block
        stripped); previous messages are truncated to
        ANCHOR_PREVIOUS_MESSAGE_MAX_CHARS so a long old notification cannot
        drown the vector. An empty current message falls back to the most
        recent event of the source. Distinct historical events with
        identical text are NOT deduped here: only the core's identity-based
        exclusion (known event id, post-ingest stage) removes the current
        message's own event — an older event equal by text is a real prior
        utterance and stays.
        """
        if n <= 0:
            return ""
        source = inp.anchor_events if inp.anchor_events is not None else (inp.recent_events or [])
        msg_clean = _RETRIEVED_PREFIX_RE.sub("", inp.message or "").strip()
        fallback_latest = False
        if not msg_clean:
            # Fallback: the most recent event (chronological source;
            # reversed() walks newest-first). That event IS the current
            # message now -- the history walk must not append it a second time.
            for ev in reversed(source):
                if ev.get("role") != "user":
                    continue
                content = _RETRIEVED_PREFIX_RE.sub("", str(ev.get("content") or "")).strip()
                if content:
                    msg_clean = content
                    fallback_latest = True
                    break
        previous: List[str] = []
        take = (n - 1) if msg_clean else n
        skipped_fallback = False
        for ev in reversed(source):               # newest-first
            if len(previous) >= take:
                break
            if ev.get("role") != "user":
                continue
            content = _RETRIEVED_PREFIX_RE.sub("", str(ev.get("content") or "")).strip()
            if not content:
                continue
            if fallback_latest and not skipped_fallback:
                skipped_fallback = True           # the event entered as current
                continue
            previous.append(content[:ANCHOR_PREVIOUS_MESSAGE_MAX_CHARS])
        previous.reverse()                        # chronological order
        parts = previous + ([msg_clean] if msg_clean else [])
        return "\n".join(parts)

    def _build_state_text(self, inp: RouterInput) -> str:
        """State part of the weighted query: goal + current_step +
        last_tool_output_summary. CLARIFICATION entities stay out — in the
        weighted mode the anchor is the user's own words. Missing/None fields
        are skipped BEFORE any str() conversion: `str(None)` would put the
        literal "None" into the state vector."""
        state = inp.execution_state or {}
        parts = []
        for key in ("goal", "current_step", "last_tool_output_summary"):
            value = state.get(key)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                parts.append(text)
        return " ".join(parts)

    @staticmethod
    def _unit(vec) -> Optional[List[float]]:
        """Unit-length copy of `vec`; missing or zero-norm → None (absent)."""
        if not vec:
            return None
        norm = math.sqrt(sum(x * x for x in vec))
        if norm <= 0:
            return None
        return [x / norm for x in vec]

    def _embed_one(self, text: str) -> Optional[List[float]]:
        """Single-text embedding through the batch API (same provider,
        breaker and validation); empty text or failure → None."""
        if not text or not text.strip():
            return None
        try:
            embs = self.indexer.get_embeddings_batch(
                [text], read_timeout=getattr(self.indexer, "query_read_timeout",
                                             index.QUERY_READ_TIMEOUT))
        except Exception as e:
            logger.warning(f"Query embedding failed: {e}")
            return None
        return embs[0] if embs else None

    def _weighted_query_vector(self, user_text: str, state_text: str,
                               weight: float) -> Optional[List[float]]:
        """`weight * unit(embed(user)) + (1 - weight) * unit(embed(state))`,
        one batched embedding call (the retrieval/rerank pass count does not
        grow). A component that is missing or has zero norm counts as absent
        (the other component's vector is used); both absent → None and
        retrieval is skipped. The result is renormalized for consistency;
        cosine KNN does not depend on the scale.

        FIX-1 (w=1): the state must not influence the vector AT ALL — it is
        not sent to the provider, so a provider that rejects the second text
        cannot sink the valid user vector with it. The state fallback then
        applies only through the agreed empty-component rule (user text
        absent/zero-norm)."""
        if weight >= 1.0 and user_text and user_text.strip():
            u = self._unit(self._embed_one(user_text))
            if u is not None:
                return u
            # Empty-component rule: the user component is absent/zero-norm →
            # the state vector is used.
            return self._unit(self._embed_one(state_text))
        try:
            embs = self.indexer.get_embeddings_batch(
                [user_text, state_text],
                read_timeout=getattr(self.indexer, "query_read_timeout",
                                     index.QUERY_READ_TIMEOUT))
        except Exception as e:
            logger.warning(f"Weighted query embeddings failed: {e}")
            return None

        u = self._unit(embs[0] if len(embs) > 0 else None)
        s = self._unit(embs[1] if len(embs) > 1 else None)
        if u is None and s is None:
            return None
        if u is None:
            return s
        if s is None:
            return u
        vec = [weight * a + (1.0 - weight) * b for a, b in zip(u, s)]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm <= 0:
            return None
        return [x / norm for x in vec]

    def _score_candidates(self, candidates: List[Dict], inp: RouterInput,
                          mode: str = "general",
                          dep_bonuses: Optional[Dict[str, float]] = None) -> List[RetrievalCandidate]:
        """Apply scoring formula and rank."""
        weights = self._weights(mode)
        rows = []
        for c in candidates:
            event_id = c.get("event_id")
            try:
                conn = self.store._get_connection()
                row = conn.execute(
                    "SELECT content, type, timestamp FROM events WHERE id = ?",
                    (event_id,)
                ).fetchone()
                conn.close()
                if row:
                    rows.append((c, row))
            except Exception as e:
                logger.warning(f"Failed to fetch details for {event_id}: {e}")

        rank_recency = None
        if self._cfg("recency_mode") == "rank":
            rank_recency = rank_recency_scores(
                [(c.get("event_id"), row["timestamp"]) for c, row in rows],
                plateau=float(self._cfg("recency_rank_plateau")),
                mid=float(self._cfg("recency_rank_mid")),
                floor=float(self._cfg("recency_rank_floor")),
                shape=self._cfg("recency_rank_shape"),
            )

        scored_list = []
        for c, row in rows:
            event_id = c.get("event_id")
            if rank_recency is not None:
                recency = rank_recency.get(event_id, 0.0)
            else:
                recency = self._calculate_recency(row['timestamp'])
            rc = RetrievalCandidate(
                event_id=event_id,
                score=0.0,
                content=row['content'],
                type=row['type'],
                timestamp=row['timestamp'],
                embedding_model_id=c.get("embedding_model_id", ""),
                segment_id=c.get("segment_id", ""),
                dependency_bonus=self._calculate_dependency_score(event_id, inp, dep_bonuses),
                similarity=c.get("similarity", 0.0) or 0.0,
                recency=recency,
                type_weight=TYPE_WEIGHTS.get(row['type'], 0.5),
                weights=weights,
            )
            rc.score = self._combine(rc, rc.similarity)
            scored_list.append(rc)

        # Sort by score
        # Ties broken by event_id so equal scores never reorder between runs.
        scored_list.sort(key=lambda x: (-x.score, x.event_id))
        return scored_list

    def _weights(self, mode: str) -> Dict[str, float]:
        """Mode weights; `score_recency_weight` >= 0 moves weight between relevance and recency."""
        weights = dict(MODE_WEIGHTS.get(mode, MODE_WEIGHTS['general']))
        override = self._cfg("score_recency_weight")
        if override is not None and float(override) >= 0:
            pool = weights['similarity'] + weights['recency']
            weights['recency'] = min(float(override), pool)
            weights['similarity'] = pool - weights['recency']
        return weights

    def _combine(self, c: RetrievalCandidate, relevance: float) -> float:
        """Final score from relevance (embedding similarity or normalized rerank score)
        and the other components. `sum` is the historical weighted sum; `product`
        lets recency only scale relevance, so a fresh but off-topic event cannot
        outrank an old exact match."""
        w = c.weights
        if self._cfg("score_combine") == "product":
            rest = w['similarity'] + w['dependency'] + w['type']
            base = (w['similarity'] * relevance + w['dependency'] * c.dependency_bonus
                    + w['type'] * c.type_weight) / (rest or 1.0)
            a = float(self._cfg("score_product_base"))
            return base * (a + (1.0 - a) * c.recency)
        return (w['similarity'] * relevance + w['recency'] * c.recency
                + w['dependency'] * c.dependency_bonus + w['type'] * c.type_weight)

    def _relevance_gate(self, raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep only candidates close enough to the query, but never fewer than
        `relevance_min_pool` (best by similarity) — sparse histories still fill."""
        threshold = float(self._cfg("relevance_min_similarity") or 0)
        if threshold <= 0 or not raw:
            return raw
        floor_n = int(self._cfg("relevance_min_pool") or 0)
        by_sim = sorted(raw, key=lambda r: (-(r.get("similarity") or 0.0), str(r.get("event_id"))))
        kept = [r for i, r in enumerate(by_sim) if (r.get("similarity") or 0.0) >= threshold or i < floor_n]
        if len(kept) != len(raw):
            logger.info(f"Relevance gate: kept {len(kept)} of {len(raw)} (sim>={threshold}, min_pool={floor_n})")
        return kept

    def _get_retrieval_mode(self, inp: RouterInput) -> str:
        """Pick retrieval mode based on message + last_tool signals.

        Modes shape MODE_WEIGHTS — debugging biases toward recency,
        factual/reasoning biases toward similarity, general is balanced.
        """
        msg = (inp.message or "").lower()
        state = inp.execution_state or {}
        last_tool = (state.get("last_tool") or "").lower()

        debug_kw = (
            "error", "fail", "failed", "traceback", "exception", "stacktrace",
            "debug", "broken", "crash", "bug",
            "ошибк", "не работает", "падает", "сломал", "не запускается", "краш",
        )
        reasoning_kw = (
            "почему", "зачем", "как лучше", "что если", "стоит ли", "какой подход",
            "why", "how should", "what if", "should i", "best way", "tradeoff",
        )
        factual_kw = (
            "what is", "when ", "where ", "who ", "list ", "show me",
            "что такое", "когда", "где находится", "перечисли", "покажи",
        )

        debug_tools = {"read", "bash", "grep", "glob"}

        if any(k in msg for k in debug_kw) or last_tool in debug_tools and any(k in msg for k in ("?", "wrong", "не так")):
            return "debugging"
        if any(k in msg for k in reasoning_kw) or len(msg) > 500:
            return "reasoning"
        if any(k in msg for k in factual_kw):
            return "factual"
        return "general"

    def _calculate_recency(self, timestamp: str) -> float:
        """Calculate recency score using exponential decay."""
        try:
            import datetime
            event_time = datetime.datetime.fromisoformat(timestamp)
            # A pinned reference time (sawtooth rebuild snapshot) makes scores
            # reproducible; legacy assembly keeps using the wall clock.
            now = getattr(self, "reference_time", None) or datetime.datetime.now(datetime.timezone.utc)
            minutes_since = (now - event_time).total_seconds() / 60
            lambda_val = 0.01  # Decay rate
            return math.exp(-lambda_val * minutes_since)
        except Exception:
            return 0.0

    def _build_dependency_bonuses(self, inp: RouterInput) -> Dict[str, float]:
        """Walk the execution graph backwards from anchor events and assign a
        bonus per visited event_id: bonus = decay ** depth.

        Anchor events are the most recent tool_output and assistant_message
        in recent_events — the points the user is most likely "asking about".
        Returns {} when propagation is disabled (max_depth=0) or graph is empty.
        """
        max_depth = int(self._cfg("dependency_max_depth") or 0)
        if max_depth <= 0:
            return {}
        try:
            decay = float(self._cfg("dependency_decay"))
        except (TypeError, ValueError):
            decay = DEFAULT_CONFIG["dependency_decay"]
        if decay <= 0:
            return {}

        anchors = self._collect_dependency_anchors(inp.recent_events or [])
        if not anchors:
            return {}

        bonuses: Dict[str, float] = {}
        # BFS so the shortest-path depth wins when multiple anchors hit the
        # same event. Manual queue instead of recursion to avoid the per-call
        # `visited` recursion semantics in graph.get_neighbors.
        from collections import deque
        queue = deque((aid, 0) for aid in anchors)
        seen = set(anchors)
        # Anchors themselves get full bonus (depth 0).
        for aid in anchors:
            bonuses[aid] = 1.0

        while queue:
            cur_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            try:
                neighbors = self.graph.get_neighbors(cur_id, depth=1)
            except Exception as e:
                logger.warning(f"Dependency traversal failed at {cur_id}: {e}")
                continue
            next_depth = depth + 1
            score = decay ** next_depth
            for n in neighbors:
                nid = n.get("event_id")
                if not nid or nid in seen:
                    continue
                seen.add(nid)
                # First time we see this id is the shortest path — keep score.
                if nid not in bonuses or bonuses[nid] < score:
                    bonuses[nid] = score
                queue.append((nid, next_depth))

        return bonuses

    def _collect_dependency_anchors(self, recent_events: List[Dict[str, Any]]) -> List[str]:
        """Pick anchor event_ids for graph traversal: the most recent
        tool_output and the most recent assistant_message. Both are likely
        targets of the user's next question."""
        anchors: List[str] = []
        seen_types = set()
        for ev in reversed(recent_events):
            ev_type = ev.get("type")
            if ev_type not in ("tool_output", "assistant_message"):
                continue
            if ev_type in seen_types:
                continue
            ev_id = ev.get("event_id") or ev.get("id")
            if not ev_id:
                continue
            anchors.append(ev_id)
            seen_types.add(ev_type)
            if len(seen_types) == 2:
                break
        return anchors

    def _calculate_dependency_score(self, event_id: str, inp: RouterInput,
                                    dep_bonuses: Optional[Dict[str, float]] = None) -> float:
        """Lookup precomputed bonus for this event_id. 0.0 means the event is
        not on any causal path within max_depth from the current anchors."""
        if not dep_bonuses:
            return 0.0
        return float(dep_bonuses.get(event_id, 0.0))

    def _add_limit_param(self, payload: Dict[str, Any]) -> None:
        """Add `{<param>: reranker_top_k}` when a limit parameter name is configured.

        Default is "": nothing is sent (NVIDIA NIM rejects top_k).
        """
        param = self._cfg("reranker_request_limit_param")
        if not param:
            return
        try:
            limit = int(self._cfg("reranker_top_k") or 0)
        except (TypeError, ValueError):
            return
        if limit > 0:
            payload[param] = limit

    def _post_rerank(self, endpoint: str, model: str, query: str, documents: List[str],
                     headers: Dict[str, str], timeout: Tuple[float, Any],
                     deadline: Optional[float]
                     ) -> Tuple[List[Tuple[List[int], Any]], List[int], List[int], List[int], int, int]:
        """POST the reranker one request per character-limited part of documents.

        One part is a plain request in the calling thread (the old behaviour);
        several go out in parallel, at most ``mcp.max_parallel`` at a time and
        at most ``reranker_global_max_parallel`` machine-wide at a time
        (SPEC-WEFTCTX-03: a part waits for a global slot before its request
        and leaves it in ``finally``; a part without a slot by the deadline
        stays unresolved instead of raising). In ``reranker_dispatch_mode:
        batch`` the parts of every round go out in batches of
        ``reranker_global_max_parallel``, the next batch starting only after
        all parts of the previous one finished (SPEC-WEFTCTX-04); the default
        ``slot`` sends the whole wave as before. A
        part answered with an input rejection (a 422 from the safety filter) is
        not a failure: it is split in two halves and re-sent, round by round,
        until the rejected part is a single document — that document is
        rejected and remembered (written to the rejection memory), not
        ``unscored``: that word is reserved for the partial-200 case below.
        At most ``reranker_rejection_retries``
        requests are spent on that after the first round; zero means no
        splitting at all. Before every round the documents with an already
        known text are dropped from the parts, so a copy of a text found in an
        earlier round costs no request. A capacity error (408/409/500 or a
        transport timeout, SPEC-WEFTCTX-04 REQ-083-11) is the server's state,
        not the text's: the part splits and retries within the same budget,
        rejection memory is never touched, and a single-document part stays
        unresolved. A 200 answered with an incomplete score set is a too-large
        request, not an answer (SPEC-WEFTCTX-04 REQ-083-12): the documents
        without a score are never zeroed — they split and re-send within the
        same budget; a single-document part cannot split and stays unscored.
        Any other error fails the whole batch.

        Returns ``(parts, rejected, unresolved, unscored, extra, known)``.
        ``parts`` is ``(global document indexes, parsed json)`` per answered
        request, so result index ``i`` of a request means ``indexes[i]``;
        ``rejected``, ``unresolved`` and ``unscored`` are global document
        indexes in document order — ``unscored`` (REQ-083-12) are the
        documents the reranker was asked about but never scored: they need a
        re-run, not a zero, and never touch the rejection memory;
        ``extra`` counts the requests sent after the first round; ``known`` is
        how many of the rejected documents the memory already held.
        """
        connect, read = timeout[0], timeout[1]
        try:
            limit = int(self._cfg("reranker_max_request_chars") or 0)
        except (TypeError, ValueError):
            limit = 0
        try:
            retries = int(self._cfg("reranker_rejection_retries") or 0)
        except (TypeError, ValueError):
            retries = 0

        # SPEC-WEFTCTX-03: the machine-wide cap. The slot files live next to
        # the database, so every WeftCtx process on this machine shares them;
        # 0 — or no database — leaves the limit off (per-process
        # mcp.max_parallel stays the only cap then).
        slot_manager = self._rerank_slots()
        slot_stats = {"waited": 0.0, "exhausted": 0, "exhausted_waited": 0.0}
        slot_lock = threading.Lock()
        # SPEC-WEFTCTX-04: "batch" dispatch mode groups the parts of every
        # dispatch call into batches of N = reranker_global_max_parallel (the
        # manager limit, ≥ 1 when enabled); the next batch goes out only after
        # all parts of the current one finished. With the limit off (0, no
        # database, fail-open) or with the default "slot" mode batch_size stays
        # 0: the 0.8.2 wave remains, every part waits for any global slot in
        # one() before its request (A6).
        batch_size = 0
        if slot_manager.enabled and self._cfg("reranker_dispatch_mode") == "batch":
            batch_size = slot_manager.limit

        parts: List[Tuple[List[int], Any]] = []
        rejected: List[int] = []
        unresolved: List[int] = []
        unscored = set()   # REQ-083-12: sent, never scored — needs a re-run
        known = 0
        memory = self._rejection_memory()
        send: List[int] = []
        for index, document in enumerate(documents):
            if _rejection_known(endpoint, model, document, memory):
                rejected.append(index)
                known += 1
            else:
                send.append(index)
        sending = [documents[index] for index in send]
        pending = [[send[start + offset] for offset in range(end - start)]
                   for start, end in rerank_slices(sending, limit)]
        started = time.monotonic()
        extra = 0
        round_number = 0

        def one(indexes: List[int]) -> Tuple[List[int], Any, Optional[Exception]]:
            payload = {
                "model": model,
                "query": query,
                "documents": [documents[index] for index in indexes],
            }
            self._add_limit_param(payload)
            slot = None
            if slot_manager.enabled:
                # The slot wait is bounded like the HTTP read: the turn
                # deadline when there is one, otherwise the per-request
                # timeout (§4: no branch waits forever).
                slot_deadline = deadline
                if slot_deadline is None:
                    try:
                        slot_deadline = time.monotonic() + float(read)
                    except (TypeError, ValueError):
                        slot_deadline = None
                try:
                    slot = slot_manager.acquire(slot_deadline)
                except slots.SlotDeadlineExceeded as exc:
                    # No slot within the deadline: this part stays unscored
                    # and the rest plays out — no exception escapes (§4).
                    return indexes, None, exc
                if slot is not None:
                    with slot_lock:
                        slot_stats["waited"] += slot.waited
            try:
                response = requests.post(endpoint, json=payload, headers=headers,
                                         timeout=(connect, read))
                response.raise_for_status()
                data = response.json()
                # §22.1: parts from NVIDIA and OpenRouter come on two scales.
                _one_scale(data, getattr(response, "headers", None))
                return indexes, data, None
            except Exception as exc:
                return indexes, None, exc
            finally:
                # The slot is held for exactly one request — also on error,
                # 422 and timeout: a failed request cannot eat a slot (§5).
                slots.release(slot)

        def dispatch(batch: List[List[int]]) -> List[Tuple[List[int], Any, Optional[Exception]]]:
            if len(batch) == 1:
                return [one(batch[0])]
            # SPEC-WEFTCTX-04: batch_size > 0 — "batch" mode: chunks of N go
            # out one after another, each chunk waits for all of its parts (the
            # pool barrier) before the next one starts. batch_size == 0 — the
            # wave as before: the whole batch at once, slot-gated in one().
            chunks = ([batch[start:start + batch_size]
                       for start in range(0, len(batch), batch_size)]
                      if batch_size else [batch])
            results: List[Tuple[List[int], Any, Optional[Exception]]] = []
            for chunk in chunks:
                try:
                    parallel = int(self._cfg("mcp_max_parallel") or 0)
                except (TypeError, ValueError):
                    parallel = 0
                workers = min(len(chunk), max(1, parallel))
                with ThreadPoolExecutor(max_workers=workers,
                                        thread_name_prefix="weftctx-rerank") as pool:
                    futures = [pool.submit(one, indexes) for indexes in chunk]
                    results.extend(future.result() for future in futures)
            return results

        while pending:
            # §22.1: a text found rejected by an earlier round — and any copy
            # of it — leaves every pending part without its own request.
            resend: List[List[int]] = []
            for indexes in pending:
                keep: List[int] = []
                for index in indexes:
                    if _rejection_known(endpoint, model, documents[index], memory):
                        rejected.append(index)
                    else:
                        keep.append(index)
                if keep:
                    resend.append(keep)
            pending = resend
            if not pending:
                break
            now = time.monotonic()
            if deadline is not None:
                if now >= deadline:
                    break
                read = min(read, deadline - now)
            batch = pending
            waiting: List[List[int]] = []
            if round_number:
                allowed = max(0, retries - extra)
                if not allowed:
                    break
                # §22.1: dig deep, not wide. Splitting every rejected part a level
                # at a time spends the whole budget before any single text is
                # isolated (live pool, 2026-11-19: 32 requests, nothing found, the
                # same again every turn). The smallest pieces go first, a few at a
                # time, so each pass ends with remembered texts and the next pass
                # starts further on; the rest wait and stay unresolved if the
                # budget runs out.
                batch = sorted(pending, key=lambda indexes: (len(indexes), indexes[0]))
                take = min(allowed, REJECTION_SPLIT_FOCUS)
                batch, waiting = batch[:take], batch[take:]
            next_round: List[List[int]] = []
            for indexes, data, error in dispatch(batch):
                if error is None:
                    missing = _missing_positions(len(indexes), data)
                    if not missing:
                        parts.append((indexes, data))
                        unscored.difference_update(indexes)
                        continue
                    # SPEC-WEFTCTX-04 REQ-083-12: a 200 with an incomplete
                    # score set is a too-large request, not an answer — the
                    # documents without a score are never zeroed, they split
                    # and re-send within the same budget as a 422. The
                    # answered ones are kept; the missing ones stay marked
                    # unscored until a re-run scores them.
                    answered_indexes, answered_data = _answered_part(indexes, data, missing)
                    if answered_indexes:
                        parts.append((answered_indexes, answered_data))
                        unscored.difference_update(answered_indexes)
                    if len(indexes) == 1:
                        # One document cannot split (one half would be
                        # empty): it stays unscored, and rejection memory is
                        # never touched — like the capacity refusals.
                        unscored.add(indexes[0])
                        continue
                    retry = [indexes[position] for position in missing]
                    unscored.update(retry)
                    half = (len(retry) + 1) // 2
                    next_round.append(retry[:half])
                    if retry[half:]:
                        next_round.append(retry[half:])
                    continue
                if isinstance(error, slots.SlotDeadlineExceeded):
                    # §R: the machine was busy past the deadline — this part
                    # stays unscored, the rest plays out; degradation keeps
                    # the order (unresolved), no exception escapes (§4).
                    unresolved.extend(indexes)
                    with slot_lock:
                        slot_stats["exhausted"] += 1
                        slot_stats["exhausted_waited"] = max(
                            slot_stats["exhausted_waited"], error.waited)
                    continue
                if health.is_capacity_error(error):
                    # SPEC-WEFTCTX-04 REQ-083-11: 408/409/500 and a transport
                    # timeout are the server's state, not a property of the
                    # text — the part splits and retries within the same
                    # budget, and rejection memory is never touched. A
                    # single-document part cannot split (one half would be
                    # empty): it stays unresolved, like a slot deadline.
                    if len(indexes) == 1:
                        logger.warning("Reranker: capacity error (%s); "
                                       "single document left unresolved",
                                       _capacity_detail(error))
                        unresolved.extend(indexes)
                    else:
                        logger.warning("Reranker: capacity error (%s); "
                                       "part split and re-sent",
                                       _capacity_detail(error))
                        half = (len(indexes) + 1) // 2
                        next_round.append(indexes[:half])
                        next_round.append(indexes[half:])
                    continue
                if not health.is_input_rejection(error):
                    raise error
                if len(indexes) == 1:
                    _remember_rejection(endpoint, model, documents[indexes[0]], memory)
                    rejected.append(indexes[0])
                else:
                    half = (len(indexes) + 1) // 2
                    next_round.append(indexes[:half])
                    next_round.append(indexes[half:])
            if round_number:
                extra += len(batch)
            round_number += 1
            pending = next_round + waiting
        for indexes in pending:
            unresolved.extend(indexes)

        # REQ-083-12 invariant: every sent document ends in exactly one
        # category — a document already marked unscored stays there even if a
        # later retry of it hit a slot deadline or a capacity error on the way
        # to the end of the loop.
        unresolved = [index for index in unresolved if index not in unscored]
        if unscored:
            logger.warning("Reranker: %d of %d documents left without a score; "
                           "they need a re-run, not a zero",
                           len(unscored), len(documents))

        # SPEC-WEFTCTX-03 §4: one line per batch when the slots cost more than
        # a second in total, and one when the deadline ran out — degradation
        # is visible in the log, but never an exception.
        if slot_stats["waited"] > 1.0:
            logger.info("Reranker: waited %.1f s for a global slot (limit %d)",
                        slot_stats["waited"], slot_manager.limit)
        if slot_stats["exhausted"]:
            logger.warning("Reranker: global slot not acquired within %.1f s; "
                           "%d parts left unresolved",
                           slot_stats["exhausted_waited"], slot_stats["exhausted"])

        if round_number > 1 or len(parts) > 1:  # a plain single request logs nothing, as before
            logger.info("Reranker: %d documents in %d answered parts, %d characters, "
                        "%d extra requests, %.1f s",
                        len(documents), len(parts), sum(len(document) for document in documents),
                        extra, time.monotonic() - started)
        return parts, sorted(set(rejected)), sorted(set(unresolved)), sorted(unscored), extra, known

    def _log_rejections(self, event_ids: List[Any], rejected: List[int], unresolved: List[int],
                        extra: int, known: int, seconds: float) -> None:
        """§22: one line per reranking that lost documents to the input filter."""
        lost = sorted(set(rejected) | set(unresolved))
        shown = [str(event_ids[index]) for index in lost[:20]]
        if len(lost) > len(shown):
            shown.append("…")
        logger.info("Reranker: %d documents rejected (%d already known), %d unresolved, "
                    "%d extra requests, %.1f s: %s",
                    len(rejected), known, len(unresolved), extra, seconds, ", ".join(shown))

    def rerank_search(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rerank a tool-search evidence pool without mixing score scales.

        Unlike automatic prompt routing, memory tools previously bypassed the
        configured reranker. The real DEV benchmark preserved quality with40
        head2000 documents. Explicit unlimited requests keep the remaining
        fused candidates, without an unbounded HTTP rerank payload.
        """
        endpoint = self._cfg("reranker_endpoint")
        if not self._cfg("reranker_enabled") or not endpoint or not results:
            return results
        if not self._service_health().allow("reranker", endpoint):
            return results
        pool = results[:int(self._cfg("reranker_search_pool"))]
        started = time.monotonic()
        try:
            headers = {"Content-Type": "application/json"}
            api_key = self._cfg("reranker_api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            doc_chars = int(self._cfg("reranker_doc_chars"))
            documents = [str(row.get("content") or "")[:doc_chars] for row in pool]
            budget = float(self._cfg("reranker_turn_budget_seconds") or 0)
            parts, rejected, unresolved, unscored, extra, known = self._post_rerank(
                endpoint, self._cfg("reranker_model") or "rerank", query, documents, headers,
                (health.CONNECT_TIMEOUT, self._cfg("reranker_timeout_seconds")),
                started + budget if budget > 0 else None)
            seconds = time.monotonic() - started
            if rejected or unresolved:
                self._log_rejections([row.get("event_id") for row in pool],
                                     rejected, unresolved, extra, known, seconds)
            if parts:
                self._service_health().success("reranker", endpoint)
            else:
                # Nothing was scored — every document was rejected or left
                # unresolved. That is an answer about the input, not an outage:
                # keep the fused order and touch no breaker.
                return results
            if unresolved:
                # §22.1: this pass could not work out every document, so its
                # scores cannot rank the pool fairly — keep the fused order, as
                # without a reranker; only the proven rejections sink to the end.
                # The unscored documents of REQ-083-12 sink with them: a
                # document without a score never keeps its place.
                sunk = sorted(set(rejected) | set(unscored))
                dropped = set(sunk)
                return ([row for index, row in enumerate(pool) if index not in dropped]
                        + [pool[index] for index in sunk] + results[len(pool):])
            scores = {}
            for indexes, data in parts:
                length = len(indexes)
                if isinstance(data.get("results"), list):
                    for item in data["results"]:
                        idx = item.get("index")
                        value = item.get("relevance_score", item.get("score"))
                        if (isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < length
                                or indexes[idx] in scores or not isinstance(value, (int, float))
                                or not math.isfinite(value)):
                            raise ValueError("invalid reranker results")
                        scores[indexes[idx]] = float(value)
                elif isinstance(data.get("scores"), list):
                    for idx, value in enumerate(data["scores"]):
                        if idx >= length:
                            continue
                        if (indexes[idx] in scores or not isinstance(value, (int, float))
                                or not math.isfinite(value)):
                            raise ValueError("invalid reranker score")
                        scores[indexes[idx]] = float(value)
                else:
                    raise ValueError("unrecognized reranker shape")
            # Every document that reached a request must have exactly one score;
            # rejected, unresolved and unscored (REQ-083-12) ones have none and
            # rank below the rest — a partial-200 exhaustion never reaches this
            # guard as "incomplete".
            if (set(scores) != set(range(len(pool))) - set(rejected)
                    - set(unresolved) - set(unscored)):
                raise ValueError("incomplete reranker scores")
            order = sorted(scores, key=lambda idx: (-scores[idx], idx))
            ranked = [dict(pool[idx], rerank_score=scores[idx]) for idx in order]
            ranked += [dict(pool[idx]) for idx in range(len(pool)) if idx not in scores]
            return ranked + results[len(pool):]
        except Exception as exc:
            logger.warning("Memory-search reranker failed; retaining fused order: %s", exc)
            self._service_health().failure("reranker", endpoint, exc)
            return results

    def begin_turn(self) -> None:
        """Start of one host request: the reranker time budget is per request, because one
        request may run several retrieval passes (rebuild, turn recall, fallbacks)."""
        self._rerank_spent = 0.0

    def _tail_below_head(self, head: List[RetrievalCandidate],
                         tail: List[RetrievalCandidate]) -> List[RetrievalCandidate]:
        """Keep the tail strictly below the head: later stages re-sort by score."""
        if not tail:
            return head
        if head:
            floor_score = min(c.score for c in head)
            top_rest = max(c.score for c in tail)
            if top_rest >= floor_score:
                scale = (floor_score * 0.999 / top_rest) if top_rest > 0 and floor_score > 0 else 0.0
                for c in tail:
                    c.score = c.score * scale if scale else floor_score - 1.0 - (top_rest - c.score)
        tail.sort(key=lambda x: (-x.score, x.event_id))
        return head + tail

    def _rerank(self, query: str, candidates: List[RetrievalCandidate]) -> List[RetrievalCandidate]:
        """Optional second-stage reranker.

        Calls a Jina/BGE/Cohere-compatible rerank endpoint and resorts candidates
        by the returned scores. On any failure we keep the original ordering —
        rerank is a quality boost, not a correctness requirement.
        """
        endpoint = self._cfg("reranker_endpoint")
        if not endpoint or not candidates:
            return candidates
        timeout = float(self._cfg("reranker_timeout_seconds"))
        budget = float(self._cfg("reranker_turn_budget_seconds") or 0)
        spent = getattr(self, "_rerank_spent", 0.0)
        if budget > 0:
            if spent >= budget:
                logger.warning(f"Reranker skipped: {spent:.0f}s of the {budget:.0f}s per-request budget already spent")
                return candidates
            timeout = min(timeout, budget - spent)
        if not self._service_health().allow("reranker", endpoint):
            return candidates
        max_docs = int(self._cfg("reranker_max_docs") or 0)
        rest = []
        if max_docs > 0 and len(candidates) > max_docs:
            candidates, rest = list(candidates[:max_docs]), list(candidates[max_docs:])
        try:
            doc_chars = int(self._cfg("reranker_doc_chars"))
            documents = [c.content[:doc_chars] for c in candidates]
            headers = {"Content-Type": "application/json"}
            api_key = self._cfg("reranker_api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            started = time.monotonic()
            deadline = started + (budget - spent) if budget > 0 else None
            try:
                parts, rejected, unresolved, unscored, extra, known = self._post_rerank(
                    endpoint, self._cfg("reranker_model") or "rerank", query, documents,
                    headers, (health.CONNECT_TIMEOUT, timeout), deadline)
            finally:
                # §21: the budget grows by the wall time of the whole batch, not
                # by the sum of the parallel slices.
                seconds = time.monotonic() - started
                self._rerank_spent = spent + seconds
            if rejected or unresolved:
                self._log_rejections([c.event_id for c in candidates],
                                     rejected, unresolved, extra, known, seconds)
            if not parts:
                # Every document was rejected or left unresolved: an answer
                # about the input, not an outage — keep the order, touch no
                # breaker.
                return candidates + rest
            self._service_health().success("reranker", endpoint)
            if unresolved:
                # §22.1: this pass could not work out every document, so its
                # scores would rank the rest unfairly — keep this pass's order
                # and scores, with only the proven rejections strictly below
                # the head. The unscored documents of REQ-083-12 sink with
                # them: a document without a score never keeps its place.
                # Like the no-reranker path, no top_k cap applies.
                sunk = sorted(set(rejected) | set(unscored))
                dropped = set(sunk)
                head = [c for index, c in enumerate(candidates) if index not in dropped]
                return self._tail_below_head(
                    head, [candidates[index] for index in sunk] + rest)
            # Accept multiple response shapes:
            #   {results: [{index, relevance_score}, ...]}      (Cohere/BGE)
            #   {scores: [...]} aligned with documents          (Jina-style)
            # Indexes are request-local; scores merge over the whole pool first.
            new_scores: List[Optional[float]] = [None] * len(candidates)
            for indexes, data in parts:
                length = len(indexes)
                if isinstance(data.get("results"), list):
                    for item in data["results"]:
                        idx = item.get("index")
                        score = item.get("relevance_score", item.get("score"))
                        if isinstance(idx, int) and 0 <= idx < length and score is not None:
                            new_scores[indexes[idx]] = float(score)
                elif isinstance(data.get("scores"), list):
                    for idx, score in enumerate(data["scores"]):
                        if idx < length:
                            new_scores[indexes[idx]] = float(score)
                else:
                    logger.warning(f"Reranker returned unrecognized shape: {list(data)[:5]}")
                    return candidates + rest

            # Documents the reranker has no score for go to the tail before the
            # normalisation: the rest logic below keeps them strictly below
            # every reranked one, in both replaces_score modes. The unscored
            # documents of a partial-200 exhaustion (SPEC-WEFTCTX-04
            # REQ-083-12) leave candidates the same way, but they join the
            # tail only after the zeroing below and keep their original score:
            # a document the reranker never answered is flagged for a re-run,
            # never silently zeroed.
            unscored_set = set(unscored)
            left_out = set(rejected) | set(unresolved) | unscored_set
            unscored_docs = [candidates[index] for index in sorted(unscored)]
            if left_out:
                kept = [index for index in range(len(candidates)) if index not in left_out]
                rest = [candidates[index] for index in sorted(set(rejected) | set(unresolved))] + rest
                candidates = [candidates[index] for index in kept]
                new_scores = [new_scores[index] for index in kept]

            if self._cfg("reranker_replaces_score"):
                for c, ns in zip(candidates, new_scores):
                    if ns is not None:
                        c.score = ns
            else:
                # Rerank score replaces only the relevance part; recency, type and
                # dependency stay. Normalized to 0..1 over this batch; events the
                # reranker did not see rank below every reranked one.
                valid = [ns for ns in new_scores if ns is not None]
                lo, hi = (min(valid), max(valid)) if valid else (0.0, 0.0)
                for c, ns in zip(candidates, new_scores):
                    rel = (ns - lo) / (hi - lo) if ns is not None and hi > lo else (1.0 if ns is not None else 0.0)
                    c.score = self._combine(c, rel) if c.weights else rel
                for c in rest:
                    c.score = self._combine(c, 0.0) if c.weights else 0.0
            # REQ-083-12: the unscored documents join the tail after the
            # zeroing above — in both replaces_score modes they keep their
            # original score; no zero is assigned to a document the reranker
            # was asked about and never answered.
            rest = unscored_docs + rest
            candidates.sort(key=lambda x: (-x.score, x.event_id))
            candidates = self._tail_below_head(candidates, rest)

            cap = self._cfg("reranker_top_k")
            try:
                cap_int = int(cap) if cap else 0
            except (TypeError, ValueError):
                cap_int = 0
            if cap_int > 0:
                candidates = candidates[:cap_int]
            logger.info(f"Reranker applied: {len(candidates)} candidates resorted")
            return candidates
        except Exception as e:
            logger.warning(f"Reranker failed: {e}. Keeping original order.")
            self._service_health().failure("reranker", endpoint, e)
            return candidates + rest
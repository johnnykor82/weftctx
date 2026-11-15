import json
import logging
import math
import re
import requests
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from . import classifier
from . import index
from . import store
from . import graph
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
        raw_candidates = self.indexer.search(
            query, router_input.session_id, router_input.segment_id, top_k=top_k_arg
        )

        # Cross-segment fallback: when the current segment is too small (cold
        # start, RESUME-shred, drift-happy session) the per-segment KNN returns
        # almost the same events that already sit in protected_tail. Widen to
        # the whole session so retrieval can pull in older topics.
        min_candidates = int(self._cfg("router_min_candidates") or 0)
        if min_candidates > 0 and len(raw_candidates) < min_candidates:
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

        # 5. Optional reranker (second-stage)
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
        pool = results[:int(self._cfg("reranker_search_pool"))]
        try:
            headers = {"Content-Type": "application/json"}
            api_key = self._cfg("reranker_api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            doc_chars = int(self._cfg("reranker_doc_chars"))
            payload = {
                "model": self._cfg("reranker_model") or "rerank", "query": query,
                "documents": [str(row.get("content") or "")[:doc_chars] for row in pool],
            }
            self._add_limit_param(payload)
            response = requests.post(endpoint, json=payload, headers=headers,
                                     timeout=self._cfg("reranker_timeout_seconds"))
            response.raise_for_status()
            data = response.json()
            scores = {}
            if isinstance(data.get("results"), list):
                for item in data["results"]:
                    idx = item.get("index")
                    value = item.get("relevance_score", item.get("score"))
                    if (isinstance(idx, bool) or not isinstance(idx, int) or idx not in range(len(pool))
                            or idx in scores or not isinstance(value, (int, float)) or not math.isfinite(value)):
                        raise ValueError("invalid reranker results")
                    scores[idx] = float(value)
            elif isinstance(data.get("scores"), list):
                for idx, value in enumerate(data["scores"]):
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError("invalid reranker score")
                    scores[idx] = float(value)
            if set(scores) != set(range(len(pool))):
                raise ValueError("incomplete reranker scores")
            order = sorted(range(len(pool)), key=lambda idx: (-scores[idx], idx))
            ranked = [dict(pool[idx], rerank_score=scores[idx]) for idx in order]
            return ranked + results[len(pool):]
        except Exception as exc:
            logger.warning("Memory-search reranker failed; retaining fused order: %s", exc)
            return results

    def begin_turn(self) -> None:
        """Start of one host request: the reranker time budget is per request, because one
        request may run several retrieval passes (rebuild, turn recall, fallbacks)."""
        self._rerank_spent = 0.0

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
        max_docs = int(self._cfg("reranker_max_docs") or 0)
        rest = []
        if max_docs > 0 and len(candidates) > max_docs:
            candidates, rest = list(candidates[:max_docs]), list(candidates[max_docs:])
        try:
            doc_chars = int(self._cfg("reranker_doc_chars"))
            documents = [c.content[:doc_chars] for c in candidates]
            payload = {
                "model": self._cfg("reranker_model") or "rerank",
                "query": query,
                "documents": documents,
            }
            self._add_limit_param(payload)
            headers = {"Content-Type": "application/json"}
            api_key = self._cfg("reranker_api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            import time as _time
            started = _time.monotonic()
            try:
                r = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
            finally:
                self._rerank_spent = spent + (_time.monotonic() - started)
            r.raise_for_status()
            data = r.json()
            # Accept multiple response shapes:
            #   {results: [{index, relevance_score}, ...]}      (Cohere/BGE)
            #   {scores: [...]} aligned with documents          (Jina-style)
            new_scores = [None] * len(candidates)
            if isinstance(data.get("results"), list):
                for item in data["results"]:
                    idx = item.get("index")
                    score = item.get("relevance_score", item.get("score"))
                    if isinstance(idx, int) and 0 <= idx < len(new_scores) and score is not None:
                        new_scores[idx] = float(score)
            elif isinstance(data.get("scores"), list):
                for idx, score in enumerate(data["scores"]):
                    if idx < len(new_scores):
                        new_scores[idx] = float(score)
            else:
                logger.warning(f"Reranker returned unrecognized shape: {list(data)[:5]}")
                return candidates + rest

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
            candidates.sort(key=lambda x: (-x.score, x.event_id))
            if rest:
                # keep the unseen tail strictly below the reranked head: later
                # stages re-sort by score
                floor_score = min(c.score for c in candidates)
                top_rest = max(c.score for c in rest)
                if top_rest >= floor_score:
                    scale = (floor_score * 0.999 / top_rest) if top_rest > 0 and floor_score > 0 else 0.0
                    for c in rest:
                        c.score = c.score * scale if scale else floor_score - 1.0 - (top_rest - c.score)
                rest.sort(key=lambda x: (-x.score, x.event_id))
                candidates = candidates + rest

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
            return candidates + rest
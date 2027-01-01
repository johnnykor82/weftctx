import copy
import dataclasses
import datetime
import json
import logging
import os
import threading
import time
import uuid
from functools import wraps
from collections import deque
from typing import Dict, List, Any, NamedTuple, Optional, Tuple

from . import parser
from . import index
from . import router
from . import prompt_builder
from . import observability
from . import composition
from . import sawtooth
from . import admission
from . import strings
from . import prepare_attach
from . import config as config_module
from . import store
from . import tools
from . import segmenter
from . import graph
from . import compressor
from . import enrichment
from . import health
from . import backfill
from . import plan as plan_module

from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor

logger = logging.getLogger(__name__)

PLUGIN_DIR = config_module.PLUGIN_DIR
DEFAULT_DB_PATH = os.path.join(PLUGIN_DIR, "db", "plugin.db")

# C10 producer constants. The admission gate identity is the engine's OWN
# authoritative runtime identity (agent + native-hook runtime + session) --
# never derived from message text, profile, or env (REQ-05-50).
_C10_HOST_SCOPE = "native"
# Host turn statuses understood by the durable-success mapping (REQ-05-21/53);
# anything else is UNKNOWN -> no job.
_C10_TURN_STATUSES = frozenset({"completed", "failed", "interrupted", "cancelled"})


class _PublishStateError(Exception):
    """FIX-1 blocker 1: tagged failure of the short-lock publish-state capture
    (`_capture_publish_state`) -- `reason` separates the DB64 fail-closed read
    error from a snapshot error instead of one merged label."""
    def __init__(self, reason: str, cause: BaseException):
        super().__init__(str(cause))
        self.reason = reason
        self.cause = cause


class _SpeculativeBuild(NamedTuple):
    """WEFTCTX-07: ONE in-memory speculative build slot (built at admission,
    published post-COMMITTED). WEFTCTX-08 + BUGFIX fix2/fix3: the build is the
    heavy half of the inline recall operation -- retrieval + ranking ONLY
    (`query` is the CURRENT user message); `pool` is the ranked candidate
    METADATA retained until publish -- `((event_id, score, type, size), ...)`,
    NO content held in memory (owner decision 2026-12-29); the ONE
    selection/budget fill runs at publish from store reads
    (`_publish_prepared` -> sawtooth `_recall_finalize`). The slot dies with
    the publish -- the metadata never reaches the packet nor the N+1 render.
    `generation` is the admission generation the build was launched under -- a
    bump (new admission, session reset/end) invalidates the result and it is
    never published. `scope` (FIX-1 blocker 3) is the authorized read scope
    captured WITH the retrieval (the capturing session): the publish lazy-reads
    are authorized only for rows of that scope; None = unknown authority (the
    publish fails closed)."""
    ordinal: int
    query: str
    generation: int
    pool: Tuple[Any, ...] = ()
    scope: Optional[frozenset] = None

# One LIMITED-mode warning per process: a host creates several cores (plugin,
# worker, one per MCP server) and the message is about the installation, not
# about a core.
LIMITED_MODE_WARNED = False

# Per-session write locks (spec: Component 3 — per-session mutex).
# `_session_locks_dict_lock` (A2) protects insertions into the dict so that
# two threads acquiring locks for the same fresh session_id at the same time
# can't race on `if session_id not in _session_locks` and end up with two
# distinct Lock objects (defeating the mutex).
_session_locks: Dict[str, threading.Lock] = {}
_session_locks_dict_lock = threading.Lock()


def _get_session_lock(session_id: str) -> threading.Lock:
    with _session_locks_dict_lock:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[session_id] = lock
        return lock


def _serialize_engine(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lifecycle_lock:
            return method(self, *args, **kwargs)
    return wrapped


def _warn_limited_mode(config) -> None:
    """One warning per process when a service the engine is designed to use is absent."""
    global LIMITED_MODE_WARNED
    if LIMITED_MODE_WARNED:
        return
    capabilities = list(config_module.cfg_value(config, "adapter_capabilities") or [])
    missing = health.missing_services(config, memory_only=capabilities == ["memory"])
    if not missing:
        return
    LIMITED_MODE_WARNED = True
    logger.warning(
        "WeftCtx runs in LIMITED mode — not configured: %s. The engine is designed "
        "to run with all three services.", health.describe_missing(missing),
    )


# Private key the worker puts on every transcript message: the time of the
# host event behind it. It is not message content and must never reach a
# prompt or a stored event.
MESSAGE_TS_KEY = "_weftctx_ts"


def _iso_timestamp(value: Any) -> Optional[str]:
    """The value back when it parses as ISO 8601, else None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        datetime.datetime.fromisoformat(value)
    except ValueError:
        return None
    return value


def _split_message_timestamps(messages: List[Dict[str, Any]]):
    """Drop MESSAGE_TS_KEY from messages and return it per message position.

    The positions index into ``messages`` as given, which is what ingestion
    uses (``msg_idx``) before it slices the batch. Without the key the very
    same list comes back, so hosts that do not stamp messages are untouched.
    """
    stamps: Dict[int, str] = {}
    cleaned: Optional[List[Dict[str, Any]]] = None
    for index, message in enumerate(messages or []):
        if not isinstance(message, dict) or MESSAGE_TS_KEY not in message:
            continue
        if cleaned is None:
            cleaned = list(messages)
        cleaned[index] = {key: value for key, value in message.items() if key != MESSAGE_TS_KEY}
        stamp = _iso_timestamp(message.get(MESSAGE_TS_KEY))
        if stamp:
            stamps[index] = stamp
    return (messages if cleaned is None else cleaned), stamps


class WeftCore:
    """Host-agnostic WeftCtx engine: ingest, memory, retrieval, context assembly.

    Hosts connect through an adapter (see adapters/). The adapter overrides the
    host hooks below (`_host_session_id`, `_host_agent_session_id`,
    `_native_request_hook_name`, `_native_hooks_available`) and translates host
    events into the public API: select_context, on_turn_complete,
    update_from_response, on_session_start/end/reset, get_tool_schemas,
    handle_tool_call, update_model, get_status.
    """

    # Defaults hosts read as plain attributes (mirrors Hermes ContextEngine).
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_total_tokens: int = 0
    threshold_tokens: int = 0
    context_length: int = 0
    compression_count: int = 0
    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6

    def __init__(self, db_path: str = DEFAULT_DB_PATH, config: config_module.PluginConfig = None,
                 agent: str = "hermes",
                 prepared_schema: Optional["store.PreparedSchema"] = None):
        super().__init__()
        self._lifecycle_lock = threading.RLock()
        self.agent = agent
        self._session_meta = None
        self._replay_pending = False
        self._resume_replay_pending = False
        self._event_id_nonce = None
        self.session_id = None
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        if config is None:
            config = config_module.PluginConfig()
        self.config = config

        # Initialize components. `prepared_schema` is the SPEC-WEFTCTX-14
        # verified storage configuration: None = first engine of the process
        # (schema prepared here, startup maintenance runs); a PreparedSchema
        # = agent clone (no DDL, no COUNT(*), no vec-schema access, no SQLite
        # wait under the lifecycle lock -- REQ-14-01).
        self.store = store.ContextStore(db_path, embedding_dim=self.config.get("embedding_dim"),
                                        prepared_schema=prepared_schema)
        self.indexer = index.EmbeddingIndex(db_path, config=self.config,
                                            prepared_schema=self.store.prepared_schema)
        self._pending_tool_calls = {}
        self._legacy_tool_calls = []
        self._last_tool_outputs = []
        self._graph_session_id = None
        self.current_segment_id = "seg_unbound"
        self.segmenter = segmenter.SessionSegmenter(self.store, self.indexer, self.current_segment_id, config=self.config)
        self.context_router = router.ContextRouter(self.store, self.indexer, config=self.config, segmenter=self.segmenter)
        self.prompt_builder = self._make_prompt_builder(self.config.get("active_window_tokens"))
        self.observability = observability.Observability(
            max_mb=self.config.get("trace_log_max_mb"),
            rotations=self.config.get("trace_log_max_rotations"),
        )
        self.graph = graph.ExecutionGraph(db_path)
        self.tools = tools.ContextTools(self.store, self.indexer, self.context_router, self.graph, engine=self)

        self._processed_msg_count = 0
        self._native_request_cache = None
        self._active_turn_key = None
        self._active_turn_start_index = None
        self._active_turn_event_ids = set()
        self._last_native_turn_uid = None
        # C10 producer state. `_trusted_turn_context` / `_prepared_packet` are
        # read by sawtooth._prefetch_consult; they are set ONLY from trusted host
        # admission metadata at the admission boundary (_capture_trusted_turn) and
        # ONLY from a real prepare() result (_run_prepare_job). Absent/unknown ->
        # None (legacy inline; the consult reports packet_absent_tail_only).
        self._trusted_turn_context: Optional[prepare_attach.TurnContext] = None
        self._prepared_packet: Optional[prepare_attach.PreparedPacket] = None
        # (TurnContext, query) of the last ADMITTED trusted turn, consumed once by
        # its on_turn_complete outcome (committed -> prepare-job). No cross-turn flag.
        self._trusted_turn: Optional[Tuple[prepare_attach.TurnContext, str]] = None
        # FIX-2: stored id of the CURRENT turn's user-message event, pinned
        # during ingest and carried (by value, immutable) into the post-commit
        # prepare-job -- on_turn_complete clears the active-turn tracking
        # BEFORE the outcome, so the job's gather can no longer resolve the
        # identity itself. Same per-turn lifecycle as `_trusted_turn`: set
        # during ingest, consumed by the turn's outcome, cleared with the
        # trusted state. Never a text match, never another turn's event.
        self._trusted_turn_anchor_event_id: Optional[str] = None
        # SPEC-WEFTCTX-14 (REQ-14-09): turn outcomes a DB failure could not
        # record -- (TurnContext, query, anchor_event_id, TurnOutcome) kept
        # for an idempotent retry keyed by the turn's admission ordinal. The
        # terminal CAS on admission_records makes a repeat safe: the same
        # outcome is accepted once, a conflicting outcome is refused, the
        # committed head never advances twice.
        self._pending_turn_outcomes: List[Tuple[prepare_attach.TurnContext, str,
                                                Optional[str], Any]] = []
        self._prepare_job_ordinal: Optional[int] = None
        # Minimal scheme (owner decision 2026-12-26): the prepare-job runs on a
        # dedicated background executor so on_turn_complete NEVER holds the
        # lifecycle lock during retrieval (WeftCtx must not delay the core/LLM:
        # the next select_context must not queue behind the job).
        self._prepare_executor = _ThreadPoolExecutor(max_workers=1,
                                                    thread_name_prefix="weft-prepare")
        self._prepare_future: Optional[Any] = None
        # Monotonic generation: bumped on EVERY trusted admission and on session
        # reset/end. An in-flight prepare-job whose generation no longer matches
        # is discarded -- its result is never published and never mark_prepared
        # (a new admission invalidates the unfinished build; the old head stays
        # uncovered for the new build).
        self._prepare_generation = 0
        # WEFTCTX-07: speculative prepare slot. WEFTCTX-08: the heavy half IS
        # the inline recall operation (query = the current user message, full
        # retrieval -> recall budget -> tool cap -> render) -- built at
        # admission (PREFETCH only), on the same single-slot executor, while
        # the LLM generates the answer; the result is an in-memory per-ordinal
        # cache ONLY -- the durable publish (re-snapshot + prepare +
        # mark_prepared) stays post-COMMITTED. `_speculative_ordinal` makes the
        # launch idempotent per ordinal.
        self._speculative_build: Optional[_SpeculativeBuild] = None
        self._speculative_ordinal: Optional[int] = None
        # A5: cached session_id from on_session_start, used by compress() if
        # hermes_logging._session_context is unavailable.
        self._pending_session_id: Optional[str] = None
        # G: prompt-overhead bookkeeping for the pass-through guard.
        # `_observed_prompt_overhead` is the gap we've measured between
        # `content_tokens` (what the plugin's pass-through check sees) and
        # `prompt_tokens` (what Hermes actually sent to the LLM). Starts
        # at a configured estimate (system prompt + tool schemas + reasoning
        # wrappers — empirically ~16k in real Hermes installs); updated on
        # every update_from_response with the real observed delta.
        # `_last_content_estimate` is the content estimate from the most
        # recent compress() pass — used to compute the real overhead when
        # update_from_response lands.
        self._observed_prompt_overhead: int = int(
            self.config.get("pass_through_overhead_initial") or 0
        )
        self._last_content_estimate: int = 0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        # Ф0 observability: mode of the last select_context call ("pass" /
        # "assembled") and the provider cache usage of the last API call.
        self._last_call_mode: Optional[str] = None
        self._last_cache_metrics: Optional[Dict[str, Any]] = None
        # H: resume context-fill flag. Set on RESUME paths in on_session_start
        # and in compress() drift detection. While True, the pass-through
        # guard refuses to short-circuit — the first turn after a process
        # restart must always exercise the assembly path so the prompt
        # builder pulls retrieved context from the DB. Cleared once we've
        # gone through assembly at least once.
        self._resume_context_fill_pending: bool = False
        # B5: cross-session bootstrap probe results. Populated once per
        # session at the first ingested user_message (if enabled) and
        # rendered into the prompt as a [CROSS-SESSION CANDIDATES] block.
        # Cleared on session reset / fresh bind.
        self._cross_session_candidates: List[Dict[str, Any]] = []
        self._bootstrap_probe_done: bool = False
        self._current_state = {
            "schema_version": 1,
            "session_id": None,
            "segment_id": None,
            "goal": "",
            # REQ-11-11: source of the goal — "explicit" (owner plan/goal via
            # set_plan) or "derived" (heuristic from user messages /
            # enrichment). None when no goal is set. Explicit survives a topic
            # change; derived is reset there (REQ-11-12). Underscore-prefixed:
            # internal bookkeeping, filtered from rendered [EXECUTION STATE].
            "_goal_source": None,
            "current_step": "",
            "open_loops": [],
            "last_tool": None,
            "last_tool_output_summary": None,
            "decision_stack": [],
            "active_entities": [],
            "turn_count": 0,
            "enrichment": {"decision_summary": None, "intent_label": None, "topic_tags": []}
        }
        # Context window budget (recalculated on update_model)
        self._budget_tokens = self._calculate_budget()
        # Hermes LLM params, populated by update_model() — used as enricher fallback.
        self._hermes_llm: Dict[str, str] = {}
        self.sawtooth = sawtooth.SawtoothAssembler(self)
        self.enricher = enrichment.LLMEnricher(self.config, hermes_llm=self._hermes_llm,
                                               host_llm_resolver=self._host_llm_call,
                                               health=health.for_db(db_path))
        # Memory-tool consecutive-call counter — drives [CHECKPOINT] injection.
        # Reset to 0 by any "useful" tool call (Edit/Write/Bash with side effects)
        # or by an assistant text response longer than ~200 tokens.
        self._consecutive_memory_calls = 0
        self._pending_checkpoint: Optional[str] = None
        self._last_enrichment_turn = -1
        # Tool calls ingested since the last enrichment submission: the second
        # trigger of the memory-only hosts, which see work only as tool calls.
        self._tool_calls_since_enrichment = 0
        # Background embedding executor — moves Jina batch HTTP off the
        # synchronous compress() hot path. Single worker so we don't hammer
        # the local embedding server with parallel batches.
        self._embed_executor = _ThreadPoolExecutor(max_workers=1, thread_name_prefix="mneme-embed")
        # Background enrichment executor — LLM call (~seconds) used to run
        # inline inside the compress() lock. That blocked the preflight phase
        # and a user message arriving during it would abort the turn instead
        # of being appended after compaction. We now submit and merge the
        # result on a later compress() call.
        self._enrichment_executor = _ThreadPoolExecutor(max_workers=1, thread_name_prefix="mneme-enrich")
        self._enrichment_future: Optional[Any] = None
        self._enrichment_pending_turn: int = -1
        self._enrichment_pending_session_id: Optional[str] = None
        # REQ-11-14: segment the pending enrichment was submitted for — a
        # result from an older segment is dropped instead of merged.
        self._enrichment_pending_segment_id: Optional[str] = None
        logger.info(f"{type(self).__name__} initialized. DB: {db_path}")

        # Startup maintenance runs on the FIRST engine of the process only.
        # An agent clone (prepared_schema given) must not wait on SQLite --
        # the construction runs under the source engine's lifecycle lock
        # (SPEC-WEFTCTX-14 REQ-14-01).
        if prepared_schema is None:
            # One-shot phantom-session cleanup (A0): drop legacy `sessions` rows
            # that have no events, no parent, and were last touched >24h ago.
            # Catches phantoms left over by older plugin versions that did eager
            # create_session() on FRESH/drift paths. Safe: 24h window protects
            # any in-flight session.
            try:
                removed = self.store.delete_empty_sessions(min_age_seconds=86400)
                if removed:
                    logger.info(f"Startup cleanup: removed {removed} empty phantom session rows")
            except Exception as e:
                logger.warning(f"Startup cleanup of empty sessions failed: {e}")

            # Reindex check (Stage 4): if embedding model in DB differs from config —
            # either re-embed everything or warn, depending on reindex_on_model_change.
            self._check_and_reindex_embeddings()

        # §12: say plainly, once per process, when the engine has no embedding,
        # reranker or enrichment service and therefore runs at reduced quality.
        _warn_limited_mode(self.config)

    @property
    def current_segment_id(self):
        return self._current_segment_id

    @current_segment_id.setter
    def current_segment_id(self, value):
        """Keep every lifecycle assignment bound to the same session and segment."""
        self._current_segment_id = value
        segmenter = getattr(self, "segmenter", None)
        if segmenter is not None and (segmenter.session_id != self.session_id
                                      or segmenter.current_segment_id != value):
            segmenter.bind_session(self.session_id, value)
        state = getattr(self, "_current_state", None)
        if state is not None:
            state["session_id"] = self.session_id
            state["segment_id"] = value if self.session_id else None
        if getattr(self, "_graph_session_id", None) != self.session_id:
            self._graph_session_id = self.session_id
            self._pending_tool_calls = {}
            self._legacy_tool_calls = []
            self._last_tool_outputs = []
            if self.session_id:
                self._restore_tool_calls()

    def _restore_tool_calls(self):
        conn = self.store._get_connection()
        try:
            rows = conn.execute(
                "SELECT id,tool_call_id FROM events WHERE session_id=? AND type='tool_call' "
                "AND NOT EXISTS (SELECT 1 FROM execution_graph g WHERE g.from_event_id=events.id "
                "AND g.edge_type='tool_output') ORDER BY timestamp,rowid", (self.session_id,))
            for row in rows:
                if row["tool_call_id"]:
                    self._pending_tool_calls[row["tool_call_id"]] = row["id"]
                else:
                    self._legacy_tool_calls.append(row["id"])
            outputs = conn.execute(
                "SELECT id FROM events WHERE session_id=? AND type='tool_output' "
                "AND timestamp > COALESCE((SELECT MAX(timestamp) FROM events "
                "WHERE session_id=? AND type='assistant_message'), '') "
                "AND NOT EXISTS (SELECT 1 FROM execution_graph g WHERE g.from_event_id=events.id "
                "AND g.edge_type='decision') ORDER BY timestamp,rowid",
                (self.session_id, self.session_id))
            self._last_tool_outputs = [row["id"] for row in outputs]
        finally:
            conn.close()

    def _existing_replay_id(self, event, msg_index, sub_index, lineage):
        """Recognize deterministic IDs created before a compression rebind."""
        candidates = []
        for sid in lineage:
            identity = f"{sid}:{self._event_id_nonce}" if self._event_id_nonce else sid
            if event.get("tool_call_id"):
                candidates.append(self.store.make_event_id(
                    f"{identity}:call:{event['tool_call_id']}", msg_index,
                    event["role"], event["content"], sub_index))
            candidates.append(self.store.make_event_id(
                identity, msg_index, event["role"], event["content"], sub_index))
        conn = self.store._get_connection()
        try:
            for event_id in candidates:
                row = conn.execute("SELECT type,tool_call_id FROM events WHERE id=? AND session_id=?",
                                   (event_id, self.session_id)).fetchone()
                if (row and row["tool_call_id"] is None and event["type"] == "tool_output"
                        and event["content"] == "[Old tool output cleared to save context space]"):
                    continue  # only explicit historical call correlation can identify legacy placeholders
                if row and row["type"] == event["type"] and (
                        row["tool_call_id"] is None or row["tool_call_id"] == event.get("tool_call_id")):
                    return event_id
            return None
        finally:
            conn.close()

    def _match_replay_prefix(self, messages, base_idx):
        """Match retained transcript prefixes even after their positions shift.

        Only the first buffer after a lifecycle boundary is eligible; normal
        new turns keep position-based identity so repeated utterances survive.
        """
        flat = []
        for offset, message in enumerate(messages):
            for sub_index, event in enumerate(parser.parse_message_to_event(
                    message, self.session_id, self.current_segment_id)):
                flat.append(((base_idx + offset, sub_index), event))
        if not flat:
            return {}
        conn = self.store._get_connection()
        try:
            rows = conn.execute(
                "SELECT id,role,type,content,tool_call_id FROM events WHERE session_id=? "
                "ORDER BY timestamp,rowid", (self.session_id,)).fetchall()
            # Only retained history at a lifecycle boundary is eligible.
            # Recovered legacy text is appended later, and compression can
            # reorder history, so chronology cannot align distinct payloads.
            occurrences = {}
            for row in rows:
                signature = (row["role"], row["type"], row["content"], row["tool_call_id"])
                occurrences.setdefault(signature, deque()).append(row["id"])
            outputs_by_call = {}
            output_metadata = {}
            for row in rows:
                if row["type"] == "tool_output":
                    output_metadata[row["id"]] = row["tool_call_id"]
                    if row["tool_call_id"]:
                        outputs_by_call.setdefault(row["tool_call_id"], deque()).append(row["id"])
            graph_outputs = {}
            for row in conn.execute(
                    "SELECT g.from_event_id,g.to_event_id FROM execution_graph g "
                    "JOIN events e ON e.id=g.to_event_id WHERE e.session_id=? "
                    "AND e.type='tool_output' AND g.edge_type='tool_output' "
                    "ORDER BY e.timestamp,e.id", (self.session_id,)):
                graph_outputs.setdefault(row["from_event_id"], deque()).append(row["to_event_id"])
            used = set()
            matched_calls = {}
            def take(event_ids):
                while event_ids and event_ids[0] in used:
                    event_ids.popleft()
                return event_ids.popleft() if event_ids else None
            matched = {}
            for key, event in flat:
                signature = (event["role"], event["type"], event["content"])
                # Prefer an exact provider ID. Only missing legacy metadata
                # can be a fallback; another known call must stay distinct.
                provider_id = event.get("tool_call_id")
                pruned_output = (event["type"] == "tool_output"
                                 and event["content"] == "[Old tool output cleared to save context space]")
                call_ids = [] if pruned_output else [provider_id]
                if call_ids and provider_id is not None:
                    call_ids.append(None)
                for call_id in call_ids:
                    event_ids = occurrences.get((*signature, call_id))
                    existing_id = take(event_ids)
                    if existing_id:
                        matched[key] = existing_id
                        break
                # Hermes replaces old results in its active transcript. Only
                # that exact placeholder may reuse a provider/graph-correlated
                # original; never discard a new result merely by its text.
                if key not in matched and pruned_output and provider_id:
                    existing_id = take(outputs_by_call.get(provider_id))
                    if not existing_id:
                        candidates = graph_outputs.get(matched_calls.get(provider_id))
                        while candidates:
                            candidate = take(candidates)
                            if candidate is None:
                                break
                            if output_metadata[candidate] in (None, provider_id):
                                existing_id = candidate
                                break
                    if existing_id:
                        matched[key] = existing_id
                    elif provider_id in matched_calls:
                        # Legacy graphs may be incomplete. This is a known
                        # historical call's host derivative, not a new result;
                        # skip it without inventing an output ID or graph edge.
                        matched[key] = None
                if key in matched:
                    if matched[key] is not None:
                        used.add(matched[key])
                    if event["type"] == "tool_call" and provider_id:
                        matched_calls[provider_id] = matched[key]
            return matched
        finally:
            conn.close()

    @_serialize_engine
    def __deepcopy__(self, memo):
        """Create an agent-local engine without copying unsafe runtime state."""
        cached = memo.get(id(self))
        if cached is not None:
            return cached

        # SPEC-WEFTCTX-14 (REQ-14-01/04): the clone reuses the VERIFIED
        # storage configuration -- no DDL, no COUNT(*), no vec-schema access,
        # no SQLite wait under the lifecycle lock. Without a verified
        # configuration the clone fails outward (the host falls back to its
        # built-in compressor as it always has, with an explicit reason).
        prepared = self.store.prepared_schema
        if prepared is None:
            raise RuntimeError(
                "weftctx: storage configuration is not verified; refusing "
                "to clone")
        clone = type(self)(
            db_path=self.store.db_path,
            config=config_module.PluginConfig(self.config.as_dict),
            prepared_schema=prepared,
        )
        memo[id(self)] = clone

        for attr in (
            "last_prompt_tokens",
            "last_completion_tokens",
            "last_total_tokens",
            "threshold_tokens",
            "context_length",
            "compression_count",
            "threshold_percent",
            "protect_first_n",
            "protect_last_n",
        ):
            setattr(clone, attr, copy.deepcopy(getattr(self, attr), memo))

        clone._budget_tokens = copy.deepcopy(self._budget_tokens, memo)
        clone._hermes_llm.clear()
        clone._hermes_llm.update(copy.deepcopy(self._hermes_llm, memo))
        clone._observed_prompt_overhead = copy.deepcopy(self._observed_prompt_overhead, memo)
        clone._last_content_estimate = copy.deepcopy(self._last_content_estimate, memo)
        clone.prompt_builder = clone._make_prompt_builder(clone._budget_tokens)
        return clone

    def _make_prompt_builder(self, total_budget: int) -> "prompt_builder.PromptBuilder":
        """The single place that builds a PromptBuilder from the config."""
        cfg = self.config
        return prompt_builder.PromptBuilder(
            total_budget=total_budget,
            tokenizer_model=cfg.get("tokenizer_model"),
            protected_tail_turns=cfg.get("protected_tail_turns"),
            state_budget_ratio=cfg.get("state_budget_ratio"),
            retrieved_budget_ratio=cfg.get("retrieved_budget_ratio"),
            protected_tail_ratio=cfg.get("protected_tail_ratio"),
            state_cap_tokens=cfg.get("state_cap_tokens"),
            min_partial_tokens=cfg.get("retrieved_min_partial_tokens"),
            tail_extension_safety_margin=cfg.get("tail_extension_safety_margin_tokens"),
            tail_extension_enabled=cfg.get("tail_extension_enabled"),
        )

    def _check_and_reindex_embeddings(self) -> None:
        """Stage 4: detect embedding model change in DB vs config.

        - If DB has only the configured model (or is empty) → no-op.
        - If DB has a different model AND reindex_on_model_change=True → drop old
          embeddings (embedding_index + vec_items + vec_items_meta) for stale
          models and re-embed every event with non-empty content under the
          configured model. Progress logged every 100 events.
        - Otherwise → log a warning that retrieval may degrade until the user
          either reindexes or reverts the model.

        Without embeddings (§12 LIMITED mode) there is nothing to re-embed, so
        the check returns at once: old vectors are dropped by `weftctx reindex`
        or by the backfill once the service is back.
        """
        if not self.indexer.embedding_enabled:
            return
        configured_model = self.indexer.model_id
        try:
            conn = self.store._get_connection()
            rows = conn.execute(
                "SELECT DISTINCT embedding_model_id FROM embedding_index"
            ).fetchall()
            conn.close()
        except Exception as e:
            logger.warning(f"Reindex check: failed to read embedding_index: {e}")
            return

        existing_models = {r[0] for r in rows if r and r[0]}
        if not existing_models:
            logger.info("Reindex check: embedding_index empty, nothing to do.")
            return
        stale_models = existing_models - {configured_model}
        if not stale_models:
            logger.info(f"Reindex check: all embeddings under configured model {configured_model}.")
            return

        if not self.config.get("reindex_on_model_change"):
            logger.warning(
                f"Embedding model changed: DB has {sorted(existing_models)}, "
                f"config wants {configured_model}. retrieval may degrade. "
                f"Set reindex_on_model_change=true to rebuild."
            )
            return

        logger.info(
            f"Reindex starting: dropping stale models {sorted(stale_models)}, "
            f"target {configured_model}"
        )
        try:
            self._reindex_under_model(configured_model, stale_models)
        except Exception as e:
            logger.error(f"Reindex failed: {e}")

    def _reindex_under_model(self, target_model: str, stale_models: set) -> None:
        """Drop embeddings for stale models and re-embed all events under target_model.

        `stale_models` is everything but `target_model`; the deletion itself
        lives in `backfill.drop_other_models`, shared with `weftctx reindex
        --drop-old`.
        """
        removed = backfill.drop_other_models(self.indexer.db_path, target_model)
        if removed:
            logger.info(f"Reindex: dropped {removed} stale embeddings (models {sorted(stale_models)}).")

        conn = self.store._get_connection()
        try:
            cur = conn.execute(
                "SELECT id, segment_id, content, type, token_estimate FROM events "
                "WHERE content IS NOT NULL AND length(trim(content)) > 5 "
                "ORDER BY timestamp, rowid"
            )
            events_to_embed = cur.fetchall()
        finally:
            conn.close()

        total = len(events_to_embed)
        if total == 0:
            logger.info("Reindex: no events to re-embed.")
            return

        logger.info(f"Reindex: re-embedding {total} events under {target_model}")
        embedded = 0
        skipped = 0
        for i, row in enumerate(events_to_embed, 1):
            event_id, segment_id, content, ev_type, token_estimate = row
            text_for_embedding = content
            if ev_type == "tool_output" and text_for_embedding:
                text_for_embedding = compressor.summarize_for_embedding(
                    text_for_embedding,
                    threshold_tokens=self.config.get("tool_output_compress_threshold_tokens"),
                    summary_tokens=self.config.get("tool_output_summary_tokens"),
                )
            try:
                self.indexer.add_embedding(
                    event_id, segment_id, text_for_embedding,
                    target_model, token_estimate or 0, ev_type,
                )
                embedded += 1
            except Exception as e:
                skipped += 1
                logger.warning(f"Reindex: embed failed for {event_id}: {e}")

            if i % 100 == 0:
                logger.info(f"Reindex progress: {i}/{total} events processed ({embedded} ok, {skipped} skipped)")

        logger.info(f"Reindex done: {embedded}/{total} events re-embedded, {skipped} skipped.")

    @property
    def name(self) -> str:
        return "weftctx"

    def _maybe_enrich(self, segment_changed: bool, force: bool = False,
                      count_tool_calls: bool = False) -> None:
        """Hybrid trigger: every N turns, on segment boundary, and for the
        memory-only hosts (``count_tool_calls``) every M tool calls.

        Two-phase: (1) merge any finished background enrichment future into
        `_current_state`; (2) if due and no future is in flight, submit a new
        one to `_enrichment_executor`. The LLM call itself runs off the hot
        path so a user message arriving mid-turn can't abort an inline
        request inside the preflight lock.

        On failure or disabled flag — silently keeps existing enrichment.
        Never blocks the turn: any exception is logged and swallowed.
        """
        # Phase 1: collect a previous turn's result if it has landed.
        self._collect_finished_enrichment()

        if not self.config.get("llm_enrichment_enabled"):
            logger.info("Enricher: disabled in config (llm_enrichment_enabled=False).")
            return
        ready = self.enricher.is_ready()
        resolved = self.enricher._resolve_endpoint() if hasattr(self.enricher, "_resolve_endpoint") else {}
        if not ready:
            logger.info(
                f"Enricher: NOT ready. endpoint={resolved.get('endpoint')!r} "
                f"model={resolved.get('model')!r} hermes_llm_keys={list(self._hermes_llm.keys())}"
            )
            return

        # Don't pile up requests if a previous bg run hasn't finished yet.
        if self._enrichment_future is not None and not self._enrichment_future.done():
            logger.info("Enricher: skip — previous background request still in flight.")
            return

        every_n = int(self.config.get("enricher_every_n_turns") or config_module.DEFAULT_CONFIG["enricher_every_n_turns"])
        every_n_calls = int(self.config.get("enricher_every_n_tool_calls") or 0)
        on_boundary = bool(self.config.get("enricher_on_segment_boundary"))
        turn = self._current_state.get("turn_count", 0)
        calls = self._tool_calls_since_enrichment

        boundary_trigger = on_boundary and segment_changed
        every_n_trigger = every_n > 0 and (turn - max(self._last_enrichment_turn, 0)) >= every_n
        calls_trigger = count_tool_calls and every_n_calls > 0 and calls >= every_n_calls
        if turn < 1:
            logger.info(f"Enricher: skip — turn_count={turn} (<1, nothing to enrich yet)")
            return
        if not (force or boundary_trigger or every_n_trigger or calls_trigger):
            logger.info(
                f"Enricher: skip — turn={turn}, last_run={self._last_enrichment_turn}, "
                f"every_n={every_n}, tool_calls={calls}/{every_n_calls}, "
                f"segment_changed={segment_changed}"
            )
            return
        if force:
            trigger = "forced"
        elif boundary_trigger:
            trigger = "boundary"
        elif every_n_trigger:
            trigger = f"every_{every_n}"
        else:
            trigger = f"tool_calls_{calls}"
        logger.info(
            f"Enricher: SUBMITTING (bg) — endpoint={resolved.get('endpoint')!r} "
            f"model={resolved.get('model')!r} turn={turn} trigger={trigger}"
        )

        max_turns = int(self.config.get("enricher_max_history_turns") or config_module.DEFAULT_CONFIG["enricher_max_history_turns"])
        try:
            recent = self.store.get_recent_events(self.session_id, limit=max_turns * 2)
        except Exception as e:
            logger.warning(f"Enricher: failed to load recent events: {e}")
            return

        enricher = self.enricher

        def _bg_enrich():
            try:
                return enricher.enrich(recent)
            except Exception as e:
                logger.warning(f"Enricher: bg enrich() raised: {e}")
                return None

        self._tool_calls_since_enrichment = 0
        try:
            self._enrichment_future = self._enrichment_executor.submit(_bg_enrich)
            self._enrichment_pending_turn = turn
            self._enrichment_pending_session_id = self.session_id
            self._enrichment_pending_segment_id = self.current_segment_id
        except Exception as e:
            # Executor shut down — fall back to inline so we don't silently
            # drop the trigger window. Same semantics as the embed executor
            # fallback right above. This is the only path where enrich()
            # blocks the turn, and only when the bg pool is unavailable.
            logger.warning(f"Enricher: bg submit failed, running inline: {e}")
            try:
                result = enricher.enrich(recent)
            except Exception as ex:
                logger.warning(f"Enricher: inline enrich() raised: {ex}")
                return
            self._apply_enrichment_result(result, turn, self.session_id,
                                          self.current_segment_id)

    def _collect_finished_enrichment(self) -> None:
        """If the previously submitted enrichment future has finished, merge
        its result into `_current_state` and persist. Called at the top of
        `_maybe_enrich` on every turn. No-op if there is no pending future
        or it isn't done yet."""
        fut = self._enrichment_future
        if fut is None or not fut.done():
            return
        # Clear the slot up front so a later submit isn't blocked by a stale
        # finished future if the merge itself raises.
        self._enrichment_future = None
        pending_turn = self._enrichment_pending_turn
        pending_sid = self._enrichment_pending_session_id
        pending_seg = self._enrichment_pending_segment_id
        self._enrichment_pending_turn = -1
        self._enrichment_pending_session_id = None
        self._enrichment_pending_segment_id = None
        try:
            result = fut.result()
        except Exception as e:
            logger.warning(f"Enricher: bg future raised on result(): {e}")
            return
        self._apply_enrichment_result(result, pending_turn, pending_sid, pending_seg)

    def _apply_enrichment_result(self, result, turn: int, submit_sid: Optional[str],
                                 submit_segment_id: Optional[str] = None) -> None:
        """Merge an EnrichmentResult into _current_state and persist.
        Drops results whose session_id no longer matches the active binding
        (covers /new or drift between submit and completion) and, since
        REQ-11-14, results submitted for an older segment: a late enrichment
        must not overwrite the fresh decisions of the current topic."""
        if result is None:
            return
        if submit_sid and submit_sid != self.session_id:
            logger.info(
                f"Enricher: dropping result from stale session "
                f"{submit_sid!r} (current={self.session_id!r})"
            )
            return
        if submit_segment_id and submit_segment_id != self.current_segment_id:
            logger.info(
                f"Enricher: dropping result from stale segment "
                f"{submit_segment_id!r} (current={self.current_segment_id!r})"
            )
            return
        enrichment_block = self._current_state.get("enrichment") or {}
        if result.intent_label:
            enrichment_block["intent_label"] = result.intent_label
        if result.topic_tags:
            enrichment_block["topic_tags"] = result.topic_tags
        if result.decisions:
            stack = self._current_state.get("decision_stack") or []
            for d in result.decisions:
                entry = dict(d)
                # REQ-11-11: enrichment decisions are derived; the source tag
                # lets a topic change drop them while explicit ones survive.
                entry["source"] = "derived"
                if entry not in stack:
                    stack.append(entry)
            self._current_state["decision_stack"] = stack[-5:]
            enrichment_block["decision_summary"] = result.decisions[-1].get("decision")
        self._current_state["enrichment"] = enrichment_block
        if turn >= 0:
            self._last_enrichment_turn = turn
        try:
            if self.session_id:
                if self._event_id_nonce:
                    self._current_state["_event_id_nonce"] = self._event_id_nonce
                self.store.commit_state(self.session_id, self._current_state)
        except Exception as e:
            logger.warning(f"Enricher: commit_state after merge failed: {e}")
        logger.info(
            f"Enricher: state updated from bg result "
            f"(intent={bool(result.intent_label)}, tags={len(result.topic_tags)}, "
            f"decisions={len(result.decisions)}, turn={turn})"
        )

    def _drop_pending_enrichment(self, reason: str) -> None:
        """Cancel/forget any in-flight enrichment future at a session boundary
        so its result can't be merged into a different session's state."""
        fut = self._enrichment_future
        if fut is None:
            return
        try:
            fut.cancel()
        except Exception:
            pass
        self._enrichment_future = None
        self._enrichment_pending_turn = -1
        self._enrichment_pending_session_id = None
        self._enrichment_pending_segment_id = None
        logger.info(f"Enricher: dropped pending future ({reason})")

    def _calculate_budget(self) -> int:
        """Calculate context window budget from config.
        Priority: absolute active_window_tokens > percentage of model context.
        """
        absolute = self.config.get("active_window_tokens")
        if absolute and absolute > 0:
            return absolute
        # Percentage mode
        percent = self.config.get("context_window_usage_percent")
        context_len = getattr(self, 'context_length', 128000)
        return int(context_len * percent)

    def update_model(self, model: str, context_length: int, base_url: str = "",
                     api_key: str = "", provider: str = "", **kwargs) -> None:
        """Called by Hermes when model switches. Recalculate budget and
        capture LLM endpoint params for use by enricher fallback."""
        self._native_request_cache = None
        self.context_length = context_length
        self._budget_tokens = self._calculate_budget()
        # Save Hermes LLM params; enricher reads from this dict at call-time.
        self._hermes_llm.clear()
        self._hermes_llm.update({
            "model": model or "",
            "base_url": base_url or "",
            "api_key": api_key or "",
            "provider": provider or "",
        })
        absolute = self.config.get("active_window_tokens")
        if absolute and absolute > 0:
            mode = f"absolute={absolute}"
        else:
            pct = self.config.get("context_window_usage_percent")
            mode = f"percent={pct:.0%} of {context_length:,}"
        logger.info(f"Context budget: {self._budget_tokens:,} tokens ({mode})")
        # Re-initialize prompt builder with new budget
        self.prompt_builder = self._make_prompt_builder(self._budget_tokens)

    @staticmethod
    def _tail_event_keys(messages: List[Dict[str, Any]]) -> set:
        """(type, content) of every event the non-synthetic messages would ingest as."""
        keys = set()
        for msg in messages:
            if msg.get("role") == "system":
                continue
            content = msg.get("content")
            if msg.get("role") == "user" and isinstance(content, str) and content.startswith("[RETRIEVED CONTEXT]"):
                continue
            for ev in parser.parse_message_to_event(msg, "", ""):
                keys.add((ev["type"], ev["content"] if isinstance(ev["content"], str) else str(ev["content"])))
        return keys

    def _loss_probe(self, pool, final_messages, tail_dropped_ids) -> Dict[str, Any]:
        """INV-3: every candidate of the assembly pool is in the prompt or listed with a reason."""
        tail_keys = self._tail_event_keys(final_messages)
        retrieved_text = "".join(m["content"] for m in final_messages
                                 if isinstance(m.get("content"), str)
                                 and m["content"].startswith("[RETRIEVED CONTEXT]"))
        lost, seen = [], set()
        for cand in pool:
            if cand.event_id in seen:
                continue
            seen.add(cand.event_id)
            if f"id={cand.event_id}]" in retrieved_text or (cand.type, cand.content or "") in tail_keys:
                continue
            lost.append({"event_id": cand.event_id,
                         "reason": "tail_trimmed_after_dedup" if cand.event_id in tail_dropped_ids
                         else "retrieved_budget"})
        if any(item["reason"] == "tail_trimmed_after_dedup" for item in lost):
            logger.warning("Loss probe: %d candidate(s) dropped from both tail and retrieved",
                           sum(item["reason"] == "tail_trimmed_after_dedup" for item in lost))
        return {"pool": len(seen), "lost": len(lost), "items": lost[:50]}

    def _compose(self, messages: List[Dict[str, Any]], *, exact: bool = True) -> Dict[str, Any]:
        """Per-zone composition of an outgoing request; exact=False uses chars/4 (hot path)."""
        if exact:
            count, text = self.prompt_builder.count_message_tokens, self.prompt_builder.tokenizer
        else:
            def text(t: str) -> int:
                return len(t or "") // 4

            def count(m: Dict[str, Any]) -> int:
                return len(composition.canonical_message(m)) // 4
        result = composition.compose(messages, count, text)
        result["token_method"] = "tokenizer" if exact else "chars/4"
        return result

    def _log_call_composition(self, mode: str, messages: List[Dict[str, Any]],
                              effective_tokens: int) -> None:
        """Trace record for calls that return without assembly (pass-through)."""
        if not self.config.get("log_final_composition"):
            return
        try:
            self.observability.log_record("call", {
                "session_id": self.session_id,
                "segment_id": self.current_segment_id,
                "call_mode": mode,
                "effective_tokens": effective_tokens,
                "budget_total": self._budget_tokens,
                "final_composition": self._compose(messages, exact=False),
            })
        except Exception as e:
            logger.error(f"Call composition logging failed: {e}")

    def update_from_response(self, usage: Dict[str, Any]) -> None:
        """Update tracked token usage from API response (called after every LLM call)."""
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        self.last_completion_tokens = usage.get("completion_tokens", 0)
        self.last_total_tokens = usage.get("total_tokens", 0)

        # NB: turn_count is no longer incremented here. It is owned by
        # _update_state_from_event() so the count tracks ingested
        # user_message events deterministically — independent of whether
        # Hermes happens to call this hook.
        self._current_state["session_id"] = self.session_id
        self._current_state["segment_id"] = self.current_segment_id

        # G: recalibrate prompt-overhead estimate from this round-trip.
        # `_last_content_estimate` is the content_tokens that compress()
        # saw in its pass-through check. Anything in `prompt_tokens` above
        # that is system prompt + tool schemas + tool_call/tool_output JSON
        # framing — the bits the plugin's content-only sum misses. We
        # widen the estimate monotonically (always take the max observed)
        # so pass-through stays conservative; otherwise a single small
        # turn would shrink the estimate and let the next big turn slip
        # back over budget. Reset is via /reset or session boundary.
        if self.last_prompt_tokens and self._last_content_estimate:
            observed = max(0, self.last_prompt_tokens - self._last_content_estimate)
            if observed > self._observed_prompt_overhead:
                logger.info(
                    f"update_from_response: prompt overhead grew "
                    f"{self._observed_prompt_overhead} -> {observed} "
                    f"(prompt_tokens={self.last_prompt_tokens}, "
                    f"content_est={self._last_content_estimate})"
                )
                self._observed_prompt_overhead = observed

        logger.info(
            f"update_from_response: prompt_tokens={self.last_prompt_tokens}, "
            f"total={self.last_total_tokens}, budget={self._budget_tokens}, "
            f"observed_overhead={self._observed_prompt_overhead}"
        )
        self._record_cache_metrics(usage)
        if str(getattr(self, "_last_call_mode", "") or "").startswith("sawtooth"):
            self.sawtooth.record_usage(self.last_prompt_tokens)

    def _record_cache_metrics(self, usage: Optional[Dict[str, Any]]) -> None:
        """Log provider cache usage for this call to agent.log and trace.jsonl."""
        if not self.config.get("log_cache_metrics"):
            return
        try:
            metrics = composition.extract_cache_metrics(usage)
            self._last_cache_metrics = metrics
            if metrics["available"]:
                logger.info(
                    "cache: prompt=%d read=%d write=%d uncached=%d hit=%.1f%%",
                    metrics["prompt_tokens"], metrics["cache_read_tokens"],
                    metrics["cache_write_tokens"], metrics["uncached_tokens"],
                    100.0 * (metrics["hit_rate"] or 0.0),
                )
            else:
                logger.info("cache: provider usage has no cache fields (prompt=%d)",
                            metrics["prompt_tokens"])
            self.observability.log_record("usage", {
                "session_id": self.session_id,
                "segment_id": self.current_segment_id,
                "last_call_mode": getattr(self, "_last_call_mode", None),
                "cache": metrics,
            })
        except Exception as e:
            logger.error(f"Cache metrics logging failed: {e}")

    # --- host hooks (adapters override) -------------------------------------

    def _identity_key_scheme(self) -> int:
        """Identity-key format for this host runtime (SPEC-WEFTCTX-05 A-7 host scoping).
        Generic default LEGACY: no transport-only projection, old distinct key
        semantics. The trusted Hermes-native adapter (adapters/hermes/engine.py)
        overrides this to HERMES_NATIVE_MODEL."""
        return sawtooth.IdentityFormat.LEGACY

    def _native_request_hook_name(self) -> Optional[str]:
        """Name of the per-request hook the host calls; a core-only host calls select_context."""
        return "select_context"

    def _host_session_id(self) -> Optional[str]:
        """Session id the host says is current right now (thread/turn context), if any."""
        return None

    def _host_agent_session_id(self) -> Optional[str]:
        """Last-resort session id from the host's agent object, if the host has one."""
        return None

    def _host_llm_call(self):
        """Host LLM client for enrichment: callable(messages=, temperature=, max_tokens=,
        timeout=) returning an OpenAI-style response, or None (then enrichment uses its
        own endpoint config or the model params the host passed to update_model)."""
        return None

    def _clear_active_turn(self) -> None:
        self._active_turn_key = None
        self._active_turn_start_index = None
        self._active_turn_event_ids.clear()

    def _bind_native_turn(self, messages, incoming_message,
                          trusted_admission: Optional[Dict[str, Any]] = None,
                          chat_voice_mode: Optional[bool] = None) -> None:
        """Use the host's original incoming message, not synthetic user rows."""
        if not isinstance(incoming_message, dict) or incoming_message.get("role") != "user":
            self._clear_active_turn()
            return
        uid = incoming_message.get("message_uid")
        uid = uid if isinstance(uid, str) and uid else None
        position = None
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            absorbed = msg.get("_absorbed_message_uids")
            if uid and (msg.get("message_uid") == uid or
                        isinstance(absorbed, list) and uid in absorbed):
                position = idx
                break
            if not uid and msg == incoming_message:
                if position is not None:
                    position = None  # Equal text alone cannot identify an occurrence.
                    break
                position = idx
        if position is None:
            self._clear_active_turn()
            return
        if (uid and self._last_native_turn_uid is not None and
                uid != self._last_native_turn_uid and position == len(messages) - 1 and
                position < self._processed_msg_count):
            # A failed host turn can reuse a buffer slot without completing.
            # Distinct durable incoming UIDs prove a new occurrence even when
            # its text and position are identical to the previous question.
            self._processed_msg_count = position
            self._native_request_cache = None
        self._last_native_turn_uid = uid
        key = ("uid", uid) if uid else ("index", position, incoming_message)
        if self._active_turn_key != key:
            self._active_turn_event_ids.clear()
            # FIX-4: a new active occurrence ends the previous turn -- the
            # trusted anchor pin must not outlive its turn even when the
            # previous turn never reached its outcome (UID-less follow-up
            # turns skip the capture reset entirely).
            self._trusted_turn_anchor_event_id = None
            self._active_turn_key = copy.deepcopy(key)
        # Compaction may shift the same host incoming message in its buffer.
        self._active_turn_start_index = position
        # C10 producer capture point: the admission boundary of a native user
        # turn (before any host-side `_voice_turn_pending` consumption).
        self._capture_trusted_turn(incoming_message, trusted_admission,
                                   chat_voice_mode=chat_voice_mode)

    # --- C10 producer: trusted admission capture + background prepare-job -------

    def _clear_trusted_state(self) -> None:
        """Drop the trusted per-turn state (session reset/end lifecycle). The
        prepared packet dies with the session -- a restarted session never
        resurrects a late packet (REQ-05-21: no late attach)."""
        self._trusted_turn_context = None
        self._prepared_packet = None
        self._trusted_turn = None
        self._trusted_turn_anchor_event_id = None
        self._prepare_job_ordinal = None
        # The session's trusted state died: an in-flight prepare-job is
        # superseded (generation bump).
        self._prepare_generation += 1
        self._prepare_future = None
        # WEFTCTX-07: the speculative slot dies with the session state.
        self._speculative_build = None
        self._speculative_ordinal = None

    @staticmethod
    def _trusted_admission_metadata(trusted_admission: Optional[Dict[str, Any]]):
        """Validate the host's bound-admission metadata -> ``(SourceMode, turn_id)``
        or None (untrusted).

        The ONLY trust source is the host's admission metadata (the effective
        source-mode tri-state proved from the bound admission source + the stable
        host turn id). Absent / not a mapping / unknown source_mode / missing
        turn_id -> None -> legacy inline. Trust is NEVER inferred from message
        text, profile, or env (REQ-05-50, ADR-C-01)."""
        if not isinstance(trusted_admission, dict):
            return None
        mode = prepare_attach.SourceMode.parse(trusted_admission.get("source_mode"))
        if mode not in (prepare_attach.SourceMode.EXPLICIT_TEXT,
                        prepare_attach.SourceMode.VOICE):
            return None
        turn_id = trusted_admission.get("turn_id")
        if not isinstance(turn_id, str) or not turn_id:
            return None
        return mode, turn_id

    def _make_turn_context(self, uid: str, ordinal: int, predecessor_uid: Optional[str],
                           mode: prepare_attach.SourceMode, turn_id: str,
                           cvm: Optional[bool]) -> prepare_attach.TurnContext:
        """Build the per-turn TurnContext for an admission at ``ordinal`` --
        the fresh CAS position on the normal path, the durable admitted
        identity on the idempotent re-capture (restore) path. The append-only
        admitted-uid watermark (the TurnContext prefix boundary) grows
        monotonically, so a rebuilt/reset session invalidates old packets by
        prefix mismatch instead of silently reusing them."""
        snap = self.store.load_admission_state(
            profile_id=self.agent, host_scope=_C10_HOST_SCOPE,
            session_id=self.session_id) or {}
        prefix_keys = tuple(str(r["uid"]) for r in
                            sorted(snap.get("records", []), key=lambda r: int(r["ordinal"])))
        cycle = self.sawtooth.cycle
        return prepare_attach.TurnContext(
            profile_id=self.agent, host_scope=_C10_HOST_SCOPE,
            session_id=self.session_id, durable_uid=uid,
            predecessor_uid=predecessor_uid, admission_ordinal=ordinal,
            source_mode=mode,
            cycle_id=int(cycle["cycle_id"]) if cycle else 0,
            anchor_key=str(cycle["snapshot"]["anchor_key"]) if cycle else "",
            prefix_keys=prefix_keys,
            model=self._hermes_llm.get("model") or "",
            route="",  # the engine does not track a route/effort axis (both sides equal)
            # The engine has no ACL/forget revision tracking yet: declared
            # constant, equal on both sides; the C7 store CAS still validates
            # equality against the bound authority at confirm time.
            acl_revision=0, forget_revision=0,
            watermark_high=int(self.config.get("assembly_high_watermark_tokens") or 0)
                           or self._budget_tokens,
            watermark_low=int(self.config.get("assembly_low_watermark_tokens") or 0),
            hard_max=int(self.config.get("assembly_hard_max_tokens") or 0),
            turn_id=turn_id, chat_voice_mode=cvm)

    def _capture_trusted_turn(self, incoming_message: Dict[str, Any],
                              trusted_admission: Optional[Dict[str, Any]],
                              chat_voice_mode: Optional[bool] = None) -> None:
        """C10 producer: set `self._trusted_turn_context` ONLY from trusted host
        admission metadata; anything absent/unknown clears it (legacy inline --
        sawtooth._prefetch_consult then reports `packet_absent_tail_only`).

        On a trusted explicit PREFETCH admission the durable admission CAS is
        driven here (`attach_at_admission`: freeze + bind in ONE store
        transaction), so the C1/C2 invariants (1:1 ordinal/uid, strict +1
        successor, never n->n+2, no late attach, packet source == committed
        head) are enforced by the store, not by this code. A CAS refusal fails
        closed: no context is set (legacy inline), the reason is logged.

        ABSENT metadata (None) is CONFIG-FIRST (owner decision 2026-12-27 16:27
        MSK): whenever a durable `message_uid` and a session exist, a LOCAL
        UNKNOWN admission is synthesized (`turn_id` = host message_uid) REGARDLESS
        of `chat_voice_mode` (legacy host None, modern host False/True alike). The
        mode then resolves through the config-first policy: `chat_voice_mode=True`
        forces PREFETCH; any other value follows `context_prepare.mode_text`. A
        host WITHOUT a durable uid gets no synthesized admission and its existing
        state is left untouched (the sawtooth decision then follows `mode_text`
        itself; prefetch falls back to a safe INLINE --
        `no_trusted_turn_prefetch_fallback_inline`). That is
        safe in production because a packet can only exist for the NEXT successor
        ordinal, so a stale context can never claim it (``not_immediate_successor``).
        Explicit-but-invalid metadata (unknown source_mode / missing turn_id) is a
        trusted "unknown" answer: it CLEARS the context (no stale cross-turn flag,
        REQ-05-50) and is NEVER synthesized."""
        uid = incoming_message.get("message_uid") if isinstance(incoming_message, dict) else None
        # Idempotent re-capture (live defect 2026-12-27): the host calls
        # select_context again on later LLM iterations of the SAME unfinished
        # turn, re-presenting the same durable message_uid. Re-admitting at
        # last+1 is refused by the 1:1 UID CAS (uid_reused_different_ordinal)
        # and the fail-closed clear would lose the in-flight prefetch turn
        # (no COMMITTED outcome, no prepare-job mid-turn). When the head
        # admission record already carries this uid WITHOUT a terminal
        # outcome, it IS the same turn: reuse the admitted ordinal -- never a
        # new admission, a new ordinal, a generation bump or a query append.
        gate = prior = None
        if isinstance(uid, str) and uid and self.session_id:
            gate = admission.StoreBackedGate.restore(
                self.store, profile_id=self.agent, host_scope=_C10_HOST_SCOPE,
                session_id=self.session_id)
            last = gate.last_ordinal
            prior = gate.record(last) if last is not None else None
            if prior is not None and prior.uid == uid and prior.outcome is None:
                if (self._trusted_turn is not None
                        and self._trusted_turn[0].durable_uid == uid):
                    return          # already captured in this process: pure no-op
                # In-memory state lost (restart/cleared): restore the SAME
                # admitted identity from the durable record (no new admit).
                tc = self._make_turn_context(
                    uid, prior.ordinal, prior.predecessor_uid, prior.source_mode,
                    prior.turn_id,
                    chat_voice_mode if isinstance(chat_voice_mode, bool) else None)
                self._trusted_turn_context = tc
                query = incoming_message.get("content")
                self._trusted_turn = (tc, query if isinstance(query, str) else "")
                self._trusted_turn_anchor_event_id = None
                logger.info(f"weftctx: trusted admission reused uid={uid} "
                            f"ordinal={prior.ordinal} (repeat capture, same turn)")
                return
        if trusted_admission is None:
            if not isinstance(uid, str) or not uid or not self.session_id:
                return                          # no durable uid -> nothing synthesized,
                #                                 existing state untouched (the sawtooth
                #                                 fail-safe stays INLINE for that turn)
            self._trusted_turn_context = None
            self._trusted_turn = None
            self._trusted_turn_anchor_event_id = None
            mode, turn_id = prepare_attach.SourceMode.UNKNOWN, uid
        else:
            self._trusted_turn_context = None
            self._trusted_turn = None
            self._trusted_turn_anchor_event_id = None
            meta = self._trusted_admission_metadata(trusted_admission)
            if meta is None or not isinstance(uid, str) or not uid or not self.session_id:
                return                          # cleared above: unknown -> legacy inline
            mode, turn_id = meta
        # WEFTCTX-06 REQ-06-04: the separate per-turn host input; only a literal
        # bool is trusted (anything else -> None -> ordinary text configuration).
        cvm = chat_voice_mode if isinstance(chat_voice_mode, bool) else None
        policy_config = self.sawtooth._prepare_policy_config()
        policy = prepare_attach.resolve_policy(mode, policy_config, cvm)
        if policy.mode is not prepare_attach.AssemblyMode.PREFETCH:
            # inline/shadow/off: the exact legacy path; the producer stays out.
            self._trusted_turn = None
            self._trusted_turn_anchor_event_id = None
            return
        # gate/prior/last were resolved by the idempotent re-capture check
        # above (this point is only reached with a durable uid + session).
        ordinal = (last or 0) + 1
        predecessor_uid = prior.uid if prior is not None else None
        tc = self._make_turn_context(uid, ordinal, predecessor_uid, mode, turn_id, cvm)
        budget_ms = float(self.config.get("context_prepare_attach_deadline_ms") or 200)
        result = admission.attach_at_admission(
            gate, self._prepared_packet, tc, policy_config, [], budget_ms,
            time.monotonic())
        if not gate.is_admitted(ordinal):
            # Durable CAS refusal (conflict / wrong predecessor / ...): fail
            # closed -- this turn stays on the legacy inline path.
            logger.warning(f"weftctx: trusted admission refused at ordinal {ordinal}: "
                           f"{result.reason}")
            self._trusted_turn = None
            self._trusted_turn_anchor_event_id = None
            return
        self._trusted_turn_context = tc
        query = incoming_message.get("content")
        query_text = query if isinstance(query, str) else ""
        self._trusted_turn = (tc, query_text)
        self._trusted_turn_anchor_event_id = None
        # Minimal scheme: a new admission supersedes any in-flight prepare-job
        # (its result would be discarded).
        self._prepare_generation += 1
        # WEFTCTX-07 REQ-07-01: the heavy build starts NOW, in the background
        # (single-slot executor), while the LLM generates the answer -- this
        # PREFETCH branch is the only launch site (INLINE/SHADOW/OFF returned
        # above; chat_voice_mode=True reaches here via resolve_policy). The
        # durable publish stays post-COMMITTED (_record_turn_outcome).
        self._submit_speculative_prepare(tc, query_text, self._prepare_generation)
        logger.info(f"weftctx: trusted admission captured uid={uid} ordinal={ordinal} "
                    f"mode={mode.value} turn_id={turn_id} attach={result.reason}")

    def _run_recall_build(self, query: str, skip_tail_dedup: bool,
                          anchor_current_event_id: Optional[str] = None
                          ) -> Optional[Tuple[Any, ...]]:
        """WEFTCTX-08 REQ-08-01/02 + BUGFIX prefetch-recall-visibility-prefilter
        (fix2/fix3): the background prefetch build is the heavy half of the
        inline recall operation over the CURRENT user message (query = the
        message of turn N): retrieval + ranking ONLY (sawtooth
        `_recall_candidate_pool`) -- NO prompt-dependent filter and NO budget
        fill at capture. The WHOLE ranked list is retained as compact
        METADATA `(event_id, score, type, size)` -- NO content in memory, NO
        prefix cut (the 201st candidate stays selectable); ratio=0 /
        budget<=0 -> the cheap guard skips the heavy gather entirely. The ONE
        selection/fill runs at publish (`_publish_prepared` -> sawtooth
        `_recall_finalize`): the publish-time visibility view (P1 + shown
        overrides, incl. turn N's own, cold-restore aware), the DB64
        committed-tail exclusion, the ledger, same-text and `id=`-marker
        filters + ONE stateful budget fill over small ranked-order store reads.

        Returns `(pool, scope)` -- the ranked candidate metadata (retained
        until publish, in-memory only) and the authorized read scope captured
        with it (FIX-1 blocker 3) -- or None when the sawtooth watermarks are
        invalid (the sawtooth is disabled for the session; a packet could
        never be claimed). No durable write; the callers own the generation
        re-check and the error handling."""
        saw = self.sawtooth
        if saw.watermarks() is None:
            return None
        return saw._recall_candidate_pool(query or "", skip_tail_dedup=skip_tail_dedup,
                                          anchor_current_event_id=anchor_current_event_id)

    def _capture_publish_state(self, scope) -> Tuple[Dict[str, Any], set]:
        """FIX-1 blocker 1: the SHORT-lock publish-state capture shared by both
        producer paths -- the immutable snapshot (frozen visibility view,
        marks/budget, pinned selector inputs, captured read scope) plus the
        DB64 committed-tail `recent_ids` (WEFTCTX-07: the speculative gather
        ran at admission with a stale tail window, so the exclusion happens
        HERE -- exactly the window the post-commit job would have deduped
        against; for the post-commit job the gather already deduped: a no-op).
        BUGFIX fix3 FAIL-CLOSED (PLAN-FIX3-r3 §5): a failed `get_recent_events`
        read is NOT an empty exclusion set -- the error is tagged and the
        caller fails the publish (no mark_prepared/CAS, tail-only)."""
        try:
            with self._lifecycle_lock:
                snapshot = self.sawtooth._publish_snapshot(scope=scope)
        except Exception as e:
            raise _PublishStateError("snapshot_error", e) from e
        try:
            recent_ids = {ev.get("id") for ev in
                          (self.store.get_recent_events(
                              self.session_id,
                              limit=self.config.get("protected_tail_turns")) or [])
                          if ev.get("id")}
        except Exception as e:
            raise _PublishStateError("db64_read_error", e) from e
        return snapshot, recent_ids

    def _publish_prepared(self, gate, tc: prepare_attach.TurnContext, query_text: str,
                          pool: Tuple[Any, ...], generation: int,
                          scope=sawtooth._SCOPE_UNSET) -> bool:
        """WEFTCTX-07 (07-1.1б): claim + publish -- the durable half of the
        post-commit prepare-job (which already runs OFF the request path on
        the prepare executor; the speculative-cache path submits its own
        worker via `_submit_cache_publish` -- FIX-1 blocker 1).

        The source snapshot must reflect the committed turn's authority AT PREPARE
        time (after its assembly advanced the sawtooth cycle and the admission
        ledger), which is exactly the state the NEXT admission (before its own
        assembly) will observe -- so the C1 claim's anchor/cycle/prefix equality
        holds across the N -> N+1 boundary and a rebuild in between invalidates.
        The packet replaces `_prepared_packet` ONLY after the durable
        once-per-committed-head claim (`mark_prepared`: a noncommitted/
        cancelled/failed/unknown/stale ordinal is refused) succeeds -- under the
        lock, with the generation re-check: a restart never resurrects a late
        packet. True when the packet is published.

        BUGFIX prefetch-recall-visibility-prefilter (fix2/fix3): the ONE final
        selection happens in `_finalize_and_publish` -- after COMMITTED turn N,
        BEFORE prepare/CAS. `pool` is the ranked candidate METADATA from the
        capture (`(event_id, score, type, size)`, no content); `scope` is the
        authorized read scope captured with it (FIX-1 blocker 3; the default
        derives it from the live engine state). The heavy half (store content
        reads, filters, the ONE stateful fill) runs OUTSIDE the lock on the
        snapshot; generation/session/cycle are re-checked under the lock before
        `mark_prepared`. Only this final confirmed set enters the packet; the
        N+1 render adds nothing."""
        try:
            snapshot, recent_ids = self._capture_publish_state(scope)
        except _PublishStateError as e:
            logger.warning(f"weftctx: publish-time state capture failed "
                           f"({e.reason}): {e}")
            self.sawtooth._trace_event("c6a_prefetch_publish",
                                       {"stop_reason": "failure",
                                        "reason": e.reason})
            return False
        return self._finalize_and_publish(gate, tc, query_text, pool,
                                          generation, snapshot, recent_ids)

    def _finalize_and_publish(self, gate, tc: prepare_attach.TurnContext,
                              query_text: str, pool: Tuple[Any, ...],
                              generation: int, snapshot: Dict[str, Any],
                              recent_ids: set) -> bool:
        """FIX-1 blocker 1: the heavy half of the publish -- the ONE final
        selection (store reads + the shared stateful fill, OUTSIDE any lock,
        on the immutable snapshot) + the packet build + the durable claim under
        the SHORT lock with the late generation/session/cycle guard. Shared by
        the post-commit `_publish_prepared` and the cached speculative
        `_run_cache_publish` worker."""
        # BUGFIX fix3: an I/O/fetch error is NOT an empty result: fail the
        # publish (a typed fallback stays tail-only). The unknown-scope guard
        # (FIX-1 blocker 3) raises here too -- same fail-closed path.
        try:
            lines, events, stop_reason = self.sawtooth._recall_finalize(
                pool, exclude_ids=recent_ids, snapshot=snapshot)
        except Exception as e:
            logger.warning(f"weftctx: publish-time recall finalize failed: {e}")
            self.sawtooth._trace_event("c6a_prefetch_publish",
                                       {"stop_reason": "failure",
                                        "reason": "finalize_error"})
            return False
        cycle = self.sawtooth.cycle
        snap2 = self.store.load_admission_state(
            profile_id=self.agent, host_scope=_C10_HOST_SCOPE,
            session_id=self.session_id) or {}
        job_tc = dataclasses.replace(
            tc,
            cycle_id=int(cycle["cycle_id"]) if cycle else 0,
            anchor_key=str(cycle["snapshot"]["anchor_key"]) if cycle else "",
            prefix_keys=tuple(str(r["uid"]) for r in
                              sorted(snap2.get("records", []), key=lambda r: int(r["ordinal"]))))
        try:
            # WEFTCTX-08: no ref-count limit -- the packet carries the FULL
            # final selection (bounded only by the recall budget). BUGFIX fix2:
            # the packet holds ONLY the confirmed final set (no refill pool);
            # `heavy_done=bool(events)` reflects the FINAL events, so a valid
            # successor of a publish-excluded top candidate is reachable.
            packet = prepare_attach.prepare(job_tc, events, query_text,
                                            recall_lines=lines)
        except Exception as e:
            logger.warning(f"weftctx: prepare-job failed: {e}")
            return False
        # Durable claim + publish under the lock, with the generation re-check:
        # an admission that landed after the retrieval discards this result.
        # BUGFIX fix3 (PLAN-FIX3-r3 §7): the snapshot's session/cycle must
        # still be current too -- a stale selection is discarded, never
        # mutated into the new cycle; the ACL/forget revisions stay validated
        # by the existing store CAS at confirm (the engine tracks no revision
        # axis of its own).
        with self._lifecycle_lock:
            if generation != self._prepare_generation:
                logger.info(f"weftctx: prepare-job for ordinal {tc.admission_ordinal} "
                            f"superseded before publish -- result discarded")
                return False
            cycle_now = self.sawtooth.cycle
            if (snapshot.get("session_id") != self.session_id
                    or snapshot.get("cycle_id") !=
                    (int(cycle_now["cycle_id"]) if cycle_now else None)):
                logger.info(f"weftctx: prepare-job for ordinal {tc.admission_ordinal} "
                            f"snapshot stale at publish -- result discarded")
                self.sawtooth._trace_event("c6a_prefetch_publish",
                                           {"stop_reason": "incomplete",
                                            "reason": "stale_snapshot"})
                return False
            try:
                if not gate.mark_prepared(tc.admission_ordinal,
                                          admission._exact_packet_fingerprint(packet),
                                          uid=tc.durable_uid):
                    return False                # not the committed head / already prepared
            except Exception as e:
                logger.warning(f"weftctx: prepare-job failed: {e}")
                return False
            self._prepared_packet = packet
        # BUGFIX fix3: the selection trace -- the stop reason from THIS
        # finalize result (`budget_filled`/`source_exhausted` normally; the
        # defensive `incomplete` and the failure paths are traced separately
        # above and never as an exhaustion) + proposed/selected counters.
        self.sawtooth._trace_event("c6a_prefetch_publish", {
            "stop_reason": stop_reason,
            "candidate_refs": len(pool), "selected_refs": len(lines)})
        logger.info(f"weftctx: prepare-job done for committed turn "
                    f"uid={tc.durable_uid} ordinal={tc.admission_ordinal} "
                    f"refs={len(packet.refs)} heavy_done={packet.heavy_done}")
        return True

    def _submit_speculative_prepare(self, tc: prepare_attach.TurnContext, query: str,
                                    generation: int) -> None:
        """WEFTCTX-07 REQ-07-01: launch the speculative heavy build at admission
        (PREFETCH only -- the caller is the PREFETCH branch of the capture).
        Same dedicated single-slot executor as the post-commit job: no growth
        of parallelism, `select_context` and the LLM generation are never
        blocked. Idempotent per ordinal (a repeat capture never launches a
        second build). A submit failure is NOT fatal: the post-COMMITTED
        fallback path (_submit_prepare_job) covers the turn."""
        if self._speculative_ordinal == tc.admission_ordinal:
            return                              # already launched for this ordinal
        self._speculative_ordinal = tc.admission_ordinal
        try:
            self._prepare_future = self._prepare_executor.submit(
                self._run_speculative_build, tc, query, generation)
        except Exception as e:
            logger.warning(f"weftctx: speculative prepare submit failed: {e}")

    def _run_speculative_build(self, tc: prepare_attach.TurnContext, query: str,
                               generation: int) -> None:
        """WEFTCTX-07/08: the heavy half (the inline recall operation over the
        CURRENT message) runs OFF the request path and is cached per-ordinal IN
        MEMORY ONLY -- not durable, never published before COMMITTED. A
        generation bump (new admission / session reset/end) invalidates the
        in-flight result: it is discarded, never cached."""
        try:
            # FIX-2: a queued speculative build may start AFTER the ingest of
            # the current turn (executor delay) -- read the pinned id at build
            # start so its gather excludes the current message. A build that
            # starts after the outcome (id consumed/cleared) produces a result
            # that is never published (the outcome already took the job path;
            # a stale ordinal cache is discarded at the next outcome).
            built = self._run_recall_build(query, skip_tail_dedup=True,
                                           anchor_current_event_id=self._trusted_turn_anchor_event_id)
        except Exception as e:
            logger.warning(f"weftctx: speculative prepare retrieval failed: {e}")
            return
        if built is None or generation != self._prepare_generation:
            if built is not None:
                logger.info(f"weftctx: speculative prepare for ordinal "
                            f"{tc.admission_ordinal} superseded during retrieval -- "
                            f"result discarded")
            return
        pool, scope = built
        self._speculative_build = _SpeculativeBuild(
            tc.admission_ordinal, query or "", generation, pool, scope)

    def _run_prepare_job(self, gate, tc: prepare_attach.TurnContext, query: str,
                          generation: int,
                          anchor_current_event_id: Optional[str] = None) -> None:
        """C10 background prepare-job: ONE job per committed user-turn, off the
        request path (driven from on_turn_complete after the durable COMMITTED
        outcome -- never from on_session_end). The events come from REAL
        retrieval (`_gather_retrieval`), never a fixture. WEFTCTX-07: this is
        the FALLBACK path -- when the admission-time speculative build is
        cached and ready, the publish happens from the cache instead
        (`_publish_prepared`), without a second retrieval.

        Minimal scheme (owner decision 2026-12-26): the retrieval runs WITHOUT
        `_lifecycle_lock` (this executes on the background executor), while the
        final durable claim + publish happen under the lock WITH a generation
        re-check -- a new admission (or a session reset/end) during the run
        discards this result (no mark_prepared, no publish; the old head stays
        uncovered for the new build). The packet replaces `_prepared_packet`
        ONLY after the durable once-per-committed-head claim (`mark_prepared`:
        a noncommitted/cancelled/failed/unknown/stale ordinal gets no job)
        succeeds -- a restart never resurrects a late packet."""
        if self._prepare_job_ordinal == tc.admission_ordinal:
            return                              # one job per committed turn (in-process)
        snap = self.store.load_admission_state(
            profile_id=self.agent, host_scope=_C10_HOST_SCOPE,
            session_id=self.session_id) or {}
        if str(tc.admission_ordinal) in (snap.get("prepared") or {}):
            self._prepare_job_ordinal = tc.admission_ordinal
            return                              # already prepared for this head (durable once)
        self._prepare_job_ordinal = tc.admission_ordinal
        try:
            built = self._run_recall_build(query, skip_tail_dedup=False,
                                           anchor_current_event_id=anchor_current_event_id)
        except Exception as e:
            logger.warning(f"weftctx: prepare-job retrieval failed: {e}")
            return
        if built is None:
            return                              # sawtooth disabled: no packet to publish
        pool, scope = built
        if generation != self._prepare_generation:
            logger.info(f"weftctx: prepare-job for ordinal {tc.admission_ordinal} "
                        f"superseded during retrieval -- result discarded")
            return
        self._publish_prepared(gate, tc, query or "", pool, generation, scope=scope)

    def _record_turn_outcome(self, turn_status: Optional[str], turn_saved: bool) -> None:
        """C10 producer lifecycle (REQ-05-21/53): map the host's durable-success
        signal of the finished turn to the terminal admission outcome. ONLY
        `completed` + `turn_saved is True` advances the committed head and
        publishes the packet (from the WEFTCTX-07 speculative cache when
        ready, else the post-commit prepare-job); failed/interrupted/
        cancelled/unknown/absent ->
        terminal outcome without a job (the opportunity is consumed, the head
        never advances). An admitted turn the host never reports resolves as
        UNKNOWN (old/missing host bool -> no advance).

        SPEC-WEFTCTX-14 (REQ-14-09): the turn context is no longer dropped
        BEFORE the outcome is durable. A DB failure keeps the (ordinal,
        outcome) in `_pending_turn_outcomes` for an idempotent retry on the
        next outcome touch -- the terminal CAS on admission_records is the
        durable source the retry reconciles with, so the committed head is
        never advanced twice."""
        self._retry_pending_turn_outcomes()
        if self._trusted_turn is None or not self.session_id:
            return
        tc, query = self._trusted_turn
        # FIX-2: the pinned id of the current turn's user event is consumed
        # HERE (on_turn_complete already cleared the active-turn tracking) and
        # carried by value into the post-commit prepare-job.
        anchor_current_event_id = self._trusted_turn_anchor_event_id
        # The turn is resolved: the context must not survive into the next turn
        # (no global cross-turn flag; REQ-05-50).
        self._trusted_turn_context = None
        outcome = admission.TurnOutcome.UNKNOWN
        if turn_status in _C10_TURN_STATUSES:
            if turn_status == "completed" and turn_saved is True:
                outcome = admission.TurnOutcome.COMMITTED
            elif turn_status == "failed":
                outcome = admission.TurnOutcome.FAILED
            elif turn_status == "interrupted":
                outcome = admission.TurnOutcome.INTERRUPTED
            else:                                # cancelled
                outcome = admission.TurnOutcome.CANCELLED
        try:
            self._apply_turn_outcome(tc, query, outcome,
                                     anchor_current_event_id)
        except Exception as e:
            # REQ-14-09: the outcome is NOT lost -- remember it for an
            # idempotent retry keyed by the turn's admission ordinal.
            self._remember_pending_turn_outcome(tc, query,
                                                anchor_current_event_id, outcome)
            logger.warning(f"weftctx: turn outcome recording failed for ordinal "
                           f"{tc.admission_ordinal}, retry scheduled: {e}")
        finally:
            self._trusted_turn = None
            self._trusted_turn_anchor_event_id = None

    def _apply_turn_outcome(self, tc: prepare_attach.TurnContext, query: str,
                            outcome, anchor_current_event_id: Optional[str]) -> None:
        """Record one turn's terminal outcome and run its post-commit path.
        Raises on a DB failure; the caller (REQ-14-09) keeps the turn for an
        idempotent retry. A refused outcome (conflict / unknown ordinal) is a
        durable answer, not a failure: it is logged and dropped."""
        gate = admission.StoreBackedGate.restore(
            self.store, profile_id=self.agent, host_scope=_C10_HOST_SCOPE,
            session_id=self.session_id)
        if not gate.complete(tc.admission_ordinal, outcome):
            logger.warning(f"weftctx: turn outcome {outcome.value} refused for "
                           f"ordinal {tc.admission_ordinal}")
            return
        if outcome is admission.TurnOutcome.COMMITTED:
            # WEFTCTX-07: publish from the admission-time speculative cache
            # when it is ready (no second retrieval); otherwise the legacy
            # post-commit job path runs unchanged (restart / error /
            # unfinished build -- REQ-07-02.3). FIX-1 blocker 1: this runs
            # under the caller's lifecycle lock (on_turn_complete is
            # serialized) -- the ready-cache path submits its HEAVY
            # finalize to the prepare executor instead of running it here;
            # a submit/DB64 failure is tail-only (no synchronous heavy work
            # in the request path, no second gather).
            cached = self._speculative_build
            self._speculative_build = None
            if (cached is not None
                    and cached.ordinal == tc.admission_ordinal
                    and cached.generation == self._prepare_generation):
                self._submit_cache_publish(gate, tc, cached)
            else:
                self._submit_prepare_job(gate, tc, query,
                                         anchor_current_event_id=anchor_current_event_id)
        else:
            # WEFTCTX-07 REQ-07-02.4: a non-committed turn DISCARDS the
            # speculative result -- no publish, ever.
            self._speculative_build = None

    # SPEC-WEFTCTX-14 (REQ-14-09): bound pending-outcome queue -- a DB outage
    # longer than many turns must not grow the queue without limit; the oldest
    # outcome is dropped with an explicit warning (the head simply does not
    # advance for it).
    _PENDING_TURN_OUTCOME_LIMIT = 32

    def _remember_pending_turn_outcome(self, tc, query, anchor_event_id,
                                       outcome) -> None:
        self._pending_turn_outcomes.append((tc, query, anchor_event_id, outcome))
        while len(self._pending_turn_outcomes) > self._PENDING_TURN_OUTCOME_LIMIT:
            dropped = self._pending_turn_outcomes.pop(0)
            logger.warning("weftctx: dropping pending turn outcome for ordinal "
                           "%s (pending limit reached)", dropped[0].admission_ordinal)

    def _retry_pending_turn_outcomes(self) -> None:
        """Retry outcomes a DB failure could not record (REQ-14-09). The retry
        is keyed by the turn's admission ordinal and reconciles with the
        durable source inside `complete_turn`: each attempt re-reads
        `admission_records.outcome`, so an outcome that DID land converges to
        the idempotent True and the committed head never advances twice. An
        outcome that still cannot be recorded stays pending for the next
        touch."""
        if not self._pending_turn_outcomes:
            return
        pending, self._pending_turn_outcomes = self._pending_turn_outcomes, []
        for tc, query, anchor_event_id, outcome in pending:
            try:
                self._apply_turn_outcome(tc, query, outcome, anchor_event_id)
            except Exception as e:
                logger.warning(f"weftctx: pending turn outcome retry failed for "
                               f"ordinal {tc.admission_ordinal}: {e}")
                self._remember_pending_turn_outcome(tc, query, anchor_event_id,
                                                    outcome)

    def _submit_prepare_job(self, gate, tc: prepare_attach.TurnContext, query: str,
                            anchor_current_event_id: Optional[str] = None) -> None:
        """Minimal scheme (owner decision 2026-12-26): the prepare-job runs OFF
        the request path -- submitted to the dedicated background executor so
        `on_turn_complete` does not hold `_lifecycle_lock` during retrieval and
        the next `select_context` never queues behind the job (WeftCtx must not
        delay the core/LLM). The generation is captured at submit time: a new
        admission (or a session reset/end) before the publish discards the
        result. The durable once-per-committed-head claim still decides.
        FIX-2: `anchor_current_event_id` (immutable, pinned at ingest) rides
        with the job so its gather excludes the current message from the
        anchor snapshot even though the active-turn tracking is already
        cleared."""
        generation = self._prepare_generation
        try:
            self._prepare_future = self._prepare_executor.submit(
                self._run_prepare_job, gate, tc, query, generation,
                anchor_current_event_id)
        except Exception as e:
            # Executor unavailable (teardown) -- fall back to inline so the
            # trigger window is not silently dropped (same semantics as the
            # enrichment executor fallback).
            logger.warning(f"weftctx: prepare-job submit failed, running inline: {e}")
            self._run_prepare_job(gate, tc, query, generation,
                                  anchor_current_event_id)

    def _submit_cache_publish(self, gate, tc: prepare_attach.TurnContext,
                              cached: "_SpeculativeBuild") -> None:
        """FIX-1 blocker 1: the ready-speculative-cache publish path. The
        caller (`_record_turn_outcome` inside `on_turn_complete`) HOLDS the
        engine lifecycle lock -- so the heavy finalize must NOT run here: the
        short-lock snapshot + DB64 window are captured now (fail-closed on a
        read error), and the metadata pool goes to the SAME single-slot prepare
        executor (no second gather/rerank) where `_run_cache_publish` runs the
        heavy `_recall_finalize` off the lock and off the request path; the
        final generation/session/cycle check + `mark_prepared`/publish happen
        under the short lock on the worker. A DB64/submit failure is the
        normal tail-only -- no synchronous heavy fallback in the request path
        and no second retrieval. If the packet is not ready by N+1, the N+1
        consult stays tail-only (never waits)."""
        generation = self._prepare_generation
        try:
            snapshot, recent_ids = self._capture_publish_state(cached.scope)
        except _PublishStateError as e:
            logger.warning(f"weftctx: cached-publish state capture failed "
                           f"({e.reason}): {e}")
            self.sawtooth._trace_event("c6a_prefetch_publish",
                                       {"stop_reason": "failure",
                                        "reason": e.reason})
            return
        try:
            self._prepare_future = self._prepare_executor.submit(
                self._run_cache_publish, gate, tc, cached.query, cached.pool,
                generation, snapshot, recent_ids)
        except Exception as e:
            # executor unavailable (teardown): tail-only -- the request path
            # must not run the heavy finalize synchronously under the lock
            logger.warning(f"weftctx: cache-publish submit failed: {e}")

    def _run_cache_publish(self, gate, tc: prepare_attach.TurnContext,
                           query_text: str, pool: Tuple[Any, ...],
                           generation: int, snapshot: Dict[str, Any],
                           recent_ids: set) -> None:
        """FIX-1 blocker 1: the prepare-executor worker for a ready
        speculative cache -- the heavy half (`_finalize_and_publish`) OUTSIDE
        the lifecycle lock and outside the request path; the late generation
        guard inside discards a superseded result (never published late)."""
        self._finalize_and_publish(gate, tc, query_text, pool, generation,
                                   snapshot, recent_ids)

    def wait_for_prepare_job(self, timeout: float = 10.0) -> bool:
        """Block until the background prepare-job slot is idle (test/ops
        barrier). True when the last submitted job finished within `timeout`."""
        fut = self._prepare_future
        if fut is None:
            return True
        try:
            fut.result(timeout=timeout)
            return True
        except Exception as e:
            logger.warning(f"weftctx: prepare-job barrier failed: {e}")
            return False

    @_serialize_engine
    def get_active_turn_event_ids(self) -> List[str]:
        """Actual stored IDs belonging to the active native logical turn."""
        if self._active_turn_key is None or not self.session_id:
            return []
        ids = sorted(self._active_turn_event_ids)
        found = []
        conn = self.store._get_connection()
        try:
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                placeholders = ",".join("?" for _ in batch)
                found.extend(row["id"] for row in conn.execute(
                    f"SELECT id FROM events WHERE session_id=? AND id IN ({placeholders})",
                    [self.session_id, *batch],
                ))
        finally:
            conn.close()
        return sorted(found)

    def _native_hooks_available(self) -> bool:
        """True when the host calls select_context per request and on_turn_complete per turn."""
        return self._native_request_hook_name() is not None

    @_serialize_engine
    def on_turn_complete(
        self,
        messages: List[Dict[str, Any]],
        usage: Optional[Dict[str, Any]] = None,
        turn_status: Optional[str] = None,
        turn_saved: bool = False,
        **kwargs: Any,
    ) -> None:
        """Native post-turn ingestion hook.

        ``turn_status``/``turn_saved``: the host's durable-success signal for
        the finished turn (C10 producer lifecycle, REQ-05-21/53). Only
        ``completed`` + ``turn_saved=True`` is a true durable success that
        advances the committed head and starts ONE prepare-job; anything else
        (failed/interrupted/cancelled/unknown/absent) -> no job."""
        self._native_request_cache = None
        if not self._native_hooks_available():
            return None
        try:
            self._process_context_messages(
                messages,
                current_tokens=None,
                assemble=False,
                caller="on_turn_complete",
            )
        finally:
            self._clear_active_turn()
            self._record_turn_outcome(turn_status, turn_saved)
        return None

    def ingest_turn(self, messages: List[Dict[str, Any]], usage: Optional[Dict[str, Any]] = None) -> None:
        """Record a finished turn (host-neutral name for on_turn_complete)."""
        self.on_turn_complete(messages, usage=usage)

    @_serialize_engine
    def set_plan(self, plan: Dict[str, Any]) -> None:
        """Record the plan the agent keeps for itself; its goal leads the state."""
        try:
            self._current_state["plan"] = plan
            plan_goal = plan_module.goal(plan)
            if plan_goal:
                # REQ-11-11/13: a plan goal is explicit — it replaces any
                # older goal (including another explicit one) and survives a
                # topic change, unlike derived goals.
                self._current_state["goal"] = plan_goal
                self._current_state["_goal_source"] = "explicit"
            if self.session_id:
                self.store.commit_state(self.session_id, self._current_state)
            logger.info(f"set_plan: goal={self._current_state.get('goal')!r}")
        except Exception as e:
            logger.warning(f"set_plan failed: {e}")

    @_serialize_engine
    def enrich_if_due(self, force: bool = False) -> None:
        """Run the enrichment model now when one of its triggers fires."""
        try:
            self._maybe_enrich(False, force=force, count_tool_calls=True)
        except Exception as e:
            logger.warning(f"enrich_if_due failed: {e}")

    @_serialize_engine
    def collect_enrichment(self) -> None:
        """Merge a finished background enrichment into the saved state."""
        try:
            self._collect_finished_enrichment()
        except Exception as e:
            logger.warning(f"collect_enrichment failed: {e}")

    def select_context(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        incoming_message: Optional[Dict[str, Any]] = None,
        budget_tokens: int = 0,
        trusted_admission: Optional[Dict[str, Any]] = None,
        chat_voice_mode: Optional[bool] = None,
        **kwargs: Any,
    ) -> Optional[List[Dict[str, Any]]]:
        """Native Hermes pre-request context selection hook.

        ``trusted_admission``: the host's bound-admission metadata (effective
        source-mode tri-state + stable turn id), captured at the admission
        boundary BEFORE any host-side `_voice_turn_pending` consumption (C10).
        Absent/unknown/old host -> the legacy inline path is untouched.

        ``chat_voice_mode``: WEFTCTX-06 REQ-06-04 -- a SEPARATE per-turn host
        input (this chat is answered by voice); it is NOT ``source_mode``.
        True -> the policy FORCES PREFETCH regardless of the text configuration;
        False/None -> the ordinary text-configured behaviour."""
        return self._prepare_native_request_context(
            request_messages,
            conversation_messages=conversation_messages,
            incoming_message=incoming_message,
            budget_tokens=budget_tokens,
            trusted_admission=trusted_admission,
            chat_voice_mode=chat_voice_mode,
            caller="select_context",
        )

    @_serialize_engine
    def _prepare_native_request_context(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        incoming_message: Optional[Dict[str, Any]] = None,
        budget_tokens: int = 0,
        trusted_admission: Optional[Dict[str, Any]] = None,
        chat_voice_mode: Optional[bool] = None,
        caller: str = "select_context",
    ) -> Optional[List[Dict[str, Any]]]:
        """Assemble request-only context for native Hermes hosts."""
        self.context_router.begin_turn()
        if not self._native_hooks_available():
            self._native_request_cache = None
            return None
        # Mirror ingestion's host-session precedence before a cache hit can
        # bypass drift detection. Keep only the most recent request snapshot.
        host_session_id = (
            self._host_session_id()
            or self._pending_session_id
            or self._host_agent_session_id()
            or self.session_id
        )
        source_messages = conversation_messages if conversation_messages is not None else request_messages
        self._bind_native_turn(source_messages or [], incoming_message,
                               trusted_admission=trusted_admission,
                               chat_voice_mode=chat_voice_mode)
        if "assembly" not in (self.config.get("adapter_capabilities") or []):
            # Memory-only host: record the turn, never rewrite the request.
            if source_messages:
                self._process_context_messages(source_messages, current_tokens=None, assemble=False,
                                               caller=f"{caller}_memory_only")
            self._native_request_cache = None
            return None
        cache_key = [
            self.session_id, host_session_id, self._budget_tokens, budget_tokens,
            request_messages, conversation_messages, incoming_message,
            chat_voice_mode,
        ]
        cached = getattr(self, "_native_request_cache", None)
        if cached is not None and cached[0] == cache_key:
            return copy.deepcopy(cached[1])
        self._native_request_cache = None
        cache_key = copy.deepcopy(cache_key)
        if not source_messages:
            return None
        new_user_input = (
            isinstance(incoming_message, dict)
            and incoming_message.get("role") == "user"
            and source_messages[-1] == incoming_message
        )
        request_system_prompt = None
        for msg in request_messages or []:
            if (msg or {}).get("role") == "system":
                request_system_prompt = str((msg or {}).get("content", ""))
                break
        request_tail = [m for m in request_messages if m.get("role") != "system"]
        previous_budget = self._budget_tokens
        previous_builder_budget = self.prompt_builder.total_budget
        self._request_window_tokens = int(budget_tokens or 0)
        if budget_tokens and budget_tokens > 0:
            self._budget_tokens = min(previous_budget, int(budget_tokens)) if previous_budget > 0 else int(budget_tokens)
            self.prompt_builder.total_budget = self._budget_tokens
        try:
            prepared = self._process_context_messages(
                source_messages,
                current_tokens=None,
                assemble=True,
                caller=caller,
                system_prompt_override=request_system_prompt,
                request_tail=request_tail,
                new_user_input=new_user_input,
            )
        except prompt_builder.PromptBudgetExceeded as exc:
            self._last_budget_overflow = {"actual_tokens": exc.actual_tokens,
                                          "budget_tokens": exc.budget_tokens}
            logger.error("Context cannot fit mandatory content: %s", exc)
            # #15 contract: the exception means "mandatory content (system +
            # current request + minimal tail) does not fit the budget". It is
            # raised to the host adapter, which must fall back to the host's
            # own messages (Hermes does: select_context is fail-open) — nothing
            # is dropped silently. The trace records it so it is visible.
            try:
                self.observability.log_record("overflow", {
                    "session_id": self.session_id, **self._last_budget_overflow,
                    "action": "raised_to_host_fallback_to_original_messages",
                })
            except Exception:
                pass
            raise
        finally:
            self._budget_tokens = previous_budget
            self.prompt_builder.total_budget = previous_builder_budget
            self._request_window_tokens = 0
        if prepared is source_messages or prepared is request_tail:
            prepared = None
        # Ingestion can rebind the session. Snapshot the result before the
        # host sanitizers mutate it, retaining consumed one-shot context.
        cache_key[0] = self.session_id
        self._native_request_cache = (cache_key, copy.deepcopy(prepared))
        return prepared

    @_serialize_engine
    def _process_context_messages(
        self,
        messages: List[Dict[str, Any]],
        current_tokens: int = None,
        focus_topic: str = None,
        *,
        assemble: bool = True,
        caller: str = "context_cycle",
        system_prompt_override: Optional[str] = None,
        request_tail: Optional[List[Dict[str, Any]]] = None,
        new_user_input: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Shared context pipeline.
        1. Ingest new messages into event store
        2. Update execution state
        3. Index embeddings
        4. Optionally assemble context package within token budget
        """
        messages, message_timestamps = _split_message_timestamps(messages)
        logger.info(
            f"{caller} called: messages={len(messages)}, current_tokens={current_tokens}, "
            f"budget={self._budget_tokens}, assemble={assemble}"
        )
        # Auto-rebind to Hermes' current session_id if it drifted out from
        # under us. Hermes rotates self.session_id on /new and on every
        # compression boundary; the plugin learns about compression boundaries
        # via on_session_start(boundary_reason="compression", ...) and about
        # /new via on_session_reset(). But there is at least one path where
        # Hermes assigns a brand-new session_id without firing either hook
        # (observed in agent.log: "Session reset" → next event under a new
        # id with no on_session_start). The thread-local logging context is
        # the authoritative source — set in run_agent.py:10614 right at the
        # top of every conversation turn.
        # A5: fallback chain for the authoritative session_id.
        #   1. hermes_logging._session_context (preferred — set at top of every turn)
        #   2. self._pending_session_id (cached from on_session_start)
        #   3. agent.session_id attribute (last-resort introspection)
        # Without a fallback, drift detection silently does nothing if Hermes
        # forgot to set the thread-local — and we lose state.
        hermes_sid = self._host_session_id()
        if not hermes_sid:
            hermes_sid = getattr(self, "_pending_session_id", None)
        if not hermes_sid:
            hermes_sid = self._host_agent_session_id()
        if hermes_sid and hermes_sid != self.session_id:
            previous = self.session_id
            # Distinguish RESUME (existing session_id, e.g. after gateway
            # restart) from /new-style fresh binding. Resume must keep the
            # full messages buffer as legitimate tail and rejoin existing
            # events; fresh must anchor at the last user message.
            existing_status = None
            try:
                existing_status = self.store.session_exists(hermes_sid)
            except Exception as e:
                logger.warning(f"compress: session_exists check failed: {e}")

            if existing_status is not None and existing_status == "active":
                self._replay_pending = True
                self._resume_replay_pending = True
                self._event_id_nonce = None
                logger.info(
                    f"compress: session drift detected (RESUME). plugin={previous!r} "
                    f"hermes={hermes_sid!r} status={existing_status!r} — rejoining existing session."
                )
                self.session_id = hermes_sid
                # H: same logic as the on_session_start RESUME path —
                # force assembly on this turn so the LLM gets retrieved
                # context from the existing events.
                try:
                    if self.store.count_events(hermes_sid) > 0:
                        self._resume_context_fill_pending = True
                except Exception:
                    self._resume_context_fill_pending = True
                try:
                    self.store.reactivate_session(hermes_sid)
                except Exception as e:
                    logger.warning(f"compress: reactivate failed: {e}")
                last_seg = None
                try:
                    last_seg = self.store.latest_segment_id(hermes_sid)
                except Exception:
                    pass
                self.current_segment_id = last_seg or f"seg_{hermes_sid}_1"
                saved_state = None
                try:
                    saved_state = self.store.load_state(hermes_sid)
                except Exception:
                    pass
                if saved_state:
                    self._current_state = saved_state
                    self._current_state["session_id"] = hermes_sid
                    self._current_state["segment_id"] = self.current_segment_id
                else:
                    # A3: try state_history before falling back to default.
                    recovered = None
                    if last_seg is not None:
                        recovered = self._recover_state_from_history(hermes_sid, self.current_segment_id)
                    self._current_state = recovered or self._make_default_state(
                        hermes_sid, self.current_segment_id
                    )
                self._event_id_nonce = self._current_state.get("_event_id_nonce")
                self._processed_msg_count = 0
                self._binding_origin_idx = 0
                self._last_enrichment_turn = -1
                self._drop_pending_enrichment("drift-resume")
                if previous and previous != hermes_sid:
                    try:
                        conn = self.store._get_connection()
                        conn.execute(
                            "UPDATE sessions SET status='closed' WHERE session_id=? AND status='active'",
                            (previous,),
                        )
                        conn.commit(); conn.close()
                    except Exception as e:
                        logger.warning(f"compress: drift-resume close-previous failed: {e}")
            elif existing_status is not None:
                # Session exists but is not active (compressed/closed) — treat
                # as FRESH rebind. Rejoining a dead session causes the entire
                # message buffer to be re-ingested as "new" on every turn.
                logger.info(
                    f"compress: session drift detected (DEAD→FRESH). plugin={previous!r} "
                    f"hermes={hermes_sid!r} status={existing_status!r} — rebinding as fresh."
                )
                # Drift-with-events: if `previous` actually accumulated events
                # under us, treat the drift like an implicit compression
                # boundary and reassign them to the new session id so they
                # don't orphan. This is the second (silent) producer of
                # orphan sessions (see reproduce_lineage_loss.py scenario D).
                if previous and previous != hermes_sid:
                    try:
                        prev_event_count = self.store.count_events(previous)
                    except Exception:
                        prev_event_count = 0
                    if prev_event_count > 0:
                        try:
                            moved = self.store.reassign_session(previous, hermes_sid)
                            logger.info(
                                f"compress: drift carry-over (DEAD→FRESH) reassigned "
                                f"{moved} rows {previous} -> {hermes_sid}"
                            )
                        except Exception as e:
                            logger.warning(f"compress: drift reassign failed: {e}")
                            raise
                self.session_id = hermes_sid
                self.current_segment_id = f"seg_{hermes_sid}_1"
                self._processed_msg_count = -1
                self._binding_origin_idx = -1
                self._current_state = self._make_default_state(
                    hermes_sid, self.current_segment_id
                )
                self._last_enrichment_turn = -1
                self._drop_pending_enrichment("drift-dead-to-fresh")
            else:
                logger.info(
                    f"compress: session drift detected (FRESH). plugin={previous!r} "
                    f"hermes={hermes_sid!r} — rebinding."
                )
                # Drift-with-events: same logic as DEAD→FRESH branch above.
                # If `previous` has accumulated events, reassign them so we
                # don't orphan the work the user did before the drift. This
                # closes the third producer of orphan sessions (gateway
                # restart / silent thread-local rotation; see
                # reproduce_lineage_loss.py scenarios C and D).
                #
                # Cold-start recovery: when the plugin process just started,
                # `previous` is None — there's no in-memory binding to learn
                # from. Fall back to the most-recently-active session in the
                # DB and treat it as previous. This catches the gateway
                # restart case where Hermes hands us a fresh session id with
                # no on_session_start and our engine instance has no
                # in-memory state.
                effective_previous = previous
                if not effective_previous:
                    try:
                        effective_previous = self.store.find_last_active_session(
                            exclude_session_id=hermes_sid, agent=self.agent
                        )
                        if effective_previous:
                            logger.info(
                                f"compress: cold-start recovery — using DB's last "
                                f"active session {effective_previous!r} as previous"
                            )
                    except Exception as e:
                        logger.warning(f"compress: find_last_active_session failed: {e}")
                carried_over = False
                if effective_previous and effective_previous != hermes_sid:
                    try:
                        prev_event_count = self.store.count_events(effective_previous)
                    except Exception:
                        prev_event_count = 0
                    if prev_event_count > 0:
                        try:
                            moved = self.store.reassign_session(effective_previous, hermes_sid)
                            logger.info(
                                f"compress: drift carry-over (FRESH) reassigned "
                                f"{moved} rows {effective_previous} -> {hermes_sid}"
                            )
                            carried_over = True
                        except Exception as e:
                            logger.warning(f"compress: drift reassign failed: {e}")
                            raise
                self.session_id = hermes_sid
                self.current_segment_id = f"seg_{hermes_sid}_1"
                # Sentinel: anchor binding origin to last user message on
                # next compress() pass so we don't ingest pre-/new content.
                self._processed_msg_count = -1
                self._binding_origin_idx = -1
                self._current_state = self._make_default_state(
                    hermes_sid, self.current_segment_id
                )
                self._last_enrichment_turn = -1
                self._drop_pending_enrichment("drift-fresh")
                # Lazy session row (A0): do not create a sessions row here
                # unless we just reassigned events into it (in which case
                # reassign_session already created the row atomically and
                # set previous to status='compressed').
                if not carried_over and effective_previous:
                    try:
                        conn = self.store._get_connection()
                        conn.execute(
                            "UPDATE sessions SET status='closed' WHERE session_id=? AND status='active'",
                            (effective_previous,),
                        )
                        conn.commit()
                        conn.close()
                    except Exception as e:
                        logger.warning(f"compress: drift rebind close-previous failed: {e}")
        if not self.session_id:
            logger.warning(f"{caller} called but no session_id.")
            return messages

        # Resolve sentinel: decide between RESUME and FRESH binding.
        #
        # On /new or /reset Hermes hands us a buffer with a single fresh user
        # message (no assistant/tool turns yet). On gateway resume of a session
        # the plugin never saw, Hermes hands us the full prior conversation —
        # which always contains at least one assistant or tool message.
        #
        # If we see assistant/tool turns in the buffer on a fresh-bind, this is
        # actually a RESUME of a session whose id our DB doesn't know yet
        # (on_session_start treated it as fresh because session_exists() was
        # None). Treat the entire buffer as legitimate tail (anchor=0) so the
        # protected_tail isn't gutted.
        if getattr(self, "_binding_origin_idx", 0) == -1 or self._processed_msg_count == -1:
            has_prior_turns = any(
                (m or {}).get("role") in ("assistant", "tool") for m in messages
            )
            if has_prior_turns:
                anchor = 0
                logger.info(
                    f"binding RESUME-detected: buffer has assistant/tool turns "
                    f"(len={len(messages)}) — anchoring at 0, ingesting full tail."
                )
            else:
                anchor = 0
                for i in range(len(messages) - 1, -1, -1):
                    if (messages[i] or {}).get("role") == "user":
                        anchor = i
                        break
                logger.info(
                    f"binding anchored at messages_idx={anchor} "
                    f"(treating messages[0:{anchor}] as pre-binding history)"
                )
            self._binding_origin_idx = anchor
            self._processed_msg_count = anchor
        # NB: we do NOT mark _pending_compression here. The plugin calls compress()
        # on every turn purely to ingest messages and assemble a retrieval tail —
        # this is NOT a session boundary. The real compaction signal comes from
        # Hermes via on_session_start(boundary_reason="compression", old_session_id=...).

        # Per-session mutex for write ordering (spec: Component 3)
        lock = _get_session_lock(self.session_id)
        with lock:
            # ---
            # 1. Ingest new messages (write sequence: events → state → embeddings)
            # ---
            # If Hermes truncated history (e.g. inline compaction), our cursor is
            # past the end — restart from scratch on this batch.
            if len(messages) < self._processed_msg_count:
                logger.info(f"messages shrank ({len(messages)} < {self._processed_msg_count}) — resetting cursor")
                self._processed_msg_count = 0
                self._replay_pending = True
            new_messages = messages[self._processed_msg_count:]
            base_idx = self._processed_msg_count
            segment_changed_this_turn = False
            pending_embeddings: List[tuple] = []
            lineage = self.store.get_lineage_chain(self.session_id)
            replay_messages = new_messages
            if new_user_input:
                # The explicitly incoming last user is a new turn even if
                # its text matches an older event at this buffer position.
                replay_messages = new_messages[:-1]
            replay_ids = self._match_replay_prefix(replay_messages, base_idx) if self._replay_pending else {}
            if new_messages and new_user_input:
                # Every explicitly new user occurrence gets its own identity,
                # including reused positions after compression. A retry has
                # no unprocessed messages, so it keeps the same namespace.
                self._event_id_nonce = uuid.uuid4().hex
                self._current_state["_event_id_nonce"] = self._event_id_nonce
            if new_messages and self._resume_replay_pending:
                self._resume_replay_pending = False
            if new_messages:
                self._replay_pending = False
            if new_messages:
                logger.info(f"Processing {len(new_messages)} new messages")
                for offset, msg in enumerate(new_messages):
                    msg_idx = base_idx + offset
                    current_incoming = new_user_input and msg_idx == len(messages) - 1
                    event_ts = message_timestamps.get(msg_idx)
                    # A replay must not re-run a hard topic switch before dedup.
                    preview = parser.parse_message_to_event(msg, self.session_id, self.current_segment_id)
                    replay_user = (not current_incoming and msg.get("role") == "user" and preview and
                                   ((msg_idx, 0) in replay_ids or
                                    self._existing_replay_id(preview[0], msg_idx, 0, lineage)))
                    if msg.get("role") == "user" and not replay_user:
                        prev_seg = self.current_segment_id
                        self.current_segment_id = self.segmenter.handle_new_message(
                            self.session_id,
                            str(msg.get("content", "")),
                            self._current_state
                        )
                        if self.current_segment_id != prev_seg:
                            segment_changed_this_turn = True
                            # REQ-11-12: topic changed — drop the derived
                            # part of the state before this message's event
                            # is ingested, so the new topic re-derives it.
                            self._reset_derived_state()

                    events_data = parser.parse_message_to_event(msg, self.session_id, self.current_segment_id)
                    for sub_idx, ev in enumerate(events_data):
                        identity = f"{ev['session_id']}:{self._event_id_nonce}" if self._event_id_nonce else ev["session_id"]
                        if ev.get("tool_call_id"):
                            identity = f"{identity}:call:{ev['tool_call_id']}"
                        det_id = self.store.make_event_id(
                            identity,
                            msg_idx, ev["role"], ev["content"], sub_idx
                        )
                        replay_key = (msg_idx, sub_idx)
                        if not current_incoming and replay_key in replay_ids and replay_ids[replay_key] is None:
                            continue  # known historical pruned result with no recoverable graph identity
                        existing_id = None if current_incoming else (
                            replay_ids.get(replay_key) or self._existing_replay_id(ev, msg_idx, sub_idx, lineage))
                        if existing_id:
                            if (self._active_turn_start_index is not None and
                                    msg_idx >= self._active_turn_start_index):
                                self._active_turn_event_ids.add(existing_id)
                                # FIX-2/FIX-3: pin the ADMITTED occurrence's id
                                # -- the event of the incoming message itself
                                # (its buffer position, set by _bind_native_turn
                                # before ingest). A later host-generated
                                # synthetic continuation of the SAME logical
                                # turn must NOT overwrite the pin: it has a
                                # later msg_idx, and when it even reuses the
                                # incoming uid the position scan may land on
                                # it -- a proven pin is never rewritten within
                                # the turn (reset happens only with the trusted
                                # turn lifecycle).
                                if (msg_idx == self._active_turn_start_index
                                        and ev.get("role") == "user"
                                        and self._trusted_turn_anchor_event_id is None
                                        and self._anchor_pin_matches_trusted_turn()):
                                    self._trusted_turn_anchor_event_id = existing_id
                            if (ev["type"] == "tool_call" and ev.get("tool_call_id")
                                    and existing_id in self._legacy_tool_calls):
                                # Restore an unfinished legacy call's provider
                                # alias without reopening completed calls.
                                self._legacy_tool_calls.remove(existing_id)
                                self._pending_tool_calls[ev["tool_call_id"]] = existing_id
                            continue
                        event_id, inserted = self.store.add_event(
                            session_id=ev["session_id"], segment_id=ev["segment_id"],
                            event_type=ev["type"], role=ev["role"], content=ev["content"],
                            tool_name=ev["tool_name"], tool_input=ev["tool_input"],
                            token_estimate=ev["token_estimate"], event_id=det_id,
                            tool_call_id=ev.get("tool_call_id"),
                            session_meta=self._session_meta,
                            timestamp=event_ts,
                        )
                        if (self._active_turn_start_index is not None and
                                msg_idx >= self._active_turn_start_index):
                            self._active_turn_event_ids.add(event_id)
                            # FIX-2/FIX-3: see the existing_id branch above --
                            # only the admitted occurrence's own position pins.
                            if (msg_idx == self._active_turn_start_index
                                    and ev.get("role") == "user"
                                    and self._trusted_turn_anchor_event_id is None
                                    and self._anchor_pin_matches_trusted_turn()):
                                self._trusted_turn_anchor_event_id = event_id
                        if not inserted:
                            continue

                        self._update_state_from_event(ev, event_id)

                        # Collect embedding work; one batched HTTP call later,
                        # then ship the persist step to a background thread
                        # so compress() doesn't wait on Jina. Without embeddings
                        # (LIMITED mode) nothing is collected and no call is made.
                        if self.indexer.embedding_enabled:
                            text_for_embedding = ev["content"]
                            if ev["type"] == "tool_output" and text_for_embedding:
                                text_for_embedding = compressor.summarize_for_embedding(
                                    text_for_embedding,
                                    threshold_tokens=self.config.get("tool_output_compress_threshold_tokens"),
                                    summary_tokens=self.config.get("tool_output_summary_tokens"),
                                )
                            if text_for_embedding and len(text_for_embedding.strip()) > 5:
                                pending_embeddings.append((
                                    event_id, ev["segment_id"], text_for_embedding,
                                    self.indexer.model_id, ev["token_estimate"], ev["type"],
                                ))

                        self._record_graph_edges(ev, event_id)

                self._processed_msg_count = len(messages)

            # Submit the whole turn's embedding work as a single background
            # batch. compress() returns immediately; retrieval on the current
            # turn still works because protected_tail covers very-recent
            # events even before they're embedded.
            if pending_embeddings:
                batch_size = int(self.config.get("embedding_batch_size") or config_module.DEFAULT_CONFIG["embedding_batch_size"])
                indexer = self.indexer
                def _embed_chunks(records: List[tuple], chunk: int):
                    try:
                        for i in range(0, len(records), chunk):
                            indexer.add_embeddings_batch(records[i:i + chunk])
                    except Exception as e:
                        logger.warning(f"Background embed batch failed: {e}")
                try:
                    self._embed_executor.submit(_embed_chunks, pending_embeddings, batch_size)
                except Exception as e:
                    # Executor shut down or rejected — fall back to inline
                    # batch so we don't lose the work.
                    logger.warning(f"Embed executor unavailable, doing inline batch: {e}")
                    _embed_chunks(pending_embeddings, batch_size)

            # Save state to DB (A4: execution_state + state_history written
            # atomically in one transaction so they cannot diverge on crash).
            # Done BEFORE the pass-through guard so ingest mutations survive
            # a pass-through return.
            if self._event_id_nonce:
                self._current_state["_event_id_nonce"] = self._event_id_nonce
            self.store.commit_state(self.session_id, self._current_state)

        if not assemble:
            return messages

        # Persist only conversation history; request-only prefill and hook
        # additions must still survive prompt assembly.
        request_prefix = []
        conversation_ref = [m for m in messages if (m or {}).get("role") != "system"]
        if request_tail is not None:
            history_length = sum(m.get("role") != "system" for m in messages)
            prefix_length = max(0, len(request_tail) - history_length)
            request_prefix = request_tail[:prefix_length]
            messages = request_tail[prefix_length:] if prefix_length else request_tail

        if self.config.get("assembly_mode") == "sawtooth":
            if self._resume_context_fill_pending:
                self.sawtooth.mark_resume()
                self._resume_context_fill_pending = False
            self._maybe_enrich(segment_changed_this_turn)
            current = ""
            for msg in reversed(messages):
                if msg.get("role") == "user" and isinstance(msg.get("content"), str) and msg["content"].strip():
                    current = msg["content"].strip()
                    break
            selected = self.sawtooth.select(
                host_messages=messages, conversation=conversation_ref, request_prefix=request_prefix,
                system_prompt=system_prompt_override, current_user_message=current,
                native_request_path=caller in ("select_context", "prepare_request_messages"),
                caller=caller)
            if selected is None:
                return request_tail if request_tail is not None else messages
            if selected is not False:
                return selected
            # False: sawtooth config invalid (logged) — fall back to legacy assembly.

        # ---
        # 1.5. Pass-through guard: if the incoming buffer is below the budget,
        # we don't need to rewrite anything. Returning `messages` as-is keeps
        # Hermes' session lineage stable (it rotates session_id whenever
        # compress() returns and any divergence is treated as compression).
        # We've already ingested + indexed above, so retrieval/recall on later
        # turns still benefits from this turn's content.
        #
        # Use the LARGER of:
        #   (a) content-only token estimate (messages body)
        #   (b) current_tokens reported by Hermes (includes system prompt,
        #       tool schemas, reasoning — the real payload sent to the LLM)
        # If either exceeds budget, we MUST assemble (cut the tail).
        # ---
        try:
            content_tokens = sum(
                self.prompt_builder.count_message_tokens(m)
                for m in [*request_prefix, *messages]
            )
        except Exception:
            content_tokens = 0
        # G: remember content estimate so the next update_from_response can
        # compute observed overhead = real_prompt_tokens - this estimate.
        self._last_content_estimate = content_tokens
        # G: pass-through guard must factor in overhead that content_tokens
        # cannot see — system prompt, tool schemas, tool_call/tool_output
        # JSON wrappers, reasoning. Hermes' current_tokens estimate also
        # misses some of this (its preflight is computed before the final
        # call adds wrappers), so we add the empirically-observed delta
        # from update_from_response on top.
        visible_system_tokens = self.prompt_builder.tokenizer(system_prompt_override or "")
        effective_tokens = (max(content_tokens, current_tokens or 0)
                            + max(self._observed_prompt_overhead, visible_system_tokens))

        # Enrichment: collect any finished bg future + maybe submit a new one.
        # Cheap on the hot path (LLM call runs in a background executor); kept
        # below the pass-through computation so the decision itself never waits
        # on it. Runs in both branches so the trigger cadence stays consistent.
        self._maybe_enrich(segment_changed_this_turn)

        # H: resume context-fill — on the first turn after a session is
        # resumed (process restart, /resume, drift-RESUME), skip the
        # pass-through shortcut even when the buffer is small. The LLM
        # needs to see retrieved context from the accumulated events;
        # pass-through would feed it only the new user message.
        if self._resume_context_fill_pending:
            logger.info(
                f"Resume context-fill: forcing assembly for first post-resume turn "
                f"(content={content_tokens}, overhead={self._observed_prompt_overhead}, "
                f"effective={effective_tokens}, budget={self._budget_tokens})."
            )
        elif effective_tokens < self._budget_tokens:
            logger.info(
                f"Pass-through: content={content_tokens}, current={current_tokens}, "
                f"overhead={self._observed_prompt_overhead}, "
                f"effective={effective_tokens} < budget={self._budget_tokens} "
                f"— returning original messages ({len(messages)}) without assembly."
            )
            passthrough = request_tail if request_tail is not None else messages
            self._last_call_mode = "pass"
            # The wrapper turns this into None, so the host sends its own
            # request: system prompt + these messages. Trace that request.
            host_request = ([{"role": "system", "content": system_prompt_override}]
                            if system_prompt_override is not None else []) + list(passthrough)
            self._log_call_composition("pass", host_request, effective_tokens)
            return passthrough
        else:
            logger.info(
                f"Assembly needed: content={content_tokens}, current={current_tokens}, "
                f"overhead={self._observed_prompt_overhead}, "
                f"effective={effective_tokens} >= budget={self._budget_tokens} "
                f"— assembling context."
            )

        # ---
        # 2. Context Assembly (outside lock — read-only)
        # ---
        current_user_message = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = str(msg.get("content", ""))
                # Skip our own [RETRIEVED CONTEXT] envelopes — they are not the
                # real user turn, just the retrieval block we emitted previously.
                stripped = router._RETRIEVED_PREFIX_RE.sub("", content).strip()
                if stripped:
                    current_user_message = stripped
                    break

        self.context_router.begin_turn()
        router_result, deduped_candidates, protected_ids = self._gather_retrieval(current_user_message)

        # Protected tail: never include messages from BEFORE this session was
        # bound. Hermes does not truncate `messages` on /new — its history may
        # still hold pre-/new turns, which would leak into the prompt as
        # "current session content". We use _processed_msg_count as the proxy
        # for how many messages belong to this session: anything past the
        # cursor (or freshly ingested in this call) is ours; older content was
        # already in `messages` when we (re)bound and is foreign.
        protected_tail_turns = self.config.get("protected_tail_turns")
        # `_processed_msg_count` was just incremented by the loop above to the
        # current `len(messages)`; the FIRST message of the current binding
        # is at index `len(messages) - len(new_messages)` from this call OR
        # earlier ingestions accumulated under the same binding. Track the
        # binding origin separately so re-binds reset it.
        if not hasattr(self, "_binding_origin_idx"):
            self._binding_origin_idx = 0
        # If this call started with cursor=0 (fresh / drift / reset), origin
        # is "everything we just saw is ours" — but actually Hermes may have
        # delivered pre-existing messages too. Conservative: origin = first
        # index of the first user_message we ingested in THIS binding.
        own_messages = messages[self._binding_origin_idx:]
        # Pass ALL own messages — prompt_builder uses `protected_tail_turns`
        # as a FLOOR and will extend backwards into older turns to fill any
        # unused headroom. Slicing here would hide the older turns from it.
        recent_messages_for_prompt = own_messages

        # Measure the system prompt once (Hermes always passes it as the first
        # message). Without this, effective_budget == total_budget and the
        # collision check fires too late: the real prompt sent to the LLM is
        # `system + tools + content` (~37k tokens of overhead in observed runs).
        if self.prompt_builder.system_prompt_tokens == 0:
            system_prompt_text = system_prompt_override
            if system_prompt_text is None:
                sys_msgs = [m for m in messages if (m or {}).get("role") == "system"]
                if sys_msgs:
                    system_prompt_text = str(sys_msgs[0].get("content", ""))
            if system_prompt_text:
                sp_tokens = self.prompt_builder.tokenizer(system_prompt_text)
                # If Hermes also reports current_tokens, use the bigger of the
                # two — the gap between content_tokens and current_tokens is
                # the real overhead (system prompt + tool schemas + reasoning).
                if current_tokens and content_tokens:
                    overhead = max(0, int(current_tokens) - int(content_tokens))
                    sp_tokens = max(sp_tokens, overhead)
                if sp_tokens > 0:
                    self.prompt_builder.set_system_prompt_tokens(sp_tokens)
                    logger.info(f"system_prompt_tokens measured: {sp_tokens}")

        # B5: cross-session candidates from the bootstrap probe — rendered
        # once and then cleared so they don't repeat every turn.
        cross_session_payload = self._cross_session_candidates or None
        if cross_session_payload:
            self._cross_session_candidates = []
        latest_request_role = next(
            (
                (m or {}).get("role")
                for m in reversed(messages)
                if (m or {}).get("role") != "system"
            ),
            None,
        )
        append_current_user_message = latest_request_role == "user"
        if not append_current_user_message and current_user_message:
            logger.info(
                "Tool-continuation assembly: preserving request tail without "
                "re-appending the current user message."
            )
        build_kwargs = dict(
            execution_state=self._current_state,
            retrieved_candidates=deduped_candidates,
            recent_messages=recent_messages_for_prompt,
            current_user_message=current_user_message,
            append_current_user_message=append_current_user_message,
            request_prefix=request_prefix,
            goal_trail=self._build_goal_trail(),
            memory_access_hint=self._build_memory_access_hint(),
            checkpoint_block=self._consume_pending_checkpoint(),
            cross_session_candidates=cross_session_payload,
            system_prompt_override=system_prompt_override,
            lang=strings.prompt_lang(self.config),
        )
        final_messages = self.prompt_builder.build(**build_kwargs)

        # #11: dedup dropped candidates "because they are in the protected
        # tail", but the builder may have trimmed that tail afterwards. Any
        # such event that is no longer in the tail goes back to the retrieved
        # pool (one rebuild); whatever still does not fit is reported below.
        tail_dropped = [c for c in router_result.candidates_selected if c.event_id in protected_ids]
        tail_keys = self._tail_event_keys(final_messages) if tail_dropped else set()
        restored = [c for c in tail_dropped if (c.type, c.content or "") not in tail_keys]
        if restored:
            logger.info(f"Dedup recheck: {len(restored)} candidate(s) left the trimmed tail — restoring to retrieved")
            build_kwargs["retrieved_candidates"] = sorted(
                list(deduped_candidates) + restored, key=lambda x: (-x.score, x.event_id))
            final_messages = self.prompt_builder.build(**build_kwargs)
        loss_probe = self._loss_probe(
            pool=list(deduped_candidates) + tail_dropped, final_messages=final_messages,
            tail_dropped_ids={c.event_id for c in tail_dropped},
        )

        # Observability logging
        try:
            # Budget fields come from the messages actually returned (#12/#17);
            # the pre-dedup/pre-trim pools are kept separately under budget_pool.
            final_composition = self._compose(final_messages)
            zones = final_composition["zones"]
            budget_info = {
                "total": self._budget_tokens,
                "system_prompt": zones["system"],
                "execution_state": final_composition["system_blocks"].get("execution_state", 0),
                "protected_tail": zones["tail"] + zones["current"],
                "retrieved": zones["memory"],
            }
            budget_pool = {
                "own_messages": sum(self.prompt_builder.tokenizer(str(m.get("content", ""))) for m in recent_messages_for_prompt),
                "retrieved_candidates": sum(self.prompt_builder.tokenizer(str(c.content)) for c in router_result.candidates_selected),
            }
            self._last_call_mode = "assembled"
            self.observability.log_turn(
                session_id=self.session_id,
                segment_id=self.current_segment_id,
                intent=router_result.intent,
                signals=router_result.signals,
                query=router_result.query,
                candidates_retrieved=router_result.candidates_retrieved,
                candidates_selected=len(deduped_candidates),
                budget=budget_info,
                top_chunks=[{
                    "event_id": c.event_id,
                    "type": c.type,
                    "score": c.score,
                    "score_breakdown": {
                        "dependency": getattr(c, "dependency_bonus", 0.0),
                    },
                } for c in deduped_candidates[:5]],
                mode=getattr(router_result, "mode", "general"),
                extra={
                    "loss_probe": loss_probe,
                    "call_mode": "assembled",
                    "final_composition": final_composition,
                    "budget_pool": budget_pool,
                },
            )
        except Exception as e:
            logger.error(f"Observability logging failed: {e}")

        # H: assembly path completed — clear the resume context-fill flag
        # so subsequent turns can pass-through normally if the buffer is
        # small. Done after assembly succeeded; if we crashed earlier the
        # flag stays True and the next compress() will retry assembly.
        self._resume_context_fill_pending = False

        logger.info(f"Context assembled. Output messages: {len(final_messages)}")
        return final_messages

    def _anchor_user_snapshot(self, n: int,
                              before_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """FIX-1 query anchor: a bounded, session-scoped selection of the last
        `n` role=user events of the CURRENT session, chronological. Independent
        of the protected_tail window (a long agentic turn can push the recent
        user replies out of it) and of `recent_events` (which the classifier
        and dependency bonuses keep for themselves). Returns [] on failure --
        the anchor then degrades to the current message only.

        FIX-3: `before_id` bounds the window to the user events STRICTLY
        BEFORE the admitted occurrence (ingest order, rowid): a later
        host-generated synthetic continuation of the same logical turn is not
        a previous user reply and must not enter the anchor silently."""
        if n <= 0 or not self.session_id:
            return []
        sql = ("SELECT id, role, content FROM events"
               " WHERE session_id=? AND role='user'")
        params: List[Any] = [self.session_id]
        if before_id:
            sql += " AND rowid < (SELECT rowid FROM events WHERE id=?)"
            params.append(before_id)
        sql += " ORDER BY timestamp DESC, rowid DESC LIMIT ?"
        params.append(int(n))
        try:
            conn = self.store._get_connection()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        except Exception as e:
            logger.warning(f"Anchor snapshot query failed: {e}")
            return []
        return [{"id": r["id"], "role": r["role"], "content": r["content"] or ""}
                for r in reversed(rows)]

    def _anchor_pin_matches_trusted_turn(self) -> bool:
        """FIX-4: the anchor pin is strictly a TRUSTED-producer field -- it may
        be pinned only while the active native occurrence IS the captured
        trusted turn (the incoming uid equals the trusted TurnContext's
        durable uid). A UID-less native turn (no trusted admission) never
        pins, so its gather resolves identity through the live active-turn
        tracking instead of a stale pin."""
        if self._trusted_turn is None:
            return False
        uid = self._last_native_turn_uid
        return isinstance(uid, str) and uid == self._trusted_turn[0].durable_uid

    def _anchor_current_event_id(self) -> Optional[str]:
        """FIX-1 anchor identity: the stored id of the CURRENT user message
        when its turn is already ingested (post-ingest stage) -- the newest
        user event of the session that belongs to the active native turn
        (`_active_turn_event_ids`, populated during ingest). None = identity
        unknown (pre-ingest speculative gather or untracked turn): callers
        must NOT dedup by text in that case."""
        if not self.session_id or not self._active_turn_event_ids:
            return None
        try:
            ids = sorted(self._active_turn_event_ids)
            conn = self.store._get_connection()
            try:
                row = conn.execute(
                    "SELECT id FROM events WHERE session_id=? AND role='user'"
                    " AND id IN (" + ",".join("?" for _ in ids) + ")"
                    " ORDER BY timestamp DESC, rowid DESC LIMIT 1",
                    (self.session_id, *ids)).fetchone()
            finally:
                conn.close()
        except Exception as e:
            logger.warning(f"Anchor identity query failed: {e}")
            return None
        return row["id"] if row else None

    def _gather_retrieval(self, current_user_message: str, *,
                          skip_tail_dedup: bool = False,
                          fresh_ledger_ids: Optional[set] = None,
                          anchor_current_event_id: Optional[str] = None):
        """Retrieval stage shared by legacy assembly and sawtooth rebuilds: bootstrap
        cross-session probe, router, dedup against the recent tail, fallbacks.

        Returns (router_result, deduped_candidates, protected_ids).

        WEFTCTX-07 `skip_tail_dedup`: the speculative gather runs at admission,
        when the protected-tail window is one turn stale (the current turn is
        not ingested yet) -- the raw candidates are kept and the tail exclusion
        is re-applied at publish time against the committed-head window
        (`_publish_prepared`), preserving the post-commit-job semantics.

        BUGFIX prefetch-thin-pool: the fallback triggers (`too_few`/`too_thin`/
        `still_thin`) measure the EFFECTIVE FRESH pool -- candidates minus the
        protected tail and, when the P1 callers pass `fresh_ledger_ids`
        (sawtooth `_fresh_hint_event_ids`: the event IDs of the ACTIVE cycle
        ledger), minus those ledger IDs too. Visible tail/ledger candidates
        must not make a thin fresh pool look thick and suppress the
        wide/clean-query refill (with `skip_tail_dedup=True` they used to
        inflate the pool the triggers counted). The legacy caller (the
        compress assembly below) passes NO hint -- its evaluation stays
        pool-based, unchanged. The hint NEVER filters the returned
        `deduped_candidates` nor the `seen_ids` of the fallback passes: it is
        a decision hint only; the publish-time filters stay authoritative."""
        # B5: bootstrap cross-session probe. On the first ingest of a new
        # session, run a global semantic search using the first user message.
        # Results surface via [CROSS-SESSION CANDIDATES] so the LLM sees
        # potentially relevant past sessions without having to call
        # context_search itself. Done once per session; the embedding circuit
        # breaker (A10) still applies — if open, search_global returns nothing.
        if (
            not self._bootstrap_probe_done
            and self.config.get("bootstrap_probe_enabled")
            and current_user_message
            and self.session_id
        ):
            try:
                own_event_count = self.store.count_events(self.session_id)
            except Exception:
                own_event_count = 0
            first_turn_threshold = int(self.config.get("protected_tail_turns") or 0)
            if 0 < own_event_count <= max(1, first_turn_threshold):
                self._bootstrap_probe_done = True
                try:
                    probe_k = int(self.config.get("bootstrap_probe_k") or config_module.DEFAULT_CONFIG["bootstrap_probe_k"])
                    isolated = config_module.agent_settings(self.config, self.agent)["read"] == "isolated"
                    cross = self.indexer.search_global(
                        current_user_message, top_k=probe_k,
                        **({"agents": [self.agent]} if isolated else {}),
                    ) or []
                    cross = [
                        r for r in cross
                        if r.get("session_id") and r["session_id"] != self.session_id
                    ]
                    self._cross_session_candidates = cross
                    if cross:
                        logger.info(
                            f"Bootstrap probe: found {len(cross)} cross-session "
                            f"candidates for new session {self.session_id}"
                        )
                except Exception as e:
                    logger.warning(f"Bootstrap probe failed: {e}")

        recent_events_db = self.store.get_recent_events(self.session_id, limit=self.config.get("protected_tail_turns"))

        # FIX-1 anchor snapshot: ONE bounded selection of the last user events
        # per gather, shared by the primary/wide/clean passes. Taken only when
        # the anchor is actually used (weighted main pass, or the clean-query
        # fallback which builds its query from the anchor); the legacy main
        # path (w=0 AND N=0) does not query history at all. The current
        # message's own event is excluded by IDENTITY when known (post-ingest
        # stage) -- never by text: an older event equal by text is a real
        # prior utterance.
        anchor_n = int(self.config.get("query_anchor_user_messages") or 0)
        anchor_weight = float(self.config.get("query_user_weight") or 0.0)
        anchor_events = None
        if anchor_n > 0 and (anchor_weight > 0.0
                             or bool(self.config.get("fallback_clean_query_enabled"))):
            # FIX-2/FIX-3: identity resolution FIRST -- the producer's pinned
            # admitted-occurrence id wins; the live active-turn tracking is
            # the in-request fallback; unknown identity -> no bound (never a
            # text match, never another turn's newest event). The snapshot
            # keeps only the user events strictly BEFORE the occurrence: the
            # occurrence itself and any later continuation of the same
            # logical turn stay out of the previous anchor.
            current_id = (anchor_current_event_id
                          or self._trusted_turn_anchor_event_id
                          or self._anchor_current_event_id())
            anchor_events = self._anchor_user_snapshot(anchor_n, before_id=current_id)

        router_input = router.RouterInput(
            message=current_user_message,
            execution_state=self._current_state,
            segment_id=self.current_segment_id,
            recent_events=recent_events_db,
            token_budget=self._budget_tokens,
            session_id=self.session_id,
            anchor_events=anchor_events,
        )

        router_result = self.context_router.run(router_input)

        # Dedup: drop retrieved candidates that are already in protected tail
        # (otherwise the same event appears twice — once as RETRIEVED CONTEXT,
        # once in the recent turns).
        protected_ids = {ev.get("id") for ev in (recent_events_db or []) if ev.get("id")}
        if skip_tail_dedup:
            deduped_candidates = list(router_result.candidates_selected)
        else:
            deduped_candidates = [c for c in router_result.candidates_selected
                                  if c.event_id not in protected_ids]
            if len(deduped_candidates) != len(router_result.candidates_selected):
                logger.info(
                    f"Dedup: dropped {len(router_result.candidates_selected) - len(deduped_candidates)} "
                    f"candidates already in protected tail"
                )

        # Post-dedup fallback: if the fresh pool is thin (KNN returned mostly
        # the same events that already sit in protected tail or in the current
        # cycle context — typical right after RESUME-ingest, when the current
        # segment is tiny), do another router pass that explicitly searches
        # across the whole session and union the results. Without this the
        # retrieved block degrades to 1–4 chunks instead of the configured
        # ~30% of the budget.
        fresh_exclude = protected_ids
        if fresh_ledger_ids:
            fresh_exclude = protected_ids | set(fresh_ledger_ids)
        fresh_candidates = [c for c in router_result.candidates_selected
                            if c.event_id not in fresh_exclude]

        def _fresh_tokens(cands):
            return (sum(self.prompt_builder.tokenizer(str(c.content or ""))
                        for c in cands) if cands else 0)

        min_candidates = int(self.config.get("router_min_candidates") or 0)
        retrieved_budget_ratio = float(self.config.get("retrieved_budget_ratio"))
        retrieved_budget_estimate = int(self._budget_tokens * retrieved_budget_ratio)
        fresh_token_estimate = _fresh_tokens(fresh_candidates)
        # Dot FIX-1: unambiguous per-stage counters for the diagnostics line
        # (initial / post-wide / post-clean; None = the stage did not run).
        initial_fresh_refs, initial_fresh_tokens = len(fresh_candidates), fresh_token_estimate
        post_wide_fresh_refs = post_wide_fresh_tokens = None
        post_clean_fresh_refs = post_clean_fresh_tokens = None
        too_few = min_candidates > 0 and len(fresh_candidates) < min_candidates
        too_thin = (
            retrieved_budget_estimate > 0
            and fresh_token_estimate < int(
                retrieved_budget_estimate * self.config.get("fallback_thin_pool_ratio"))
        )
        fallback_wide_triggered = False
        fallback_clean_query_triggered = False
        if (self.config.get("fallback_wide_segment_enabled")
                and (too_few or too_thin) and self.current_segment_id != "all"):
            fallback_wide_triggered = True
            logger.info(
                f"Dedup-fallback: fresh pool too thin (fresh_n={len(fresh_candidates)}, "
                f"fresh_tokens={fresh_token_estimate}, "
                f"budget≈{retrieved_budget_estimate}) — "
                f"retrying router across all segments of session {self.session_id}."
            )
            wide_input = router.RouterInput(
                message=current_user_message,
                execution_state=self._current_state,
                segment_id="all",
                recent_events=recent_events_db,
                token_budget=self._budget_tokens,
                session_id=self.session_id,
                anchor_events=anchor_events,
            )
            try:
                wide_result = self.context_router.run(wide_input)
                seen_ids = {c.event_id for c in deduped_candidates} | protected_ids
                added = [c for c in wide_result.candidates_selected
                         if c.event_id not in seen_ids]
                if added:
                    deduped_candidates = list(deduped_candidates) + added
                    deduped_candidates.sort(key=lambda x: (-x.score, x.event_id))
                    logger.info(
                        f"Dedup-fallback: +{len(added)} cross-segment candidates "
                        f"(total {len(deduped_candidates)})"
                    )
                # recount fresh over the UNION pool (not the initial
                # router_result) -- the still_thin trigger and the diagnostics
                # read this ONE recount.
                fresh_candidates = [c for c in deduped_candidates
                                    if c.event_id not in fresh_exclude]
                fresh_token_estimate = _fresh_tokens(fresh_candidates)
                post_wide_fresh_refs = len(fresh_candidates)
                post_wide_fresh_tokens = fresh_token_estimate
            except Exception as e:
                logger.warning(f"Dedup-fallback: wide router pass failed: {e}")

        # Clean-query fallback: when state.goal is from an OLD turn (the
        # user moved on but we haven't re-enriched yet), `router._build_query`
        # concatenates `goal + current_step + msg` and the search drifts
        # toward the stale goal — KNN returns the intersection of two
        # unrelated topics, which is small. If retrieved is still thin
        # AFTER the wide-segment pass, run ONE more router pass with the
        # anchor_only flag: the query is built from the user anchor only
        # (last `query_anchor_user_messages` user messages, or the current
        # message when N=0) and goes through the FULL pipeline — relevance
        # gate, scoring, reranker, dedup. No direct indexer.search around
        # the gate. (fresh_token_estimate is already current here: the wide
        # block's recount, or the initial -- no third tokenization pass.)
        still_thin = (
            retrieved_budget_estimate > 0
            and fresh_token_estimate < int(
                retrieved_budget_estimate * self.config.get("fallback_still_thin_ratio"))
            and bool(current_user_message)
            and self.config.get("fallback_clean_query_enabled")
        )
        if still_thin:
            fallback_clean_query_triggered = True
            logger.info(
                f"Clean-query fallback: fresh pool still thin "
                f"(fresh_tokens={fresh_token_estimate} / budget≈{retrieved_budget_estimate}) — "
                f"retrying through the normal pipeline with the user anchor only."
            )
            try:
                clean_input = router.RouterInput(
                    message=current_user_message,
                    execution_state=self._current_state,
                    segment_id="all",
                    recent_events=recent_events_db,
                    token_budget=self._budget_tokens,
                    session_id=self.session_id,
                    anchor_only=True,
                    anchor_events=anchor_events,
                )
                clean_result = self.context_router.run(clean_input)
                seen_ids = {c.event_id for c in deduped_candidates} | protected_ids
                added: List[router.RetrievalCandidate] = [
                    c for c in clean_result.candidates_selected
                    if c.event_id not in seen_ids
                ]
                if added:
                    deduped_candidates = list(deduped_candidates) + added
                    deduped_candidates.sort(key=lambda x: (-x.score, x.event_id))
                    logger.info(
                        f"Clean-query fallback: +{len(added)} candidates "
                        f"(total {len(deduped_candidates)})"
                    )
                    fresh_candidates = [c for c in deduped_candidates
                                        if c.event_id not in fresh_exclude]
                    fresh_token_estimate = _fresh_tokens(fresh_candidates)
                    post_clean_fresh_refs = len(fresh_candidates)
                    post_clean_fresh_tokens = fresh_token_estimate
            except Exception as e:
                logger.warning(f"Clean-query fallback failed: {e}")

        if self.config.get("recall_dedup_same_text") and deduped_candidates:
            before = len(deduped_candidates)
            deduped_candidates = router.dedup_same_text(deduped_candidates)
            if len(deduped_candidates) != before:
                logger.info(f"Same-text dedup: {before} -> {len(deduped_candidates)} candidates")

        # BUGFIX prefetch-thin-pool: compact pool diagnostics (no texts, no ID
        # dumps). Dot FIX-1: the per-stage counters are unambiguous --
        # initial / post-wide / post-clean are separate fields ('-' = the
        # stage did not run); the wide columns carry the values the
        # still_thin trigger actually read.
        logger.info(
            f"Retrieval pool: candidate_refs_total={len(router_result.candidates_selected)}, "
            f"fresh_refs={initial_fresh_refs}, fresh_tokens={initial_fresh_tokens}, "
            f"fresh_refs_post_wide={'-' if post_wide_fresh_refs is None else post_wide_fresh_refs}, "
            f"fresh_tokens_post_wide={'-' if post_wide_fresh_tokens is None else post_wide_fresh_tokens}, "
            f"fresh_refs_post_clean={'-' if post_clean_fresh_refs is None else post_clean_fresh_refs}, "
            f"fresh_tokens_post_clean={'-' if post_clean_fresh_tokens is None else post_clean_fresh_tokens}, "
            f"budget≈{retrieved_budget_estimate}, "
            f"fallback_wide_triggered={fallback_wide_triggered}, "
            f"fallback_clean_query_triggered={fallback_clean_query_triggered}"
        )
        return router_result, deduped_candidates, protected_ids

    def _record_graph_edges(self, ev: Dict, event_id: str):
        """Match parallel calls by provider ID; legacy calls use FIFO."""
        call_id = ev.get("tool_call_id")
        if ev["type"] == "tool_call":
            if call_id:
                self._pending_tool_calls[call_id] = event_id
            else:
                self._legacy_tool_calls.append(event_id)
        elif ev["type"] == "tool_output":
            source = self._pending_tool_calls.pop(call_id, None) if call_id else (
                self._legacy_tool_calls.pop(0) if self._legacy_tool_calls else None)
            if source:
                self.graph.add_edge(source, event_id, "tool_output", self.session_id)
            else:
                logger.warning("Tool output has no matching pending call (session=%s)", self.session_id)
            self._last_tool_outputs.append(event_id)
        elif ev["type"] == "assistant_message":
            for source in self._last_tool_outputs:
                self.graph.add_edge(source, event_id, "decision", self.session_id)
            self._last_tool_outputs.clear()

    def _reset_derived_state(self) -> None:
        """REQ-11-12: the topic changed (new segment) — reset the derived
        part of the execution state so it cannot freeze on the old topic:
        a derived goal, enrichment decisions (and their summary), derived
        entries of the decision stack, active_entities and topic_tags.

        Preserved: the explicit goal/plan (set_plan), session/turn identity,
        turn counters and open tool pairs (they live outside this state and
        are session-scoped, so a segment cut never touches them)."""
        state = self._current_state
        if state.get("_goal_source") != "explicit":
            state["goal"] = ""
            state["_goal_source"] = None
        stack = state.get("decision_stack") or []
        state["decision_stack"] = [
            entry for entry in stack
            if isinstance(entry, dict) and entry.get("source") == "explicit"
        ]
        state["active_entities"] = []
        enrichment_block = state.get("enrichment") or {}
        enrichment_block["topic_tags"] = []
        enrichment_block["decision_summary"] = None
        state["enrichment"] = enrichment_block
        logger.info(
            f"Execution state: derived part reset on topic change "
            f"(segment={state.get('segment_id')!r})"
        )

    def _update_state_from_event(self, ev: Dict, event_id: str):
        """Deterministic state update from event (Component 3)."""
        if ev["type"] == "user_message":
            self._current_state["segment_id"] = ev["segment_id"]
            # Fix A: increment turn_count on every ingested user_message so
            # the live state reflects actual conversation depth even when
            # Hermes doesn't call update_from_response (observed in prod:
            # 6 user_messages in events but turn_count stuck at 2). The
            # update_from_response hook stays in place as an additional
            # signal — both paths increment but only one is guaranteed.
            content = ev.get("content", "").strip()
            if content:
                self._current_state["turn_count"] = (
                    int(self._current_state.get("turn_count") or 0) + 1
                )
                # REQ-11-13: the goal is source-aware. An explicit goal
                # (set_plan) is never overwritten by a derived signal. A
                # derived signal (user message) fills the goal while it is
                # empty — including right after a topic-change reset
                # (REQ-11-12), which is what un-freezes the goal on a new
                # topic instead of keeping the old one forever.
                if not self._current_state.get("goal"):
                    self._current_state["goal"] = content[:500]
                    self._current_state["_goal_source"] = "derived"
                # Always update current_step with latest user intent
                self._current_state["current_step"] = content[:300]
        elif ev["type"] == "tool_call":
            self._current_state["last_tool"] = ev["tool_name"]
            self._tool_calls_since_enrichment += 1
        elif ev["type"] == "tool_output":
            content = ev["content"]
            if content:
                summary = content[:100] + "..." if len(content) > 100 else content
                self._current_state["last_tool_output_summary"] = summary
        elif ev["type"] == "assistant_message":
            content = ev.get("content", "")
            if content:
                self._current_state["current_step"] = content[:200]

    @_serialize_engine
    def on_session_start(self, session_id: str, **kwargs) -> None:
        """Decide inheritance strictly from Hermes-supplied kwargs.

        Hermes calls this hook in three cases:
          * compression rollover — kwargs has boundary_reason="compression" and
            old_session_id=<previous>. We reassign the accumulated tail to the
            new session id, keep current_segment_id and execution state.
          * /new or /reset — kwargs has no boundary_reason. We start a clean
            session: empty state, fresh segment, cursor reset.
          * first start of a process — kwargs empty, no previous session bound.
            Same as the /new path.

        Spec note: previously this engine self-rolled on every compress() by
        setting _pending_compression=True. That created a session-rotation loop
        where every turn produced a new session_id and re-ingested the entire
        history under the new id. The flag is gone now — only Hermes can
        declare a boundary.
        """
        self._native_request_cache = None
        self._replay_pending = True
        self._resume_replay_pending = False
        boundary_reason = str(kwargs.get("boundary_reason") or "")
        if boundary_reason != "compression":
            self._clear_active_turn()
            self._last_native_turn_uid = None
        old_session_id = str(kwargs.get("old_session_id") or "")
        previous_session_id = self.session_id
        interface = kwargs.get("platform", "unknown")
        self._session_meta = {
            "interface": kwargs.get("platform") or None,
            "agent": kwargs.get("agent") or (None if self.agent == "hermes" else self.agent),
            "cwd": kwargs.get("cwd") or None,
            "host_meta": kwargs.get("host_meta") or None,
        }
        # A5: cache for compress() fallback if hermes_logging thread-local is
        # missing. Set early so even an early return path leaves a usable hint.
        self._pending_session_id = session_id
        logger.info(
            f"on_session_start: session_id={session_id} "
            f"boundary_reason={boundary_reason!r} old_session_id={old_session_id!r} "
            f"previous_session_id={previous_session_id!r}"
        )

        # Case A: Hermes-driven compression rollover. Always carry the tail
        # over — Hermes' compression threshold is independent of the
        # plugin's budget, so the old "skip if compress() just did
        # pass-through" optimisation produced orphan sessions in the wild
        # (see tests/diagnostic/reproduce_lineage_loss.py, scenarios B and
        # E). Trust Hermes when it says "this is a compression boundary".
        if boundary_reason == "compression" and old_session_id and old_session_id != session_id:
            # If we missed an intermediate transition (previous_session_id
            # diverged from old_session_id), our events still live under
            # previous_session_id. Reassign that tail too so it isn't
            # orphaned. This was the root of the "0 rows moved" anomaly
            # observed at 06:51:25 in agent.log on 2026-05-08.
            if previous_session_id and previous_session_id not in (old_session_id, session_id):
                try:
                    moved_prev = self.store.reassign_session(previous_session_id, session_id, interface=interface)
                    logger.info(
                        f"Compression boundary (catch-up): {previous_session_id} -> {session_id}, "
                        f"{moved_prev} rows moved"
                    )
                except Exception as e:
                    logger.error(f"Compression catch-up reassign failed: {e}")
                    raise
            try:
                moved = self.store.reassign_session(old_session_id, session_id, interface=interface)
                logger.info(
                    f"Compression boundary: {old_session_id} -> {session_id}, {moved} rows moved"
                )
            except Exception as e:
                logger.error(f"Compression boundary reassign failed: {e}")
                raise
            self.session_id = session_id
            # Sessions row for `session_id` is now created atomically inside
            # reassign_session() (A1) — no separate create_session() call
            # needed.
            # current_segment_id rebased inside reassign_session via REPLACE on
            # segment_id strings, so the in-memory pointer must follow:
            rebased_segment = self.current_segment_id
            if isinstance(rebased_segment, str) and old_session_id in rebased_segment:
                rebased_segment = rebased_segment.replace(old_session_id, session_id)
            saved_rebound_state = self.store.load_state(session_id)
            if saved_rebound_state and saved_rebound_state.get("segment_id"):
                rebased_segment = saved_rebound_state["segment_id"]
            self.current_segment_id = rebased_segment
            self._current_state["session_id"] = session_id
            self._current_state["segment_id"] = self.current_segment_id
            # Hermes will hand us already-compacted messages from this point;
            # reset the cursor so the next compress() ingests them as new.
            # The shrink-detection branch in compress() handles the size diff.
            self._processed_msg_count = 0
            # Compression carries over events but the protected tail of
            # `messages` is the freshly compacted view from Hermes — those
            # are legitimately ours, so allow tail from index 0.
            self._binding_origin_idx = 0
            return

        # Case B: /new, /reset, or first start. Clean slate, no carry-over.
        # ... UNLESS this session_id already exists in our DB — that means
        # Hermes is RESUMING an existing session after a gateway restart and
        # the buffer it'll hand us in compress() is the legitimate tail of
        # that conversation, not pre-/new garbage. Distinguish by querying
        # the sessions table.
        existing_status = None
        try:
            existing_status = self.store.session_exists(session_id)
        except Exception as e:
            logger.warning(f"on_session_start: session_exists check failed: {e}")

        if existing_status is not None:
            # RESUME path: rejoin the existing session.
            self._resume_replay_pending = True
            self._event_id_nonce = None
            self.session_id = session_id
            try:
                self.store.reactivate_session(session_id)
            except Exception as e:
                logger.warning(f"on_session_start: reactivate failed: {e}")
            last_seg = None
            try:
                last_seg = self.store.latest_segment_id(session_id)
            except Exception as e:
                logger.warning(f"on_session_start: latest_segment_id failed: {e}")
            self.current_segment_id = last_seg or f"seg_{session_id}_1"
            saved_state = None
            try:
                saved_state = self.store.load_state(session_id)
            except Exception as e:
                logger.warning(f"on_session_start: load_state failed: {e}")
            if saved_state:
                self._current_state = saved_state
                self._current_state["session_id"] = session_id
                self._current_state["segment_id"] = self.current_segment_id
                state_source = "execution_state"
            else:
                # A3: state may have been lost if the process died between
                # add_event (committed) and save_state (not). If state_history
                # has at least one snapshot, recover goal/current_step/intent
                # from there; otherwise fall back to a default.
                recovered = None
                if last_seg is not None:
                    recovered = self._recover_state_from_history(session_id, self.current_segment_id)
                if recovered:
                    self._current_state = recovered
                    state_source = "state_history"
                else:
                    self._current_state = self._make_default_state(session_id, self.current_segment_id)
                    state_source = "default"
            self._event_id_nonce = self._current_state.get("_event_id_nonce")
            # The whole `messages` buffer Hermes will pass next is legitimate
            # tail; ingest from index 0 with deterministic IDs (dedupes on
            # re-write).
            self._processed_msg_count = 0
            self._binding_origin_idx = 0
            self._last_enrichment_turn = -1
            self._drop_pending_enrichment("on_session_start RESUME")
            # B5: this is a resume, not a new session — suppress the
            # bootstrap probe so we don't surface cross-session candidates
            # that the user already knows about.
            self._bootstrap_probe_done = True
            self._cross_session_candidates = []
            # H: force the next compress() through assembly so the prompt
            # actually includes retrieved context from the DB; otherwise
            # a small post-restart buffer triggers pass-through and the
            # LLM sees only the new user message.
            try:
                if self.store.count_events(session_id) > 0:
                    self._resume_context_fill_pending = True
            except Exception:
                self._resume_context_fill_pending = True
            logger.info(
                f"Session RESUMED: {session_id} (was status={existing_status!r}, "
                f"segment={self.current_segment_id}, state_source={state_source})"
            )
            return

        self.session_id = session_id
        self._event_id_nonce = None
        # Lazy session row (A0): no INSERT into `sessions` here — the row is
        # materialized inside add_event() when a real event arrives. This
        # prevents phantom sessions when the process dies before the first
        # message is processed.
        self.current_segment_id = f"seg_{session_id}_1"
        # B5: fresh session — let the bootstrap probe run on the first user
        # message.
        self._bootstrap_probe_done = False
        self._cross_session_candidates = []
        # Sentinel: pin binding origin on the next compress() call so we
        # ignore any messages Hermes may still be carrying in its history
        # buffer from before /new.
        self._processed_msg_count = -1
        self._binding_origin_idx = -1
        self._current_state = {
            "schema_version": 1, "session_id": session_id, "segment_id": self.current_segment_id,
            "goal": "", "_goal_source": None, "current_step": "", "open_loops": [], "last_tool": None,
            "last_tool_output_summary": None, "decision_stack": [], "active_entities": [],
            "turn_count": 0,
            "enrichment": {"decision_summary": None, "intent_label": None, "topic_tags": []}
        }
        self._last_enrichment_turn = -1
        self._drop_pending_enrichment("on_session_start fresh")
        logger.info(f"Session started fresh: {session_id} on {interface}")

    @_serialize_engine
    def on_session_end(self, session_id: str, messages: List[Dict[str, Any]]) -> None:
        self._native_request_cache = None
        logger.info(f"Session ended: {session_id}")
        if session_id == self.session_id:
            self._clear_active_turn()
            self._last_native_turn_uid = None
            # Session end is NOT a durable-success signal (REQ-05-21): no
            # prepare-job here -- the trusted per-turn state simply dies.
            self._clear_trusted_state()
        conn = self.store._get_connection()
        conn.execute("UPDATE sessions SET status='closed' WHERE session_id=?", (session_id,))
        conn.commit()
        conn.close()

    @_serialize_engine
    def on_session_reset(self) -> None:
        """Hermes invokes this from cli.reset_session_state() on /new and /reset.

        At this point Hermes has ALREADY assigned self.agent.session_id to the
        new id (cli.py:5249), but our plugin is still bound to the previous
        session_id. Hermes does NOT call on_session_start for this path —
        only the LCM-style hook in build_system_prompt fires, and only on
        first-prompt construction. So we cannot rely on on_session_start to
        repair state.

        Strategy: drop our binding entirely (session_id=None, fresh state,
        cursor=0). The very next compress() will refuse to ingest until a
        proper on_session_start binds us — which the build_system_prompt
        hook does for fresh sessions.
        """
        self._native_request_cache = None
        self._resume_replay_pending = False
        self._event_id_nonce = None
        base_reset = getattr(super(), "on_session_reset", None)
        if callable(base_reset):
            base_reset()  # host base class (e.g. Hermes ContextEngine) resets its counters
        else:
            self.last_prompt_tokens = self.last_completion_tokens = self.last_total_tokens = 0
            self.compression_count = 0
        previous = self.session_id
        self._clear_active_turn()
        self._last_native_turn_uid = None
        self._clear_trusted_state()
        logger.info(f"on_session_reset: clearing in-memory binding (was session_id={previous!r})")
        self.session_id = None
        self.sawtooth.reset()
        self.current_segment_id = "seg_unbound"
        self._processed_msg_count = 0
        self._pending_session_id = None
        # B5: clear bootstrap probe flags so the next fresh session can probe.
        self._bootstrap_probe_done = False
        self._cross_session_candidates = []
        self._current_state = self._make_default_state(None, None)
        self._last_enrichment_turn = -1
        self._drop_pending_enrichment("on_session_reset")
        # A6: mark previous session 'closed' if it was still active in the DB,
        # also bump last_active so the row reflects when /reset happened
        # (otherwise stale `last_active` confuses any cross-session "last
        # touched" lookup).
        if previous:
            try:
                import datetime as _dt
                now_iso = _dt.datetime.now(tz=_dt.timezone.utc).isoformat()
                conn = self.store._get_connection()
                conn.execute(
                    "UPDATE sessions SET status='closed', last_active=? "
                    "WHERE session_id=? AND status='active'",
                    (now_iso, previous),
                )
                conn.commit()
                conn.close()
            except Exception as e:
                logger.warning(f"on_session_reset: failed to close previous session {previous}: {e}")

    def get_status(self) -> Dict[str, Any]:
        base_status = getattr(super(), "get_status", None)
        if callable(base_status):
            status = base_status()
        else:
            last_prompt = max(self.last_prompt_tokens, 0)
            status = {
                "last_prompt_tokens": last_prompt,
                "threshold_tokens": self.threshold_tokens,
                "context_length": self.context_length,
                "usage_percent": min(100, last_prompt / self.context_length * 100) if self.context_length else 0,
                "compression_count": self.compression_count,
            }
        status["engine_name"] = self.name
        status["db_path"] = self.store.db_path
        status["budget_overflow"] = getattr(self, "_last_budget_overflow", None)
        return status

    def bind_session_state(self, session_db=None, session_id="", *, persistence=None):
        """Repair legacy schemas and refresh memory guidance in host tool pins.

        Signature follows the Hermes 0.23.6 contract
        (agent/context_compressor.py: positional session_db/session_id,
        keyword-only persistence); persistence is accepted and ignored.
        """
        if session_db is None or not session_id:
            return
        getter = getattr(session_db, "get_session", None)
        setter = getattr(session_db, "update_session_tool_names", None)
        if not callable(getter) or not callable(setter):
            return
        row = getter(session_id) or {}
        try:
            pin = json.loads(row.get("tool_names") or "null")
        except (TypeError, ValueError):
            return
        if not isinstance(pin, dict) or not isinstance(pin.get("tools"), list):
            return
        schemas = {s["name"]: s for s in self.get_tool_schemas()}
        changed = False
        for tool in pin["tools"]:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or fn["name"] not in schemas:
                continue
            current = schemas[fn["name"]]
            if fn.get("parameters") == current["parameters"]:
                if fn.get("description") != current["description"]:
                    fn["description"] = current["description"]
                    changed = True
                continue
            old = fn.get("input_schema")
            params = fn.get("parameters")
            if not isinstance(old, dict) or old.get("type") != "object" or not isinstance(old.get("properties"), dict):
                continue
            if params is not None and params != {"type": "object", "properties": {}, "required": []}:
                continue
            fn["parameters"] = fn.pop("input_schema")
            fn["description"] = current["description"]
            changed = True
        if changed:
            setter(session_id, pin)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return self.tools.get_tool_schemas()

    def handle_tool_call(self, name: str, args: Dict[str, Any], **kwargs) -> str:
        result = self.tools.handle_tool_call(name, args, self.session_id)
        try:
            memory_tools = set(self.config.get(
                "memory_tool_names"))
            threshold = int(self.config.get("checkpoint_after_n_memory_calls") or 0)
            if name in memory_tools:
                self._consecutive_memory_calls += 1
                if threshold > 0 and self._consecutive_memory_calls >= threshold:
                    self._pending_checkpoint = self._format_checkpoint_block(
                        self._consecutive_memory_calls
                    )
            else:
                if self._consecutive_memory_calls:
                    logger.info(
                        f"memory-call counter reset by tool {name} "
                        f"(was {self._consecutive_memory_calls})"
                    )
                self._consecutive_memory_calls = 0
        except Exception as _e:
            logger.warning(f"memory-counter accounting failed: {_e}")
        return result

    def _format_checkpoint_block(self, consecutive: int) -> str:
        """Build the [CHECKPOINT] block injected when the agent is in a
        memory-call loop without producing useful work."""
        cur_goal = (self._current_state or {}).get("goal") or "<none>"
        history = []
        try:
            history = self.store.get_recent_unique_goals(self.session_id, limit=5)
        except Exception:
            history = []
        prior = ""
        if len(history) >= 2:
            prior = history[-2].get("goal") or ""
        elif history:
            prior = history[0].get("goal") or ""
        lang = strings.prompt_lang(self.config)
        lines = [
            strings.t("core.checkpoint_header", lang, consecutive=consecutive),
            strings.t("core.checkpoint_current_goal", lang, goal=cur_goal),
        ]
        if prior and prior != cur_goal:
            lines.append(strings.t("core.checkpoint_previous_goal", lang, prior=prior))
        lines.append(strings.t("core.checkpoint_advice", lang))
        return "\n".join(lines)

    def _consume_pending_checkpoint(self) -> Optional[str]:
        block = self._pending_checkpoint
        self._pending_checkpoint = None
        return block

    def _build_goal_trail(self) -> List[Dict[str, Any]]:
        size = int(self.config.get("goal_trail_size") or 0)
        if size <= 0:
            return []
        try:
            return self.store.get_recent_unique_goals(self.session_id, limit=size)
        except Exception as e:
            logger.warning(f"_build_goal_trail failed: {e}")
            return []

    def _build_memory_access_hint(self) -> Optional[str]:
        """B4 + B1: adaptive memory hint.

        - Disabled entirely when `memory_access_hint_enabled=False`.
        - Otherwise the hint length scales with how much context lives
          outside the active window. The threshold is `protected_tail_turns`
          (the same parameter prompt_builder uses for the floor of the
          protected tail) — when total events ≤ that floor, every event
          fits in the active window and the long hint is noise. Above the
          threshold we emit the full hint AND a dynamic [MEMORY STATS]
          block so the LLM sees concrete numbers (B1).
        """
        if not self.config.get("memory_access_hint_enabled"):
            return None
        lang = strings.prompt_lang(self.config)
        threshold = int(self.config.get("protected_tail_turns") or 0)
        if not self.session_id:
            # No session bound yet — short form is safest (full hint name-drops
            # tools that may not have run any indexing).
            return strings.t("core.memory_access_hint_short", lang)
        try:
            stats = self.store.get_session_stats(self.session_id)
        except Exception as e:
            logger.warning(f"_build_memory_access_hint: stats fetch failed: {e}")
            return strings.t("core.memory_access_hint", lang)
        total_events = stats.get("total_events", 0) if stats else 0
        if total_events <= threshold:
            return strings.t("core.memory_access_hint_short", lang)
        stats_block = "\n\n" + strings.t(
            "core.memory_stats", lang,
            total_events=total_events,
            segments=stats.get("total_segments", 0),
            threshold=threshold,
        )
        if stats.get("compressed_ancestors_count"):
            stats_block += strings.t("core.memory_stats_compressed", lang,
                                     count=stats["compressed_ancestors_count"])
        return strings.t("core.memory_access_hint", lang) + stats_block

    def _make_default_state(self, session_id: str, segment_id: str) -> Dict[str, Any]:
        """Default empty execution_state. Extracted so resume paths share the
        same shape (avoids drift between three near-duplicate dict literals)."""
        return {
            "schema_version": 1,
            "session_id": session_id,
            "segment_id": segment_id,
            "goal": "",
            "_goal_source": None,
            "current_step": "",
            "open_loops": [],
            "last_tool": None,
            "last_tool_output_summary": None,
            "decision_stack": [],
            "active_entities": [],
            "turn_count": 0,
            "enrichment": {"decision_summary": None, "intent_label": None, "topic_tags": []},
        }

    def _recover_state_from_history(self, session_id: str, segment_id: str) -> Optional[Dict[str, Any]]:
        """A3: when load_state() returns None but events exist, the previous
        process likely died between add_event() (committed) and save_state()
        (not). state_history is append-only and updated via the enricher;
        the most recent row is our best partial recovery — we know goal,
        current_step, intent_label even if open_loops/decision_stack were lost.

        Returns a state dict (with `_recovered_from_history=True` marker) or
        None if no history exists either.
        """
        try:
            history = self.store.get_state_history(session_id, limit=1)
        except Exception as e:
            logger.warning(f"_recover_state_from_history: read failed: {e}")
            return None
        if not history:
            return None
        last = history[-1]
        recovered = self._make_default_state(session_id, segment_id)
        recovered["goal"] = last.get("goal") or ""
        recovered["current_step"] = last.get("current_step") or ""
        recovered["enrichment"]["intent_label"] = last.get("intent_label")
        recovered["_recovered_from_history"] = True
        recovered["_recovered_from_timestamp"] = last.get("timestamp")
        logger.info(
            f"State recovered from state_history for {session_id}: "
            f"goal={recovered['goal']!r}, ts={recovered.get('_recovered_from_timestamp')}"
        )
        return recovered

    def rebuild_state_from_events(self, session_id: str) -> Dict[str, Any]:
        """Deterministic reducer over structured events only (spec v1.1 override).

        Only ``tool_call`` and ``tool_output`` events drive state — conversational
        text (user_message, assistant_message) is intentionally ignored, because
        it is not structured enough for a reliable reducer. State for prose is
        the LLM's job at runtime, not ours offline.
        """
        conn = self.store._get_connection()
        try:
            cursor = conn.execute(
                "SELECT id, type, role, content, tool_name, tool_input, timestamp "
                "FROM events WHERE session_id = ? AND type IN ('tool_call', 'tool_output') "
                "ORDER BY timestamp, rowid",
                (session_id,)
            )
            rows = cursor.fetchall()

            state = {
                "schema_version": 1, "session_id": session_id, "segment_id": "seg_1",
                "goal": "", "_goal_source": None, "current_step": "", "open_loops": [],
                "last_tool": None,
                "last_tool_output_summary": None, "decision_stack": [], "active_entities": [],
                "turn_count": 0,
                "enrichment": {"decision_summary": None, "intent_label": None, "topic_tags": []}
            }

            for row in rows:
                event_type = row["type"]
                content = row["content"]
                tool_name = row["tool_name"]

                if event_type == "tool_call":
                    state["last_tool"] = tool_name
                    state["turn_count"] += 1
                elif event_type == "tool_output" and content:
                    state["last_tool_output_summary"] = (
                        content[:100] + "..." if len(content) > 100 else content
                    )

            return state
        except Exception as e:
            logger.error(f"Failed to rebuild state from events for session {session_id}: {e}")
            return {
                "schema_version": 1, "session_id": session_id, "segment_id": "seg_1",
                "goal": "", "_goal_source": None, "current_step": "", "open_loops": [],
                "last_tool": None,
                "last_tool_output_summary": None, "decision_stack": [], "active_entities": [],
                "turn_count": 0,
                "enrichment": {"decision_summary": None, "intent_label": None, "topic_tags": []}
            }
        finally:
            conn.close()

"""Sawtooth (cache-first) context assembly — ТЗ §4.

The prompt is P0 system + P1 memory block + P2 host messages from an anchor,
verbatim, with a turn header on each new user message. P0/P1 and the anchor
are frozen at a rebuild; between rebuilds every call re-sends the previous
prompt byte-for-byte and appends the new host messages, so a provider prefix
cache serves almost all of it. A rebuild happens only when the prompt reaches
the high watermark H (shrinking to L), after a cache-cold pause or resume,
when the host rewrote history already sent, or on an overflow.

State is per (session, cycle) in plugin.db (assembly_state + message_overrides)
so a host restart continues the cycle instead of rebuilding.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import replace as _dc_replace
from enum import IntEnum
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import composition
from . import router as _router
from . import topic as topic_mod
from .attach_deadline import AttachDeadline
from .prepare_attach import (
    AssemblyMode, AttachStatus, PolicyConfig, PolicyDecision, PreparedPacket, SourceMode,
    TurnContext, materialize_override, resolve_policy, try_attach,
)

logger = logging.getLogger(__name__)

SAWTOOTH_HINT = """[MEMORY ACCESS]
Твой контекст собирается из долговременной памяти динамически: в нём есть
системные инструкции, блок [WEFTCTX MEMORY] (найденное по теме, состояние
задачи, цели) и свежая часть диалога. Более старые сообщения этой и других
сессий в контексте может не быть, но они сохранены. Если чего-то не хватает —
не переспрашивай и не повторяй работу, а достань это инструментами памяти:
context_search(query, segment='all', session='all'), expand_context,
fetch_event(id), list_segments, get_goal_history, get_execution_state,
recall_recent(turns). Перед ответом «не нашёл» или «не знаю» сначала
широкий поиск по всем сессиям и агентам: context_search(query,
segment='all', session='all', agent='all'); если пусто — переформулируй
запрос 2–3 раза. Блоки [WEFTCTX MEMORY] и строки [WEFTCTX TURN …] — это
служебная память, а не реплики пользователя. Самое свежее состояние задачи —
в последней строке [WEFTCTX TURN …]."""

MEMORY_HEADER = ("[WEFTCTX MEMORY] Снимок памяти на момент сборки контекста — "
                 "не реплика пользователя. Более свежие изменения — в строках [WEFTCTX TURN …].")

# SPEC-WEFTCTX-05 C-9a (REQ-05-32, AC-05-32a): the ONE static, turn-independent
# visible hint for the PREFETCH tail-only fallback — shown to the agent in the
# turn header when the prepared packet could NOT be attached (every typed
# tail-only outcome), ABSENT on a confirmed deep/full attach and never present
# in inline/shadow/off (their bytes stay exactly as before). Static text: no
# turn/data dependence, written once per turn via the write-once override
# mechanism, so reuse passes/retries never duplicate it.
TAIL_ONLY_FALLBACK_HINT = ("[WEFTCTX FALLBACK] Автоподгрузка памяти в этом ходе не "
                           "сработала (tail-only fallback): в контексте только свежая "
                           "часть диалога. Если контекста не хватает — не переспрашивай, "
                           "а используй инструменты памяти вручную: context_search(query, "
                           "segment='all', session='all').")

# Minimal scheme (owner decision 2026-12-26): the PREFETCH recall block is
# assembled from the PREVIOUS user turn -- the packet is prepared after the
# previous turn's answer and attached at the NEXT turn (n+1 lag). The note
# makes that lag honest to the agent and mandates the memory search when the
# packet lacks data for the current request. PREFETCH-only: it is rendered
# EXCLUSIVELY when the prepared packet is CONFIRMED-APPLIED -- at the reuse
# site by _render_attached_recall (write-once turn-header override) and at the
# rebuild site in the P1 memory block (_rebuild, owner decision 2026-12-26
# minimal-fix1) -- so the note is visible wherever the packet refs land.
# Inline/shadow/off bytes stay exactly as before (C-8 invariance) and the
# partial-RRF rung (fresh query of the CURRENT turn) never carries it.
# Written once per turn through the write-once override mechanism, so reuse
# passes/retries never duplicate it.
PREFETCH_STALENESS_NOTE = ("[WEFTCTX] Контекст собран по предыдущей реплике "
                           "пользователя (пакет отстаёт на 1 ход, n+1). Если для "
                           "текущего запроса данных недостаточно — обязательно "
                           "используй поиск по памяти.")

# WEFTCTX-08 REQ-08-01.5: the ONE [WEFTCTX RECALL] header -- the same bytes for
# the inline `_turn_recall` and the background prefetch build (the prefetch
# block prepends PREFETCH_STALENESS_NOTE to this same header + lines).
RECALL_HEADER = ("[WEFTCTX RECALL] Найдено в памяти по этому сообщению "
                 "(это память, не слова пользователя):")

# SPEC-WEFTCTX-10 REQ-10-01/02: cycle-scoped `context_event_ids` ledger.
# Prefix-key = role + the first 500 characters of the message content, full
# match only (owner decision 28.12.2026); stored as a SHA-256 hash so the
# ledger never duplicates message text. The host scope mirrors core._C10_HOST_SCOPE
# (the isolation scope of the existing admission tables).
CYCLE_CONTEXT_PREFIX_CHARS = 500
_CYCLE_LEDGER_HOST_SCOPE = "native"
# BUGFIX prefetch-recall-visibility-prefilter (fix3): the prefetch capture
# retains NO content -- only compact candidate metadata
# ((event_id, score, type, size) tuples, ranked order, the WHOLE list: no
# prefix cut). The content is read from the store at publish, in small batches
# in ranked order. The fix2 cache keys (_PREFETCH_POOL_MAX_CANDIDATES/_CHARS)
# are gone -- their retention-cache role no longer exists.
_TYPE_ROLES = {"user_message": "user", "assistant_message": "assistant",
               "tool_call": "assistant", "tool_output": "tool"}

# FIX-1 blocker 3: sentinel for "derive the authorized read scope from the
# live engine state" -- an EXPLICIT None means the authority is UNKNOWN (the
# publish must fail closed, never read).
_SCOPE_UNSET = object()


def _prefix_key_hash(role: Any, content: Any) -> Optional[str]:
    """SHA-256 of the prefix-key (role + first 500 chars); None when unusable."""
    if not isinstance(role, str) or not role or not isinstance(content, str) or not content:
        return None
    key = role + "\x00" + content[:CYCLE_CONTEXT_PREFIX_CHARS]
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _line_prefix_hash(line: Any) -> Optional[str]:
    """Prefix-key hash of a rendered recall line `[type id=<event_id>] content`."""
    text = line if isinstance(line, str) else ""
    if not text.startswith("[") or "] " not in text:
        return None
    head, body = text[1:].split("] ", 1)
    pos = head.find(" id=")
    if pos <= 0:
        return None
    role = _TYPE_ROLES.get(head[:pos])
    if not role:
        return None
    return _prefix_key_hash(role, body)


# SPEC-WEFTCTX-05 A-1: identity-key projection allowlist — proven transport-only
# delivery-bookkeeping fields excluded from the identity hash so a message's key is
# stable across replay (platform_message_id present vs absent / message_id alias).
# Grounding: Hermes agent/transports/chat_completions.py:37-45 (_STRIP_MSG_KEYS):
#   "platform_message_id is persisted as-is and comes back from replay as message_id
#    (JSONL transcript compat); both are delivery bookkeeping, never model input."
# Scope: WeftCtx identity-key computation ONLY. Storage/dedup/rendering and model
# input keep the full message; these fields are NOT removed from persisted data.
# Real semantic drift (content/role/tool ids/args/results/name/media/provider fields)
# stays in the canonical projection and is NOT hidden (SPEC REQ-05-02).
_IDENTITY_TRANSPORT_ONLY_FIELDS = frozenset({"platform_message_id", "message_id"})


def _identity_projection(message: Dict[str, Any]) -> Dict[str, Any]:
    """Project a host message for identity-key hashing: exclude transport-only fields.
    Fast path returns the message unchanged when no allowlisted field is present, so
    transport-free messages keep byte-identical canonical form (and key)."""
    for field in _IDENTITY_TRANSPORT_ONLY_FIELDS:
        if field in message:
            return {k: v for k, v in message.items() if k not in _IDENTITY_TRANSPORT_ONLY_FIELDS}
    return message


# SPEC-WEFTCTX-05 A-7: identity-key format epoch. The transport-only projection (v2)
# is scoped to the trusted Hermes-native adapter/runtime ONLY, on the native request
# path, and only with a trustworthy non-empty UID. Generic hosts / legacy compress
# stay on LEGACY (old distinct key semantics; no projection, no migration).
# Numeric IntEnum markers: versioned, JSON-safe snapshot values. The two members
# MUST stay distinct int literals — guarded at source level by
# tests/unit/test_identity_key_projection.py (A-7 incident class: both formats
# collapsing onto one literal).
class IdentityFormat(IntEnum):
    LEGACY = 1              # pre-A-1 semantics: hash over the full message
    HERMES_NATIVE = 2       # A-1: transport-only projection, trusted native path + UID
    HERMES_NATIVE_MODEL = 3 # SPEC-WEFTCTX-09 REQ-09-02: model-visible allowlist digest v3


# SPEC-WEFTCTX-05 B-7: layout-format epoch (per-cycle, additive snapshot marker —
# mirrors the A-7 key_scheme pattern). Numeric IntEnum: distinct int literals,
# JSON-safe; the two members MUST stay distinct (source-level guard in
# tests/unit/test_b7_flag_epoch.py — A-7 incident class: both formats collapsing
# onto one literal). OLD keeps the pre-B layout (live [EXECUTION STATE] inside the
# frozen P1, byte-identical golden default). TAIL_STATE_V1 renders the live state at
# the user-turn boundary (append-only tail header) and marks the P1 state block
# historical. Selected by config flag layout.tail_state; missing/unknown -> safe OLD.
# Independent of C inline/shadow/prefetch (B layout, not C contract).
class LayoutFormat(IntEnum):
    OLD = 1             # pre-B layout: [EXECUTION STATE] inside frozen P1
    TAIL_STATE_V1 = 2   # B: live state -> user-turn header; P1 state marked historical


# SPEC-WEFTCTX-09 REQ-09-02: digest v3 — canonical model-visible projection
# (allowlist) for HERMES_NATIVE_MODEL=3, scoped to the native request path.
# Grounding: host-repr1 Q4.2/Q4.3 and Hermes HEAD 4645cfe9:
#   build_api_messages (agent/turn_context.py:1726-1777) substitutes the non-empty
#   string `api_content` sidecar into `content` for user/assistant rows and pops
#   api_content; wire post-processing strips string content
#   (agent/turn_request_assembly.py:179-182) and canonicalizes tool-call arguments
#   JSON (agent/conversation_loop/__init__.py:1044-1062); the chat-completions
#   transport (agent/transports/chat_completions.py:39-45,402,417-418,428-451)
#   strips _STRIP_MSG_KEYS, every `_`-key, `name` for role=tool, and Codex/extra
#   tool-call fields; reasoning carriers are shaped per active route
#   (agent/message_sanitization.py:951-986).
# Everything outside the allowlist is delivery/storage bookkeeping and stays out.
_MODEL_VIEW_REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_details")


def _model_view_non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (str, list, dict, tuple)):
        return len(value) > 0
    return True


def _model_view_content(message: Dict[str, Any]) -> Any:
    """Final model-facing content: for user/assistant a non-empty string `api_content`
    substitutes `content` (as build_api_messages does); string content is stripped
    as the wire post-processing does; list content (media parts) is kept verbatim."""
    content = message.get("content")
    if message.get("role") in ("user", "assistant"):
        api_content = message.get("api_content")
        if isinstance(api_content, str) and api_content:
            content = api_content
    if isinstance(content, str):
        return content.strip()
    return content


def _model_view_tool_arguments(arguments: Any) -> Any:
    """Canonical wire form of a JSON-string arguments payload (_canonicalize_api_tool_calls);
    malformed input keeps its raw value (select_context sees the pre-repair form)."""
    if isinstance(arguments, str):
        try:
            return json.dumps(json.loads(arguments), separators=(",", ":"), sort_keys=True)
        except (ValueError, TypeError):
            return arguments
    return arguments


def _model_view_tool_calls(tool_calls: Any) -> Any:
    """Canonical tool_calls: id + function.name + function.arguments (only). Codex and
    extra fields are excluded; empty tool_calls is equivalent to absent."""
    if not tool_calls:
        return None
    if not isinstance(tool_calls, list):
        return tool_calls
    projected: List[Any] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            projected.append(tc)
            continue
        fn = tc.get("function")
        fn = fn if isinstance(fn, dict) else {}
        projected.append({
            "id": tc.get("id"),
            "function": {
                "name": fn.get("name"),
                "arguments": _model_view_tool_arguments(fn.get("arguments")),
            },
        })
    return projected


def _model_view_projection(message: Dict[str, Any]) -> Dict[str, Any]:
    """Allowlist projection of a host message onto what the model actually sees
    (chat-completions route). Deterministic canonical structure; all other keys —
    api_content (its effect is in content), observed, _db_persisted, tool_name,
    name for role=tool, effect_disposition, data_use, message_id/platform_message_id,
    _tool_output_risk, _compressed_summary, timestamp, display_*, message_uid,
    _row_*, merge/absorbed stamps, _tool_call_uid*, finish_reason and every
    unknown field — are excluded."""
    role = message.get("role")
    view: Dict[str, Any] = {"role": role, "content": _model_view_content(message)}
    tool_calls = _model_view_tool_calls(message.get("tool_calls"))
    if tool_calls:
        view["tool_calls"] = tool_calls
    tool_call_id = message.get("tool_call_id")
    if tool_call_id is not None:
        view["tool_call_id"] = tool_call_id
    if role in ("user", "assistant") and message.get("name") is not None:
        view["name"] = message.get("name")
    for field in _MODEL_VIEW_REASONING_FIELDS:
        if field in message and _model_view_non_empty(message.get(field)):
            view[field] = message.get(field)
    return view


def message_key(message: Dict[str, Any], uid: Optional[str],
                key_scheme: int = IdentityFormat.LEGACY) -> str:
    """Identity of a host message: host uid (if any) + hash of the bytes sent.
    SPEC-WEFTCTX-09 REQ-09-02: HERMES_NATIVE_MODEL (v3) hashes the canonical
    model-visible allowlist projection for every message on the native request
    path (uid-less tool rows included — they are the live/restored bookkeeping
    drift class). HERMES_NATIVE (v2) is unchanged: the transport-only projection
    applies ONLY with a trustworthy non-empty UID (str, non-empty) — the same trust
    rule `_bind_native_turn` uses; without one it keeps the conservative legacy
    hash so two identical deliveries differing only in platform_message_id never
    collapse. Any other scheme (LEGACY: generic core/dummy/other hosts, or legacy
    compress) keeps the old distinct key semantics — no projection even with a
    non-empty UID + metadata. Grounding: Hermes
    agent/transports/chat_completions.py:37-45; host-repr1 Q4.2/Q4.3."""
    trusted_uid = isinstance(uid, str) and bool(uid)
    if key_scheme == IdentityFormat.HERMES_NATIVE_MODEL:
        canonical_input = _model_view_projection(message)
    elif key_scheme == IdentityFormat.HERMES_NATIVE and trusted_uid:
        canonical_input = _identity_projection(message)
    else:
        canonical_input = message
    digest = hashlib.sha256(composition.canonical_message(canonical_input).encode("utf-8")).hexdigest()[:20]
    return f"{uid or ''}:{digest}"


# SPEC-WEFTCTX-06 REQ-06-02: uid binding by IDENTITY, never by list length/position
# (repro 2026-12-26-weftctx05-repro-a-residual-exec T2/T3/T8: a length divergence
# dropped ALL uids -> every key prefix changed on an unchanged model series ->
# false host_drift; equal lengths with shifted uids bound WRONG uids). The signature
# is a SEMANTIC kernel shared by BOTH live message forms (host_drift diagnosis
# 2026-12-27-weftctx06-hostdrift-diag1 Q4.2/Q4.5): the request form (persistence
# fields stripped, `api_content` sidecar substituted into `content`, no `message_uid`)
# and the restored conversation row (full durable form). Hashing the full dict minus
# uid fields never matched across the two forms -> uid lost on EVERY native turn ->
# v2 projection off -> restore-time field reshuffles changed the digest -> false
# host_drift. Persistence/transport fields (timestamp, display_*, message_uid,
# _absorbed_message_uids, tool_call_uids/tool_call_uid, api_content,
# platform_message_id, message_id, effect_disposition, merged_*, finish_reason,
# token_count, ...) record bookkeeping/delivery, NOT semantic content, and stay out.
_IDENTITY_SEMANTIC_FIELDS = ("tool_calls", "tool_call_id", "name")


def _identity_signature(message: Dict[str, Any]) -> Tuple[Any, str]:
    """Durable semantic identity of a message: role + canonical core built ONLY from
    the semantic kernel (`content` plus `tool_calls`/`tool_call_id`/`name`, each
    included only when present and non-None). Same function and canonicalization
    for both live forms, so a persistence/transport reshape cannot move it."""
    core: Dict[str, Any] = {"role": message.get("role"), "content": message.get("content")}
    for field in _IDENTITY_SEMANTIC_FIELDS:
        value = message.get(field)
        if value is not None:
            core[field] = value
    return (core["role"], composition.canonical_message(core))


def _row_identity_signatures(row: Dict[str, Any]) -> List[Tuple[Any, str]]:
    """Signature(s) under which a conversation row is registered: its own `content`
    form AND, when a non-empty `api_content` sidecar differs, the substituted form
    the request path actually presents (host substitutes api_content -> content at
    API-build time)."""
    sigs = [_identity_signature(row)]
    api = row.get("api_content")
    if isinstance(api, str) and api and api != row.get("content"):
        sigs.append(_identity_signature(dict(row, content=api)))
    return sigs


def _index_conversation_uids(conversation: List[Dict[str, Any]]) -> Dict[Tuple[Any, str], str]:
    """(role, canonical semantic core) -> message_uid from conversation rows;
    signatures with conflicting uids are dropped (ambiguous identity must not
    silently pick one)."""
    seen: Dict[Tuple[Any, str], str] = {}
    ambiguous = set()
    for m in conversation:
        if not isinstance(m, dict):
            continue
        u = m.get("message_uid")
        if not (isinstance(u, str) and u):
            continue
        for sig in _row_identity_signatures(m):
            prev = seen.get(sig)
            if prev is None:
                seen[sig] = u
            elif prev != u:
                ambiguous.add(sig)
    return {sig: u for sig, u in seen.items() if sig not in ambiguous}


def bind_message_uid(host_message: Dict[str, Any], conv_uid_index: Dict[Tuple[Any, str], str]) -> Optional[str]:
    """UID of a host message: its own trustworthy uid first (same trust rule as
    message_key / _bind_native_turn: non-empty str); without one, the unique
    identity match in the conversation index; ambiguous/absent -> None (never a
    borrowed uid — the resulting prefix mismatch is a legitimate drift rebuild)."""
    u = host_message.get("message_uid")
    if isinstance(u, str) and u:
        return u
    return conv_uid_index.get(_identity_signature(host_message))


def _restore_confirmed_prefix_uids(
        host_messages: List[Dict[str, Any]], uids: List[Optional[str]],
        keys: List[str], sent_keys: List[str],
        key_scheme: int = IdentityFormat.LEGACY) -> Tuple[List[Optional[str]], List[str]]:
    """SPEC-WEFTCTX-09 REQ-09-01: keep the uid of a message already in the confirmed
    cycle prefix stable when the fresh global identity index no longer binds it
    (e.g. a new duplicate-text message with another uid makes the signature
    ambiguous). A saved prefix key `U:<digest>` is applied to a current message ONLY
    when the fresh binding has no uid AND the message's model representation is
    unchanged under that saved uid (`message_key(m, U, scheme) == saved_key`).
    The confirmed prefix sequence is matched by key identity (never by list
    length/position or text equality alone); ambiguous alignment -> no restore.
    A changed model representation, a real own uid, or any changed digest yields a
    different key -> the resulting prefix mismatch stays a real drift. LEGACY
    scheme is out of scope and returns the inputs unchanged."""
    if int(key_scheme) == int(IdentityFormat.LEGACY) or not sent_keys:
        return list(uids), list(keys)
    n, m = len(host_messages), len(sent_keys)
    if n < m or len(uids) != n or len(keys) != n:
        return list(uids), list(keys)
    saved_uids = [key.rpartition(":")[0] for key in sent_keys]
    restore_cache: Dict[Tuple[int, str], str] = {}

    def _restore_key(i: int, saved_uid: str) -> str:
        ck = (i, saved_uid)
        val = restore_cache.get(ck)
        if val is None:
            val = message_key(host_messages[i], saved_uid, key_scheme)
            restore_cache[ck] = val
        return val

    def _match(i: int, j: int) -> Optional[bool]:
        """True = restore saved uid; False = exact key match; None = no match."""
        if keys[i] == sent_keys[j]:
            return False
        saved_uid = saved_uids[j]
        if uids[i] is None and saved_uid and _restore_key(i, saved_uid) == sent_keys[j]:
            return True
        return None

    candidates = [i for i in range(n - m + 1) if _match(i, 0) is not None]
    valid_starts: List[Tuple[int, List[bool]]] = []
    for start in candidates:
        modes: List[bool] = []
        ok = True
        for j in range(m):
            mode = _match(start + j, j)
            if mode is None:
                ok = False
                break
            modes.append(mode)
        if ok:
            valid_starts.append((start, modes))
            if len(valid_starts) > 1:
                return list(uids), list(keys)  # ambiguous alignment -> never guess
    if not valid_starts:
        return list(uids), list(keys)
    start, modes = valid_starts[0]
    if not any(modes):
        return list(uids), list(keys)
    new_uids, new_keys = list(uids), list(keys)
    for j, restore in enumerate(modes):
        if restore:
            i = start + j
            new_uids[i] = saved_uids[j]
            new_keys[i] = sent_keys[j]
    return new_uids, new_keys


def _with_header(message: Dict[str, Any], header: str) -> Dict[str, Any]:
    out = dict(message)
    content = message.get("content")
    if isinstance(content, list):
        out["content"] = [{"type": "text", "text": header}] + list(content)
    else:
        out["content"] = f"{header}\n\n{content or ''}"
    return out


def validate_cycle_prefix(anchor_key: str, sent_keys: List[str], keys: List[str],
                          revision: Any = None) -> Tuple[bool, int, Optional[int]]:
    """SPEC-WEFTCTX-05 B-4: PURE cycle-state validity check (no side effects).

    Does the already-sent key prefix (`sent_keys`) continue from `anchor_key` inside the
    current key sequence (`keys`)? Returns (valid, start_index, first_diff_offset). Reusable
    by the C prepare->try_attach contract — B does NOT fork this logic. ACL/forget revision +
    generation/turn checks are C's: `revision` is an accepted input here, NOT enforced. Whole-tail hash is deliberately NOT
    used (it would invalidate every later-turn packet). Appending a new turn keeps the prefix
    valid; mutation / branch / forget / compact that changes the prefix invalidates it
    (fail closed). Previously-sent records are never rewritten.
    """
    positions = [i for i, k in enumerate(keys) if k == anchor_key]
    start = next((p for p in positions if keys[p:p + len(sent_keys)] == sent_keys),
                 positions[0] if positions else -1)
    if start < 0 or keys[start:start + len(sent_keys)] != sent_keys:
        first_diff = next((i for i, (a, b) in enumerate(zip(keys[max(start, 0):], sent_keys))
                           if a != b), None)
        return False, start, first_diff
    return True, start, None


class SawtoothAssembler:
    """Owns the sawtooth state of one engine; the engine supplies memory and retrieval."""

    def __init__(self, engine: Any, clock: Callable[[], float] = time.time):
        self.engine = engine
        self.clock = clock
        self.cycle: Optional[Dict[str, Any]] = None
        self.overrides: Dict[str, Dict[str, Any]] = {}
        self.calibration = 1.0          # provider prompt_tokens / our estimate (EMA)
        self.last_sent_estimate = 0
        self._resume_pending = False
        # C6a: the shared prepare-policy decision for this call (set in select());
        # None (standalone/legacy use) routes exactly like INLINE.
        self._current_prepare_decision = None
        self._tokens: "OrderedDict[str, int]" = OrderedDict()
        self._invalid_logged = False
        self.topic = topic_mod.TopicTracker(engine)
        # WEFTCTX-08 REQ-08-05 (variant A): ONE in-memory slot for the deferred
        # PREFETCH rebuild -- the heavy retrieval of the watermark-triggering
        # turn N runs in the background (engine prepare executor), the rebuilt
        # prompt is applied at the NEXT select (turn N+1). Filled by
        # `_defer_prefetch_rebuild`, consumed in `select()`; invalidated by
        # any synchronous rebuild and by `reset()`.
        self._deferred_rebuild: Optional[Dict[str, Any]] = None
        # BUGFIX fix2: the event ids actually shown by the last confirmed
        # attached render (`_render_attached_recall`) -- the trace reports the
        # factual display next to the confirmed `candidate_refs`.
        self._last_attached_displayed: List[str] = []
        # BUGFIX fix3/FIX-1: the publish-time selection stop reason is returned
        # by `_recall_finalize` (per-call result, NOT a global field):
        # `budget_filled`/`source_exhausted` on the normal path; `incomplete`
        # for the defensive M-guard; `budget_disabled`/`sawtooth_disabled` for
        # the empty cases. Fetch/IO failures abort the publish in core and are
        # traced separately as `failure` -- never as an exhaustion. There is NO
        # cache: no cache-cap stop reason.

    # --- config & budget ----------------------------------------------------

    def _cfg(self, key: str) -> Any:
        return self.engine.config.get(key)

    def watermarks(self) -> Optional[Dict[str, int]]:
        """H, L, hard max in tokens, or None (logged once) when the config is invalid."""
        window = int(self._cfg("assembly_context_window_tokens") or 0) or int(self.engine.context_length or 0)
        request_window = int(getattr(self.engine, "_request_window_tokens", 0) or 0)
        if request_window:
            window = min(window, request_window) if window else request_window
        high = int(self._cfg("assembly_high_watermark_tokens") or 0) or int(self.engine._budget_tokens or 0)
        low = int(self._cfg("assembly_low_watermark_tokens") or 0) or int(high * float(self._cfg("assembly_low_watermark_ratio")))
        hard = int(self._cfg("assembly_hard_max_tokens") or 0) or int(window * float(self._cfg("assembly_hard_max_ratio")))
        ok = window > 0 and 0 < low < high <= hard <= window
        if not ok:
            if not self._invalid_logged:
                logger.error("WeftCtx sawtooth disabled for this session: need 0 < L < H <= hard_max <= window, "
                             "got L=%d H=%d hard_max=%d window=%d — check assembly.* in config.yaml", low, high, hard, window)
                self._invalid_logged = True
            return None
        return {"window": window, "high": high, "low": low, "hard": hard}

    def tokens(self, key: str, message: Dict[str, Any]) -> int:
        cached = self._tokens.get(key)
        if cached is None:
            cached = self.engine.prompt_builder.count_message_tokens(message)
            self._tokens[key] = cached
            if len(self._tokens) > 50_000:
                self._tokens.popitem(last=False)
        return cached

    def calibrated(self, estimate: int) -> int:
        if not self._cfg("assembly_token_calibration"):
            return estimate
        return int(estimate * self.calibration)

    def record_usage(self, prompt_tokens: int) -> None:
        if prompt_tokens and self.last_sent_estimate:
            ratio = prompt_tokens / self.last_sent_estimate
            if 0.3 < ratio < 3.0:
                self.calibration = 0.7 * self.calibration + 0.3 * ratio if self.calibration != 1.0 else ratio
                if self.cycle is not None:
                    self.cycle["progress"]["calibration"] = self.calibration

    def mark_resume(self) -> None:
        self._resume_pending = True

    # --- state ----------------------------------------------------------------

    def _session(self) -> Optional[str]:
        return self.engine.session_id

    def _ensure_loaded(self) -> None:
        sid = self._session()
        if self.cycle is not None and self.cycle.get("session_id") == sid:
            return
        self.cycle, self.overrides = None, {}
        if not sid:
            return
        row = self.engine.store.load_latest_assembly_cycle(sid)
        if row is not None:
            row["session_id"] = sid
            self.cycle = row
            self.overrides = self.engine.store.load_message_overrides(sid, row["cycle_id"])
            self.calibration = float(row["progress"].get("calibration") or self.calibration)

    def reset(self) -> None:
        self.cycle, self.overrides = None, {}
        # WEFTCTX-08 REQ-08-05: a session reset kills any pending deferred rebuild
        self._deferred_rebuild = None

    # --- SPEC-WEFTCTX-10: cycle context ledger (context_event_ids) -------------

    def _ledger_profile(self) -> str:
        return str(getattr(self.engine, "agent", "") or "hermes")

    def _ledger_cycle_id(self) -> Optional[int]:
        if self.cycle is None:
            return None
        try:
            return int(self.cycle["cycle_id"])
        except (KeyError, TypeError, ValueError):
            return None

    def _cycle_context_block(self, cycle_id: Optional[int] = None, prompt_messages=()):
        """Return ``(active, event_ids, prefix_hashes)`` for the cycle ledger.

        Read fresh from plugin.db on every call -- there is no in-memory copy, so
        a recreated engine / gateway restart in the same cycle sees the persisted
        ledger (AC-10-D05). ``active`` is False when the cycle has no ledger rows
        (cycles that predate the ledger): the caller must then suppress NOTHING
        (REQ-10-01.6 / AC-10-D11). `prompt_messages` adds the ordinary messages
        of the current prompt (snapshot/seed/tail) to the prefix-key set."""
        if cycle_id is None:
            cycle_id = self._ledger_cycle_id()
        sid = self._session()
        active, event_ids, prefix_keys = False, set(), set()
        if sid and cycle_id is not None:
            try:
                row = self.engine.store.load_cycle_context_events(
                    self._ledger_profile(), _CYCLE_LEDGER_HOST_SCOPE, sid, int(cycle_id))
                active = bool(row.get("active"))
                event_ids = set(row.get("event_ids") or ())
                prefix_keys = set(row.get("prefix_keys") or ())
            except Exception as e:
                logger.warning(f"sawtooth: cycle ledger read failed: {e}")
        if not active:
            return False, set(), set()
        prefix_keys |= self._prompt_prefix_hashes(prompt_messages)
        return True, event_ids, prefix_keys

    @staticmethod
    def _prompt_prefix_hashes(messages) -> set:
        out = set()
        for msg in messages or ():
            if not isinstance(msg, dict) or msg.get("role") == "system":
                continue
            h = _prefix_key_hash(msg.get("role"), msg.get("content"))
            if h:
                out.add(h)
        return out

    def _ledger_append(self, cycle_id: Optional[int], *, event_ids=(), prefix_keys=(),
                       source: str) -> None:
        """Append keys to the ledger of an ACTIVE cycle. A cycle without ledger
        rows (pre-ledger state) is left untouched (conservative legacy behaviour)."""
        sid = self._session()
        if not sid or cycle_id is None:
            return
        active, _, _ = self._cycle_context_block(cycle_id)
        if not active:
            return
        try:
            self.engine.store.append_cycle_context_events(
                self._ledger_profile(), _CYCLE_LEDGER_HOST_SCOPE, sid, int(cycle_id),
                event_ids=event_ids, prefix_keys=prefix_keys, source=source)
        except Exception as e:
            logger.warning(f"sawtooth: cycle ledger append failed: {e}")

    def _seed_cycle_ledger(self, cycle_id: int, used_candidates, seed_messages,
                           extra_messages=()) -> None:
        """Completed-rebuild reset + seed (REQ-10-01.3): event ids of the
        retrieved P1 part + prefix keys of the seed ordinary messages."""
        sid = self._session()
        if not sid:
            return
        event_ids = [getattr(c, "event_id", "") for c in (used_candidates or ())]
        event_ids = [e for e in event_ids if e]
        prefix_keys = []
        for msg in list(seed_messages or ()) + list(extra_messages or ()):
            if not isinstance(msg, dict) or msg.get("role") == "system":
                continue
            h = _prefix_key_hash(msg.get("role"), msg.get("content"))
            if h:
                prefix_keys.append(h)
        try:
            self.engine.store.replace_cycle_context_events(
                self._ledger_profile(), _CYCLE_LEDGER_HOST_SCOPE, sid, int(cycle_id),
                event_ids=event_ids, prefix_keys=prefix_keys, source="rebuild_seed")
        except Exception as e:
            logger.warning(f"sawtooth: cycle ledger seed failed: {e}")

    def _record_injected_lines(self, cycle_id: Optional[int], lines, source: str) -> None:
        """Record the actually rendered recall lines (event ids + shown-content
        prefix-key hashes) into the ledger after a real injection."""
        event_ids, prefix_keys = [], []
        for eid, line in lines or ():
            if eid:
                event_ids.append(eid)
            h = _line_prefix_hash(line)
            if h:
                prefix_keys.append(h)
        if event_ids or prefix_keys:
            self._ledger_append(cycle_id, event_ids=event_ids, prefix_keys=prefix_keys,
                                source=source)

    def _record_context_prefixes(self, messages) -> None:
        """Ordinary messages actually rendered into the current prompt are part
        of this cycle's model context: record their prefix keys so the
        background prefetch build (no prompt yet) filters the same context."""
        cycle_id = self._ledger_cycle_id()
        if cycle_id is None:
            return
        hashes = list(self._prompt_prefix_hashes(messages))
        if hashes:
            self._ledger_append(cycle_id, prefix_keys=hashes, source="context_message")

    def _fresh_hint_event_ids(self) -> set:
        """BUGFIX prefetch-thin-pool: the compact fresh-exclusion hint handed to
        the shared retrieval (`_gather_retrieval(fresh_ledger_ids=...)`) -- the
        EVENT IDs (never prefix hashes) of the ACTIVE cycle ledger of the
        CURRENT session/cycle, read once (no prompt scan, NO `_ensure_loaded`,
        no long lock, no new search).

        Dot FIX-1 blocker 1: the identity tuple (profile_id, host_scope,
        session_id, cycle_id) is PINNED before the read; the loader runs on the
        pinned key (NOT re-derived from the mutable state inside
        `_cycle_context_block`); after the read the engine session/cycle must
        STILL match the pinned tuple -- a foreground rebuild that advanced
        `self.cycle` mid-read invalidates the snapshot. Cold state, an identity
        mismatch (before OR after the read), an inactive ledger or a read error
        -> empty set (hint absent: the gather falls back to protected_ids
        only). The hint is a DECISION hint for the fallback triggers -- it
        never filters the returned pool and no publish check changes."""
        sid = self._session()
        cycle = self.cycle
        if not sid or cycle is None or cycle.get("session_id") != sid:
            return set()
        try:
            cycle_id = int(cycle["cycle_id"])
        except (KeyError, TypeError, ValueError):
            return set()
        profile = self._ledger_profile()          # host scope is the constant
        try:
            row = self.engine.store.load_cycle_context_events(
                profile, _CYCLE_LEDGER_HOST_SCOPE, sid, cycle_id)
        except Exception as e:
            logger.warning(f"sawtooth: fresh ledger hint read failed: {e}")
            return set()
        # post-read identity re-check (same pinned tuple): any change of the
        # engine session, the profile or the cycle during the read invalidates
        # the snapshot -- conservative empty hint.
        if self._session() != sid or self._ledger_profile() != profile:
            return set()
        cur = self.cycle
        if cur is None or cur.get("session_id") != sid:
            return set()
        try:
            if int(cur["cycle_id"]) != cycle_id:
                return set()
        except (KeyError, TypeError, ValueError):
            return set()
        if not row.get("active"):
            return set()
        return set(row.get("event_ids") or ())

    def _cycle_filter_candidates(self, candidates, prompt_messages=()):
        """SPEC-WEFTCTX-10 REQ-10-02.2: drop fresh-recall candidates already in
        the current cycle context (ledger event_id, or an exact prefix-key match
        against ordinary prompt messages / previously injected recall content).
        Conservative: no active ledger or no exact match -> candidate kept."""
        cycle_id = self._ledger_cycle_id()
        active, event_ids, prefix_keys = self._cycle_context_block(
            cycle_id, prompt_messages=prompt_messages)
        if not active:
            return list(candidates)
        kept = []
        for c in candidates:
            if getattr(c, "event_id", None) in event_ids:
                continue
            role = _TYPE_ROLES.get(getattr(c, "type", ""), "")
            h = _prefix_key_hash(role, getattr(c, "content", ""))
            if h and h in prefix_keys:
                continue
            kept.append(c)
        return kept

    # --- main entry -----------------------------------------------------------

    def select(self, *, host_messages: List[Dict[str, Any]], conversation: List[Dict[str, Any]],
               request_prefix: List[Dict[str, Any]], system_prompt: Optional[str],
               current_user_message: str, native_request_path: bool = False,
               caller: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
        """Messages to send, or None to send the host request unchanged (pass-through).
        native_request_path=True marks the native Hermes request path (select_context /
        prepare_request_messages); legacy compress / ingestion / generic hosts pass False
        and stay on the LEGACY identity format (SPEC-WEFTCTX-05 A-7 host scoping).
        SPEC-WEFTCTX-09 REQ-09-03: caller="legacy_compress" (host engine.compress())
        in a session with an active native cycle keeps the stored native key_scheme
        instead of switching the epoch to LEGACY."""
        marks = self.watermarks()
        if marks is None:
            return False  # caller falls back to legacy assembly
        self._ensure_loaded()
        now = self.clock()
        key_scheme = IdentityFormat.LEGACY
        if native_request_path:
            _scheme_fn = getattr(self.engine, "_identity_key_scheme", None)
            if callable(_scheme_fn):
                try:
                    key_scheme = IdentityFormat(_scheme_fn())
                except (ValueError, TypeError):
                    key_scheme = IdentityFormat.LEGACY  # unrecognized adapter value -> safe legacy
        elif caller == "legacy_compress" and self.cycle is not None:
            # SPEC-WEFTCTX-09 REQ-09-03: host compaction (engine.compress()) in a
            # session with an ACTIVE native cycle (stored scheme 2/3) is a legitimate
            # rebuild boundary, not a key-scheme epoch change. Keep the stored native
            # scheme so no key_scheme_migration / LEGACY snapshot is written; genuine
            # LEGACY cycles (or no cycle) stay on LEGACY unchanged.
            _stored_scheme = self.cycle["snapshot"].get("key_scheme", int(IdentityFormat.LEGACY))
            if _stored_scheme in (int(IdentityFormat.HERMES_NATIVE),
                                  int(IdentityFormat.HERMES_NATIVE_MODEL)):
                key_scheme = IdentityFormat(_stored_scheme)
        self._current_key_scheme = key_scheme
        # SPEC-WEFTCTX-05 B-2 bounded edge (Astra r2): the tail-state admitted header is scoped
        # to the NATIVE request path ONLY. legacy_compress / ingestion / generic hosts pass
        # native_request_path=False and must NOT fire the B header even if a stale
        # _active_turn_key lingers from an earlier native call — they keep legacy behavior
        # (current user message + OLD recall), never an invented tail-state header.
        self._current_native_request_path = bool(native_request_path)
        # SPEC-WEFTCTX-05 B-7: layout-format epoch — config-driven (layout.tail_state),
        # independent of the C contract / native path / host. The config registry validates
        # this key to a real bool (config.py: default-bool coercion), but enabling is
        # EXPLICITLY normalized: only an actual `True` selects TAIL_STATE_V1; False /
        # missing / any unknown value falls back to the safe OLD layout (fail-safe).
        try:
            _tail_flag = self._cfg("layout_tail_state")
            layout_format = LayoutFormat.TAIL_STATE_V1 if _tail_flag is True else LayoutFormat.OLD
        except Exception:
            layout_format = LayoutFormat.OLD  # fail-safe to the old layout
        self._current_layout_format = layout_format
        # SPEC-WEFTCTX-05 C6a: ONE shared policy decision (C1 resolve_policy) for BOTH
        # actual optional-retrieval sites -- reuse (new user header -> _turn_recall) and
        # rebuild (_rebuild -> _retrieve). Resolved once per call from the trusted typed
        # host context + C5 config; absent context -> config-first (prefetch
        # falls back to INLINE — no packet pipeline without an admitted turn).
        self._current_prepare_decision = self._resolve_prepare_decision()
        # SPEC-WEFTCTX-06 REQ-06-02: bind uids by identity (host uid first, unique
        # conversation identity match otherwise) — NOT by len(...)/position.
        conv_uid_index = _index_conversation_uids(conversation)
        uids = [bind_message_uid(m, conv_uid_index) for m in host_messages]
        keys = [message_key(m, u, key_scheme) for m, u in zip(host_messages, uids)]
        system_msg = {"role": "system", "content": system_prompt} if system_prompt is not None else None
        head_hash = composition._sha(json.dumps([system_msg, request_prefix], ensure_ascii=False, sort_keys=True))

        if self.cycle is None:
            estimate = sum(self.tokens(k, m) for k, m in zip(keys, host_messages))
            estimate += self.tokens("system:" + head_hash, {"role": "system", "content": system_prompt or ""})
            estimate += sum(self.tokens("prefix:" + composition._sha(composition.canonical_message(m)), m)
                            for m in request_prefix)
            effective = self.calibrated(estimate)
            if effective < marks["high"]:
                self.last_sent_estimate = estimate
                self._trace("pass", None, effective, marks)
                return None
            return self._rebuild("watermark", host_messages, keys, system_prompt, request_prefix,
                                 head_hash, current_user_message, marks, now)

        snap, prog = self.cycle["snapshot"], self.cycle["progress"]
        # SPEC-WEFTCTX-05 A-7: identity-format epoch marker — one legitimate rebuild on
        # a format transition (e.g. LEGACY -> HERMES_NATIVE on upgrade; a missing marker
        # on pre-A-7 cycles defaults to LEGACY; an unrecognized marker migrates safely to
        # the current format). UID/events/overrides are NOT rewritten; the old cycle stays
        # as history. Unaffected hosts (stored == current) never migrate. Rollback to
        # LEGACY is one legitimate cycle here (or the old code's own drift detection);
        # old history is not deleted.
        stored_scheme = snap.get("key_scheme", int(IdentityFormat.LEGACY))
        if stored_scheme != int(key_scheme):
            return self._rebuild("key_scheme_migration", host_messages, keys, system_prompt, request_prefix,
                                 head_hash, current_user_message, marks, now,
                                 detail={"from": stored_scheme, "to": int(key_scheme)})
        # B-7: one legitimate rebuild on a layout-format transition (OLD <-> TAIL_STATE_V1
        # on toggle/upgrade/restart; a missing marker on pre-B cycles defaults to OLD; an
        # unrecognized marker migrates safely to the current format). sent_keys/overrides are
        # NOT rewritten; the old cycle stays as history. Unaffected cycles never migrate.
        stored_layout = snap.get("layout_format", int(LayoutFormat.OLD))
        if stored_layout != int(layout_format):
            return self._rebuild("layout_format_migration", host_messages, keys, system_prompt, request_prefix,
                                 head_hash, current_user_message, marks, now,
                                 detail={"from": stored_layout, "to": int(layout_format)})
        if snap.get("head_hash") != head_hash:
            return self._rebuild("host_drift", host_messages, keys, system_prompt, request_prefix, head_hash,
                                 current_user_message, marks, now, detail={"what": "system_or_prefix_changed"})
        anchor, sent = snap["anchor_key"], prog["sent_keys"]
        # SPEC-WEFTCTX-09 REQ-09-01: a message already in the confirmed prefix
        # (saved sent_keys) with an unchanged model representation keeps its saved
        # uid/key even if new duplicates make the fresh global signature ambiguous.
        uids, keys = _restore_confirmed_prefix_uids(host_messages, uids, keys, sent, key_scheme)
        # SPEC-WEFTCTX-05 B-4: pure cycle-prefix validity (reusable by C try_attach; no side
        # effects). Identical messages without host uids share a key: pick the anchor occurrence
        # from which the already-sent sequence continues. ACL/forget revision + generation/turn
        # checks are C's (revision accepted, not enforced here); whole-tail hash NOT used.
        valid, start, first_diff = validate_cycle_prefix(anchor, sent, keys)
        if not valid:
            return self._rebuild("host_drift", host_messages, keys, system_prompt, request_prefix, head_hash,
                                 current_user_message, marks, now,
                                 detail={"anchor_found": start >= 0, "first_diff_offset": first_diff})

        tail, tail_keys = host_messages[start:], keys[start:]
        estimate = snap["base_tokens"] + sum(self.tokens(k, m) for k, m in zip(tail_keys, tail))
        effective = self.calibrated(estimate)
        savings_ok = effective > marks["low"] + int(marks["high"] * float(self._cfg("assembly_idle_min_savings_ratio")))
        cold_after = int(self._cfg("assembly_cache_cold_after_seconds") or 0)
        cold = cold_after > 0 and now - float(prog.get("last_call_at") or now) > cold_after

        if self._resume_pending:
            self._resume_pending = False
            policy = self._cfg("assembly_resume_rebuild")
            if policy == "always" or (policy == "cold_cache_only" and cold and savings_ok):
                return self._rebuild("resume" if policy == "always" else "resume_cold", host_messages, keys,
                                     system_prompt, request_prefix, head_hash, current_user_message, marks, now)
        elif cold and savings_ok:
            return self._rebuild("idle", host_messages, keys, system_prompt, request_prefix, head_hash,
                                 current_user_message, marks, now)
        # WEFTCTX-08 REQ-08-05 (variant A): apply a READY deferred PREFETCH rebuild
        # at this turn (N+1). The heavy retrieval was prepared in the background at
        # the watermark trigger of turn N -- the LLM of turn N never waited for it.
        # Validity: mode still PREFETCH + same session + same cycle (any synchronous
        # rebuild or reset clears the slot, so a stale slot can never apply). Not
        # done yet -> keep the slot; this turn stays on the old snapshot (reuse).
        deferred = self._deferred_rebuild
        if deferred is not None:
            decision = getattr(self, "_current_prepare_decision", None)
            if (decision is None or decision.mode is not AssemblyMode.PREFETCH
                    or deferred["session_id"] != self._session()
                    or deferred["cycle_id"] != self.cycle["cycle_id"]):
                self._deferred_rebuild = None      # stale: safe fallback (reuse)
            elif deferred["done"]:
                self._deferred_rebuild = None
                return self._rebuild(deferred["reason"], host_messages, keys, system_prompt,
                                     request_prefix, head_hash, current_user_message, marks, now,
                                     detail={"deferred_apply": True},
                                     prepared_candidates=deferred["result"] or [])
        out = self._render(snap, tail, tail_keys, set(sent), request_prefix, current_user_message, marks, now)
        effective = self.calibrated(self._estimate_out(snap, out, tail_keys))
        if effective >= marks["high"]:
            # An oversized newest message (bigger than a whole cycle's growth
            # gap) is cut down instead of forcing a rebuild — keeps the cache.
            truncated = self._truncate_last(snap, out, tail, tail_keys, set(sent), marks)
            if truncated is not None:
                out = truncated
                effective = self.calibrated(self._estimate_out(snap, out, tail_keys))
        min_steps_ok = int(prog.get("calls", 0)) >= int(self._cfg("assembly_min_steps_between_rebuilds") or 0)
        # C6a: optional modes (off/prefetch) run NO synchronous heavy topic-embedding
        # work (REQ-05-34); legitimate rebuild triggers (watermark/overflow/drift/idle/
        # resume/migration) are unaffected.
        if (self._cfg("topic_early_rebuild") == "threshold" and min_steps_ok and tail
                and tail[-1].get("role") == "user" and tail_keys[-1] not in set(sent)
                and effective >= (int(self._cfg("topic_switch_min_tokens") or 0) or marks["low"])
                and not self._optional_mode_active()
                and self.topic.switched(host_messages, keys)):
            return self._rebuild("topic", host_messages, keys, system_prompt, request_prefix, head_hash,
                                 current_user_message, marks, now)
        if effective >= marks["high"] and min_steps_ok:
            # WEFTCTX-08 REQ-08-05 (variant A): in PREFETCH the heavy rebuild
            # retrieval is prepared IN THE BACKGROUND (turn N's message), the LLM
            # does not wait -- this turn keeps the old snapshot (reuse below) and
            # the prepared rebuild is applied at the NEXT select (turn N+1).
            # INLINE/SHADOW/OFF and the non-threshold triggers stay synchronous.
            # OVERFLOW stays synchronous in every mode: the reuse path has NO
            # hard-cap check (the typed PromptBudgetExceeded refusal lives inside
            # `_rebuild`), so deferring it would silently send a past-hard prompt.
            decision = getattr(self, "_current_prepare_decision", None)
            if (decision is not None and decision.mode is AssemblyMode.PREFETCH
                    and self._defer_prefetch_rebuild(current_user_message, "watermark")):
                pass  # fall through to the reuse path: old snapshot on turn N
            else:
                return self._rebuild("watermark", host_messages, keys, system_prompt, request_prefix, head_hash,
                                     current_user_message, marks, now)
        if effective > marks["hard"]:
            return self._rebuild("overflow", host_messages, keys, system_prompt, request_prefix, head_hash,
                                 current_user_message, marks, now)
        prog.update({"sent_keys": tail_keys, "last_call_at": now, "calls": int(prog.get("calls", 0)) + 1,
                     "calibration": self.calibration})
        self.engine.store.update_assembly_progress(self._session(), self.cycle["cycle_id"], prog)
        self.last_sent_estimate = self._estimate_out(snap, out, tail_keys)
        self._trace("reuse", None, self.calibrated(self.last_sent_estimate), marks)
        return out

    # --- rendering --------------------------------------------------------------

    def _render(self, snap: Dict[str, Any], tail: List[Dict[str, Any]], tail_keys: List[str],
                already_sent: set, request_prefix: List[Dict[str, Any]], current_user_message: str = "",
                marks: Optional[Dict[str, int]] = None, now: float = 0.0) -> List[Dict[str, Any]]:
        out = [snap["p0"]] + list(request_prefix)
        if snap.get("p1"):
            out.append(snap["p1"])
        seed_keys = set(snap.get("seed_keys") or [])
        for key, msg in zip(tail_keys, tail):
            override = self.overrides.get(key)
            if override is not None:
                out.append(override)
                continue
            if msg.get("role") == "user" and key not in already_sent and key not in seed_keys:
                # SPEC-WEFTCTX-05 B-2: the tail-state header fires ONLY on the CURRENTLY
                # ADMITTED native user occurrence — the turn _bind_native_turn just bound
                # (_active_turn_key == ("uid", uid)), matched by its durable UID. Parsed with
                # rsplit so a colon inside the uid cannot collide with the uid:digest separator.
                # A message that merely CARRIES a uid is NOT enough: a generic host can supply
                # one, and a frozen historical user / synthetic uid is not the current occurrence.
                admitted_uid = self._admitted_turn_uid()
                msg_uid = key.rsplit(":", 1)[0] if ":" in key else ""
                is_admitted = bool(admitted_uid) and msg_uid == admitted_uid
                tail_state_now = (
                    int(getattr(self, "_current_layout_format", LayoutFormat.OLD)) == int(LayoutFormat.TAIL_STATE_V1)
                    and bool(getattr(self, "_current_native_request_path", False))
                    and is_admitted
                )
                if tail_state_now:
                    # B changes LAYOUT only: frozen state header + the SAME synchronous per-turn
                    # recall as OLD when the old recall option is enabled (retrieval / C is
                    # independent — one queue). Bounded edge (Astra r2): when layout_turn_header_
                    # enabled=False, B is a deliberate STATE-ONLY choice — the layout header still
                    # fires (P1 stays consistently historical) but NO recall / NO extra model call
                    # is created. Original user text stays last; write-once (retry/resume reuse the
                    # override byte-identically; the next trusted UID re-renders with fresh state).
                    header = self._tail_state_header()
                    recall = (self._reuse_recall(out + tail, tail, current_user_message, marks, now)
                              if (marks and self._cfg("layout_turn_header_enabled")) else "")
                    rendered = _with_header(msg, header + ("\n" + recall if recall else ""))
                    self._store_override(key, "turn_state", rendered)
                    out.append(rendered)
                    continue
                # Not a tail-state admitted occurrence (OLD layout, or no uid / generic /
                # unsupported host): safe OLD legacy behavior — goal/step header + the same
                # synchronous recall — so useful retrieval is NEVER silently dropped by enabling B.
                if self._cfg("layout_turn_header_enabled"):
                    header = self._turn_header()
                    recall = self._reuse_recall(out + tail, tail, current_user_message, marks, now) if marks else ""
                    rendered = _with_header(msg, header + ("\n" + recall if recall else ""))
                    self._store_override(key, "turn_header", rendered)
                    out.append(rendered)
                    continue
            out.append(msg)
        # SPEC-WEFTCTX-10: ordinary messages actually rendered into this prompt
        # belong to the current cycle's context (prefix keys for the ledger).
        self._record_context_prefixes([*request_prefix, *tail])
        return out

    def _estimate_out(self, snap: Dict[str, Any], out: List[Dict[str, Any]], tail_keys: List[str]) -> int:
        tail_part = out[len(out) - len(tail_keys):] if tail_keys else []
        total = snap["base_tokens"]
        for key, msg in zip(tail_keys, tail_part):
            total += self.tokens(key if key not in self.overrides else "ovr:" + key, msg)
        return total

    def _store_override(self, key: str, kind: str, message: Dict[str, Any]) -> None:
        self.overrides[key] = message
        try:
            self.engine.store.save_message_override(self._session(), self.cycle["cycle_id"], key, kind, message)
        except Exception as e:
            logger.warning(f"sawtooth: could not persist {kind} override: {e}")

    def _turn_header(self) -> str:
        state = self.engine._current_state or {}
        segment = str(self.engine.current_segment_id or "")
        segment = segment.rsplit("_", 1)[-1] if segment.startswith("seg_") else segment
        parts = [f"ход {state.get('turn_count', 0)}", f"тема (сегмент) {segment}"]
        if self._cfg("layout_memory_stats") == "header":
            try:
                parts.append(f"событий в памяти {self.engine.store.count_events(self._session())}")
            except Exception:
                pass
        prog = self.cycle["progress"]
        goal, step = (state.get("goal") or "").strip(), (state.get("current_step") or "").strip()
        lines = ["[WEFTCTX TURN " + " · ".join(parts) + "]"]
        if goal and goal != prog.get("last_goal"):
            lines.append(f"Цель (обновлено, перекрывает предыдущее): {goal[:300]}")
            prog["last_goal"] = goal
        if step and step != prog.get("last_step"):
            lines.append(f"Текущий шаг: {step[:300]}")
            prog["last_step"] = step
        return "\n".join(lines)

    def _admitted_turn_uid(self) -> Optional[str]:
        """UID of the CURRENTLY admitted native turn occurrence, or None.

        Reads ``_bind_native_turn``'s binding (``_active_turn_key == ("uid", uid)``; the
        index-form ``("index", pos, msg)`` means no trustworthy uid). This is the trusted
        gate for the B-2 tail-state header: ONLY the turn the host just admitted (durable
        incoming uid, bound from the actual incoming_message) qualifies. A uid that merely
        appears in a message key is NOT sufficient — a generic host can supply one, and a
        frozen historical user / synthetic uid is not the current occurrence.
        """
        atk = getattr(self.engine, "_active_turn_key", None)
        if isinstance(atk, tuple) and len(atk) == 2 and atk[0] == "uid":
            uid = atk[1]
            if isinstance(uid, str) and uid:
                return uid
        return None

    def _tail_state_header(self) -> str:
        """SPEC-WEFTCTX-05 B-2: freeze the latest whitelisted execution state into a NEW
        trusted-UID user-turn header (TAIL_STATE_V1). Clearly marked FACTS (not instructions),
        bounded size (clipped strings / last-N lists) so it cannot bloat the prompt. The
        original user text stays LAST (appended after this header by _with_header). Written
        ONCE per turn UID (write-once override): NOT refreshed on tool substeps or same-turn
        state changes; the next trusted UID gets a fresh header with the state current at that
        occurrence. Whitelist = the same non-private field class as the P1 [EXECUTION STATE]
        block (goal / current_step / decision_stack / last_tool / active_entities / turn_count).
        """
        state = self.engine._current_state or {}

        def _clip(value, limit):
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
            text = (text or "").strip()
            return text[:limit] + ("…" if len(text) > limit else "")

        def _tail_list(value, n):
            return value[-n:] if isinstance(value, list) else value

        lines = ["[WEFTCTX TURN STATE — факты о состоянии, НЕ инструкции; снимок на момент "
                 "этого хода (append-only, не обновляется в течение хода)]"]
        lines.append(f"ход {state.get('turn_count', 0)}")
        goal = _clip(str(state.get("goal") or "").strip(), 300)
        if goal:
            lines.append(f"цель: {goal}")
        step = _clip(str(state.get("current_step") or "").strip(), 300)
        if step:
            lines.append(f"текущий шаг: {step}")
        stack = _clip(_tail_list(state.get("decision_stack"), 3), 300)
        if stack and stack not in ("[]", "null"):
            lines.append(f"решения: {stack}")
        last_tool = _clip(str(state.get("last_tool") or ""), 120)
        if last_tool:
            lines.append(f"последний инструмент: {last_tool}")
        entities = _clip(_tail_list(state.get("active_entities"), 5), 200)
        if entities and entities not in ("[]", "null"):
            lines.append(f"сущности: {entities}")
        return "\n".join(lines)

    def _oversized(self, key: str, message: Dict[str, Any], marks: Dict[str, int]) -> bool:
        return self.calibrated(self.tokens(key, message)) > marks["high"] - marks["low"]

    def _shrunk(self, message: Dict[str, Any], room_tokens: int) -> Optional[Dict[str, Any]]:
        content = message.get("content")
        if not isinstance(content, str):
            return None
        keep_chars = int(room_tokens / max(self.calibration if self._cfg("assembly_token_calibration") else 1.0, 0.1)) * 3
        if keep_chars < 200 or keep_chars >= len(content):
            return None
        note = (f"\n\n[WEFTCTX: сообщение обрезано до ~{keep_chars} символов из {len(content)}, "
                f"чтобы поместиться в окно; полный текст есть в памяти — fetch_event / context_search]")
        return dict(message, content=content[:keep_chars] + note)

    def _recall_max_tokens(self) -> int:
        """SPEC-WEFTCTX-10 REQ-10-04/05: absolute fresh-recall cap M (0 = off)."""
        value = self._cfg("layout_turn_recall_max_tokens")
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    def _recall_overhead_tokens(self) -> int:
        """SPEC-WEFTCTX-10 REQ-10-05.3: tokens of the recall block framing
        (header, prefetch staleness note, trailing newline), measured by the
        plugin tokenizer from the actual render strings."""
        tok = self.engine.prompt_builder.tokenizer
        return tok(PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER + "\n")

    def _turn_recall_budget(self, marks: Dict[str, int]) -> int:
        """The fresh-recall token budget -- ONE formula shared by the legacy
        synchronous recall and the C-9b partial RRF rung (no drift)."""
        ratio = float(self._cfg("layout_turn_recall_ratio") or 0)
        # a floor in absolute tokens: chunk sizes do not shrink with the window, and a
        # recall smaller than a few chunks is useless on small windows
        budget = max(int(marks["high"] * ratio), int(self._cfg("layout_turn_recall_min_tokens") or 0)) if ratio > 0 else 0
        budget = min(budget, max(0, marks["high"] - marks["low"]) // 2)
        # SPEC-WEFTCTX-10 REQ-10-05.1/2: absolute cap M; R=0 -> 0; M=0/absent -> unchanged.
        cap = self._recall_max_tokens()
        if cap > 0 and budget > cap:
            budget = cap
        return budget

    def _turn_recall(self, prompt: List[Dict[str, Any]], query: str, marks: Dict[str, int], now: float) -> str:
        """Fresh retrieval for a new user turn, written once into its turn header (append-only,
        so the cached prefix is untouched). Skips events already present in the prompt.
        WEFTCTX-08: a thin wrapper over the ONE recall operation (`_recall_operation`) --
        the inline site and the background prefetch build run the SAME pipeline."""
        try:
            text, lines, _events = self._recall_operation(query, prompt, marks, now)
        except Exception as e:
            logger.warning(f"sawtooth: turn recall failed: {e}")
            return ""
        if text:
            self._record_injected_lines(self._ledger_cycle_id(), lines, source="inline_recall")
        return text

    def _recall_budget_reserve(self, marks: Dict[str, int]) -> Tuple[int, int]:
        """The recall budget after the REQ-10-05.3 framing reserve (header,
        staleness note, separators) when the absolute cap M is active. Returns
        ``(budget, line_overhead)``; budget 0 = recall disabled."""
        budget = self._turn_recall_budget(marks)
        line_overhead = 0
        cap = self._recall_max_tokens()
        if cap > 0:
            # SPEC-WEFTCTX-10 REQ-10-05.3: reserve the block framing (header,
            # staleness note, separators) from M before the chunk fill; the
            # rendered block is guarded in `_select_fill` (REQ-10-05.6).
            overhead = self._recall_overhead_tokens()
            if budget + overhead > cap:
                budget = cap - overhead
                line_overhead = self.engine.prompt_builder.tokenizer("\n")
            if budget <= 0:
                return 0, 0
        if budget <= 0:
            return 0, 0
        return budget, line_overhead

    def _select_fill(self, candidates, prompt: List[Dict[str, Any]], budget: int,
                     line_overhead: int, exclude_ids=frozenset()):
        """BUGFIX prefetch-recall-visibility-prefilter (fix2/fix3): the inline
        selection+fill helper -- the inline `_recall_operation` runs it over
        the in-memory candidates; the publish-time streaming twin
        (`_select_fill_stream`, metadata + store reads) applies the SAME
        filter+fill semantics through the shared `_fill_one` state: visibility
        filter (present keys + `id=<eid>]` markers + cycle ledger + same-text)
        -> tool cap -> ONE budget fill from the head of the ranked list -> M
        guard (REQ-10-05.6). `exclude_ids`: event ids that must NEVER be shown
        (the DB64 committed-tail window). Returns ``(lines, events)`` -- the
        budget survivors."""
        engine = self.engine
        present = engine._tail_event_keys(prompt)
        text_in_prompt = "".join(m["content"] for m in prompt if isinstance(m.get("content"), str))
        pool = [c for c in candidates
                if c.event_id not in exclude_ids
                and (c.type, c.content or "") not in present
                and f"id={c.event_id}]" not in text_in_prompt]
        # SPEC-WEFTCTX-10 REQ-10-02: cycle context ledger filter, BEFORE the
        # budget fill so freed room goes to new relevant candidates; the ONE
        # shared pipeline for inline and the background prefetch build.
        pool = self._cycle_filter_candidates(pool, prompt_messages=prompt)
        if self._cfg("recall_dedup_same_text"):
            # the same text under another id may already sit in the prompt
            # (an earlier recall block, the visible history)
            prompt_key = _router.text_key(text_in_prompt)
            def _shown(c):
                k = _router.text_key(str(c.content or ""))
                return len(k) >= 80 and k in prompt_key  # short texts match by accident
            pool = [c for c in pool if not _shown(c)]
        # WEFTCTX-06 REQ-06-03: cap tool candidates BEFORE the chunk render, so the
        # cap applies ONLY inside this [WEFTCTX RECALL] block (the two other
        # _fill_chunks callers -- the P1 provisional estimate and [RETRIEVED CONTEXT]
        # -- stay untouched). With the default limit 0 the pool is unchanged.
        pool = [_dc_replace(c, content=self._truncate_tool_content(c.type, c.content, c.event_id))
                for c in pool]
        chunks, _lost, pairs = self._fill_chunks(pool, budget, with_pairs=True,
                                                 line_overhead=line_overhead)
        if not chunks:
            return (), []
        cap = self._recall_max_tokens()
        if cap > 0:
            # SPEC-WEFTCTX-10 REQ-10-05.6: defensive render guard -- the final
            # block never exceeds M by the plugin tokenizer.
            tok = engine.prompt_builder.tokenizer
            prefix = RECALL_HEADER + "\n"
            while chunks and tok(prefix + "\n".join(chunks)) > cap:
                chunks.pop()
                pairs.pop()
            if not chunks:
                return (), []
        lines = tuple((c.event_id, text) for c, text in zip(pairs, chunks))
        events = [{"event_id": c.event_id, "score": c.score} for c in pairs]
        return lines, events

    def _recall_operation(self, query: str, prompt: List[Dict[str, Any]],
                          marks: Dict[str, int], now: float, *,
                          skip_tail_dedup: bool = False):
        """WEFTCTX-08 REQ-08-01: the ONE inline recall pipeline -- gather ->
        shared selection+fill (`_select_fill`: visibility filter -> same-text
        dedup -> tool cap -> recall-budget fill -> M guard) -> render -- over
        the CURRENT user message, at the inline site (synchronous, turn N).

        Returns ``(block_text, lines, events)``: ``block_text`` the rendered
        [WEFTCTX RECALL] block ("" when nothing fits), ``lines`` the budget
        survivors as ``(event_id, rendered_line)`` pairs, ``events`` the
        survivors as ``{event_id, score}`` dicts.

        `skip_tail_dedup` (the speculative gather only): the shared retrieval's
        protected-tail exclusion is stale at admission -- the exclusion is
        re-applied at publish time (core `_publish_prepared`).

        BUGFIX prefetch-recall-visibility-prefilter (fix2/fix3): the background
        prefetch build no longer runs this operation at capture -- it retains
        only the ranked candidate METADATA (`_recall_candidate_pool`:
        `(event_id, score, type, size)`, no content) and the ONE
        selection+fill runs at publish (`_recall_finalize`, streaming reads
        from the store) against the publish-time visibility view, BEFORE
        prepare/CAS."""
        budget, line_overhead = self._recall_budget_reserve(marks)
        if budget <= 0 or not query:
            return "", (), []
        engine = self.engine
        # BUGFIX prefetch-thin-pool: the P1 recall operation counts the fallback
        # triggers over the EFFECTIVE FRESH pool (protected tail + active cycle
        # ledger excluded), so inline and prefetch decide identically.
        fresh_ledger_ids = self._fresh_hint_event_ids()
        engine.context_router.reference_time = _dt.datetime.fromtimestamp(now or self.clock(), _dt.timezone.utc)
        try:
            if skip_tail_dedup:
                candidates = self._with_tail_dropped(
                    *engine._gather_retrieval(query, skip_tail_dedup=True,
                                              fresh_ledger_ids=fresh_ledger_ids))
            else:
                candidates = self._with_tail_dropped(
                    *engine._gather_retrieval(query, fresh_ledger_ids=fresh_ledger_ids))
        finally:
            engine.context_router.reference_time = None
        lines, events = self._select_fill(candidates, prompt, budget, line_overhead)
        if not lines:
            return "", (), []
        return RECALL_HEADER + "\n" + "\n".join(line for _, line in lines), lines, events

    def _recall_read_scope(self) -> Optional[frozenset]:
        """FIX-1 blocker 3: the authorized SEARCH scope of the recall retrieval.
        The router runs session-scoped (`indexer.search(query, session_id, ...)`,
        the wide fallback stays inside the same session); the bootstrap
        cross-session probe results are rendered once as
        `[CROSS-SESSION CANDIDATES]` pointers and are NEVER merged into the
        recall candidates. So the authorized read scope of the lazy publish
        reads is exactly the capturing engine session; None = the session /
        authority is UNKNOWN (the publish must fail closed, not read)."""
        sid = self.engine.session_id
        return frozenset({sid}) if sid else None

    def _recall_candidate_pool(self, query: str, *, skip_tail_dedup: bool = False,
                               anchor_current_event_id: Optional[str] = None):
        """BUGFIX prefetch-recall-visibility-prefilter (fix3): the heavy half of
        the background prefetch build -- retrieval + ranking ONLY, no
        prompt-dependent filter and NO budget fill at capture. The WHOLE
        ranked list (`-score`, `event_id`) is compressed into compact candidate
        METADATA `(event_id, score, type, size)` in ranked order and ONLY that
        is retained until publish (the ONE selection point): NO content and NO
        raw `RetrievalCandidate` survive the capture (owner decision
        2026-12-29), and NO prefix cut -- the 201st candidate and beyond stay
        selectable. Cheap guard first (PLAN-FIX3-r3 §4): ratio=0 / budget<=0
        -> the background never runs the heavy gather.

        Returns ``(pool, scope)`` -- the metadata and the authorized read scope
        captured WITH it (FIX-1 blocker 3): the publish lazy-reads are
        authorized only for rows of the capturing session(s); a None scope
        means the authority is unknown (fail-closed publish).

        FIX-2: `anchor_current_event_id` (immutable, pinned at ingest) is
        carried into the gather so the anchor snapshot excludes the current
        message by identity even after the active-turn tracking was cleared
        (post-commit prepare-job)."""
        scope = self._recall_read_scope()
        if not query:
            return (), scope
        marks = self.watermarks()
        if marks is None:
            return (), scope
        budget, _line_overhead = self._recall_budget_reserve(marks)
        if budget <= 0:
            return (), scope
        engine = self.engine
        # BUGFIX prefetch-thin-pool: the retained pool is still the FULL ranked
        # list (publish filters stay authoritative); only the fallback-trigger
        # decision inside `_gather_retrieval` uses the effective fresh pool
        # (protected tail + active cycle ledger event IDs, read once).
        fresh_ledger_ids = self._fresh_hint_event_ids()
        engine.context_router.reference_time = _dt.datetime.fromtimestamp(self.clock(), _dt.timezone.utc)
        try:
            if skip_tail_dedup:
                candidates = self._with_tail_dropped(
                    *engine._gather_retrieval(query, skip_tail_dedup=True,
                                              fresh_ledger_ids=fresh_ledger_ids,
                                              anchor_current_event_id=anchor_current_event_id))
            else:
                candidates = self._with_tail_dropped(
                    *engine._gather_retrieval(query, fresh_ledger_ids=fresh_ledger_ids,
                                              anchor_current_event_id=anchor_current_event_id))
        finally:
            engine.context_router.reference_time = None
        ranked = sorted(candidates, key=lambda c: (-c.score, c.event_id))
        return (tuple((c.event_id, c.score, c.type, len(c.content or ""))
                      for c in ranked), scope)

    def _publish_visibility_view(self) -> List[Dict[str, Any]]:
        """BUGFIX prefetch-recall-visibility-prefilter (fix2): the prompt
        visibility available to the publish-time selection (after COMMITTED turn
        N): cold-restore aware (`_ensure_loaded` restores P1/overrides after a
        restart) + the frozen P1 of the current cycle + the message overrides
        actually shown -- INCLUDING turn N's own override when it is already
        written (publish runs after N's render; there is no capture-time race).
        The cycle ledger is read fresh inside `_cycle_filter_candidates`; the
        host tail / request prefix are not sawtooth state -- the committed-tail
        exclusion is the DB64 window passed as `exclude_ids` (core
        `_publish_prepared`, window unchanged)."""
        self._ensure_loaded()
        view: List[Dict[str, Any]] = []
        cycle = self.cycle
        if cycle:
            p1 = (cycle.get("snapshot") or {}).get("p1")
            if isinstance(p1, dict):
                view.append(p1)
        for msg in self.overrides.values():
            if isinstance(msg, dict):
                view.append(msg)
        return view

    def _publish_snapshot(self, scope=_SCOPE_UNSET) -> Dict[str, Any]:
        """BUGFIX prefetch-recall-visibility-prefilter (fix3): the immutable
        publish-time snapshot -- taken by core under the SHORT
        `_lifecycle_lock` right after COMMITTED turn N (PLAN-FIX3-r3 §3.1/§7):
        the frozen visibility view (cold-restore aware), the marks/budget
        (`_recall_budget_reserve`, framing included) and the cycle ledger
        state. FIX-1 blocker 1: the snapshot ALSO pins every selector input
        for the whole background finalize (same-text flag, tool-cap limit,
        `retrieved_min_partial_tokens`, absolute cap M) -- a concurrent config
        change cannot alter an in-flight selection. FIX-1 blocker 3: it carries
        the authorized read `scope` captured with the retrieval (an explicit
        None = unknown authority -> the selection fails closed). The heavy half
        (store content reads, full-text filters, fill) runs OUTSIDE the lock on
        this snapshot; core re-checks generation/session/cycle under the lock
        before mark_prepared. A failed DB64 read is the CALLER's fail-closed
        responsibility (not taken here)."""
        marks = self.watermarks()
        if marks is None:
            return {"ready": False}
        budget, line_overhead = self._recall_budget_reserve(marks)
        view = self._publish_visibility_view()
        ledger = self._cycle_context_block(prompt_messages=view)
        cycle = self.cycle
        return {"ready": True, "budget": budget, "line_overhead": line_overhead,
                "view": view, "ledger": ledger,
                "cycle_id": int(cycle["cycle_id"]) if cycle else None,
                "session_id": self._session(),
                "scope": (self._recall_read_scope() if scope is _SCOPE_UNSET
                          else scope),
                "same_text": bool(self._cfg("recall_dedup_same_text")),
                "tool_cap": int(self._cfg("context_tool_output_max_chars") or 0),
                "min_partial": int(self.engine.config.get(
                    "retrieved_min_partial_tokens") or 0),
                "cap": self._recall_max_tokens()}

    def _recall_finalize(self, pool, *, exclude_ids=frozenset(), snapshot=None):
        """BUGFIX prefetch-recall-visibility-prefilter (fix3): the ONE final
        selection at publish (after COMMITTED turn N, BEFORE prepare/CAS).
        `pool` is the ranked METADATA captured at admission --
        `((event_id, score, type, size), ...)`, NO content retained; the
        content of the candidates the selection actually reaches is read from
        the store in small ranked-order batches (`_select_fill_stream`),
        authorized by the snapshot's captured read `scope`. `exclude_ids`
        (DB64 window), the publish-time visibility view, the ledger, same-text
        and `id=`-marker filters and ONE stateful budget fill apply exactly as
        the inline path (M=20000 framing reserve, tool cap, same-text 79/80
        included). `snapshot`: the immutable snapshot taken under the short
        lock by core (None -> taken here: standalone / tests). Returns
        ``(lines, events, stop_reason)`` -- the FINAL confirmed set (only it
        goes into the packet and the CAS; nothing is added after the commit)
        plus the per-call stop reason (FIX-1: the trace reads it from THIS
        result, not a global field)."""
        if snapshot is None:
            snapshot = self._publish_snapshot()
        if not snapshot.get("ready"):
            return (), [], "sawtooth_disabled"
        if snapshot["budget"] <= 0:
            return (), [], "budget_disabled"
        return self._select_fill_stream(pool, snapshot, exclude_ids=exclude_ids)

    def _select_fill_stream(self, meta_refs, snapshot, *, exclude_ids=frozenset(),
                            read_batch: int = 8):
        """BUGFIX fix3: the publish-time streaming selection over the ranked
        candidate METADATA -- the ONE stateful fill shared with the inline
        path (`_fill_state`/`_fill_one`, the exact `_fill_chunks` predicate):
        walk the ranked list once; cheap id-only filters BEFORE any store read
        (DB64 `exclude_ids`, `id=<eid>]` markers in the frozen view text,
        ledger event ids); read the rest in small ranked-order batches (never
        a fetchall of the whole list) and apply the full-text filters to the
        FULL original text (visibility `(type, content)`, same-text >=80,
        ledger prefix-key) and THEN the tool cap; feed the shared fill; a
        candidate that does not fit does NOT stop the walk (same as
        `_fill_chunks`: continue to the next); reading stops only when the
        budget is filled (`used >= budget`, the exact `_fill_chunks`
        predicate) or the source is exhausted. FIX-1 blocker 2: the fill state
        keeps LIGHT refs only -- selected rows are recorded as
        `(event_id, score)` tuples, never raw candidates/content, and each
        processed batch's rows are released immediately. FIX-1 blocker 3: every
        read row is checked against the snapshot's captured read `scope` (a
        row of another session is excluded, the walk continues; an UNKNOWN
        scope with candidates to read raises -- fail-closed publish, never an
        empty result). A missing/revoked row or a `type`/`size` mismatch
        against the capture snapshot excludes the candidate and continues; a
        fetch I/O error PROPAGATES. Byte-for-byte identical to the inline
        `_select_fill` on the same fixed input (PLAN-FIX3-r3 §3.3).
        """
        engine = self.engine
        view = snapshot["view"]
        budget = int(snapshot["budget"])
        line_overhead = int(snapshot["line_overhead"])
        ledger_active, ledger_ids, ledger_keys = snapshot["ledger"]
        # FIX-1 blocker 1: every selector input comes from the immutable
        # snapshot (pinned at capture) -- a concurrent config change cannot
        # alter an in-flight selection.
        scope = snapshot["scope"]
        same_text = bool(snapshot["same_text"])
        tool_cap = int(snapshot["tool_cap"])
        cap = int(snapshot["cap"])
        # ONE normalization of the view/ledger/prompt state (the inline
        # `_select_fill` computes exactly the same context)
        present = engine._tail_event_keys(view)
        text_in_prompt = "".join(m["content"] for m in view
                                 if isinstance(m.get("content"), str))
        prompt_key = _router.text_key(text_in_prompt) if same_text else ""
        tok = engine.prompt_builder.tokenizer
        st = self._fill_state(budget, line_overhead,
                              min_partial=int(snapshot["min_partial"]),
                              light=True)
        ordered = sorted(meta_refs, key=lambda m: (-m[1], m[0]))
        # FIX-1 blocker 3: unknown authority with candidates to read -> fail
        # closed (an empty pool needs no read and stays a normal empty set)
        if scope is None and ordered:
            raise RuntimeError("recall publish read scope unknown -- refusing to read")
        store = engine.store
        i, n = 0, len(ordered)
        filled = False

        def _id_excluded(eid_c, ctype_c):
            # cheap id-only filters BEFORE the store read
            return (eid_c in exclude_ids or f"id={eid_c}]" in text_in_prompt
                    or (ledger_active and eid_c in ledger_ids))

        while i < n:
            # the exact `_fill_chunks` stop predicate: with the budget used up
            # no later line can fit (whole or partial) -- stop, read no more
            if st["used"] >= budget:
                filled = True
                break
            eid, score, ctype, size = ordered[i]
            if _id_excluded(eid, ctype):
                i += 1
                continue
            batch = [ordered[i]]
            i += 1
            while i < n and len(batch) < read_batch:
                nxt = ordered[i]
                i += 1
                if _id_excluded(nxt[0], nxt[2]):
                    continue
                batch.append(nxt)
            # small ranked-order batch read; an I/O error propagates (fail
            # publish in core -- never an empty result)
            rows = store.fetch_events_by_ids([m[0] for m in batch])
            for eid, score, ctype, size in batch:
                row = rows.get(eid)
                content = (row or {}).get("content") or ""
                # FIX-1 blocker 3: the lazy read is authorized by the ORIGINAL
                # capture scope -- a row that moved to another session
                # (rebind/misrouted id) is excluded and the walk continues
                # existence/availability + scope + the capture-snapshot
                # type/size check + the visibility filter on the FULL text
                if (row is None or row.get("session_id") not in scope
                        or row.get("type") != ctype or len(content) != size
                        or (ctype, content) in present):
                    continue
                if same_text:
                    k = _router.text_key(content)
                    if len(k) >= 80 and k in prompt_key:
                        continue
                if ledger_active:
                    h = _prefix_key_hash(_TYPE_ROLES.get(ctype, ""), content)
                    if h and h in ledger_keys:
                        continue
                cand = _router.RetrievalCandidate(event_id=eid, score=score,
                                                  content=content, type=ctype,
                                                  timestamp=row.get("timestamp") or "")
                # tool cap AFTER the full-text filters, BEFORE the fill (the
                # shared `_truncate_tool_content` with the SNAPSHOT-pinned
                # limit; user/assistant untouched)
                cand = _dc_replace(cand, content=self._truncate_tool_content(
                    ctype, content, eid, limit=tool_cap))
                self._fill_one(st, cand)
            # FIX-1 blocker 2: release the processed batch rows (raw content of
            # up to read_batch events) and the last candidate/content refs
            # immediately -- nothing raw survives the batch
            rows = None
            content = None
            cand = None
        # trace honesty (PLAN-FIX3-r3 §8 / FIX-1): `budget_filled` ONLY when
        # the walk actually stopped on the used-up budget with candidates left;
        # a naturally finished list (even with room < min_partial) is
        # `source_exhausted`; defensive/error stops are separate (`incomplete`
        # below / core `failure`)
        stop = "budget_filled" if filled else "source_exhausted"
        chunks, pairs = st["chunks"], st["pairs"]
        if not chunks:
            return (), [], stop
        if cap > 0:
            # SPEC-WEFTCTX-10 REQ-10-05.6: defensive render guard -- the final
            # block never exceeds M by the plugin tokenizer. A guard pop is a
            # DEFENSIVE stop: traced `incomplete`, never as an exhaustion.
            prefix = RECALL_HEADER + "\n"
            guarded = False
            while chunks and tok(prefix + "\n".join(chunks)) > cap:
                chunks.pop()
                pairs.pop()
                guarded = True
            if not chunks:
                return (), [], "incomplete"
            if guarded:
                stop = "incomplete"
        # FIX-1 blocker 2: pairs are LIGHT `(event_id, score)` refs -- the
        # result carries only rendered lines and compact events
        lines = tuple((eid, text) for (eid, _score), text in zip(pairs, chunks))
        events = [{"event_id": eid, "score": score} for eid, score in pairs]
        return lines, events, stop

    # --- C6a: shared prepare-policy routing (both optional-retrieval sites) --------------

    def _prepare_policy_config(self) -> PolicyConfig:
        """C5 config slice for the shared C1 policy resolution. WEFTCTX-06 phase 03
        (REQ-06-04/06): the voice config flags stay removed; the fast voice mode is
        the per-turn host input `chat_voice_mode` (TurnContext.chat_voice_mode),
        not a config key."""
        return PolicyConfig(
            mode_text=str(self._cfg("context_prepare_mode_text") or "inline"),
        )

    def _resolve_prepare_decision(self):
        """C6a: ONE shared policy decision (C1 resolve_policy) for both actual
        optional-retrieval sites -- reuse (new user header -> _turn_recall) and
        rebuild (_rebuild -> _retrieve).

        The ONLY trust source is the typed trusted host TurnContext injected on the
        engine (production capture is C10; tests inject a mock typed trusted host
        context). Trust is NEVER inferred from message
        text, profile, or env (ADR-C-01); no parallel source metadata (C10).

        WEFTCTX-06 REQ-06-04: the SEPARATE per-turn host input `chat_voice_mode`
        (TurnContext field) also feeds the decision -- True forces PREFETCH even
        when mode_text=inline; absent/False keeps the text-configured behaviour.

        Config-first (owner decision 2026-12-27 16:27 MSK): with NO typed trusted
        turn (host without a durable message_uid, or the producer cleared the
        context) the mode comes from `mode_text` too -- inline/shadow/off apply
        literally; ONLY prefetch falls back to INLINE
        (`no_trusted_turn_prefetch_fallback_inline`), because the packet pipeline
        cannot run without an admitted context (dead-end guard)."""
        tc = getattr(self.engine, "_trusted_turn_context", None)
        if not isinstance(tc, TurnContext):
            decision = resolve_policy(SourceMode.UNKNOWN, self._prepare_policy_config(), None)
            if decision.mode is AssemblyMode.PREFETCH:
                return PolicyDecision(AssemblyMode.INLINE, False,
                                      "no_trusted_turn_prefetch_fallback_inline")
            return decision
        return resolve_policy(tc.source_mode, self._prepare_policy_config(), tc.chat_voice_mode)

    def _optional_mode_active(self) -> bool:
        """True when the shared decision is an explicitly enabled optional mode
        (off/prefetch): optional auto retrieval is suppressed / fallback-only.
        inline (default) and shadow keep the exact legacy synchronous path."""
        decision = getattr(self, "_current_prepare_decision", None)
        return decision is not None and decision.mode in (AssemblyMode.OFF, AssemblyMode.PREFETCH)

    def _reuse_recall(self, prompt: List[Dict[str, Any]], live_tail: List[Dict[str, Any]],
                      query: str, marks: Dict[str, int], now: float) -> str:
        """C6a routing of the REUSE optional-retrieval site (the _turn_recall call
        behind a new user header). INLINE/SHADOW -> the exact legacy synchronous
        recall (shadow = the same canonical bytes/state as inline; it is NOT a
        second synchronous path and runs no separate experiment). OFF -> the
        optional auto retrieval is suppressed (the mandatory header / tail /
        user+tool groups stay). PREFETCH -> never a synchronous heavy gather:
        consult the shared C1 prepared-packet decision; C7 applies the packet
        ONLY on a confirmed durable commit (rendered ephemeral recall block);
        every other (tail-only) outcome surfaces the ONE static fallback hint
        (C-9a) and keeps the mandatory-tail safe fallback. The hint is carried
        at most ONCE per assembled prompt: the rebuild-site copy in the frozen
        P1 (or an earlier turn header) already carries it, so the header copy is
        added only while the prompt does not have it yet."""
        decision = getattr(self, "_current_prepare_decision", None)
        mode = decision.mode if decision is not None else AssemblyMode.INLINE
        if mode in (AssemblyMode.INLINE, AssemblyMode.SHADOW):
            return self._turn_recall(prompt, query, marks, now)
        if mode is AssemblyMode.PREFETCH:
            # C7: a CONFIRMED durable apply returns the rendered ephemeral recall
            # block. C-9a (REQ-05-32): every typed tail-only outcome instead
            # surfaces the static visible hint, so the agent KNOWS retrieval was
            # degraded and can fall back to the manual memory tools. WEFTCTX-08:
            # the N+1 apply re-filters the assembled block against THIS prompt --
            # the full prompt text is passed to the consult for that filter.
            prompt_text = "".join(m["content"] for m in prompt
                                  if isinstance(m.get("content"), str))
            applied = self._prefetch_consult(query, live_tail, prompt_text)
            if applied:
                return applied[0]
            return "" if TAIL_ONLY_FALLBACK_HINT in prompt_text else TAIL_ONLY_FALLBACK_HINT
        return ""

    def _defer_prefetch_rebuild(self, query: str, reason: str) -> bool:
        """WEFTCTX-08 REQ-08-05 (variant A): launch the background preparation of
        a PREFETCH rebuild -- the heavy retrieval (`_retrieve`, the same pipeline
        step the synchronous rebuild runs) over the CURRENT user message of turn
        N, on the engine's single prepare executor. The LLM never waits: the
        caller falls through to the reuse path (old snapshot) and the prepared
        result is applied by `_rebuild` at the NEXT select (turn N+1, with the
        `PREFETCH_STALENESS_NOTE`). Returns True when the preparation is pending
        (or already pending for this cycle -- no second launch), False when it
        could NOT be launched and the caller must rebuild synchronously.

        The background job runs ONLY the retrieval; the prompt-present filter,
        tool-cap, `_fill_chunks(r_budget)` and render stay in `_rebuild` at
        apply time -- they depend on the N+1 prompt state and budget, and the
        filter against the N+1 prompt is mandatory (the N+1 tail may already
        carry an event the N retrieval surfaced)."""
        if not query or self.cycle is None:
            return False
        session = self._session()
        cycle_id = self.cycle["cycle_id"]
        existing = self._deferred_rebuild
        if existing is not None and existing["session_id"] == session \
                and existing["cycle_id"] == cycle_id:
            return True                              # already pending: wait for it
        now = self.clock()
        slot: Dict[str, Any] = {"query": query, "reason": reason,
                                "session_id": session, "cycle_id": cycle_id,
                                "done": False, "result": None}
        self._deferred_rebuild = slot
        executor = getattr(self.engine, "_prepare_executor", None)
        if executor is None:
            self._deferred_rebuild = None
            return False
        def _job():
            try:
                result = self._retrieve(query, now)
            except Exception as e:
                logger.warning(f"sawtooth: deferred rebuild retrieval failed: {e}")
                result = []
            # publish ONLY while the slot is still ours (never resurrect a
            # slot cleared by reset()/a sync rebuild/a replaced launch)
            if self._deferred_rebuild is slot:
                slot["result"] = result
                slot["done"] = True
        try:
            executor.submit(_job)
        except Exception as e:
            logger.warning(f"sawtooth: deferred rebuild submit failed: {e}")
            self._deferred_rebuild = None
            return False
        return True

    def _rebuild_retrieve(self, query: str, now: float) -> List[Any]:
        """C6a routing of the REBUILD optional-retrieval site (_retrieve). The same
        shared decision as the reuse site. WEFTCTX-08 REQ-08-03: ONE pipeline in
        every active mode -- INLINE/SHADOW/PREFETCH all build [RETRIEVED CONTEXT]
        from the full synchronous retrieval of the current message (the rebuild
        site no longer consults the prepared packet; the confirmed packet apply
        and the n+1 staleness note live at the reuse site only). OFF -> no
        retrieval (tail-only; optional auto search suppressed)."""
        decision = getattr(self, "_current_prepare_decision", None)
        mode = decision.mode if decision is not None else AssemblyMode.INLINE
        if mode is AssemblyMode.OFF:
            return []
        return self._retrieve(query, now)

    def _prefetch_consult(self, query: str, live_tail: List[Dict[str, Any]],
                          prompt_text: str = ""):
        """C6a PREFETCH: a bounded typed consult of the shared C1 prepared-packet
        decision (try_attach: successor claim + LIVE policy + operation deadline +
        ACL/forget revisions) for the CURRENT admitted turn -- never a synchronous
        heavy gather, no global router clock touched.

        C7 (this is the ONE point where the packet is applied): after a passing
        FULL/PARTIAL decision the packet is materialized and committed durably
        (:meth:`_c7_apply` -- batched ref resolution + materialize_override + the
        store CAS confirmed commit by generation). ONLY a CONFIRMED commit renders
        the ephemeral block and traces ``canonical_attached: True``; the returned
        ``(recall_text, candidates)`` feed the reuse/recall and rebuild sites.
        Deadline/stale/mode-switch/not-ready/not-admitted -> tail-only: the packet
        is NOT applied, nothing is materialized, no durable commit happens, and
        the trace stays ``canonical_attached: False``. Absent packet/context ->
        typed ``packet_absent_tail_only``; nothing attaches late (n->n+2 / tool /
        retry / post-readiness are rejected by the claim and the admission CAS)."""
        # BUGFIX fix3: no stale display across consults -- `displayed_refs`
        # always reports THIS consult's confirmed render (or 0).
        self._last_attached_displayed = []
        tc = getattr(self.engine, "_trusted_turn_context", None)
        packet = getattr(self.engine, "_prepared_packet", None)
        base = {"session_id": self._session(), "canonical_attached": False}
        if not isinstance(tc, TurnContext) or not isinstance(packet, PreparedPacket):
            self._trace_event("c6a_prefetch_decision",
                              {**base, "status": "none", "outcome": "packet_absent_tail_only"})
            return None
        # C6a fix (REQ-05-34 8d): ONE configured deadline bounds the WHOLE operation --
        # the coerce-validated budget (coerce_deadline_ms inside AttachDeadline) IS the
        # try_attach budget (never the hardcoded cap), and an expired deadline gates the
        # PUBLISH: a late result is traced tail-only WITHOUT status/candidate_refs.
        deadline = AttachDeadline(self._cfg("context_prepare_attach_deadline_ms")).start()
        op_start = time.monotonic()
        try:
            result = try_attach(packet, tc, self._prepare_policy_config(), live_tail,
                                deadline.deadline_ms, op_start)
        except Exception as e:  # the optional consult must never fail the request
            logger.warning(f"sawtooth: prefetch decision failed: {e}")
            self._trace_event("c6a_prefetch_decision",
                              {**base, "status": "none", "outcome": "decision_error_tail_only"})
            return None
        if deadline.expired():
            self._trace_event("c6a_prefetch_decision",
                              {**base, "status": "none",
                               "outcome": "deadline_exceeded_tail_only"})
            return None
        if result.status in (AttachStatus.FULL, AttachStatus.PARTIAL):
            # C7: the confirmed application -- batched resolve + materialize + the
            # durable CAS commit. Only a confirmed commit is canonical_attached.
            applied, commit_reason, resolved = self._c7_apply(result, tc, packet,
                                                              live_tail, prompt_text)
            if applied is not None:
                self._trace_event("c6a_prefetch_decision",
                                  {**base, "canonical_attached": True,
                                   "status": result.status.value, "outcome": result.reason,
                                   # BUGFIX fix3: the three counters stay separate:
                                   # proposed refs / store-resolved refs / factual
                                   # display (the render only filters the confirmed
                                   # set -- never adds)
                                   "candidate_refs": len(result.attached_refs),
                                   "resolved_confirmed_refs": resolved,
                                   "displayed_refs": len(self._last_attached_displayed),
                                   "generation": result.generation, "commit": commit_reason})
                return applied
            # not confirmed (no admission / frozen opportunity / stale generation /
            # revision change / conflict / unresolved refs): tail-only, the packet is
            # NOT applied and NO canonical state changed (REQ-05-55a). FIX-1:
            # `resolved_refs` here is NOT a confirmed count (nothing committed) --
            # `resolved_confirmed_refs` stays exclusive to the confirmed trace.
            self._trace_event("c6a_prefetch_decision",
                              {**base, "status": result.status.value, "outcome": result.reason,
                               "candidate_refs": len(result.attached_refs),
                               "resolved_refs": resolved,
                               "commit": commit_reason})
            return None
        self._trace_event("c6a_prefetch_decision",
                          {**base, "status": result.status.value, "outcome": result.reason,
                           "candidate_refs": len(result.attached_refs)})
        return None

    def _c7_apply(self, result, tc: TurnContext, packet: PreparedPacket,
                  live_tail: List[Dict[str, Any]], prompt_text: str = ""):
        """C7 confirmed application of a passing FULL/PARTIAL decision.

        Ordered, fail-closed steps: (1) resolve the validated attached refs with
        ONE batched store query (AC-05-33a; ids absent from the store -- revoked/
        deleted -- drop out, making the attach partial, never failing it,
        AC-05-33b); (2) materialize the override ONLY from the validated+resolved
        subset (:func:`materialize_override`, B4); (3) the durable CONFIRMED
        commit -- the store CAS checks the admitted ordinal's frozen bound
        decision atomically with the materialization (stale generation / frozen
        opportunity / not admitted / revision change fail closed; the same
        generation commits idempotently on retry/resume, AC-05-33d); (4) render
        the EPHEMERAL recall block from the rights-checked refs (AC-05-33f -- the
        candidate refs are never persisted as canonical content; the rendered
        turn header is saved by the existing override mechanism).

        Returns ``((recall_text, candidates), commit_reason, resolved_count)`` --
        ``recall_text``/``candidates`` are None unless the commit was
        CONFIRMED; ``resolved_count`` is the store-resolved subset size (the
        trace's `resolved_confirmed_refs`, BUGFIX fix3)."""
        store = self.engine.store
        # 1. batched ref resolution: ONE query for the whole attached subset
        resolved = store.fetch_events_by_ids(result.attached_refs)
        live_refs = [eid for eid in result.attached_refs if eid in resolved]
        if not live_refs:
            return None, "refs_unresolved_tail_only", 0
        # 2. materialize ONLY from the validated + resolved subset
        adjusted = _dc_replace(result, attached_refs=tuple(live_refs))
        override = materialize_override(packet, live_tail, adjusted)
        if override is None:
            return None, "materialize_rejected_tail_only", len(live_refs)
        # 3. durable confirmed commit (atomic CAS by generation; idempotent retry)
        ok, reason = store.confirm_generation(
            profile_id=tc.profile_id, host_scope=tc.host_scope, session_id=tc.session_id,
            ordinal=tc.admission_ordinal, generation_id=result.generation,
            bound_uid=result.bound_uid, cycle_id=tc.cycle_id, status=result.status.value,
            override=override, acl_revision=tc.acl_revision, forget_revision=tc.forget_revision)
        if not ok:
            return None, f"commit_{reason}_tail_only", len(live_refs)
        # 4. ephemeral render of the assembled block (never canonical refs)
        text = self._render_attached_recall(packet, live_refs, prompt_text,
                                           live_tail=live_tail)
        candidates = [self._candidate_for_event(packet, resolved[eid]) for eid in live_refs]
        return (text, candidates), reason, len(live_refs)

    def _render_attached_recall(self, packet: PreparedPacket, live_refs: List[str],
                                prompt_text: str = "", live_tail=None) -> str:
        """The ephemeral recall block of the CONFIRMED apply (rendered AFTER the
        rights checks; the block itself is transient prompt content -- the durable
        artifact is the confirmed generation commit, the candidate refs are never
        written to canonical storage).

        WEFTCTX-08 REQ-08-01.5/02: the block IS the packet's assembled result --
        ``recall_lines``: the SAME budgeted, tool-capped render the inline
        `_turn_recall` produces for the previous user message (the unbudgeted
        attached render is gone). Applied at N+1 with the one-turn staleness
        note; a line is NOT shown again when its event no longer resolves
        (rights -- absent from ``live_refs``) or is ALREADY in the N+1 prompt
        (an earlier insert / retrieved block, matched by its `id=<event_id>]`
        marker, or the same text under ``recall_dedup_same_text``). SPEC-WEFTCTX-10:
        the current cycle ledger is re-checked here too (event_id or exact
        prefix-key match) and the actually shown lines are recorded in the
        ledger. Returns "" when nothing is left to show."""
        live = set(live_refs)
        cycle_id = self._ledger_cycle_id()
        active, ledger_events, prefix_keys = self._cycle_context_block(
            cycle_id, prompt_messages=live_tail or ())
        lines = []
        for eid, line in packet.recall_lines:
            if eid not in live or f"id={eid}]" in prompt_text:
                continue
            if active:
                if eid in ledger_events:
                    continue
                h = _line_prefix_hash(line)
                if h and h in prefix_keys:
                    continue
            lines.append((eid, line))
        if self._cfg("recall_dedup_same_text") and lines:
            prompt_key = _router.text_key(prompt_text)
            def _shown(line):
                content = line.split("] ", 1)[1] if "] " in line else line
                k = _router.text_key(content)
                return len(k) >= 80 and k in prompt_key  # short texts match by accident
            lines = [(eid, l) for eid, l in lines if not _shown(l)]
        # BUGFIX prefetch-recall-visibility-prefilter (fix2): NO refill -- the
        # confirmed set is final (selected ONCE at publish, before the CAS).
        # The render only filters/trims these confirmed lines (rights, already
        # visible at N+1, ledger); it NEVER adds a new event id. The trace
        # reports the factual display (`_last_attached_displayed`).
        if not lines:
            self._last_attached_displayed = []
            return ""
        cap = self._recall_max_tokens()
        if cap > 0:
            # SPEC-WEFTCTX-10 REQ-10-05.6: a prepared packet built with a larger
            # budget must not be attached above the active cap M.
            prefix = PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER + "\n"
            tok = self.engine.prompt_builder.tokenizer
            while lines and tok(prefix + "\n".join(line for _, line in lines)) > cap:
                lines.pop()
            if not lines:
                self._last_attached_displayed = []
                return ""
        self._record_injected_lines(cycle_id, lines, source="prefetch_attach")
        self._last_attached_displayed = [eid for eid, _ in lines]
        # Minimal scheme (owner decision 2026-12-26): the attached recall is
        # built from the PREVIOUS turn's query -- the note carries the one-turn
        # (n+1) lag and the search mandate. Reached ONLY by the confirmed packet
        # apply (_c7_apply): never inline/shadow/off.
        return (PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER + "\n"
                + "\n".join(line for _, line in lines))

    def _candidate_for_event(self, packet: PreparedPacket, row: Dict[str, Any]):
        """A rebuild-site candidate from a resolved attached ref (score from the
        ref's metadata hint -- never raw hint text, B4)."""
        score = 0.0
        for ref in packet.refs:
            if ref.event_id == row["event_id"]:
                for k, v in ref.meta:
                    if k == "score":
                        try:
                            score = float(v)
                        except ValueError:
                            score = 0.0
                break
        return _router.RetrievalCandidate(event_id=row["event_id"], score=score,
                                          content=row["content"] or "", type=row["type"],
                                          timestamp=row["timestamp"] or "")

    def _fill_state(self, budget: int, line_overhead: int, *,
                    min_partial=None, light: bool = False) -> Dict[str, Any]:
        """BUGFIX fix3: the ONE stateful fill state (unified `used`/remaining
        and line overhead) shared by the inline `_fill_chunks` and the
        publish-time `_select_fill_stream` -- a single fill algorithm.
        `min_partial`: the pinned `retrieved_min_partial_tokens` (None = read
        the live config: the inline/P1 callers). FIX-1 blocker 2 (`light`):
        selected rows are recorded as `(event_id, score)` tuples instead of the
        raw candidate -- the streaming state never retains full content of a
        selected (possibly head-sliced) event."""
        return {"chunks": [], "used": 0, "lost": [], "pairs": [],
                "budget": budget, "line_overhead": line_overhead,
                "min_partial": (int(self.engine.config.get(
                    "retrieved_min_partial_tokens") or 0) if min_partial is None
                    else int(min_partial)),
                "light": light}

    def _fill_one(self, st: Dict[str, Any], cand) -> bool:
        """The per-candidate step of the shared fill (the exact former
        `_fill_chunks` body, byte-identical): whole chunk, then one head slice
        (partial); a candidate that does not fit is recorded lost and the
        caller CONTINUES with the next one. Returns True when added. The pair
        record follows the state mode: the raw candidate (legacy
        `_fill_chunks` callers -- P1/rebuild `[RETRIEVED CONTEXT]` need the
        objects) or the light `(event_id, score)` ref (streaming)."""
        engine = self.engine
        tok = engine.prompt_builder.tokenizer
        header = f"[{cand.type} id={cand.event_id}] "
        text = header + (cand.content or "")
        budget, line_overhead = st["budget"], st["line_overhead"]
        ref = (cand.event_id, cand.score) if st["light"] else cand
        cost = tok(text) + line_overhead
        if st["used"] + cost <= budget:
            st["chunks"].append(text)
            st["used"] += cost
            st["pairs"].append(ref)
            return True
        room = budget - st["used"]
        if room - line_overhead >= st["min_partial"]:
            sliced = (cand.content or "")[: room * 3]
            while sliced and tok(header + sliced) + line_overhead > room:
                sliced = sliced[: int(len(sliced) * 0.9)]
            if sliced:
                st["chunks"].append(header + sliced)
                st["used"] += tok(header + sliced) + line_overhead
                st["pairs"].append(ref)
                return True
        st["lost"].append({"event_id": cand.event_id, "reason": "retrieved_budget"})
        return False

    def _fill_chunks(self, pool, budget: int, with_pairs: bool = False, line_overhead: int = 0):
        """Deterministic budgeted rendering of candidates: whole chunks, then one head slice.
        WEFTCTX-08: ``with_pairs=True`` additionally returns the consumed candidates
        (aligned 1:1 with ``chunks``) -- the recall operation needs the event ids of
        the budget survivors; the default two-tuple return is unchanged for the
        other callers (P1/rebuild, `[RETRIEVED CONTEXT]` -- untouched). BUGFIX
        fix3: the loop body is the shared stateful `_fill_one` (same order, same
        bytes); ``line_overhead`` (SPEC-WEFTCTX-10, default 0) charges the
        per-line separator tokens of the joined recall block."""
        pool = sorted(pool, key=lambda c: (-c.score, c.event_id))
        st = self._fill_state(budget, line_overhead)
        for cand in pool:
            self._fill_one(st, cand)
        if with_pairs:
            return st["chunks"], st["lost"], st["pairs"]
        return st["chunks"], st["lost"]

    def _truncate_tool_content(self, ctype: str, content: Optional[str], event_id: str,
                               limit: Optional[int] = None) -> str:
        """WEFTCTX-06 REQ-06-03: the ONE tool-cap helper for the `[WEFTCTX RECALL]`
        pipeline (`_recall_operation` -- shared by the inline `_turn_recall` and the
        background prefetch build; WEFTCTX-08: the N+1 attached render uses the
        already-capped assembled lines and never re-caps).

        Caps ONLY tool candidates (`tool_call`/`tool_output`) at
        `context_tool_output_max_chars` characters: first N chars, then one note
        line carrying the candidate's event id (the same `events.id` that
        `fetch_event` resolves). Default 0 -- or a non-tool type -- returns the
        content unchanged (byte-identical output). user/assistant and everything
        outside the RECALL block never reach this helper. FIX-1 blocker 1:
        `limit` overrides the config value -- the streaming selection passes
        its snapshot-pinned `context_tool_output_max_chars`."""
        if limit is None:
            limit = int(self._cfg("context_tool_output_max_chars") or 0)
        else:
            limit = int(limit)
        content = content or ""
        if limit <= 0 or ctype not in ("tool_call", "tool_output") or len(content) <= limit:
            return content
        return (content[:limit] + "\n"
                + f"ответ обрезан; полную версию запроси по идентификатору события {event_id}")

    def _truncate_last(self, snap, out, tail, tail_keys, already_sent, marks):
        """Shrink only the newest host message (never the frozen prefix), and only when that
        message alone exceeds a whole cycle's growth gap H - L. Target: stay below H."""
        if not tail or tail_keys[-1] in already_sent or tail_keys[-1] in self.overrides:
            return None
        last = tail[-1]
        if not self._oversized(tail_keys[-1], last, marks):
            return None
        others = self.calibrated(self._estimate_out(snap, out, tail_keys)) - self.calibrated(self.tokens(tail_keys[-1], last))
        room = marks["high"] - others - 64
        shrunk = self._shrunk(last, room)
        if shrunk is None:
            return None
        content = last["content"]
        keep_chars = len(shrunk["content"])
        self._store_override(tail_keys[-1], "truncated", shrunk)
        self._trace_event("overflow_truncate", {"chars_before": len(content), "chars_after": keep_chars})
        return out[:-1] + [shrunk]

    # --- rebuild ----------------------------------------------------------------

    def _rebuild(self, reason, host_messages, keys, system_prompt, request_prefix, head_hash,
                 current_user_message, marks, now, detail=None,
                 prepared_candidates: Optional[List[Any]] = None):
        started = time.perf_counter()
        # WEFTCTX-08 REQ-08-05: ANY rebuild (synchronous or the deferred apply)
        # supersedes a pending deferred preparation -- one slot, one truth.
        self._deferred_rebuild = None
        engine = self.engine
        p0 = {"role": "system", "content": "\n\n".join(
            part for part in (system_prompt, SAWTOOTH_HINT if self._cfg("memory_access_hint_enabled") else None)
            if part)}
        s_tokens = engine.prompt_builder.count_message_tokens(p0) + sum(
            engine.prompt_builder.count_message_tokens(m) for m in request_prefix)
        calib = self.calibration if self._cfg("assembly_token_calibration") else 1.0
        low = int(marks["low"] / calib)        # budget in our token units
        high = int(marks["high"] / calib)

        host_messages = list(host_messages)
        tok_keys = list(keys)  # token-cache keys (a truncated message is counted as such)
        pending_truncation = None
        if host_messages and self._oversized(keys[-1], host_messages[-1], marks):
            shrunk = self._shrunk(host_messages[-1], (marks["high"] - marks["low"]) // 2)
            if shrunk is not None:
                host_messages[-1] = shrunk
                pending_truncation = (keys[-1], shrunk)
                self._tokens.pop("ovr:" + keys[-1], None)
                tok_keys[-1] = "ovr:" + keys[-1]
        # Budget order: system → current turn (mandatory) → memory (up to its max)
        # → older verbatim history with what is left of L.
        r_min = int(high * float(self._cfg("assembly_retrieved_min_ratio")))
        r_max = int(high * float(self._cfg("assembly_retrieved_max_ratio")))
        current_start = self._seed_start(host_messages, tok_keys, limit=0)
        t0 = sum(self.tokens(tok_keys[k], host_messages[k]) for k in range(current_start, len(host_messages)))
        r_budget = max(r_min, min(r_max, low - s_tokens - t0))
        parts = self._memory_parts()
        # WEFTCTX-08 REQ-08-05 (variant A): the deferred PREFETCH apply passes the
        # background-prepared retrieval candidates; every other path runs the
        # synchronous retrieval (`_rebuild_retrieve` -> `_retrieve`, REQ-08-03).
        if prepared_candidates is not None:
            candidates = prepared_candidates
        else:
            candidates = self._rebuild_retrieve(current_user_message, now)
        # C-9a fix1 (REQ-05-32): the rebuild site of the tail-only fallback
        # surfaces the SAME static visible hint in the memory block (P1).
        # WEFTCTX-08 REQ-08-03: a PREFETCH rebuild now runs the full synchronous
        # retrieval (the background variant A is phase 03), so the hint marks an
        # EMPTY retrieval result, and OFF/INLINE/SHADOW never reach this branch.
        decision = getattr(self, "_current_prepare_decision", None)
        if decision is not None and decision.mode is AssemblyMode.PREFETCH and not candidates:
            parts = parts + [TAIL_ONLY_FALLBACK_HINT]
        # The deferred apply rebuilds from turn N's retrieval at turn N+1: mark
        # the lag next to [RETRIEVED CONTEXT] (REQ-08-05.2, invariant 8).
        staleness_note = PREFETCH_STALENESS_NOTE if prepared_candidates is not None else ""
        tok = engine.prompt_builder.tokenizer
        current_events = engine._tail_event_keys(host_messages[current_start:])
        provisional = self._fill_chunks([c for c in candidates if (c.type, c.content or "") not in current_events],
                                        r_budget)[0]
        memory_estimate = tok("\n\n".join(parts + provisional)) + 8
        seed_limit = max(0, low - s_tokens - memory_estimate)
        start = self._seed_start(host_messages, tok_keys, limit=seed_limit)
        # WEFTCTX-08 REQ-08-05 (AC-08-05): topic-aware seed and [TOPIC HISTORY]
        # run in PREFETCH exactly like in INLINE -- only OFF suppresses them
        # (invariant 11). The early topic-REBUILD trigger in select() stays
        # gated for optional modes (REQ-05-34: no synchronous heavy topic-embedding
        # work on the request path); the rebuild-site planning here is part of the
        # rebuild itself, synchronous in every mode by REQ-08-05.2.
        topic_info: Dict[str, Any] = {"enabled": bool(self._cfg("topic_aware_seed"))
                                      and (decision is None or decision.mode is not AssemblyMode.OFF)}
        if topic_info["enabled"]:
            plan = self.topic.plan(host_messages, keys, current_start, 0)
            boundary = plan["boundary"]
            topic_info.update({"boundary": boundary, "centroid_messages": plan["centroid_messages"]})
            if boundary is not None and start < boundary:
                # Always keep a minimum of recent history verbatim (the thread of
                # the conversation), whatever the topic; cut only beyond it.
                keep = int(low * float(self._cfg("topic_min_seed_ratio") or 0))
                floor_start = self._seed_start(host_messages, tok_keys, limit=keep)
                start = min(boundary, current_start, max(start, floor_start))
                while start > 0 and host_messages[start].get("role") == "tool":
                    start -= 1
                topic_info["seed_floor_start"] = floor_start
            seed_tokens_now = sum(self.tokens(tok_keys[k], host_messages[k]) for k in range(start, len(host_messages)))
            history = self._topic_history(host_messages, plan["history_turns"], max(0, seed_limit - seed_tokens_now))
            if history:
                parts = parts + [history]
            topic_info["history_turns"] = len(plan["history_turns"])
        seed, seed_keys = host_messages[start:], keys[start:]
        t_tokens = sum(self.tokens(k, m) for k, m in zip(tok_keys[start:], seed))
        p1, loss, p1_used = self._memory_block(parts, candidates, seed, r_budget,
                                               staleness_note=staleness_note, with_used=True)
        p1_tokens = engine.prompt_builder.count_message_tokens(p1) if p1 else 0

        out = [p0] + list(request_prefix) + ([p1] if p1 else []) + list(seed)
        if self._optional_mode_active():
            # C6a fix (REQ-05-34 8c): the optional mandatory-only fallback caps on the
            # ACTUAL serialized token count of the exact prompt that would be sent --
            # never the calibrated estimate -- and the typed refusal fires BEFORE
            # anything is persisted or sent (host falls back to its own messages).
            actual = sum(engine.prompt_builder.count_message_tokens(m) for m in out)
            if actual > marks["hard"]:
                from .prompt_builder import PromptBudgetExceeded
                raise PromptBudgetExceeded(actual, marks["hard"])
        else:
            total = self.calibrated(s_tokens + p1_tokens + t_tokens)
            if total > marks["hard"]:
                # Mandatory content (system + newest turns) does not fit even after
                # truncation: same explicit contract as legacy (adapter falls back).
                from .prompt_builder import PromptBudgetExceeded
                raise PromptBudgetExceeded(total, marks["hard"])
        cycle_id = (self.cycle["cycle_id"] + 1) if self.cycle else 0
        snapshot = {"p0": p0, "p1": p1, "anchor_key": seed_keys[0] if seed_keys else "",
                    "seed_keys": seed_keys, "head_hash": head_hash, "base_tokens": s_tokens + p1_tokens,
                    "marks": marks, "reason": reason, "snapshot_time": now,
                    "key_scheme": int(getattr(self, "_current_key_scheme", IdentityFormat.LEGACY)),
                    "layout_format": int(getattr(self, "_current_layout_format", LayoutFormat.OLD))}
        progress = {"sent_keys": seed_keys, "last_call_at": now, "calls": 0, "calibration": self.calibration}
        sid = self._session()
        engine.store.save_assembly_cycle(sid, cycle_id, reason, snapshot, progress)
        self.cycle = {"session_id": sid, "cycle_id": cycle_id, "reason": reason,
                      "snapshot": snapshot, "progress": progress}
        self.overrides = {}
        # SPEC-WEFTCTX-10 REQ-10-01.3: completed rebuild = new cycle -> reset the
        # previous cycle's ledger for this session and seed the NEW context
        # (retrieved P1 event ids + seed/ordinary-message prefix keys). Only a
        # rebuild that reached the durable save above resets anything.
        self._seed_cycle_ledger(cycle_id, p1_used, seed, extra_messages=request_prefix)
        if pending_truncation is not None:
            self._store_override(pending_truncation[0], "truncated", pending_truncation[1])
        self.last_sent_estimate = snapshot["base_tokens"] + t_tokens
        elapsed = time.perf_counter() - started
        logger.info("WeftCtx rebuild #%d (%s): seed=%d msgs/%d tok, memory=%d tok, base=%d, %.2fs",
                    cycle_id, reason, len(seed), t_tokens, p1_tokens, snapshot["base_tokens"], elapsed)
        self._trace("rebuild", reason, self.calibrated(self.last_sent_estimate), marks,
                    extra={"detail": detail, "topic": topic_info, "seed_messages": len(seed), "seed_tokens": t_tokens,
                           "memory_tokens": p1_tokens, "rebuild_seconds": round(elapsed, 3),
                           "loss_probe": loss})
        return out

    def _seed_start(self, messages: List[Dict[str, Any]], keys: List[str], limit: int) -> int:
        """Index the verbatim tail starts at.

        Always kept: the current turn (the last user message and everything after
        it — in agent sessions one turn can hold hundreds of tool calls). Then
        older whole groups (an assistant call together with its tool results)
        while the tail stays within `limit` (what is left of L after the system
        prompt and the memory block). Never starts on a tool result."""
        last_user = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), 0)
        start = last_user
        while start > 0 and messages[start].get("role") == "tool":
            start -= 1
        tokens = sum(self.tokens(keys[k], messages[k]) for k in range(start, len(messages)))
        i = start - 1
        while i >= 0:
            j = i
            while j > 0 and messages[j].get("role") == "tool":
                j -= 1  # keep the assistant call with its results
            group_tokens = sum(self.tokens(keys[k], messages[k]) for k in range(j, i + 1))
            if tokens + group_tokens > limit:
                break
            start, tokens = j, tokens + group_tokens
            i = j - 1
        return start

    def _topic_history(self, messages: List[Dict[str, Any]], turns: List[tuple], budget: int) -> str:
        """Earlier turns of the current topic (beyond an off-topic stretch) as text for P1."""
        if not turns or budget <= 0:
            return ""
        tok = self.engine.prompt_builder.tokenizer
        header = ("[TOPIC HISTORY] Более ранние ходы по текущей теме — разговор к ней вернулся "
                  "(это память, не новые реплики):")
        used, blocks = tok(header), []
        for s, e in turns:  # newest first
            lines = []
            for m in messages[s:e]:
                text = topic_mod.message_text(m)
                if m.get("role") in ("user", "assistant") and text:
                    lines.append(("Пользователь: " if m["role"] == "user" else "Ассистент: ") + text)
            block = "\n".join(lines)
            cost = tok(block)
            if not block or used + cost > budget:
                break
            blocks.append(block)
            used += cost
        if not blocks:
            return ""
        return header + "\n" + "\n---\n".join(reversed(blocks))

    def _retrieve(self, query: str, now: float) -> List[Any]:
        """Retrieval for a rebuild with the recency clock pinned to the snapshot time."""
        if not query:
            return []
        engine = self.engine
        engine.context_router.reference_time = _dt.datetime.fromtimestamp(now, _dt.timezone.utc)
        try:
            return self._with_tail_dropped(*engine._gather_retrieval(query))
        finally:
            engine.context_router.reference_time = None

    @staticmethod
    def _with_tail_dropped(router_result, deduped, protected_ids) -> List[Any]:
        """Candidates including those the shared dedup removed as "already in the recent
        tail": that tail is the last N events in the store, which a sawtooth prompt need
        not contain. Callers filter by what is actually in the prompt (#11)."""
        seen = {c.event_id for c in deduped}
        dropped = [c for c in router_result.candidates_selected
                   if c.event_id in protected_ids and c.event_id not in seen]
        return list(deduped) + dropped

    def _memory_parts(self) -> List[str]:
        """P1 blocks other than retrieved context: header, state, goals, stats, cross-session."""
        engine = self.engine
        parts = [MEMORY_HEADER]
        state = {k: v for k, v in (engine._current_state or {}).items() if not str(k).startswith("_")}
        # SPEC-WEFTCTX-05 B-2: under TAIL_STATE_V1 the P1 state block is an explicitly
        # HISTORICAL snapshot (taken at rebuild); the authoritative current state lives in the
        # append-only user-turn header (tail). OLD keeps the plain label — byte-identical golden
        # default. One-time prefix change when the flag is enabled (not per-turn).
        if int(getattr(self, "_current_layout_format", LayoutFormat.OLD)) == int(LayoutFormat.TAIL_STATE_V1):
            parts.append("[EXECUTION STATE — исторический снимок на rebuild; актуальное состояние — "
                         "в заголовке последнего хода (append-only)]\n"
                         + json.dumps(state, ensure_ascii=False, sort_keys=True))
        else:
            parts.append("[EXECUTION STATE]\n" + json.dumps(state, ensure_ascii=False, sort_keys=True))
        trail = engine._build_goal_trail()
        if any((g.get("goal") or "").strip() for g in trail):
            with_ts = self._cfg("layout_goal_trail_with_timestamps")
            lines = ["[GOAL TRAIL] (последние цели сессии, последняя — актуальная)"]
            for g in trail:
                goal = (g.get("goal") or "").strip()
                if goal:
                    ts = ((g.get("timestamp") or "")[:16].replace("T", " ") + " — ") if with_ts else ""
                    lines.append(f"  • {ts}{goal}")
            parts.append("\n".join(lines))
        if self._cfg("layout_memory_stats") == "rebuild_snapshot":
            try:
                parts.append(f"[MEMORY STATS] На момент сборки в памяти сессии "
                             f"{engine.store.count_events(self._session())} событий.")
            except Exception:
                pass
        cross = engine._cross_session_candidates or []
        if cross:
            engine._cross_session_candidates = []
            lines = ["[CROSS-SESSION CANDIDATES] Похожие прошлые сессии — посмотри через "
                     "context_search(query, session='all'), если релевантно:"]
            for c in cross[:5]:
                lines.append(f"  • session={c.get('session_id') or '?'} event={c.get('event_id') or ''} :: "
                             f"{(c.get('snippet') or c.get('content') or '')[:160]}")
            parts.append("\n".join(lines))
        return parts

    def _memory_block(self, parts: List[str], candidates: List[Any], seed: List[Dict[str, Any]],
                      budget: int, staleness_note: str = "", with_used: bool = False):
        seed_events = self.engine._tail_event_keys(seed)
        pool = [c for c in candidates if (c.type, c.content or "") not in seed_events]
        # WEFTCTX-08 REQ-08-04: the ONE tool-cap helper (same as [WEFTCTX RECALL])
        # caps tool candidates BEFORE the chunk render, so the cap applies ONLY
        # inside this [RETRIEVED CONTEXT] block. With the default limit 0 the pool
        # is byte-identical; user/assistant and everything else are untouched.
        pool = [_dc_replace(c, content=self._truncate_tool_content(c.type, c.content, c.event_id))
                for c in pool]
        chunks, lost, used = self._fill_chunks(pool, budget, with_pairs=True) if budget > 0 \
            else ([], [], [])
        # WEFTCTX-08 REQ-08-05.2: the deferred apply marks the 1-turn lag next to
        # [RETRIEVED CONTEXT]; synchronous rebuilds render the block unchanged.
        if chunks:
            header = "[RETRIEVED CONTEXT]" + (("\n" + staleness_note) if staleness_note else "")
            blocks = list(parts) + [header + "\n" + "\n".join(chunks)]
        else:
            blocks = list(parts)
        loss = {"pool": len(pool), "lost": len(lost), "items": lost[:50]}
        result = ({"role": "user", "content": "\n\n".join(blocks)}, loss)
        return result + (used,) if with_used else result

    # --- trace ------------------------------------------------------------------

    def _trace(self, mode: str, reason: Optional[str], effective: int, marks: Dict[str, int],
               extra: Optional[Dict[str, Any]] = None) -> None:
        self.engine._last_call_mode = "sawtooth_" + mode
        try:
            self.engine.observability.log_record("call", {
                "session_id": self._session(),
                "call_mode": "sawtooth_" + mode,
                "cycle_id": self.cycle["cycle_id"] if self.cycle else None,
                "reason": reason,
                "effective_tokens": effective,
                "high": marks["high"], "low": marks["low"], "hard": marks["hard"],
                "calibration": round(self.calibration, 4),
                "calls_in_cycle": self.cycle["progress"].get("calls") if self.cycle else None,
                **(extra or {}),
            })
        except Exception as e:
            logger.error(f"sawtooth trace failed: {e}")

    def _trace_event(self, kind: str, payload: Dict[str, Any]) -> None:
        try:
            self.engine.observability.log_record(kind, {"session_id": self._session(), **payload})
        except Exception:
            pass

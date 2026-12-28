"""SPEC-WEFTCTX-05 C1: the shared prepare->try_attach contract (text + voice).

ONE common mechanism, no second queue (DEC-05-06). This module is the *pure typed
contract* foundation. Redesigned per Astra r1 independent review (5 blockers) BEFORE
C2, so later steps are not built on a wrong contract:

  B1  successor claim -- a packet is prepared against the PREVIOUS committed admission
      (source snapshot: UID N + monotonic admission ordinal), NEVER a guessed future UID.
      At the admission of N+1 the ready packet is claimed by its *immediate successor*
      (same profile/session/scope, exact source watermark, known predecessor), which binds
      the actual new UID + CAS generation. Retries of the same UID revalidate (idempotent);
      N+2 / ordinal gap is stale (never late); a cancelled/failed intervening turn consumes
      the opportunity (predecessor_mismatch). This pure claim is a NON-ATOMIC candidate
      decision -- durable atomic admission (freeze the opportunity at the INITIAL N+1
      admission, generation/state CAS, process-restart safety, no duplicate prepare) is
      C2/C7, not this module.
  B2  deadline measures the *try_attach operation* duration (monotonic op_start/op_now,
      checked per stage), NOT the packet age. A packet prepared minutes earlier still
      attaches within the bound; an expired *operation* degrades to tail-only even if the
      packet is fresh. Packet age/TTL, if ever needed, is a separate concern -- not 200ms.
  B3  the live authoritative ``TurnContext`` (actual profile/scope/session/source_mode/
      anchor/prefix/watermark/revisions) is validated separately from the prepared source
      snapshot. Cross profile/session/scope/source, a changed anchor/prefix/cycle/model/
      route, or an older/unknown/error ACL/forget revision all fail closed. Policy resolves
      from the LIVE source_mode, not the packet's.
  B4  ``AttachStatus`` is a plain Enum (fieldless members must NOT compare equal); the
      override is materialized ONLY for a passing result and ONLY from the *validated*
      ``attached_refs`` subset (never all packet refs); ``CandidateRef.meta`` carries a hint
      HASH, never raw hint text (a hint may contain a user snippet).
  B5  the attach budget is capped at ``MAX_ATTACH_BUDGET_MS`` (200, gate note 3: lower is
      valid, higher is not a hidden expansion) with a typed safe fallback; an arbitrary
      forged large budget cannot extend it. C1 enforces the cap + fake clock; C4 enforces
      the real monotonic timing.

Boundary with later C tasks (this module stays store-free so it is unit testable now):
  * C6 wires real ``select()`` retrieval into ``prepare`` (heavy work runs there, isolated).
  * C7 wires ACL/forget + CAS generation to the real store and does ref-level rights
    revalidation; the generation bound here is the CAS token C7 commits against.
  * C10 (host adapter) supplies the durable-success bool + trusted source-mode capture and
    the monotonic admission ordinal / predecessor wiring.

Invariants (approved SPEC r4, immutable): candidate refs are metadata-only BEFORE attach;
a materialized canonical override is produced ONLY after rights/CAS pass and the actual
materialization is confirmed; the packet targets exactly the next *admitted* user-turn and
is never attached late; a failed attach never mutates canonical state; retry of the same
turn is idempotent; no exactly-once claim for external tool effects.
"""
from __future__ import annotations

import enum
import hashlib
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

__all__ = [
    "MAX_ATTACH_BUDGET_MS", "REVISION_UNKNOWN",
    "SourceMode", "AssemblyMode", "TurnContext", "SourceSnapshot", "CandidateRef",
    "PreparedPacket", "AttachStatus", "ClaimResult", "AttachResult", "PolicyConfig",
    "PolicyDecision", "resolve_policy", "next_generation_id", "build_candidate_refs",
    "claim_packet", "materialize_override", "prepare", "try_attach",
]

# Gate note 3: hard attach bound for the initial prefetch rollout. Lower is valid; higher
# is NOT a hidden expansion -- the contract clamps to this (B5). C4 enforces real timing.
MAX_ATTACH_BUDGET_MS = 200
# Sentinel for an unknown/error ACL/forget revision -> fail closed (B3).
REVISION_UNKNOWN = -1


class SourceMode(enum.Enum):
    """Trusted per-turn classification of how the user message arrived.

    Captured from trusted Gateway/Hermes per-turn metadata BEFORE ``_voice_turn_pending``
    is consumed (C10). Never inferred from message text, profile, or env (ADR-C-01).
    Since the config-first policy (owner decision 2026-12-27) this classification no
    longer gates the mode: every non-voice-forced turn resolves ``mode_text``.
    """
    EXPLICIT_TEXT = "explicit_text"
    VOICE = "voice"
    UNKNOWN = "unknown"

    @classmethod
    def parse(cls, value: Any) -> "SourceMode":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError:
                return cls.UNKNOWN
        return cls.UNKNOWN


class AssemblyMode(enum.Enum):
    """Algorithm mode (C5 config feeds these). Gate note 1 semantics:

    * ``inline``   = legacy synchronous retrieval (the old path);
    * ``shadow``   = legacy plus a bounded non-canonical experiment (no canonical effect);
    * ``prefetch`` = try_attach with safe fallback (the only mode that materializes);
    * ``off``      = disable C optional retrieval/background (NOT mandatory history/safety,
                     archival, or manual search -- those stay intact).
    """
    INLINE = "inline"
    SHADOW = "shadow"
    PREFETCH = "prefetch"
    OFF = "off"

    @classmethod
    def parse(cls, value: Any) -> Optional["AssemblyMode"]:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError:
                return None
        return None


@dataclass(frozen=True)
class TurnContext:
    """Authoritative typed immutable per-turn context (ADR-C-01, PLAN §1.1).

    Used BOTH as the *source* snapshot at ``prepare`` (the previous committed admission N)
    and as the *live* admission at ``try_attach`` (the newly admitted N+1). Every field is
    supplied by the authoritative host/runtime path -- never guessed from message text.
    Immutable: a model/route change produces a new context and invalidates old packets.
    """
    profile_id: str                 # actual security/host profile (NOT text/voice)
    host_scope: str                 # host scope (gui/profile/...) -- distinct from source_mode
    session_id: str                 # durable session id
    durable_uid: str                # this admission's UID; tool/retry steps are NOT a new UID
    predecessor_uid: Optional[str]  # UID of the previous admitted turn (None for the first)
    admission_ordinal: int          # monotonic durable admission ordinal (B1 successor claim)
    source_mode: SourceMode         # explicit_text | voice | unknown (trusted metadata)
    cycle_id: int                   # WeftCtx assembly cycle
    anchor_key: str                 # cycle anchor identity key
    prefix_keys: Tuple[str, ...]    # sent_keys watermark boundary
    model: str                      # model id at admission
    route: str                      # route/effort at admission
    acl_revision: int               # ACL revision (REVISION_UNKNOWN = unknown/error)
    forget_revision: int            # forget revision (REVISION_UNKNOWN = unknown/error)
    watermark_high: int             # H
    watermark_low: int              # L
    hard_max: int                   # hard cap
    turn_id: str                    # stable host-generated turn/admission id
    # WEFTCTX-06 REQ-06-04: the SEPARATE per-turn host input (this chat is
    # answered by voice). True -> forced PREFETCH regardless of source_mode/
    # mode_text; False/None -> ordinary text-configured behaviour. NEVER
    # inferred from message text or from source_mode alone.
    chat_voice_mode: Optional[bool] = None

    def identity(self) -> str:
        """Stable identity of this turn's authority (model/route included -> invalidation)."""
        return hashlib.sha256(
            f"{self.session_id}|{self.durable_uid}|{self.cycle_id}|{self.model}|{self.route}".encode("utf-8")
        ).hexdigest()[:20]


@dataclass(frozen=True)
class SourceSnapshot:
    """Immutable snapshot of the PREDECESSOR (committed N) admission a packet was prepared
    for (B1). Holds no future UID -- the successor is bound at claim time from the live
    admission, never guessed."""
    profile_id: str
    host_scope: str
    session_id: str
    source_uid: str
    source_ordinal: int
    source_mode: SourceMode
    cycle_id: int
    anchor_key: str
    prefix_keys: Tuple[str, ...]
    model: str
    route: str
    acl_revision: int
    forget_revision: int

    @classmethod
    def from_context(cls, tc: "TurnContext") -> "SourceSnapshot":
        return cls(profile_id=tc.profile_id, host_scope=tc.host_scope, session_id=tc.session_id,
                   source_uid=tc.durable_uid, source_ordinal=tc.admission_ordinal,
                   source_mode=tc.source_mode, cycle_id=tc.cycle_id, anchor_key=tc.anchor_key,
                   prefix_keys=tc.prefix_keys, model=tc.model, route=tc.route,
                   acl_revision=tc.acl_revision, forget_revision=tc.forget_revision)


@dataclass(frozen=True)
class CandidateRef:
    """A reference to a recalled event -- metadata ONLY, never canonical content (B4: meta
    carries a hint HASH, never raw hint text). ``missing`` marks an unresolvable ref (drives
    PARTIAL attach, AC-05-33b); it is never silently dropped and never blocks the tail."""
    event_id: str
    message_key: str
    missing: bool = False
    meta: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PreparedPacket:
    """Immutable candidate packet produced by ``prepare`` (refs-only, no canonical effect).
    The CAS generation is NOT here -- it is bound at a successful successor claim (B1).

    WEFTCTX-08 REQ-08-01/02: ``recall_lines`` carries the FULL result of the inline
    recall operation the background prefetch build runs for the previous user message
    -- the budgeted, tool-capped rendered block lines as ``(event_id, rendered_line)``
    pairs (no ref-count limit; bounded only by the recall budget). The N+1 apply
    renders EXACTLY these lines (with the staleness note); there is no unbudgeted
    attached render.

    BUGFIX prefetch-recall-visibility-prefilter (REQ-08-01/02.4, AC-08-01):
    ``refill_pool`` retains the build's visibility-filtered, tool-capped ranked
    candidate pool -- ``(event_id, type, content, score)`` tuples, in-memory only
    (the packet is never persisted) -- so the N+1 render can top up rows dropped
    by the publish/apply filters up to the inline budget WITHOUT a second
    retrieval/rerank/LLM. It never affects refs, the fingerprint or the commit."""
    source: SourceSnapshot
    refs: Tuple[CandidateRef, ...]
    heavy_done: bool            # heavy prepare (extraction/sort/topic-embeddings) completed
    created_at: float
    recall_lines: Tuple[Tuple[str, str], ...] = ()
    refill_pool: Tuple[Tuple[str, str, str, float], ...] = ()


class AttachStatus(enum.Enum):
    """Attach outcome. PLAIN Enum (B4): fieldless members must NOT compare equal -- a
    ``@dataclass`` here would make every member equal and let NONE/TAIL_ONLY slip past the
    ``not in (FULL, PARTIAL)`` materialization guard, producing a fake canonical override."""
    FULL = "full"
    PARTIAL = "partial"
    TAIL_ONLY = "tail_only"
    NONE = "none"


@dataclass(frozen=True)
class ClaimResult:
    """Outcome of the atomic successor claim (B1). On success carries the bound generation
    (CAS token) + the actual new UID; on failure a specific reason (no guess, no late)."""
    ok: bool
    reason: str
    bound_generation: Optional[str] = None
    bound_uid: Optional[str] = None


@dataclass(frozen=True)
class AttachResult:
    """Outcome of ``try_attach``. ``attached_refs`` is the VALIDATED subset (event ids);
    ``override`` stays None unless a later confirmed materialization produces it (C7).
    A failed/None/TAIL_ONLY result never carries an override and never mutated canonical
    state (REQ-05-55a)."""
    status: AttachStatus
    reason: str
    attached_refs: Tuple[str, ...] = ()
    generation: Optional[str] = None     # bound CAS generation on a successful claim
    bound_uid: Optional[str] = None      # the actual successor UID bound at claim
    source_fingerprint: Optional[str] = None  # packet identity (source+refs). try_attach
                                              # stamps it on EVERY result; materialize_override
                                              # requires a match -> rejects forged / cross-packet
                                              # results (B(i)).
    override: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class PolicyConfig:
    """C5 config slice used for policy resolution. WEFTCTX-06 phase 03
    (REQ-06-04/06): the old voice flags (``voice_enabled``/``mode_voice``) are
    removed -- the fast voice mode is driven by the SEPARATE per-turn host input
    ``chat_voice_mode`` (resolve_policy parameter / TurnContext field), never by
    ``source_mode`` and never by config."""
    mode_text: str


@dataclass(frozen=True)
class PolicyDecision:
    mode: AssemblyMode
    optional_allowed: bool      # True only for shadow/prefetch with the policy explicitly on
    reason: str


# --- policy resolution (gate note 1; B3: resolves from the LIVE source_mode) -----------

def resolve_policy(source_mode: SourceMode, config: PolicyConfig,
                   chat_voice_mode: Optional[bool] = None) -> PolicyDecision:
    """Resolve the effective mode + whether optional retrieval may run.

    CONFIG-FIRST two-state policy (owner decision 2026-12-27 16:27 MSK, supersedes
    the tri-state): ``chat_voice_mode=True`` -> FORCED ``PREFETCH`` regardless of
    ``mode_text``/source mode. In EVERY other case (``False`` or absent/None, any
    ``source_mode``) the mode follows the ``context_prepare.mode_text``
    configuration: a legacy host that passes no chat-voice setting resolves its
    config exactly like a modern text turn (prefetch -> PREFETCH, inline ->
    INLINE, shadow -> SHADOW, off -> OFF); an unparseable/unknown ``mode_text``
    degrades to INLINE (``text_mode_unknown_legacy_inline``). ``source_mode`` is
    accepted for call compatibility but no longer gates the mode. An explicitly
    enabled ``off`` is a deliberate optional-memory suppression -- not a silent
    default and not golden-equal to inline retrieval.
    """
    if chat_voice_mode is True:
        return PolicyDecision(AssemblyMode.PREFETCH, True, "chat_voice_forced_prefetch")
    mode = AssemblyMode.parse(config.mode_text)
    if mode is None:
        return PolicyDecision(AssemblyMode.INLINE, False, "text_mode_unknown_legacy_inline")
    optional_allowed = mode in (AssemblyMode.SHADOW, AssemblyMode.PREFETCH)
    return PolicyDecision(mode, optional_allowed, f"mode_{mode.value}")


# --- CAS generation token --------------------------------------------------------------

def next_generation_id(session_id: str, turn_id: str, cycle_id: int) -> str:
    """Deterministic CAS token for an admitted turn. Idempotent: retrying the same
    (session, turn, cycle) yields the same generation, so a retry commits the same
    materialization rather than replaying side effects. Bound at claim from the LIVE
    admission (B1) -- never from a guessed future UID."""
    return hashlib.sha256(f"{session_id}|{turn_id}|{cycle_id}".encode("utf-8")).hexdigest()[:24]


# --- B(i) safety helpers ---------------------------------------------------------------

def _revision_valid(rev: Any) -> bool:
    """A trustworthy ACL/forget revision: a non-bool int >= 0. REVISION_UNKNOWN (-1),
    None, str, and bool are NOT valid. Used for the strict-equality fail-closed gate
    until C7 provides atomic ref-level rights revalidation."""
    return isinstance(rev, int) and not isinstance(rev, bool) and rev >= 0


def _packet_fingerprint(packet: "PreparedPacket") -> str:
    """Identity fingerprint of a prepared packet (source snapshot + ref set). try_attach
    stamps it on every result; materialize_override requires a match, so a forged result
    (missing fingerprint) or a cross-packet result (a different packet) is rejected (B(i))."""
    src = packet.source
    refs_digest = hashlib.sha256(
        "|".join(r.event_id for r in packet.refs).encode("utf-8")).hexdigest()[:12]
    payload = "|".join([
        src.profile_id, src.host_scope, src.session_id, src.source_uid,
        str(src.source_ordinal), str(src.cycle_id), src.anchor_key,
        ",".join(src.prefix_keys), src.model, src.route, refs_digest,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


# --- candidate refs (refs-only; heavy retrieval is C6) ---------------------------------

def build_candidate_refs(events: Sequence[Dict[str, Any]], hint: str,
                         limit: Optional[int] = None) -> Tuple[CandidateRef, ...]:
    """Project retrieved events into metadata-only candidate refs (no canonical content).

    B4: the hint is stored as a HASH prefix, never raw text -- a hint may contain a user
    snippet. An event whose id cannot be resolved is marked ``missing`` (drives PARTIAL,
    never a silent drop). WEFTCTX-08: ``limit=None`` (the route default) projects ALL
    events -- the old ``_C10_PREPARE_REF_LIMIT = 8`` cap is gone from the route; an
    explicit ``limit`` stays available for the pure-contract tests."""
    hint_tag: Tuple[Tuple[str, str], ...] = ()
    if hint:
        hint_tag = (("hint_sha", hashlib.sha256(hint.encode("utf-8")).hexdigest()[:12]),)
    refs = []
    for ev in (events if limit is None else events[: max(0, limit)]):
        event_id = str(ev.get("event_id") or "")
        message_key = str(ev.get("message_key") or "")
        missing = not event_id
        meta: list = []
        for k in ("score", "source", "cycle_id"):
            if k in ev:
                meta.append((k, str(ev[k])))
        refs.append(CandidateRef(event_id=event_id, message_key=message_key,
                                 missing=missing, meta=tuple(meta) + hint_tag))
    return tuple(refs)


# --- B1: the atomic successor claim (pure) ---------------------------------------------

def _prefix_consistent(src: SourceSnapshot, live: "TurnContext") -> bool:
    """The source watermark must have grown by append-only: the packet's ``prefix_keys``
    remain a prefix of the live ``prefix_keys``. A rebuild/rewrite invalidates this (a
    genuine rebuild needs a separate correct candidate, never a blind reuse)."""
    n = len(src.prefix_keys)
    return tuple(live.prefix_keys[:n]) == src.prefix_keys


def claim_packet(packet: PreparedPacket, live: "TurnContext") -> ClaimResult:
    """Claim ``packet`` for the newly admitted ``live`` turn (B1) -- a NON-ATOMIC candidate
    decision, NOT the actual CAS.

    The packet is keyed on the predecessor (committed N); the actual successor UID (N+1) is
    bound here from the live admission -- never guessed. Fails closed (no late attach) on:
    ordinal gap / N+2 (``not_immediate_successor``), intervening cancelled/failed turn
    (``predecessor_mismatch``), cross profile/session/scope, source-mode change, invalid
    watermark/prefix (rebuild), or changed anchor/cycle/model/route.

    B(i): durable atomic admission -- freeze the opportunity at the INITIAL N+1 admission,
    generation/state CAS, process-restart safety, no duplicate prepare -- is C2/C7. Until
    then this pure claim must not by itself license a late attach to an admitted turn."""
    src = packet.source
    # immediate successor: ordinal exactly +1 (a gap means an intervening turn consumed it)
    if live.admission_ordinal != src.source_ordinal + 1:
        return ClaimResult(False, "not_immediate_successor")
    # known predecessor: the live turn's predecessor is the packet's source UID
    if live.predecessor_uid != src.source_uid:
        return ClaimResult(False, "predecessor_mismatch")
    # same profile / session / scope (B3: no cross-boundary attach)
    if (live.profile_id != src.profile_id or live.session_id != src.session_id
            or live.host_scope != src.host_scope):
        return ClaimResult(False, "cross_profile_session_scope")
    # source mode must not change across the claim (text<->voice -> drop)
    if live.source_mode is not src.source_mode:
        return ClaimResult(False, "source_mode_changed")
    # exact source watermark (append-only prefix continuity)
    if not _prefix_consistent(src, live):
        return ClaimResult(False, "watermark_prefix_invalid")
    # anchor / cycle / model / route exact (B3)
    if live.anchor_key != src.anchor_key:
        return ClaimResult(False, "anchor_changed")
    if live.cycle_id != src.cycle_id:
        return ClaimResult(False, "cycle_changed")
    if live.model != src.model or live.route != src.route:
        return ClaimResult(False, "model_route_changed")
    bound = next_generation_id(live.session_id, live.turn_id, live.cycle_id)
    return ClaimResult(True, "claimed", bound_generation=bound, bound_uid=live.durable_uid)


# --- the bounded, fail-closed attach ---------------------------------------------------

def try_attach(packet: PreparedPacket, live: "TurnContext", config: PolicyConfig,
               live_tail: Sequence[Dict[str, Any]], budget_ms: float,
               op_start: float, op_now: Optional[float] = None) -> AttachResult:
    """Bounded, fail-closed attach decision at the successor admission. Pure: no I/O, no
    canonical mutation. Ordered gates (first failure wins):

    1. successor claim (B1)        -- immediate successor, known predecessor, no cross/late;
    2. policy on LIVE source_mode + chat_voice_mode (B3/gate note 1; WEFTCTX-06
       REQ-06-04) -- optional retrieval must be allowed;
    3. deadline = OPERATION duration (B2), budget capped at MAX_ATTACH_BUDGET_MS (B5);
    4. readiness                   -- never wait for unready heavy (early N+1 -> tail-only);
    5. ACL/forget revisions        (B3) -- fail closed on revert / unknown / error;
    6. refs                        -- PARTIAL on some missing, NONE on none, TAIL_ONLY all.

    Returns an :class:`AttachResult`; ``override`` is left None -- materialization is C7's
    confirmed step (:func:`materialize_override` builds it only from the validated subset)."""
    if op_now is None:
        op_now = time.monotonic()
    src = packet.source
    fp = _packet_fingerprint(packet)

    def _r(status: AttachStatus, reason: str, generation: Optional[str] = None,
           bound_uid: Optional[str] = None, attached: Tuple[str, ...] = ()) -> AttachResult:
        return AttachResult(status, reason, attached_refs=attached, generation=generation,
                            bound_uid=bound_uid, source_fingerprint=fp)

    # 1. successor claim (B1) -- NON-ATOMIC candidate decision; durable CAS is C2/C7
    claim = claim_packet(packet, live)
    if not claim.ok:
        return _r(AttachStatus.NONE, claim.reason)

    # 2. policy on the LIVE source_mode + the LIVE per-turn chat_voice_mode (B3;
    #    WEFTCTX-06 REQ-06-04: chat_voice_mode=True forces PREFETCH here too)
    policy = resolve_policy(live.source_mode, config, live.chat_voice_mode)
    if not policy.optional_allowed:
        return _r(AttachStatus.NONE, policy.reason, claim.bound_generation, claim.bound_uid)
    if policy.mode is AssemblyMode.SHADOW:
        # shadow runs a bounded non-canonical experiment -- it must NOT materialize canonical
        return _r(AttachStatus.NONE, "shadow_noncanonical_no_attach",
                  claim.bound_generation, claim.bound_uid)

    # 3. deadline = OPERATION duration (B2), budget clamped (B5: no forged expansion)
    effective_budget = min(float(budget_ms), float(MAX_ATTACH_BUDGET_MS))
    if effective_budget <= 0 or (op_now - op_start) * 1000.0 > effective_budget:
        return _r(AttachStatus.TAIL_ONLY, "deadline_exceeded_tail_only",
                  claim.bound_generation, claim.bound_uid)

    # 4. readiness: do not wait for unready heavy (early N+1 not ready -> never late)
    if not packet.heavy_done:
        return _r(AttachStatus.TAIL_ONLY, "prepare_not_ready_tail_only",
                  claim.bound_generation, claim.bound_uid)

    # 5. ACL/forget revisions: STRICT EQUALITY until C7 atomic ref revalidation (B(i)).
    #    Invalid (unknown / None / non-int) on EITHER side, or ANY change (advance OR
    #    revert), fails closed -- no prevalidated FULL / canonical before C7's batched
    #    ref-level rights revalidation. C7 may relax to advance-only-after-atomic-proof.
    if not (_revision_valid(src.acl_revision) and _revision_valid(live.acl_revision)
            and _revision_valid(src.forget_revision) and _revision_valid(live.forget_revision)):
        return _r(AttachStatus.NONE, "acl_forget_revision_invalid_fail_closed")
    if src.acl_revision != live.acl_revision or src.forget_revision != live.forget_revision:
        return _r(AttachStatus.NONE, "acl_forget_revision_changed_fail_closed")

    # 6. refs: PARTIAL on some missing, NONE on none valid, TAIL_ONLY on all missing
    if not packet.refs:
        return _r(AttachStatus.NONE, "no_refs", claim.bound_generation, claim.bound_uid)
    valid = [r for r in packet.refs if not r.missing and r.event_id]
    if not valid:
        return _r(AttachStatus.TAIL_ONLY, "all_refs_missing_tail_only",
                  claim.bound_generation, claim.bound_uid)
    status = AttachStatus.FULL if len(valid) == len(packet.refs) else AttachStatus.PARTIAL
    return _r(status, "ok", claim.bound_generation, claim.bound_uid,
              attached=tuple(r.event_id for r in valid))


def materialize_override(packet: PreparedPacket, live_tail: Sequence[Dict[str, Any]],
                         result: AttachResult) -> Optional[Dict[str, Any]]:
    """Build the canonical override dict ONLY for a passing attach (FULL/PARTIAL), using the
    VALIDATED ``attached_refs`` subset (B4) -- never all packet refs. C7 persists it as the
    actual confirmed materialization after ref-level rights.

    B(i) validation: the result must be a genuine product of THIS packet's claim -- a
    non-empty bound UID + generation, and a ``source_fingerprint`` matching this packet.
    A forged result (missing fingerprint) or a cross-packet result (fingerprint of a
    different packet) is rejected (None). NONE/TAIL_ONLY or an empty subset also return
    None, so a failed attach never yields a fake canonical override (REQ-05-55a)."""
    if result.status not in (AttachStatus.FULL, AttachStatus.PARTIAL):
        return None
    if not result.attached_refs:
        return None
    if not result.bound_uid or not result.generation:
        return None
    if result.source_fingerprint != _packet_fingerprint(packet):
        return None
    attached = set(result.attached_refs)
    chosen = [r for r in packet.refs if r.event_id in attached and not r.missing]
    if not chosen:
        return None
    src = packet.source
    return {
        "role": "user",
        "generation_id": result.generation,
        "durable_uid": result.bound_uid,
        "cycle_id": src.cycle_id,
        "source_mode": src.source_mode.value,
        "status": result.status.value,
        "refs": [
            {"event_id": r.event_id, "message_key": r.message_key, "meta": dict(r.meta)}
            for r in chosen
        ],
    }


# --- contract entry points (thin; C6/C7 supply retrieval + store state) ----------------

def prepare(source: "TurnContext", events: Sequence[Dict[str, Any]], hint: str,
            limit: Optional[int] = None, recall_lines: Sequence[Tuple[str, str]] = (),
            refill_pool: Sequence[Tuple[str, str, str, float]] = (),
            now: Optional[float] = None) -> PreparedPacket:
    """Build the ref-only candidate packet for the *previous committed* admission ``source``
    (no canonical mutation, no future UID). C6 supplies ``events`` from real retrieval (heavy
    work runs here, isolated, off the request path). The CAS generation is bound later, at a
    successful successor claim (B1).

    WEFTCTX-08: ``recall_lines`` carries the FULL assembled recall block result (the inline
    operation's budgeted/tool-capped rendered lines) -- the packet artifact applied at N+1."""
    if now is None:
        now = time.monotonic()
    refs = build_candidate_refs(events, hint, limit)
    heavy_done = bool(events)
    return PreparedPacket(source=SourceSnapshot.from_context(source), refs=refs,
                          heavy_done=heavy_done, created_at=now,
                          recall_lines=tuple(recall_lines),
                          refill_pool=tuple(refill_pool))
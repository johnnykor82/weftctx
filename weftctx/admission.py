"""SPEC-WEFTCTX-05 C2: durable atomic admission (lifecycle + opportunity freeze).

Pure, serializable state machine (no I/O). **BOUNDARY (Astra r1 edge 4): this is NOT a
durable atomic CAS.** A JSON round-trip is *not* a production guarantee. The actual atomic
admission, persisted freeze/prepare, and restart-race tests live in C7/the store and MUST
precede integration/acceptance. This module is the pure decision layer the host adapter (C10)
drives; C7 wires it to durable storage. A corrupt/invalid snapshot fails closed (raises), it
is never silently accepted.

It makes the C1 successor-claim safe against the lifecycle hazards an in-memory pure claim
cannot see, by freezing the attach OPPORTUNITY at the *initial* admission of each turn:

  * **ordinal <-> UID 1:1 (both sides)** -- the admission ordinal is strictly monotonic and
    bound 1:1 to a durable UID. A UID admitted at one ordinal can NEVER reappear at another
    (``uid_reused_different_ordinal``); an ordinal can never carry two UIDs
    (``ordinal_uid_conflict``). The predecessor of an admission must equal the UID admitted at
    ``ordinal - 1`` (``wrong_predecessor``). A retry of the same ordinal+UID must present the
    SAME turn_id/source_mode/predecessor (``retry_metadata_mismatch``) -- metadata never drifts
    under a retry. A fresh (unseeded) gate accepts its first observed ordinal as the base; a
    seeded gate (C7 restores the durable position, or an absolute host offset) requires +1 --
    the starting ordinal is NEVER assumed to be 0.
  * **opportunity freeze at FIRST admission + packet binding** -- at the initial admission the
    gate freezes the opportunity AND the exact packet (fingerprint + the attach decision).
    Absent / not-ready / stale-source => frozen (bound=None): a packet arriving later is late
    -> tail-only, never attached. Ready packet => the attach result + packet fingerprint are
    BOUND: an initial FAIL is always reused as-is on a retry (never a new attachment); a
    retry of a successful (FULL/PARTIAL) bind REVALIDATES the live authority (bounded
    metadata-level: rights, model/route/anchor/prefix/policy, terminal outcome, exact packet
    fingerprint, timeout -- the C7 store transaction is a separate scope) and drops
    fail-closed on ANY change; only an unchanged authority returns the SAME controlled result
    (idempotent). A DIFFERENT packet (replacement) or an absent packet is rejected
    (``packet_replaced_or_stale`` / ``packet_absent_but_bound``). The packet's
    source must equal the gate's ACTUAL committed head -- a trusted packet flag alone is not
    enough (``source_not_committed_head``). ``packet=None`` (absent) is supported; no fake
    empty packet is required, and a completed turn is never attached late.
  * **terminal completion immutable + head non-regression** -- ``complete()`` records the
    outcome ONCE; a repeat with the same outcome is idempotent, a conflicting outcome is denied
    (failed->committed cannot fake a job, committed->failed cannot erase one). An old
    completion can NEVER regress the committed head. Only COMMITTED advances the head;
    failed/interrupted/cancelled/unknown occupy the ordinal (consume the opportunity) without
    advancing. ``mark_prepared`` accepts ONLY the confirmed committed head (matching UID),
    once -- a noncommitted/cancelled/failed/unknown ordinal gets no job.
  * **bounded state, monotonic counter preserved** -- record storage is bounded (oldest pruned);
    the monotonic ordinal counter and the UID-reuse index are preserved, so a pruned ordinal is
    stale (rejected by the +1 CAS) and a UID is never silently reusable. Full persistent bounded
    dedup is C7.

This module does NOT run retrieval (C6) and does NOT persist to the store (C7).
"""
from __future__ import annotations

import enum
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prepare_attach import (
    AttachResult, AttachStatus, MAX_ATTACH_BUDGET_MS, PolicyConfig, PreparedPacket,
    SourceMode, TurnContext, _packet_fingerprint, _revision_valid, resolve_policy, try_attach,
)


class TurnOutcome(enum.Enum):
    """How an admitted turn resolved. Only COMMITTED is a durable success that advances the
    committed head. UNKNOWN is the safe default (old/missing host bool -> no advance)."""
    COMMITTED = "committed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


# Outcomes that advance the durable committed head (a packet may be prepared against them).
ADVANCING_OUTCOMES = frozenset({TurnOutcome.COMMITTED})

# Opportunity states for an admitted ordinal.
OPPORTUNITY_ATTACHED = "attached"   # a ready, valid packet was bound at the initial admission
OPPORTUNITY_FROZEN = "frozen"       # absent / not-ready / stale at admission -> consumed

_DEFAULT_MAX_RECORDS = 512


@dataclass(frozen=True)
class RetryAuthority:
    """Snapshot of the LIVE authority at the initial FULL/PARTIAL bind (C2 retry revalidation).

    Bounded metadata-level revalidation material: on a retry of a successful bound the live
    context is re-checked against THIS snapshot (rights, model/route/anchor/cycle/prefix,
    resolved policy). The actual C7 refs/CAS store-transaction is a separate scope -- this is
    NOT that transaction. Serializable (primitives only) for restart safety. NOT a credential:
    a fingerprint match never licenses rights -- the rights (ACL/forget) re-check is a separate
    step against this snapshot."""
    acl_revision: int
    forget_revision: int
    model: str
    route: str
    anchor_key: str
    cycle_id: int
    prefix_keys: Tuple[str, ...]
    policy_reason: str             # resolved-policy reason at the initial bind

    @classmethod
    def from_context(cls, live: TurnContext, policy_reason: str) -> "RetryAuthority":
        return cls(acl_revision=live.acl_revision, forget_revision=live.forget_revision,
                   model=live.model, route=live.route, anchor_key=live.anchor_key,
                   cycle_id=live.cycle_id, prefix_keys=live.prefix_keys,
                   policy_reason=policy_reason)

    def to_dict(self) -> Dict[str, Any]:
        return {"acl_revision": self.acl_revision, "forget_revision": self.forget_revision,
                "model": self.model, "route": self.route, "anchor_key": self.anchor_key,
                "cycle_id": self.cycle_id, "prefix_keys": list(self.prefix_keys),
                "policy_reason": self.policy_reason}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RetryAuthority":
        for k in ("acl_revision", "forget_revision", "model", "route", "anchor_key",
                  "cycle_id", "prefix_keys", "policy_reason"):
            if k not in d:
                raise ValueError(f"corrupt authority snapshot: missing {k}")
        if not (_revision_valid(d["acl_revision"]) and _revision_valid(d["forget_revision"])):
            raise ValueError("corrupt authority snapshot: invalid ACL/forget revision")
        prefix = d["prefix_keys"]
        if not isinstance(prefix, list) or not all(isinstance(p, str) for p in prefix):
            raise ValueError("corrupt authority snapshot: bad prefix_keys")
        return cls(acl_revision=int(d["acl_revision"]), forget_revision=int(d["forget_revision"]),
                   model=str(d["model"]), route=str(d["route"]), anchor_key=str(d["anchor_key"]),
                   cycle_id=int(d["cycle_id"]), prefix_keys=tuple(prefix),
                   policy_reason=str(d["policy_reason"]))


def _exact_packet_fingerprint(packet: PreparedPacket) -> str:
    """EXACT identity of a prepared packet for the C2 retry revalidation: the full canonical
    source identity INCLUDING the ACL/forget revisions + the full per-ref canonical identity
    (event_id + message_key + missing + meta) -- NOT only the event IDs as in
    ``_packet_fingerprint``. CORRELATION, NOT CREDENTIAL: a match here never licenses rights;
    the rights (ACL/forget) revalidation is a separate step against the bound RetryAuthority."""
    src = packet.source
    refs_repr = repr([(r.event_id, r.message_key, bool(r.missing), r.meta) for r in packet.refs])
    payload = "|".join([
        src.profile_id, src.host_scope, src.session_id, src.source_uid,
        str(src.source_ordinal), str(src.cycle_id), src.anchor_key,
        ",".join(src.prefix_keys), src.model, src.route,
        str(src.acl_revision), str(src.forget_revision), refs_repr,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class BoundAttach:
    """Immutable binding of the initial attach decision for an admitted ordinal (Astra edge 3).

    Frozen at the initial admission. A retry presenting the SAME packet is revalidated against
    the live authority (below) before the saved decision is returned again; a DIFFERENT packet
    is rejected as a replacement. The canonical ``override`` is NOT carried here --
    materialization is C7's confirmed step; this is a decision-only binding. Serializable
    (primitives only) for restart safety.

    Retry revalidation (C2 follow-up): ``exact_fingerprint`` is the exact packet identity
    (source identity/revision + full ref identity); ``authority`` is the live-authority
    snapshot at the initial bind, present ONLY for a successful (FULL/PARTIAL) bound -- an
    initial NONE/TAIL_ONLY fail is ALWAYS reused as-is on a retry (never a new opportunity,
    never an upgrade). A FULL/PARTIAL retry drops (fail-closed, never an attachable FULL) on
    ANY change: rights (ACL/forget revision), model/route/anchor/cycle/prefix, resolved
    policy, an intervenient terminal outcome, a timeout, or a fingerprint difference."""
    status: str                    # AttachStatus value
    reason: str
    generation: Optional[str]
    bound_uid: Optional[str]
    attached_refs: Tuple[str, ...]
    source_fingerprint: str        # the bound packet's fingerprint (C1 identity)
    exact_fingerprint: str         # exact identity for the retry revalidation
    authority: Optional[RetryAuthority] = None   # live-authority snapshot (success bounds only)

    @classmethod
    def from_attach_result(cls, result: AttachResult, fingerprint: str,
                           exact_fingerprint: str,
                           authority: Optional[RetryAuthority] = None) -> "BoundAttach":
        return cls(status=result.status.value, reason=result.reason, generation=result.generation,
                   bound_uid=result.bound_uid, attached_refs=result.attached_refs,
                   source_fingerprint=fingerprint, exact_fingerprint=exact_fingerprint,
                   authority=authority)

    def to_attach_result(self) -> AttachResult:
        return AttachResult(status=AttachStatus(self.status), reason=self.reason,
                            attached_refs=self.attached_refs, generation=self.generation,
                            bound_uid=self.bound_uid, source_fingerprint=self.source_fingerprint,
                            override=None)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"status": self.status, "reason": self.reason,
                             "generation": self.generation, "bound_uid": self.bound_uid,
                             "attached_refs": list(self.attached_refs),
                             "source_fingerprint": self.source_fingerprint,
                             "exact_fingerprint": self.exact_fingerprint}
        if self.authority is not None:
            d["authority"] = self.authority.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoundAttach":
        for k in ("status", "reason", "source_fingerprint", "exact_fingerprint"):
            if k not in d:
                raise ValueError(f"corrupt bound snapshot: missing {k}")
        try:
            status = AttachStatus(d["status"])    # validate the status value
        except ValueError:
            raise ValueError(f"corrupt bound snapshot: bad status {d['status']!r}")
        authority = None
        if d.get("authority") is not None:
            authority = RetryAuthority.from_dict(d["authority"])
        elif status in (AttachStatus.FULL, AttachStatus.PARTIAL):
            # a successful bound WITHOUT its revalidation authority is corrupt -- fail closed,
            # it could never support a revalidated retry.
            raise ValueError("corrupt bound snapshot: FULL/PARTIAL bound without authority")
        return cls(status=d["status"], reason=str(d["reason"]), generation=d.get("generation"),
                   bound_uid=d.get("bound_uid"),
                   attached_refs=tuple(d.get("attached_refs") or ()),
                   source_fingerprint=str(d["source_fingerprint"]),
                   exact_fingerprint=str(d["exact_fingerprint"]),
                   authority=authority)


@dataclass
class AdmissionRecord:
    """One admitted turn. ``outcome`` is set once at completion (terminal immutable); the
    ordinal/uid/opportunity/bound binding is fixed at the initial admission (CAS)."""
    ordinal: int
    uid: str
    predecessor_uid: Optional[str]
    turn_id: str
    source_mode: SourceMode
    opportunity: str                       # OPPORTUNITY_ATTACHED | OPPORTUNITY_FROZEN
    outcome: Optional[TurnOutcome] = None  # None until complete(); terminal once set
    bound: Optional[BoundAttach] = None    # frozen at the initial admission (edge 3)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "ordinal": self.ordinal, "uid": self.uid,
            "predecessor_uid": self.predecessor_uid, "turn_id": self.turn_id,
            "source_mode": self.source_mode.value, "opportunity": self.opportunity,
            "outcome": self.outcome.value if self.outcome else None,
        }
        if self.bound is not None:
            d["bound"] = self.bound.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AdmissionRecord":
        for k in ("ordinal", "uid", "turn_id", "source_mode", "opportunity"):
            if k not in d:
                raise ValueError(f"corrupt record snapshot: missing {k}")
        try:
            source_mode = SourceMode(d["source_mode"])
        except ValueError:
            raise ValueError(f"corrupt record snapshot: bad source_mode {d['source_mode']!r}")
        outcome = None
        if d.get("outcome"):
            try:
                outcome = TurnOutcome(d["outcome"])
            except ValueError:
                raise ValueError(f"corrupt record snapshot: bad outcome {d['outcome']!r}")
        bound = BoundAttach.from_dict(d["bound"]) if d.get("bound") else None
        return cls(ordinal=int(d["ordinal"]), uid=str(d["uid"]),
                   predecessor_uid=d.get("predecessor_uid"), turn_id=str(d["turn_id"]),
                   source_mode=source_mode, opportunity=str(d["opportunity"]),
                   outcome=outcome, bound=bound)


@dataclass(frozen=True)
class AdmissionDecision:
    """Result of :meth:`AdmissionGate.admit`."""
    admitted: bool
    reason: str
    record: Optional[AdmissionRecord] = None


class AdmissionGate:
    """Durable atomic admission state machine (C2). Serial; serializable for restart safety,
    but NOT a durable CAS (see module boundary). Identity is (profile_id, host_scope,
    session_id) -- a gate never crosses profiles/sessions."""

    def __init__(self, *, profile_id: str, host_scope: str, session_id: str,
                 last_ordinal: Optional[int] = None,
                 committed_ordinal: int = -1, committed_uid: Optional[str] = None,
                 max_records: int = _DEFAULT_MAX_RECORDS) -> None:
        self.profile_id = profile_id
        self.host_scope = host_scope
        self.session_id = session_id
        self._max_records = max_records
        self._records: Dict[int, AdmissionRecord] = {}
        self._seen_uids: Dict[str, int] = {}     # uid -> ordinal (1:1 UID reuse detection)
        # None = fresh/unseeded: the first observed admission establishes the base. A seeded
        # gate (C7 restores the durable position / absolute host offset) requires +1 CAS.
        self._last_ordinal: Optional[int] = last_ordinal
        self._committed_ordinal = committed_ordinal
        self._committed_uid: Optional[str] = committed_uid
        self._prepared: Dict[int, str] = {}     # ordinal -> packet fingerprint (committed head only)

    # --- admission (1:1 CAS + freeze + packet binding) ----------------------------------

    def admit(self, *, uid: str, ordinal: int, predecessor_uid: Optional[str],
              turn_id: str, source_mode: SourceMode,
              bound: Optional[BoundAttach] = None) -> AdmissionDecision:
        """Admit a turn at its INITIAL admission. 1:1 ordinal/UID CAS, predecessor validation,
        retry-metadata stability, and opportunity freeze (+ optional packet binding).

        ``bound`` is the frozen attach decision for a ready, valid packet (None for absent /
        not-ready / stale). It is set ONCE here and never changes for the ordinal."""
        rec = self._records.get(ordinal)
        if rec is not None:
            if rec.uid == uid:
                # retry of the same ordinal+UID: metadata must NOT drift (edge 1)
                if (rec.predecessor_uid != predecessor_uid or rec.turn_id != turn_id
                        or rec.source_mode != source_mode):
                    return AdmissionDecision(False, "retry_metadata_mismatch", rec)
                return AdmissionDecision(False, "already_admitted", rec)   # idempotent; no re-freeze
            return AdmissionDecision(False, "ordinal_uid_conflict", rec)   # different UID, same ordinal
        # 1:1 UID (edge 1): a UID admitted at one ordinal can never appear at another.
        if uid in self._seen_uids:
            return AdmissionDecision(False, "uid_reused_different_ordinal", None)
        # ordinal CAS: fresh gate accepts its first observed ordinal as the base; a seeded gate
        # requires a strict +1 immediate successor (starting ordinal is never assumed to be 0).
        if self._last_ordinal is not None and ordinal != self._last_ordinal + 1:
            return AdmissionDecision(False, "ordinal_not_successor", None)
        # predecessor must equal the UID admitted at ordinal-1 (edge 1); skipped only when that
        # record is unavailable (fresh base, or pruned -- full persistent check is C7).
        prior = self._records.get(ordinal - 1)
        if prior is not None and prior.uid != predecessor_uid:
            return AdmissionDecision(False, "wrong_predecessor", None)

        opportunity = OPPORTUNITY_ATTACHED if bound is not None else OPPORTUNITY_FROZEN
        rec = AdmissionRecord(ordinal=ordinal, uid=uid, predecessor_uid=predecessor_uid,
                              turn_id=turn_id, source_mode=source_mode,
                              opportunity=opportunity, bound=bound)
        self._records[ordinal] = rec
        self._seen_uids[uid] = ordinal
        self._last_ordinal = ordinal
        self._prune()
        return AdmissionDecision(True, "admitted", rec)

    def complete(self, ordinal: int, outcome: TurnOutcome) -> bool:
        """Record how an admitted turn resolved -- TERMINAL IMMUTABLE (edge 2).

        Same outcome repeated is idempotent (True); a conflicting outcome is denied (False:
        failed->committed cannot fake a job, committed->failed cannot erase one). Only COMMITTED
        advances the committed head, and an OLD completion can NEVER regress the head. Returns
        False for an unknown ordinal."""
        rec = self._records.get(ordinal)
        if rec is None:
            return False
        if rec.outcome is not None:
            return outcome == rec.outcome          # terminal: same idempotent, conflict denied
        rec.outcome = outcome
        if outcome in ADVANCING_OUTCOMES and ordinal > self._committed_ordinal:
            self._committed_ordinal = ordinal      # non-regressing: only move forward
            self._committed_uid = rec.uid
        return True

    # --- queries --------------------------------------------------------------------------

    def record(self, ordinal: int) -> Optional[AdmissionRecord]:
        return self._records.get(ordinal)

    def is_admitted(self, ordinal: int) -> bool:
        return ordinal in self._records

    def opportunity(self, ordinal: int) -> Optional[str]:
        rec = self._records.get(ordinal)
        return rec.opportunity if rec else None

    def committed_head(self) -> Optional[Tuple[int, str]]:
        """The durable (ordinal, uid) a packet is prepared against; None if nothing committed."""
        if self._committed_uid is None:
            return None
        return (self._committed_ordinal, self._committed_uid)

    @property
    def last_ordinal(self) -> Optional[int]:
        return self._last_ordinal

    def mark_prepared(self, ordinal: int, fingerprint: str,
                      uid: Optional[str] = None) -> bool:
        """No duplicate prepare (edge 2): accept ONLY the confirmed committed head (matching
        UID), once. A noncommitted / cancelled / failed / unknown / stale ordinal gets no job."""
        head = self.committed_head()
        if head is None or head[0] != ordinal:
            return False                                   # not the committed head -> no job
        if uid is not None and uid != head[1]:
            return False                                   # UID mismatch -> no job
        if ordinal in self._prepared:
            return False                                   # already prepared (once)
        self._prepared[ordinal] = fingerprint
        return True

    # --- bounded state (monotonic counter preserved) -------------------------------------

    def _prune(self) -> None:
        """Bound record storage: keep the most recent ``max_records`` ordinals. The monotonic
        counter, committed head, prepared set and UID-reuse index are preserved, so a pruned
        ordinal is stale (rejected by the +1 CAS) and a UID is never silently reusable. Full
        persistent bounded dedup is C7."""
        if len(self._records) <= self._max_records:
            return
        keep = sorted(self._records.keys())[-self._max_records:]
        self._records = {o: self._records[o] for o in keep}

    # --- restart safety (serializable; NOT a durable CAS) --------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id, "host_scope": self.host_scope,
            "session_id": self.session_id, "max_records": self._max_records,
            "last_ordinal": self._last_ordinal,
            "committed_ordinal": self._committed_ordinal, "committed_uid": self._committed_uid,
            "records": [r.to_dict() for r in sorted(self._records.values(), key=lambda r: r.ordinal)],
            "prepared": {str(k): v for k, v in self._prepared.items()},
            "seen_uids": dict(self._seen_uids),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AdmissionGate":
        """Restore from a snapshot. CORRUPT/INVALID snapshot FAILS CLOSED (raises ValueError) --
        it is never silently accepted (edge 4). This is a pure restore, NOT a durable CAS."""
        for k in ("profile_id", "host_scope", "session_id"):
            if k not in d:
                raise ValueError(f"corrupt admission snapshot: missing {k}")
        gate = cls(profile_id=str(d["profile_id"]), host_scope=str(d["host_scope"]),
                   session_id=str(d["session_id"]),
                   max_records=int(d.get("max_records", _DEFAULT_MAX_RECORDS)))
        lo = d.get("last_ordinal")
        gate._last_ordinal = int(lo) if lo is not None else None
        gate._committed_ordinal = int(d.get("committed_ordinal", -1))
        gate._committed_uid = d.get("committed_uid")
        records = d.get("records", [])
        if not isinstance(records, list):
            raise ValueError("corrupt admission snapshot: records not a list")
        for rd in records:
            rec = AdmissionRecord.from_dict(rd)            # validates each record
            gate._records[rec.ordinal] = rec
        prepared = d.get("prepared", {})
        if not isinstance(prepared, dict):
            raise ValueError("corrupt admission snapshot: prepared not a dict")
        gate._prepared = {int(k): str(v) for k, v in prepared.items()}
        seen = d.get("seen_uids", {})
        if not isinstance(seen, dict):
            raise ValueError("corrupt admission snapshot: seen_uids not a dict")
        gate._seen_uids = {str(k): int(v) for k, v in seen.items()}
        return gate


# --- C7: the durable layer -- the pure gate backed by the store --------------------------

class StoreBackedGate:
    """C7: durable atomic admission -- the pure :class:`AdmissionGate` decision
    logic backed by ``weftctx.store`` transactions (module boundary: the PURE
    gate is NOT a durable CAS; THIS wrapper is).

    The STORE is authoritative for the CAS: every admit/freeze/bind decision is
    persisted by the store in ONE BEGIN IMMEDIATE transaction (atomic freeze+
    bind, :meth:`~weftctx.store.ContextStore.admit_turn`), and the state survives
    a store reopen (restart). The pure in-memory gate is kept in sync as the
    decision layer (retry revalidation, queries) -- it is never the other way
    round. The duck-typed surface (``profile_id``/``host_scope``/``session_id``/
    ``record``/``admit``/``committed_head``) is exactly what
    :func:`attach_at_admission` drives, so the pure decision function runs
    UNCHANGED on top of the durable store. A store/gate divergence fails closed
    (``store_gate_divergence``); it is never silently accepted.

    :meth:`restore` seeds the gate from the durable position: the monotonic
    counter (a restarted gate requires the strict +1 successor -- the starting
    ordinal is never assumed), the committed head, the prepared markers and
    every frozen bound decision. This is the restart-race safety the pure gate
    can only serialize, not guarantee."""

    def __init__(self, store: Any, gate: AdmissionGate) -> None:
        self.store = store
        self.gate = gate

    @classmethod
    def restore(cls, store: Any, *, profile_id: str, host_scope: str, session_id: str,
                max_records: int = _DEFAULT_MAX_RECORDS) -> "StoreBackedGate":
        """Rebuild the durable gate after a restart: the store snapshot (if any)
        seeds the pure gate; a fresh store yields a fresh (unseeded) gate."""
        snap = store.load_admission_state(profile_id=profile_id, host_scope=host_scope,
                                          session_id=session_id)
        if snap is not None:
            return cls(store, AdmissionGate.from_dict(snap))
        return cls(store, AdmissionGate(profile_id=profile_id, host_scope=host_scope,
                                        session_id=session_id, max_records=max_records))

    # identity passthrough (the gate is bound to one profile/scope/session)

    @property
    def profile_id(self) -> str:
        return self.gate.profile_id

    @property
    def host_scope(self) -> str:
        return self.gate.host_scope

    @property
    def session_id(self) -> str:
        return self.gate.session_id

    # --- decision-layer queries (pure gate mirror) --------------------------------------

    def record(self, ordinal: int) -> Optional[AdmissionRecord]:
        return self.gate.record(ordinal)

    def is_admitted(self, ordinal: int) -> bool:
        return self.gate.is_admitted(ordinal)

    def opportunity(self, ordinal: int) -> Optional[str]:
        return self.gate.opportunity(ordinal)

    def committed_head(self) -> Optional[Tuple[int, str]]:
        return self.gate.committed_head()

    @property
    def last_ordinal(self) -> Optional[int]:
        return self.gate.last_ordinal

    # --- durable writes (store authoritative; the mirror follows) ------------------------

    def admit(self, *, uid: str, ordinal: int, predecessor_uid: Optional[str],
              turn_id: str, source_mode: SourceMode,
              bound: Optional[BoundAttach] = None) -> AdmissionDecision:
        """Atomic durable admit: the store transaction (freeze + optional bind in
        ONE transaction) decides; the pure gate mirrors the accepted record as
        the decision layer. A mirror rejection after a store commit is a
        divergence -> fail closed (``store_gate_divergence``)."""
        opportunity = OPPORTUNITY_ATTACHED if bound is not None else OPPORTUNITY_FROZEN
        admitted, reason = self.store.admit_turn(
            profile_id=self.profile_id, host_scope=self.host_scope, session_id=self.session_id,
            ordinal=ordinal, uid=uid, predecessor_uid=predecessor_uid, turn_id=turn_id,
            source_mode=source_mode.value, opportunity=opportunity,
            bound=bound.to_dict() if bound is not None else None)
        if admitted:
            mirror = self.gate.admit(uid=uid, ordinal=ordinal, predecessor_uid=predecessor_uid,
                                     turn_id=turn_id, source_mode=source_mode, bound=bound)
            if not mirror.admitted:
                return AdmissionDecision(False, "store_gate_divergence",
                                         self.gate.record(ordinal))
        return AdmissionDecision(admitted, reason, self.gate.record(ordinal))

    def complete(self, ordinal: int, outcome: TurnOutcome) -> bool:
        """Terminal-immutable completion: the store transaction (record outcome +
        committed-head advance together) decides; the mirror follows."""
        ok = self.store.complete_turn(profile_id=self.profile_id, host_scope=self.host_scope,
                                      session_id=self.session_id, ordinal=ordinal,
                                      outcome=outcome.value)
        if ok:
            self.gate.complete(ordinal, outcome)
        return ok

    def mark_prepared(self, ordinal: int, fingerprint: str,
                      uid: Optional[str] = None) -> bool:
        """No duplicate prepare: the store (committed head + once) decides;
        the mirror follows."""
        ok = self.store.mark_prepared(profile_id=self.profile_id, host_scope=self.host_scope,
                                      session_id=self.session_id, ordinal=ordinal,
                                      fingerprint=fingerprint, uid=uid)
        if ok:
            self.gate.mark_prepared(ordinal, fingerprint, uid)
        return ok


# --- admission-time attach (freeze-aware; integrates the C1 contract) -------------------

def attach_at_admission(gate: AdmissionGate, packet: Optional[PreparedPacket], live: TurnContext,
                        config: PolicyConfig, live_tail: Sequence[Dict[str, Any]],
                        budget_ms: float, op_start: float,
                        op_now: Optional[float] = None) -> AttachResult:
    """Attach decision at the ADMISSION of ``live``. The single entry the host adapter (C10)
    drives; it makes the C1 claim safe against lifecycle hazards. ``packet=None`` (absent) is
    supported -- no fake empty packet is required.

    * cross profile/session/scope -> NONE (the gate is bound to one identity);
    * an ordinal already admitted with a DIFFERENT uid -> ``ordinal_uid_conflict``;
    * a retry whose turn_id/source_mode/predecessor drifted -> ``retry_metadata_mismatch``;
    * an ordinal frozen at its initial admission (absent / not-ready / stale) -> a packet now is
      LATE -> tail-only, never attached (``admission_frozen_late_tail_only``);
    * an ordinal with a bound packet: a DIFFERENT packet (exact fingerprint differs) or an
      absent packet is rejected (``packet_replaced_or_stale`` / ``packet_absent_but_bound``);
      an initial NONE/TAIL_ONLY fail is ALWAYS reused as-is (never a new opportunity, never
      an upgrade); an initial FULL/PARTIAL bind is REVALIDATED against the live authority
      before the saved result is returned again -- bounded metadata-level revalidation
      (the C7 refs/CAS store transaction is a separate scope). The retry drops (fail-closed,
      never an attachable FULL) on ANY change: rights (ACL/forget revision
      ``retry_rights_*``), model/route/anchor/cycle/prefix (``retry_authority_changed``),
      resolved policy (``retry_policy_changed``), ANY terminal outcome incl. own COMMITTED
      (``retry_terminal_outcome_denied``), or a timeout (``retry_deadline_exceeded``);
      only an unchanged authority + same exact fingerprint + no terminal + no timeout returns
      the SAME controlled result (idempotent, no new dispatch side effects);
    * a first admission: validate the packet source against the gate's ACTUAL committed head
      (``source_not_committed_head``), then freeze + bind the attach decision.
    """
    # the gate is bound to one (profile, scope, session); a live from elsewhere is a wiring error
    if (live.profile_id != gate.profile_id or live.host_scope != gate.host_scope
            or live.session_id != gate.session_id):
        return AttachResult(AttachStatus.NONE, "cross_profile_session_scope")

    ordinal = live.admission_ordinal
    rec = gate.record(ordinal)
    if rec is not None:
        # ---- retry at an already-admitted ordinal (opportunity already decided) ----
        if rec.uid != live.durable_uid:
            return AttachResult(AttachStatus.NONE, "ordinal_uid_conflict")
        if (rec.predecessor_uid != live.predecessor_uid or rec.turn_id != live.turn_id
                or rec.source_mode != live.source_mode):
            return AttachResult(AttachStatus.NONE, "retry_metadata_mismatch")
        if rec.bound is None:
            # frozen/absent at the initial admission -> opportunity consumed; a packet now is late
            return AttachResult(AttachStatus.TAIL_ONLY, "admission_frozen_late_tail_only")
        if packet is None:
            return AttachResult(AttachStatus.NONE, "packet_absent_but_bound")
        if _exact_packet_fingerprint(packet) != rec.bound.exact_fingerprint:
            return AttachResult(AttachStatus.NONE, "packet_replaced_or_stale")
        if AttachStatus(rec.bound.status) not in (AttachStatus.FULL, AttachStatus.PARTIAL):
            # initial fail (NONE/TAIL_ONLY by an internal reason): the saved fail is ALWAYS
            # reused as-is -- never a new opportunity, never re-run, never an upgrade to FULL.
            return rec.bound.to_attach_result()
        # ---- initial FULL/PARTIAL: revalidate the LIVE authority before returning it again.
        # Bounded metadata-level revalidation (the actual C7 refs/CAS store transaction is a
        # separate scope). Drop -- fail-closed, never an attachable FULL -- on ANY change.
        auth = rec.bound.authority
        if auth is None:
            # unreachable for snapshots from from_dict (it enforces authority on success
            # bounds); defensive fail-closed for hand-built bindings.
            return AttachResult(AttachStatus.NONE, "retry_authority_missing_fail_closed")
        if rec.outcome is not None:
            # ANY terminal outcome (incl. own COMMITTED; complete/cancel/failed/interrupted/
            # unknown): the turn is resolved -- a retry must never grant a new render/dispatch.
            # Redelivery of the old result is a separate receipt/read-only path, not attachable.
            return AttachResult(AttachStatus.NONE, "retry_terminal_outcome_denied")
        if not (_revision_valid(live.acl_revision) and _revision_valid(auth.acl_revision)
                and _revision_valid(live.forget_revision) and _revision_valid(auth.forget_revision)):
            return AttachResult(AttachStatus.NONE, "retry_rights_invalid_fail_closed")
        if (live.acl_revision != auth.acl_revision
                or live.forget_revision != auth.forget_revision):
            return AttachResult(AttachStatus.NONE, "retry_rights_changed_fail_closed")
        if (live.model != auth.model or live.route != auth.route
                or live.anchor_key != auth.anchor_key or live.cycle_id != auth.cycle_id
                or tuple(live.prefix_keys) != auth.prefix_keys):
            return AttachResult(AttachStatus.NONE, "retry_authority_changed")
        if resolve_policy(live.source_mode, config, live.chat_voice_mode).reason != auth.policy_reason:
            return AttachResult(AttachStatus.NONE, "retry_policy_changed")
        if op_now is None:
            op_now = time.monotonic()
        effective_budget = min(float(budget_ms), float(MAX_ATTACH_BUDGET_MS))
        if effective_budget <= 0 or (op_now - op_start) * 1000.0 > effective_budget:
            # timeout: the retry operation must stay within the same bounded budget (B2/B5)
            return AttachResult(AttachStatus.NONE, "retry_deadline_exceeded")
        # unchanged authority + same exact fingerprint + no terminal + no timeout ->
        # the SAME controlled result (idempotent; no new dispatch side effects)
        return rec.bound.to_attach_result()

    # ---- first admission of this ordinal ----
    if packet is None:
        decision = gate.admit(uid=live.durable_uid, ordinal=ordinal,
                              predecessor_uid=live.predecessor_uid, turn_id=live.turn_id,
                              source_mode=live.source_mode, bound=None)
        if not decision.admitted:
            return AttachResult(AttachStatus.NONE, decision.reason)
        return AttachResult(AttachStatus.TAIL_ONLY, "admission_absent_packet_tail_only")

    fingerprint = _packet_fingerprint(packet)
    if not (packet.heavy_done and packet.refs):
        # present but not ready -> freeze the opportunity (bound=None); a later packet is late
        decision = gate.admit(uid=live.durable_uid, ordinal=ordinal,
                              predecessor_uid=live.predecessor_uid, turn_id=live.turn_id,
                              source_mode=live.source_mode, bound=None)
        if not decision.admitted:
            return AttachResult(AttachStatus.NONE, decision.reason)
        return AttachResult(AttachStatus.TAIL_ONLY, "prepare_not_ready_frozen_tail_only")

    # ready: the packet source must equal the gate's ACTUAL committed head (edge 3) -- a trusted
    # packet flag alone is not enough; a stale/mismatched source gets no job.
    head = gate.committed_head()
    if (head is None or packet.source.source_ordinal != head[0]
            or packet.source.source_uid != head[1]):
        decision = gate.admit(uid=live.durable_uid, ordinal=ordinal,
                              predecessor_uid=live.predecessor_uid, turn_id=live.turn_id,
                              source_mode=live.source_mode, bound=None)   # frozen (stale source)
        if not decision.admitted:
            return AttachResult(AttachStatus.NONE, decision.reason)
        return AttachResult(AttachStatus.NONE, "source_not_committed_head")

    # ready + valid source: run the C1 attach, then freeze + bind the decision (edge 3).
    # The bind carries the retry-revalidation material: the exact packet fingerprint
    # (source identity/revision + full ref identity) and, for a SUCCESSFUL (FULL/PARTIAL)
    # result, the live-authority snapshot. An initial fail (NONE/TAIL_ONLY) binds no
    # authority -- its retry always reuses the fail as-is (never a new opportunity).
    result = try_attach(packet, live, config, live_tail, budget_ms, op_start, op_now)
    exact_fingerprint = _exact_packet_fingerprint(packet)
    authority = None
    if result.status in (AttachStatus.FULL, AttachStatus.PARTIAL):
        authority = RetryAuthority.from_context(
            live, resolve_policy(live.source_mode, config, live.chat_voice_mode).reason)
    bound = BoundAttach.from_attach_result(result, fingerprint, exact_fingerprint, authority)
    decision = gate.admit(uid=live.durable_uid, ordinal=ordinal,
                          predecessor_uid=live.predecessor_uid, turn_id=live.turn_id,
                          source_mode=live.source_mode, bound=bound)
    if not decision.admitted:
        return AttachResult(AttachStatus.NONE, decision.reason)
    return result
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
    BOUND: a retry with the SAME packet returns the SAME controlled result (idempotent); a
    DIFFERENT packet (replacement) or an absent packet is rejected (``packet_replaced_or_stale``
    / ``packet_absent_but_bound``); an initial FAIL also consumes the opportunity (the bound
    failed result is returned, never a new attachment after the first admission). The packet's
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
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prepare_attach import (
    AttachResult, AttachStatus, PolicyConfig, PreparedPacket, SourceMode, TurnContext,
    _packet_fingerprint, try_attach,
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
class BoundAttach:
    """Immutable binding of the initial attach decision for an admitted ordinal (Astra edge 3).

    Frozen at the initial admission. A retry presenting the SAME packet fingerprint returns this
    exact result (controlled same result); a DIFFERENT packet is rejected as a replacement. The
    canonical ``override`` is NOT carried here -- materialization is C7's confirmed step; this is
    a decision-only binding. Serializable (primitives only) for restart safety."""
    status: str                    # AttachStatus value
    reason: str
    generation: Optional[str]
    bound_uid: Optional[str]
    attached_refs: Tuple[str, ...]
    source_fingerprint: str        # the bound packet's fingerprint

    @classmethod
    def from_attach_result(cls, result: AttachResult, fingerprint: str) -> "BoundAttach":
        return cls(status=result.status.value, reason=result.reason, generation=result.generation,
                   bound_uid=result.bound_uid, attached_refs=result.attached_refs,
                   source_fingerprint=fingerprint)

    def to_attach_result(self) -> AttachResult:
        return AttachResult(status=AttachStatus(self.status), reason=self.reason,
                            attached_refs=self.attached_refs, generation=self.generation,
                            bound_uid=self.bound_uid, source_fingerprint=self.source_fingerprint,
                            override=None)

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "reason": self.reason, "generation": self.generation,
                "bound_uid": self.bound_uid, "attached_refs": list(self.attached_refs),
                "source_fingerprint": self.source_fingerprint}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoundAttach":
        for k in ("status", "reason", "source_fingerprint"):
            if k not in d:
                raise ValueError(f"corrupt bound snapshot: missing {k}")
        try:
            AttachStatus(d["status"])            # validate the status value
        except ValueError:
            raise ValueError(f"corrupt bound snapshot: bad status {d['status']!r}")
        return cls(status=d["status"], reason=str(d["reason"]), generation=d.get("generation"),
                   bound_uid=d.get("bound_uid"),
                   attached_refs=tuple(d.get("attached_refs") or ()),
                   source_fingerprint=str(d["source_fingerprint"]))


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
    * an ordinal with a bound packet: the SAME packet returns the SAME controlled result
      (idempotent); a DIFFERENT packet or an absent packet is rejected (``packet_replaced_or_stale``
      / ``packet_absent_but_bound``) -- an initial fail also consumes the opportunity;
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
        if _packet_fingerprint(packet) != rec.bound.source_fingerprint:
            return AttachResult(AttachStatus.NONE, "packet_replaced_or_stale")
        # same packet, same ordinal/UID/metadata -> controlled same result (idempotent)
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

    # ready + valid source: run the C1 attach, then freeze + bind the decision (edge 3)
    result = try_attach(packet, live, config, live_tail, budget_ms, op_start, op_now)
    bound = BoundAttach.from_attach_result(result, fingerprint)
    decision = gate.admit(uid=live.durable_uid, ordinal=ordinal,
                          predecessor_uid=live.predecessor_uid, turn_id=live.turn_id,
                          source_mode=live.source_mode, bound=bound)
    if not decision.admitted:
        return AttachResult(AttachStatus.NONE, decision.reason)
    return result
"""SPEC-WEFTCTX-05 C4: monotonic hard deadline primitive + slot safety (OFFLINE part).

ADR-C-04: ``try_attach`` on the request path must not create a hidden synchronous pause.
This module is the STANDALONE primitive (separate file, independent of C3): the deadline
value is an INJECTED parameter (int ms) -- the primitive never reads config (the key
``context_prepare.attach_deadline_ms`` is C5; activation wiring is C6/C11). C1
(:mod:`weftctx.prepare_attach`) enforces the budget cap and a fake clock; C4 supplies the
real monotonic timing and the bounded execution of the lock + batch sqlite/read/render
steps. Integration with C1/C2 is only through their public API (``MAX_ATTACH_BUDGET_MS``
is the single source of the 200 ms hard cap).

Guarantees (REQ-05-25/33; AC-05-25b/c offline part, AC-05-55a/b):

* **monotonic hard deadline** (:func:`time.monotonic`, NEVER wall-clock) covering the lock
  + batch sqlite/read/render steps; **no unbounded wait** anywhere;
* **bounded lock acquire** (deadline-bounded probe loop -> typed cancel; an optional
  FINITE probe cap is enforced), **bounded busy_timeout** (never above the remaining
  deadline); bounded-read cleanup is attempted UNCONDITIONALLY and a failed cleanup is
  a typed failed read (:exc:`BoundedReadUncertainError`, no rows -- the exclusive
  connection must then be discarded, documented caller contract); **no local HTTP** --
  this module performs no HTTP calls of its own and runs only injected local steps;
* **stages are typed descriptors of this module's CONCRETE bounded primitives with
  ENFORCED finite limits** (contract narrowed deliberately, FIX-2 R4' + C4-R3b/R4): a
  :class:`BoundedStage` names a route from the closed set :data:`BOUNDED_STAGE_ROUTES`
  and carries a TYPED OPERATION DESCRIPTOR (:class:`LockOperation` /
  :class:`SqliteReadOperation` / :class:`RenderOperation` -- explicit typed inputs for
  :func:`acquire_lock_bounded`, :func:`run_bounded_sqlite_read`,
  :func:`run_chunked_render`). The executor dispatches ONLY to those primitives and
  ENFORCES the declared finite ``max_items`` (lock: probe cap; sqlite_read:
  returned-row cap; render: chunk cap, rejected BEFORE any rendering -- never silently
  truncated). An arbitrary generic callback CANNOT be constructed as a bounded stage
  (fail-closed ValueError) and is NON-EXECUTABLE: an unknown stage at run level is
  skipped (optional) or refused (required) rather than called. No preemption / hard
  bound of arbitrary Python is claimed (Python cannot preempt an arbitrary blocking
  callback; no threads/queues/interruption are created). The real provider-independent
  adapter boundary is C6/C7 wiring -- its integration acceptance criteria are stated on
  :class:`BoundedStage`; the live p95 bound is G3/LIVE-GATED;
* **deadline fallback = mandatory tail**: a typed result that always carries the mandatory
  content (the current user/tool pairs) through -- never a silent drop;
* **mandatory > hard cap -> explicit typed fail BEFORE provider dispatch** in the prefetch
  path (the legacy fail-open is NOT safe: no oversize, no silent drop of pairs). The cap
  comparison is a TOKEN count -- an explicit trusted ``mandatory_size_tokens`` computed by
  the wiring layer (C6), NEVER ``len(messages)`` (a single 2000-word message is one
  message but far over any cap); post-assembly total token size is validated the same way
  BEFORE dispatch. Unavailable/invalid token counts fail closed -- the primitive never
  guesses;
* **failed attach -> zero canonical mutation**: the primitive is pure w.r.t. caller state
  -- every outcome is typed and carries the mandatory tail unchanged (AC-05-55a/b).

Out of scope (separate cards): durable quarantine / crash-≠-GPU-end permit logic
(ADR-C-09, C3); config keys/docs (C5); activation wiring prefetch/shadow/off (C6/C11);
the live p95 measurement of AC-05-25a (LIVE-GATED, agreed window only).
"""
from __future__ import annotations

import enum
import logging
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from .prepare_attach import MAX_ATTACH_BUDGET_MS

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_ATTACH_DEADLINE_MS", "coerce_deadline_ms", "AttachDeadline",
    "bounded_busy_timeout_ms", "LockAcquireResult", "acquire_lock_bounded",
    "StageRunResult", "BOUNDED_STAGE_ROUTES", "BoundedStage", "run_bounded_stages",
    "LockOperation", "SqliteReadOperation", "RenderOperation",
    "BoundedDeadlineExceeded", "BoundedReadUncertainError", "BoundedStageLimitExceeded",
    "run_bounded_sqlite_read", "ChunkedRenderResult", "run_chunked_render",
    "PrefetchGateResult", "prefetch_gate", "post_assembly_gate",
    "PrefetchOutcomeKind", "PrefetchOutcome", "FALLBACK_MANDATORY_TAIL", "run_prefetch",
]

# ADR-C-04 default (config `context_prepare.attach_deadline_ms` default 200). The hard cap
# itself is C1's MAX_ATTACH_BUDGET_MS -- single source, never duplicated or expanded here.
DEFAULT_ATTACH_DEADLINE_MS = MAX_ATTACH_BUDGET_MS

# Default probe pause of the bounded lock acquire (seconds).
_DEFAULT_POLL_SECONDS = 0.01

# Supported progress-handler interval cap (C4-R3a, NARROWED by C4-R4): a SMALL explicit
# range justified against the default interval 100 -- the cap is 10x the default, so the
# handler still ticks often enough to bound a scan inside the 200 ms attach budget. The
# C signed INT_MAX (2**31-1) is REFUSED: a handler firing once per ~2 billion VM opcodes
# would never fire inside any attach deadline (the "bounded" claim would be false), and
# values above it overflow the handler setup (OverflowError). Rejected BEFORE any DB
# access (typed rejection).
_MAX_PROGRESS_CYCLES = 1000


# --- parameter validation (strict; NO NaN/bool coercion) ---------------------------------

def coerce_deadline_ms(value: Any) -> Tuple[int, bool]:
    """Validate an injected deadline value (int ms) against [1, MAX_ATTACH_BUDGET_MS].

    Returns ``(effective_ms, fell_back)``. A valid int in [1, 200] is accepted as-is.
    Anything else -- 0, negative, > 200, NaN/inf floats, bools (``True``/``False`` are
    ints in Python and must NOT be coerced), strings, None -- falls back to the safe
    default (:data:`DEFAULT_ATTACH_DEADLINE_MS`) with a warning. The fallback is the hard
    cap itself, so an invalid value can never silently widen the bound."""
    if isinstance(value, bool) or not isinstance(value, int):
        # log the TYPE only: never echo the raw value (it may be arbitrary sensitive content)
        logger.warning("attach deadline of type %s is not an int in [1, %d]; "
                       "using safe fallback %d", type(value).__name__,
                       MAX_ATTACH_BUDGET_MS, DEFAULT_ATTACH_DEADLINE_MS)
        return DEFAULT_ATTACH_DEADLINE_MS, True
    if not (1 <= value <= MAX_ATTACH_BUDGET_MS):
        logger.warning("attach deadline %d out of [1, %d]; using safe fallback %d",
                       value, MAX_ATTACH_BUDGET_MS, DEFAULT_ATTACH_DEADLINE_MS)
        return DEFAULT_ATTACH_DEADLINE_MS, True
    return value, False


# --- the monotonic hard deadline ------------------------------------------------------------

class AttachDeadline:
    """Monotonic hard deadline of ONE try_attach operation (C1 B2 semantics: the deadline
    measures the OPERATION duration, not the packet age).

    The clock defaults to :func:`time.monotonic` (never wall-clock); a ``clock`` callable
    may be injected ONLY for deterministic offline tests (precedent: the C1 fake clock).
    An unstarted deadline is never "expired" -- callers must :meth:`start` it; the bounded
    primitives refuse to run against an unstarted deadline instead of waiting unbounded."""

    __slots__ = ("deadline_ms", "used_fallback", "_clock", "_t0")

    def __init__(self, deadline_ms: Any, clock: Optional[Callable[[], float]] = None):
        self.deadline_ms, self.used_fallback = coerce_deadline_ms(deadline_ms)
        self._clock = clock
        self._t0: Optional[float] = None

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def start(self) -> "AttachDeadline":
        """Start the operation clock. IDEMPOTENT: re-starting an already-started deadline
        does NOT reset the origin -- a single-operation deadline has one start, so no
        caller (e.g. run_prefetch's unconditional start) can silently widen elapsed."""
        if self._t0 is None:
            self._t0 = self._now()
        return self

    @property
    def started(self) -> bool:
        return self._t0 is not None

    def elapsed_ms(self) -> float:
        if self._t0 is None:
            return 0.0
        return (self._now() - self._t0) * 1000.0

    def remaining_ms(self) -> float:
        return max(0.0, self.deadline_ms - self.elapsed_ms())

    def expired(self) -> bool:
        return self.started and self.elapsed_ms() >= self.deadline_ms


def bounded_busy_timeout_ms(deadline: AttachDeadline) -> int:
    """A SQLite busy_timeout (ms) that can NEVER exceed the remaining deadline -- the
    batch sqlite/read step must not outlive the attach bound (no unbounded wait).
    An unstarted or fully consumed deadline yields 0 (fail-closed)."""
    if not deadline.started:
        return 0
    return int(deadline.remaining_ms())


# --- bounded lock acquire (deadline-bound probe loop -> typed cancel) ------------------------

@dataclass(frozen=True)
class LockAcquireResult:
    """Typed outcome of a bounded lock acquire. ``reason``: ``acquired`` |
    ``lock_deadline_exceeded`` (cancel: the caller must NOT proceed and degrades to the
    mandatory tail) | ``deadline_not_started`` | ``lock_error:<ExcType>``. ``handle`` is
    the typed lock handle -- non-None ONLY when ``acquired`` is True (a handle acquired
    past the bound is released and NOT reported as acquired)."""
    acquired: bool
    reason: str
    waited_ms: float
    handle: Optional[Any] = None


def _safe_release(handle: Any) -> None:
    """Best-effort release of a handle whose acquire landed past the deadline (cancel
    semantics: an expired acquire must not hold the lock). A failing release does not
    change the not-acquired report -- it is surfaced by the caller's own lock hygiene."""
    release = getattr(handle, "release", None)
    if callable(release):
        try:
            release()
        except Exception:
            pass


def acquire_lock_bounded(try_acquire: Callable[[], Any], deadline: AttachDeadline,
                         poll_seconds: float = _DEFAULT_POLL_SECONDS,
                         sleeper: Callable[[float], Any] = time.sleep,
                         max_probes: Optional[int] = None) -> LockAcquireResult:
    """Bounded, cooperative NONBLOCKING lock acquire for the attach path.

    ``try_acquire`` contract (typed handle): returns a TRUTHY handle when the lock is
    taken; ``False``/``None``/:exc:`BlockingIOError` while it is busy (busy -- NOT
    acquired; a falsy return must never be read as success); any other exception is a
    typed ``lock_error`` (fail-closed -- the caller degrades to the mandatory tail,
    never proceeds lockless on an error). The acquired handle is carried in
    :attr:`LockAcquireResult.handle`.

    Deadline safety: the deadline is PRECHECKED BEFORE EVERY probe (an already-expired
    deadline never probes at all), and after a successful probe the deadline is checked
    AGAIN -- a handle acquired past the bound is safely released (``.release()`` when
    present) and the result reports NOT acquired. On expiry the typed
    ``lock_deadline_exceeded`` (cancel semantics) is returned -- there is NO unbounded
    wait, NO probing past the bound and no HTTP. An unstarted deadline is refused (it
    could never expire -> unbounded). ``sleeper`` is injectable for deterministic
    offline tests; default :func:`time.sleep`.

    ``poll_seconds`` must be a FINITE POSITIVE number (NaN/inf/bool/non-number/negative
    are rejected -> safe default + warning; the raw value is never echoed into the log).
    Each poll sleep is CLAMPED to the remaining deadline (or skipped when none is left):
    a 0.1 s poll with a 1 ms budget must NOT sleep 110 ms -- overshoot from the OS
    scheduler is acceptable, an intentional long wait never is.

    ``max_probes`` (C4-R4): an optional STRICT positive int cap on the number of probe
    attempts -- the finite limit a :class:`BoundedStage` lock route ENFORCES through
    this parameter. When the cap is reached without acquisition the typed
    ``lock_probe_limit_exceeded`` is returned (fail-closed, never unbounded probing).
    An invalid cap (bool/non-int/< 1) is rejected with a warning and treated as no cap
    -- the deadline still bounds the loop."""
    if not deadline.started:
        return LockAcquireResult(False, "deadline_not_started", 0.0)
    if (isinstance(poll_seconds, bool) or not isinstance(poll_seconds, (int, float))
            or not math.isfinite(poll_seconds) or poll_seconds <= 0):
        logger.warning("invalid poll_seconds (type %s): not a finite positive number; "
                       "using default %.3f s", type(poll_seconds).__name__,
                       _DEFAULT_POLL_SECONDS)
        poll_seconds = _DEFAULT_POLL_SECONDS
    if max_probes is not None and (isinstance(max_probes, bool)
                                   or not isinstance(max_probes, int) or max_probes < 1):
        logger.warning("invalid max_probes (type %s): not a strict positive int; "
                       "no probe cap applied (the deadline still bounds the loop)",
                       type(max_probes).__name__)
        max_probes = None
    probes = 0
    while True:
        if deadline.expired():
            # precheck BEFORE every probe: never probe (or keep probing) past the bound
            return LockAcquireResult(False, "lock_deadline_exceeded", deadline.elapsed_ms())
        if max_probes is not None and probes >= max_probes:
            # C4-R4: the declared finite probe cap is ENFORCED -- typed fail-closed
            return LockAcquireResult(False, "lock_probe_limit_exceeded",
                                     deadline.elapsed_ms())
        probes += 1
        try:
            handle = try_acquire()
        except BlockingIOError:
            handle = None                                   # busy: probe again, bounded
        except Exception as exc:
            return LockAcquireResult(False, f"lock_error:{type(exc).__name__}",
                                     deadline.elapsed_ms())
        if handle:
            # successful probe: re-check the bound; past it -> safe release, NOT acquired
            if deadline.expired():
                _safe_release(handle)
                return LockAcquireResult(False, "lock_deadline_exceeded",
                                         deadline.elapsed_ms())
            return LockAcquireResult(True, "acquired", deadline.elapsed_ms(), handle)
        # falsy handle (False/None) or BlockingIOError -> busy; probe again, bounded.
        # The sleep is CLAMPED to the remaining deadline: never an intentional long wait
        # past the bound (a 0.1 s poll with 1 ms left sleeps ~1 ms, not 100 ms).
        remaining_s = deadline.remaining_ms() / 1000.0
        if remaining_s > 0:
            sleeper(min(poll_seconds, remaining_s))
        # remaining_s <= 0: no sleep at all; the loop-top precheck reports not-acquired


# --- bounded stage execution (lock + batch sqlite/read/render) --------------------------------

@dataclass(frozen=True)
class StageRunResult:
    """Typed outcome of running ordered local stages under the deadline. ``reason``:
    ``completed`` | ``deadline_exceeded:<stage>`` | ``deadline_exceeded`` (last stage
    consumed the budget) | ``stage_error:<stage>:<ExcType>`` | ``unbounded_stage:<stage>``
    (required stage is not deadline-aware -- refused, never called) |
    ``deadline_not_started``. ``stopped_at`` is the stage where the run stopped (None on
    completion); ``skipped`` lists optional stages skipped for not being deadline-aware."""
    ok: bool
    reason: str
    stopped_at: Optional[str]
    elapsed_ms: float
    skipped: Tuple[str, ...] = ()


# C4-R3b: the CLOSED set of concrete local bounded routes -- the only routes a
# :class:`BoundedStage` may declare. Reference implementations are this module's bounded
# primitives (``lock`` -> :func:`acquire_lock_bounded`, ``sqlite_read`` ->
# :func:`run_bounded_sqlite_read`, ``render`` -> :func:`run_chunked_render`). An
# arbitrary generic callback that declares no concrete route + finite limit is
# non-executable (it cannot be constructed as a bounded stage).
BOUNDED_STAGE_ROUTES = frozenset({"lock", "sqlite_read", "render"})


# C4-R4: TYPED OPERATION DESCRIPTORS -- the concrete local inputs of this module's bounded
# primitives. A :class:`BoundedStage` carries ONE of these (matching its route); the
# executor dispatches ONLY to the module primitive of that route. There is NO unrestricted
# ``fn`` route in the prefetch executor: an arbitrary callback cannot be wrapped as a
# bounded stage at all (construction fails closed).

@dataclass(frozen=True)
class LockOperation:
    """Typed input for the ``lock`` route: the caller's NONBLOCKING probe with the
    :func:`acquire_lock_bounded` ``try_acquire`` contract (truthy handle = taken;
    False/None/BlockingIOError = busy; other exception = typed lock error). The BOUND
    is the module's own deadline-bounded probe loop (plus the stage's finite ``max_items``
    probe cap) -- NOT the callback: the probe must be nonblocking by contract."""
    try_acquire: Callable[[], Any]

    def __post_init__(self):
        if not callable(self.try_acquire):
            raise ValueError("invalid_lock_probe")


@dataclass(frozen=True)
class SqliteReadOperation:
    """Typed input for the ``sqlite_read`` route: explicit inputs of
    :func:`run_bounded_sqlite_read` (an EXCLUSIVE read-only connection opened by the
    caller for this operation, one batch read, bounded progress-handler interval)."""
    conn: Any
    sql: str
    params: Tuple[Any, ...] = ()
    progress_cycles: int = 100


@dataclass(frozen=True)
class RenderOperation:
    """Typed input for the ``render`` route: the explicit chunk batch of
    :func:`run_chunked_render` (identity chunk->part mapping; the executor enforces the
    stage's finite ``max_items`` chunk cap BEFORE any rendering)."""
    chunks: Tuple[Any, ...]


_ROUTE_OPERATION_TYPES = {
    "lock": LockOperation,
    "sqlite_read": SqliteReadOperation,
    "render": RenderOperation,
}


@dataclass(frozen=True)
class BoundedStage:
    """FIX-2 R4' + C4-R3b + C4-R4: explicit typed bounded stage -- the ONLY stages
    :func:`run_bounded_stages` executes, and the ONLY way a local operation becomes
    runnable under the attach deadline.

    CONTRACT (narrowed by C4-R4): the stage must declare

    * ``route`` -- a CONCRETE LOCAL ROUTE from the closed set :data:`BOUNDED_STAGE_ROUTES`
      (``lock`` / ``sqlite_read`` / ``render``);
    * ``operation`` -- the TYPED OPERATION DESCRIPTOR of that route
      (:class:`LockOperation` / :class:`SqliteReadOperation` / :class:`RenderOperation`):
      explicit inputs for this module's concrete bounded primitive. There is NO generic
      ``fn`` field: an arbitrary callback CANNOT be wrapped as a bounded stage;
    * ``max_items`` -- a FINITE batch/chunk limit: a STRICT positive int (bool,
      non-int, 0 and negative are refused). The executor ENFORCES it per route:
      ``lock`` -> probe cap (:func:`acquire_lock_bounded` ``max_probes``);
      ``sqlite_read`` -> returned-row cap; ``render`` -> chunk cap, rejected BEFORE any
      rendering (never silently truncated).

    Construction FAILS CLOSED (:exc:`ValueError``) on an unknown route, an operation
    descriptor that does not match the route, or a non-finite / non-positive limit. A
    deadline-shaped SIGNATURE is NOT evidence of bounded/cancel-safe work -- Python
    cannot preempt an arbitrary blocking callback -- so no preemption / hard bound of
    arbitrary Python is claimed and no threads/queues/interruption are created here.

    The provider-independent adapter boundary (serialized token count on an immutable
    final payload, atomic ACL/forget revision/CAS, no late dispatch) is deferred to the
    C6/C7 wiring. C6/C7 INTEGRATION ACCEPTANCE CRITERIA -- what must be proven there
    before a real adapter is wired (NOT claimed by this module):

    1. every wired stage's operation IS handled by this module's concrete bounded
       primitive for its declared route, with cooperative deadline checks;
    2. the wired adapter HONORS its declared finite ``max_items`` limit end-to-end (the
       real batch/chunk count can never exceed it);
    3. the downstream nonblocking enqueue never starts once ``dispatch_allowed`` is
       False or the deadline has expired.

    Until then, stages with an unknown route (or a route that does not match the stage
    name) remain explicitly NON-EXECUTABLE: optional -> skipped, required -> refused."""
    route: str
    operation: Any
    max_items: int

    def __post_init__(self):
        if not isinstance(self.route, str) or self.route not in BOUNDED_STAGE_ROUTES:
            raise ValueError("unknown_bounded_stage_route")
        expected = _ROUTE_OPERATION_TYPES[self.route]
        if not isinstance(self.operation, expected):
            raise ValueError("unknown_bounded_stage_operation")
        if (isinstance(self.max_items, bool) or not isinstance(self.max_items, int)
                or self.max_items < 1):
            raise ValueError("invalid_bounded_stage_limit")


class BoundedStageLimitExceeded(Exception):
    """Raised by the stage executor (C4-R4) when a bounded stage's operation exceeds its
    declared finite ``max_items`` limit -- the limit is ENFORCED, not decorative: an
    oversize batch is rejected fail-closed (``stage_limit_exceeded:<stage>``), never
    silently truncated and never reported as success."""


def run_bounded_stages(stages: Sequence[Tuple[str, Any]],
                       deadline: AttachDeadline) -> StageRunResult:
    """Run the named local stages (e.g. ``lock``, ``sqlite_read``, ``render``) in order,
    each under the monotonic hard deadline.

    CONTRACT (FIX-2 R4', narrowed further by C4-R3b/R4): ONLY explicit typed bounded
    stages -- :class:`BoundedStage` descriptors carrying a CONCRETE LOCAL ROUTE from
    :data:`BOUNDED_STAGE_ROUTES` (matching the stage name), the matching TYPED OPERATION
    DESCRIPTOR and a finite batch/chunk limit -- are executed, and the executor
    dispatches ONLY to this module's concrete primitive of that route
    (:func:`acquire_lock_bounded` / :func:`run_bounded_sqlite_read` /
    :func:`run_chunked_render`), ENFORCING the finite ``max_items`` (lock: probe cap;
    sqlite_read: returned-row cap; render: chunk cap, rejected BEFORE any rendering --
    never silently truncated; an oversize batch is a typed ``stage_limit_exceeded``).
    The signature of an arbitrary callable is NOT evidence of bounded/cancel-safe work,
    and a route that does not match the stage name is not a known route for that slot:
    an unknown stage is never called -- optional stages (3-tuples ``(name, stage,
    True)``) are SKIPPED (listed in ``skipped``), required stages fail closed with
    ``unbounded_stage:<name>``. No new threads/queues/preemption and no hard bound of
    arbitrary Python: the bound is the primitive's own cooperative checks (C6/C7 wiring
    proves the real adapters -- acceptance criteria on :class:`BoundedStage`).

    The deadline is checked BEFORE every stage: an expiry between steps stops the run
    with a typed ``deadline_exceeded:<stage>`` and the remaining stages are NOT
    attempted; a run whose LAST stage consumed the whole budget also stops
    (fail-closed ``deadline_exceeded``). A raising stage is a typed ``stage_error``
    (never a silent pass); a stage that RETURNS a failed typed outcome of this module
    (``LockAcquireResult`` not acquired, ``ChunkedRenderResult`` not completed,
    ``StageRunResult`` not ok) is a typed ``stage_result:<stage>:<reason>`` failure --
    the returned result is NEVER ignored. Local steps only -- no HTTP."""
    if not deadline.started:
        return StageRunResult(False, "deadline_not_started", None, 0.0)
    skipped = []
    for stage in stages:
        name, raw = stage[0], stage[1]
        optional = bool(stage[2]) if len(stage) > 2 else False
        if deadline.expired():
            return StageRunResult(False, f"deadline_exceeded:{name}", name,
                                  deadline.elapsed_ms(), tuple(skipped))
        if not isinstance(raw, BoundedStage) or raw.route != name:
            # FIX-2 R4' / C4-R3b: signature and a mismatched route declaration are NOT
            # evidence -- unknown stages are never called
            if optional:
                skipped.append(name)      # unknown -> skip, do NOT call
                continue
            return StageRunResult(False, f"unbounded_stage:{name}", name,
                                  deadline.elapsed_ms(), tuple(skipped))
        try:
            returned = _run_stage(raw, deadline)
        except BoundedStageLimitExceeded:
            # C4-R4: the declared finite max_items was ENFORCED and exceeded -- typed
            # fail-closed rejection (never silently truncated, never a success)
            return StageRunResult(False, f"stage_limit_exceeded:{name}", name,
                                  deadline.elapsed_ms(), tuple(skipped))
        except Exception as exc:
            return StageRunResult(False, f"stage_error:{name}:{type(exc).__name__}", name,
                                  deadline.elapsed_ms(), tuple(skipped))
        failure = _typed_result_failure(name, returned)
        if failure is not None:
            # FIX-2 R1': a returned failed typed outcome propagates -- never a silent pass
            return StageRunResult(False, failure, name, deadline.elapsed_ms(),
                                  tuple(skipped))
    if deadline.expired():
        # the last stage consumed the whole budget: no work may run past the deadline
        return StageRunResult(False, "deadline_exceeded", None, deadline.elapsed_ms(),
                              tuple(skipped))
    return StageRunResult(True, "completed", None, deadline.elapsed_ms(), tuple(skipped))


def _run_stage(stage: BoundedStage, deadline: AttachDeadline) -> Any:
    """C4-R4: dispatch a typed bounded stage to this module's CONCRETE primitive for its
    declared route -- the executor never invokes an arbitrary callback (there is none to
    invoke: a :class:`BoundedStage` carries a typed operation descriptor, not ``fn``).

    The finite ``max_items`` limit is ENFORCED per route:
    * ``lock`` -> probe cap via :func:`acquire_lock_bounded` ``max_probes`` (typed
      ``lock_probe_limit_exceeded`` on exhaustion);
    * ``sqlite_read`` -> returned-row cap (checked after the bounded read; oversize is a
      typed rejection, never a success);
    * ``render`` -> chunk cap checked BEFORE any rendering (oversize is rejected, never
      silently truncated -- a truncated batch could drop mandatory content)."""
    op = stage.operation
    if stage.route == "lock":
        return acquire_lock_bounded(op.try_acquire, deadline, max_probes=stage.max_items)
    if stage.route == "sqlite_read":
        rows = run_bounded_sqlite_read(op.conn, op.sql, op.params, deadline,
                                       op.progress_cycles)
        if len(rows) > stage.max_items:
            raise BoundedStageLimitExceeded(
                f"sqlite_read returned {len(rows)} rows, over the finite limit "
                f"{stage.max_items}")
        return rows
    # render
    if len(op.chunks) > stage.max_items:
        raise BoundedStageLimitExceeded(
            f"render batch of {len(op.chunks)} chunks exceeds the finite limit "
            f"{stage.max_items}")
    return run_chunked_render(op.chunks, deadline)


def _typed_result_failure(name: str, returned: Any) -> Optional[str]:
    """FIX-2 R1': validate the typed outcomes this module returns for its bounded
    operations when a stage RETURNS one instead of raising. A failed typed result
    (``LockAcquireResult`` not acquired / ``ChunkedRenderResult`` not completed /
    ``StageRunResult`` not ok) is a stage failure -- ``stage_result:<stage>:<reason>``;
    any other return value passes through (raising stages keep the ``stage_error``
    path). Required-stage outcomes are all validated: a failure here means NO provider
    eligibility downstream (run_prefetch degrades to the mandatory tail)."""
    if isinstance(returned, LockAcquireResult) and not returned.acquired:
        return f"stage_result:{name}:{returned.reason}"
    if isinstance(returned, ChunkedRenderResult) and not returned.completed:
        return f"stage_result:{name}:{returned.reason}"
    if isinstance(returned, StageRunResult) and not returned.ok:
        return f"stage_result:{name}:{returned.reason}"
    return None


# --- deadline-aware bounded local operations (real helpers, real bound mechanisms) --------------

class BoundedDeadlineExceeded(Exception):
    """Raised by deadline-aware bounded helpers when the monotonic deadline is exhausted
    (fail-closed: the bounded operation stops instead of continuing unbounded)."""


class BoundedReadUncertainError(Exception):
    """C4-R4: cleanup after a bounded read FAILED (progress-handler deactivation or
    busy_timeout restore raised). The connection state is UNCERTAIN -- the read is a
    typed FAILURE and NO rows are reported (a cleanup exception never returns a success,
    even when the query itself completed).

    DOCUMENTED CALLER CONTRACT: on ANY exception from :func:`run_bounded_sqlite_read`
    the exclusive read-only connection is MARKED as uncertain and must be DISCARDED
    (closed) by the caller -- it is never reused. When the operation body raised, its
    ORIGINAL failure type/cause propagates unchanged (the cleanup failure is logged,
    type only, and the same discard contract applies)."""


def run_bounded_sqlite_read(conn: Any, sql: str, params: Sequence[Any] = (),
                            deadline: Optional[AttachDeadline] = None,
                            progress_cycles: int = 100) -> list:
    """Bounded read-only batch SQLite helper (deadline-aware local bounded operation).

    Bounded batch read contract: ``conn`` must be an EXCLUSIVE READ-ONLY connection
    opened by the caller for this operation (the helper temporarily sets
    ``busy_timeout`` and a progress handler and restores BOTH on return -- no state
    spill onto a live shared connection); it executes exactly one batch read.

    Bound mechanisms (all real, not clock-only):
    * ``busy_timeout`` set to the remaining deadline ms -- a lock wait can NEVER outlive
      the attach bound (lock contention surfaces as ``sqlite3.OperationalError`` after at
      most that many ms, never an unbounded wait). The previous value is SAVED and
      RESTORED on return (FIX-2 R5': no state spill onto the shared connection);
    * ``progress_handler`` checks the deadline every ``progress_cycles`` SQLite VM
      opcodes and raises :exc:`BoundedDeadlineExceeded` on expiry -- a long scan cannot
      continue past the deadline; the handler is deactivated on return (no late effect);
    * POST-READ expiry check (FIX-2 R5'): a read that COMPLETED past the bound is not
      success -- fail-closed even if the handler never fired.

    ``progress_cycles`` must be a STRICT FINITE POSITIVE INT within the SMALL supported
    range ``[1, _MAX_PROGRESS_CYCLES]`` (cap 1000 = 10x the default interval 100 -- the
    handler must tick often enough to bound a scan inside the attach budget), validated
    BEFORE any DB access (FIX-2 R5' / C4-R3a / C4-R4): ``0``/negative/bool/non-int/above
    the cap (INCLUDING the C signed INT_MAX) are REFUSED with ``ValueError`` before the
    connection is touched -- ``cycles=0`` would DISABLE the progress handler, and a huge
    interval would never fire inside any attach deadline (or overflow the handler setup
    with OverflowError AFTER the bounded busy_timeout was set, leaking it onto the
    connection). There is no silent safe-default here: an unsupported value is a typed
    rejection (the raw value is never echoed into the log).

    The setup (bounded busy_timeout + progress handler) runs inside the protected
    cleanup path (C4-R3a): a partial setup failure still restores ``busy_timeout``
    and removes the handler -- no state spill on partial failure. Cleanup is attempted
    UNCONDITIONALLY and INDEPENDENTLY (C4-R4): handler deactivation runs even when the
    setup threw midway (a partially installed handler is still removed), and a failing
    deactivation never skips the busy_timeout restore. A FAILED cleanup leaves the
    connection state UNCERTAIN: the read is a typed failure (:exc:
    ``BoundedReadUncertainError``) and NO rows are reported. DOCUMENTED CALLER CONTRACT:
    on ANY exception from this helper the exclusive read-only connection must be
    DISCARDED (closed) by the caller -- never reused. When the body raised, its
    ORIGINAL failure type/cause propagates unchanged.

    Fail-closed when the deadline is unstarted or already consumed (the DB is not
    touched)."""
    # FIX-2 R5' / C4-R3a: strict input validation FIRST -- rejected BEFORE the connection
    # is touched (upper bound: handler setup above INT_MAX raises OverflowError late)
    if (isinstance(progress_cycles, bool) or not isinstance(progress_cycles, int)
            or progress_cycles < 1 or progress_cycles > _MAX_PROGRESS_CYCLES):
        logger.warning("progress_cycles of type %s is not an int in [1, %d]; refusing "
                       "the bounded read before any DB access",
                       type(progress_cycles).__name__, _MAX_PROGRESS_CYCLES)
        raise ValueError("invalid_progress_cycles")
    if deadline is None or not deadline.started:
        raise BoundedDeadlineExceeded("deadline_not_started")
    if deadline.expired():
        raise BoundedDeadlineExceeded("deadline_exceeded:before_read")
    remaining_ms = bounded_busy_timeout_ms(deadline)
    if remaining_ms <= 0:
        raise BoundedDeadlineExceeded("deadline_exceeded:before_read")
    # save the connection's current busy_timeout: the temporary bounded value must not
    # spill onto the live shared connection (FIX-2 R5')
    prev_busy_timeout = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    cleanup_failures = []
    try:
        # C4-R3a: the WHOLE setup (bounded busy_timeout + progress handler) lives inside
        # the protected cleanup path -- a partial setup failure (e.g. the handler raising
        # OverflowError) still restores busy_timeout: no state spill on partial failure.
        conn.execute("PRAGMA busy_timeout = %d" % int(remaining_ms))

        def _progress():
            if deadline.expired():
                raise BoundedDeadlineExceeded("deadline_exceeded:during_read")
            return 0

        # sqlite3 API-name shim (set_progress_handler(cb, cycles) vs setprogress_handler(cycles, cb))
        if hasattr(conn, "set_progress_handler"):
            conn.set_progress_handler(_progress, progress_cycles)
        else:
            conn.setprogress_handler(progress_cycles, _progress)
        rows = None
        cur = conn.execute(sql, params)
        try:
            rows = cur.fetchall()
        finally:
            cur.close()
    except sqlite3.OperationalError as exc:
        # a progress-handler interrupt surfaces as OperationalError("interrupted"):
        # re-raise as the typed bounded-deadline outcome (busy-lock errors pass through)
        if "interrupt" in str(exc).lower():
            raise BoundedDeadlineExceeded("deadline_exceeded:during_read") from exc
        raise
    finally:
        # C4-R4: BOTH cleanup steps are attempted UNCONDITIONALLY and INDEPENDENTLY
        # (each in its own try): deactivation runs even when the setup threw midway --
        # a partially installed handler is still removed (repro: a setup RuntimeError
        # left the handler installed), and a failing deactivation never skips the
        # busy_timeout restore. No late effect / state spill on the shared connection.
        try:
            if hasattr(conn, "set_progress_handler"):
                conn.set_progress_handler(None, 0)
            else:
                conn.setprogress_handler(0, None)
        except Exception as exc:
            # log the TYPE only: the original outcome must still propagate
            cleanup_failures.append(f"handler_deactivation:{type(exc).__name__}")
            logger.warning("progress-handler deactivation failed (type %s) on the "
                           "exclusive read-only connection", type(exc).__name__)
        try:
            conn.execute("PRAGMA busy_timeout = %d" % prev_busy_timeout)
        except Exception as exc:
            # log the TYPE only: never mask the setup/read outcome with a cleanup error
            cleanup_failures.append(f"busy_timeout_restore:{type(exc).__name__}")
            logger.warning("busy_timeout restore failed (type %s) on the exclusive "
                           "read-only connection", type(exc).__name__)
    # C4-R4: a failed cleanup leaves the connection state UNCERTAIN -- typed FAILED read,
    # NO rows are reported (repro: a cleanup exception used to still return the rows).
    # If the body raised instead, THIS code never runs: the ORIGINAL failure type/cause
    # propagates unchanged (the same documented discard contract applies to it).
    if cleanup_failures:
        raise BoundedReadUncertainError(
            "bounded read cleanup failed (" + ";".join(cleanup_failures) + ") -- "
            "connection state uncertain; discard this exclusive connection")
    # FIX-2 R5': post-read expiry check -- a read completing past the bound is failure,
    # never success (covers queries that finish between handler ticks)
    if deadline.expired():
        raise BoundedDeadlineExceeded("deadline_exceeded:after_read")
    return rows


@dataclass(frozen=True)
class ChunkedRenderResult:
    """Typed outcome of a chunked render. ``completed`` False with reason
    ``deadline_exceeded`` -> the remaining chunks were NOT rendered (no work continues
    past the bound); ``parts``/``rendered`` carry exactly what was rendered."""
    completed: bool
    parts: Tuple[Any, ...]
    rendered: int
    reason: str          # "completed" | "deadline_exceeded" | "deadline_not_started"


def run_chunked_render(chunks: Sequence[Any], deadline: AttachDeadline,
                       render: Optional[Callable[[Any], Any]] = None) -> ChunkedRenderResult:
    """Chunked render with cooperative deadline checks (deadline-aware local bounded
    operation): the deadline is checked BEFORE every chunk AND AFTER every chunk
    including the last one (FIX-2 R2': a chunk that crosses the bound is never
    reported as completed); on expiry the remaining chunks are NOT rendered and the
    typed result carries only the rendered prefix. ``render`` maps a chunk to its
    output part (default: identity)."""
    if deadline is None or not deadline.started:
        return ChunkedRenderResult(False, (), 0, "deadline_not_started")
    parts = []
    for i, chunk in enumerate(chunks):
        if deadline.expired():
            return ChunkedRenderResult(False, tuple(parts), i, "deadline_exceeded")
        parts.append(render(chunk) if render is not None else chunk)
        if deadline.expired():
            # recheck AFTER the chunk (incl. the last): crossing the bound is expiry,
            # not completion -- no false in-bound claim
            return ChunkedRenderResult(False, tuple(parts), len(parts), "deadline_exceeded")
    return ChunkedRenderResult(True, tuple(parts), len(parts), "completed")


# --- prefetch path: mandatory-vs-cap gate + bounded run with provider dispatch ----------------

@dataclass(frozen=True)
class PrefetchGateResult:
    """Typed gate outcome. ``reason``: ``ok`` | ``mandatory_exceeds_hard_cap`` |
    ``invalid_mandatory_size`` | ``invalid_hard_cap``."""
    ok: bool
    reason: str


def prefetch_gate(mandatory_size_tokens: Any, hard_cap: Any) -> PrefetchGateResult:
    """Explicit typed feasibility gate of the prefetch path (REQ-05-25): if the mandatory
    part alone exceeds the hard cap, the request cannot be built without an oversize or a
    silent drop of the current user/tool pairs -- so this is an explicit fail-safe that
    MUST run BEFORE any provider dispatch (the legacy fail-open is not safe).

    ``mandatory_size_tokens`` is the TRUSTED TOKEN COUNT of the mandatory part -- computed
    by the wiring layer (C6, e.g. via the real tokenizer); it is NEVER ``len(messages)``
    (a single 2000-word message is one message but far over any token cap). Strict
    parameters (no bool/NaN coercion); missing (``None`` = unavailable) or invalid token
    counts fail closed -- the gate never guesses a size."""
    if (isinstance(mandatory_size_tokens, bool)
            or not isinstance(mandatory_size_tokens, int)
            or mandatory_size_tokens < 0):
        return PrefetchGateResult(False, "invalid_mandatory_size")
    if isinstance(hard_cap, bool) or not isinstance(hard_cap, int) or hard_cap < 1:
        return PrefetchGateResult(False, "invalid_hard_cap")
    if mandatory_size_tokens > hard_cap:
        return PrefetchGateResult(False, "mandatory_exceeds_hard_cap")
    return PrefetchGateResult(True, "ok")


def post_assembly_gate(assembled_size_tokens: Any, hard_cap: Any) -> PrefetchGateResult:
    """Post-assembly total token size validation, BEFORE provider dispatch (no oversize may
    leave the prefetch path). ``assembled_size_tokens`` is the trusted token count of the
    fully assembled request (mandatory + optional parts), computed by the wiring layer
    (C6); ``None`` (unavailable) or an invalid value fails closed -- it is never guessed
    and never compared against ``len(messages)``."""
    if assembled_size_tokens is None:
        return PrefetchGateResult(False, "unavailable_assembled_size")
    if (isinstance(assembled_size_tokens, bool)
            or not isinstance(assembled_size_tokens, int)
            or assembled_size_tokens < 0):
        return PrefetchGateResult(False, "invalid_assembled_size")
    if isinstance(hard_cap, bool) or not isinstance(hard_cap, int) or hard_cap < 1:
        return PrefetchGateResult(False, "invalid_hard_cap")
    if assembled_size_tokens > hard_cap:
        return PrefetchGateResult(False, "assembled_exceeds_hard_cap")
    return PrefetchGateResult(True, "ok")


class PrefetchOutcomeKind(enum.Enum):
    """Typed outcome of the bounded prefetch path. PLAIN Enum (C1 B4 lesson: fieldless
    members must not compare equal)."""
    DISPATCH_ALLOWED = "dispatch_allowed"  # gate + stages + post-assembly validation all
                                           # within the bound: the typed ALLOW decision.
                                           # The provider enqueue itself is NOT performed
                                           # here -- it lives downstream (C6/C7) AFTER
                                           # run_prefetch returns (FIX-2 R3': the primitive
                                           # invokes no callback, so COMPLETED past the
                                           # deadline is structurally impossible).
    MANDATORY_TAIL = "mandatory_tail"     # deadline/lock/stage failure -> degraded to the mandatory tail
    TYPED_FAIL = "typed_fail"             # gate fail BEFORE any work (mandatory > hard cap / invalid)


# Fallback marker carried on EVERY degraded/failed outcome: the mandatory tail is the
# fallback -- it is never dropped, whatever the status (AC-05-25b/55b).
FALLBACK_MANDATORY_TAIL = "mandatory_tail"


@dataclass(frozen=True)
class PrefetchOutcome:
    """Typed result of :func:`run_prefetch` -- the typed allow/assemble DECISION of the
    prefetch path. ``dispatch_allowed`` is True ONLY on
    :attr:`PrefetchOutcomeKind.DISPATCH_ALLOWED` (the downstream C6/C7 enqueue may
    proceed); the primitive itself performs NO dispatch and invokes NO callback
    (FIX-2 R3'). ``mandatory`` carries the mandatory content (current user/tool pairs)
    unchanged on EVERY status -- a failed attach mutates no canonical state and never
    silently drops pairs (REQ-05-55a/b)."""
    kind: PrefetchOutcomeKind
    reason: str
    dispatch_allowed: bool
    fallback: Optional[str]        # FALLBACK_MANDATORY_TAIL on degraded/failed, None when allowed
    mandatory: Tuple[Dict[str, Any], ...]
    elapsed_ms: float


def run_prefetch(mandatory: Sequence[Dict[str, Any]], hard_cap: int,
                 stages: Sequence[Tuple[str, Callable[..., Any]]],
                 deadline: AttachDeadline, *,
                 mandatory_size_tokens: Any, assembled_size_tokens: Any) -> PrefetchOutcome:
    """Bounded prefetch attach path (offline primitive; activation wiring is C6/C11).

    ``mandatory_size_tokens`` / ``assembled_size_tokens`` are REQUIRED trusted TOKEN
    counts (computed by the wiring layer, C6 -- never ``len(messages)``); unavailable or
    invalid counts fail closed instead of guessing a size.

    Ordered steps -- first failure wins; the mandatory tail survives EVERY status:

    1. **gate** -- :func:`prefetch_gate`: mandatory token count > hard cap (or invalid /
       unavailable parameters) -> ``TYPED_FAIL`` BEFORE any work (no oversize, no silent
       drop; the legacy fail-open is not safe);
    2. **stages** -- the lock + batch sqlite/read/render steps under the monotonic hard
       deadline (:func:`run_bounded_stages`): expiry/failure -> ``MANDATORY_TAIL``
       (typed fallback = mandatory tail, never a silent drop);
    3. **post-assembly token validation** -- :func:`post_assembly_gate`: the assembled
       request's total token count > hard cap (or invalid/unavailable) -> ``TYPED_FAIL``
       (an oversize never leaves the path, pairs preserved);
    4. **typed decision** -- if the deadline still holds: ``DISPATCH_ALLOWED`` (the
       typed allow/assemble decision). FIX-2 R3': the primitive performs NO dispatch
       and invokes NO callback -- an arbitrary dispatch callback inside the attach
       primitive could run unbounded work and report success past the deadline (the
       structural fix is that no such callback exists here). The actual nonblocking
       enqueue lives DOWNSTREAM (C6/C7 wiring) AFTER run_prefetch returns; it must not
       start once ``dispatch_allowed`` is False or the deadline has expired.

    The primitive mutates no caller/canonical state -- it only returns typed results
    (REQ-05-55a: a failed attach leaves canonical state untouched)."""
    deadline.start()
    gate = prefetch_gate(mandatory_size_tokens, hard_cap)
    if not gate.ok:
        return PrefetchOutcome(PrefetchOutcomeKind.TYPED_FAIL, gate.reason, False,
                               FALLBACK_MANDATORY_TAIL, tuple(mandatory),
                               deadline.elapsed_ms())
    run = run_bounded_stages(stages, deadline)
    if not run.ok:
        return PrefetchOutcome(PrefetchOutcomeKind.MANDATORY_TAIL, run.reason, False,
                               FALLBACK_MANDATORY_TAIL, tuple(mandatory),
                               deadline.elapsed_ms())
    agate = post_assembly_gate(assembled_size_tokens, hard_cap)
    if not agate.ok:
        # post-assembly oversize/invalid/unavailable: reject BEFORE the allow decision
        return PrefetchOutcome(PrefetchOutcomeKind.TYPED_FAIL, agate.reason, False,
                               FALLBACK_MANDATORY_TAIL, tuple(mandatory),
                               deadline.elapsed_ms())
    if deadline.expired():
        # the clock may have moved between the stage check and here: fail closed --
        # the downstream enqueue must never be allowed to start past the deadline
        return PrefetchOutcome(PrefetchOutcomeKind.MANDATORY_TAIL,
                               "deadline_exceeded:decision", False,
                               FALLBACK_MANDATORY_TAIL, tuple(mandatory),
                               deadline.elapsed_ms())
    return PrefetchOutcome(PrefetchOutcomeKind.DISPATCH_ALLOWED, "dispatch_allowed",
                           True, None, tuple(mandatory), deadline.elapsed_ms())
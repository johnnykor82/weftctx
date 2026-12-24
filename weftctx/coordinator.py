"""SPEC-WEFTCTX-05 C3: the shared heavy-task coordinator (ADR-C-03 + ADR-C-09).

ONE coordinator for heavy background work (text + voice), no second queue
(DEC-05-06). It reuses the slot-file/flock MECHANISM of ``weftctx.slots``
(flock, not ``fcntl.lockf``: locks conflict between different fds of the same
process too) but NOT ``RerankSlots`` as a mode: the legacy rerank limit is
deliberately fail-open, per-db folder and widest-N — wrong semantics for
speculative correctness (ADR-C-09). The legacy foreground cap (``slots.py``)
is NOT touched by this module.

Machine-wide namespace (ADR-C-09): one registered state directory shared
across profiles and databases — ``$WEFTCTX_HOME/heavy-coordinator``
(default ``~/.weftctx/heavy-coordinator``, the same convention as
``inbox.py``), never a per-db folder. The GATE to that namespace
(C3a-2, FIX-1 Regression 2) is a typed injected scope: ``HeavyCoordinator``
accepts ONLY a ``CoordinatorScope`` produced by ``registered_scope()`` over
a host-injected ``ScopeAuthority`` (registered root, canonical path, no
symlinks). A per-profile env (``WEFTCTX_HOME``/``HOME``) or a self-attested
path string/bool is NOT an authority: missing or unverified scope DISABLES
heavy fail-closed, and the module performs NO implicit mkdir outside a
registered root.

C3-R2a closes the durable coordinator contract (REQ-05-22/23/56) on that
approved host/namespace boundary:

  * the scope is UNFORGEABLE and IMMUTABLE — ``CoordinatorScope`` cannot be
    constructed or mutated by hand; only ``registered_scope()`` produces it
    (a hand-built scope/self-attested path is a ``disabled`` fail-closed);
  * TYPED VERIFIED CANONICAL SCOPE TIED TO HOST IDENTITY — the authority
    exposes ``registered_root()`` and ``host_identity()``; the ONE exact
    canonical machine namespace is ``<registered_root>/heavy-coordinator``
    (machine-wide singleton): an alternative namespace under the same
    authority is REFUSED, and every durable record carries the host identity
    (a state written under another identity denies, never a silent accept);
  * EXPLICIT DURABLE BOOTSTRAP vs RUNTIME RECOVERY — the bootstrap anchor
    (``<registered_root>/heavy-coordinator.anchor``, OUTSIDE the namespace,
    surviving a lost namespace) records the host identity and the namespace
    dev/ino. First bootstrap (no anchor + no namespace) creates namespace +
    anchor + initial state; a namespace without its anchor, an anchor without
    its namespace, a REPLACED namespace (dev/ino changed) or an identity
    mismatch is LOST/UNCERTAIN durable state -> fail-closed error, NEVER an
    automatic re-init. Runtime recovery (quarantine sweep, verified-end
    release) operates only on an already-bootstrapped namespace;
  * SAFE REGULAR-FILE I/O within the registered scope — every file the
    module opens (mutex, state, anchor, permits) goes through O_NOFOLLOW +
    S_ISREG checks, the state temp file is randomized with O_EXCL|O_NOFOLLOW,
    permission fixes use fchmod on the open descriptor (never a path chmod
    that follows a symlink), and writes stay atomic (tmp + os.replace +
    fsync of file AND parent directory).

The actual authoritative host configuration (real registered root/identity
from the host) is NOT part of the C3 primitives: the injected interfaces are
the safe disabled seam, bound and tested at C10 — production heavy stays
disabled until then; nothing here claims end-to-end host proof.

Inside the namespace:

  * ``state.lock``  — flock mutex serialising every state read-modify-write,
    so the admission decision (foreground queued+active, quarantine sweep,
    cap) is ATOMIC across processes (REQ-05-23);
  * ``state.json``  — the durable state (permits, foreground signals, the
    single latest-only text marker), written atomically (tmp + os.replace +
    fsync of file AND parent directory) under the mutex. Its FIRST write is
    the explicit registered first-init inside ``registered_scope`` (C3a-3):
    a namespace whose state.json later goes missing is LOST durable state —
    every operation denies/quarantines, never a silent default-empty;
  * ``permit-<job>.lock`` — the flock slot file of one admitted heavy job,
    held until the job ends.

Strict fail-closed (ADR-C-09): ANY lock/state error denies heavy work
(``admit`` returns a typed DENY, never raises, never fails open). Only the
signal methods (foreground/text-marker) raise ``CoordinatorError`` so the
host notices a lost per-operation signal.

Authoritative readiness (C3b-1, FIX-1 Regression 3): "no foreground signal"
is NOT the same as "host is ready/idle" — a fresh state with an empty
foreground once meant heavy was admitted. Now ``admit`` polls a typed
host-injected ``ReadinessAuthority`` and ONLY an explicit READY signal
admits; a missing, untyped, UNAVAILABLE, unknown or erroring signal DENIES
(``unavailable`` / ``disabled``) fail-closed — there is NO blanket
"unavailable = idle". The durable state records the authority ``epoch`` and
the latest readiness observation (valid-op signal), so a lost signal is
visible and every later admission re-denies. The host-side C10 wiring comes
later; tests inject a mock trusted adapter.

Durable quarantine (ADR-C-09, ADR-C-04): flock/TTL/PID are NOT proof of
remote completion. A permit whose holder process died (flock free, or the
holder vanished) is QUARANTINED in the durable state: new heavy admission is
denied until ``complete()`` delivers an AUTHORITATIVE remote outcome with
non-empty evidence. Elapsed time is recorded for observability only — there
is no TTL branch anywhere: unknown timeout/crash never releases a permit.

Verified provider completion (C3b-2, FIX-1 Regression 4): a non-empty
evidence STRING is not authoritative — ANY other instance used to call
``complete(job, COMPLETED, 'not verified provider end')`` and free the
second permit while the original holder was still alive. Now ``complete``
builds a typed ``ProviderProof`` BOUND to the permit's job_id + generation
and requires the injected trusted ``CompletionVerifier`` to accept it; a
missing/untyped verifier or a rejected proof DENIES (no release). Release
happens ONLY on (a) actual local worker completion (this process holds the
permit fd — the owner token) or (b) recovery with the holder PROVEN gone
(flock free) AND the verified remote end; fd close + state write + unlink
are atomic under the SAME mutex, a stale generation proof never removes a
newer permit, and no TTL/PID guess or global kill exists anywhere.
Production heavy stays DISABLED until the actual provider proof wiring
(C7/C10); tests inject a fake verifier.

Admission priority (REQ-05-23): foreground/manual operations register an
actual per-operation signal (``signal_foreground`` queued/active,
``clear_foreground``); while ANY such operation is queued or active, heavy
admission is denied. The router alone does not coordinate Fish/LLM, so the
signal must come from the operation itself. There is NO preemption: a running
heavy job is never interrupted by a late foreground signal. Cooperative
cancel (``request_cancel``) only sets a flag the worker polls; the slot is
held until the worker actually exits and reports an authoritative outcome.
There is no global process kill anywhere in this module.

Text/voice semantics (REQ-05-22): text work is represented by ONE
latest-only marker (``set_text_marker`` overwrites; there is no job queue and
it never grows); voice has 0 pending — a busy coordinator simply denies
(skip), nothing is queued or retried.

C3c-1 (FIX-1 Regression 6): the voice path NEVER waits — not even on mutex
contention (the reproduced regression: voice admit blocked ~2s in the bounded
mutex retry loop). ``admit("voice")`` is ONE non-blocking attempt: a contended
mutex is an immediate typed skip (``busy``), any other lock/state error a
typed deny — never a wait on the latency path. The text background path keeps
the BOUNDED mutex retry (``MUTEX_TIMEOUT_SECONDS``, deny ``lock_error`` past
the bound). The text marker stays ONE latest-only bounded record
(``{payload, updated_at}``, overwritten — never a queue); the module stores
no prompt text of its own.

C3-R2b closes the completion/admission/job-generation binding
(REQ-05-22/23/56):

  * completion is bound to the EXACT, MANDATORY admitted generation —
    ``complete``/``complete_local`` REQUIRE the ``generation`` the admission
    decision carried (``AdmissionDecision.generation``); there is NO unbound
    completion and a stale generation never removes a newer permit;
  * LOCAL worker ended and REMOTE provider ended evidence are SEPARATE typed
    paths: ``complete`` is the remote provider end (verifier-accepted
    ``ProviderProof``, releases ONLY with the holder PROVEN gone), and
    ``complete_local`` is the explicit CPU-only local worker end (typed
    ``LocalWorkerEnd``, custody process only) — nothing is guessed by
    timeout anywhere;
  * the owner fd is CUSTODY, NOT worker completion: a verified remote proof
    while the local lifecycle is still active (fd held) NEVER releases; a
    local end claimed by a non-custodian denies; unknown/foreign/stale
    evidence denies and the permit/quarantine holds;
  * authority interfaces used in the VOICE admit path have NONBLOCKING
    SNAPSHOT semantics (``ReadinessAuthority.readiness_snapshot``) — the
    voice path never performs a blocking readiness/provider lookup and never
    adds a wait.

C3-R3 closes the final narrow lifecycle/continuity contract
(REQ-05-22/23/56):

  * JOINT local/remote end evidence: ``complete_local`` (CPU-only fast
    completion) is restricted to jobs the trusted injected ``DispatchAuthority``
    EXPLICITLY classifies as ``CPU_ONLY`` (no remote operation), with the
    local-worker end INDEPENDENTLY VERIFIED (``verify_local_end``, literal
    ``True``) and bound to the exact admission/generation; an unknown
    classification or an unverified local event DENIES — the custody fd and a
    non-empty string are NOT worker completion;
  * a ``REMOTE_DISPATCHED`` job persists the verified LOCAL end and the
    verified PROVIDER end (``complete``) as SEPARATE durable facts bound to
    the exact same admission/generation; either may arrive first and release
    happens ONLY when BOTH are confirmed. A local end while the remote outcome
    is unknown keeps the permit/quarantine (never freed on the local end
    alone); a verified provider end while the local end is unknown is recorded
    durably but NEVER frees the slot. After crash/unknown, only authoritative
    lifecycle evidence releases — completion is never inferred from
    timeout/PID/flock/custody;
  * missing/untyped ``DispatchAuthority`` (the real C7/C10/G3 wiring) keeps
    production heavy DISABLED — both completion paths deny by default;
  * CONTINUOUS verified scope boundary (completing R2a): every runtime state
    operation re-validates the authoritative namespace identity — the
    registered root, the canonical machine namespace and the bootstrap anchor
    incarnation (dev/ino) + host identity — not only at registration.
    Authoritative continuity loss EXPLICITLY invalidates the scope
    (fail-closed deny/raise); new use requires the explicit verified recovery
    (``HeavyCoordinator.verify_scope_recovery``). No alternate scope and no
    second coordinator are introduced; the voice path stays one non-blocking
    admission attempt + non-blocking authority snapshot (the continuity check
    is local host-configuration I/O, never a provider/remote lookup).

The actual readiness/provider/WORKER authority wiring is tested separately
at C7/C10 (provider/readiness) and G3 (worker end); real speculative heavy
remains DISABLED until then — tests inject fakes, the primitive claims no
end-to-end host proof.

Boundary with later C tasks: config keys (``context_prepare.cap``,
``heavy_speculative``) are C5; the real wiring of prepare/attach and the
host-side foreground/per-op signals are C6/C7/C10. Without an authoritative
completion signal heavy speculative stays disabled/skipped until the safe
gate (ADR-C-08/C-09) — at this layer that means: every uncertain state is a
deny, and a ``cap`` outside the strict typed set {0, 1} (or a missing
``fcntl``) disables heavy work fail-closed (unlike ``RerankSlots``, which
fails open).
"""
from __future__ import annotations

import contextlib
import enum
import json
import logging
import os
import random
import re
import stat
import threading
import time
import uuid
from typing import Any, Dict, Iterator, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX: no inter-process locks
    fcntl = None

logger = logging.getLogger(__name__)

__all__ = [
    "NAMESPACE_DIR_NAME", "HeavyCoordinator", "HeavyOutcome", "AdmissionDecision",
    "CoordinatorError", "coordinator_home",
    "ScopeAuthority", "CoordinatorScope", "registered_scope",
    "HostReadiness", "ReadinessAuthority",
    "ProviderProof", "CompletionVerifier", "LocalWorkerEnd",
    "JobExecutionClass", "DispatchAuthority",
    "REASON_OK", "REASON_BUSY", "REASON_FOREGROUND", "REASON_QUARANTINED",
    "REASON_LOCK_ERROR", "REASON_STATE_ERROR", "REASON_DISABLED", "REASON_BAD_REQUEST",
    "REASON_UNAVAILABLE",
]

# The one registered machine-wide namespace name (under WEFTCTX_HOME).
NAMESPACE_DIR_NAME = "heavy-coordinator"

STATE_FILE = "state.json"
MUTEX_FILE = "state.lock"
PERMIT_PREFIX = "permit-"
STATE_VERSION = 3          # C3-R2a: schema adds host_identity (identity continuity)
ANCHOR_FILE_NAME = "heavy-coordinator.anchor"   # C3-R2a: durable bootstrap anchor,
                                                # registered root level, OUTSIDE the
                                                # namespace (survives a lost namespace)
_ANCHOR_VERSION = 1

# Module-private factory token: a CoordinatorScope can ONLY be produced by
# registered_scope() (C3-R2a: the scope is not self-attested/forgeable by hand).
_SCOPE_FACTORY = object()

KINDS = ("text", "voice")
FOREGROUND_PHASES = ("queued", "active")
PERMIT_STATES = ("in_flight", "quarantined")

# job_id lands in a file name -> strict, traversal-safe shape.
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_OP_ID = 128

# Bounded mutex wait: the mutex is only ever held for short file I/O, but no
# branch waits forever (ADR-C-04: no unbounded wait).
MUTEX_TIMEOUT_SECONDS = 2.0
MUTEX_PAUSE_SECONDS = 0.005
MUTEX_JITTER_SECONDS = 0.010

# Typed deny reasons (admit never raises).
REASON_OK = "ok"
REASON_BUSY = "busy"                      # cap reached, or voice skip (C3c-1:
                                          # contended mutex -> instant skip)
REASON_FOREGROUND = "foreground"          # a foreground/manual op is queued|active
REASON_QUARANTINED = "quarantined"        # an unknown-end job holds a permit
REASON_LOCK_ERROR = "lock_error"          # flock/filesystem error (fail-closed)
REASON_STATE_ERROR = "state_error"        # corrupt/unreadable durable state
REASON_DISABLED = "disabled"              # cap not in {0,1} strict set, or fcntl unavailable
REASON_BAD_REQUEST = "bad_request"        # invalid kind/job_id
REASON_UNAVAILABLE = "unavailable"        # C3b-1: no authoritative READY signal (lost/unknown)

# One warning per process per failure signature (slots.py / health.py pattern).
_warned: set = set()


def _warn_once(operation: str, error: BaseException) -> None:
    signature = f"coordinator:{operation}:{type(error).__name__}:{error}"
    if signature in _warned:
        return
    _warned.add(signature)
    logger.warning("WeftCtx heavy coordinator %s failed; heavy speculative is "
                   "DENIED (fail-closed): %s", operation, error)


def _mutex_try_once(handle) -> bool:
    """ONE non-blocking mutex acquisition attempt (C3c-1).

    True on success, False when the mutex is contended — the voice path uses
    this to skip instantly (no wait, not even the bounded retry). A flock
    error is fail-closed (``CoordinatorError(lock_error)``), never a wait.
    """
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError as exc:
        raise CoordinatorError(REASON_LOCK_ERROR, f"mutex flock failed: {exc}") from exc


def coordinator_home() -> str:
    """A CANDIDATE machine-wide namespace path (not per-db, not per-profile).

    ``$WEFTCTX_HOME/heavy-coordinator``, default ``~/.weftctx/heavy-coordinator``
    (same convention as ``inbox.py``): every WeftCtx process of this user on
    this machine — any profile, any database — coordinates through it.

    C3a-2: this path is only a candidate for the host to REGISTER via
    ``registered_scope``; by itself (per-profile env included) it is NOT an
    authority. The coordinator gate is the injected typed scope.
    """
    home = os.environ.get("WEFTCTX_HOME") or os.path.expanduser("~/.weftctx")
    return os.path.join(home, NAMESPACE_DIR_NAME)


class ScopeAuthority:
    """Typed host-injected trust over coordinator namespace paths (C3a-2).

    The host builds an authority from ITS registered configuration; tests
    inject a mock subclass. ``verify(path)`` answers whether a canonical
    absolute directory lies inside a registered root for the coordinator
    namespace. Python cannot cryptographically stop a caller from forging
    objects — the trust boundary is the same-machine host that injects the
    authority; what IS enforced here: the coordinator only ever operates
    inside a ``CoordinatorScope`` produced by ``registered_scope`` over a
    verified ``ScopeAuthority``, never a self-attested path string/bool.

    C3-R2a (durable coordinator contract): the authority ALSO exposes the
    typed host configuration the singleton/bootstrap need —
    ``registered_root()`` (the canonical registered root directory) and
    ``host_identity()`` (a stable non-empty host identity string). A missing,
    untyped or empty value is NOT an authority: registration fails closed.
    The actual authoritative host configuration is wired at C10; until then
    this interface is the safe disabled seam, never a guess.
    """

    def verify(self, path: str) -> bool:
        raise NotImplementedError

    def registered_root(self) -> str:
        raise NotImplementedError

    def host_identity(self) -> str:
        raise NotImplementedError


class CoordinatorScope:
    """The typed registered scope: one canonical, authority-verified namespace
    directory shared machine-wide by every profile and database.

    Instances are produced ONLY by ``registered_scope`` — the instance itself
    is the verification (C3a-2). C3-R2a: the scope is UNFORGEABLE and
    IMMUTABLE — the direct constructor refuses (a hand-built scope is not a
    verification), and the attributes cannot be reassigned or deleted after
    registration (a scope is not mutable).
    """

    __slots__ = ("_state_dir", "_authority")

    def __init__(self, *args: Any, **kwargs: Any):
        raise CoordinatorError(
            REASON_DISABLED,
            "CoordinatorScope is produced ONLY by registered_scope(); "
            "a hand-built scope is not an authority")

    @classmethod
    def _create(cls, state_dir: str, authority: ScopeAuthority,
                token: Any) -> "CoordinatorScope":
        if token is not _SCOPE_FACTORY:
            raise CoordinatorError(REASON_DISABLED, "invalid scope factory token")
        scope = cls.__new__(cls)
        object.__setattr__(scope, "_state_dir", state_dir)
        object.__setattr__(scope, "_authority", authority)
        return scope

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("CoordinatorScope is immutable after registration")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("CoordinatorScope is immutable after registration")

    @property
    def state_dir(self) -> str:
        return self._state_dir

    @property
    def authority(self) -> ScopeAuthority:
        return self._authority


class HostReadiness(enum.Enum):
    """Typed authoritative host-readiness signals (C3b-1).

    READY is the ONLY signal that can admit heavy work. UNAVAILABLE is an
    explicit "host is NOT ready" — it is NOT idle/ready: "no signal" and
    "unavailable" both deny, never a blanket "unavailable = idle".
    """
    READY = "ready"
    UNAVAILABLE = "unavailable"


class ReadinessAuthority:
    """Typed host-injected authoritative readiness signal (C3b-1, FIX-1 Reg 3).

    The host builds an authority from ITS actual coordination state (the C10
    wiring comes later; tests inject a mock trusted adapter). ``readiness()``
    returns a ``HostReadiness``; ANY other return value, an exception, or a
    missing/untyped authority means the signal is LOST/UNKNOWN -> heavy
    admission DENIES fail-closed. The trust boundary is the same-machine host
    that injects the authority (same pattern as ``ScopeAuthority``).

    C3-R2b: ``readiness_snapshot()`` is the NONBLOCKING SNAPSHOT of the same
    signal — an instantaneous last-known answer that NEVER blocks and never
    performs a provider lookup. It is the interface the VOICE admit path is
    allowed to call (the voice path must not wait on the latency path); the
    text background path keeps the ``readiness()`` poll. A missing, untyped,
    erroring or non-READY snapshot denies exactly like a lost poll signal.
    """

    def readiness(self) -> HostReadiness:
        raise NotImplementedError

    def readiness_snapshot(self) -> HostReadiness:
        raise NotImplementedError


def _canonical_no_symlink(path: str) -> Optional[str]:
    """Canonical absolute path with no symlink component; None if not."""
    if not isinstance(path, str) or not path:
        return None
    absolute = os.path.abspath(path)
    if os.path.realpath(absolute) != absolute:
        return None                      # a symlink resolves somewhere else
    probe = absolute
    while True:
        if os.path.islink(probe):
            return None
        parent = os.path.dirname(probe)
        if parent == probe:
            return absolute
        probe = parent


def registered_scope(state_dir: str, authority: ScopeAuthority) -> CoordinatorScope:
    """Explicit registered first-authorization — the ONLY way to obtain a scope.

    C3-R2a (durable coordinator contract), on the approved host/namespace
    boundary:

      * the authority must be a typed ``ScopeAuthority`` exposing
        ``registered_root()`` and ``host_identity()`` (anything else — a
        duck-typed look-alike, a missing/empty identity — is ``disabled``,
        fail-closed);
      * the candidate must be canonical (no symlinks), accepted by the
        authority, and be THE ONE exact canonical machine namespace
        ``<registered_root>/heavy-coordinator`` (machine-wide singleton): an
        alternative namespace under the same authority is REFUSED;
      * EXPLICIT DURABLE BOOTSTRAP vs LOST/REPLACED state: the bootstrap
        anchor (``<registered_root>/heavy-coordinator.anchor``, OUTSIDE the
        namespace, so it survives a lost namespace) records the host identity
        and the namespace dev/ino. First bootstrap (no anchor AND no
        namespace) creates namespace + anchor + initial state under this
        authorization; a namespace without its anchor, an anchor without its
        namespace, a replaced namespace (dev/ino changed), a missing state.json
        or an identity mismatch is LOST/UNCERTAIN durable state ->
        ``CoordinatorError``, NEVER an automatic re-init (registered init !=
        lost state, C3a-3).

    Raises ``CoordinatorError`` (``disabled`` / ``state_error`` /
    ``lock_error``) on anything missing, unverified or uncreatable —
    fail-closed. The mkdir stays inside the registered root (C3a-2).
    """
    if fcntl is None:  # pragma: no cover - non-POSIX: no inter-process locks
        raise CoordinatorError(REASON_DISABLED, "fcntl unavailable; cannot register scope")
    if not isinstance(authority, ScopeAuthority):
        raise CoordinatorError(
            REASON_DISABLED, "scope authority is not a typed ScopeAuthority")
    try:
        root = authority.registered_root()
        identity = authority.host_identity()
    except Exception as exc:
        raise CoordinatorError(
            REASON_DISABLED,
            f"authority does not expose typed registered_root/host_identity: {exc}") from exc
    canonical_root = _canonical_no_symlink(root) if isinstance(root, str) else None
    if canonical_root is None or not os.path.isdir(canonical_root):
        raise CoordinatorError(
            REASON_DISABLED, f"registered root missing or not canonical: {root!r}")
    if not isinstance(identity, str) or not identity:
        raise CoordinatorError(
            REASON_DISABLED, "host identity must be a non-empty string")
    canonical = _canonical_no_symlink(state_dir)
    if canonical is None:
        raise CoordinatorError(
            REASON_DISABLED, f"scope path is not canonical/no-symlink: {state_dir!r}")
    if not authority.verify(canonical):
        raise CoordinatorError(
            REASON_DISABLED, f"scope not accepted by the registered authority: {canonical!r}")
    canonical_namespace = os.path.join(canonical_root, NAMESPACE_DIR_NAME)
    if canonical != canonical_namespace:
        # C3-R2a machine-wide singleton: ONE exact canonical machine namespace
        # per authority — an inadvertent alternative namespace is refused.
        raise CoordinatorError(
            REASON_DISABLED,
            f"alternative namespace refused: the ONE canonical machine namespace "
            f"is {canonical_namespace!r}, got {canonical!r}")
    anchor_path = os.path.join(canonical_root, ANCHOR_FILE_NAME)
    # Bounded bootstrap-vs-lost decision (never an unbounded wait, ADR-C-04):
    # a transient "namespace without anchor" can only be a concurrent first
    # bootstrap in progress; past the bound it is LOST/UNCERTAIN -> deny.
    deadline = time.monotonic() + MUTEX_TIMEOUT_SECONDS
    while True:
        anchor_exists = os.path.lexists(anchor_path)
        dir_exists = os.path.isdir(canonical)
        if not dir_exists and os.path.lexists(canonical):
            raise CoordinatorError(
                REASON_DISABLED, f"namespace path exists but is not a directory: {canonical!r}")
        if anchor_exists and not dir_exists:
            # C3-R2a: the anchor OUTLIVES its namespace — the namespace is
            # LOST. Re-initialization is refused (explicit durable bootstrap
            # != automatic re-init; a live holder's evidence must never be
            # erased by re-registering over a recreated path).
            raise CoordinatorError(
                REASON_STATE_ERROR,
                "lost namespace: bootstrap anchor present without its namespace "
                "directory; re-initialization is refused")
        if dir_exists and not anchor_exists:
            if time.monotonic() >= deadline:
                raise CoordinatorError(
                    REASON_STATE_ERROR,
                    "bootstrap anchor missing while the namespace exists; host "
                    "identity cannot be confirmed (fail-closed, no automatic re-init)")
            time.sleep(MUTEX_PAUSE_SECONDS + random.random() * MUTEX_JITTER_SECONDS)
            continue
        if anchor_exists and dir_exists:
            # Runtime recovery over an ALREADY bootstrapped namespace: the
            # anchor must verify identity + namespace + dev/ino (a replaced
            # namespace at the same path fails closed), and the durable state
            # must still be present (a missing state.json is LOST, C3a-3).
            anchor = _read_anchor(anchor_path)
            _validate_anchor(anchor, identity, canonical)
            try:
                with _namespace_mutex(canonical):
                    state_path = os.path.join(canonical, STATE_FILE)
                    if os.path.islink(state_path) or not os.path.isfile(state_path):
                        raise CoordinatorError(
                            REASON_STATE_ERROR,
                            "lost durable state: namespace exists without state.json; "
                            "re-initialization is refused (registered init != lost state)")
            except CoordinatorError:
                raise
            except OSError as exc:
                raise CoordinatorError(
                    REASON_STATE_ERROR,
                    f"namespace not usable inside registered root: {exc}") from exc
            return CoordinatorScope._create(canonical, authority, _SCOPE_FACTORY)
        # Neither anchor nor namespace: the explicit registered FIRST bootstrap
        # — the only path that ever creates the anchor and the initial state.
        try:
            os.mkdir(canonical, mode=0o700)
        except FileExistsError:
            continue          # a concurrent registrant won the mkdir; re-decide
        except OSError as exc:
            raise CoordinatorError(
                REASON_DISABLED,
                f"namespace not creatable inside registered root: {exc}") from exc
        dir_stat = os.stat(canonical)
        try:
            _write_anchor_excl(anchor_path, {
                "version": _ANCHOR_VERSION,
                "host_identity": identity,
                "namespace": canonical,
                "namespace_dev": dir_stat.st_dev,
                "namespace_ino": dir_stat.st_ino,
                "created_at": time.time(),
            })
        except FileExistsError:
            continue          # concurrent anchor writer; re-decide (validate)
        except (OSError, CoordinatorError) as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR, f"bootstrap anchor not writable: {exc}") from exc
        # Explicit registered FIRST-INIT: the bootstrap creator writes the
        # durable initial state under the namespace mutex (C3a-3).
        try:
            with _namespace_mutex(canonical):
                state_path = os.path.join(canonical, STATE_FILE)
                if os.path.islink(state_path) or not os.path.isfile(state_path):
                    _atomic_write_state(canonical, _default_state(identity))
        except CoordinatorError:
            raise
        except OSError as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR,
                f"namespace not usable inside registered root: {exc}") from exc
        return CoordinatorScope._create(canonical, authority, _SCOPE_FACTORY)


def _open_safe_lock(path: str):
    """Open a lock file as a SAFE regular-file descriptor (C3-R2a).

    ``O_NOFOLLOW`` refuses a symlinked lock (no follow, no chmod-through),
    the ``S_ISREG`` check refuses any non-regular file, and the permission
    fix is ``fchmod`` on the OPEN DESCRIPTOR — never a path chmod that could
    follow a symlink into another file.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise CoordinatorError(REASON_LOCK_ERROR, f"lock file is not a regular file: {path!r}")
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def _write_anchor_excl(anchor_path: str, payload: Dict[str, Any]) -> None:
    """Create the bootstrap anchor exclusively (O_EXCL|O_NOFOLLOW) + fsync.

    A concurrent first bootstrap can only ONE win the O_EXCL creation; the
    loser re-decides. ``FileExistsError`` propagates to the caller.
    """
    fd = os.open(anchor_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
    except (TypeError, ValueError) as exc:
        raise CoordinatorError(
            REASON_STATE_ERROR, f"bootstrap anchor not serialisable: {exc}") from exc
    dir_fd = os.open(os.path.dirname(anchor_path), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _read_anchor(anchor_path: str) -> Dict[str, Any]:
    """Read the bootstrap anchor through a safe regular-file descriptor."""
    try:
        fd = os.open(anchor_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise CoordinatorError(
            REASON_STATE_ERROR, f"bootstrap anchor unreadable: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise CoordinatorError(
                REASON_STATE_ERROR, "bootstrap anchor is not a regular file")
        with os.fdopen(fd, encoding="utf-8") as fh:   # fd owned by fh here
            raw_bytes = fh.read()
    except OSError as exc:
        raise CoordinatorError(
            REASON_STATE_ERROR, f"bootstrap anchor unreadable: {exc}") from exc
    try:
        anchor = json.loads(raw_bytes)
    except ValueError as exc:
        raise CoordinatorError(
            REASON_STATE_ERROR, f"bootstrap anchor unreadable: {exc}") from exc
    if not isinstance(anchor, dict):
        raise CoordinatorError(REASON_STATE_ERROR, "bad bootstrap anchor shape")
    return anchor


def _validate_anchor(anchor: Dict[str, Any], identity: str, canonical: str) -> None:
    """Verify the anchor binds THIS host identity and THIS exact namespace.

    Identity mismatch, namespace mismatch or a REPLACED namespace directory
    (dev/ino changed — the path was recreated) are uncertain durable state:
    fail-closed, never a re-init (C3-R2a).
    """
    if anchor.get("version") != _ANCHOR_VERSION:
        raise CoordinatorError(
            REASON_STATE_ERROR, "bad bootstrap anchor version")
    if anchor.get("host_identity") != identity:
        raise CoordinatorError(
            REASON_STATE_ERROR,
            "bootstrap anchor host identity mismatch: the namespace was "
            "bootstrapped under another authoritative host identity")
    if anchor.get("namespace") != canonical:
        raise CoordinatorError(
            REASON_STATE_ERROR, "bootstrap anchor namespace mismatch")
    try:
        dir_stat = os.stat(canonical)
    except OSError as exc:
        raise CoordinatorError(
            REASON_STATE_ERROR, f"namespace not statable: {exc}") from exc
    if (dir_stat.st_dev != anchor.get("namespace_dev")
            or dir_stat.st_ino != anchor.get("namespace_ino")):
        raise CoordinatorError(
            REASON_STATE_ERROR,
            "namespace REPLACED: dev/ino changed under the surviving anchor; "
            "identity cannot be confirmed (fail-closed)")


@contextlib.contextmanager
def _namespace_mutex(state_dir: str) -> Iterator[None]:
    """Bounded flock mutex over ``<state_dir>/state.lock`` — the ONE mutex
    mechanism shared by ``registered_scope`` (first-init/lost-state decision)
    and ``HeavyCoordinator`` runtime writes, so registration serialises with
    every state read-modify-write. Bounded wait, never hangs (ADR-C-04).
    C3-R2a: the mutex file opens through the safe regular-file descriptor
    (O_NOFOLLOW + S_ISREG + fchmod), so a symlinked/replaced lock denies
    instead of being followed or chmod'ed through.
    """
    handle = _open_safe_lock(os.path.join(state_dir, MUTEX_FILE))
    deadline = time.monotonic() + MUTEX_TIMEOUT_SECONDS
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                handle.close()
                raise CoordinatorError(
                    REASON_LOCK_ERROR, f"namespace mutex busy for {MUTEX_TIMEOUT_SECONDS}s")
            time.sleep(MUTEX_PAUSE_SECONDS + random.random() * MUTEX_JITTER_SECONDS)
        except OSError as exc:
            handle.close()
            raise CoordinatorError(REASON_LOCK_ERROR, f"mutex flock failed: {exc}") from exc
    try:
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


class CoordinatorError(Exception):
    """Fail-closed infrastructure error; carries the typed deny reason.

    Raised by the signal methods (foreground/text-marker) so the host notices;
    ``admit`` converts it into a typed DENY instead (never fails open).
    """

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class HeavyOutcome(enum.Enum):
    """Authoritative remote outcomes accepted by ``complete`` (both prove the
    remote task ended: finished OR confirmed failed). Anything else — timeout,
    crash, unknown — is NOT an outcome and never releases a permit."""
    COMPLETED = "completed"
    FAILED = "failed"


class ProviderProof:
    """Typed REMOTE provider-task end evidence BOUND to one admitted job
    (C3b-2, C3-R2b: the remote half of the local/remote evidence split).

    The proof carries the permit's ``job_id`` and ``generation`` (the permit
    record is regenerated on every re-admission of the same job_id), the
    claimed outcome and the evidence string. A proof is only as authoritative
    as the injected ``CompletionVerifier`` that accepts it — the object alone
    proves nothing.
    """

    __slots__ = ("job_id", "generation", "outcome", "evidence")

    def __init__(self, job_id: str, generation: int,
                 outcome: HeavyOutcome, evidence: str):
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            raise ValueError(f"proof job_id invalid: {job_id!r}")
        if type(generation) is not int or generation < 1:
            raise ValueError(f"proof generation must be a positive int, got {generation!r}")
        if not isinstance(outcome, HeavyOutcome):
            raise ValueError(f"proof outcome must be a HeavyOutcome, got {outcome!r}")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("proof evidence must be a non-empty string")
        self.job_id = job_id
        self.generation = generation
        self.outcome = outcome
        self.evidence = evidence


class LocalWorkerEnd:
    """Typed LOCAL worker-end evidence BOUND to one admitted generation
    (C3-R2b: the local half of the local/remote evidence split).

    The explicit CPU-only path: the local worker of an admitted job reported
    ITS OWN end, bound to the exact ``job_id`` + ``generation`` of the
    admission it belongs to. This is LOCAL lifecycle evidence ONLY — it never
    proves a remote provider task ended (that is ``ProviderProof`` + the
    injected verifier), and it is only accepted from the custody process that
    holds the permit fd. The actual worker-end authority wiring is the C7/G3
    gate; production heavy stays disabled until then.
    """

    __slots__ = ("job_id", "generation", "outcome", "evidence")

    def __init__(self, job_id: str, generation: int,
                 outcome: HeavyOutcome, evidence: str):
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            raise ValueError(f"local end job_id invalid: {job_id!r}")
        if type(generation) is not int or generation < 1:
            raise ValueError(f"local end generation must be a positive int, got {generation!r}")
        if not isinstance(outcome, HeavyOutcome):
            raise ValueError(f"local end outcome must be a HeavyOutcome, got {outcome!r}")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("local end evidence must be a non-empty string")
        self.job_id = job_id
        self.generation = generation
        self.outcome = outcome
        self.evidence = evidence


class CompletionVerifier:
    """Typed host-injected verifier of provider-task evidence (C3b-2).

    ``verify(proof)`` answers whether the proof reflects an ACTUAL provider
    task end. Only a literal ``True`` release a permit; False, any other
    value or an exception DENIES (fail-closed). The trust boundary is the
    same-machine host that injects the verifier (same pattern as
    ``ScopeAuthority``/``ReadinessAuthority``); tests inject a fake verifier.
    Production heavy stays DISABLED until the real provider-proof wiring
    (C7/C10) — no verifier means ``complete`` never releases.
    """

    def verify(self, proof: ProviderProof) -> bool:
        raise NotImplementedError


class JobExecutionClass(enum.Enum):
    """Typed authoritative EXECUTION classification of one admitted job
    (C3-R3: the CPU-only vs remote-dispatched distinction).

    CPU_ONLY means the job was explicitly classified as having NO remote
    operation — the ONLY class that may take the CPU-only fast completion in
    ``complete_local``. REMOTE_DISPATCHED means the job needs the JOINT
    local+remote end evidence (both durable facts) before release. ANY other
    value — a missing authority, an unknown return, an error — is UNKNOWN and
    denies fail-closed; nothing is ever guessed.
    """
    CPU_ONLY = "cpu_only"
    REMOTE_DISPATCHED = "remote_dispatched"


class DispatchAuthority:
    """Typed host-injected trusted admission/dispatch authority (C3-R3).

    Two responsibilities, both fail-closed on anything but a literal typed
    answer:

      * ``classify(job_id, generation)`` — the EXECUTION classification of one
        admitted job (``JobExecutionClass``); ONLY CPU_ONLY / REMOTE_DISPATCHED
        are classifications, anything else (unknown value, error, a missing
        authority) denies both completion paths;
      * ``verify_local_end(end)`` — INDEPENDENT verification of a typed
        ``LocalWorkerEnd``: the custody fd and a non-empty string are NOT
        worker completion, so the local end must be verified here (literal
        ``True``) before it releases (CPU-only) or is persisted as a durable
        fact (remote-dispatched).

    The trust boundary is the same-machine host that injects the authority
    (same pattern as ``ScopeAuthority``/``ReadinessAuthority``/
    ``CompletionVerifier``); tests inject a mock. The actual dispatch/worker
    authority wiring is the C7/C10/G3 gate — production heavy stays DISABLED
    until then: no authority means both completion paths deny by default.
    """

    def classify(self, job_id: str, generation: int) -> JobExecutionClass:
        raise NotImplementedError

    def verify_local_end(self, end: "LocalWorkerEnd") -> bool:
        raise NotImplementedError


class AdmissionDecision:
    """The typed result of one admission decision (allowed or a deny reason).

    C3-R2b: an ALLOWED decision carries the exact admitted ``generation`` —
    the completion binding the worker must use (``complete``/
    ``complete_local`` REQUIRE it). Denied decisions carry ``None``.
    """

    __slots__ = ("allowed", "reason", "job_id", "kind", "generation")

    def __init__(self, allowed: bool, reason: str, job_id: str, kind: str,
                 generation: Optional[int] = None):
        self.allowed = allowed
        self.reason = reason
        self.job_id = job_id
        self.kind = kind
        self.generation = generation

    def __repr__(self) -> str:
        return (f"AdmissionDecision(allowed={self.allowed}, reason={self.reason!r}, "
                f"job_id={self.job_id!r}, kind={self.kind!r}, "
                f"generation={self.generation!r})")


def _default_state(host_identity: str) -> Dict[str, Any]:
    return {"version": STATE_VERSION, "host_identity": host_identity,
            "permits": {}, "foreground": {},
            "text_marker": None, "seq": 0, "epoch": 0, "readiness": None,
            "generations": {}}


def _atomic_write_state(state_dir: str, state: Dict[str, Any]) -> None:
    """Atomic durable write: tmp + fsync(file) + os.replace + fsync(parent dir).

    C3a-3: the parent-directory fsync makes the rename itself durable — a
    power loss can never leave the namespace pointing at a pre-rename (or
    missing) state file. Used by the runtime writer AND by the explicit
    registered first-init in ``registered_scope``.

    C3-R2a (safe regular-file I/O): the temp file name is RANDOMIZED
    (unpredictable, not pid-guessable) and opened O_EXCL|O_NOFOLLOW — a
    pre-planted symlink can never be written through or renamed into
    ``state.json``; the permission is fixed by the O_CREAT mode (no path
    chmod). On any failure the temp file is removed (best effort).
    """
    path = os.path.join(state_dir, STATE_FILE)
    tmp = f"{path}.tmp.{uuid.uuid4().hex}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(state_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise CoordinatorError(REASON_STATE_ERROR, f"state write failed: {exc}") from exc
    except (TypeError, ValueError) as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise CoordinatorError(REASON_STATE_ERROR, f"state not serialisable: {exc}") from exc


class HeavyCoordinator:
    """The shared heavy-task coordinator: machine-wide cap, fail-closed.

    ``cap`` is the speculative global heavy cap (contract default 1; the
    ``context_prepare.cap`` config key is C5). STRICT typed cap: ONLY the
    ints ``0`` and ``1`` are valid (``bool`` excluded — ``True``/``False``
    are NOT caps); ANY other value (float, str, bool, int>1, int<0, NaN,
    None, arbitrary object) DISABLES heavy work fail-closed — the
    coordinator enforces its own typed cap and does NOT rely on C5
    config-validation alone. ``cap == 0`` or missing ``fcntl`` likewise
    DISABLES heavy (every admit denies ``disabled``) — the opposite of
    ``RerankSlots`` fail-open, on purpose (ADR-C-09).

    ``scope`` (C3a-2) must be a typed injected ``CoordinatorScope`` from
    ``registered_scope``; ANY other value (None, a plain path string, a
    bool) is self-attested, NOT an authority -> the coordinator is DISABLED
    fail-closed (every admit denies ``disabled``, signals raise). The
    installed production namespace path is unchanged; the host injects it.

    ``readiness`` (C3b-1) must be a typed injected ``ReadinessAuthority``;
    ANY other value (None included) is NOT a trusted coordination authority
    -> heavy admission DENIES ``disabled`` even with an empty foreground:
    "no signal" is never read as idle/ready. With an authority present, only
    an explicit ``HostReadiness.READY`` admits; lost/unknown/unavailable
    signals deny ``unavailable`` fail-closed.

    ``verifier`` (C3b-2) must be a typed injected ``CompletionVerifier``;
    ANY other value (None included) means ``complete`` DENIES every release:
    a non-empty evidence string alone is NOT authoritative, and production
    heavy stays disabled until the actual provider proof (C7/C10).

    C3-R2b completion binding: ``complete`` (REMOTE provider end) and
    ``complete_local`` (LOCAL worker end, explicit CPU-only typed path) both
    REQUIRE the exact admitted ``generation`` from the admission decision.
    The owner fd is custody, NOT worker completion. Unknown/foreign/stale
    evidence denies; the permit/quarantine holds. The voice admit path uses
    the authority's NONBLOCKING ``readiness_snapshot`` — never a blocking
    provider lookup.

    C3-R3 joint end evidence: ``dispatch`` must be a typed injected
    ``DispatchAuthority``; ANY other value (None included) means BOTH
    completion paths DENY every end — a CPU-only fast completion exists ONLY
    for jobs the authority explicitly classifies CPU_ONLY with an
    independently verified local end, and a remote-dispatched job releases
    ONLY when the verified local end AND the verified provider end are BOTH
    persisted as durable facts bound to the exact same admission/generation
    (either may arrive first). Production heavy stays disabled until the real
    C7/C10/G3 wiring.

    C3-R3 continuous scope boundary: every runtime state operation re-validates
    the authoritative namespace identity (registered root, canonical machine
    namespace, bootstrap anchor incarnation dev/ino, host identity) — not only
    at registration. Continuity loss EXPLICITLY invalidates the coordinator
    scope (every operation denies/raises fail-closed); new use requires the
    explicit ``verify_scope_recovery()``.
    """

    def __init__(self, scope: Optional[CoordinatorScope] = None, cap: int = 1,
                 readiness: Optional[ReadinessAuthority] = None,
                 verifier: Optional[CompletionVerifier] = None,
                 dispatch: Optional[DispatchAuthority] = None):
        if isinstance(scope, CoordinatorScope):
            self.state_dir = scope.state_dir
        else:
            self.state_dir = None        # missing/unverified authority -> disabled
        self.scope = scope if isinstance(scope, CoordinatorScope) else None
        # C3b-1: typed injected readiness authority; anything else -> none.
        self.readiness = readiness if isinstance(readiness, ReadinessAuthority) else None
        # C3b-2: typed injected provider-proof verifier; anything else -> none
        # (complete() then DENIES every release — production heavy stays
        # disabled until the actual provider proof wiring, C7/C10).
        self.verifier = verifier if isinstance(verifier, CompletionVerifier) else None
        # C3-R3: typed injected admission/dispatch authority (execution
        # classification + independent local-end verification); anything else
        # -> none, and BOTH completion paths then DENY every end (production
        # heavy stays disabled until the real C7/C10/G3 wiring).
        self.dispatch = dispatch if isinstance(dispatch, DispatchAuthority) else None
        # C3-R3: sticky scope invalidation on authoritative continuity loss —
        # cleared ONLY by an explicit verified recovery (verify_scope_recovery).
        self._scope_lost = False
        # C3a-1: strict typed cap — exactly int 0 or 1, bool excluded.
        # Everything else -> 0 (DISABLED, fail-closed deny of all heavy).
        if type(cap) is int and cap in (0, 1):
            self.cap = cap
        else:
            self.cap = 0
        self._fds_guard = threading.Lock()
        # job_id -> open permit file handle, for jobs THIS process admitted
        # (complete() closes its own fd; a cross-process complete() unlinks
        # the file instead — the holder's stale fd then locks an unlinked
        # inode and is harmless).
        self._permits: Dict[str, Any] = {}

    # ------------------------------------------------------------------ admit

    def admit(self, kind: str, *, profile_id: Optional[str] = None,
              db_path: Optional[str] = None, job_id: Optional[str] = None
              ) -> AdmissionDecision:
        """Atomically decide whether a heavy speculative job may start.

        Never raises and never fails open: every uncertainty (lock error,
        corrupt state, quarantined permit, live foreground/manual op, cap
        reached, missing/lost readiness authority) is a typed DENY. On ALLOW
        the permit flock is already held and the decision carries the exact
        admitted ``generation``; the job must end through ``complete``
        (remote provider end) or ``complete_local`` (local worker end) bound
        to that generation.

        C3c-1: ``admit("voice")`` NEVER waits — the mutex acquisition is ONE
        non-blocking attempt (a contended mutex is an immediate ``busy``
        skip); the text path keeps the bounded mutex retry.
        """
        if fcntl is None:  # pragma: no cover - non-POSIX
            return self._deny(REASON_DISABLED, "fcntl", job_id or "", kind)
        if self.state_dir is None:   # C3a-2: missing/unverified scope -> disabled
            return self._deny(REASON_DISABLED, "scope", job_id or "", kind)
        if self.cap <= 0:
            return self._deny(REASON_DISABLED, "cap", job_id or "", kind)
        if self.readiness is None:   # C3b-1: no trusted authority -> DENY (not idle)
            return self._deny(REASON_DISABLED, "readiness", job_id or "", kind)
        if kind not in KINDS:
            return self._deny(REASON_BAD_REQUEST, "kind",
                              job_id if isinstance(job_id, str) else "", str(kind))
        if job_id is None:
            job_id = uuid.uuid4().hex
        elif not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            return self._deny(REASON_BAD_REQUEST, "job_id",
                              job_id if isinstance(job_id, str) else "", kind)
        try:
            decision = self._admit_locked(kind, profile_id, db_path, job_id,
                                          voice_skip=(kind == "voice"))
        except CoordinatorError as exc:
            _warn_once("admit", exc)
            return self._deny(exc.reason, "state", job_id, kind)
        except OSError as exc:
            _warn_once("admit", exc)
            return self._deny(REASON_LOCK_ERROR, "state", job_id, kind)
        return decision

    def _admit_locked(self, kind: str, profile_id: Optional[str],
                      db_path: Optional[str], job_id: str,
                      *, voice_skip: bool = False) -> AdmissionDecision:
        with self._mutex(voice_skip=voice_skip):
            state = self._read_state()
            # 0) C3b-1: authoritative readiness poll — ONLY an explicit READY
            #    signal proceeds. Missing authority was denied in admit();
            #    here an UNAVAILABLE / unknown / erroring signal is a typed
            #    deny recorded durably (epoch bump), never read as idle.
            # C3-R2b: the VOICE path calls the NONBLOCKING SNAPSHOT
            # (readiness_snapshot) — never a blocking readiness/provider
            # lookup, so no wait is added to the voice latency path; the text
            # background path keeps the readiness() poll.
            try:
                if voice_skip:
                    signal = self.readiness.readiness_snapshot()
                else:
                    signal = self.readiness.readiness()
            except Exception as exc:      # lost signal -> fail-closed, not idle
                _warn_once("readiness", exc)
                signal = None
            if signal is not HostReadiness.READY:
                recorded = state["readiness"]
                if not (isinstance(recorded, dict) and recorded.get("state") == "unavailable"):
                    state["epoch"] += 1
                    state["readiness"] = {"state": "unavailable",
                                          "epoch": state["epoch"],
                                          "updated_at": time.time()}
                    state["seq"] += 1
                    self._write_state(state)
                return self._deny(REASON_UNAVAILABLE, "readiness", job_id, kind)
            # 1) Crash sweep: an in-flight permit whose holder is gone (flock
            #    free) is quarantined durably — flock alone is NOT proof of
            #    remote completion (ADR-C-09). Unknown end -> deny new heavy.
            quarantined_now = False
            for held_id, rec in state["permits"].items():
                if rec["state"] == "in_flight" and not self._holder_alive(held_id):
                    rec["state"] = "quarantined"
                    rec["updated_at"] = time.time()
                    quarantined_now = True
            if quarantined_now:
                self._write_state(state)
            if any(rec["state"] == "quarantined" for rec in state["permits"].values()):
                return self._deny(REASON_QUARANTINED, "quarantine", job_id, kind)
            # 2) Foreground/manual admission priority: ANY queued OR active
            #    per-op signal denies heavy admission (REQ-05-23, AC-05-23b).
            if state["foreground"]:
                return self._deny(REASON_FOREGROUND, "foreground", job_id, kind)
            # 3) The cap: live in-flight jobs (cap=1 -> machine-wide single slot).
            in_flight = sum(1 for rec in state["permits"].values()
                            if rec["state"] == "in_flight")
            if in_flight >= self.cap:
                return self._deny(REASON_BUSY, "cap", job_id, kind)
            # 4) Grant: lock the permit FIRST, then write the record. A crash
            #    between the two leaves an orphan lock file the OS drops —
            #    never a phantom in-flight record that would quarantine forever.
            handle = self._lock_permit(job_id)
            if handle is None:
                return self._deny(REASON_LOCK_ERROR, "permit", job_id, kind)
            # C3b-1: record the authoritative READY observation (valid-op
            # signal) with the authority epoch — bumped on every transition
            # INTO ready (fresh or from unavailable), stable while ready.
            recorded = state["readiness"]
            if not (isinstance(recorded, dict) and recorded.get("state") == "ready"):
                state["epoch"] += 1
            state["readiness"] = {"state": "ready", "epoch": state["epoch"],
                                  "updated_at": time.time()}
            # C3b-2: per-job generation — a re-admission of the same job_id
            # (after a release) bumps it, so a stale generation proof can
            # never be confused with the CURRENT permit.
            generation = state["generations"].get(job_id, 0) + 1
            state["generations"][job_id] = generation
            state["permits"][job_id] = {
                "state": "in_flight", "kind": kind,
                "profile_id": profile_id, "db_path": db_path,
                "cancel_requested": False, "epoch": state["epoch"],
                "generation": generation, "updated_at": time.time(),
            }
            state["seq"] += 1
            try:
                self._write_state(state)
            except CoordinatorError:
                self._close_permit(job_id, handle)
                raise
            with self._fds_guard:
                self._permits[job_id] = handle
            # C3-R2b: the decision carries the exact admitted generation —
            # the completion binding the worker must use.
            return AdmissionDecision(True, REASON_OK, job_id, kind, generation)

    # ---------------------------------------------------------------- complete

    def complete(self, job_id: str, outcome: HeavyOutcome, evidence: str, *,
                 generation: int) -> bool:
        """Record/act on a VERIFIED REMOTE provider end (C3-R3 joint contract).

        ``outcome`` must be COMPLETED or FAILED, ``evidence`` a non-empty
        string and ``generation`` the EXACT admitted generation the
        admission decision carried — the generation binding is MANDATORY
        (C3-R2b): a bad/missing binding raises ``ValueError``/``TypeError``
        and a stale generation NEVER removes a newer permit. The string alone
        is NOT authoritative: a typed ``ProviderProof`` bound to the permit's
        job_id + generation must be accepted by the injected
        ``CompletionVerifier`` (literal ``True``).

        C3-R3: the remote end applies ONLY to a job the trusted
        ``DispatchAuthority`` explicitly classifies REMOTE_DISPATCHED — a
        CPU-only or unknown classification DENIES (no release, no fact).
        The verified provider end and the verified local end are SEPARATE
        durable facts bound to the exact same admission/generation; either
        may arrive first and the permit releases ONLY when BOTH are
        confirmed. A verified provider end while the local end is still
        unknown is persisted durably but NEVER frees the slot (no release on
        the remote end alone; flock/custody/timeout are never completion
        evidence). No verifier or no dispatch authority -> DENY (production
        heavy stays disabled until the real provider proof, C7/C10). Returns
        True ONLY on an actual release; False on any deny, unknown/already-
        released job, stale generation, or a not-yet-confirmed local end
        (the provider fact is then stored for the joint check).
        """
        if not isinstance(outcome, HeavyOutcome):
            raise ValueError(f"outcome must be a HeavyOutcome, got {outcome!r}")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("authoritative evidence is required to release a permit")
        if type(generation) is not int or generation < 1:
            raise ValueError(
                "the exact admitted generation is required to complete a job, "
                f"got {generation!r}")
        with self._mutex():
            state = self._read_state()
            rec = state["permits"].get(job_id)
            if rec is None or rec["state"] not in PERMIT_STATES:
                return False
            gen = rec.get("generation")
            if type(gen) is not int or gen < 1:
                return False              # unbound record -> fail-closed deny
            if generation != gen:
                return False              # stale proof: a newer permit lives
            if self.verifier is None:
                return False              # C3b-2: no verifier -> deny, no release
            proof = ProviderProof(job_id, gen, outcome, evidence)
            try:
                verified = self.verifier.verify(proof)
            except Exception as exc:      # verifier error -> fail-closed deny
                _warn_once("complete-verify", exc)
                verified = False
            if verified is not True:
                return False              # unverified provider end: no release
            # C3-R3: the remote end is for REMOTE_DISPATCHED jobs only; a
            # CPU-only or unknown classification denies (fail-closed).
            if self._classify_dispatch(job_id, gen) is not JobExecutionClass.REMOTE_DISPATCHED:
                return False
            local = rec.get("local_end")
            if isinstance(local, dict) and local.get("generation") == gen:
                # BOTH verified ends confirmed on the exact same admission ->
                # release: fd + state atomically under the SAME mutex.
                self._release(state, job_id)
                return True
            # Verified remote end, local end still unknown: persist it as a
            # SEPARATE durable fact bound to this generation — never free on
            # the remote end alone (the local end may arrive first later, or
            # the local worker may die: the quarantine then holds).
            rec["provider_end"] = {"outcome": outcome.value, "evidence": evidence,
                                   "generation": gen, "verified_at": time.time()}
            state["seq"] += 1
            self._write_state(state)
            return False

    def complete_local(self, job_id: str, outcome: HeavyOutcome, evidence: str, *,
                       generation: int) -> bool:
        """Report the LOCAL worker end of an admitted job (C3-R3 joint contract).

        The LOCAL half of the local/remote evidence split: the local worker
        of an admitted job reports ITS OWN end through the typed
        ``LocalWorkerEnd`` evidence bound to the EXACT admitted generation
        (mandatory — same binding rules as ``complete``). Accepted ONLY from
        the CUSTODY process that holds the permit fd: a local end claimed by
        any other instance is unknown evidence -> DENY, the permit/quarantine
        holds. The end is INDEPENDENTLY VERIFIED by the trusted injected
        ``DispatchAuthority`` (literal ``True``) — the custody fd and a
        non-empty string are NOT worker completion (C3-R3).

        C3-R3 classification gate: the CPU-only FAST completion (release on
        the local end alone) exists ONLY for a job the authority explicitly
        classifies ``CPU_ONLY`` (no remote operation); an unknown/missing
        classification DENIES. A ``REMOTE_DISPATCHED`` job persists the
        verified local end as a SEPARATE durable fact bound to the exact
        admission/generation — it releases ONLY when the verified provider
        end (``complete``) is confirmed TOO (either may arrive first; a local
        end with the remote outcome still unknown keeps the permit/
        quarantine). No timeout is ever guessed. The actual worker-end
        authority wiring is the C7/G3 gate — production heavy stays disabled
        until then. Returns True when the verified local end is ACCEPTED
        (CPU-only: the permit released; remote-dispatched: the durable fact
        recorded, releasing only with the confirmed provider end); False on
        any deny, unknown/already-released job or stale generation.
        """
        if not isinstance(outcome, HeavyOutcome):
            raise ValueError(f"outcome must be a HeavyOutcome, got {outcome!r}")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("authoritative evidence is required to release a permit")
        if type(generation) is not int or generation < 1:
            raise ValueError(
                "the exact admitted generation is required to complete a job, "
                f"got {generation!r}")
        with self._mutex():
            state = self._read_state()
            rec = state["permits"].get(job_id)
            if rec is None or rec["state"] not in PERMIT_STATES:
                return False
            gen = rec.get("generation")
            if type(gen) is not int or gen < 1:
                return False              # unbound record -> fail-closed deny
            if generation != gen:
                return False              # stale evidence: a newer permit lives
            with self._fds_guard:
                owned_here = job_id in self._permits
            if not owned_here:
                # C3-R2b: the owner fd is custody — a LOCAL end claimed by a
                # non-custodian is unknown evidence: deny, nothing released.
                return False
            # Typed local-end evidence bound to the exact admission (the
            # constructor validates the binding; a bad binding raises).
            end = LocalWorkerEnd(job_id, generation, outcome, evidence)
            # C3-R3: authoritative execution classification — unknown/missing
            # classification denies (fail-closed, no fast completion).
            klass = self._classify_dispatch(job_id, generation)
            if klass is None:
                return False
            # C3-R3: INDEPENDENT verification of the local-worker end — an
            # unverified local event (rejected, erroring or unknown answer)
            # can NEVER release, custody alone is not completion.
            try:
                verified = self.dispatch.verify_local_end(end)
            except Exception as exc:
                _warn_once("complete-local-verify", exc)
                verified = False
            if verified is not True:
                return False
            if klass is JobExecutionClass.CPU_ONLY:
                # Explicit CPU-only/no-remote job with a verified local end:
                # the fast completion — release, fd + state atomically.
                self._release(state, job_id)
                return True
            # REMOTE_DISPATCHED: persist the verified local end as a SEPARATE
            # durable fact bound to this exact generation — the local end
            # alone NEVER frees the slot (the remote outcome may still be
            # unknown: the permit/quarantine holds).
            rec["local_end"] = {"outcome": outcome.value, "evidence": evidence,
                                "generation": generation, "verified_at": time.time()}
            provider = rec.get("provider_end")
            if isinstance(provider, dict) and provider.get("generation") == generation:
                # The verified provider end already confirmed -> BOTH ends are
                # confirmed on the exact same admission -> release now.
                self._release(state, job_id)
            else:
                state["seq"] += 1
                self._write_state(state)
            return True

    # ------------------------------------------------------------ cooperative cancel

    def request_cancel(self, job_id: str) -> bool:
        """Cooperative cancel: set the flag the worker polls. NO preemption,
        NO process kill — the slot stays held until the worker exits and
        reports an authoritative outcome (REQ-05-23, REQ-05-56)."""
        with self._mutex():
            state = self._read_state()
            rec = state["permits"].get(job_id)
            if rec is None or rec["state"] != "in_flight" or rec.get("cancel_requested"):
                return False
            rec["cancel_requested"] = True
            rec["updated_at"] = time.time()
            state["seq"] += 1
            self._write_state(state)
            return True

    def cancel_requested(self, job_id: str) -> bool:
        with self._mutex():
            state = self._read_state()
            rec = state["permits"].get(job_id)
            return bool(rec and rec.get("cancel_requested"))

    # --------------------------------------------------- foreground/manual signals

    def signal_foreground(self, op_id: str, phase: str) -> None:
        """Register the actual per-operation foreground/manual signal
        (``queued`` or ``active``). The router alone does not coordinate
        Fish/LLM, so the operation itself must signal (REQ-05-23). Raises
        ``CoordinatorError`` on a lock/state failure — a lost signal must be
        noticed, and heavy admission fails closed anyway while state is bad.
        """
        self._check_op_id(op_id)
        if phase not in FOREGROUND_PHASES:
            raise ValueError(f"phase must be one of {FOREGROUND_PHASES}, got {phase!r}")
        with self._mutex():
            state = self._read_state()
            state["foreground"][op_id] = {"phase": phase, "updated_at": time.time()}
            state["seq"] += 1
            self._write_state(state)

    def clear_foreground(self, op_id: str) -> None:
        """The foreground/manual operation ended; heavy admission may proceed."""
        self._check_op_id(op_id)
        with self._mutex():
            state = self._read_state()
            if op_id in state["foreground"]:
                del state["foreground"][op_id]
                state["seq"] += 1
                self._write_state(state)

    # ------------------------------------------------------- text latest-only marker

    def set_text_marker(self, payload: Any) -> None:
        """Overwrite the ONE latest-only text marker (REQ-05-22, AC-05-22a).

        There is no job queue: a repeated prepare replaces the marker, the
        marker object never grows. ``payload`` must be JSON-serialisable.
        """
        try:
            json.dumps(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"text marker payload is not JSON-serialisable: {exc}") from exc
        with self._mutex():
            state = self._read_state()
            state["text_marker"] = {"payload": payload, "updated_at": time.time()}
            state["seq"] += 1
            self._write_state(state)

    def take_text_marker(self) -> Optional[Any]:
        """Atomically take the latest marker (None when absent). Latest-only:
        taking clears the single slot; nothing is ever enqueued."""
        with self._mutex():
            state = self._read_state()
            marker = state["text_marker"]
            if marker is None:
                return None
            state["text_marker"] = None
            state["seq"] += 1
            self._write_state(state)
            return marker["payload"]

    # ------------------------------------------------------------------ observability

    def snapshot(self) -> Dict[str, Any]:
        """A deep copy of the durable state (fail-closed: raises on corrupt
        state, never silently accepts — the C2 admission.py pattern)."""
        with self._mutex():
            state = self._read_state()
            return json.loads(json.dumps(state))

    # ------------------------------------------------------------------- internals

    @staticmethod
    def _check_op_id(op_id: str) -> None:
        if (not isinstance(op_id, str) or not op_id
                or len(op_id) > _MAX_OP_ID or any(ord(c) < 32 for c in op_id)):
            raise ValueError(f"invalid foreground op_id: {op_id!r}")

    def _deny(self, reason: str, operation: str, job_id: str, kind: str) -> AdmissionDecision:
        return AdmissionDecision(False, reason, job_id or "", kind if isinstance(kind, str) else "")

    def _classify_dispatch(self, job_id: str,
                           generation: int) -> Optional[JobExecutionClass]:
        """The authoritative execution classification (C3-R3).

        ONLY a literal ``JobExecutionClass.CPU_ONLY`` /
        ``JobExecutionClass.REMOTE_DISPATCHED`` from the typed dispatch
        authority is a classification. A missing/untyped authority, an
        unknown return value or an erroring authority is UNKNOWN -> None,
        and BOTH completion paths deny fail-closed (nothing is guessed).
        """
        if self.dispatch is None:
            return None
        try:
            klass = self.dispatch.classify(job_id, generation)
        except Exception as exc:
            _warn_once("dispatch-classify", exc)
            return None
        if klass is JobExecutionClass.CPU_ONLY or klass is JobExecutionClass.REMOTE_DISPATCHED:
            return klass
        return None                       # unknown classification -> deny

    def _release(self, state: Dict[str, Any], job_id: str) -> None:
        """Release an admitted permit: the durable record goes, the owned
        custody fd closes and the permit file unlinks — atomically under the
        SAME mutex (callers hold it)."""
        del state["permits"][job_id]
        state["seq"] += 1
        self._write_state(state)
        self._close_permit(job_id, None)
        try:
            os.remove(self._permit_path(job_id))
        except OSError:
            pass  # already gone / unlinked by a cross-process release

    def verify_scope_recovery(self) -> bool:
        """Explicit VERIFIED RECOVERY after a scope invalidation (C3-R3).

        A runtime authoritative continuity loss (registered root changed,
        canonical namespace replaced/recreated, bootstrap-anchor identity or
        dev/ino mismatch, host identity missing/erroring) EXPLICITLY
        invalidates the coordinator scope: every operation then denies/raises
        fail-closed until this recovery succeeds. It re-runs the full
        authoritative continuity verification and returns True ONLY when
        everything verifies — new use is allowed only after verified
        recovery. A still-uncertain authority keeps the scope invalidated
        (False); the durable state itself stays enforced per operation
        (a lost state.json is still LOST, never re-initialized here).
        """
        if self.state_dir is None:
            return False
        try:
            self._verify_scope_continuity()
        except CoordinatorError:
            return False                  # still uncertain -> stays invalid
        with self._fds_guard:
            self._scope_lost = False
        return True

    def _verify_scope_continuity(self) -> None:
        """Continuous verified scope boundary (C3-R3, completing R2a).

        The anchor/canonical-namespace incarnation was checked ONLY at
        registration; every runtime operation on a cached scope now
        RE-VALIDATES the stable authoritative namespace identity:
        ``registered_root()`` still canonical and a directory, the scope is
        still THE ONE canonical machine namespace under it, the host identity
        is still present, and the bootstrap anchor still binds this identity
        to this exact namespace incarnation (dev/ino). Any loss is EXPLICIT
        invalidation (``_invalidate_scope``: sticky flag + fail-closed
        ``CoordinatorError``); uncertainty fails closed. Local host-
        configuration I/O only — never a provider/remote lookup (the voice
        path stays non-blocking).
        """
        try:
            root = self.scope.authority.registered_root()
            identity = self.scope.authority.host_identity()
        except Exception as exc:
            self._invalidate_scope(
                f"authoritative host configuration unavailable: {exc}")
        canonical_root = _canonical_no_symlink(root) if isinstance(root, str) else None
        if canonical_root is None or not os.path.isdir(canonical_root):
            self._invalidate_scope("registered root missing or not canonical")
        if os.path.join(canonical_root, NAMESPACE_DIR_NAME) != self.state_dir:
            self._invalidate_scope(
                "scope no longer matches the registered machine namespace")
        if not isinstance(identity, str) or not identity:
            self._invalidate_scope("authoritative host identity missing or empty")
        try:
            anchor = _read_anchor(os.path.join(canonical_root, ANCHOR_FILE_NAME))
            _validate_anchor(anchor, identity, self.state_dir)
        except CoordinatorError as exc:
            self._invalidate_scope(f"bootstrap anchor continuity violated: {exc}")

    def _invalidate_scope(self, message: str) -> None:
        """Explicitly invalidate the coordinator scope on authoritative
        continuity loss (C3-R3): sticky until ``verify_scope_recovery``;
        every subsequent operation fails closed."""
        with self._fds_guard:
            self._scope_lost = True
        raise CoordinatorError(
            REASON_STATE_ERROR,
            f"coordinator scope continuity lost; scope INVALIDATED until "
            f"verified recovery: {message}")

    def _permit_path(self, job_id: str) -> str:
        return os.path.join(self.state_dir, f"{PERMIT_PREFIX}{job_id}.lock")

    @contextlib.contextmanager
    def _mutex(self, *, voice_skip: bool = False) -> Iterator[None]:
        """The state mutex. Default: a bounded non-blocking flock retry loop —
        the mutex is held only for short file I/O, so the admission decision is
        atomic across processes (flock conflicts between fds of the same
        process too).

        ``voice_skip=True`` (C3c-1): ONE non-blocking attempt — a contended
        mutex raises ``CoordinatorError(busy)`` IMMEDIATELY, so the voice
        caller converts it into an instant skip; the voice path never waits,
        not even for the bounded retry.
        """
        if self.state_dir is None:   # C3a-2: no registered scope -> fail-closed
            raise CoordinatorError(REASON_DISABLED, "no registered coordinator scope")
        try:
            handle = self._open_mutex_file()
        except OSError as exc:
            raise CoordinatorError(REASON_LOCK_ERROR, f"mutex file failed: {exc}") from exc
        if voice_skip:
            if not _mutex_try_once(handle):
                handle.close()
                raise CoordinatorError(
                    REASON_BUSY, "voice skip: namespace mutex contended (no wait)")
        deadline = time.monotonic() + MUTEX_TIMEOUT_SECONDS
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    handle.close()
                    raise CoordinatorError(
                        REASON_LOCK_ERROR, f"state mutex busy for {MUTEX_TIMEOUT_SECONDS}s")
                time.sleep(MUTEX_PAUSE_SECONDS + random.random() * MUTEX_JITTER_SECONDS)
            except OSError as exc:
                handle.close()
                raise CoordinatorError(REASON_LOCK_ERROR, f"mutex flock failed: {exc}") from exc
        try:
            yield
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            handle.close()

    def _open_mutex_file(self):
        # C3a-2: NO implicit mkdir at runtime — the namespace directory is
        # created only by registered_scope inside a registered root.
        # C3-R2a: safe regular-file descriptor (O_NOFOLLOW refuses a symlink,
        # S_ISREG refuses a non-regular file, fchmod — never a path chmod).
        return _open_safe_lock(os.path.join(self.state_dir, MUTEX_FILE))

    def _read_state(self) -> Dict[str, Any]:
        # C3-R3 continuous verified scope boundary: an invalidated scope stays
        # invalid fail-closed, and every runtime read RE-VALIDATES the
        # authoritative namespace identity (not only at registration).
        with self._fds_guard:
            if self._scope_lost:
                raise CoordinatorError(
                    REASON_STATE_ERROR,
                    "coordinator scope is INVALIDATED: authoritative continuity "
                    "lost; verified recovery is required before new use")
        self._verify_scope_continuity()
        path = os.path.join(self.state_dir, STATE_FILE)
        # C3a-3 + C3-R2a: safe state read — a symlinked/non-regular state file
        # is refused (O_NOFOLLOW, no follow-through), a missing state file is
        # LOST durable state, NOT a fresh namespace: never silently
        # default-empty while a permit could be live.
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR, "durable state lost: state.json missing") from exc
        except OSError as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR, f"state unreadable: {exc}") from exc
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise CoordinatorError(
                    REASON_STATE_ERROR, "state.json is not a regular file")
            with os.fdopen(fd, encoding="utf-8") as fh:   # fd owned by fh here
                raw_bytes = fh.read()
        except OSError as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR, f"state unreadable: {exc}") from exc
        try:
            raw = json.loads(raw_bytes)
        except ValueError as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR, f"state unreadable: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("version") != STATE_VERSION:
            raise CoordinatorError(REASON_STATE_ERROR, "bad state shape/version")
        # C3-R2a identity continuity: the durable state must carry the SAME
        # authoritative host identity as the injected scope authority — a
        # state written under another identity (or an unconfirmable identity)
        # is fail-closed, never silently accepted.
        ident = raw.get("host_identity")
        if not isinstance(ident, str) or not ident:
            raise CoordinatorError(
                REASON_STATE_ERROR, "bad/missing host_identity in durable state")
        try:
            expected = self.scope.authority.host_identity()
        except Exception as exc:
            raise CoordinatorError(
                REASON_STATE_ERROR,
                f"cannot confirm authoritative host identity: {exc}") from exc
        if ident != expected:
            raise CoordinatorError(
                REASON_STATE_ERROR,
                "durable state belongs to another host identity; "
                "identity continuity violated (fail-closed)")
        permits = raw.get("permits")
        foreground = raw.get("foreground")
        marker = raw.get("text_marker")
        seq = raw.get("seq")
        epoch = raw.get("epoch")
        readiness = raw.get("readiness")
        generations = raw.get("generations")
        if not isinstance(permits, dict) or not isinstance(foreground, dict):
            raise CoordinatorError(REASON_STATE_ERROR, "permits/foreground must be objects")
        # C3b-2: per-job generations bind completion proofs to one admission.
        if not isinstance(generations, dict):
            raise CoordinatorError(REASON_STATE_ERROR, "generations must be an object")
        for gen_job, gen in generations.items():
            if type(gen) is not int or gen < 1:
                raise CoordinatorError(
                    REASON_STATE_ERROR, f"bad generation for {gen_job!r}")
        # C3b-1: the authority epoch and the readiness observation must be
        # present and well-formed — a state without them is not trustworthy.
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise CoordinatorError(REASON_STATE_ERROR, "epoch must be a non-negative int")
        if readiness is not None:
            if (not isinstance(readiness, dict)
                    or readiness.get("state") not in ("ready", "unavailable")
                    or not isinstance(readiness.get("epoch"), int)
                    or isinstance(readiness.get("epoch"), bool)):
                raise CoordinatorError(REASON_STATE_ERROR, "bad readiness record")
        if marker is not None and not isinstance(marker, dict):
            raise CoordinatorError(REASON_STATE_ERROR, "text_marker must be an object or null")
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise CoordinatorError(REASON_STATE_ERROR, "seq must be an int")
        for job_id, rec in permits.items():
            if not isinstance(rec, dict) or rec.get("state") not in PERMIT_STATES:
                raise CoordinatorError(REASON_STATE_ERROR, f"bad permit record {job_id!r}")
            if rec.get("kind") not in KINDS:
                raise CoordinatorError(REASON_STATE_ERROR, f"bad permit kind {job_id!r}")
            if type(rec.get("generation")) is not int or rec.get("generation") < 1:
                raise CoordinatorError(REASON_STATE_ERROR, f"bad generation {job_id!r}")
            # C3-R3: the joint end-evidence facts (verified local / provider
            # end) are well-formed when present — a malformed fact is LOST
            # durable evidence, never silently accepted.
            for fact_name in ("local_end", "provider_end"):
                fact = rec.get(fact_name)
                if fact is None:
                    continue
                if (not isinstance(fact, dict)
                        or type(fact.get("generation")) is not int
                        or fact.get("generation") < 1
                        or fact.get("outcome") not in ("completed", "failed")
                        or not isinstance(fact.get("evidence"), str)
                        or not fact.get("evidence").strip()):
                    raise CoordinatorError(
                        REASON_STATE_ERROR, f"bad {fact_name} fact for {job_id!r}")
        for op_id, fg in foreground.items():
            if not isinstance(fg, dict) or fg.get("phase") not in FOREGROUND_PHASES:
                raise CoordinatorError(REASON_STATE_ERROR, f"bad foreground signal {op_id!r}")
        # host_identity is carried through EVERY read-modify-write (C3-R2a:
        # identity continuity — a runtime write must never drop it).
        return {"version": STATE_VERSION, "host_identity": ident,
                "permits": permits, "foreground": foreground,
                "text_marker": marker, "seq": seq, "epoch": epoch, "readiness": readiness,
                "generations": generations}

    def _write_state(self, state: Dict[str, Any]) -> None:
        """Atomic durable write under the mutex (C3a-2: no implicit mkdir —
        the directory exists from registration; C3a-3: incl. parent-dir fsync).
        """
        _atomic_write_state(self.state_dir, state)

    def _lock_permit(self, job_id: str):
        """Open the job's permit file and lock it exclusively (None on failure).

        Non-blocking: a fresh job_id has no holder, so BlockingIOError means a
        filesystem-level problem -> the caller denies (fail-closed).
        C3-R2a: safe regular-file descriptor — O_NOFOLLOW refuses a symlinked
        permit path, S_ISREG refuses a non-regular file, the permission comes
        from the O_CREAT mode + fchmod on the descriptor (no path chmod).
        """
        path = self._permit_path(job_id)
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return None
            os.fchmod(fd, 0o600)
            handle = os.fdopen(fd, "a", encoding="utf-8")
        except OSError:
            return None
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return None
        return handle

    def _holder_alive(self, job_id: str) -> bool:
        """Liveness probe of a permit holder — NOT a completion proof.

        flock held (BlockingIOError) -> alive. flock free -> the holder died
        (or never locked): unknown remote end, the caller quarantines. Probe
        errors are treated conservatively as alive (never invent a release);
        C3-R2a: a symlinked/non-regular permit file is a probe error ->
        alive (conservative), a MISSING permit file stays "gone".
        """
        path = self._permit_path(job_id)
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        except FileNotFoundError:
            return False  # no permit file at all -> nobody can hold it -> gone
        except OSError:
            return True   # probe error (incl. symlink refusal) -> conservative: alive
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return True   # non-regular -> cannot prove gone -> conservative: alive
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True   # someone holds it -> alive
            except OSError:
                return True   # probe error -> conservative: alive
            return False      # we got the lock -> the holder is gone
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)

    def _close_permit(self, job_id: str, handle) -> None:
        if handle is None:
            with self._fds_guard:
                handle = self._permits.pop(job_id, None)
            if handle is None:
                return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except (OSError, ValueError):
            pass
        try:
            handle.close()
        except OSError:
            pass
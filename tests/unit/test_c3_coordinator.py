"""SPEC-WEFTCTX-05 C3: shared heavy coordinator — machine-wide fail-closed cap=1.

OFFLINE synthetic coverage (ADR-C-03 + ADR-C-09; REQ-05-22/23/56; NO heavy
inference): the cap=1 semaphore across processes AND profiles/databases,
lock/state errors denying heavy (fail-closed, never fail-open), crash/unknown
remote end quarantining the permit (flock free is NOT a release), recovery
ONLY after authoritative completion, queued+active foreground blocking
admission (AC-05-23b), the latest-only text marker (AC-05-22a), voice
busy->skip with 0 pending (AC-05-22b), isolated cooperative cancellation with
no global kill (AC-05-56b offline proxy), and the registered machine-wide
namespace.

LIVE-GATED (NOT run here, agreed window only): AC-05-23a/c (cap=1 multiprocess
LIVE + foreground no-regression), AC-05-56a (semaphore=1 live, slot after the
actual worker end). Offline runs below never substitute those results.

C3a (FIX-1 regressions, Astra No12): strict typed cap {0,1} fail-closed
(C3a-1); the machine-wide gate is a typed injected registered scope
independent of per-profile env/DB, no implicit mkdir outside registered
roots (C3a-2); registered first-init vs LOST durable state, deny/quarantine
instead of silent default-empty (C3a-3). Scope authority in these tests is
an injected MOCK (MockRootAuthority) — a pure strict primitive, NOT a claim
of real host/provider proof.

C3b-1 (FIX-1 Regression 3): authoritative readiness gate — "no foreground
signal" is NOT "host idle/ready"; without a trusted coordination authority
heavy DENIES, only an explicit READY signal admits, lost/unknown signals
fail closed (MockReadinessAuthority is the injected mock; host C10 wiring
comes later).

C3b-2 (FIX-1 Regression 4): provider completion is VERIFIED — a nonempty
evidence string is not authoritative; a foreign instance cannot release a
live permit, release only on actual worker completion or a proven-gone
holder with a verifier-accepted remote end, and a stale generation proof
never removes a newer permit (MockCompletionVerifier is the injected fake;
production heavy stays disabled until the real provider proof, C7/C10).

C3c-1 (FIX-1 Regression 6): the voice path NEVER waits — not even on mutex
contention (the reproduced regression: voice admit blocked ~2s in the bounded
mutex retry loop). Voice admission is ONE non-blocking attempt: a contended
mutex is an instant typed skip (busy), 0 pending; the text path stays bounded.
The text marker remains ONE latest-only bounded record; no raw prompt stored.

C3c-2: races / atomicity / lost-signal fail-closed across the whole C3 chain
— concurrent voice+text admission respects cap=1, mutex contention never
blocks voice, duplicate/stale admits never grant a second permit, queued+
active foreground atomicity, lost signals deny fail-closed (C3a+C3b
invariants hold on BOTH the voice and text paths).

C3-R2a: durable coordinator contract — the scope is unforgeable/immutable,
ONE exact canonical machine namespace per authority (machine-wide singleton),
explicit durable bootstrap vs lost/replaced namespace (anchor outside the
namespace, never automatic re-init), host identity continuity fail-closed,
and safe regular-file I/O (symlinked lock/temp/state/permit never followed
or chmod'ed through). Offline synthetic only; the actual authoritative host
configuration is the C10 wiring (safe disabled seam, no end-to-end claim).

C3-R2b: completion/admission/job-generation binding — completion is bound to
the EXACT MANDATORY admitted generation (the admission decision carries it);
LOCAL worker ended (typed LocalWorkerEnd, custody-only complete_local, the
explicit CPU-only path) and REMOTE provider ended (verifier-accepted
ProviderProof, release ONLY with the holder proven gone) evidence are
SEPARATE; the owner fd is custody, NOT worker completion — a verified remote
proof alone while the local lifecycle is active never releases, and unknown/
foreign/stale evidence denies with the permit/quarantine holding; no timeout
is ever guessed. The VOICE admit path uses the authority's NONBLOCKING
readiness_snapshot — never a blocking provider lookup, no new wait. The
actual readiness/provider/worker authority wiring is tested separately at
C7/C10 and G3; real speculative heavy stays disabled (fakes injected here).

C3-R3: joint local/remote end evidence + continuous verified scope boundary —
the CPU-only fast completion exists ONLY for jobs the trusted injected
DispatchAuthority (MockDispatchAuthority = the mock) explicitly classifies
CPU_ONLY with an independently verified local end; a REMOTE_DISPATCHED job
persists the verified local end and the verified provider end as SEPARATE
durable facts bound to the exact same admission/generation (either may arrive
first) and releases ONLY when BOTH are confirmed — each single end keeps the
cap/quarantine, custody-only or unverified local events can never release,
and an unknown CPU-vs-remote classification denies. The runtime scope
re-validates the authoritative namespace identity (registered root, canonical
machine namespace, anchor incarnation dev/ino, host identity) on every state
operation and explicitly invalidates on continuity loss — new use requires
the verified recovery. Offline synthetic only; real C7/C10/G3 stay disabled.
"""
import os
import pathlib
import signal
import stat
import subprocess
import sys
import threading
import time

import pytest

from weftctx import coordinator as CM
from weftctx.coordinator import (
    HeavyCoordinator, HeavyOutcome, CoordinatorError, coordinator_home,
    ScopeAuthority, CoordinatorScope, registered_scope,
    HostReadiness, ReadinessAuthority, ProviderProof, CompletionVerifier,
    LocalWorkerEnd, JobExecutionClass, DispatchAuthority,
    REASON_BAD_REQUEST, REASON_BUSY, REASON_DISABLED, REASON_FOREGROUND,
    REASON_LOCK_ERROR, REASON_OK, REASON_QUARANTINED, REASON_STATE_ERROR,
    REASON_UNAVAILABLE,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVIDENCE = "provider-task=synthetic;status=finished"


class MockRootAuthority(ScopeAuthority):
    """Test-injected MOCK of the host's registered-root trust (C3a-2).

    Accepts canonical paths inside the given registered root and exposes the
    C3-R2a typed host configuration: ``registered_root()`` (the root itself)
    and ``host_identity()`` (``self.identity``, default ``mock-host`` — a
    distinct identity string per instance where a test needs it). This is the
    injected mock authority the card allows for a pure strict primitive —
    it is NOT a claim of real provider/host proof; the actual authoritative
    host configuration is the C10 wiring.
    """

    def __init__(self, root, identity="mock-host"):
        self.root = os.path.realpath(root)
        self.identity = identity

    def verify(self, path):
        return path == self.root or path.startswith(self.root + os.sep)

    def registered_root(self):
        return self.root

    def host_identity(self):
        return self.identity


class MockReadinessAuthority(ReadinessAuthority):
    """Test-injected MOCK of the host's authoritative readiness (C3b-1).

    Returns the current ``signal`` (default READY); an Exception instance is
    raised, so tests can simulate a LOST/unknown signal. NOT a claim of real
    host readiness — the C10 wiring comes later.
    """

    def __init__(self):
        self.signal = HostReadiness.READY

    def readiness(self):
        if isinstance(self.signal, BaseException):
            raise self.signal
        return self.signal

    def readiness_snapshot(self):
        # C3-R2b: NONBLOCKING snapshot for the voice admit path — same
        # current signal, answered instantly (never a blocking lookup).
        if isinstance(self.signal, BaseException):
            raise self.signal
        return self.signal


class MockCompletionVerifier(CompletionVerifier):
    """Test-injected MOCK verifier of provider-task proofs (C3b-2).

    Returns ``ok`` (or raises ``error`` to simulate a broken verifier).
    Asserts the proof is the typed ProviderProof. NOT a claim of real
    provider proof — production heavy stays disabled until C7/C10 wiring.
    """

    def __init__(self, ok=True):
        self.ok = ok
        self.error = None

    def verify(self, proof):
        assert isinstance(proof, ProviderProof)
        if self.error is not None:
            raise self.error
        return self.ok


class MockDispatchAuthority(DispatchAuthority):
    """Test-injected MOCK of the trusted admission/dispatch authority (C3-R3).

    ``classify`` returns the current ``klass`` (default CPU_ONLY — the
    explicit CPU-only/no-remote classification; an Exception instance in
    ``error`` is raised, an unknown value like ``"cpu-only"`` is NOT a
    classification), ``verify_local_end`` returns ``local_ok`` (an unverified
    local event). NOT a claim of real dispatch/worker authority — the actual
    wiring is the C7/C10/G3 gate.
    """

    def __init__(self, klass=JobExecutionClass.CPU_ONLY, local_ok=True):
        self.klass = klass
        self.local_ok = local_ok
        self.error = None

    def classify(self, job_id, generation):
        if self.error is not None:
            raise self.error
        return self.klass

    def verify_local_end(self, end):
        assert isinstance(end, LocalWorkerEnd)
        if self.error is not None:
            raise self.error
        return self.local_ok


def _scope(tmp_path):
    """One explicit registered scope: the ONE canonical machine namespace
    <tmp_path>/heavy-coordinator (C3-R2a singleton — test dirs are explicit)."""
    return registered_scope(str(tmp_path / "heavy-coordinator"),
                            MockRootAuthority(str(tmp_path)))


def _anchor_path(tmp_path):
    return str(tmp_path / "heavy-coordinator.anchor")


@pytest.fixture()
def scope(tmp_path):
    return _scope(tmp_path)


@pytest.fixture()
def coord(scope):
    return HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                            verifier=MockCompletionVerifier(),
                            dispatch=MockDispatchAuthority())


# --------------------------------------------------------------- child scripts

CHILD_SCOPE_BOOT = """
import os, sys
from weftctx.coordinator import (HeavyCoordinator, HeavyOutcome, HostReadiness,
                                 ReadinessAuthority, CompletionVerifier,
                                 DispatchAuthority, JobExecutionClass,
                                 registered_scope, ScopeAuthority)
class _Roots(ScopeAuthority):
    def __init__(self, root): self.root = os.path.realpath(root)
    def verify(self, path):
        return path == self.root or path.startswith(self.root + os.sep)
    def registered_root(self): return self.root
    def host_identity(self): return "mock-host"   # same identity as the parent
                                                 # MockRootAuthority (identity
                                                 # continuity across processes)
class _Ready(ReadinessAuthority):
    def readiness(self): return HostReadiness.READY
    def readiness_snapshot(self): return HostReadiness.READY   # C3-R2b nonblocking
class _Verifier(CompletionVerifier):
    def verify(self, proof): return True
class _Dispatch(DispatchAuthority):
    # C3-R3 mock: these test children ARE CPU-only local workers — the
    # explicit CPU_ONLY classification and the verified own end. NOT a claim
    # of real dispatch/worker authority (the C7/C10/G3 wiring).
    def classify(self, job_id, generation): return JobExecutionClass.CPU_ONLY
    def verify_local_end(self, end): return True
state_dir = sys.argv[1]
coord = HeavyCoordinator(registered_scope(state_dir, _Roots(os.path.dirname(state_dir))),
                         readiness=_Ready(), verifier=_Verifier(), dispatch=_Dispatch())
"""

CHILD_RACE = CHILD_SCOPE_BOOT + """
kind, profile, db = sys.argv[2:5]
d = coord.admit(kind, profile_id=profile, db_path=db)
print(("ALLOWED" if d.allowed else "DENIED:" + d.reason), d.job_id, flush=True)
if d.allowed:
    line = sys.stdin.readline().strip()
    if line == "go":
        # C3-R2b: the child IS the worker/custodian — its own end is the
        # typed LOCAL worker end, bound to the exact admitted generation.
        ok = coord.complete_local(d.job_id, HeavyOutcome.COMPLETED,
                                  sys.argv[5], generation=d.generation)
        print("COMPLETED" if ok else "COMPLETE-FAILED", flush=True)
"""

CHILD_ONCE = CHILD_SCOPE_BOOT + """
kind, profile, db = sys.argv[2:5]
d = coord.admit(kind, profile_id=profile, db_path=db)
if d.allowed:
    ok = coord.complete_local(d.job_id, HeavyOutcome.COMPLETED,
                              sys.argv[5], generation=d.generation)
    print("ALLOWED-COMPLETED" if ok else "COMPLETE-FAILED", flush=True)
else:
    print("DENIED:" + d.reason, flush=True)
"""

CHILD_CRASH = "import time\n" + CHILD_SCOPE_BOOT + """
d = coord.admit("text", profile_id="prof-crash", db_path="/stand/crash.db")
assert d.allowed, d.reason
print(d.job_id, flush=True)
time.sleep(60)
"""


def _spawn(script, state_dir, kind, profile, db, evidence=EVIDENCE):
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "PYTHONPATH"}}
    return subprocess.Popen(
        [sys.executable, "-c", script, state_dir, kind, profile, db, evidence],
        cwd=ROOT, env=env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


# --------------------------------------------- (1) cap=1 in-process (8 threads)


def test_eight_threads_share_one_slot(coord):
    results = []
    barrier = threading.Barrier(8)

    def worker(index):
        barrier.wait()
        results.append(coord.admit("text", profile_id=f"prof-{index}",
                                   db_path=f"/stand/db-{index}.db"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    allowed = [row for row in results if row.allowed]
    assert len(results) == 8
    assert len(allowed) == 1                      # the cap holds in-process too
    assert all(row.reason == REASON_BUSY for row in results if not row.allowed)


# ------------------------------- (2) cap=1 across processes, profiles AND databases


def test_cap_one_across_processes_profiles_and_databases(tmp_path):
    state_dir = str(tmp_path / "heavy-coordinator")
    children = [
        _spawn(CHILD_RACE, state_dir, "text", "prof-a", str(tmp_path / "db-a" / "plugin.db")),
        _spawn(CHILD_RACE, state_dir, "text", "prof-b", str(tmp_path / "db-b" / "plugin.db")),
        _spawn(CHILD_RACE, state_dir, "text", "prof-c", str(tmp_path / "db-c" / "plugin.db")),
    ]
    try:
        first_lines = []
        for child in children:
            line = child.stdout.readline().strip()   # type: ignore[union-attr]
            assert line, child.stderr.read()
            first_lines.append(line)
        allowed = [line for line in first_lines if line.startswith("ALLOWED")]
        denied = [line for line in first_lines if line.startswith("DENIED:")]
        assert len(allowed) == 1                    # machine-wide cap=1 across the three
        assert len(denied) == 2
        assert all("busy" in line for line in denied)

        # The holder keeps the slot until it reports an authoritative completion.
        holder = children[first_lines.index(allowed[0])]
        assert holder.stdin is not None
        holder.stdin.write("go\n")
        holder.stdin.flush()
        stdout, stderr = holder.communicate(timeout=60)   # communicate closes stdin
        assert holder.returncode == 0, stderr
        assert "COMPLETED" in stdout

        # After the authoritative completion the namespace is free again — for
        # ANY process/profile/database (a fourth one is admitted now).
        fourth = _spawn(CHILD_ONCE, state_dir, "voice", "prof-d",
                        str(tmp_path / "db-d" / "plugin.db"))
        stdout, stderr = fourth.communicate(timeout=60)
        assert fourth.returncode == 0, stderr
        assert "ALLOWED-COMPLETED" in stdout

        # The completed job left no permit record behind.
        after = HeavyCoordinator(
            registered_scope(state_dir, MockRootAuthority(str(tmp_path)))).snapshot()
        assert after["permits"] == {}
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)


# -------------------------------------------------- (3) machine-wide namespace


def test_namespace_is_one_registered_machine_wide_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("WEFTCTX_HOME", str(tmp_path / "home"))
    assert coordinator_home() == os.path.join(str(tmp_path / "home"), "heavy-coordinator")
    monkeypatch.delenv("WEFTCTX_HOME")
    assert coordinator_home() == os.path.join(os.path.expanduser("~/.weftctx"),
                                              "heavy-coordinator")


def test_cross_profiles_databases_share_one_namespace_in_process(coord):
    first = coord.admit("text", profile_id="prof-1", db_path="/stand/db1/plugin.db")
    assert first.allowed and first.reason == REASON_OK
    # A second coordinator instance, another profile AND another database:
    # same machine-wide namespace -> the cap is shared (not a per-db folder).
    second = HeavyCoordinator(coord.scope, readiness=MockReadinessAuthority())
    denied = second.admit("text", profile_id="prof-2", db_path="/stand/db2/plugin.db")
    assert not denied.allowed and denied.reason == REASON_BUSY
    assert coord.complete_local(first.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=first.generation)
    assert second.admit("text", profile_id="prof-2",
                        db_path="/stand/db2/plugin.db").allowed


# ------- C3a-2 (FIX-1 Regression 2): the gate is ONE canonical registered scope,
# ------- independent of per-profile env (WEFTCTX_HOME/HOME) and of the database.


def test_two_profiles_different_env_share_one_registered_scope(monkeypatch, tmp_path):
    # The reproduced regression: different per-profile WEFTCTX_HOME used to
    # mean different coordinator folders -> BOTH profiles allowed. Now the
    # gate is the injected typed scope: env is irrelevant, state is shared.
    scope = _scope(tmp_path)
    monkeypatch.setenv("WEFTCTX_HOME", str(tmp_path / "home-a"))
    monkeypatch.setenv("HOME", str(tmp_path / "home-a"))
    first = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                             verifier=MockCompletionVerifier(),
                             dispatch=MockDispatchAuthority())
    monkeypatch.setenv("WEFTCTX_HOME", str(tmp_path / "home-b"))
    monkeypatch.setenv("HOME", str(tmp_path / "home-b"))
    second = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    # Same canonical namespace regardless of the per-profile env:
    assert first.state_dir == second.state_dir == scope.state_dir
    d1 = first.admit("text", profile_id="prof-a", db_path=str(tmp_path / "db-a" / "p.db"))
    assert d1.allowed and d1.reason == REASON_OK
    d2 = second.admit("text", profile_id="prof-b", db_path=str(tmp_path / "db-b" / "p.db"))
    assert not d2.allowed and d2.reason == REASON_BUSY   # machine-wide cap=1 shared
    assert first.complete_local(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=d1.generation)
    assert second.admit("text", profile_id="prof-b",
                        db_path=str(tmp_path / "db-b" / "p.db")).allowed


def test_missing_or_self_attested_scope_disables_heavy(tmp_path):
    # None / plain path string / bool are NOT authorities -> DISABLED, and
    # NOTHING is created outside registered roots (no implicit mkdir).
    for bad in (None, str(tmp_path / "ns"), True, False, 1, object()):
        coordinator = HeavyCoordinator(bad)
        assert coordinator.state_dir is None
        decision = coordinator.admit("text", profile_id="prof-1")
        assert not decision.allowed and decision.reason == REASON_DISABLED
        with pytest.raises(CoordinatorError) as excinfo:
            coordinator.signal_foreground("op-1", "active")
        assert excinfo.value.reason == REASON_DISABLED
    assert not os.path.exists(tmp_path / "ns")            # no implicit mkdir


def test_scope_registration_requires_verified_registered_root(tmp_path):
    # An authority that does NOT cover the path (mismatched scope) -> deny,
    # and the namespace directory is NOT created (fail-closed, no mkdir).
    outside = MockRootAuthority(str(tmp_path / "other-root"))
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(str(tmp_path / "ns"), outside)
    assert excinfo.value.reason == REASON_DISABLED
    assert not os.path.exists(tmp_path / "ns")
    # No authority at all -> deny.
    with pytest.raises(CoordinatorError):
        registered_scope(str(tmp_path / "ns"), None)


def test_scope_authority_must_be_typed_not_duck_typed(tmp_path):
    # A duck-typed look-alike is NOT a ScopeAuthority: the typed injection
    # is enforced (C3a-2: typed injected trust, not a self-attested value).
    class DuckAuthority:
        def verify(self, path):
            return True

    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(str(tmp_path / "ns"), DuckAuthority())
    assert excinfo.value.reason == REASON_DISABLED
    assert not os.path.exists(tmp_path / "ns")


def test_scope_path_must_be_canonical_no_symlinks(tmp_path):
    auth = MockRootAuthority(str(tmp_path))
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    # Symlinked component -> not canonical -> deny, nothing created.
    with pytest.raises(CoordinatorError):
        registered_scope(str(link), auth)
    with pytest.raises(CoordinatorError):
        registered_scope(str(link / "ns"), auth)
    assert not (real / "ns").exists()
    # C3-R2a: even a canonical path registers ONLY as THE ONE canonical
    # machine namespace <registered_root>/heavy-coordinator — a namespace
    # anywhere else under the same authority is an alternative namespace
    # and is refused (machine-wide singleton).
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(str(real / "ns"), auth)
    assert excinfo.value.reason == REASON_DISABLED
    assert not (real / "ns").exists()
    scope = registered_scope(str(tmp_path / "heavy-coordinator"), auth)
    assert isinstance(scope, CoordinatorScope)
    assert scope.state_dir == str(tmp_path / "heavy-coordinator")


# ------------------------------------------------- (4) lock errors fail closed


def test_lock_errors_deny_heavy_and_never_fail_open(coord, monkeypatch):
    def broken_flock(*args, **kwargs):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(CM.fcntl, "flock", broken_flock)
    decision = coord.admit("text", profile_id="prof-1")
    assert not decision.allowed and decision.reason == REASON_LOCK_ERROR
    with pytest.raises(CoordinatorError):
        coord.signal_foreground("op-1", "active")


def test_mutex_timeout_denies_heavy(coord, monkeypatch):
    monkeypatch.setattr(CM, "MUTEX_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(CM, "MUTEX_PAUSE_SECONDS", 0.005)
    # Hold the namespace mutex from this process: every admit must time out.
    os.makedirs(coord.state_dir, mode=0o700, exist_ok=True)
    handle = open(os.path.join(coord.state_dir, "state.lock"), "a", encoding="utf-8")
    CM.fcntl.flock(handle.fileno(), CM.fcntl.LOCK_EX)
    try:
        started = time.monotonic()
        decision = coord.admit("text", profile_id="prof-1")
        elapsed = time.monotonic() - started
    finally:
        CM.fcntl.flock(handle.fileno(), CM.fcntl.LOCK_UN)
        handle.close()
    assert not decision.allowed and decision.reason == REASON_LOCK_ERROR
    assert elapsed < 5                            # bounded, never hangs


def test_unregistered_path_is_not_an_authority_and_disables_heavy(tmp_path):
    # C3a-2: a plain path string is self-attested — NOT a scope. Even when
    # the path is unusable (a file where the namespace would live), the
    # coordinator denies `disabled` and touches/creates NOTHING outside
    # registered roots (no implicit mkdir, no fail-open).
    blocker = tmp_path / "ns"
    blocker.write_text("not a directory", encoding="utf-8")
    blocked = HeavyCoordinator(str(blocker))
    decision = blocked.admit("text", profile_id="prof-1")
    assert not decision.allowed and decision.reason == REASON_DISABLED
    with pytest.raises(CoordinatorError) as excinfo:
        blocked.signal_foreground("op-1", "queued")
    assert excinfo.value.reason == REASON_DISABLED


# --------------------------------------------------- (5) corrupt state fails closed


def test_corrupt_state_denies_heavy_and_raises_for_signals(tmp_path):
    scope = _scope(tmp_path)
    state_dir = scope.state_dir
    with open(os.path.join(state_dir, "state.json"), "w", encoding="utf-8") as fh:
        fh.write("{corrupt!!")
    fresh = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    decision = fresh.admit("text", profile_id="prof-2")
    assert not decision.allowed and decision.reason == REASON_STATE_ERROR
    with pytest.raises(CoordinatorError):
        fresh.snapshot()
    with pytest.raises(CoordinatorError):
        fresh.signal_foreground("op-1", "active")


# ------------------------------- (6) crash/unknown end -> quarantine, deny new heavy


def test_crash_quarantines_the_permit_and_denies_new_heavy(tmp_path):
    state_dir = str(tmp_path / "heavy-coordinator")
    child = _spawn(CHILD_CRASH, state_dir, "text", "prof-crash", "/stand/crash.db")
    try:
        job_id = child.stdout.readline().strip()   # type: ignore[union-attr]
        assert job_id
        os.kill(child.pid, signal.SIGKILL)         # kill the TEST child only
        child.wait(timeout=10)
        assert child.returncode == -signal.SIGKILL

        coord = HeavyCoordinator(
            registered_scope(state_dir, MockRootAuthority(str(tmp_path))),
            readiness=MockReadinessAuthority(), verifier=MockCompletionVerifier(),
            dispatch=MockDispatchAuthority(JobExecutionClass.REMOTE_DISPATCHED))
        # The OS dropped the dead holder's flock — but flock free is NOT proof
        # of the remote task ending: the permit is quarantined and new heavy
        # admission is denied (no false slot release).
        permit = os.path.join(state_dir, f"permit-{job_id}.lock")
        assert os.path.exists(permit)
        probe = open(permit, "a", encoding="utf-8")
        CM.fcntl.flock(probe.fileno(), CM.fcntl.LOCK_EX | CM.fcntl.LOCK_NB)  # free now
        CM.fcntl.flock(probe.fileno(), CM.fcntl.LOCK_UN)
        probe.close()

        denied = coord.admit("text", profile_id="prof-new", db_path="/stand/new.db")
        assert not denied.allowed and denied.reason == REASON_QUARANTINED
        snapshot = coord.snapshot()
        assert snapshot["permits"][job_id]["state"] == "quarantined"
        gen = snapshot["permits"][job_id]["generation"]

        # Recovery ONLY with authoritative evidence bound to the exact
        # generation (C3-R2b: the generation binding is mandatory).
        with pytest.raises(ValueError):
            coord.complete(job_id, HeavyOutcome.COMPLETED, "", generation=gen)
        with pytest.raises(ValueError):
            coord.complete(job_id, HeavyOutcome.COMPLETED, "   ", generation=gen)
        with pytest.raises(ValueError):
            coord.complete(job_id, HeavyOutcome.COMPLETED, EVIDENCE, generation=0)
        still = coord.admit("text", profile_id="prof-new")
        assert not still.allowed and still.reason == REASON_QUARANTINED

        # C3-R3: the crashed worker NEVER reported its verified local end —
        # the remote end ALONE does not release (flock/custody/timeout are
        # NOT completion evidence): the verified provider end is stored as a
        # separate durable fact and the quarantine HOLDS (owner intervention).
        assert coord.complete(job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                              generation=gen) is False
        after = coord.snapshot()
        assert after["permits"][job_id]["state"] == "quarantined"
        assert after["permits"][job_id]["provider_end"]["generation"] == gen
        held = coord.admit("text", profile_id="prof-new")
        assert not held.allowed and held.reason == REASON_QUARANTINED
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


# ------------------------------- (7) foreground admission priority (AC-05-23b)


def test_queued_and_active_foreground_block_admission(coord):
    # QUEUED (not only active) already denies heavy admission.
    coord.signal_foreground("op-manual", "queued")
    queued = coord.admit("text", profile_id="prof-1")
    assert not queued.allowed and queued.reason == REASON_FOREGROUND
    coord.signal_foreground("op-manual", "active")
    active = coord.admit("text", profile_id="prof-1")
    assert not active.allowed and active.reason == REASON_FOREGROUND
    coord.clear_foreground("op-manual")
    allowed = coord.admit("text", profile_id="prof-1")
    assert allowed.allowed and allowed.reason == REASON_OK
    coord.complete_local(allowed.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=allowed.generation)


def test_late_foreground_does_not_preempt_a_running_heavy(coord):
    running = coord.admit("text", profile_id="prof-1")
    assert running.allowed
    coord.signal_foreground("op-llm", "active")     # arrives AFTER admission
    # No preemption promise: the running job is untouched (not cancelled,
    # slot still held), a second heavy admission is denied.
    assert coord.cancel_requested(running.job_id) is False
    snapshot = coord.snapshot()
    assert snapshot["permits"][running.job_id]["state"] == "in_flight"
    second = coord.admit("text", profile_id="prof-2")
    assert not second.allowed and second.reason == REASON_FOREGROUND
    coord.clear_foreground("op-llm")
    coord.complete_local(running.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=running.generation)


def test_foreground_signal_validation(coord):
    with pytest.raises(ValueError):
        coord.signal_foreground("op-1", "paused")
    with pytest.raises(ValueError):
        coord.signal_foreground("", "active")
    with pytest.raises(ValueError):
        coord.signal_foreground("op\n1", "active")


# ------------------------- (8) cooperative cancel holds the slot until worker exit


def test_cooperative_cancel_holds_slot_until_authoritative_end(coord):
    first = coord.admit("text", profile_id="prof-1")
    assert first.allowed
    assert coord.request_cancel(first.job_id) is True
    assert coord.request_cancel(first.job_id) is False   # already requested
    assert coord.cancel_requested(first.job_id) is True
    # The worker has NOT exited: the slot is still held (no preemption, no kill).
    blocked = coord.admit("text", profile_id="prof-2")
    assert not blocked.allowed and blocked.reason == REASON_BUSY
    # Worker exits and reports its authoritative LOCAL end (typed, bound to
    # the exact admitted generation) -> slot released.
    assert coord.complete_local(first.job_id, HeavyOutcome.FAILED,
                                "worker=synthetic;status=exited",
                                generation=first.generation)
    second = coord.admit("text", profile_id="prof-2")
    assert second.allowed
    coord.complete_local(second.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=second.generation)
    # Unknown jobs: cancel is a no-op False, never touches other records.
    assert coord.request_cancel("no-such-job") is False
    assert coord.cancel_requested("no-such-job") is False
    assert coord.complete("no-such-job", HeavyOutcome.COMPLETED, EVIDENCE,
                          generation=1) is False
    assert coord.complete_local("no-such-job", HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=1) is False


# ---------------------------------- (9) text latest-only marker (AC-05-22a)


def test_text_marker_is_latest_only_and_never_grows(coord):
    coord.set_text_marker({"generation": "g1"})
    coord.set_text_marker({"generation": "g2"})
    coord.set_text_marker({"generation": "g3"})
    snapshot = coord.snapshot()
    marker = snapshot["text_marker"]
    assert isinstance(marker, dict) and not isinstance(marker, list)
    assert marker["payload"] == {"generation": "g3"}     # the last one wins
    assert coord.take_text_marker() == {"generation": "g3"}
    assert coord.take_text_marker() is None              # taken = cleared, no queue
    assert coord.snapshot()["text_marker"] is None


def test_text_marker_rejects_non_serialisable(coord):
    with pytest.raises(ValueError):
        coord.set_text_marker(object())


# ------------------------------------- (10) voice busy -> skip, 0 pending (AC-05-22b)


def test_voice_skips_immediately_when_busy_and_pends_nothing(coord):
    busy = coord.admit("text", profile_id="prof-1")
    assert busy.allowed
    started = time.monotonic()
    voice = coord.admit("voice", profile_id="prof-2")
    elapsed = time.monotonic() - started
    assert not voice.allowed and voice.reason == REASON_BUSY
    assert elapsed < 1.0                                # skip, never wait/queue
    pending_voice = [rec for rec in coord.snapshot()["permits"].values()
                     if rec["kind"] == "voice"]
    assert pending_voice == []                          # voice pending = 0
    coord.complete_local(busy.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=busy.generation)
    free = coord.admit("voice", profile_id="prof-2")
    assert free.allowed and free.reason == REASON_OK
    coord.complete_local(free.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=free.generation)


# --------------------- (11) isolated cancellation, no global kill (AC-05-56b, offline)


def test_cancellation_is_isolated_and_nothing_global_is_killed(coord, monkeypatch):
    kill_calls = []
    monkeypatch.setattr(os, "kill", lambda *args: kill_calls.append(args))
    first = coord.admit("text", profile_id="prof-1")
    assert first.allowed
    coord.request_cancel(first.job_id)
    coord.signal_foreground("op-1", "active")
    coord.clear_foreground("op-1")
    coord.complete_local(first.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=first.generation)
    assert kill_calls == []                             # no global process kill
    # The whole lifecycle touched ONLY the coordinator's own namespace.
    entries = set(os.listdir(coord.state_dir))
    assert entries <= {"state.json", "state.lock", f"permit-{first.job_id}.lock"}


# ------------------------------------------- (12) disabled = fail-closed, not open


# C3a-1 (FIX-1 Regression 1): the STRICT typed cap is exactly {0, 1}.
# Anything else — cap>1 (the regression: cap=2 allowed TWO heavy jobs),
# cap<0, floats, strings, bools, None, NaN — must DISABLE the coordinator
# fail-closed (deny every heavy admit), enforced by the coordinator itself
# (not only by C5 config-validation).


@pytest.mark.parametrize("bad_cap", [
    2, 3, 100,            # int > 1 — the reproduced Astra regression
    -1, -5,               # int < 0
    1.5, 1.0, 0.0,        # floats (even integral ones: typed strictness)
    "1", "0", "",         # strings
    True, False,          # bools are NOT caps
    None,                 # missing
    float("nan"),         # NaN
    object(),             # arbitrary
])
def test_strict_cap_any_value_outside_0_1_disables_fail_closed(tmp_path, bad_cap):
    strict = HeavyCoordinator(_scope(tmp_path), cap=bad_cap)
    assert strict.cap == 0                       # normalised to disabled
    decision = strict.admit("text", profile_id="prof-1", db_path="/stand/x.db")
    assert not decision.allowed
    assert decision.reason == REASON_DISABLED
    # Deny is stable for EVERY kind — no heavy work at all, not just text.
    voice = strict.admit("voice", profile_id="prof-1")
    assert not voice.allowed and voice.reason == REASON_DISABLED


def test_strict_cap_one_is_the_only_enabled_value(tmp_path):
    one = HeavyCoordinator(_scope(tmp_path), cap=1, readiness=MockReadinessAuthority(),
                           verifier=MockCompletionVerifier(),
                           dispatch=MockDispatchAuthority())
    assert one.cap == 1
    first = one.admit("text", profile_id="prof-1")
    assert first.allowed and first.reason == REASON_OK
    second = one.admit("text", profile_id="prof-2")   # cap=1 -> single slot
    assert not second.allowed and second.reason == REASON_BUSY
    assert one.complete_local(first.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                              generation=first.generation)
    assert one.admit("text", profile_id="prof-2").allowed


def test_strict_cap_zero_disables(tmp_path):
    zero = HeavyCoordinator(_scope(tmp_path), cap=0)
    assert zero.cap == 0
    denied = zero.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_DISABLED


def test_cap_zero_and_missing_fcntl_disable_heavy_fail_closed(coord, tmp_path, monkeypatch):
    zero = HeavyCoordinator(_scope(tmp_path), cap=0)
    denied = zero.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_DISABLED
    broken = HeavyCoordinator(_scope(tmp_path), cap="not-a-number")
    assert broken.cap == 0
    monkeypatch.setattr(CM, "fcntl", None)
    denied2 = broken.admit("text", profile_id="prof-1")
    assert not denied2.allowed and denied2.reason == REASON_DISABLED


# ------------------------------------------------------- (13) bad requests deny


def test_bad_requests_deny_without_raising(coord):
    assert not coord.admit("video").allowed
    assert coord.admit("video").reason == REASON_BAD_REQUEST
    for bad_id in ("../../etc/passwd", "a" * 65, "with space", ""):
        decision = coord.admit("text", job_id=bad_id)
        assert not decision.allowed and decision.reason == REASON_BAD_REQUEST
    job = coord.admit("text", profile_id="prof-1")
    assert job.allowed
    with pytest.raises(ValueError):
        coord.complete(job.job_id, "completed", EVIDENCE,   # not a HeavyOutcome
                       generation=job.generation)
    with pytest.raises(ValueError):
        coord.complete_local(job.job_id, "completed", EVIDENCE,
                             generation=job.generation)
    assert coord.snapshot()["permits"][job.job_id]["state"] == "in_flight"
    coord.complete_local(job.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=job.generation)


# --------- C3a-3 (FIX-1 Regression 5): durable state — registered first-init
# --------- is NOT the same as LOST state; missing state/permit evidence ->
# --------- DENY / quarantine, never a silent default-empty.


def test_lost_state_with_live_holder_never_grants_a_second(tmp_path):
    scope = _scope(tmp_path)
    first = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    d1 = first.admit("text", profile_id="prof-1")
    assert d1.allowed                               # holder LIVE (fd holds permit)
    # The reproduced regression: rename/delete state.json while a permit lives.
    os.rename(os.path.join(scope.state_dir, "state.json"),
              os.path.join(scope.state_dir, "stolen.json"))
    second = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    d2 = second.admit("text", profile_id="prof-2")
    assert not d2.allowed and d2.reason == REASON_STATE_ERROR   # never a silent allow
    # Re-registration must not erase the loss (registered init != lost state):
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(scope.state_dir, MockRootAuthority(str(tmp_path)))
    assert excinfo.value.reason == REASON_STATE_ERROR
    assert not os.path.exists(os.path.join(scope.state_dir, "state.json"))


def test_lost_state_without_any_holder_still_denies(tmp_path):
    scope = _scope(tmp_path)
    os.remove(os.path.join(scope.state_dir, "state.json"))
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    denied = c.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_STATE_ERROR
    with pytest.raises(CoordinatorError):
        c.snapshot()
    with pytest.raises(CoordinatorError):
        c.signal_foreground("op-1", "active")


def test_missing_permit_evidence_quarantines_and_denies(tmp_path):
    scope = _scope(tmp_path)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    d1 = c.admit("text", profile_id="prof-1")
    assert d1.allowed
    # Permit evidence (the lock file) is gone while the record claims
    # in_flight: unknown holder -> quarantined, new heavy denied.
    os.remove(os.path.join(scope.state_dir, f"permit-{d1.job_id}.lock"))
    d2 = c.admit("text", profile_id="prof-2")
    assert not d2.allowed and d2.reason == REASON_QUARANTINED
    assert c.snapshot()["permits"][d1.job_id]["state"] == "quarantined"


def test_state_json_symlink_is_refused(tmp_path):
    scope = _scope(tmp_path)
    state_path = os.path.join(scope.state_dir, "state.json")
    os.remove(state_path)
    outside = tmp_path / "outside-state.json"
    outside.write_text('{"version": 1, "permits": {}, "foreground": {}, '
                       '"text_marker": null, "seq": 0}', encoding="utf-8")
    os.symlink(outside, state_path)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    denied = c.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_STATE_ERROR
    with pytest.raises(CoordinatorError):
        c.snapshot()
    # The symlink target was NOT followed/written through.
    assert outside.read_text(encoding="utf-8").startswith('{"version"')


def test_first_init_only_via_explicit_registered_authorization(tmp_path):
    # A bare path string never initializes anything (disabled, nothing made):
    ghost = HeavyCoordinator(str(tmp_path / "never"))
    assert not ghost.admit("text", profile_id="prof-1").allowed
    assert not os.path.exists(tmp_path / "never")
    # registered_scope first-init writes the durable initial state (the ONE
    # canonical machine namespace, C3-R2a):
    scope = registered_scope(str(tmp_path / "heavy-coordinator"),
                             MockRootAuthority(str(tmp_path)))
    assert os.path.isfile(os.path.join(scope.state_dir, "state.json"))
    snap = HeavyCoordinator(scope).snapshot()
    assert snap["version"] == CM.STATE_VERSION and snap["permits"] == {}
    assert snap["host_identity"] == "mock-host"       # identity recorded (C3-R2a)
    # The bootstrap anchor exists OUTSIDE the namespace (survives a lost one):
    assert os.path.isfile(_anchor_path(tmp_path))
    # Re-registration over a healthy namespace is idempotent (same scope):
    again = registered_scope(str(tmp_path / "heavy-coordinator"),
                             MockRootAuthority(str(tmp_path)))
    assert again.state_dir == scope.state_dir
    assert HeavyCoordinator(scope).snapshot()["permits"] == {}


# --------- C3b-1 (FIX-1 Regression 3): authoritative readiness gate — "no
# --------- foreground signal" is NOT "host idle/ready". Without a trusted
# --------- coordination authority heavy DENIES; only an explicit READY
# --------- admits; a lost/unknown signal fails closed (no blanket
# --------- "unavailable = idle"). MockReadinessAuthority = injected mock.


def test_no_trusted_authority_denies_heavy_even_with_empty_foreground(tmp_path):
    bare = HeavyCoordinator(_scope(tmp_path))            # no readiness injected
    assert bare.snapshot()["foreground"] == {}           # empty foreground ...
    decision = bare.admit("text", profile_id="prof-1")
    assert not decision.allowed and decision.reason == REASON_DISABLED  # ... still denies


def test_duck_typed_readiness_authority_is_not_trusted(tmp_path):
    # A self-attested look-alike (string return, not typed injection) is NOT
    # a trusted coordination authority -> disabled, fail-closed.
    class DuckReadiness:
        def readiness(self):
            return "ready"

    c = HeavyCoordinator(_scope(tmp_path), readiness=DuckReadiness())
    assert c.readiness is None
    decision = c.admit("text", profile_id="prof-1")
    assert not decision.allowed and decision.reason == REASON_DISABLED


def test_explicit_ready_signal_admits_and_is_recorded(tmp_path):
    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    d = c.admit("text", profile_id="prof-1")
    assert d.allowed and d.reason == REASON_OK
    snap = c.snapshot()
    assert snap["readiness"]["state"] == "ready"
    assert snap["readiness"]["epoch"] >= 1               # authority epoch recorded
    assert snap["permits"][d.job_id]["epoch"] == snap["readiness"]["epoch"]
    c.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                     generation=d.generation)


def test_unavailable_signal_denies_and_is_recorded_durably(tmp_path):
    auth = MockReadinessAuthority()
    auth.signal = HostReadiness.UNAVAILABLE              # explicit NOT-ready
    c = HeavyCoordinator(_scope(tmp_path), readiness=auth)
    decision = c.admit("text", profile_id="prof-1")
    assert not decision.allowed and decision.reason == REASON_UNAVAILABLE
    snap = c.snapshot()
    assert snap["readiness"]["state"] == "unavailable"   # recorded, epoch bumped
    assert snap["permits"] == {}                         # nothing admitted


def test_lost_readiness_signal_mid_flight_fails_closed(tmp_path):
    auth = MockReadinessAuthority()
    c = HeavyCoordinator(_scope(tmp_path), readiness=auth,
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    first = c.admit("text", profile_id="prof-1")
    assert first.allowed
    # Signal lost mid-flight (unknown value / erroring authority): every
    # later admission denies fail-closed BEFORE cap/quarantine could mask it.
    auth.signal = None
    lost = c.admit("text", profile_id="prof-2")
    assert not lost.allowed and lost.reason == REASON_UNAVAILABLE
    auth.signal = OSError(5, "host unreachable")
    errored = c.admit("text", profile_id="prof-2")
    assert not errored.allowed and errored.reason == REASON_UNAVAILABLE
    assert c.snapshot()["readiness"]["state"] == "unavailable"
    # The running holder is untouched (no preemption); recovery once ready again.
    assert c.snapshot()["permits"][first.job_id]["state"] == "in_flight"
    auth.signal = HostReadiness.READY
    assert c.complete_local(first.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=first.generation)
    assert c.admit("text", profile_id="prof-2").allowed


# --------- C3b-2 (FIX-1 Regression 4): provider completion is VERIFIED —
# --------- a nonempty string is not authoritative; a foreign instance cannot
# --------- release a live permit. C3-R3: the JOINT end-evidence contract — a
# --------- remote-dispatched job releases ONLY when the verified local end
# --------- (custody + authority-verified) AND the verifier-accepted provider
# --------- end are BOTH stored for the exact generation; each single end
# --------- alone (in either order) never frees the slot.


def test_foreign_instance_cannot_complete_a_live_permit(tmp_path):
    scope = _scope(tmp_path)
    dispatch = MockDispatchAuthority(JobExecutionClass.REMOTE_DISPATCHED)
    holder = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                              verifier=MockCompletionVerifier(), dispatch=dispatch)
    d1 = holder.admit("text", profile_id="prof-1")
    assert d1.allowed
    # Reproduced regression: ANY other instance with an arbitrary nonempty
    # string used to free the slot while the original holder was alive.
    no_verifier = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    assert no_verifier.complete(d1.job_id, HeavyOutcome.COMPLETED,
                                "not verified provider end",
                                generation=d1.generation) is False
    with_verifier = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                                     verifier=MockCompletionVerifier(),
                                     dispatch=dispatch)
    # C3-R3: a verified remote end while the local end is UNKNOWN never
    # frees the slot — it is stored as a separate durable fact; no unlink,
    # and NO second permit while the job runs.
    assert with_verifier.complete(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                  generation=d1.generation) is False
    fact = with_verifier.snapshot()["permits"][d1.job_id]["provider_end"]
    assert (fact["generation"], fact["outcome"], fact["evidence"]) == (
        d1.generation, "completed", EVIDENCE)
    # A foreign LOCAL end claim (non-custodian) is unknown evidence -> deny.
    assert with_verifier.complete_local(d1.job_id, HeavyOutcome.COMPLETED,
                                        EVIDENCE, generation=d1.generation) is False
    assert holder.snapshot()["permits"][d1.job_id]["state"] == "in_flight"
    second = with_verifier.admit("text", profile_id="prof-2")
    assert not second.allowed and second.reason == REASON_BUSY
    # The custody worker's OWN VERIFIED local end is the joint second fact:
    # both ends confirmed on the exact generation -> release.
    assert holder.complete_local(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                 generation=d1.generation) is True
    assert with_verifier.admit("text", profile_id="prof-2").allowed


def test_verifier_rejection_or_error_denies_release(tmp_path):
    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(ok=False),
                         dispatch=MockDispatchAuthority(JobExecutionClass.REMOTE_DISPATCHED))
    d1 = c.admit("text", profile_id="prof-1")
    assert d1.allowed
    # Proof rejected by the verifier -> deny, state untouched (no fact).
    assert c.complete(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=d1.generation) is False
    assert c.snapshot()["permits"][d1.job_id]["state"] == "in_flight"
    assert "provider_end" not in c.snapshot()["permits"][d1.job_id]
    # A broken verifier (error) is also a deny, never a release.
    c.verifier.ok = True
    c.verifier.error = OSError(5, "provider unreachable")
    assert c.complete(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=d1.generation) is False
    assert c.snapshot()["permits"][d1.job_id]["state"] == "in_flight"
    # C3-R3: even an ACCEPTED remote proof does not free the job while the
    # local end is unknown — the verified provider end is stored as a
    # separate durable fact, the slot stays held.
    c.verifier.error = None
    assert c.complete(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=d1.generation) is False
    snap = c.snapshot()
    assert snap["permits"][d1.job_id]["state"] == "in_flight"
    assert snap["permits"][d1.job_id]["provider_end"]["generation"] == d1.generation
    # The custody worker's VERIFIED local end is the joint second fact ->
    # both confirmed on the exact generation -> release.
    assert c.complete_local(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d1.generation) is True
    assert c.snapshot()["permits"] == {}


def test_duck_typed_verifier_is_not_trusted(tmp_path):
    # A self-attested look-alike is NOT a CompletionVerifier -> no verifier ->
    # complete DENIES every release (production heavy stays disabled).
    class DuckVerifier:
        def verify(self, proof):
            return True

    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=DuckVerifier())
    assert c.verifier is None
    d1 = c.admit("text", profile_id="prof-1")
    assert d1.allowed
    assert c.complete(d1.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=d1.generation) is False
    assert c.snapshot()["permits"][d1.job_id]["state"] == "in_flight"


def test_stale_generation_proof_never_removes_a_new_permit(tmp_path):
    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    d1 = c.admit("text", job_id="job-fixed")
    assert d1.allowed and d1.generation == 1
    assert c.complete_local("job-fixed", HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d1.generation) is True
    d2 = c.admit("text", job_id="job-fixed")          # same job_id re-admitted
    assert d2.allowed and d2.generation == 2
    assert c.snapshot()["permits"]["job-fixed"]["generation"] == 2
    # A stale generation-1 proof must NOT delete the live generation-2 permit
    # — on EITHER evidence path (C3-R2b: the binding is mandatory).
    assert c.complete("job-fixed", HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=1) is False
    assert c.complete_local("job-fixed", HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=1) is False
    assert c.snapshot()["permits"]["job-fixed"]["state"] == "in_flight"
    blocked = c.admit("text", profile_id="prof-2")
    assert not blocked.allowed and blocked.reason == REASON_BUSY
    # The current generation releases normally.
    assert c.complete_local("job-fixed", HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d2.generation) is True


def test_restart_recovery_uses_stored_joint_end_facts(tmp_path):
    # C3-R3: a proven-gone holder is NOT completion evidence. A remote-
    # dispatched job stores its VERIFIED local end as a durable fact, the
    # custody process then exits (its permit fd goes) and the sweep
    # quarantines; AFTER a restart the verified provider end + the STORED
    # local fact (exact same generation) -> release. End facts survive the
    # restart; nothing is inferred from the gone holder, and elapsed time
    # never releases (no TTL).
    scope = _scope(tmp_path)
    dispatch = MockDispatchAuthority(JobExecutionClass.REMOTE_DISPATCHED)
    first = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                             verifier=MockCompletionVerifier(), dispatch=dispatch)
    d1 = first.admit("text", job_id="job-restart")
    assert d1.allowed
    # Verified local end: stored as a durable fact, NOT released (the remote
    # outcome is still unknown — the slot keeps holding).
    assert first.complete_local("job-restart", HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=d1.generation) is True
    snap = first.snapshot()
    assert snap["permits"]["job-restart"]["state"] == "in_flight"
    assert snap["permits"]["job-restart"]["local_end"]["generation"] == d1.generation
    # The custody process exits: its permit fd goes (holder proven gone).
    first._close_permit("job-restart", None)      # simulate the process exit
    # RESTART: a fresh coordinator over the same registered scope.
    second = HeavyCoordinator(
        registered_scope(scope.state_dir, MockRootAuthority(str(tmp_path))),
        readiness=MockReadinessAuthority(),
        verifier=MockCompletionVerifier(), dispatch=dispatch)
    # The sweep quarantines the gone holder; the new admit denies meanwhile.
    blocked = second.admit("text", profile_id="prof-new")
    assert not blocked.allowed and blocked.reason == REASON_QUARANTINED
    assert second.snapshot()["permits"]["job-restart"]["state"] == "quarantined"
    # Verified provider end + the STORED verified local fact (exact same
    # generation) -> BOTH confirmed -> release from the quarantine.
    assert second.complete("job-restart", HeavyOutcome.COMPLETED, EVIDENCE,
                           generation=d1.generation) is True
    assert "job-restart" not in second.snapshot()["permits"]
    recovered = second.admit("text", profile_id="prof-new")
    assert recovered.allowed and recovered.reason == REASON_OK


# --------- C3c-1 (FIX-1 Regression 6): the voice path NEVER waits — not even
# --------- on mutex contention (the reproduced regression: voice admit blocked
# --------- ~2s in the bounded mutex retry loop). Voice = ONE non-blocking
# --------- attempt -> instant typed skip, 0 pending. Text stays bounded.

def test_voice_admit_under_mutex_contention_returns_immediately(coord):
    # The mutex is held by "another operation" of this process (flock
    # conflicts between fds of the same process too). Voice admission must
    # NOT enter the bounded retry loop: it skips instantly (busy), waits
    # nothing, queues nothing — even with the DEFAULT 2s mutex bound in play.
    os.makedirs(coord.state_dir, mode=0o700, exist_ok=True)
    handle = open(os.path.join(coord.state_dir, "state.lock"), "a", encoding="utf-8")
    CM.fcntl.flock(handle.fileno(), CM.fcntl.LOCK_EX)
    try:
        started = time.monotonic()
        voice = coord.admit("voice", profile_id="prof-2")
        elapsed = time.monotonic() - started
    finally:
        CM.fcntl.flock(handle.fileno(), CM.fcntl.LOCK_UN)
        handle.close()
    assert not voice.allowed and voice.reason == REASON_BUSY
    assert elapsed < 0.5                          # skipped instantly, never waited
    assert coord.snapshot()["permits"] == {}      # voice pending = 0, nothing queued


def test_text_admit_stays_bounded_while_voice_skips(coord, monkeypatch):
    # Same contention, BOTH kinds: text keeps the BOUNDED retry (waits up to
    # the bound, then denies lock_error), voice skips at once.
    monkeypatch.setattr(CM, "MUTEX_TIMEOUT_SECONDS", 0.2)
    os.makedirs(coord.state_dir, mode=0o700, exist_ok=True)
    handle = open(os.path.join(coord.state_dir, "state.lock"), "a", encoding="utf-8")
    CM.fcntl.flock(handle.fileno(), CM.fcntl.LOCK_EX)
    try:
        started = time.monotonic()
        voice = coord.admit("voice", profile_id="prof-2")
        voice_elapsed = time.monotonic() - started
        started = time.monotonic()
        text = coord.admit("text", profile_id="prof-1")
        text_elapsed = time.monotonic() - started
    finally:
        CM.fcntl.flock(handle.fileno(), CM.fcntl.LOCK_UN)
        handle.close()
    assert not voice.allowed and voice.reason == REASON_BUSY
    assert voice_elapsed < 0.5                    # voice: instant skip
    assert not text.allowed and text.reason == REASON_LOCK_ERROR
    assert 0.1 <= text_elapsed < 5                # text: bounded wait, then deny


def test_text_marker_stays_one_latest_only_bounded_record(coord):
    # C3c-1: the marker is ONE latest-only record — repeated prepares
    # overwrite it (never a queue), its shape is bounded ({payload,
    # updated_at}), and the module stores no prompt text of its own.
    coord.set_text_marker({"generation": "g1", "refs": []})
    coord.set_text_marker({"generation": "g2", "refs": ["a"]})
    coord.set_text_marker({"generation": "g3", "refs": ["a", "b"]})
    snap = coord.snapshot()
    marker = snap["text_marker"]
    assert set(marker) == {"payload", "updated_at"}     # bounded record shape
    assert marker["payload"] == {"generation": "g3", "refs": ["a", "b"]}
    assert coord.take_text_marker() == {"generation": "g3", "refs": ["a", "b"]}
    assert coord.snapshot()["text_marker"] is None      # taken = cleared, no queue


# --------- C3c-2: races / atomicity / lost-signal fail-closed — сводные тесты
# --------- всей цепочки C3a+C3b+C3c: cap=1 держится при конкурентных
# --------- voice+text admission, mutex contention не блокирует voice,
# --------- duplicate/stale admit не даёт второй permit, queued+active
# --------- foreground атомарен, lost signal denies fail-closed на ОБЕИХ путях.

def test_concurrent_voice_and_text_admission_respects_cap_one(coord):
    # 10 threads race for the machine-wide cap=1, mixing voice and text:
    # exactly ONE heavy permit is ever granted, and voice leaves 0 pending.
    results = []
    barrier = threading.Barrier(10)

    def worker(index):
        kind = "voice" if index % 2 else "text"
        barrier.wait()
        results.append((kind, coord.admit(kind, profile_id=f"prof-{index}")))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    allowed = [(kind, d) for kind, d in results if d.allowed]
    assert len(results) == 10
    assert len(allowed) == 1                       # cap=1 held under the race
    snapshot = coord.snapshot()
    assert len(snapshot["permits"]) == 1           # exactly one record
    voice_pend = [rec for rec in snapshot["permits"].values() if rec["kind"] == "voice"]
    # A granted voice job is in_flight (the holder), never a queued pending.
    assert all(rec["state"] == "in_flight" for rec in voice_pend)
    assert sum(1 for rec in snapshot["permits"].values()
               if rec["state"] != "in_flight") == 0
    for _kind, d in allowed:
        assert coord.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                    generation=d.generation)


def test_concurrent_duplicate_admit_same_job_id_grants_one_permit(coord):
    # Duplicate/stale admits of the SAME job_id racing: the mutex serialises
    # them — one permit, one record, no second grant (C3b-2 generation stays 1).
    results = []
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait()
        results.append(coord.admit("text", job_id="job-dup"))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    allowed = [d for d in results if d.allowed]
    assert len(results) == 4
    assert len(allowed) == 1
    snapshot = coord.snapshot()
    assert list(snapshot["permits"]) == ["job-dup"]
    assert snapshot["permits"]["job-dup"]["generation"] == 1
    assert coord.complete_local("job-dup", HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=1)
    assert coord.snapshot()["permits"] == {}


def test_atomic_queued_and_active_foreground(coord):
    # Atomicity of the foreground gate: BOTH queued and active phases deny
    # heavy admission; each op is cleared independently — heavy resumes only
    # when NO foreground op remains (the decision is atomic under the mutex).
    coord.signal_foreground("op-a", "queued")
    coord.signal_foreground("op-b", "active")
    denied = coord.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_FOREGROUND
    coord.clear_foreground("op-a")
    still = coord.admit("text", profile_id="prof-1")     # op-b still active
    assert not still.allowed and still.reason == REASON_FOREGROUND
    coord.clear_foreground("op-b")
    ok = coord.admit("text", profile_id="prof-1")
    assert ok.allowed and ok.reason == REASON_OK
    coord.complete_local(ok.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=ok.generation)


def test_voice_path_inherits_all_strict_gates(tmp_path):
    # C3a+C3b invariants hold on the VOICE path too: no trusted readiness ->
    # disabled; foreground (queued AND active) -> foreground; cap=1 -> the
    # second admit busy with 0 pending; lost signal mid-flight -> unavailable
    # fail-closed; recovery once the authoritative end is reported.
    auth = MockReadinessAuthority()
    c = HeavyCoordinator(_scope(tmp_path), readiness=auth,
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    bare = HeavyCoordinator(_scope(tmp_path))
    assert bare.admit("voice", profile_id="p").reason == REASON_DISABLED
    c.signal_foreground("op-1", "queued")
    assert c.admit("voice", profile_id="p").reason == REASON_FOREGROUND
    c.clear_foreground("op-1")
    d1 = c.admit("voice", job_id="vjob")
    assert d1.allowed and d1.reason == REASON_OK
    # Cap: second voice AND text admit both busy — nothing queued for voice.
    assert c.admit("voice", profile_id="p").reason == REASON_BUSY
    assert c.admit("text", profile_id="p").reason == REASON_BUSY
    snapshot = c.snapshot()
    assert list(snapshot["permits"]) == ["vjob"]
    assert snapshot["permits"]["vjob"]["kind"] == "voice"
    # Lost readiness signal mid-flight -> the NEXT voice admit denies closed.
    auth.signal = None
    assert c.admit("voice", profile_id="p2").reason == REASON_UNAVAILABLE
    auth.signal = HostReadiness.READY
    assert c.complete_local("vjob", HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d1.generation)
    assert c.admit("voice", profile_id="p2").allowed

# --------- C3-R2a: durable coordinator contract (REQ-05-22/23/56) — closing
# --------- the open C3a independent-review findings: the scope is
# --------- unforgeable/immutable (no self-attested construction), ONE exact
# --------- canonical machine namespace per authority (machine-wide singleton,
# --------- no inadvertent alternative namespace), EXPLICIT durable bootstrap
# --------- vs lost/replaced namespace (anchor outside the namespace, never
# --------- automatic re-init), host identity continuity + fail-closed when
# --------- identity/state is uncertain, and safe regular-file I/O (symlinked
# --------- lock/temp/state/permit never followed or chmod'ed through).
# --------- Offline synthetic only; the actual authoritative host configuration
# --------- is the C10 wiring (safe disabled seam here, no end-to-end claim).


def test_direct_scope_construction_is_refused(tmp_path):
    # Reproduced regression (CASE direct_unverified_scope): a hand-built
    # CoordinatorScope(path, None) was accepted by HeavyCoordinator. The
    # scope is now unforgeable: the direct constructor refuses, and nothing
    # is created by the attempt.
    with pytest.raises(CoordinatorError) as excinfo:
        CoordinatorScope(str(tmp_path / "forged"), None)
    assert excinfo.value.reason == REASON_DISABLED
    with pytest.raises(CoordinatorError):
        CoordinatorScope(str(tmp_path / "forged"), MockRootAuthority(str(tmp_path)))
    assert not os.path.exists(tmp_path / "forged")


def test_registered_scope_is_immutable(tmp_path):
    # The registered scope is not mutable: reassigning/deleting its verified
    # fields fails — a scope cannot be turned into another namespace in place.
    scope = _scope(tmp_path)
    with pytest.raises(AttributeError):
        scope.state_dir = str(tmp_path / "elsewhere")
    with pytest.raises(AttributeError):
        scope.authority = None
    with pytest.raises(AttributeError):
        del scope.state_dir
    assert scope.state_dir == str(tmp_path / "heavy-coordinator")


def test_alternative_namespace_under_same_authority_is_refused(tmp_path):
    # Reproduced regression (CASE same_authority_two_namespaces): two
    # namespaces under ONE authority each got a coordinator and BOTH
    # admitted. Machine-wide singleton now: the ONE canonical machine
    # namespace is the only registrable one — an alternative path is refused
    # and never bootstrapped.
    auth = MockRootAuthority(str(tmp_path))
    first = registered_scope(str(tmp_path / "heavy-coordinator"), auth)
    c1 = HeavyCoordinator(first, readiness=MockReadinessAuthority(),
                          verifier=MockCompletionVerifier(),
                          dispatch=MockDispatchAuthority())
    d1 = c1.admit("text", job_id="first")
    assert d1.allowed
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(str(tmp_path / "two"), auth)
    assert excinfo.value.reason == REASON_DISABLED
    assert not os.path.exists(tmp_path / "two")       # no alternative bootstrap
    assert c1.complete_local("first", HeavyOutcome.COMPLETED, EVIDENCE,
                             generation=d1.generation)


def test_lost_namespace_never_reinits_while_old_holder_live(tmp_path):
    # Reproduced regression (CASE lost_namespace_reinit_live_old): the
    # namespace directory was renamed away and re-registered over the same
    # path -> a FRESH init while the old holder's permit was still live and
    # BOTH admitted. Now the anchor survives OUTSIDE the namespace: a lost
    # namespace is LOST durable state -> registration refuses, never re-inits.
    scope = _scope(tmp_path)
    old = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                           verifier=MockCompletionVerifier(),
                           dispatch=MockDispatchAuthority())
    d1 = old.admit("text", job_id="old")
    assert d1.allowed                                  # old holder LIVE
    os.rename(scope.state_dir, str(tmp_path / "lost-old"))
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(scope.state_dir, MockRootAuthority(str(tmp_path)))
    assert excinfo.value.reason == REASON_STATE_ERROR
    assert not os.path.isdir(scope.state_dir)          # no fresh re-init
    assert os.path.isfile(_anchor_path(tmp_path))      # anchor evidence intact
    # DURABLE RECOVERY: restoring the namespace at the same path (same inode,
    # anchor still bound) re-registers — runtime recovery over the
    # bootstrapped namespace — and the live permit evidence is intact.
    os.rename(str(tmp_path / "lost-old"), scope.state_dir)
    recovered = registered_scope(scope.state_dir, MockRootAuthority(str(tmp_path)))
    assert recovered.state_dir == scope.state_dir
    rc = HeavyCoordinator(recovered, readiness=MockReadinessAuthority(),
                          verifier=MockCompletionVerifier())
    blocked = rc.admit("text", job_id="new")
    assert not blocked.allowed and blocked.reason == REASON_BUSY  # old permit live
    # C3-R2b: the custody worker's typed LOCAL end (owner fd = custody)
    # releases the recovered permit.
    assert old.complete_local("old", HeavyOutcome.COMPLETED, EVIDENCE,
                              generation=d1.generation)
    assert rc.admit("text", job_id="new").allowed


def test_replaced_namespace_directory_fails_closed(tmp_path):
    # The namespace was REPLACED at the same path (new dev/ino under the
    # surviving anchor): the durable identity cannot be confirmed ->
    # fail-closed, never a silent re-init over the replacement.
    scope = _scope(tmp_path)
    os.rename(scope.state_dir, str(tmp_path / "old-ns"))
    os.mkdir(scope.state_dir, mode=0o700)              # same path, NEW inode
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(scope.state_dir, MockRootAuthority(str(tmp_path)))
    assert excinfo.value.reason == REASON_STATE_ERROR


def test_anchor_missing_with_namespace_fails_closed(tmp_path, monkeypatch):
    # The bootstrap anchor is GONE while the namespace exists: first bootstrap
    # vs lost bootstrap cannot be told apart -> fail-closed, state untouched.
    monkeypatch.setattr(CM, "MUTEX_TIMEOUT_SECONDS", 0.1)
    scope = _scope(tmp_path)
    os.remove(_anchor_path(tmp_path))
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(scope.state_dir, MockRootAuthority(str(tmp_path)))
    assert excinfo.value.reason == REASON_STATE_ERROR
    assert os.path.isfile(os.path.join(scope.state_dir, "state.json"))


def test_host_identity_mismatch_fails_closed(tmp_path):
    # Identity continuity: the namespace was bootstrapped under identity A;
    # an authority claiming identity B cannot register over it (anchor
    # mismatch) and its coordinator denies every operation (durable state
    # belongs to another host identity) — fail-closed, never a silent accept.
    scope = _scope(tmp_path)                           # identity "mock-host"
    other = MockRootAuthority(str(tmp_path), identity="other-host")
    with pytest.raises(CoordinatorError) as excinfo:
        registered_scope(scope.state_dir, other)
    assert excinfo.value.reason == REASON_STATE_ERROR
    forged = CoordinatorScope._create(scope.state_dir, other, CM._SCOPE_FACTORY)
    c = HeavyCoordinator(forged, readiness=MockReadinessAuthority())
    denied = c.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_STATE_ERROR
    with pytest.raises(CoordinatorError):
        c.snapshot()
    # The mismatched authority changed NOTHING durably.
    assert HeavyCoordinator(scope).snapshot()["permits"] == {}


def test_unconfirmable_authority_identity_disables(tmp_path):
    # Inability to confirm the authoritative identity: an authority whose
    # host_identity() errors, or that does not expose the typed C3-R2a
    # interface at all, is NOT an authority -> disabled, nothing created.
    class BrokenIdentity(ScopeAuthority):
        def __init__(self, root):
            self.root = os.path.realpath(root)

        def verify(self, path):
            return True

        def registered_root(self):
            return self.root

        def host_identity(self):
            raise OSError(5, "identity store unreachable")

    class NoIdentityInterface(ScopeAuthority):
        pass

    for auth in (BrokenIdentity(str(tmp_path)), NoIdentityInterface()):
        with pytest.raises(CoordinatorError) as excinfo:
            registered_scope(str(tmp_path / "heavy-coordinator"), auth)
        assert excinfo.value.reason == REASON_DISABLED
    assert not os.path.exists(tmp_path / "heavy-coordinator")


def test_repeated_registration_keeps_durable_state_and_anchor(tmp_path):
    # Repeated registration over a healthy namespace is idempotent: the
    # anchor and the durable state (live permit evidence) are preserved —
    # no duplicate bootstrap, no erased evidence.
    scope = _scope(tmp_path)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    d = c.admit("text", job_id="job-re")
    assert d.allowed
    anchor_before = pathlib.Path(_anchor_path(tmp_path)).read_text(encoding="utf-8")
    again = registered_scope(str(tmp_path / "heavy-coordinator"),
                             MockRootAuthority(str(tmp_path)))
    assert again.state_dir == scope.state_dir
    assert pathlib.Path(_anchor_path(tmp_path)).read_text(encoding="utf-8") == anchor_before
    snap = HeavyCoordinator(again, readiness=MockReadinessAuthority()).snapshot()
    assert snap["permits"]["job-re"]["state"] == "in_flight"   # evidence intact
    assert c.complete_local("job-re", HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d.generation)


def test_lock_symlink_is_refused_and_victim_untouched(tmp_path):
    # Reproduced regression (CASE lock_symlink): state.lock replaced by a
    # symlink -> the coordinator FOLLOWED it and chmod'ed the victim to
    # 0600. Now: O_NOFOLLOW refuses the symlink (typed lock_error deny) and
    # the permission fix is fchmod on the open descriptor — the victim's
    # mode and content are untouched.
    scope = _scope(tmp_path)
    victim = tmp_path / "victim-lock"
    victim.write_text("stand only")
    victim.chmod(0o644)
    lock = os.path.join(scope.state_dir, "state.lock")
    os.remove(lock)
    os.symlink(victim, lock)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority())
    denied = c.admit("text", profile_id="prof-1")
    assert not denied.allowed and denied.reason == REASON_LOCK_ERROR
    assert victim.read_text(encoding="utf-8") == "stand only"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644   # NOT chmod'ed through


def test_state_write_never_follows_symlinked_temp(tmp_path):
    # Reproduced regression (CASE tmp_symlink): a pre-planted symlink at the
    # PREDICTABLE pid-named temp file -> the writer wrote THROUGH it (victim
    # mutated) and renamed the symlink into state.json. Now: the temp name is
    # randomized and opened O_EXCL|O_NOFOLLOW — the symlink/victim stay
    # untouched, state.json stays a regular file, no temp residue remains.
    scope = _scope(tmp_path)
    victim = tmp_path / "victim-tmp"
    victim.write_text("stand only")
    legacy_tmp = os.path.join(scope.state_dir, f"state.json.tmp.{os.getpid()}")
    os.symlink(victim, legacy_tmp)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    d = c.admit("text", profile_id="prof-1")
    assert d.allowed and d.reason == REASON_OK          # write succeeds normally
    assert victim.read_text(encoding="utf-8") == "stand only"   # victim NOT mutated
    assert os.readlink(legacy_tmp) == str(victim)       # symlink untouched
    assert not os.path.islink(os.path.join(scope.state_dir, "state.json"))
    leftovers = [name for name in os.listdir(scope.state_dir)
                 if "state.json.tmp." in name
                 and name != os.path.basename(legacy_tmp)]
    assert leftovers == []             # the coordinator leaves NO temp residue
                                       # (the planted legacy symlink stays as is)
    assert c.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d.generation)


# --------- C3-R2b: completion/admission/job-generation binding — completion
# --------- is bound to the EXACT MANDATORY admitted generation (the decision
# --------- carries it); LOCAL worker ended (typed LocalWorkerEnd, custody-
# --------- only) and REMOTE provider ended (verifier-accepted ProviderProof,
# --------- release ONLY with the holder proven gone) evidence are SEPARATE;
# --------- the owner fd is custody, NOT worker completion; unknown/foreign/
# --------- stale evidence denies and the permit/quarantine holds; no timeout
# --------- guess. The VOICE admit path uses the NONBLOCKING readiness
# --------- snapshot — never a blocking provider lookup, no new wait. Offline
# --------- synthetic only; the actual authority wiring is C7/C10/G3.


def test_admission_decision_carries_the_mandatory_generation(coord):
    d = coord.admit("text", job_id="job-bind")
    assert d.allowed and d.generation == 1          # the decision binds it ...
    denied = coord.admit("text", profile_id="prof-2")
    assert not denied.allowed and denied.generation is None  # denies carry none
    # ... and completion REQUIRES it: no unbound completion exists.
    with pytest.raises(TypeError):
        coord.complete(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE)
    with pytest.raises(TypeError):
        coord.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE)
    # A wrong-typed generation is a bad request, never a release.
    with pytest.raises(ValueError):
        coord.complete(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE, generation=True)
    with pytest.raises(ValueError):
        coord.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                             generation="1")
    assert coord.snapshot()["permits"]["job-bind"]["state"] == "in_flight"
    assert coord.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=d.generation) is True
    # Already-released / unknown jobs deny on BOTH paths.
    assert coord.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=d.generation) is False
    assert coord.complete(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                          generation=d.generation) is False


def test_local_worker_end_evidence_is_typed_and_bound():
    # LocalWorkerEnd validates the binding exactly like ProviderProof:
    # traversal-safe job_id, positive int generation (bool excluded), typed
    # outcome, non-empty evidence — the LOCAL half of the evidence split.
    with pytest.raises(ValueError):
        LocalWorkerEnd("../evil", 1, HeavyOutcome.COMPLETED, "x")
    with pytest.raises(ValueError):
        LocalWorkerEnd("job-1", 0, HeavyOutcome.COMPLETED, "x")
    with pytest.raises(ValueError):
        LocalWorkerEnd("job-1", True, HeavyOutcome.COMPLETED, "x")
    with pytest.raises(ValueError):
        LocalWorkerEnd("job-1", 1, "completed", "x")
    with pytest.raises(ValueError):
        LocalWorkerEnd("job-1", 1, HeavyOutcome.COMPLETED, "  ")
    end = LocalWorkerEnd("job-1", 2, HeavyOutcome.FAILED, "worker exited")
    assert (end.job_id, end.generation) == ("job-1", 2)
    assert end.outcome is HeavyOutcome.FAILED


def test_complete_local_is_the_custody_only_local_end_path(coord):
    # The explicit CPU-only typed path: ONLY the custody process (the one
    # that holds the permit fd) may report the local worker end; a foreign
    # instance is unknown evidence -> deny, the permit stays live.
    d = coord.admit("text", job_id="job-cust")
    assert d.allowed
    other = HeavyCoordinator(coord.scope, readiness=MockReadinessAuthority(),
                             verifier=MockCompletionVerifier(),
                             dispatch=MockDispatchAuthority())
    assert other.complete_local("job-cust", HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=d.generation) is False
    assert coord.snapshot()["permits"]["job-cust"]["state"] == "in_flight"
    # The custody worker's own AUTHORITY-VERIFIED end releases (C3-R3:
    # explicit CPU_ONLY classification + verified local end; the remote
    # proof path is separate; no timeout is guessed anywhere).
    assert coord.complete_local("job-cust", HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=d.generation) is True
    assert coord.snapshot()["permits"] == {}


def test_voice_admit_uses_the_nonblocking_readiness_snapshot(coord):
    # C3-R2b: the authority interface used in the VOICE admit path is a
    # NONBLOCKING SNAPSHOT — a blocking readiness/provider lookup must NEVER
    # run there (no new unbounded wait in the voice path).
    calls = []

    class SnapshotReady(ReadinessAuthority):
        def readiness(self):
            calls.append("blocking-poll")
            time.sleep(2)              # a blocking lookup must NEVER run here
            return HostReadiness.READY

        def readiness_snapshot(self):
            calls.append("snapshot")
            return HostReadiness.READY

    c = HeavyCoordinator(coord.scope, readiness=SnapshotReady(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    started = time.monotonic()
    d = c.admit("voice", profile_id="prof-v")
    elapsed = time.monotonic() - started
    assert d.allowed and d.reason == REASON_OK
    assert elapsed < 1.0                              # instant, never waited
    assert calls == ["snapshot"]                      # blocking poll NOT called
    c.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                     generation=d.generation)


def test_voice_snapshot_error_denies_unavailable_fail_closed(coord):
    # A lost/erroring SNAPSHOT is unknown, never idle: the voice admit
    # denies unavailable exactly like a lost poll signal (fail-closed).
    class BrokenSnapshot(ReadinessAuthority):
        def readiness(self):
            return HostReadiness.READY

        def readiness_snapshot(self):
            raise OSError(5, "snapshot unreachable")

    c = HeavyCoordinator(coord.scope, readiness=BrokenSnapshot(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    decision = c.admit("voice", profile_id="prof-v")
    assert not decision.allowed and decision.reason == REASON_UNAVAILABLE
    assert c.snapshot()["readiness"]["state"] == "unavailable"
    # The TEXT path keeps the authoritative poll — it is unaffected by the
    # broken voice snapshot (the two interfaces stay separate).
    text = c.admit("text", profile_id="prof-t")
    assert text.allowed and text.reason == REASON_OK
    c.complete_local(text.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                     generation=text.generation)


def test_text_admit_keeps_the_poll_voice_keeps_the_snapshot(coord):
    # The two authority interfaces stay separate: text admission polls
    # readiness(), voice admission snapshots — each exactly once per admit.
    calls = []

    class Counting(ReadinessAuthority):
        def readiness(self):
            calls.append("poll")
            return HostReadiness.READY

        def readiness_snapshot(self):
            calls.append("snapshot")
            return HostReadiness.READY

    c = HeavyCoordinator(coord.scope, readiness=Counting(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    text = c.admit("text", profile_id="prof-t")
    assert text.allowed and calls == ["poll"]
    voice = c.admit("voice", profile_id="prof-v")     # cap=1 -> busy, but the
    assert not voice.allowed and voice.reason == REASON_BUSY
    assert calls == ["poll", "snapshot"]              # snapshot ran FIRST (gate)
    c.complete_local(text.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                     generation=text.generation)


# --------- C3-R3: joint local/remote end evidence + continuous verified
# --------- scope boundary. CPU-only fast completion ONLY for an explicitly
# --------- CPU_ONLY-classified job with an independently verified local end;
# --------- remote-dispatched jobs persist the verified local end and provider
# --------- end as SEPARATE durable facts (either first) and release ONLY when
# --------- BOTH are confirmed; custody-only/unverified local events never
# --------- release; unknown classification denies; the runtime scope
# --------- re-validates the authoritative namespace identity and explicitly
# --------- invalidates on continuity loss (verified recovery required).
# --------- Offline synthetic only; mock authorities, real C7/C10/G3 disabled.


def test_cpu_only_verified_local_completion_releases(tmp_path):
    # The CPU-only fast completion: explicit CPU_ONLY classification +
    # independently verified local end -> release. The remote provider path
    # does NOT apply to an explicitly CPU-only job (classification mismatch).
    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority(JobExecutionClass.CPU_ONLY))
    j = c.admit("text", job_id="job-cpu")
    assert j.allowed
    assert c.complete("job-cpu", HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j.generation) is False
    assert c.snapshot()["permits"]["job-cpu"]["state"] == "in_flight"
    assert c.complete_local("job-cpu", HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is True
    assert c.snapshot()["permits"] == {}


def test_unknown_cpu_vs_remote_classification_denies(tmp_path):
    # Unknown classification -> BOTH completion paths deny, the permit holds:
    # a missing authority (None), a duck-typed look-alike, an untyped return
    # value and an erroring authority are ALL unknown (fail-closed).
    class DuckDispatch:
        def classify(self, job_id, generation):
            return JobExecutionClass.CPU_ONLY

        def verify_local_end(self, end):
            return True

    unknowns = [None, DuckDispatch(),
                MockDispatchAuthority(klass="cpu-only"),      # not typed
                MockDispatchAuthority(klass=None)]
    for index, dispatch in enumerate(unknowns):
        case_root = tmp_path / f"case-{index}"
        case_root.mkdir()
        c = HeavyCoordinator(_scope(case_root), readiness=MockReadinessAuthority(),
                             verifier=MockCompletionVerifier(), dispatch=dispatch)
        if isinstance(dispatch, DispatchAuthority):
            assert c.dispatch is dispatch
        else:
            assert c.dispatch is None            # untyped -> not trusted
        j = c.admit("text", profile_id="prof-1")
        assert j.allowed
        assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=j.generation) is False
        assert c.complete(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                          generation=j.generation) is False
        assert c.snapshot()["permits"][j.job_id]["state"] == "in_flight"
    # An erroring classify is unknown too (never guessed).
    broken_root = tmp_path / "case-broken"
    broken_root.mkdir()
    broken = MockDispatchAuthority()
    broken.error = OSError(5, "dispatch store unreachable")
    c = HeavyCoordinator(_scope(broken_root), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(), dispatch=broken)
    j = c.admit("text", profile_id="prof-1")
    assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is False
    assert c.complete(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j.generation) is False


def test_duck_typed_dispatch_authority_is_not_trusted(tmp_path):
    # A self-attested look-alike is NOT a DispatchAuthority -> no dispatch
    # authority -> both completion paths deny (production heavy stays
    # disabled until the real C7/C10/G3 wiring).
    class DuckDispatch:
        def classify(self, job_id, generation):
            return JobExecutionClass.REMOTE_DISPATCHED

        def verify_local_end(self, end):
            return True

    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(), dispatch=DuckDispatch())
    assert c.dispatch is None
    j = c.admit("text", profile_id="prof-1")
    assert j.allowed
    assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is False
    assert c.snapshot()["permits"][j.job_id]["state"] == "in_flight"


def test_unverified_local_event_cannot_release(tmp_path):
    # Custody alone is NOT completion: a local end the authority does NOT
    # verify (literal-False or erroring) never releases — on EITHER
    # classification (CPU-only fast completion or the remote joint fact).
    for index, klass in enumerate((JobExecutionClass.CPU_ONLY,
                                   JobExecutionClass.REMOTE_DISPATCHED)):
        case_root = tmp_path / f"case-{index}"
        case_root.mkdir()
        d = MockDispatchAuthority(klass, local_ok=False)
        c = HeavyCoordinator(_scope(case_root), readiness=MockReadinessAuthority(),
                             verifier=MockCompletionVerifier(), dispatch=d)
        j = c.admit("text", profile_id="prof-1")
        assert j.allowed
        assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                                generation=j.generation) is False
        assert c.snapshot()["permits"][j.job_id]["state"] == "in_flight"
        assert "local_end" not in c.snapshot()["permits"][j.job_id]
    err_root = tmp_path / "case-error"
    err_root.mkdir()
    d = MockDispatchAuthority(JobExecutionClass.CPU_ONLY)
    d.error = OSError(5, "worker-end store unreachable")
    c = HeavyCoordinator(_scope(err_root), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(), dispatch=d)
    j = c.admit("text", profile_id="prof-1")
    assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is False
    assert c.snapshot()["permits"][j.job_id]["state"] == "in_flight"


def test_remote_job_local_end_then_provider_end_releases(tmp_path):
    # Remote-dispatched, LOCAL end FIRST: each single end keeps the cap —
    # the verified local end is stored as a durable fact, the remote outcome
    # is unknown, so the slot keeps holding; the verified provider end
    # second confirms BOTH on the exact generation -> release.
    d = MockDispatchAuthority(JobExecutionClass.REMOTE_DISPATCHED)
    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(), dispatch=d)
    j = c.admit("text", job_id="job-lr")
    assert j.allowed
    assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is True
    snap = c.snapshot()
    assert snap["permits"][j.job_id]["state"] == "in_flight"   # cap holds
    assert snap["permits"][j.job_id]["local_end"]["generation"] == j.generation
    blocked = c.admit("text", profile_id="prof-2")
    assert not blocked.allowed and blocked.reason == REASON_BUSY
    assert c.complete(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j.generation) is True
    assert c.snapshot()["permits"] == {}
    assert c.admit("text", profile_id="prof-2").allowed


def test_remote_job_provider_end_first_duplicate_and_stale_are_idempotent(tmp_path):
    # REMOTE end FIRST (reverse order): stored as a durable fact, no release;
    # duplicates are idempotent; the verified local end second releases.
    # After the release a re-admission bumps the generation — stale facts of
    # the OLD generation never touch the NEW permit.
    d = MockDispatchAuthority(JobExecutionClass.REMOTE_DISPATCHED)
    c = HeavyCoordinator(_scope(tmp_path), readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(), dispatch=d)
    j = c.admit("text", job_id="job-dup")
    assert j.allowed
    assert c.complete(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j.generation) is False
    assert c.complete(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j.generation) is False      # duplicate: idempotent
    snap = c.snapshot()
    assert snap["permits"][j.job_id]["state"] == "in_flight"  # cap holds
    assert snap["permits"][j.job_id]["provider_end"]["generation"] == j.generation
    assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is True  # joint -> release
    # Duplicate after release: denies on BOTH paths (the record is gone).
    assert c.complete_local(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j.generation) is False
    assert c.complete(j.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j.generation) is False
    j2 = c.admit("text", job_id="job-dup")
    assert j2.allowed and j2.generation == 2
    # Stale generation-1 ends never affect the live generation-2 permit.
    assert c.complete_local(j2.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=1) is False
    assert c.complete(j2.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=1) is False
    assert c.snapshot()["permits"][j2.job_id]["state"] == "in_flight"
    # The verified local end is ACCEPTED (durable fact recorded) — but a
    # remote-dispatched job does NOT release on the local end alone.
    assert c.complete_local(j2.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=j2.generation) is True
    assert c.snapshot()["permits"][j2.job_id]["state"] == "in_flight"
    assert c.complete(j2.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                      generation=j2.generation) is True          # joint -> release


def test_voice_admit_stays_nonblocking_under_the_continuity_check(coord):
    # C3-R3: the continuous scope re-validation is local host-configuration
    # I/O — the voice path stays ONE non-blocking admission attempt + the
    # nonblocking readiness snapshot (no synchronous provider/remote
    # identity lookup, no new wait on the latency path).
    started = time.monotonic()
    d = coord.admit("voice", profile_id="prof-v")
    elapsed = time.monotonic() - started
    assert d.allowed and d.reason == REASON_OK
    assert elapsed < 1.0
    coord.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                         generation=d.generation)


def test_runtime_continuity_loss_invalidates_scope_fail_closed(tmp_path):
    # C3-R3 continuous verified scope boundary: the anchor/canonical
    # incarnation was checked only at registration; a runtime authoritative
    # continuity loss (the authority's host identity reconfigured under the
    # cached scope) is caught by the runtime re-validation, EXPLICITLY
    # invalidates the scope (fail-closed deny) and is STICKY — new use
    # requires the verified recovery. A missing/erroring identity is the
    # same continuity loss. Existing healthy registration/recovery intact.
    scope = _scope(tmp_path)

    class FlakyIdentity(MockRootAuthority):
        def __init__(self, root):
            super().__init__(root)
            self.broken = False

        def host_identity(self):
            if self.broken:
                raise OSError(5, "identity store unreachable")
            return self.identity

    auth = FlakyIdentity(str(tmp_path))
    scope = registered_scope(scope.state_dir, auth)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    d = c.admit("text", profile_id="prof-1")
    assert d.allowed
    assert c.complete_local(d.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=d.generation) is True
    # Authoritative reconfiguration: identity B under the cached scope — the
    # anchor still binds identity A -> continuity lost, scope invalidated.
    auth.identity = "reconfigured-host"
    denied = c.admit("text", profile_id="prof-2")
    assert not denied.allowed and denied.reason == REASON_STATE_ERROR
    with pytest.raises(CoordinatorError):
        c.snapshot()
    # Fail-closed and STICKY: even after the authority settles back, new use
    # requires the explicit verified recovery.
    auth.identity = "mock-host"
    denied2 = c.admit("text", profile_id="prof-2")
    assert not denied2.allowed and denied2.reason == REASON_STATE_ERROR
    assert c.verify_scope_recovery() is True
    # Verified recovery: new use works again (no alternate scope, no second
    # coordinator — the SAME cached scope recovered).
    again = c.admit("text", profile_id="prof-2")
    assert again.allowed and again.reason == REASON_OK
    assert c.complete_local(again.job_id, HeavyOutcome.COMPLETED, EVIDENCE,
                            generation=again.generation) is True
    # An UNCONFIRMABLE identity (erroring authority) is the same loss while
    # broken; recovery is denied until the authority confirms again.
    auth.broken = True
    denied3 = c.admit("text", profile_id="prof-3")
    assert not denied3.allowed and denied3.reason == REASON_STATE_ERROR
    assert c.verify_scope_recovery() is False
    assert not c.admit("text", profile_id="prof-3").allowed
    auth.broken = False
    assert c.verify_scope_recovery() is True
    assert c.admit("text", profile_id="prof-3").allowed


def test_runtime_namespace_replacement_invalidates_scope_fail_closed(tmp_path):
    # The namespace is REPLACED at the same path AFTER registration (new
    # dev/ino under the surviving anchor): the runtime re-validation catches
    # the incarnation loss — fail-closed deny, and verified recovery is
    # impossible while the replacement stands (the loss is durable).
    scope = _scope(tmp_path)
    c = HeavyCoordinator(scope, readiness=MockReadinessAuthority(),
                         verifier=MockCompletionVerifier(),
                         dispatch=MockDispatchAuthority())
    d = c.admit("text", profile_id="prof-1")
    assert d.allowed
    os.rename(scope.state_dir, str(tmp_path / "moved-ns"))
    os.mkdir(scope.state_dir, mode=0o700)              # same path, NEW inode
    denied = c.admit("text", profile_id="prof-2")
    assert not denied.allowed and denied.reason == REASON_STATE_ERROR
    with pytest.raises(CoordinatorError):
        c.snapshot()
    assert c.verify_scope_recovery() is False          # still replaced
    assert not c.admit("text", profile_id="prof-2").allowed

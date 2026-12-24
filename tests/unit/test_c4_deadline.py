"""SPEC-WEFTCTX-05 C4: deadline primitive + slot safety tests (OFFLINE, synthetic, CPU-only).

Covers the AC offline part: AC-05-25b/c (deadline fallback = mandatory tail; mandatory >
hard cap -> typed fail BEFORE provider dispatch) and AC-05-55a/b (failed attach -> zero
canonical mutation; mandatory/pairs intact on every status), plus the strict [1,200]
parameter validation (no NaN/bool coercion), monotonic (not wall-clock) timing, bounded
lock acquire (timeout -> typed cancel, no unbounded wait), bounded busy_timeout, and the
no-local-HTTP guarantee (runtime spies + structural source guard).

AC-05-25a (live p95 <= 200 ms, n >= 40-50, cold/hot) is LIVE-GATED and NOT tested here.
Heavy inference: none -- all stages/dispatch are injected synthetic callables.
"""
import copy
import inspect
import socket
import sqlite3
import time
import urllib.request

import pytest

import weftctx.attach_deadline as mod
from weftctx.attach_deadline import (
    DEFAULT_ATTACH_DEADLINE_MS, FALLBACK_MANDATORY_TAIL, AttachDeadline,
    BoundedDeadlineExceeded, BoundedStage, ChunkedRenderResult, LockAcquireResult,
    PrefetchOutcomeKind, StageRunResult, acquire_lock_bounded,
    bounded_busy_timeout_ms, coerce_deadline_ms, post_assembly_gate, prefetch_gate,
    run_bounded_sqlite_read, run_bounded_stages, run_chunked_render, run_prefetch,
)
from weftctx.prepare_attach import MAX_ATTACH_BUDGET_MS


class FakeClock:
    """Deterministic monotonic clock for offline tests (C1 fake-clock precedent)."""

    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance_ms(self, ms: float) -> None:
        self.t += ms / 1000.0


# The mandatory content (current user/tool pairs) -- must survive EVERY status.
PAIRS = ({"role": "user", "content": "u1"}, {"role": "tool", "content": "t1"})


def _canonical_fixture():
    """A synthetic canonical state the primitive must NEVER mutate (AC-05-55a)."""
    return {"messages": [{"role": "system", "content": "s"}, *PAIRS],
            "revision": 3, "overrides": None, "tail_state": {"cycle": 7}}


def _started(ms=200, clock=None):
    return AttachDeadline(ms, clock=clock).start()


# --- parameter validation: strict [1,200], NO NaN/bool coercion ------------------------------

class TestDeadlineParamValidation:
    @pytest.mark.parametrize("value", [1, 2, 100, 199, MAX_ATTACH_BUDGET_MS])
    def test_valid_int_range_accepted(self, value):
        effective, fell_back = coerce_deadline_ms(value)
        assert (effective, fell_back) == (value, False)

    @pytest.mark.parametrize("value", [0, -1, -200, 201, 1000, 10 ** 9,
                                       float("nan"), float("inf"), float("-inf"),
                                       True, False, None, "100", "20", 100.5, [], {}])
    def test_invalid_falls_back_to_hard_cap_with_warning(self, value, caplog):
        with caplog.at_level("WARNING"):
            effective, fell_back = coerce_deadline_ms(value)
        # safe fallback = the hard cap itself: an invalid value never widens the bound
        assert effective == DEFAULT_ATTACH_DEADLINE_MS == MAX_ATTACH_BUDGET_MS
        assert fell_back is True
        assert "attach deadline" in caplog.text

    def test_no_nan_bool_coercion(self):
        # bools are ints in Python -- they must be REJECTED, never coerced to 1/0
        assert coerce_deadline_ms(True) == (DEFAULT_ATTACH_DEADLINE_MS, True)
        assert coerce_deadline_ms(False) == (DEFAULT_ATTACH_DEADLINE_MS, True)
        # NaN/inf floats must be rejected as non-int, never float-coerced
        assert coerce_deadline_ms(float("nan")) == (DEFAULT_ATTACH_DEADLINE_MS, True)
        assert coerce_deadline_ms(float("inf")) == (DEFAULT_ATTACH_DEADLINE_MS, True)
        d = AttachDeadline(True)
        assert d.deadline_ms == DEFAULT_ATTACH_DEADLINE_MS
        assert d.used_fallback is True
        assert isinstance(d.deadline_ms, int)

    def test_attach_deadline_keeps_valid_value(self):
        d = AttachDeadline(150)
        assert d.deadline_ms == 150 and d.used_fallback is False


# --- monotonic hard deadline, NOT wall-clock --------------------------------------------------

class TestMonotonicNotWallClock:
    def test_wall_clock_jump_does_not_expire_deadline(self, monkeypatch):
        mono = FakeClock()
        monkeypatch.setattr(time, "monotonic", mono)
        monkeypatch.setattr(time, "time", lambda: 1_000_000_000.0)
        d = AttachDeadline(200).start()
        assert not d.expired()
        # wall-clock jumps +100 s: irrelevant -- the deadline is monotonic-only
        monkeypatch.setattr(time, "time", lambda: 1_000_000_000.0 + 100_000.0)
        assert not d.expired()
        assert d.elapsed_ms() == 0.0
        # monotonic advance past the budget expires it
        mono.advance_ms(200)
        assert d.expired()

    def test_unstarted_deadline_is_never_expired(self):
        d = AttachDeadline(1, clock=FakeClock(10 ** 6))
        assert not d.started and not d.expired() and d.elapsed_ms() == 0.0


# --- deadline expiry mid lock/read/render -> fallback = mandatory tail ------------------------

class TestDeadlineExpiryMidStages:
    def test_expiry_between_stages_stops_typed(self):
        clock = FakeClock()
        d = _started(200, clock)
        ran = []
        stages = [("lock", BoundedStage("lock", lambda dl: (ran.append("lock"), clock.advance_ms(150)), 8)),
                  ("sqlite_read", BoundedStage("sqlite_read", lambda dl: (ran.append("read"), clock.advance_ms(100)), 8)),
                  ("render", BoundedStage("render", lambda dl: ran.append("render"), 8))]
        res = run_bounded_stages(stages, d)
        assert res.ok is False
        assert res.reason == "deadline_exceeded:render"   # render NEVER attempted
        assert res.stopped_at == "render"
        assert ran == ["lock", "read"]

    def test_expiry_before_first_stage(self):
        clock = FakeClock()
        d = AttachDeadline(50, clock=clock)
        d.start()
        clock.advance_ms(60)
        ran = []
        res = run_bounded_stages(
            [("lock", BoundedStage("lock", lambda dl: ran.append("lock"), 8))], d)
        assert (res.ok, res.reason, res.stopped_at) == (False, "deadline_exceeded:lock", "lock")
        assert ran == []

    def test_last_stage_consuming_budget_is_fail_closed(self):
        clock = FakeClock()
        d = _started(50, clock)
        res = run_bounded_stages(
            [("lock", BoundedStage("lock", lambda dl: clock.advance_ms(50), 8))], d)
        assert res.ok is False and res.reason == "deadline_exceeded"

    def test_unstarted_deadline_refused(self):
        d = AttachDeadline(200, clock=FakeClock())
        res = run_bounded_stages([("lock", BoundedStage("lock", lambda dl: None, 8))], d)
        assert (res.ok, res.reason) == (False, "deadline_not_started")

    def test_stage_error_is_typed_not_silent(self):
        clock = FakeClock()
        d = _started(200, clock)

        def boom(dl):
            raise RuntimeError("sqlite exploded")

        res = run_bounded_stages([("lock", BoundedStage("lock", lambda dl: None, 8)),
                                  ("sqlite_read", BoundedStage("sqlite_read", boom, 8))], d)
        assert res.ok is False
        assert res.reason == "stage_error:sqlite_read:RuntimeError"
        assert res.stopped_at == "sqlite_read"

    def test_prefetch_deadline_fallback_is_mandatory_tail_typed(self):
        clock = FakeClock()
        d = AttachDeadline(200, clock=clock)
        outcome = run_prefetch(
            PAIRS, hard_cap=10,
            stages=[("lock", BoundedStage("lock", lambda dl: clock.advance_ms(150), 8)),
                    ("sqlite_read", BoundedStage("sqlite_read", lambda dl: clock.advance_ms(100), 8)),
                    ("render", BoundedStage("render", lambda dl: None, 8))],
            deadline=d,
            mandatory_size_tokens=2, assembled_size_tokens=2)
        assert outcome.kind is PrefetchOutcomeKind.MANDATORY_TAIL
        assert outcome.reason == "deadline_exceeded:render"
        assert outcome.fallback == FALLBACK_MANDATORY_TAIL
        assert outcome.dispatch_allowed is False   # no allow decision past deadline
        assert outcome.mandatory == PAIRS          # never a silent drop

    def test_all_stages_within_budget_completes(self):
        clock = FakeClock()
        d = AttachDeadline(200, clock=clock)
        outcome = run_prefetch(
            PAIRS, hard_cap=10,
            stages=[("lock", BoundedStage("lock", lambda dl: clock.advance_ms(30), 8)),
                    ("sqlite_read", BoundedStage("sqlite_read", lambda dl: clock.advance_ms(40), 8)),
                    ("render", BoundedStage("render", lambda dl: clock.advance_ms(50), 8))],
            deadline=d,
            mandatory_size_tokens=2, assembled_size_tokens=8)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED
        assert outcome.reason == "dispatch_allowed" and outcome.fallback is None
        assert outcome.dispatch_allowed is True
        assert outcome.mandatory == PAIRS


# --- bounded lock acquire: timeout -> cancel, no unbounded wait --------------------------------

class TestBoundedLockAcquire:
    def test_busy_lock_times_out_typed_cancel_bounded(self):
        clock = FakeClock()
        d = _started(50, clock)
        probes = []

        def busy():
            probes.append(1)
            raise BlockingIOError("slot held")

        res = acquire_lock_bounded(busy, d, poll_seconds=0.005,
                                   sleeper=lambda s: clock.advance_ms(s * 1000))
        assert res.acquired is False
        assert res.reason == "lock_deadline_exceeded"
        # stopped at the deadline (float-step tolerance: one poll cycle past 50 ms at most)
        assert 50.0 <= res.waited_ms <= 60.0
        # bounded probe loop: ~50 ms / 5 ms poll -> a handful of probes, NOT unbounded
        assert 1 <= len(probes) <= 20

    def test_acquired_after_busy_probes(self):
        clock = FakeClock()
        d = _started(200, clock)
        state = {"n": 0}

        def sometimes():
            state["n"] += 1
            if state["n"] < 3:
                raise BlockingIOError
            return object()

        res = acquire_lock_bounded(sometimes, d, poll_seconds=0.001,
                                   sleeper=lambda s: clock.advance_ms(s * 1000))
        assert res.acquired is True and res.reason == "acquired"
        assert state["n"] == 3

    def test_lock_error_is_typed_fail_closed(self):
        d = _started(200, clock=FakeClock())

        def denied():
            raise OSError("lock failed")

        res = acquire_lock_bounded(denied, d)
        assert res.acquired is False and res.reason == "lock_error:OSError"

    def test_unstarted_deadline_refused_without_any_wait(self):
        d = AttachDeadline(200, clock=FakeClock())
        probes, slept = [], []

        def busy():
            probes.append(1)
            raise BlockingIOError

        res = acquire_lock_bounded(busy, d, sleeper=lambda s: slept.append(s))
        assert res.reason == "deadline_not_started"
        assert probes == [] and slept == []      # no probe, no sleep: never unbounded

    def test_invalid_poll_seconds_uses_default_with_warning(self, caplog):
        clock = FakeClock()
        d = _started(200, clock)
        with caplog.at_level("WARNING"):
            res = acquire_lock_bounded(lambda: object(), d, poll_seconds=True)
        assert res.acquired is True
        assert "poll_seconds" in caplog.text


# --- regression 3 (Astra #12): lock precheck before EVERY probe + typed handle ------------------

class TestLockPrecheckTypedHandle:
    def test_expired_deadline_no_probe_not_acquired(self):
        # REGRESSION 3 REPRO part 1: probing even when already expired -> now ZERO probes
        clock = FakeClock()
        d = _started(1, clock)
        clock.advance_ms(50)                       # already past the bound
        probes = []

        def busy():
            probes.append(1)
            raise BlockingIOError

        res = acquire_lock_bounded(busy, d)
        assert res.acquired is False
        assert res.reason == "lock_deadline_exceeded"
        assert probes == []                        # NO probe past the bound
        assert res.handle is None

    def test_false_return_is_busy_not_acquired(self):
        # REGRESSION 3 REPRO part 2: a False return used to count as acquired
        clock = FakeClock()
        d = _started(50, clock)
        probes = []

        def deny():
            probes.append(1)
            return False                           # falsy: BUSY, never success

        res = acquire_lock_bounded(deny, d, poll_seconds=0.005,
                                   sleeper=lambda s: clock.advance_ms(s * 1000))
        assert res.acquired is False
        assert res.reason == "lock_deadline_exceeded"
        assert res.handle is None
        assert 1 <= len(probes) <= 20              # bounded probing, not unbounded

    def test_none_return_is_busy_not_acquired(self):
        clock = FakeClock()
        d = _started(50, clock)

        def deny():
            return None                            # falsy: BUSY

        res = acquire_lock_bounded(deny, d, poll_seconds=0.005,
                                   sleeper=lambda s: clock.advance_ms(s * 1000))
        assert res.acquired is False and res.reason == "lock_deadline_exceeded"
        assert res.handle is None

    def test_probe_success_past_deadline_releases_handle(self):
        # the probe itself consumed the budget: the handle must be released, NOT held
        clock = FakeClock()
        d = _started(50, clock)
        released = []

        class Handle:
            def release(self):
                released.append(1)

        def slow_acquire():
            clock.advance_ms(150)                  # probe takes past the bound
            return Handle()

        res = acquire_lock_bounded(slow_acquire, d)
        assert res.acquired is False
        assert res.reason == "lock_deadline_exceeded"
        assert released == [1]                     # safe release on expiry
        assert res.handle is None                  # released handle is NOT reported

    def test_probe_success_handle_without_release_does_not_crash(self):
        clock = FakeClock()
        d = _started(50, clock)

        def slow_acquire():
            clock.advance_ms(150)
            return object()                        # no .release() attribute

        res = acquire_lock_bounded(slow_acquire, d)
        assert res.acquired is False and res.reason == "lock_deadline_exceeded"

    def test_typed_handle_contract_on_success(self):
        clock = FakeClock()
        d = _started(200, clock)
        handle = object()

        def free():
            return handle

        res = acquire_lock_bounded(free, d)
        assert res.acquired is True and res.reason == "acquired"
        assert res.handle is handle                # typed handle carried in the result


# --- regression 4 (Astra #12): poll sleeper -- validate finite positive + clamp to remaining ----

class TestPollSleeperValidateClamp:
    """R4: real-clock timing. The clamp contract is about the INTENTIONAL wait -- the
    duration REQUESTED from the sleeper (never the full poll past the remaining bound).
    OS-schedule overshoot on top of that request is acceptable and environment-dependent
    (measured on this host: even a bare time.sleep(0.0199) overshoots to 46-170 ms), so
    wall-clock assertions are loose sanity bounds, with a safe lower bound only."""

    @staticmethod
    def _busy(probes):
        def busy():
            probes.append(1)
            raise BlockingIOError
        return busy

    def test_astra_repro_poll_0_1_with_1ms_budget_no_long_wait(self):
        # REGRESSION 4 REPRO: was an intentional sleep(0.1) at a 1 ms budget (~110 ms)
        probes = []
        d = AttachDeadline(1).start()              # real clock, 1 ms budget
        slept = []

        def sleeper(s):
            slept.append(s)
            time.sleep(s)

        res = acquire_lock_bounded(self._busy(probes), d, poll_seconds=0.1,
                                   sleeper=sleeper)
        assert res.acquired is False and res.reason == "lock_deadline_exceeded"
        # the intentional wait is clamped to the remaining bound (~1 ms), never 0.1 s:
        assert all(s <= 0.002 for s in slept)
        assert len(probes) <= 5                    # bounded probing, not a poll marathon

    def test_poll_clamped_to_remaining_real_clock(self):
        probes = []
        d = AttachDeadline(30).start()             # real clock, 30 ms budget
        slept = []

        def sleeper(s):
            slept.append(s)
            time.sleep(s)

        res = acquire_lock_bounded(self._busy(probes), d, poll_seconds=0.5,
                                   sleeper=sleeper)
        assert res.acquired is False and res.reason == "lock_deadline_exceeded"
        # every REQUESTED sleep is clamped to the remaining bound (~30 ms), never 0.5 s
        assert slept and all(s <= 0.031 for s in slept)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"),
                                       -1, -0.001, True, False, "SECRET-POLL-VALUE",
                                       None, []])
    def test_invalid_poll_rejected_default_used_warning_no_echo(self, value, caplog):
        clock = FakeClock()
        d = _started(200, clock)
        state = {"n": 0}
        slept = []

        def sometimes():
            state["n"] += 1
            if state["n"] == 1:
                raise BlockingIOError              # busy once -> the default poll is used
            return object()

        def sleeper(s):
            slept.append(s)
            clock.advance_ms(s * 1000)

        with caplog.at_level("WARNING"):
            res = acquire_lock_bounded(sometimes, d, poll_seconds=value, sleeper=sleeper)
        assert res.acquired is True
        assert "poll_seconds" in caplog.text
        assert slept == [mod._DEFAULT_POLL_SECONDS]  # the safe default, not the invalid value
        if isinstance(value, str):
            assert value not in caplog.text          # no echo of arbitrary content

    def test_measured_timing_tolerance_real_clock(self):
        # timing tolerance measured with the real clock: the run WAITS at least the real
        # bound (lower bound is deterministic -- the loop only returns on expiry here),
        # never requests an intentional wait longer than the clamped remaining, and the
        # probe count stays bounded. Upper wall-clock is environment-bound (OS timer
        # quantization on this host overshoots sleeps by up to ~170 ms -- measured).
        probes = []
        slept = []
        d = AttachDeadline(20).start()

        def sleeper(s):
            slept.append(s)
            time.sleep(s)

        res = acquire_lock_bounded(self._busy(probes), d, poll_seconds=0.1,
                                   sleeper=sleeper)
        assert res.acquired is False
        assert res.reason == "lock_deadline_exceeded"
        assert res.waited_ms >= 15.0               # actually waited ~the 20 ms bound+
        assert slept and all(s < 0.1 for s in slept)   # never the full 0.1 s poll
        assert len(probes) <= 20                   # bounded probing


# --- no local HTTP: runtime spies + structural source guard ------------------------------------

class TestNoLocalHttp:
    def test_prefetch_path_makes_zero_http_calls(self, monkeypatch):
        http_calls = []

        def _spy(*a, **kw):
            http_calls.append((a, kw))
            raise AssertionError("HTTP attempted on the attach path")

        monkeypatch.setattr(urllib.request, "urlopen", _spy)
        monkeypatch.setattr(socket, "socket", _spy)
        clock = FakeClock()
        d = AttachDeadline(200, clock=clock)
        # lock stage composed with the bounded acquire primitive (busy once, then free)
        state = {"n": 0}

        def lock_try():
            state["n"] += 1
            if state["n"] == 1:
                raise BlockingIOError
            return object()

        def lock_stage(dl):
            res = acquire_lock_bounded(lock_try, d, poll_seconds=0.001,
                                       sleeper=lambda s: clock.advance_ms(s * 1000))
            assert res.acquired

        outcome = run_prefetch(
            PAIRS, hard_cap=10,
            stages=[("lock", BoundedStage("lock", lock_stage, 8)),
                    ("sqlite_read", BoundedStage("sqlite_read", lambda dl: None, 8)),
                    ("render", BoundedStage("render", lambda dl: None, 8))],
            deadline=d,
            mandatory_size_tokens=2, assembled_size_tokens=4)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED
        assert http_calls == []                  # mock-спай на HTTP-вызовы: 0 вызовов

    def test_module_source_has_no_http_imports(self):
        src = inspect.getsource(mod)
        for forbidden in ("import urllib", "import requests", "import http",
                          "import socket", "import aiohttp", "import grpc"):
            assert forbidden not in src


# --- mandatory > hard cap -> typed fail BEFORE provider dispatch --------------------------------

class TestMandatoryOverCapTypedFail:
    def test_gate_fail_before_decision_and_stages(self):
        ran = []
        outcome = run_prefetch(
            tuple({"role": "user", "content": f"u{i}"} for i in range(5)),
            hard_cap=3,
            stages=[("lock", BoundedStage("lock", lambda dl: ran.append("lock"), 8))],
            deadline=_started(200),
            mandatory_size_tokens=5, assembled_size_tokens=5)
        assert outcome.kind is PrefetchOutcomeKind.TYPED_FAIL
        assert outcome.reason == "mandatory_exceeds_hard_cap"
        assert outcome.dispatch_allowed is False    # no allow decision on gate fail
        assert ran == []                            # gate short-circuits all work
        assert outcome.fallback == FALLBACK_MANDATORY_TAIL
        assert len(outcome.mandatory) == 5          # pairs never dropped

    def test_gate_boundary_equal_cap_passes(self):
        outcome = run_prefetch(PAIRS, hard_cap=2, stages=[], deadline=_started(200),
                               mandatory_size_tokens=2, assembled_size_tokens=2)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED

    @pytest.mark.parametrize("cap", [0, -1, True, float("nan")])
    def test_invalid_cap_fails_closed_no_dispatch(self, cap):
        gate = prefetch_gate(2, cap)
        assert (gate.ok, gate.reason) == (False, "invalid_hard_cap")
        outcome = run_prefetch(PAIRS, cap, stages=[], deadline=_started(200),
                               mandatory_size_tokens=2, assembled_size_tokens=2)
        assert outcome.kind is PrefetchOutcomeKind.TYPED_FAIL
        assert outcome.reason == "invalid_hard_cap" and outcome.dispatch_allowed is False

    @pytest.mark.parametrize("size", [-1, True, float("nan")])
    def test_invalid_mandatory_size_fails_closed(self, size):
        gate = prefetch_gate(size, 10)
        assert (gate.ok, gate.reason) == (False, "invalid_mandatory_size")

    # FIX-2 R3': the old DISPATCH_FAILED path is GONE -- the primitive performs no
    # dispatch at all, so a dispatch cannot fail inside it (the downstream C6/C7
    # enqueue handles its own failures).


# --- failed attach -> zero canonical mutation; mandatory/pairs any status -----------------------

class TestZeroCanonicalMutation:
    @pytest.mark.parametrize("scenario", [
        "gate_fail", "deadline_mid_stages", "lock_timeout", "allowed",
    ])
    def test_canonical_untouched_and_pairs_intact_every_status(self, scenario):
        canonical = _canonical_fixture()
        snapshot = copy.deepcopy(canonical)
        clock = FakeClock()
        d = AttachDeadline(200, clock=clock)

        def lock_stage(dl):
            if scenario == "lock_timeout":
                def busy():
                    raise BlockingIOError

                res = acquire_lock_bounded(busy, d, poll_seconds=0.005,
                                           sleeper=lambda s: clock.advance_ms(s * 1000))
                # typed cancel: the stage propagates the timeout as a failure
                if not res.acquired:
                    raise TimeoutError("lock_timeout")
            else:
                clock.advance_ms(10)

        stages = [("lock", BoundedStage("lock", lock_stage, 8)),
                  ("sqlite_read", BoundedStage("sqlite_read", lambda dl: clock.advance_ms(10), 8)),
                  ("render", BoundedStage("render", lambda dl: None, 8))]
        if scenario == "gate_fail":
            cap = 1                                   # 2 mandatory pairs > cap 1
        elif scenario == "deadline_mid_stages":
            cap = 10
            stages = [("lock", BoundedStage("lock", lambda dl: clock.advance_ms(150), 8)),
                      ("sqlite_read", BoundedStage("sqlite_read", lambda dl: clock.advance_ms(100), 8)),
                      ("render", BoundedStage("render", lambda dl: None, 8))]
        else:
            cap = 10

        outcome = run_prefetch(PAIRS, cap, stages=stages, deadline=d,
                               mandatory_size_tokens=2, assembled_size_tokens=4)

        expected_kind = {
            "gate_fail": PrefetchOutcomeKind.TYPED_FAIL,
            "deadline_mid_stages": PrefetchOutcomeKind.MANDATORY_TAIL,
            "lock_timeout": PrefetchOutcomeKind.MANDATORY_TAIL,
            "allowed": PrefetchOutcomeKind.DISPATCH_ALLOWED,
        }[scenario]
        assert outcome.kind is expected_kind
        # AC-05-55a: zero canonical mutation on EVERY status, failed or not
        assert canonical == snapshot
        # AC-05-55b: mandatory/pairs intact on EVERY status
        assert outcome.mandatory == PAIRS

    def test_lock_timeout_scenario_reason(self):
        clock = FakeClock()
        d = AttachDeadline(50, clock=clock)

        def lock_stage(dl):
            def busy():
                raise BlockingIOError

            res = acquire_lock_bounded(busy, d, poll_seconds=0.005,
                                       sleeper=lambda s: clock.advance_ms(s * 1000))
            if not res.acquired:
                raise TimeoutError("lock_timeout")

        outcome = run_prefetch(PAIRS, 10, stages=[("lock", BoundedStage("lock", lock_stage, 8))],
                               deadline=d,
                               mandatory_size_tokens=2, assembled_size_tokens=4)
        assert outcome.kind is PrefetchOutcomeKind.MANDATORY_TAIL
        assert outcome.reason == "stage_error:lock:TimeoutError"
        assert outcome.fallback == FALLBACK_MANDATORY_TAIL


# --- regression 1 (Astra #12): the cap is a TOKEN count, NEVER len(messages) ------------------

class TestTokenCountHardCap:
    """R1: run_prefetch compares an explicit trusted ``mandatory_size_tokens`` (computed
    by C6) against the hard cap -- never ``len(mandatory)``. One 2000-word message is ONE
    message but far over any token cap; unavailable/invalid token counts fail closed."""

    @staticmethod
    def _oversize_mandatory():
        # Astra repro: a SINGLE synthetic reply of 2000 words (len(messages) == 1)
        return ({"role": "user", "content": "word " * 2000},)

    def test_oversize_single_message_typed_fail_before_decision(self):
        # REGRESSION 1 REPRO: was COMPLETED + dispatch=1 under the old len(messages) gate
        ran = []
        outcome = run_prefetch(
            self._oversize_mandatory(), hard_cap=10,
            stages=[("lock", BoundedStage("lock", lambda dl: ran.append("lock"), 8))],
            deadline=_started(200),
            mandatory_size_tokens=2600, assembled_size_tokens=2600)
        assert outcome.kind is PrefetchOutcomeKind.TYPED_FAIL
        assert outcome.reason == "mandatory_exceeds_hard_cap"
        assert outcome.dispatch_allowed is False       # no allow decision on oversize
        assert ran == []                                # gate short-circuits work
        assert len(outcome.mandatory) == 1              # the pair itself preserved

    def test_valid_token_count_under_cap_proceeds(self):
        outcome = run_prefetch(self._oversize_mandatory(), hard_cap=10, stages=[],
                               deadline=_started(200),
                               mandatory_size_tokens=5, assembled_size_tokens=8)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED
        assert outcome.dispatch_allowed is True

    def test_trusted_count_is_not_guessed_from_messages(self):
        # the primitive NEVER consults len(messages): the injected trusted token count is
        # the single source (its computation is the C6 wiring's job, not this module's)
        outcome = run_prefetch(self._oversize_mandatory(), hard_cap=10, stages=[],
                               deadline=_started(200),
                               mandatory_size_tokens=1, assembled_size_tokens=1)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED

    @pytest.mark.parametrize("size", [None, True, False, "10", -1, 1.5, float("nan"),
                                      float("inf"), []])
    def test_invalid_or_unavailable_mandatory_tokens_fail_closed(self, size):
        gate = prefetch_gate(size, 10)
        assert (gate.ok, gate.reason) == (False, "invalid_mandatory_size")
        outcome = run_prefetch(PAIRS, 10, stages=[], deadline=_started(200),
                               mandatory_size_tokens=size, assembled_size_tokens=4)
        assert outcome.kind is PrefetchOutcomeKind.TYPED_FAIL
        assert outcome.reason == "invalid_mandatory_size"
        assert outcome.dispatch_allowed is False and outcome.mandatory == PAIRS

    @pytest.mark.parametrize("size", [None, True, "8", -1, 1.5, float("nan")])
    def test_invalid_or_unavailable_assembled_tokens_fail_closed(self, size):
        gate = post_assembly_gate(size, 10)
        expected = ("unavailable_assembled_size" if size is None else "invalid_assembled_size")
        assert (gate.ok, gate.reason) == (False, expected)

    def test_post_assembly_oversize_rejected_before_decision(self):
        # mandatory alone fits the cap, but the ASSEMBLED request does not -> reject
        ran = []
        outcome = run_prefetch(PAIRS, hard_cap=10,
                               stages=[("render", BoundedStage("render", lambda dl: ran.append("render"), 8))],
                               deadline=_started(200),
                               mandatory_size_tokens=3, assembled_size_tokens=500)
        assert outcome.kind is PrefetchOutcomeKind.TYPED_FAIL
        assert outcome.reason == "assembled_exceeds_hard_cap"
        assert outcome.dispatch_allowed is False       # no oversize allowed downstream
        assert ran == ["render"]                        # stages did run (assembly)
        assert outcome.fallback == FALLBACK_MANDATORY_TAIL
        assert outcome.mandatory == PAIRS               # pairs preserved

    def test_post_assembly_boundary_equal_cap_passes(self):
        outcome = run_prefetch(PAIRS, hard_cap=10, stages=[], deadline=_started(200),
                               mandatory_size_tokens=3, assembled_size_tokens=10)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED
        gate = post_assembly_gate(10, 10)
        assert (gate.ok, gate.reason) == (True, "ok")

    @pytest.mark.parametrize("cap", [0, -1, True])
    def test_post_assembly_invalid_cap_fails_closed(self, cap):
        gate = post_assembly_gate(4, cap)
        assert (gate.ok, gate.reason) == (False, "invalid_hard_cap")


# --- bounded busy_timeout ------------------------------------------------------------------------

class TestBoundedBusyTimeout:
    def test_busy_timeout_never_exceeds_remaining(self):
        clock = FakeClock()
        d = _started(200, clock)
        clock.advance_ms(80)
        assert bounded_busy_timeout_ms(d) == 120      # exactly the remaining deadline

    def test_busy_timeout_zero_when_unstarted_or_consumed(self):
        unstarted = AttachDeadline(200, clock=FakeClock())
        assert bounded_busy_timeout_ms(unstarted) == 0
        clock = FakeClock()
        d = _started(50, clock)
        clock.advance_ms(50)
        assert bounded_busy_timeout_ms(d) == 0
        clock.advance_ms(1000)                        # past the deadline: still 0, never negative
        assert bounded_busy_timeout_ms(d) == 0


# --- regression 2 (Astra #12): deadline-aware bounded operations -- REAL clock, REAL SQLite -----

def _make_db(path, rows_a=10, rows_b=10):
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE a (x INTEGER)")
    conn.execute("CREATE TABLE b (x INTEGER)")
    conn.executemany("INSERT INTO a VALUES (?)", [(i,) for i in range(rows_a)])
    conn.executemany("INSERT INTO b VALUES (?)", [(i,) for i in range(rows_b)])
    conn.commit()
    return conn


class TestBoundedSqliteRead:
    """Real bounded SQLite: busy_timeout <= remaining + progress_handler interrupt.
    Fake clock alone is NOT sufficient here -- these use the real monotonic clock."""

    def test_unstarted_deadline_fail_closed_db_untouched(self, tmp_path):
        conn = _make_db(tmp_path / "t.db")
        d = AttachDeadline(200)                       # unstarted
        with pytest.raises(BoundedDeadlineExceeded) as ei:
            run_bounded_sqlite_read(conn, "SELECT count(*) FROM a", deadline=d)
        assert "deadline_not_started" in str(ei.value)
        assert conn.execute("SELECT count(*) FROM a").fetchone()[0] == 10

    def test_expired_deadline_real_clock_fail_closed(self, tmp_path):
        conn = _make_db(tmp_path / "t.db")
        d = AttachDeadline(200).start()
        time.sleep(0.22)                              # actually consume the budget
        with pytest.raises(BoundedDeadlineExceeded):
            run_bounded_sqlite_read(conn, "SELECT count(*) FROM a", deadline=d)

    def test_busy_timeout_bounds_lock_wait_real(self, tmp_path):
        # Astra #12 mechanism: a lock wait must be BOUNDED by the remaining deadline
        path = tmp_path / "t.db"
        writer = _make_db(path)
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("INSERT INTO a VALUES (999)")  # hold the write lock
        reader = sqlite3.connect(str(path))
        d = AttachDeadline(30).start()                # real clock, 30 ms budget
        t0 = time.monotonic()
        with pytest.raises(sqlite3.OperationalError):
            run_bounded_sqlite_read(reader, "SELECT count(*) FROM a", deadline=d)
        elapsed = time.monotonic() - t0
        # bounded: busy_timeout == remaining (~30 ms). An unbounded wait (sqlite default
        # 5 s) would blow this bound -- the fix is what keeps the wait inside the deadline
        assert elapsed < 1.0, f"lock wait was NOT bounded: {elapsed:.3f}s"
        writer.rollback()
        writer.close()
        reader.close()

    def test_progress_handler_interrupts_long_scan_real(self, tmp_path):
        # a 4000x4000 non-equi product scan (~260 ms measured) far outlives a 15 ms
        # deadline: the progress handler must interrupt it (no work continuing past it).
        # NB: an equi-join would be auto-indexed by SQLite (~1 ms) -- not a valid repro.
        conn = _make_db(tmp_path / "t.db", rows_a=4000, rows_b=4000)
        d = AttachDeadline(15).start()
        t0 = time.monotonic()
        with pytest.raises(BoundedDeadlineExceeded):
            run_bounded_sqlite_read(
                conn, "SELECT count(*) FROM a, b WHERE a.x * b.x > 1000000",
                deadline=d)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"scan was NOT interrupted promptly: {elapsed:.3f}s"
        # handler deactivated afterwards: no late effect on the shared connection
        assert conn.execute("SELECT 1").fetchone()[0] == 1

    def test_busy_timeout_pragma_within_bound_and_read_returns(self, tmp_path):
        conn = _make_db(tmp_path / "t.db")
        prev_busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        d = AttachDeadline(200).start()
        rows = run_bounded_sqlite_read(conn, "SELECT x FROM a ORDER BY x", deadline=d)
        assert rows == [(i,) for i in range(10)]
        # FIX-2 R5': the temporary bounded busy_timeout is RESTORED on return -- the
        # previous value is back, no state spill onto the live shared connection
        # (the bounded SET itself is verified via the recording conn in
        # TestStrictProgressCyclesAndNoStateSpill.test_busy_timeout_set_bounded_then_restored)
        pragma = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert pragma == prev_busy


class TestChunkedRender:
    def test_stops_at_deadline_no_late_work_real_clock(self):
        mutations = []

        def render(chunk):
            mutations.append(chunk)
            time.sleep(0.008)                         # real per-chunk work
            return f"part-{chunk}"

        d = AttachDeadline(20).start()                # real clock, 20 ms budget
        res = run_chunked_render(range(8), d, render)
        assert res.completed is False and res.reason == "deadline_exceeded"
        assert 0 < res.rendered < 8                   # stopped early, remaining NOT rendered
        # exactly the rendered prefix mutated: no work continuing past the bound
        assert len(mutations) == res.rendered
        assert res.parts == tuple(f"part-{c}" for c in mutations)

    def test_completes_within_budget(self):
        d = AttachDeadline(200).start()
        res = run_chunked_render(["a", "b", "c"], d)
        assert res.completed is True and res.reason == "completed"
        assert res.parts == ("a", "b", "c") and res.rendered == 3

    def test_unstarted_refused(self):
        d = AttachDeadline(200)                       # unstarted
        res = run_chunked_render(["a"], d)
        assert res.completed is False and res.reason == "deadline_not_started"
        assert res.parts == () and res.rendered == 0


class TestStageContract:
    """R2: the stage contract is narrowed to deadline-aware bounded operations."""

    def test_optional_unbounded_stage_skipped_not_called(self):
        spy = []
        d = _started(200)
        res = run_bounded_stages([("render", lambda: spy.append(1), True)], d)
        assert res.ok is True and res.reason == "completed"
        assert res.skipped == ("render",) and spy == []   # skipped, NEVER called

    def test_required_unbounded_stage_refused_fail_closed(self):
        spy = []
        d = _started(200)
        res = run_bounded_stages([("lock", lambda: spy.append(1))], d)
        assert res.ok is False and res.reason == "unbounded_stage:lock"
        assert res.stopped_at == "lock" and spy == []     # refused, NEVER called

    def test_deadline_aware_stage_receives_shared_deadline(self):
        seen = []
        d = _started(200)
        res = run_bounded_stages([("lock", BoundedStage("lock", lambda dl: seen.append(dl), 8))], d)
        assert res.ok is True and seen == [d]             # the shared deadline object

    def test_blocking_generic_stage_refused_never_called(self):
        # SUPERSEDED BY FIX-2 R4' (Astra c4-final-review case 4): the FIX-1 contract
        # called a deadline-shaped generic callable and reported its late effect
        # honestly. R4' narrows it further: an arbitrary callable is NEVER trusted
        # merely by its signature -- it is refused (required) / skipped (optional)
        # and NEVER executed, so no late effect can occur at all.
        d = AttachDeadline(10).start()                    # real clock, 10 ms budget
        done = []

        def slow(dl):
            time.sleep(0.06)
            done.append(1)

        t0 = time.monotonic()
        res = run_bounded_stages([("render", slow)], d)
        elapsed = time.monotonic() - t0
        assert res.ok is False and res.reason == "unbounded_stage:render"
        assert elapsed < 0.06                            # refused immediately: NOT executed
        assert done == []                                # NEVER called: no late effect


# --- regression 5 (Astra #12): idempotent start + dispatch outside attach latency ---------------

class TestIdempotentStartDispatchOutsideLatency:
    def test_start_twice_idempotent_no_reset(self):
        # REGRESSION 5 REPRO: start() used to reset the origin (hidden reset -> widened bound)
        clock = FakeClock()
        d = AttachDeadline(200, clock=clock)
        d.start()
        clock.advance_ms(100)
        d.start()                            # re-start: MUST NOT reset
        assert d.started is True
        assert d.elapsed_ms() == 100.0       # not 0.0 -- the origin is kept
        assert d.remaining_ms() == 100.0

    def test_run_prefetch_does_not_widen_elapsed_on_restarted_deadline(self):
        # the caller started the deadline and consumed 50 ms; run_prefetch's unconditional
        # start() must be idempotent, so elapsed reflects the WHOLE operation (50 + 10)
        clock = FakeClock()
        d = AttachDeadline(200, clock=clock).start()
        clock.advance_ms(50)
        outcome = run_prefetch(
            PAIRS, hard_cap=10,
            stages=[("lock", BoundedStage("lock", lambda dl: clock.advance_ms(10), 8))],
            deadline=d,
            mandatory_size_tokens=2, assembled_size_tokens=4)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED
        assert outcome.elapsed_ms == pytest.approx(60.0)   # widened-start: would report 10.0

    # FIX-2 R3': the old "dispatch returns a typed decision" test is GONE -- the
    # primitive no longer accepts ANY dispatch/enqueue callback (see
    # TestNoDispatchCallbackInPrimitive below); the nonblocking enqueue is C6/C7 wiring.

    @pytest.mark.parametrize("value,forbidden", [
        ("SENSITIVE-CONTENT-XYZ", "SENSITIVE-CONTENT-XYZ"),
        ({"token": "SECRET"}, "SECRET"),
        (["api-key-ABC"], "api-key-ABC"),
        (b"SECRET-BYTES", "SECRET-BYTES"),
    ])
    def test_invalid_value_logged_without_echoing_content(self, value, forbidden, caplog):
        with caplog.at_level("WARNING"):
            effective, fell_back = coerce_deadline_ms(value)
        assert effective == DEFAULT_ATTACH_DEADLINE_MS and fell_back is True
        assert "attach deadline" in caplog.text
        # the raw arbitrary content is NEVER echoed -- only the type name
        assert forbidden not in caplog.text


# --- FIX-2 R1' (Astra c4-final-review-P1pdf9): a RETURNED failed typed stage result propagates ---

class TestTypedStageResultPropagates:
    """R1': a stage that RETURNS a failed typed outcome of this module (instead of
    raising) must propagate -- the returned result is never ignored: no COMPLETED,
    no provider eligibility on failure."""

    def test_astra_case1_failed_typed_lock_return_no_dispatch(self):
        # REGRESSION REPRO: was COMPLETED with dispatch called because the returned
        # LockAcquireResult(False, 'lock_error:mock', ...) was silently ignored
        d = _started(200)

        def lock(dl):
            return LockAcquireResult(False, "lock_error:mock", 0.0, None)

        outcome = run_prefetch(
            [{"role": "user", "content": "synthetic"}], 10,
            [("lock", BoundedStage("lock", lock, 8))], d,
            mandatory_size_tokens=2, assembled_size_tokens=3)
        assert outcome.kind is not PrefetchOutcomeKind.DISPATCH_ALLOWED
        assert outcome.kind is PrefetchOutcomeKind.MANDATORY_TAIL
        assert outcome.dispatch_allowed is False     # no provider eligibility on failure
        assert outcome.fallback == FALLBACK_MANDATORY_TAIL
        assert "lock_error:mock" in outcome.reason   # typed failure carried
        assert outcome.mandatory == ({"role": "user", "content": "synthetic"},)

    def test_failed_typed_render_result_stops_remaining_stages(self):
        clock = FakeClock()
        d = _started(200, clock)
        ran = []

        def render(dl):
            return ChunkedRenderResult(False, (), 0, "deadline_exceeded")

        res = run_bounded_stages(
            [("render", BoundedStage("render", render, 8)),
             ("lock", BoundedStage("lock", lambda dl: ran.append("lock"), 8))], d)
        assert res.ok is False and res.stopped_at == "render"
        assert res.reason == "stage_result:render:deadline_exceeded"
        assert ran == []                                       # later stage NOT attempted

    def test_failed_nested_stage_run_result_propagates(self):
        d = _started(200)
        res = run_bounded_stages(
            [("render", BoundedStage("render", lambda dl: StageRunResult(
                False, "stage_error:x:ValueError", "x", 1.0), 8))], d)
        assert res.ok is False
        assert res.reason == "stage_result:render:stage_error:x:ValueError"

    def test_successful_typed_results_pass_through(self):
        d = _started(200)
        res = run_bounded_stages([
            ("lock", BoundedStage("lock",
                lambda dl: LockAcquireResult(True, "acquired", 1.0, object()), 8)),
            ("render", BoundedStage("render",
                lambda dl: ChunkedRenderResult(True, ("p",), 1, "completed"), 8)),
        ], d)
        assert res.ok is True and res.reason == "completed"    # success results are not failures


# --- FIX-2 R2' (Astra c4-final-review-P1pdf9): recheck after EVERY chunk incl. the last ----------

class TestChunkedRenderLastChunkExpiry:
    """R2': the deadline is rechecked AFTER every chunk, including the last one -- a
    render that crosses the bound is never reported as completed (no false in-bound
    claim, no late canonical effect reported as success)."""

    def test_astra_case2_final_chunk_expired_not_completed(self):
        # REGRESSION REPRO: was completed=True at ~40 ms with a 5 ms real-clock budget
        d = AttachDeadline(5).start()
        res = run_chunked_render(["synthetic"], d, lambda x: (time.sleep(0.03), x)[1])
        assert res.completed is False
        assert res.reason == "deadline_exceeded"
        assert d.expired()                        # the bound really was crossed

    def test_last_chunk_crossing_budget_typed_not_completed_fake_clock(self):
        # deterministic repro: budget 50 ms, chunks consume 10 + 10 + 40 -- the LAST
        # chunk crosses the bound and must not report completed
        clock = FakeClock()
        d = _started(50, clock)

        def render(x):
            clock.advance_ms(40 if x == "c" else 10)
            return f"part-{x}"

        res = run_chunked_render(["a", "b", "c"], d, render)
        assert res.completed is False
        assert res.reason == "deadline_exceeded"
        assert res.rendered == 3                  # honest record of what ran
        assert res.parts == ("part-a", "part-b", "part-c")

    def test_chunks_within_budget_still_complete(self):
        clock = FakeClock()
        d = _started(200, clock)
        res = run_chunked_render(["a", "b"], d,
                                 lambda x: (clock.advance_ms(10), x)[1])
        assert res.completed is True and res.reason == "completed"
        assert res.parts == ("a", "b") and res.rendered == 2


# --- FIX-2 R3' (Astra c4-final-review-P1pdf9): no arbitrary dispatch callback in the primitive ---

class TestNoDispatchCallbackInPrimitive:
    """R3': the attach primitive performs NO dispatch and invokes NO arbitrary callback
    -- it returns the typed allow/assemble decision. A dispatch callback inside the
    primitive could run unbounded work and report success past the deadline (the Astra
    case-3 counterexample: COMPLETED at ~40 ms with a 5 ms budget). The structural fix:
    no such callback exists in the API; the actual nonblocking enqueue is downstream
    C6/C7 wiring AFTER run_prefetch returns (no prod path is wired here)."""

    def test_astra_case3_decision_returned_without_any_callback(self):
        # the API accepts no dispatch/enqueue callback at all
        params = inspect.signature(run_prefetch).parameters
        assert "dispatch" not in params
        # real clock, 5 ms budget, no stages: the decision path is pure checks --
        # it returns the typed decision well within the bound and reports nothing else
        d = AttachDeadline(5).start()
        outcome = run_prefetch([{"role": "user", "content": "synthetic"}], 10, [], d,
                               mandatory_size_tokens=2, assembled_size_tokens=3)
        assert outcome.kind is PrefetchOutcomeKind.DISPATCH_ALLOWED
        assert outcome.dispatch_allowed is True
        assert outcome.elapsed_ms <= d.deadline_ms        # elapsed <= deadline
        assert outcome.mandatory == ({"role": "user", "content": "synthetic"},)

    def test_legacy_dispatch_callback_is_rejected_not_invoked(self):
        # the old call shape (positional dispatch callback) is a TypeError: the callback
        # is rejected at the API boundary -- it can never be invoked inside the primitive
        spy = []
        with pytest.raises(TypeError):
            run_prefetch([{"role": "user", "content": "synthetic"}], 10, [],
                         _started(200), lambda: (time.sleep(0.03), spy.append(1))[1],
                         mandatory_size_tokens=2, assembled_size_tokens=3)
        assert spy == []

    def test_expired_deadline_never_yields_dispatch_allowed(self):
        # no "COMPLETED" (allow) past the deadline -- fail closed to the mandatory tail
        clock = FakeClock()
        d = AttachDeadline(10, clock=clock).start()
        clock.advance_ms(50)                    # already past the bound before any work
        outcome = run_prefetch(PAIRS, 10, [], d,
                               mandatory_size_tokens=2, assembled_size_tokens=3)
        assert outcome.kind is PrefetchOutcomeKind.MANDATORY_TAIL
        assert outcome.dispatch_allowed is False
        assert outcome.fallback == FALLBACK_MANDATORY_TAIL
        assert outcome.mandatory == PAIRS

    def test_expiry_between_stages_and_decision_fails_closed(self):
        # the last stage consumes exactly the whole budget: the run stops fail-closed
        # and no allow decision is yielded when the deadline no longer holds
        clock = FakeClock()
        d = AttachDeadline(50, clock=clock)
        outcome = run_prefetch(PAIRS, 10,
                               [("lock", BoundedStage("lock", lambda dl: clock.advance_ms(50), 8))], d,
                               mandatory_size_tokens=2, assembled_size_tokens=3)
        assert outcome.kind is PrefetchOutcomeKind.MANDATORY_TAIL
        assert outcome.dispatch_allowed is False


# --- FIX-2 R4' (Astra c4-final-review-P1pdf9): signature is NOT evidence -- typed stages only ----

class TestTypedBoundedStageOnly:
    """R4': an arbitrary positional callable is NEVER trusted merely by its signature
    (a deadline-shaped fn can still block unboundedly -- Python cannot preempt it).
    ONLY explicit :class:`BoundedStage` adapters run; unknown stages are skipped
    (optional) or refused (required) and NEVER called -- no late effect is possible.
    No new threads/queue/preemption is claimed: the bound is the adapter's own
    cooperative checks (real adapters are the C6/C7 gate)."""

    def test_astra_case4_unknown_optional_generic_never_called(self):
        # REGRESSION REPRO: the signature-aware generic fn (sleep 30 ms at a 5 ms
        # budget) WAS executed -- late spy == 1 at ~40 ms
        spy = []
        d = AttachDeadline(5).start()

        def generic(dl):
            time.sleep(0.03)
            spy.append("late")

        r = run_bounded_stages([("render", generic, True)], d)
        assert spy == []                              # NEVER called: no late effect
        assert r.ok is True and r.reason == "completed"
        assert r.skipped == ("render",)               # unknown optional -> skipped

    def test_astra_case4_required_unknown_generic_refused_never_called(self):
        # required + unknown -> refused fail-closed, NEVER called
        spy = []
        d = AttachDeadline(200).start()

        def generic(dl):
            spy.append("called")

        r = run_bounded_stages([("lock", generic)], d)
        assert r.ok is False and r.reason == "unbounded_stage:lock"
        assert r.stopped_at == "lock" and spy == []   # refused, NEVER called

    def test_typed_bounded_stage_runs_and_receives_shared_deadline(self):
        clock = FakeClock()
        d = _started(200, clock)
        seen = []
        r = run_bounded_stages(
            [("lock", BoundedStage("lock", lambda dl: seen.append(dl), 8))], d)
        assert r.ok is True and seen == [d]           # the explicit adapter runs

    def test_generic_callback_beyond_deadline_rejected_not_wrapped(self):
        # C4-R3b rework of the old "generic wrapped work beyond deadline" test
        # (KEPT as a negative control, NOT deleted): the old shape -- an arbitrary
        # generic callback wrapped merely as BoundedStage(fn) and run past the
        # deadline -- is gone at the contract level. A generic callback with no
        # concrete route + finite limit CANNOT be constructed as a BoundedStage
        # (fail-closed ValueError), and as a raw callable it is refused by
        # run_bounded_stages and NEVER called -- no late effect is possible.
        clock = FakeClock()
        d = _started(50, clock)

        def overrunning(dl):
            clock.advance_ms(120)

        # generic callback: no concrete route -> non-constructible as a bounded stage
        with pytest.raises(ValueError):
            BoundedStage("unknown_route", overrunning, 8)
        # raw generic callable at run level: refused fail-closed, NEVER called
        r = run_bounded_stages([("render", overrunning)], d)
        assert r.ok is False and r.reason == "unbounded_stage:render"
        assert clock.t == 0                           # late effect: NEVER happened

    def test_declared_bounded_adapter_overrun_reports_expiry_honestly(self):
        # negative control (no-preemption stance kept): BoundedStage is a typed
        # CONTRACT, NOT preemption -- a declared adapter that ignores its deadline
        # contract still runs to completion, and the run-level check after it
        # reports the actual expiry honestly (no false in-bound claim). The real
        # bound of wired adapters is a C6/C7 acceptance criterion (BoundedStage
        # docstring), NOT a claim of this module.
        clock = FakeClock()
        d = _started(50, clock)

        def overrunning(dl):
            clock.advance_ms(120)

        r = run_bounded_stages(
            [("render", BoundedStage("render", overrunning, 8))], d)
        assert r.ok is False and r.reason == "deadline_exceeded"
        assert r.elapsed_ms >= 50


# --- C4-R3b (Astra №18 review-18): BoundedStage contract -- concrete route + finite limit only ---

class TestBoundedStageContract:
    """R3b: a generic callback "approved" only by type/signature is NOT bounded.
    BoundedStage must declare a concrete local route from the CLOSED set and a finite
    batch/chunk limit; anything else fails closed at construction (non-executable).
    The real adapter boundary is C6/C7 wiring -- acceptance criteria are stated on
    BoundedStage; no preemption / hard bound of arbitrary Python is claimed here."""

    @pytest.mark.parametrize("route", ["", "sqlite", "Lock", "render2", "dispatch",
                                       None, 1, ("lock",), {"lock": True}])
    def test_unknown_route_refused_at_construction(self, route):
        # fail-closed: an unknown route can NEVER become an executable bounded stage
        with pytest.raises(ValueError):
            BoundedStage(route, lambda dl: None, 8)

    @pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, float("nan"),
                                       float("inf"), "8", None, ()])
    def test_non_finite_or_non_positive_limit_refused(self, limit):
        # the batch/chunk limit must be a STRICT finite positive int
        with pytest.raises(ValueError):
            BoundedStage("lock", lambda dl: None, limit)

    def test_closed_route_set_is_the_module_reference_primitives(self):
        # the closed set mirrors the module's concrete bounded primitives -- it is
        # not extensible by an arbitrary caller declaring a new route name
        assert mod.BOUNDED_STAGE_ROUTES == frozenset({"lock", "sqlite_read", "render"})

    def test_concrete_route_with_finite_limit_runs_bounded_semantics(self):
        clock = FakeClock()
        d = _started(200, clock)
        ran = []
        r = run_bounded_stages(
            [("lock", BoundedStage("lock", lambda dl: ran.append("lock"), 1)),
             ("sqlite_read", BoundedStage("sqlite_read", lambda dl: clock.advance_ms(10), 64)),
             ("render", BoundedStage("render", lambda dl: ran.append("render"), 8))], d)
        assert r.ok is True and r.reason == "completed"
        assert ran == ["lock", "render"]              # bounded adapter semantics kept

    def test_route_not_matching_stage_name_is_non_executable(self):
        # a declared route that does not match the stage name is not a known route
        # for that slot: required -> refused fail-closed, NEVER called
        spy = []
        d = _started(200)
        r = run_bounded_stages(
            [("render", BoundedStage("lock", lambda dl: spy.append(1), 8))], d)
        assert r.ok is False and r.reason == "unbounded_stage:render"
        assert r.stopped_at == "render" and spy == []

    def test_route_not_matching_stage_name_optional_skipped(self):
        spy = []
        d = _started(200)
        r = run_bounded_stages(
            [("render", BoundedStage("lock", lambda dl: spy.append(1), 8), True)], d)
        assert r.ok is True and r.reason == "completed"
        assert r.skipped == ("render",) and spy == []


# --- FIX-2 R5' (Astra c4-final-review-P1pdf9): strict progress_cycles, post-read expiry,
#     exclusive read-only contract (no busy_timeout/progress state spill) --------------------------

class _RecordingCursor:
    def __init__(self, fetchone=(0,), fetchall=()):
        self._fetchone = fetchone
        self._fetchall = fetchall
        self.closed = False

    def fetchone(self):
        return self._fetchone

    def fetchall(self):
        return self._fetchall

    def close(self):
        self.closed = True


class _RecordingConn:
    """Duck-typed sqlite connection (NO real DB): records every executed SQL and every
    progress-handler set. ``on_query`` lets a test simulate a read that runs past the
    deadline (e.g. advancing the injected FakeClock while the query executes)."""

    def __init__(self, on_query=None, rows=((1,),), prev_busy_timeout=0):
        self.on_query = on_query
        self.rows = rows
        self.prev_busy_timeout = prev_busy_timeout
        self.executed = []          # every SQL, in order
        self.queries = []           # non-PRAGMA SQL only
        self.handler_sets = []      # recorded (cb, cycles)

    def execute(self, sql, params=()):
        self.executed.append(sql)
        if sql.startswith("PRAGMA"):
            return _RecordingCursor(fetchone=(self.prev_busy_timeout,))
        self.queries.append(sql)
        if self.on_query is not None:
            self.on_query(sql)
        return _RecordingCursor(fetchall=self.rows)

    def set_progress_handler(self, cb, cycles):
        self.handler_sets.append((cb, cycles))


class TestStrictProgressCyclesAndNoStateSpill:
    """R5': ``progress_cycles=0`` DISABLES the SQLite progress handler -- the "bounded"
    read became an unbounded scan (Astra repro: success at ~25 ms with a 5 ms deadline).
    The cycle cap must be a strict finite positive int, REFUSED before the connection
    is touched; a read completing past the bound is failure; busy_timeout/handler state
    never spills onto the live shared connection."""

    SQL = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<300000) "
           "SELECT sum(i) FROM n")

    def test_astra_case5_progress_cycles_zero_rejected_before_db(self):
        # REGRESSION REPRO: progress_cycles=0 -> handler disabled -> query returned
        # success after the 5 ms deadline had expired
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA query_only=ON")
        prev_busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        d = AttachDeadline(5).start()
        t0 = time.monotonic()
        with pytest.raises(ValueError) as ei:
            run_bounded_sqlite_read(conn, self.SQL, deadline=d, progress_cycles=0)
        elapsed = time.monotonic() - t0
        assert "invalid_progress_cycles" in str(ei.value)
        assert elapsed < 0.005                       # refused instantly: no query ran
        # no state spill: busy_timeout untouched on the connection
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == prev_busy
        conn.close()

    @pytest.mark.parametrize("cycles", [0, -1, True, False, "100", 1.5, None,
                                        float("nan"), float("inf"),
                                        2 ** 31, 10 ** 20])   # C4-R3a: above INT_MAX
    def test_invalid_progress_cycles_rejected_before_any_db_access(self, cycles):
        conn = _RecordingConn()
        d = _started(200)
        with pytest.raises(ValueError):
            run_bounded_sqlite_read(conn, "SELECT 1", deadline=d, progress_cycles=cycles)
        assert conn.executed == []                   # NOTHING touched: no pragma, no query
        assert conn.queries == [] and conn.handler_sets == []

    def test_read_completing_past_deadline_is_not_success(self):
        # post-read expiry check: the query "completes" (within handler ticks) but the
        # deadline expired during it -> typed failure, never a returned success
        clock = FakeClock()
        d = _started(50, clock)
        conn = _RecordingConn(on_query=lambda sql: clock.advance_ms(60), rows=((42,),))
        with pytest.raises(BoundedDeadlineExceeded) as ei:
            run_bounded_sqlite_read(conn, "SELECT sum(i) FROM n", deadline=d)
        assert "after_read" in str(ei.value)
        assert conn.queries == ["SELECT sum(i) FROM n"]
        # handler deactivated + busy_timeout restored even on the failure path
        assert conn.handler_sets[-1] == (None, 0)
        assert conn.executed[-1] == "PRAGMA busy_timeout = 0"

    def test_busy_timeout_set_bounded_then_restored_no_spill(self):
        clock = FakeClock()
        d = _started(200, clock)
        clock.advance_ms(80)                         # 120 ms remaining
        conn = _RecordingConn(prev_busy_timeout=0)
        rows = run_bounded_sqlite_read(conn, "SELECT 1", deadline=d)
        assert rows == ((1,),)
        # the bounded SET happened (remaining deadline, never above) ...
        assert "PRAGMA busy_timeout = 120" in conn.executed
        # ... and the previous value was RESTORED: no spill onto the shared connection
        assert conn.executed[-1] == "PRAGMA busy_timeout = 0"
        # handler deactivated: no late effect
        assert conn.handler_sets[-1] == (None, 0)

    def test_busy_timeout_restored_on_real_shared_conn(self, tmp_path):
        # the previous non-zero busy_timeout survives the helper: exclusive read-only
        # contract -- the caller's connection state is exactly as before
        conn = _make_db(tmp_path / "t.db")
        conn.execute("PRAGMA busy_timeout = 1500")
        d = AttachDeadline(200).start()
        rows = run_bounded_sqlite_read(conn, "SELECT x FROM a ORDER BY x", deadline=d)
        assert len(rows) == 10
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 1500  # restored
        conn.close()

    def test_valid_progress_cycles_still_bounded_real_scan(self, tmp_path):
        # the normal bound still works with an explicit positive int cycle cap
        conn = _make_db(tmp_path / "t.db", rows_a=4000, rows_b=4000)
        d = AttachDeadline(15).start()
        with pytest.raises(BoundedDeadlineExceeded):
            run_bounded_sqlite_read(
                conn, "SELECT count(*) FROM a, b WHERE a.x * b.x > 1000000",
                deadline=d, progress_cycles=50)
        assert conn.execute("SELECT 1").fetchone()[0] == 1   # handler deactivated after
        conn.close()


# --- C4-R3a (Astra C3-C4-INDEPENDENT-REVIEW-18): supported progress_cycles upper bound +
#     busy_timeout restore on partial setup failure --------------------------------------------------

class TestC4R3aProgressCyclesBoundAndSetupCleanup:
    """Independent repro (.a0-stand/review-18-YDBlpA/sqlite-parameter-review.log): an
    unsupported POSITIVE progress_cycles (> INT_MAX) passed the R5' validation, then
    raised OverflowError in the progress-handler setup -- which sat OUTSIDE the cleanup
    path, so the bounded busy_timeout leaked onto the connection (repro: 1000 -> 49).
    C4-R3a: the supported range [1, INT_MAX] is enforced BEFORE any DB access, and the
    whole setup runs inside the protected restore path (busy_timeout always restored)."""

    def test_too_large_positive_cycles_rejected_before_db_access_real_conn(self):
        # in-memory SELECT 1 with busy_timeout=1000: the repro value must be a typed
        # rejection and the connection state must be EXACTLY as before
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout = 1000")
        d = AttachDeadline(50).start()
        with pytest.raises(ValueError) as ei:
            run_bounded_sqlite_read(conn, "SELECT 1", deadline=d,
                                    progress_cycles=2 ** 31)
        assert "invalid_progress_cycles" in str(ei.value)
        # busy_timeout UNCHANGED: the bounded value was never set, no state spilled
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 1000
        conn.close()

    def test_bound_itself_accepted_real_in_memory(self):
        # the supported bound itself is a valid positive int: normal read + full restore
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout = 1000")
        d = AttachDeadline(50).start()
        rows = run_bounded_sqlite_read(conn, "SELECT 1", deadline=d,
                                       progress_cycles=mod._MAX_PROGRESS_CYCLES)
        assert rows == [(1,)]
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 1000  # restored
        conn.close()

    def test_handler_setup_failure_restores_busy_timeout_no_spill(self):
        # simulated setup exception (the repro: OverflowError in the handler setup):
        # cleanup must restore busy_timeout to the ORIGINAL value -- state never spills
        conn = _RecordingConn(prev_busy_timeout=1000)

        def boom(cb, cycles):
            raise OverflowError("signed integer is greater than maximum")

        conn.set_progress_handler = boom
        d = _started(50)                          # the bounded SET would use ~50 ms
        with pytest.raises(OverflowError):
            run_bounded_sqlite_read(conn, "SELECT 1", deadline=d)
        # the bounded SET happened ... then cleanup restored the ORIGINAL value last
        assert any(s.startswith("PRAGMA busy_timeout = ") for s in conn.executed)
        assert conn.executed[-1] == "PRAGMA busy_timeout = 1000"
        assert conn.queries == []                 # the query never ran
        assert conn.handler_sets == []            # no handler was ever installed

    def test_handler_deactivation_failure_does_not_block_busy_timeout_restore(self):
        # a failing deactivation must not skip the busy_timeout restore (each cleanup
        # step is protected): the read outcome stands, the connection state is restored
        conn = _RecordingConn(prev_busy_timeout=1000)
        real = conn.set_progress_handler
        installed = {"v": False}

        def flaky(cb, cycles):
            if cb is None:                        # the deactivation call
                raise sqlite3.DatabaseError("simulated deactivation failure")
            installed["v"] = True
            real(cb, cycles)

        conn.set_progress_handler = flaky
        d = _started(50)
        rows = run_bounded_sqlite_read(conn, "SELECT 1", deadline=d)
        assert rows == ((1,),)                    # the read itself succeeded
        assert installed["v"]
        assert conn.executed[-1] == "PRAGMA busy_timeout = 1000"   # restore still ran
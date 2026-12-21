"""SPEC-WEFTCTX-04: dispatch modes of the reranker parts (slot / batch).

Covers: the slot refill inside a round (AC-083-02 — the next part starts as
soon as any global slot frees, without waiting for a "batch"), the batch
barrier between batches of N = reranker_global_max_parallel (AC-083-03 — the
next batch starts only after all parts of the current one finished), the
slicing applied to 422 retry rounds too, the round barrier holding in batch
mode as well (REQ-083-04), and the A6 rule — with global_max_parallel 0 the
mode does not apply and the 0.8.2 wave remains.

The reranker is faked by replacing `R.requests.post` (http://rerank.test);
no network. Helpers come from test_rerank_slots.py (the 0.8.3 per-part
delay extension of `_delayed_post`), the same way test_f1_dedup_loss.py
imports the test_f0_observability helpers.
"""
import threading

import pytest

from weftctx_plugin import router as R

from tests.unit.test_rerank_slots import (BAD, CHARS, _candidates, _delayed_post,
                                          _documents, _router)


@pytest.fixture(autouse=True)
def _clean_memory():
    R._forget_rejections()
    yield
    R._forget_rejections()


def _peak_in_flight(events):
    """The maximum number of parts that overlapped in the recorded events."""
    marks = [(at, 1 if phase == "start" else -1) for phase, ids, at in events]
    marks.sort()
    peak = current = 0
    for _, delta in marks:
        current += delta
        peak = max(peak, current)
    return peak


def _starts_ends(events):
    starts, ends = {}, {}
    for phase, ids, at in events:
        key = ids[0][:4]
        if phase == "start":
            starts[key] = at
        else:
            ends[key] = at
    return starts, ends


# ------------------------------------------- AC-083-02: the slot refill mode


@pytest.mark.parametrize("mode", [None, "slot"])
def test_slot_mode_starts_the_next_part_when_any_slot_frees(monkeypatch, tmp_path, mode):
    events = []
    lock = threading.Lock()
    # A = 0.05 s, B = 1.0 s, C = 0.05 s; three parts of two documents.
    per_part = {"0000": 0.05, "0002": 1.0, "0004": 0.05}
    monkeypatch.setattr(R.requests, "post",
                        _delayed_post(events, lock, per_part=per_part))
    overrides = {} if mode is None else {"reranker_dispatch_mode": mode}
    # mcp_max_parallel 8 >= the part count: the pool queue must not mask the
    # slot behaviour (REQ-083-06); None = the key absent — the default is slot.
    router = _router(tmp_path, limit=2, mcp_max_parallel=8,
                     reranker_max_request_chars=2 * CHARS, **overrides)

    router._rerank("query", _candidates(_documents(6)))

    starts, ends = _starts_ends(events)
    assert len(starts) == 3 and len(ends) == 3
    # AC-083-02: part C (0004, short) starts before part B (0002, 1.0 s) ends.
    assert starts["0004"] < ends["0002"]
    # The slot-start rotation decides which parts take the first slots, so the
    # order-independent invariant: the LAST part to start begins before B ends
    # — a slot freed by a short part refilled inside round 1.
    assert max(starts.values()) < ends["0002"]
    assert _peak_in_flight(events) <= 2   # the machine-wide cap holds


# ----------------------------------------------- AC-083-03: the batch barrier


def test_batch_mode_starts_the_next_batch_only_after_all_parts_finished(monkeypatch, tmp_path):
    events = []
    lock = threading.Lock()
    # Six parts of two documents, uneven delays; N = 2 → three batches:
    # batch 1 = 0000/0002, batch 2 = 0004/0006, batch 3 = 0008/0010.
    per_part = {"0000": 0.30, "0002": 0.05,
                "0004": 0.05, "0006": 0.30,
                "0008": 0.05, "0010": 0.05}
    monkeypatch.setattr(R.requests, "post",
                        _delayed_post(events, lock, per_part=per_part))
    router = _router(tmp_path, limit=2, reranker_dispatch_mode="batch",
                     mcp_max_parallel=8, reranker_max_request_chars=2 * CHARS)

    router._rerank("query", _candidates(_documents(12)))

    starts, ends = _starts_ends(events)
    assert len(starts) == 6 and len(ends) == 6
    # No part of batch 2 starts before ALL parts of batch 1 finished.
    assert min(starts["0004"], starts["0006"]) > max(ends["0000"], ends["0002"])
    # …and the same between batch 3 and batch 2.
    assert min(starts["0008"], starts["0010"]) > max(ends["0004"], ends["0006"])
    assert _peak_in_flight(events) <= 2   # the machine-wide cap holds


def test_batch_mode_slices_422_retry_rounds_too(monkeypatch, tmp_path):
    """The slicing applies to every dispatch() call, 422 rounds included.

    Round 2 sends four single-document parts (two splits of the two rejected
    parts); with N = 2 they go out as two sub-batches of two — the second
    sub-batch only after the first one fully finished.
    """
    events = []
    lock = threading.Lock()
    monkeypatch.setattr(R.requests, "post", _delayed_post(events, lock, delay=0.1))
    documents = _documents(8)
    documents[1] = BAD + "x" * (CHARS - len(BAD))
    documents[5] = BAD + "x" * (CHARS - len(BAD))
    router = _router(tmp_path, limit=2, reranker_dispatch_mode="batch",
                     mcp_max_parallel=8, reranker_max_request_chars=2 * CHARS)

    rows = router._rerank("query", _candidates(documents))

    assert len(rows) == 8                    # no exception, the order is kept
    starts = [at for phase, ids, at in events if phase == "start"]
    # Round 1: four parts of two documents (two of them answer 422), sent as
    # two batches of two; round 2: the four single-document splits, smallest
    # first, sliced into two sub-batches of two (N = 2).
    assert len(starts) == 8
    round1_ends = [at for phase, ids, at in events
                   if phase in ("ok", "fail") and len(ids) == 2]
    round2_starts = [at for phase, ids, at in events
                     if phase == "start" and len(ids) == 1]
    round2_ends = [at for phase, ids, at in events
                   if phase in ("ok", "fail") and len(ids) == 1]
    assert len(round1_ends) == 4 and len(round2_starts) == 4
    assert len(round2_ends) == 4
    # The round barrier: the split starts only after ALL round-1 parts ended.
    assert min(round2_starts) > max(round1_ends)
    # The sub-batch barrier inside round 2 (the dispatch order guarantees
    # start,start,end,end,start,start,end,end): the last two parts started
    # only after the first two parts ended.
    assert min(round2_starts[2:]) > max(round2_ends[:2])


# ------------------------------ REQ-083-04: the round barrier in both modes


def test_the_round_barrier_holds_in_batch_mode_too(monkeypatch, tmp_path):
    """The existing round-barrier test (test_rerank_slots.py) scenario, now
    with dispatch_mode batch: the 422 split still starts only after ALL
    round-1 parts finished (A8 — the round barrier is kept in both modes)."""
    events = []
    lock = threading.Lock()
    monkeypatch.setattr(R.requests, "post", _delayed_post(events, lock))
    router = _router(tmp_path, limit=2, reranker_dispatch_mode="batch",
                     mcp_max_parallel=2, reranker_max_request_chars=2 * CHARS)

    router._rerank("query", _candidates(_documents(4, bad_at=1)))

    first_round_ends = [at for phase, ids, at in events
                        if phase in ("ok", "fail") and len(ids) == 2]
    second_round_starts = [at for phase, ids, at in events
                           if phase == "start" and len(ids) == 1]
    assert len(first_round_ends) == 2
    assert len(second_round_starts) == 2
    assert min(second_round_starts) > max(first_round_ends)


# ------------------------------------------------------- A6: limit 0 wins


def test_zero_limit_ignores_the_batch_mode(monkeypatch, tmp_path):
    """A6: global_max_parallel 0 — the mode does not apply; the 0.8.2 wave
    remains: every part goes out at once, the per-process cap only."""
    events = []
    lock = threading.Lock()
    per_part = {"0000": 0.05, "0002": 1.0, "0004": 0.05}
    monkeypatch.setattr(R.requests, "post",
                        _delayed_post(events, lock, per_part=per_part))
    router = _router(tmp_path, limit=0, reranker_dispatch_mode="batch",
                     mcp_max_parallel=8, reranker_max_request_chars=2 * CHARS)

    router._rerank("query", _candidates(_documents(6)))

    starts, ends = _starts_ends(events)
    assert len(starts) == 3
    # The wave: all three parts are in flight before the slow one ends — no
    # batch barrier, no slot gate (the limit is off).
    assert max(starts.values()) < ends["0002"]
    assert _peak_in_flight(events) > 2
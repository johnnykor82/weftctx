"""SPEC-WEFTCTX-04 REQ-083-12: a partial-200 is a too-large request, not an answer.

An HTTP 200 with an incomplete score set — at least one position of the part
without a score (index coverage, not a count of scores; a same-size answer
with duplicate or out-of-range indexes is invalid, not missing) — splits the
missing documents in half and re-sends them within the same budget as the 422
splits (smallest-first, REJECTION_SPLIT_FOCUS, ``reranker_rejection_retries``,
turn deadline). The missing documents are never zeroed. A single-document part
cannot split — it stays unscored without touching the rejection memory. After
the budget or the deadline runs out the documents come back as ``unscored``:
the tail, one warning with counters, no exception — and the callers' guard
subtracts them instead of raising "incomplete reranker scores". Invalid
answers stay strict in ``rerank_search`` and unchanged in ``_rerank``
(MAJOR-3: no new strict validation there).

The reranker is faked by replacing `R.requests.post`; no network is used
(CON-083-05).
"""
import logging
import time
from types import SimpleNamespace

import pytest

from weftctx_plugin import router as R

ENDPOINT = "http://rerank.test:4000/v1/rerank"
MODEL = "rerank"
CHARS = 2000
MISS = "NOSCORE"    # a document that makes its part answer without a score
BAD = "BADTX"       # a document that makes the part answer with a 422


@pytest.fixture(autouse=True)
def _clean_memory():
    """The rejection memory is process-wide; every test starts empty."""
    R._forget_rejections()
    yield
    R._forget_rejections()


# ------------------------------------------------------------------- helpers


def _score(document):
    # A realistic reranker logit: distinct and outside 0..1 — a part whose
    # scores are all inside that band reads as already normalised (§22.1).
    return 2.0 + int(document[:4]) / 20.0


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _documents(count, marks=None):
    documents = []
    for index in range(count):
        mark = (marks or {}).get(index, "")
        documents.append(f"{index:04d}" + mark + "x" * (CHARS - 4 - len(mark)))
    return documents


def _candidates(documents):
    # A distinct original score per candidate (0.1, 0.2, …): an unscored
    # document must keep its original score — never a zero.
    return [R.RetrievalCandidate(str(index), (index + 1) / 10.0, document, "user_message", "")
            for index, document in enumerate(documents)]


def _router(tmp_path=None, **overrides):
    """A router like test_rerank_capacity.py::_router."""
    router = object.__new__(R.ContextRouter)
    router.config = {
        "reranker_enabled": True,
        "reranker_endpoint": ENDPOINT,
        "reranker_model": "rerank",
        "reranker_doc_chars": CHARS,
        "reranker_replaces_score": True,
        "reranker_top_k": 0,
        # single request, like before the 0.9.0 production defaults (which split
        # long pools into parts); these tests are about score handling, not parts
        "reranker_max_request_chars": 0,
        **overrides,
    }
    router._rerank_spent = 0.0
    if tmp_path is not None:
        folder = tmp_path / "db"
        folder.mkdir(exist_ok=True)
        router.indexer = SimpleNamespace(db_path=str(folder / "plugin.db"))
    return router


def _full_answer(documents):
    return {"results": [{"index": index, "relevance_score": _score(document)}
                        for index, document in enumerate(documents)]}


# ------------------------------- (1) a partial 200 re-sends the missing half


def test_a_partial_200_resends_the_missing_documents_and_everyone_ends_scored(monkeypatch):
    calls = []

    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        # A part of more than one document answers only its first half; a
        # single-document part answers in full (the happy path of the re-send).
        answered = len(documents) // 2 if len(documents) > 1 else len(documents)
        return _Response({"results": [{"index": index, "relevance_score": _score(document)}
                                      for index, document in enumerate(documents[:answered])]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=4 * CHARS)   # one part of four
    documents = _documents(4)

    got = router._rerank("query", _candidates(documents))

    # Round 1 answers positions 0 and 1; round 2 re-sends the two missing
    # documents (as single-document parts, which answer in full).
    assert calls[0] == documents
    assert {part[0] for part in calls[1:]} == {documents[2], documents[3]}
    assert all(len(part) == 1 for part in calls[1:])
    # Every document is scored — nobody got a zero: replaces_score put the
    # reranker's own score on every candidate, in score order.
    assert [c.event_id for c in got] == ["3", "2", "1", "0"]
    assert [c.score for c in got] == [pytest.approx(R._sigmoid(_score(documents[i])))
                                      for i in (3, 2, 1, 0)]


def test_a_short_scores_list_is_a_partial_200_too(monkeypatch):
    calls = []

    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        if len(documents) == 4:
            # Jina-style: the scores list covers only the first two positions.
            return _Response({"scores": [0.9, 0.8]})
        return _Response({"scores": [0.5]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=4 * CHARS)
    documents = _documents(4)

    got = router._rerank("query", _candidates(documents))

    # Positions 2 and 3 were missing — they split (one each) and re-send.
    assert calls[0] == documents
    assert {part[0] for part in calls[1:]} == {documents[2], documents[3]}
    # Scores inside 0..1 stay as they are; nobody kept an original score.
    assert [c.event_id for c in got] == ["0", "1", "2", "3"]
    assert [c.score for c in got] == [0.9, 0.8, 0.5, 0.5]


# ------------------------- (2) a single-document missing part does not split


def test_a_single_document_missing_goes_unscored_without_a_split(monkeypatch, tmp_path, caplog):
    calls = []

    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        if any(MISS in document for document in documents):
            return _Response({"results": []})   # the part answers nothing
        return _Response(_full_answer(documents))

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(tmp_path, reranker_max_request_chars=CHARS)   # one doc per part
    documents = _documents(2, {1: MISS})
    caplog.set_level(logging.WARNING)

    got = router._rerank("query", _candidates(documents))

    # The single-document part cannot split (one half would be empty): no
    # re-send at all, and the rejection memory is never touched.
    assert len(calls) == 2
    assert all(len(part) == 1 for part in calls)
    assert not (tmp_path / "db" / "reranker-rejected.txt").exists()
    assert R._rejection_count() == 0
    assert not R._rejection_known(ENDPOINT, MODEL, documents[1])
    # The scored document leads; the unscored one sinks to the tail keeping
    # its original score (0.2) — no zero was assigned.
    assert [c.event_id for c in got] == ["0", "1"]
    assert got[0].score == pytest.approx(R._sigmoid(_score(documents[0])))
    assert got[1].score == pytest.approx(0.2)
    assert any("1 of 2 documents left without a score" in record.getMessage()
               for record in caplog.records)


# ------------------- (3) budget / deadline exhaustion → unscored in the tail


def _always_partial_post(calls, delay=0.0):
    """Answers only position 0 of every part — every part stays partial."""
    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        if delay:
            time.sleep(delay)
        return _Response({"results": [{"index": 0, "relevance_score": _score(documents[0])}]})

    return post


def test_exhausted_budget_leaves_the_missing_documents_unscored_in_the_tail(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(R.requests, "post", _always_partial_post(calls))
    router = _router(reranker_max_request_chars=6 * CHARS, reranker_rejection_retries=2)
    documents = _documents(6)
    caplog.set_level(logging.WARNING)

    got = router._rerank("query", _candidates(documents))

    # Round 1: the part of six answers position 0; the five missing split.
    # Round 2: the budget (2, extra counts the requests after the first round)
    # allows both halves — documents 4 and 1 answer, 2, 3 and 5 stay missing.
    # Round 3: no budget left → the rest ends unscored. No exception escapes
    # and nothing is remembered.
    assert len(calls) == 3
    assert [c.event_id for c in got[:3]] == ["4", "1", "0"]       # the scored head
    assert [c.event_id for c in got[3:]] == ["5", "3", "2"]       # unscored tail
    assert {c.event_id: c.score for c in got[3:]} == {
        "5": pytest.approx(0.6), "3": pytest.approx(0.4),
        "2": pytest.approx(0.3)}                                 # original scores
    assert R._rejection_count() == 0
    assert any("3 of 6 documents left without a score" in record.getMessage()
               for record in caplog.records)


def test_an_elapsed_deadline_ends_the_same_way_in_the_tail(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(R.requests, "post", _always_partial_post(calls, delay=0.08))
    router = _router(reranker_max_request_chars=6 * CHARS, reranker_turn_budget_seconds=0.05)
    documents = _documents(6)
    caplog.set_level(logging.WARNING)

    got = router._rerank("query", _candidates(documents))

    # Round 1 outlives the turn deadline; round 2 never goes out — the pending
    # missing documents end unscored, exactly like a budget exhaustion.
    assert len(calls) == 1
    assert [c.event_id for c in got[:1]] == ["0"]
    assert sorted(c.event_id for c in got[1:]) == ["1", "2", "3", "4", "5"]
    assert any("5 of 6 documents left without a score" in record.getMessage()
               for record in caplog.records)


def test_exhausted_budget_sinks_the_unscored_rows_in_rerank_search(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(R.requests, "post", _always_partial_post(calls))
    router = _router(reranker_rejection_retries=2)
    documents = _documents(6)
    rows = [{"event_id": str(n), "content": documents[n], "similarity": 0.8} for n in range(6)]
    caplog.set_level(logging.WARNING)

    out = router.rerank_search("query", rows)

    # The guard subtracts unscored — no "incomplete reranker scores": the
    # scored rows lead with their rerank_score, the unscored rows sink to the
    # tail unmarked, and no exception escaped (the fused order would carry no
    # rerank_score at all).
    assert [r["event_id"] for r in out[:3]] == ["4", "1", "0"]
    assert sorted(r["event_id"] for r in out[3:]) == ["2", "3", "5"]
    assert all("rerank_score" in r for r in out[:3])
    assert all("rerank_score" not in r for r in out[3:])
    assert R._rejection_count() == 0
    assert any("3 of 6 documents left without a score" in record.getMessage()
               for record in caplog.records)


def test_exhausted_budget_keeps_unscored_off_zero_in_relevance_mode(monkeypatch, caplog):
    # The same budget exhaustion with ``reranker_replaces_score: False``
    # (review MINOR-3): the scored head is normalized to 0..1 (all scores
    # equal here → rel 1.0); the unscored documents join the tail *after*
    # the zeroing of `rest`, so they keep their original scores — no silent
    # rel=0.0 — and `_tail_below_head` leaves them alone when the tail
    # already sits below the head (no rescale needed here).
    calls = []

    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        # Every partial answer scores only position 0, always the same logit.
        return _Response({"results": [{"index": 0, "relevance_score": 3.0}]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=6 * CHARS, reranker_rejection_retries=2,
                     reranker_replaces_score=False)
    documents = _documents(6)
    caplog.set_level(logging.WARNING)

    got = router._rerank("query", _candidates(documents))

    # Round 1: the part of six answers doc 0; the five missing split. Round 2
    # (budget 2) answers docs 1 and 4; round 3 has no budget → docs 2, 3 and
    # 5 end unscored, like the replaces_score=True case.
    assert len(calls) == 3
    # The normalized scored head leads, ties in event_id order.
    assert [c.event_id for c in got[:3]] == ["0", "1", "4"]
    assert all(c.score == pytest.approx(1.0) for c in got[:3])
    # The unscored tail keeps its original scores (0.6, 0.4, 0.3), in their
    # original order, strictly below the head — none was zeroed, none mixes
    # into the scored part, and no rescale applied (top_rest 0.6 < floor 1.0).
    assert [c.event_id for c in got[3:]] == ["5", "3", "2"]
    assert {c.event_id: c.score for c in got[3:]} == {
        "5": pytest.approx(0.6), "3": pytest.approx(0.4),
        "2": pytest.approx(0.3)}
    assert R._rejection_count() == 0
    assert any("3 of 6 documents left without a score" in record.getMessage()
               for record in caplog.records)


# --------------------- (4) invalid stays strict / unchanged (MAJOR-3)


@pytest.mark.parametrize("results", [
    [{"index": 0, "relevance_score": float("nan")}, {"index": 1, "relevance_score": 0.5}],
    [{"index": 0, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.5}],
    [{"index": 5, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.5}],
])
def test_invalid_answers_stay_strict_in_rerank_search(monkeypatch, results):
    # A same-size answer with a bad value or index is invalid, not partial:
    # nothing is re-sent, the ValueError falls back to the fused order — as
    # before REQ-083-12.
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"]["documents"])
        return _Response({"results": results})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router()
    rows = [{"event_id": "a", "content": "a", "similarity": 0.8},
            {"event_id": "b", "content": "b", "similarity": 0.7}]

    assert router.rerank_search("query", rows) == rows
    assert len(calls) == 1


def test_rerank_keeps_its_lenient_handling_of_invalid_answers(monkeypatch):
    # No new strict validation in _rerank (scope limit of REQ-083-12): an
    # out-of-range index is silently skipped, the rest scores as before.
    def post(url, **kwargs):
        return _Response({"results": [{"index": 5, "relevance_score": 0.9},
                                      {"index": 0, "relevance_score": 0.4}]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router()
    candidates = _candidates(["aaaa", "bbbb"])

    got = router._rerank("query", candidates)

    assert len(got) == 2
    by_id = {c.event_id: c for c in got}
    assert by_id["0"].score == pytest.approx(0.4)     # the valid entry scored
    assert by_id["1"].score == pytest.approx(0.2)     # skipped: old score stays


# ------------------- (5) a mixed pass: partial-200 and 422 share the budget


def test_a_mixed_pass_shares_the_budget_between_partial_200_and_422(monkeypatch):
    calls = []

    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        if any(BAD in document for document in documents):
            error = R.requests.HTTPError("422 Client Error")
            error.response = SimpleNamespace(status_code=422)
            raise error
        if any(MISS in document for document in documents):
            # Partial-200: only position 0 of the part is answered.
            return _Response({"results": [{"index": 0, "relevance_score": _score(documents[0])}]})
        return _Response(_full_answer(documents))

    monkeypatch.setattr(R.requests, "post", post)
    documents = _documents(8, {3: BAD, 6: MISS})
    router = _router(reranker_max_request_chars=2 * CHARS, reranker_rejection_retries=40)

    got = router._rerank("query", _candidates(documents))

    # Round 1: four parts — the BAD part answers 422 and splits, the MISS part
    # answers partial and re-sends its missing document. Round 2 (budget 40,
    # far more than enough): the 422 single and the missing single both go —
    # neither category pushes the other out.
    assert len(calls) == 7
    assert {part[0] for part in calls[4:]} == {documents[2], documents[3], documents[7]}
    # Requests of both categories: the partial part and its re-send of the
    # missing document; the 422 part and its single-document split.
    partial_calls = [part for part in calls
                     if any(MISS in document for document in part) or part == [documents[7]]]
    bad_calls = [part for part in calls if any(BAD in document for document in part)]
    assert len(partial_calls) == 2 and len(bad_calls) == 2
    # The 422 single is remembered; the missing document never touches memory.
    assert R._rejection_count() == 1
    assert R._rejection_known(ENDPOINT, MODEL, documents[3])
    assert not R._rejection_known(ENDPOINT, MODEL, documents[6])
    # Everything is scored except the remembered rejection, which sinks.
    assert [c.event_id for c in got] == ["7", "6", "5", "4", "2", "1", "0", "3"]
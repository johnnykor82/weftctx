"""SPEC-WEFTCTX-04 REQ-083-11: capacity errors go to the splitting handler.

A 408/409/500 or a transport timeout is the server's state, not a property of
the text: the part splits in two halves and retries within the same budget as
the 422 splits, rejection memory is never touched, and a single-document part
cannot split — it stays unresolved. Non-capacity errors (ConnectionError and
friends) keep failing the whole batch (test_reranker_parts.py, unchanged).

The reranker is faked by replacing `R.requests.post`; no network is used
(CON-083-05). The 500 with an oMLX body is synthetic — the real client never
sees the body, `raise_for_status` carries status and URL only.
"""
import logging
from types import SimpleNamespace

import pytest

from weftctx_plugin import router as R

ENDPOINT = "http://rerank.test:4000/v1/rerank"
MODEL = "rerank"
CHARS = 2000
MARK = "CAPFAIL"    # a document that makes the part answer with a capacity error
BAD = "BADTX"       # a document that makes the part answer with a 422
OOM_BODY = ("[METAL] Command buffer execution failed: Insufficient Memory "
            "(00000008:00000000).")
BODIES = {408: "Request Timeout",
          409: ("Model 'Qwen3-Reranker-0.6B-MLX-4bit' is busy; cannot start work "
                "while unload is pending until active requests finish or are aborted"),
          500: OOM_BODY}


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
    return [R.RetrievalCandidate(str(index), 0.0, document, "user_message", "")
            for index, document in enumerate(documents)]


def _router(tmp_path=None, **overrides):
    """A router like test_reranker_parts.py::_router, plus the `router.indexer`
    replacement of test_reranker_rejections.py::_db_router when tmp_path is
    given — the slot/rejection files are derived from `db_path`."""
    router = object.__new__(R.ContextRouter)
    router.config = {
        "reranker_enabled": True,
        "reranker_endpoint": ENDPOINT,
        "reranker_model": "rerank",
        "reranker_doc_chars": CHARS,
        "reranker_replaces_score": True,
        "reranker_top_k": 0,
        **overrides,
    }
    router._rerank_spent = 0.0
    if tmp_path is not None:
        folder = tmp_path / "db"
        folder.mkdir(exist_ok=True)
        router.indexer = SimpleNamespace(db_path=str(folder / "plugin.db"))
    return router


def _http_error(status, body=None):
    """An HTTPError as `raise_for_status` produces it: status, URL — and the
    body only in the synthetic tests that attach one."""
    error = R.requests.HTTPError(f"{status} Server Error: {ENDPOINT}")
    response = SimpleNamespace(status_code=status)
    if body is not None:
        response.text = body
    error.response = response
    return error


def _capacity_failure(kind):
    """Raise the fake capacity error of one kind: "408"/"409"/"500"/"timeout"."""
    if kind == "timeout":
        raise R.requests.ReadTimeout("read timed out")   # no response at all
    raise _http_error(int(kind), BODIES[int(kind)])


def _scoring_post(calls, failing=None, fail_times=None):
    """Scores every part; parts matching `failing(marker)` raise the capacity
    error. ``fail_times`` caps how many of those requests fail (a transient
    outage); None means they always fail."""
    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        if failing and failing(documents):
            if fail_times is None or fail_times[0] > 0:
                if fail_times is not None:
                    fail_times[0] -= 1
                _capacity_failure(post.kind)
        return _Response({"results": [{"index": index, "relevance_score": _score(document)}
                                      for index, document in enumerate(documents)]})

    return post


# ------------------------------------------- the predicate (health.py)


def test_the_capacity_predicate_covers_statuses_and_timeouts_only():
    H = R.health
    assert H.CAPACITY_STATUSES == frozenset({408, 409, 500})
    for status in (408, 409, 500):
        assert H.is_capacity_error(_http_error(status))
    # A transport timeout arrives without an answer: `requests.post` raises it
    # before any response exists (verified: `.response` is None, not missing).
    assert H.is_capacity_error(R.requests.ReadTimeout("read timed out"))
    assert H.is_capacity_error(R.requests.ConnectTimeout("connect timed out"))
    for status in (400, 404, 413, 422):
        assert not H.is_capacity_error(_http_error(status))
    assert not H.is_capacity_error(R.requests.ConnectionError("connection refused"))
    assert not H.is_capacity_error(RuntimeError("boom"))


# ------------------------------- (a) a 500 with the oMLX body splits and retries


def test_a_500_with_an_oom_body_splits_the_part_and_the_retry_scores(monkeypatch, caplog):
    calls = []
    fail_times = [1]   # the outage is transient: the retry of the part scores
    post = _scoring_post(calls, lambda documents: any(MARK in document for document in documents),
                         fail_times)
    post.kind = "500"
    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=2 * CHARS)
    caplog.set_level(logging.WARNING)

    got = [row.event_id for row in router._rerank("query", _candidates(_documents(4, {1: MARK})))]

    # Round 1: two parts of two; the part holding MARK answers the 500 and
    # splits. Round 2 sends both halves; the retried MARK scores, so every
    # document is scored and the order is by score.
    assert len(calls) == 4
    assert sorted(len(part) for part in calls) == [1, 1, 2, 2]
    assert got == ["3", "2", "1", "0"]
    assert R._rejection_count() == 0
    # One diagnostic line: status + the (truncated) body fragment.
    assert any("capacity error" in record.getMessage() and "Insufficient Memory" in record.getMessage()
               for record in caplog.records)


# ------------------------- (b)(c)(d) 408 / 409 / timeout split; single doc degrades


@pytest.mark.parametrize("kind", ["408", "409", "timeout"])
def test_a_capacity_error_splits_the_part_and_the_single_document_stays_unresolved(monkeypatch, kind):
    calls = []
    post = _scoring_post(calls, lambda documents: any(MARK in document for document in documents))
    post.kind = kind
    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=2 * CHARS)

    got = [row.event_id for row in router._rerank("query", _candidates(_documents(4, {1: MARK})))]

    # Round 1: two parts; the MARK part fails and splits. Round 2: the clean
    # half scores, the MARK half is a single document — it cannot split and
    # stays unresolved, so the pass keeps its order. Nothing is remembered.
    assert len(calls) == 4
    assert got == ["0", "1", "2", "3"]
    assert R._rejection_count() == 0
    entry = router._service_health().snapshot().get("reranker|" + ENDPOINT, {})
    assert entry.get("failures", 0) == 0     # the answered parts close the breaker


# ------------------------------------------------------------- (e) budget cap


def test_exhausted_budget_leaves_every_document_unresolved_without_raising(monkeypatch):
    calls = []
    post = _scoring_post(calls, lambda documents: True)
    post.kind = "500"
    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=2 * CHARS, reranker_rejection_retries=2)

    got = [row.event_id for row in router._rerank("query", _candidates(_documents(6)))]

    # Round 1: three parts, all fail → six single-document halves. Round 2:
    # the budget (2) allows two of them — both stay unresolved. Round 3: no
    # budget left → the rest stays unresolved too. No exception escapes.
    assert len(calls) == 5
    assert got == [str(index) for index in range(6)]
    assert R._rejection_count() == 0
    # No part answered at all: the callers keep the order and touch no breaker.
    assert "reranker|" + ENDPOINT not in router._service_health().snapshot()


# --------------------------------------------- (f) rejection memory untouched


def test_capacity_failures_never_touch_the_rejection_file(monkeypatch, tmp_path):
    calls = []
    post = _scoring_post(calls, lambda documents: any(MARK in document for document in documents))
    post.kind = "500"
    monkeypatch.setattr(R.requests, "post", post)
    router = _router(tmp_path, reranker_max_request_chars=2 * CHARS)
    rejected_path = tmp_path / "db" / "reranker-rejected.txt"

    documents = _documents(4, {1: MARK})
    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    # The single-document capacity failure (document 1) goes to unresolved
    # without `_remember_rejection`: the file is never created, and the texts
    # are not known afterwards.
    assert got == ["0", "1", "2", "3"]
    assert not rejected_path.exists()
    assert R._rejection_count() == 0
    assert not R._rejection_known(ENDPOINT, MODEL, documents[1])


# ------------------------------------------- (h) both dispatch modes


@pytest.mark.parametrize("mode", ["slot", "batch"])
def test_the_capacity_branch_works_in_both_dispatch_modes(monkeypatch, tmp_path, mode):
    calls = []
    post = _scoring_post(calls, lambda documents: any(MARK in document for document in documents))
    post.kind = "409"   # "model busy" — the retry value of the branch
    monkeypatch.setattr(R.requests, "post", post)
    router = _router(tmp_path, reranker_max_request_chars=2 * CHARS,
                     reranker_dispatch_mode=mode, reranker_global_max_parallel=2)

    got = [row.event_id for row in router._rerank("query", _candidates(_documents(4, {1: MARK})))]

    # Same splitting and same degradation in both modes: dispatch_mode groups
    # the sends, the capacity branch sits in the round loop above it.
    assert len(calls) == 4
    assert got == ["0", "1", "2", "3"]
    assert R._rejection_count() == 0


# ------------------------------------- (i) a mixed pass: 422 and capacity share


def test_a_mixed_pass_shares_the_budget_between_422_and_capacity_parts(monkeypatch):
    calls = []

    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(documents)
        if any(BAD in document for document in documents):
            raise _http_error(422)
        if any(MARK in document for document in documents):
            raise _http_error(500, OOM_BODY)
        return _Response({"results": [{"index": index, "relevance_score": _score(document)}
                                      for index, document in enumerate(documents)]})

    monkeypatch.setattr(R.requests, "post", post)
    documents = _documents(16, {2: BAD, 6: MARK, 8: BAD, 10: MARK})
    router = _router(reranker_max_request_chars=2 * CHARS, reranker_rejection_retries=40)

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    # Round 1: eight parts; the two 422 parts and the two capacity parts split.
    # Round 2: the budget and the smallest-first focus take four of the eight
    # singles — [2], [3], [6], [7]: the 422 and capacity waves interleave,
    # neither category pushes the other out. Round 3 takes the rest.
    assert len(calls) == 16
    assert {part[0] for part in calls[8:12]} == {documents[2], documents[3],
                                                  documents[6], documents[7]}
    bad_calls = [part for part in calls if any(BAD in document for document in part)]
    mark_calls = [part for part in calls if any(MARK in document for document in part)]
    assert len(bad_calls) == 4 and len(mark_calls) == 4
    # The 422 singles are remembered, the capacity singles are not.
    assert R._rejection_count() == 2
    assert R._rejection_known(ENDPOINT, MODEL, documents[2])
    assert not R._rejection_known(ENDPOINT, MODEL, documents[6])
    # Documents 6 and 10 are unresolved: the pass keeps its order and only the
    # proven rejections sink to the end.
    assert got == ([str(index) for index in range(16) if index not in {2, 8}] + ["2", "8"])
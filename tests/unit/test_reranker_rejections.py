"""§22: the reranker's safety filter rejects some real texts from memory with a
422; such a part is split automatically, and only those documents stay unscored.

§22.1: an unresolved document is no longer demoted — the whole pool keeps its
order without the reranker, only proven rejections sink; known texts are
dropped before every round; the memory is shared through a file next to the
database.

The reranker is faked: a request holding a document with the BAD marker gets a
422, every other request scores each document from its own content.
"""
import os
from types import SimpleNamespace

import pytest

from weftctx_plugin import router as R

ENDPOINT = "http://rerank.rejections.test:4000/v1/rerank"
MODEL = "rerank"
CHARS = 2000
COUNT = 300
BAD = "BAD"


@pytest.fixture(autouse=True)
def _clean_memory():
    """The rejection memory is process-wide; every test starts empty."""
    R._forget_rejections()
    yield
    R._forget_rejections()


def _document(index, bad):
    marker = BAD if index in bad else "xxx"
    return f"{index:04d}" + marker + "y" * (CHARS - 7)


def _documents(bad=()):
    return [_document(index, bad) for index in range(COUNT)]


def _score(document):
    # A realistic reranker logit: distinct, and outside 0..1 — §22.1 reads a
    # part whose scores are all inside that band as already normalised.
    return 2.0 + int(document[:4]) / 20.0


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _Refusal:
    """A status-code-only answer, as `raise_for_status` sees it."""

    def __init__(self, status_code):
        self.status_code = status_code

    def raise_for_status(self):
        error = R.requests.HTTPError(f"{self.status_code} input rejected by content safety screening")
        error.response = self
        raise error


def _fake_post(calls, clock=None, outage=None):
    """422 for a request holding a BAD document; scores from each content.

    ``clock`` is a one-item list used as a virtual `time.monotonic`: every
    request costs 0.1 s of it, so deadlines are checked without real waits.
    """
    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        calls.append(kwargs["json"])
        if clock is not None:
            clock[0] += 0.1
        if outage == "timeout":
            raise R.requests.Timeout("read timed out")
        if any(BAD in document for document in documents):
            return _Refusal(500 if outage == "http500" else 422)
        return _Response({"results": [{"index": index, "relevance_score": _score(document)}
                                      for index, document in enumerate(documents)]})

    return post


def _router(**overrides):
    router = object.__new__(R.ContextRouter)
    router.config = {
        "reranker_enabled": True,
        "reranker_endpoint": ENDPOINT,
        "reranker_model": MODEL,
        "reranker_doc_chars": CHARS,
        "reranker_max_request_chars": 100000,
        "reranker_replaces_score": True,
        "reranker_top_k": 0,
        "reranker_turn_budget_seconds": 60,
        "reranker_search_pool": COUNT,
        **overrides,
    }
    router._rerank_spent = 0.0
    return router


def _candidates(documents):
    return [R.RetrievalCandidate(str(index), 0.0, document, "user_message", "")
            for index, document in enumerate(documents)]


def _rows(documents):
    return [{"event_id": str(index), "content": document}
            for index, document in enumerate(documents)]


def _expected(documents, bad):
    """Scored documents by score, then the rejected ones in their own order.

    The rejected tail is sorted by `event_id` as the router sorts it (strings,
    so "10" comes before "5").
    """
    scored = [index for index in range(len(documents)) if index not in bad]
    return ([str(index) for index in sorted(scored, key=lambda index: -_score(documents[index]))]
            + sorted(str(index) for index in bad))


def _containing_bad(calls):
    return [payload for payload in calls
            if any(BAD in document for document in payload["documents"])]


# ------------------------------------------------- two bad documents, two parts


@pytest.mark.parametrize("api", ["rerank", "search"])
def test_two_bad_documents_are_found_and_sink_below_the_rest(monkeypatch, api):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({10, 160})
    bad = {10, 160}
    router = _router(reranker_rejection_retries=40)

    if api == "rerank":
        got = [row.event_id for row in router._rerank("query", _candidates(documents))]
    else:
        got = [row["event_id"] for row in router.rerank_search("query", _rows(documents))]

    assert got == _expected(documents, bad)
    # Six first-round parts, then six split rounds of four requests: 50 → 25 →
    # 13 → 7 → 4 → 2 → 1 documents, two branches in parallel.
    assert len(calls) == 6 + 24
    assert _containing_bad(calls)
    entry = router._service_health().snapshot().get("reranker|" + ENDPOINT, {})
    assert entry.get("failures", 0) == 0


def test_a_second_search_does_not_send_the_rejected_documents_again(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({10, 160})
    router = _router(reranker_rejection_retries=40)

    router._rerank("query", _candidates(documents))
    assert len(calls) == 6 + 24
    calls.clear()

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    assert got == _expected(documents, {10, 160})
    assert len(calls) == 6
    assert not _containing_bad(calls)
    assert R._rejection_count() == 2


# --------------------------------------------------------- limits and splits


def test_one_bad_document_among_fifty_costs_twelve_extra_requests(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({0})[:50]
    router = _router()

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    # The rejected part always falls into the larger half: 50 → 25 → 13 → 7 →
    # 4 → 2 → 1 documents, two requests per split — twelve extra.
    assert got == _expected(documents, {0})
    assert len(calls) == 1 + 12
    assert R._rejection_count() == 1


def test_the_retry_limit_keeps_the_order_and_remembers_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({40})[:50]
    router = _router(reranker_rejection_retries=2)

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    # One first request, then exactly two halves; the rejected half (25..49)
    # would need four more, so it stays unresolved. §22.1: the pool keeps its
    # order without the reranker, and nothing is remembered.
    assert len(calls) == 3
    assert got == [str(index) for index in range(50)]
    assert not R._rejection_known(ENDPOINT, MODEL, documents[40])


def test_zero_retries_keeps_the_order_without_a_reranker(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({120})
    router = _router(reranker_rejection_retries=0)

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    assert len(calls) == 6
    assert got == [str(index) for index in range(COUNT)]
    assert R._rejection_count() == 0


# ------------------------------------------------------------------- failures


@pytest.mark.parametrize("outage", ["http500", "timeout"])
def test_a_5xx_or_a_timeout_splits_within_the_budget_and_never_remembers(monkeypatch, outage):
    # SPEC-WEFTCTX-04 REQ-083-11: a 5xx or a transport timeout is the server's
    # state, not a property of the text — it triggers the splitting round like
    # a 422 does, and rejection memory stays untouched.
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls, outage=outage))
    documents = _documents({10})
    router = _router()

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    # Degradation keeps the order; no exception escapes; nothing remembered.
    assert got == [str(index) for index in range(COUNT)]
    assert R._rejection_count() == 0
    entry = router._service_health().snapshot().get("reranker|" + ENDPOINT, {})
    if outage == "http500":
        # The BAD part is isolated down to its single document (50 → 25 → 13 →
        # 7 → 4 → 2 → 1), which cannot split and stays unresolved; the other
        # five parts score, so the breaker sees a success and no failure.
        assert len(calls) == 18
        assert entry.get("failures", 0) == 0
        assert entry.get("last_ok_at", 0.0) > 0.0
        assert not R._rejection_known(ENDPOINT, MODEL, documents[10])
    else:
        # Every request times out: the budget (32 extra requests) caps the
        # splitting, the whole pool stays unresolved and the breaker is
        # untouched — no parts answered at all.
        assert len(calls) == 38
        assert "reranker|" + ENDPOINT not in router._service_health().snapshot()


def test_every_document_rejected_keeps_the_order_and_touches_no_breaker(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents(set(range(COUNT)))
    router = _router()

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    assert got == [str(index) for index in range(COUNT)]
    assert "reranker|" + ENDPOINT not in router._service_health().snapshot()


# -------------------------------------------------------------------- deadline


def test_the_budget_stops_the_splitting(monkeypatch):
    calls = []
    clock = [0.0]
    monkeypatch.setattr(R.requests, "post", _fake_post(calls, clock=clock))
    monkeypatch.setattr(R.time, "monotonic", lambda: clock[0])
    documents = _documents({40})[:50]
    router = _router(reranker_turn_budget_seconds=0.25)

    got = [row.event_id for row in router._rerank("query", _candidates(documents))]

    # Each request costs 0.1 s: the part, then its two halves, and the next
    # round would start at 0.3 s — past the 0.25 s deadline.
    assert clock[0] == pytest.approx(0.3)
    assert len(calls) == 3
    assert got == [str(index) for index in range(50)]
    assert R._rejection_count() == 0


# ---------------------------------------------------- placement below the head


@pytest.mark.parametrize("replaces", [True, False])
def test_unscored_candidates_end_below_every_scored_one(monkeypatch, replaces):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({5, 11, 17})[:20]
    bad = {5, 11, 17}
    router = _router(reranker_replaces_score=replaces, reranker_rejection_retries=200)

    result = router._rerank("query", _candidates(documents))

    ids = [row.event_id for row in result]
    assert {int(index) for index in ids[-3:]} == bad
    assert all(int(index) not in bad for index in ids[:-3])


def test_a_search_with_unresolved_documents_keeps_the_fused_order(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({120})
    router = _router(reranker_rejection_retries=0)

    rows = router.rerank_search("query", _rows(documents))

    # §22.1: the scores of this pass are dropped, so no row gets a rerank_score
    # and the pool is exactly as the search fused it.
    assert [row["event_id"] for row in rows] == [str(index) for index in range(COUNT)]
    assert all("rerank_score" not in row for row in rows)


# ---------------------------------------------------------------- the memory


def test_the_memory_holds_at_most_two_thousand_documents():
    for index in range(R.REJECTION_MEMORY_SIZE + 1):
        R._remember_rejection(ENDPOINT, MODEL, f"document {index}")

    assert R._rejection_count() == R.REJECTION_MEMORY_SIZE
    assert not R._rejection_known(ENDPOINT, MODEL, "document 0")
    assert R._rejection_known(ENDPOINT, MODEL, f"document {R.REJECTION_MEMORY_SIZE}")


# ------------------------------------------------- §22.1: unresolved documents


@pytest.mark.parametrize("replaces", [True, False])
@pytest.mark.parametrize("api", ["rerank", "search"])
def test_unresolved_documents_keep_the_order_and_only_rejections_sink(
        monkeypatch, api, replaces):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({10, 40})[:60]
    # 10 is known before the call: it costs nothing and is proven rejected.
    R._remember_rejection(ENDPOINT, MODEL, documents[10])
    router = _router(reranker_rejection_retries=0, reranker_replaces_score=replaces)

    if api == "rerank":
        candidates = [R.RetrievalCandidate(str(index), 1.0 - index / 100, document,
                                           "user_message", "")
                      for index, document in enumerate(documents)]
        result = router._rerank("query", candidates)
        got = [row.event_id for row in result]
        # §22.1: the candidates before the rejected one keep their own scores.
        assert [row.score for row in result[:-1]] == [1.0 - index / 100
                                                     for index in range(60) if index != 10]
    else:
        rows = router.rerank_search("query", _rows(documents))
        got = [row["event_id"] for row in rows]
        assert all("rerank_score" not in row for row in rows)

    # §22.1: 40 is unresolved, so no scores are used at all — the pool keeps
    # its fused order and only the proven rejection goes to the very bottom.
    assert got == [str(index) for index in range(60) if index != 10] + ["10"]
    assert len(calls) == 2      # the part with 40, split once; 10 is not sent
    entry = router._service_health().snapshot().get("reranker|" + ENDPOINT, {})
    assert entry.get("failures", 0) == 0


# ------------------------------------------------------ §22.1: copies of a text


@pytest.mark.parametrize("api", ["rerank", "search"])
def test_copies_of_one_rejected_text_cost_no_requests_of_their_own(monkeypatch, api):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents()[:50]
    shared = _document(0, {0})
    for index in range(0, 9):
        documents[index] = shared
    bad = set(range(0, 9))
    router = _router()

    if api == "rerank":
        got = [row.event_id for row in router._rerank("query", _candidates(documents))]
    else:
        got = [row["event_id"] for row in router.rerank_search("query", _rows(documents))]

    assert got == _expected(documents, bad)
    # One bad text among fifty costs 13 requests. Nine separate rejections
    # would cost a search each (~117); the nine copies share one — only the
    # wider rejected region adds a few probes of its own (17 here).
    assert len(calls) <= 17
    assert R._rejection_count() == 1


# --------------------------------------------- §22.1: work is kept between calls


def _clustered_documents():
    """Thirty rejected records as three texts of ten copies, in clusters."""
    documents = _documents()
    bad = set()
    for first in (10, 25, 40):
        shared = _document(first, {first})
        for index in range(first, first + 10):
            documents[index] = shared
            bad.add(index)
    return documents, bad


def test_several_calls_in_a_row_eventually_rerank_the_whole_pool(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents, bad = _clustered_documents()
    router = _router(reranker_rejection_retries=32)
    expected = _expected(documents, bad)
    found = 0
    got = []
    for _ in range(6):
        calls.clear()
        got = [row.event_id for row in router._rerank("query", _candidates(documents))]
        if got == expected:
            break
        # A pass that could not finish the pool must still have learned texts.
        assert R._rejection_count() > found
        found = R._rejection_count()

    assert got == expected
    assert R._rejection_count() == 3
    # Fully resolved: six clean parts, nothing to split, no rejected document
    # in any request.
    assert len(calls) == 6
    assert not _containing_bad(calls)


def _spread_documents():
    """Twelve distinct rejected texts, three copies each, spread over all six parts."""
    documents = _documents()
    bad = set()
    for text, first in enumerate(range(5, COUNT, 25)):
        shared = _document(first, {first})
        for index in (first, first + 1, (first + 150) % COUNT):
            documents[index] = shared
            bad.add(index)
    return documents, bad


def test_spread_rejections_still_converge_because_the_split_digs_deep(monkeypatch):
    # Live pool 2026-11-19: splitting every rejected part a level at a time
    # spent all 32 requests before isolating any text, so nothing was learned
    # and every call repeated itself. Smallest pieces first must learn texts in
    # every call and finish the pool within a few calls.
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents, bad = _spread_documents()
    router = _router(reranker_rejection_retries=32)
    expected = _expected(documents, bad)
    found = 0
    got = []
    for _ in range(10):
        calls.clear()
        router.begin_turn()
        got = [row.event_id for row in router._rerank("query", _candidates(documents))]
        if got == expected:
            break
        assert R._rejection_count() > found
        found = R._rejection_count()

    assert got == expected
    assert R._rejection_count() == 12
    # The next call knows every text: six clean parts, no split.
    calls.clear()
    router.begin_turn()
    assert [row.event_id for row in router._rerank("query", _candidates(documents))] == expected
    assert len(calls) == 6
    assert not _containing_bad(calls)


# ------------------------------------------------- §22.1: the shared file


def _db_router(tmp_path, **overrides):
    router = _router(**overrides)
    folder = tmp_path / "db"
    folder.mkdir(exist_ok=True)
    router.indexer = SimpleNamespace(db_path=str(folder / "plugin.db"))
    return router, folder / "reranker-rejected.txt"


def test_a_second_process_on_the_same_database_knows_the_rejections(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(calls))
    documents = _documents({10, 160})
    first, path = _db_router(tmp_path, reranker_rejection_retries=40)

    first._rerank("query", _candidates(documents))
    assert len(calls) == 30
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    calls.clear()

    # A fresh process: the in-process memory is gone, the file is not.
    R._forget_rejections()
    second, _ = _db_router(tmp_path, reranker_rejection_retries=40)
    got = [row.event_id for row in second._rerank("query", _candidates(documents))]

    assert got == _expected(documents, {10, 160})
    assert len(calls) == 6
    assert not _containing_bad(calls)


def test_the_shared_file_never_grows_past_twice_the_cap(tmp_path):
    path = tmp_path / "reranker-rejected.txt"
    memory = R.RejectionMemory(str(path))
    ceiling = 2 * R.REJECTION_MEMORY_SIZE * 41          # one line is 40 hex + "\n"

    for index in range(5000):
        memory.remember(f"{index:040x}")
        assert path.stat().st_size <= ceiling

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 2 * R.REJECTION_MEMORY_SIZE
    assert lines[-1] == f"{4999:040x}"
    assert memory.known(f"{4999:040x}")
    assert memory.known(f"{3000:040x}")
    assert not memory.known(f"{0:040x}")


def test_a_missing_folder_keeps_the_memory_in_the_process(tmp_path):
    path = tmp_path / "gone" / "reranker-rejected.txt"
    memory = R.RejectionMemory(str(path))

    memory.remember("a" * 40)

    assert memory.count() == 1
    assert memory.known("a" * 40)
    assert not path.parent.exists()

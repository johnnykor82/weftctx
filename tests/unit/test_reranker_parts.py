"""§21 Б: a reranker pool longer than the per-request character limit goes out
in parts; the order is the same as one big request.

The reranker is always faked: each document's score comes from its own content,
so a part that loses or reorders a document changes the final order.
"""
import random
import threading
import time

import pytest

from weftctx_plugin import router as R

ENDPOINT = "http://rerank.test:4000/v1/rerank"
CHARS = 2000
COUNT = 300
DOCS = [f"{index:04d}" + "x" * (CHARS - 4) for index in range(COUNT)]
MARK = "0100"


def _score(document):
    return float(int(document[:4]) % 997)


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _Rejected:
    def raise_for_status(self):
        raise RuntimeError("422 content safety")


def _router(**overrides):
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
    return router


def _fake_post(shape, calls, delay=0.0, failure=None):
    """Scores per document; ``failure`` breaks the part holding MARK."""
    lock = threading.Lock()

    def post(url, **kwargs):
        payload = kwargs["json"]
        documents = payload["documents"]
        with lock:
            calls.append(payload)
        if delay:
            time.sleep(delay)
        broken = any(document.startswith(MARK) for document in documents)
        if failure == "http" and broken:
            return _Rejected()
        if failure == "raise" and broken:
            raise R.requests.ConnectionError("connection refused")
        scores = [_score(document) for document in documents]
        if shape == "scores":
            return _Response({"scores": scores})
        order = list(range(len(documents)))
        random.Random(1000 + len(documents)).shuffle(order)
        return _Response({"results": [{"index": index, "relevance_score": scores[index]}
                                      for index in order]})

    return post


def _candidates():
    return [R.RetrievalCandidate(str(index), 0.0, document, "user_message", "")
            for index, document in enumerate(DOCS)]


def _rows():
    return [{"event_id": str(index), "content": document} for index, document in enumerate(DOCS)]


def _document_count(payloads):
    return sum(len(payload["documents"]) for payload in payloads)


# --------------------------------------------------------------- split helper


def test_slices_cover_the_pool_once():
    assert R.rerank_slices([], 10) == []
    assert R.rerank_slices(["ab", "cd"], 0) == [(0, 2)]
    assert R.rerank_slices(["abcd", "ef"], 10) == [(0, 2)]
    assert R.rerank_slices(["abcde", "fghij"], 10) == [(0, 2)]       # exact fit
    assert R.rerank_slices(["z" * 12, "ab"], 10) == [(0, 1), (1, 2)]
    assert R.rerank_slices(["aaaa", "z" * 12, "bb"], 10) == [(0, 1), (1, 2), (2, 3)]


# --------------------------------------------------------------- one big pool


@pytest.mark.parametrize("shape", ["results", "scores"])
def test_the_pool_is_split_into_requests_of_a_bounded_size(monkeypatch, shape):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(shape, calls))

    router = _router(reranker_max_request_chars=100000)
    router._rerank("query", _candidates())

    assert len(calls) == 6
    assert _document_count(calls) == COUNT
    assert all(sum(len(document) for document in payload["documents"]) <= 100000
               for payload in calls)
    sent = [document for payload in sorted(calls, key=lambda item: item["documents"][0])
            for document in payload["documents"]]
    assert sent == DOCS


@pytest.mark.parametrize("shape", ["results", "scores"])
@pytest.mark.parametrize("api", ["rerank", "search"])
def test_parts_give_the_same_order_as_one_request(monkeypatch, shape, api):
    def order(limit):
        calls = []
        monkeypatch.setattr(R.requests, "post", _fake_post(shape, calls))
        router = _router(reranker_max_request_chars=limit, reranker_search_pool=COUNT)
        if api == "rerank":
            result = [row.event_id for row in router._rerank("query", _candidates())]
        else:
            result = [row["event_id"] for row in router.rerank_search("query", _rows())]
        return result, calls

    split_order, split_calls = order(100000)
    single_order, single_calls = order(0)

    assert len(split_calls) == 6 and len(single_calls) == 1
    assert split_order == single_order
    assert len(split_order) == COUNT


def test_a_pool_under_the_limit_is_one_request_with_todays_payload(monkeypatch):
    sent = []

    def post(url, **kwargs):
        sent.append(kwargs["json"])
        return _Response({"results": [{"index": 1, "relevance_score": 9},
                                      {"index": 0, "relevance_score": 1}]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(reranker_max_request_chars=100000)
    rows = [R.RetrievalCandidate("0", 0.0, "first", "user_message", ""),
            R.RetrievalCandidate("1", 0.0, "second", "user_message", "")]

    result = router._rerank("query", rows)

    assert [row.event_id for row in result] == ["1", "0"]
    assert sent == [{"model": "rerank", "query": "query", "documents": ["first", "second"]}]


# --------------------------------------------------------------- failures


@pytest.mark.parametrize("failure", ["raise", "http"])
def test_one_failed_part_keeps_the_order_and_counts_one_failure(monkeypatch, failure):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post("scores", calls, failure=failure))
    router = _router(reranker_max_request_chars=100000)
    rows = _candidates()

    result = router._rerank("query", rows)

    assert [row.event_id for row in result] == [row.event_id for row in rows]
    entry = router._service_health().snapshot()["reranker|" + ENDPOINT]
    assert entry["failures"] == 1
    assert entry["last_ok_at"] == 0.0


def test_a_failed_search_part_keeps_the_fused_order_and_counts_one_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post("scores", calls, failure="raise"))
    router = _router(reranker_max_request_chars=100000, reranker_search_pool=COUNT)
    rows = _rows()

    assert router.rerank_search("query", rows) is rows
    entry = router._service_health().snapshot()["reranker|" + ENDPOINT]
    assert entry["failures"] == 1
    assert entry["last_ok_at"] == 0.0


# --------------------------------------------------------------- time


def _timed_search(monkeypatch, **overrides):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post("scores", calls, delay=0.15))
    router = _router(reranker_max_request_chars=100000, reranker_search_pool=COUNT,
                     **overrides)

    started = time.monotonic()
    router.rerank_search("query", _rows())
    return time.monotonic() - started, calls


def test_parts_go_out_in_parallel(monkeypatch):
    elapsed, calls = _timed_search(monkeypatch, mcp_max_parallel=8)

    assert len(calls) == 6
    assert elapsed < 0.5


def test_one_worker_sends_the_parts_one_after_another(monkeypatch):
    elapsed, calls = _timed_search(monkeypatch, mcp_max_parallel=1)

    assert len(calls) == 6
    assert elapsed >= 0.85


def test_the_budget_grows_by_the_wall_time_of_the_batch(monkeypatch):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post("scores", calls, delay=0.15))
    router = _router(reranker_max_request_chars=100000, reranker_search_pool=COUNT,
                     mcp_max_parallel=8)
    router._rerank_spent = 0.0

    router._rerank("query", _candidates())

    assert len(calls) == 6
    assert 0.1 <= router._rerank_spent < 0.6

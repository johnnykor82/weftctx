"""§22.1 item 6: one score scale for every reranker part.

NVIDIA returns the model's raw logit, OpenRouter — the same model — returns
sigmoid(logit) in 0..1. Merged as they come, a part of logits ranks below a
part of 0..1 scores (−2.2 against 0.02), so the router puts every part on the
sigmoid scale before the scores are collected.

The reranker is faked: documents 0..29 are answered with logits and the
LiteLLM header naming NVIDIA, documents 30..59 with sigmoid of the same
logits and no header.
"""
import pytest

from weftctx_plugin import router as R

ENDPOINT = "http://rerank.scale.test:4000/v1/rerank"
MODEL = "rerank"
COUNT = 60
CHARS = 1000
SPLIT = 30
NVIDIA_HEADER = {"x-litellm-model-api-base": "https://ai.api.nvidia.com/v1/rerank"}


@pytest.fixture(autouse=True)
def _clean_memory():
    R._forget_rejections()
    yield
    R._forget_rejections()


def _logit(index):
    """Distinct logits over the whole pool, −30..29, in no document order."""
    return float((index * 37) % COUNT - 30)


class _Response:
    def __init__(self, data, headers=None):
        self._data = data
        self.headers = headers

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _fake_post(shape, calls):
    """NVIDIA logits for the first part, OpenRouter sigmoid values for the second."""
    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        indexes = [int(document[:3]) for document in documents]
        calls.append(indexes)
        values = [_logit(index) for index in indexes]
        headers = None
        if indexes[0] < SPLIT:
            headers = NVIDIA_HEADER
        else:
            values = [R._sigmoid(value) for value in values]
        if shape == "scores":
            return _Response({"scores": values}, headers)
        return _Response({"results": [{"index": position, "relevance_score": value}
                                      for position, value in enumerate(values)]}, headers)

    return post


def _router(**overrides):
    router = object.__new__(R.ContextRouter)
    router.config = {
        "reranker_enabled": True,
        "reranker_endpoint": ENDPOINT,
        "reranker_model": MODEL,
        "reranker_doc_chars": CHARS,
        "reranker_max_request_chars": 30000,
        "reranker_replaces_score": True,
        "reranker_top_k": 0,
        "reranker_turn_budget_seconds": 60,
        "reranker_search_pool": COUNT,
        **overrides,
    }
    router._rerank_spent = 0.0
    return router


def _documents():
    return [f"{index:03d}" + "z" * (CHARS - 3) for index in range(COUNT)]


def _candidates(documents):
    return [R.RetrievalCandidate(str(index), 0.0, document, "user_message", "")
            for index, document in enumerate(documents)]


def _rows(documents):
    return [{"event_id": str(index), "content": document}
            for index, document in enumerate(documents)]


def _order():
    return [str(index) for index in sorted(range(COUNT), key=lambda index: -_logit(index))]


# -------------------------------------------------- logits and sigmoid values


@pytest.mark.parametrize("shape", ["results", "scores"])
@pytest.mark.parametrize("api", ["rerank", "search"])
def test_logit_and_sigmoid_parts_merge_into_the_logit_order(monkeypatch, shape, api):
    calls = []
    monkeypatch.setattr(R.requests, "post", _fake_post(shape, calls))
    router = _router()
    documents = _documents()

    if api == "rerank":
        result = router._rerank("query", _candidates(documents))
        got = [row.event_id for row in result]
    else:
        result = router.rerank_search("query", _rows(documents))
        got = [row["event_id"] for row in result]

    assert calls == [list(range(SPLIT)), list(range(SPLIT, COUNT))]
    assert got == _order()
    if api == "search":
        # Both parts arrive on 0..1: nothing above one, nothing below zero.
        assert all(0.0 <= row["rerank_score"] <= 1.0 for row in result)


@pytest.mark.parametrize("api", ["rerank", "search"])
def test_a_part_inside_zero_to_one_without_a_header_is_left_alone(monkeypatch, api):
    def post(url, **kwargs):
        return _Response({"results": [{"index": 0, "relevance_score": 0.2},
                                      {"index": 1, "relevance_score": 0.8}]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router()
    documents = ["first", "second"]

    if api == "rerank":
        result = router._rerank("query", _candidates(documents))
        assert [row.event_id for row in result] == ["1", "0"]
        assert result[0].score == 0.8
        assert result[1].score == 0.2
    else:
        result = router.rerank_search("query", _rows(documents))
        assert [row["event_id"] for row in result] == ["1", "0"]
        assert result[0]["rerank_score"] == 0.8
        assert result[1]["rerank_score"] == 0.2


def test_the_nvidia_header_alone_puts_a_part_on_the_sigmoid_scale(monkeypatch):
    def post(url, **kwargs):
        return _Response({"results": [{"index": 0, "relevance_score": 0.2},
                                      {"index": 1, "relevance_score": 0.8}]}, NVIDIA_HEADER)

    monkeypatch.setattr(R.requests, "post", post)
    router = _router()

    result = router._rerank("query", _candidates(["first", "second"]))

    assert [row.event_id for row in result] == ["1", "0"]
    assert result[0].score == pytest.approx(R._sigmoid(0.8))
    assert result[1].score == pytest.approx(R._sigmoid(0.2))
    assert R._sigmoid(0.8) != 0.8


def test_the_sigmoid_is_stable_at_both_ends():
    assert R._sigmoid(0.0) == 0.5
    assert R._sigmoid(-1000.0) == 0.0
    assert R._sigmoid(1000.0) == 1.0
    assert R._sigmoid(2.2) == pytest.approx(0.9002495108803148)

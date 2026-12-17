"""Reranker limits stay local, including behind a LiteLLM model alias."""
import pytest

from weftctx_plugin import router as R


@pytest.mark.parametrize('model', ['rerank', 'nvidia_nim/nvidia/llama-nemotron-rerank-vl-1b-v2', 'cohere/rerank-v3.5'])
@pytest.mark.parametrize('method', ['_rerank', 'rerank_search'])
def test_reranker_omits_remote_limits_and_uses_returned_scores(monkeypatch, model, method):
    router = object.__new__(R.ContextRouter)
    router.config = {'reranker_enabled': True, 'reranker_endpoint': 'http://example.test/rerank',
                     'reranker_model': model, 'reranker_top_k': 1,
                     'reranker_replaces_score': True}

    class Response:
        def raise_for_status(self): pass
        def json(self): return {'results': [{'index': 1, 'relevance_score': 9},
                                           {'index': 0, 'relevance_score': 1}]}

    sent = []
    def post(url, **kwargs):
        payload = kwargs['json']
        assert payload == {'model': model, 'query': 'query', 'documents': ['first', 'second']}
        sent.append(payload)
        return Response()

    monkeypatch.setattr(R.requests, 'post', post)
    if method == '_rerank':
        rows = [R.RetrievalCandidate(str(i), 0, text, 'user_message', '')
                for i, text in enumerate(['first', 'second'])]
        result = router._rerank('query', rows)
        assert [row.event_id for row in result] == ['1']
        # §22.1: a part with a score outside 0..1 is a raw logit and comes
        # back on the sigmoid scale; the order is the same.
        assert result[0].score == pytest.approx(R._sigmoid(9))
    else:
        rows = [{'event_id': str(i), 'content': text} for i, text in enumerate(['first', 'second'])]
        result = router.rerank_search('query', rows)
        assert [row['event_id'] for row in result] == ['1', '0']
        assert result[0]['rerank_score'] == pytest.approx(R._sigmoid(9))
    assert len(sent) == 1

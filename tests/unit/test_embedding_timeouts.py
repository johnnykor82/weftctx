"""SPEC-WEFTCTX-13 #11: embedding read timeouts come from config (defaults 10/60)."""
import pytest

from weftctx_plugin import config as C
from weftctx_plugin import index as I
from weftctx_plugin import router as R
from weftctx_plugin.config import PluginConfig


def _cfg(**over):
    base = {"embedding_endpoint": "http://emb/v1", "embedding_dim": 2}
    base.update(over)
    return base


class _Resp:
    def raise_for_status(self):
        pass

    def json(self):
        return {"data": [{"index": 0, "embedding": [0.5, 0.5]}]}


def _capture_post(monkeypatch):
    calls = []

    def post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "timeout": timeout})
        return _Resp()

    monkeypatch.setattr(I.requests, "post", post)
    return calls


def test_defaults_are_ten_and_sixty(tmp_path):
    idx = I.EmbeddingIndex(str(tmp_path / "t.db"))
    assert idx.query_read_timeout == 10
    assert idx.batch_read_timeout == 60
    # the module constants stay as the documented defaults
    assert (I.QUERY_READ_TIMEOUT, I.BATCH_READ_TIMEOUT) == (10, 60)


def test_configured_query_timeout_reaches_the_request(tmp_path, monkeypatch):
    calls = _capture_post(monkeypatch)
    idx = I.EmbeddingIndex(str(tmp_path / "t.db"),
                           config=_cfg(embedding_query_timeout_seconds=3))
    idx.get_embedding("hello")
    assert len(calls) == 1
    assert calls[0]["timeout"][1] == 3


def test_batch_default_uses_configured_timeout(tmp_path, monkeypatch):
    calls = _capture_post(monkeypatch)
    idx = I.EmbeddingIndex(str(tmp_path / "t.db"),
                           config=_cfg(embedding_batch_timeout_seconds=7))
    idx.get_embeddings_batch(["a"])            # no read_timeout → config value
    idx.get_embeddings_batch(["a"], read_timeout=2)  # explicit wins
    assert [c["timeout"][1] for c in calls] == [7, 2]


@pytest.mark.parametrize("bad", ["abc", 0, -5, None, True])
def test_invalid_values_fall_back_to_defaults(tmp_path, bad):
    idx = I.EmbeddingIndex(
        str(tmp_path / "t.db"),
        config=_cfg(embedding_query_timeout_seconds=bad,
                    embedding_batch_timeout_seconds=bad))
    assert idx.query_read_timeout == 10
    assert idx.batch_read_timeout == 60


def test_plugin_config_rejects_out_of_bounds_and_reads_env(monkeypatch):
    assert PluginConfig({"embedding_query_timeout_seconds": -1}).get(
        "embedding_query_timeout_seconds") == 10
    assert PluginConfig({"embedding_query_timeout_seconds": 25}).get(
        "embedding_query_timeout_seconds") == 25
    monkeypatch.setenv("WEFTCTX_EMBEDDING_BATCH_TIMEOUT_SECONDS", "15")
    assert PluginConfig().get("embedding_batch_timeout_seconds") == 15


def test_grouped_yaml_path_maps_to_flat_key():
    flat = C.flatten_yaml({"retrieval": {"embedding": {"query_timeout_seconds": 5}}})
    assert flat == {"embedding_query_timeout_seconds": 5}


def test_router_passes_the_indexer_timeout():
    router = object.__new__(R.ContextRouter)
    recorded = {}

    class Fake:
        query_read_timeout = 4.0

        def get_embeddings_batch(self, texts, read_timeout=None):
            recorded["read_timeout"] = read_timeout
            return [None]

    router.indexer = Fake()
    assert router._embed_one("x") is None
    assert recorded["read_timeout"] == 4.0
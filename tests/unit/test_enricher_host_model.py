"""The enricher uses the conversation's model reported by the host (update_model)."""
from weftctx import enrichment
from weftctx.config import PluginConfig


def _enricher(hermes_llm, aux=None):
    # empty enricher endpoint/model pinned explicitly: these tests are about the
    # host-model fallback, and the 0.9.0 built-in defaults point at a local endpoint
    return enrichment.LLMEnricher(
        PluginConfig({"enricher_endpoint": "", "enricher_model": "", "enricher_api_key": ""}),
        hermes_llm=hermes_llm, host_llm_resolver=lambda: aux)


EVENTS = [{"type": "user_message", "content": "deploy the bot"},
          {"type": "assistant_message", "content": "done"}]


def test_empty_dict_filled_later_is_seen(monkeypatch):
    shared = {}
    enr = _enricher(shared)
    assert not enr.is_ready()
    shared.update({"base_url": "http://host/v1", "model": "conv-model", "api_key": "k"})
    assert enr.is_ready()
    calls = []
    monkeypatch.setattr(enr, "_call_direct", lambda cfg, m, t: calls.append(cfg) or '{"intent_label": "x"}')
    assert enr.enrich(EVENTS).intent_label == "x"
    assert calls == [{"endpoint": "http://host/v1", "model": "conv-model", "api_key": "k"}]


def test_conversation_model_before_auxiliary(monkeypatch):
    aux_calls = []
    enr = _enricher({"base_url": "http://host/v1", "model": "conv-model", "api_key": "k"},
                    aux=lambda **kw: aux_calls.append(kw))
    monkeypatch.setattr(enr, "_call_direct", lambda cfg, m, t: '{"intent_label": "y"}')
    assert enr.enrich(EVENTS).intent_label == "y"
    assert aux_calls == []


def test_auxiliary_when_conversation_model_fails(monkeypatch):
    class R:
        class _C:
            class message:
                content = '{"intent_label": "z"}'
        choices = [_C]
    enr = _enricher({"base_url": "http://host/v1", "model": "conv-model"}, aux=lambda **kw: R)
    direct = []
    monkeypatch.setattr(enr, "_call_direct", lambda cfg, m, t: direct.append(cfg) or None)
    assert enr.enrich(EVENTS).intent_label == "z"
    assert len(direct) == 1  # the conversation model is tried once, not twice


def test_engine_enricher_follows_update_model(tmp_path):
    from weftctx_plugin.weftctx.core import WeftCore
    # empty enricher endpoint/model pinned explicitly: the test is about the
    # host-model fallback, and the 0.9.0 defaults point at a local endpoint
    eng = WeftCore(db_path=str(tmp_path / "p.db"),
                   config=PluginConfig({"reranker_enabled": False,
                                        "enricher_endpoint": "", "enricher_model": ""}))
    eng.update_model("m1", 200000, base_url="http://a/v1", api_key="k1", provider="custom")
    assert eng.enricher._resolve_endpoint()["model"] == "m1"
    eng.update_model("m2", 200000, base_url="http://b/v1", api_key="k2", provider="other")
    assert eng.enricher._resolve_endpoint() == {"endpoint": "http://b/v1", "model": "m2", "api_key": "k2"}

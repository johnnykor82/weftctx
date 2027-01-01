"""SPEC-WEFTCTX-13 #12: explicit fallback endpoint and allow_conversation_fallback."""
from weftctx import enrichment
from weftctx.config import DEFAULT_CONFIG, PluginConfig


EVENTS = [{"type": "user_message", "content": "deploy the bot"},
          {"type": "assistant_message", "content": "done"}]

HERMES = {"base_url": "http://host/v1", "model": "conv-model", "api_key": "k"}


class _Aux:
    class _C:
        class message:
            content = '{"intent_label": "aux"}'
    choices = [_C]


def _enricher(over=None, hermes_llm=None, aux=None):
    # empty enricher endpoint/model pinned explicitly: the tests are about the
    # fallback ladder, and the built-in defaults point at a local endpoint
    base = {"enricher_endpoint": "", "enricher_model": "", "enricher_api_key": ""}
    base.update(over or {})
    return enrichment.LLMEnricher(
        PluginConfig(base),
        hermes_llm=HERMES.copy() if hermes_llm is None else hermes_llm,
        host_llm_resolver=lambda: aux)


def test_defaults_keep_previous_behaviour():
    assert DEFAULT_CONFIG["enricher_allow_conversation_fallback"] is True
    assert DEFAULT_CONFIG["enricher_fallback_endpoint"] == ""
    assert DEFAULT_CONFIG["enricher_fallback_model"] == ""
    assert DEFAULT_CONFIG["enricher_fallback_api_key"] == ""


def test_disallowed_conversation_model_is_never_called(monkeypatch):
    aux_calls = []
    enr = _enricher({"enricher_allow_conversation_fallback": False}, aux=lambda **kw: aux_calls.append(kw) or _Aux)
    direct = []
    monkeypatch.setattr(enr, "_call_direct", lambda cfg, m, t: direct.append(cfg) or None)
    assert enr.enrich(EVENTS).intent_label == "aux"
    assert direct == []            # Path 2 skipped: the conversation model is not called
    assert len(aux_calls) == 1     # Path 3 (auxiliary client) still works


def test_fallback_endpoint_is_tried_before_conversation_model(monkeypatch):
    enr = _enricher({"enricher_endpoint": "http://p1/v1", "enricher_model": "m1",
                     "enricher_fallback_endpoint": "http://fb/v1",
                     "enricher_fallback_model": "mfb",
                     "enricher_fallback_api_key": "fkb"})
    calls = []

    def fake_call(cfg, m, t):
        calls.append(cfg["endpoint"])
        return '{"intent_label": "fb"}' if cfg["endpoint"] == "http://fb/v1" else None

    monkeypatch.setattr(enr, "_call_direct", fake_call)
    assert enr.enrich(EVENTS).intent_label == "fb"
    assert calls == ["http://p1/v1", "http://fb/v1"]   # 1 → 1b; Path 2 not reached


def test_empty_fallback_keys_are_ignored(monkeypatch):
    enr = _enricher({"enricher_endpoint": "http://p1/v1", "enricher_model": "m1",
                     "enricher_fallback_endpoint": "", "enricher_fallback_model": ""})
    calls = []
    monkeypatch.setattr(enr, "_call_direct",
                        lambda cfg, m, t: calls.append(cfg["endpoint"]) or None)
    # Path 1 fails, Path 1b skipped (empty), Path 2 uses the conversation model
    assert enr.enrich(EVENTS) is None       # no aux client: all paths failed
    assert calls == ["http://p1/v1", "http://host/v1"]


def test_fallback_endpoint_equal_to_path1_is_skipped(monkeypatch):
    enr = _enricher({"enricher_endpoint": "http://p1/v1", "enricher_model": "m1",
                     "enricher_fallback_endpoint": "http://p1/v1",
                     "enricher_fallback_model": "mfb"})
    calls = []
    monkeypatch.setattr(enr, "_call_direct",
                        lambda cfg, m, t: calls.append((cfg["endpoint"], cfg["model"])) or None)
    enr.enrich(EVENTS)
    assert calls == [("http://p1/v1", "m1"), ("http://host/v1", "conv-model")]


def test_disallowed_and_fallback_fails_goes_to_auxiliary(monkeypatch):
    aux_calls = []
    enr = _enricher({"enricher_endpoint": "http://p1/v1", "enricher_model": "m1",
                     "enricher_allow_conversation_fallback": False,
                     "enricher_fallback_endpoint": "http://fb/v1",
                     "enricher_fallback_model": "mfb"},
                    aux=lambda **kw: aux_calls.append(kw) or _Aux)
    monkeypatch.setattr(enr, "_call_direct", lambda cfg, m, t: None)
    assert enr.enrich(EVENTS).intent_label == "aux"
    assert len(aux_calls) == 1


def test_is_ready_reflects_the_toggle():
    # allow=false, no config endpoint, no fallback, no aux → nothing to call
    enr = _enricher({"enricher_allow_conversation_fallback": False},
                    hermes_llm=HERMES.copy(), aux=None)
    assert not enr.is_ready()
    # the fallback endpoint alone makes it ready again
    enr2 = _enricher({"enricher_allow_conversation_fallback": False,
                      "enricher_fallback_endpoint": "http://fb/v1",
                      "enricher_fallback_model": "mfb"},
                     hermes_llm=HERMES.copy(), aux=None)
    assert enr2.is_ready()
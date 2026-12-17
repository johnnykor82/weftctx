"""Hermes 0.23.6 bind_session_state call contract (positional + persistence)."""
import inspect
import json
from unittest.mock import Mock

from weftctx_plugin import config as config_module
from weftctx_plugin.engine import CustomRouterContextEngine


def _build_engine(tmp_path, **overrides):
    cfg = {
        "active_window_tokens": 0,
        "context_window_usage_percent": 0.50,
        "llm_enrichment_enabled": False,
        "reranker_enabled": False,
        "debug_mode": False,
        "memory_access_hint_enabled": False,
        "reindex_on_model_change": False,
    }
    cfg.update(overrides)
    return CustomRouterContextEngine(
        db_path=str(tmp_path / "plugin.db"),
        config=config_module.PluginConfig(cfg),
    )


def _shutdown(engine):
    for attr in ("_embed_executor", "_enrichment_executor"):
        executor = getattr(engine, attr, None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


def _legacy_pin(engine):
    original = engine.get_tool_schemas()
    stale = [{"type": "function", "function": {
        **{k: v for k, v in s.items() if k != "parameters"},
        "input_schema": s["parameters"],
        "parameters": {"type": "object", "properties": {}, "required": []},
    }} for s in original]
    stale[0]["function"].pop("parameters")
    stale[0]["function"]["description"] = "Legacy guidance"
    return {"version": "host-sha-unchanged", "tools": stale}, original


def _assert_repaired(db, session_id, original):
    sid, repaired = db.update_session_tool_names.call_args.args
    assert sid == session_id
    for tool, schema in zip(repaired["tools"], original):
        assert tool["function"]["parameters"] == schema["parameters"]
        assert "input_schema" not in tool["function"]
        assert tool["function"]["description"] == schema["description"]


def test_bind_session_state_accepts_positional_arguments(tmp_path):
    engine = _build_engine(tmp_path)
    try:
        pin, original = _legacy_pin(engine)
        db = Mock()
        db.get_session.return_value = {"tool_names": json.dumps(pin)}
        engine.bind_session_state(db, "A")
        db.get_session.assert_called_once_with("A")
        _assert_repaired(db, "A", original)
    finally:
        _shutdown(engine)


def test_bind_session_state_accepts_persistence_keyword(tmp_path):
    engine = _build_engine(tmp_path)
    try:
        pin, original = _legacy_pin(engine)
        db = Mock()
        db.get_session.return_value = {"tool_names": json.dumps(pin)}
        engine.bind_session_state(db, "A", persistence=object())
        db.get_session.assert_called_once_with("A")
        _assert_repaired(db, "A", original)
    finally:
        _shutdown(engine)


def test_bind_session_state_noop_without_db_or_session(tmp_path):
    engine = _build_engine(tmp_path)
    try:
        db = Mock()
        db.get_session.return_value = {"tool_names": None}
        engine.bind_session_state(None, "A")
        engine.bind_session_state(db, "")
        engine.bind_session_state(db, None)
        engine.bind_session_state()
        db.get_session.assert_not_called()
        db.update_session_tool_names.assert_not_called()
    finally:
        _shutdown(engine)


def test_bind_session_state_signature_matches_hermes_contract(tmp_path):
    engine = _build_engine(tmp_path)
    try:
        params = inspect.signature(engine.bind_session_state).parameters
        assert params["session_db"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params["session_id"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params["persistence"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["persistence"].default is None
    finally:
        _shutdown(engine)

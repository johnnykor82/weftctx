"""Ф1: grouped config.yaml, legacy/unknown keys, single registry (#13, ТЗ §6)."""
import logging

import pytest

from weftctx_plugin import config as C


def _load(tmp_path, monkeypatch, text):
    monkeypatch.setattr(C, "PLUGIN_DIR", str(tmp_path))
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return C.PluginConfig()


def test_every_registry_key_has_exactly_one_documented_path():
    assert set(C.KEY_PATHS) == set(C.DEFAULT_CONFIG)
    assert len(set(C.KEY_PATHS.values())) == len(C.KEY_PATHS)
    # no path may be a prefix "group" of another leaf path
    paths = set(C.KEY_PATHS.values())
    assert not any(p + "." in q for p in paths for q in paths if p != q and q.startswith(p + "."))


def test_grouped_yaml_sets_flat_registry_keys(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load(tmp_path, monkeypatch, (
        "segmentation:\n  drift_threshold: 0.388\n"
        "retrieval:\n  router_top_k: 9\n  reranker:\n    enabled: false\n"
        "budget:\n  context_window_usage_percent: 0.6\n"
    ))
    assert cfg.get("drift_threshold") == 0.388
    assert cfg.get("router_top_k") == 9
    assert cfg.get("reranker_enabled") is False
    assert cfg.get("context_window_usage_percent") == 0.6
    assert not [r for r in caplog.records if "deprecated" in r.getMessage() or "unknown" in r.getMessage()]


def test_flat_legacy_key_still_works_with_deprecation_warning(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load(tmp_path, monkeypatch, "drift_threshold: 0.388\n")
    assert cfg.get("drift_threshold") == 0.388
    msgs = [r.getMessage() for r in caplog.records]
    assert any("drift_threshold" in m and "segmentation.drift_threshold" in m for m in msgs)


def test_unknown_key_warns_and_does_not_break(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load(tmp_path, monkeypatch, "retrieval:\n  no_such_knob: 1\nmystery: true\n")
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "retrieval.no_such_knob" in msgs and "mystery" in msgs
    assert cfg.get("router_top_k") == C.DEFAULT_CONFIG["router_top_k"]


def test_invalid_grouped_value_is_ignored_without_echo(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load(tmp_path, monkeypatch, "retrieval:\n  reranker:\n    api_key: 12345\n")
    assert cfg.get("reranker_api_key") == C.DEFAULT_CONFIG["reranker_api_key"]
    assert "12345" not in " ".join(r.getMessage() for r in caplog.records)


def test_non_mapping_yaml_is_ignored(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, "- just\n- a list\n")
    assert cfg.get("drift_threshold") == C.DEFAULT_CONFIG["drift_threshold"]


@pytest.mark.parametrize("key", sorted(C.DEFAULT_CONFIG))
def test_registry_value_wins_over_call_site_fallback(key):
    cfg = C.PluginConfig()
    sentinel = object()
    assert cfg.get(key, sentinel) is not sentinel


def test_weftctx_env_prefix_wins_over_legacy(monkeypatch):
    monkeypatch.setenv("HERMES_CTX_ROUTER_TOP_K", "5")
    assert C.PluginConfig().get("router_top_k") == 5
    monkeypatch.setenv("WEFTCTX_ROUTER_TOP_K", "9")
    assert C.PluginConfig().get("router_top_k") == 9

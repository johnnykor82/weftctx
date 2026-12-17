"""score_recency_weight sentinel (-1.0) and default-config validation."""
import logging

import pytest

from weftctx_plugin import config as C


def _load_yaml(tmp_path, monkeypatch, text):
    monkeypatch.setattr(C, "PLUGIN_DIR", str(tmp_path))
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return C.PluginConfig()


def _invalid_warnings(caplog, key=None):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING
            and "Ignoring invalid" in r.getMessage()
            and (key is None or key in r.getMessage())]


def test_grouped_yaml_accepts_recency_weight_sentinel(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load_yaml(tmp_path, monkeypatch,
                     "retrieval:\n  ranking:\n    recency_weight: -1.0\n")
    assert cfg.get("score_recency_weight") == -1.0
    assert not _invalid_warnings(caplog, "score_recency_weight")


def test_flat_legacy_recency_weight_sentinel_accepted(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load_yaml(tmp_path, monkeypatch, "score_recency_weight: -1.0\n")
    assert cfg.get("score_recency_weight") == -1.0
    # Legacy flat name still warns about deprecation, but the value is accepted.
    assert not _invalid_warnings(caplog, "score_recency_weight")


def test_positive_recency_weight_still_accepted(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load_yaml(tmp_path, monkeypatch,
                     "retrieval:\n  ranking:\n    recency_weight: 0.3\n")
    assert cfg.get("score_recency_weight") == 0.3
    assert not _invalid_warnings(caplog, "score_recency_weight")


def test_negative_value_for_other_float_key_still_warns(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load_yaml(tmp_path, monkeypatch, "segmentation:\n  drift_threshold: -0.5\n")
    assert cfg.get("drift_threshold") == C.DEFAULT_CONFIG["drift_threshold"]
    assert _invalid_warnings(caplog, "drift_threshold")


@pytest.mark.parametrize("key", sorted(C.DEFAULT_CONFIG))
def test_every_default_passes_validation(key, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(C, "PLUGIN_DIR", str(tmp_path))
    caplog.set_level(logging.WARNING)
    cfg = C.PluginConfig({key: C.DEFAULT_CONFIG[key]})
    assert cfg.get(key) == C.DEFAULT_CONFIG[key]
    assert not _invalid_warnings(caplog, key)

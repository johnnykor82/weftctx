"""SPEC-WEFTCTX-16: the drift centroid excludes tool events (configurable).

Synthetic embeddings in a temp DB, same fixture style as test_audit_segmenter.
"""
import logging
import sqlite3
import struct
from types import SimpleNamespace

import pytest
from weftctx_plugin import config as C
from weftctx_plugin.segmenter import SessionSegmenter

TOOL_TYPES = ("tool_call", "tool_output")


@pytest.fixture
def segmenter(tmp_path):
    path = tmp_path / "segments.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE events(id TEXT PRIMARY KEY, session_id TEXT, segment_id TEXT,"
        " timestamp INTEGER, type TEXT DEFAULT 'user_message');"
        "CREATE TABLE embedding_index(event_id TEXT, embedding_model_id TEXT, embedding BLOB);"
    )
    conn.close()
    store = SimpleNamespace(_get_connection=lambda: sqlite3.connect(path, check_same_thread=False))
    indexer = SimpleNamespace(model_id="model", embedding_dim=2,
                              get_embedding=lambda text: [0.0, 1.0])
    return SessionSegmenter(store, indexer, "seg_A_1", config={"embedding_model": "model"})


def add_events(segmenter, sid, segment, specs):
    """specs: list of (type, vector); timestamps ascend in list order."""
    conn = segmenter.store._get_connection()
    for i, (etype, vector) in enumerate(specs):
        event_id = f"{sid}-{segment}-{i}"
        conn.execute("INSERT INTO events(id,session_id,segment_id,timestamp,type)"
                     " VALUES(?,?,?,?,?)", (event_id, sid, segment, i, etype))
        conn.execute("INSERT INTO embedding_index VALUES(?,?,?)",
                     (event_id, "model", struct.pack(f"{len(vector)}f", *vector)))
    conn.commit()
    conn.close()


def talk(count=3, vector=(1.0, 0.0)):
    return [("user_message", vector)] * count


def tool_noise(count, vector=(0.0, 1.0)):
    out = []
    for i in range(count):
        out.append(("tool_call" if i % 2 == 0 else "tool_output", vector))
    return out


def interleave(a, b):
    """Alternating merge so tool events sit between the replies in time."""
    out, ia, ib = [], 0, 0
    while ia < len(a) or ib < len(b):
        if ia < len(a):
            out.append(a[ia]); ia += 1
        if ib < len(b):
            out.append(b[ib]); ib += 1
    return out


# --- REQ-16-02: tool events do not participate when the flag is on ----------

def test_true_tool_events_do_not_change_centroid(segmenter):
    """Centroid of replies + 50 tool events == centroid of the same replies
    alone, with the filter on (default true)."""
    add_events(segmenter, "A", "seg_A_1", talk(3))
    add_events(segmenter, "B", "seg_B_1", interleave(talk(3), tool_noise(50)))
    segmenter.bind_session("A", "seg_A_1")
    assert segmenter.get_centroid("seg_A_1") == [1.0, 0.0]
    segmenter.bind_session("B", "seg_B_1")
    assert segmenter.get_centroid("seg_B_1") == [1.0, 0.0]


def test_false_is_byte_identical_to_094_tool_events_do_move_centroid(segmenter):
    """With the flag off, tool vectors participate: the centroid of the same
    data changes (0.9.4 behavior)."""
    add_events(segmenter, "B", "seg_B_1", interleave(talk(3), tool_noise(50)))
    segmenter.bind_session("B", "seg_B_1")
    segmenter.config["centroid_exclude_tool_events"] = False
    centroid = segmenter.get_centroid("seg_B_1")
    # 3x (1,0) + 25x (0,1) + 25x (0,1) → mean of 53 vectors
    assert centroid == pytest.approx([3 / 53, 50 / 53])


def test_true_empty_and_null_type_events_participate(segmenter):
    """Deny-list: only tool_call/tool_output are excluded; empty/NULL type
    participates."""
    add_events(segmenter, "C", "seg_C_1",
               [("user_message", (1.0, 0.0))] * 2 + [("", (0.0, 1.0)), (None, (0.0, 1.0))])
    segmenter.bind_session("C", "seg_C_1")
    assert segmenter.get_centroid("seg_C_1") == pytest.approx([0.5, 0.5])


# --- REQ-16-03: window applies AFTER the filter; cold start by participants --

def test_window_applies_after_filter(segmenter):
    """250 tool + 3 replies with window=200: the centroid is built from the
    3 participating replies, not from a window full of tool vectors."""
    add_events(segmenter, "D", "seg_D_1", interleave(tool_noise(250), talk(3)))
    segmenter.bind_session("D", "seg_D_1")
    segmenter.config["centroid_window"] = 200
    assert segmenter.get_centroid("seg_D_1") == [1.0, 0.0]


def test_window_counts_participating_events_only(segmenter):
    """With window=4 over 10 replies: 4 participating vectors are used."""
    add_events(segmenter, "E", "seg_E_1",
               talk(8) + tool_noise(4) + talk(2, vector=(0.0, 1.0)))
    segmenter.bind_session("E", "seg_E_1")
    segmenter.config["centroid_window"] = 4
    # most recent 4 participants: two (0,1) replies then two (1,0) replies
    assert segmenter.get_centroid("seg_E_1") == pytest.approx([0.5, 0.5])


def test_cold_start_counts_participating_vectors(segmenter):
    """2 replies + 20 tool with cold_start_min_events=5: no centroid while
    the filter is on; the 0.9.4 behavior (centroid exists) with it off."""
    add_events(segmenter, "F", "seg_F_1", interleave(talk(2), tool_noise(20)))
    segmenter.bind_session("F", "seg_F_1")
    segmenter.config["segmentation_cold_start_min_events"] = 5
    assert segmenter.get_centroid("seg_F_1") is None
    segmenter.config["centroid_exclude_tool_events"] = False
    assert segmenter.get_centroid("seg_F_1") is not None


def test_large_segment_note_reports_filtered_and_usable(segmenter, caplog):
    add_events(segmenter, "G", "seg_G_1", interleave(talk(4), tool_noise(6)))
    segmenter.bind_session("G", "seg_G_1")
    segmenter.config["segmentation_large_warn_events"] = 2
    with caplog.at_level(logging.INFO):
        assert segmenter.get_centroid("seg_G_1") == [1.0, 0.0]
    assert "usable vectors in this window: 4" in caplog.text
    assert "filtered tool vectors: 6" in caplog.text


def test_large_segment_note_without_filter_unchanged(segmenter, caplog):
    """Flag off: the note keeps the 0.9.4 text (no filtered clause)."""
    add_events(segmenter, "H", "seg_H_1", interleave(talk(4), tool_noise(6)))
    segmenter.bind_session("H", "seg_H_1")
    segmenter.config["segmentation_large_warn_events"] = 2
    segmenter.config["centroid_exclude_tool_events"] = False
    with caplog.at_level(logging.INFO):
        assert segmenter.get_centroid("seg_H_1") is not None
    assert "filtered tool vectors" not in caplog.text


# --- REQ-16-04: cache invalidation on flag flip ------------------------------

def test_flag_flip_invalidates_cached_centroid(segmenter):
    """No DB write between calls: only the fingerprint's flag component can
    invalidate the cache, so the flip must return the other centroid."""
    add_events(segmenter, "I", "seg_I_1", interleave(talk(3), tool_noise(10)))
    segmenter.bind_session("I", "seg_I_1")
    assert segmenter.get_centroid("seg_I_1") == [1.0, 0.0]          # default true
    segmenter.config["centroid_exclude_tool_events"] = False
    assert segmenter.get_centroid("seg_I_1") == pytest.approx([3 / 13, 10 / 13])
    segmenter.config["centroid_exclude_tool_events"] = True
    assert segmenter.get_centroid("seg_I_1") == [1.0, 0.0]


# --- REQ-16-05: drift parity with/without tool noise -------------------------

def test_drift_catches_topic_change_with_tool_noise(segmenter):
    """Same topic change, with and without 50 tool events between the
    replies: with the filter on the embedding drift is identical."""
    segmenter.indexer.get_embedding = lambda text: [0.0, 1.0]  # new-topic message
    add_events(segmenter, "J", "seg_J_1", talk(5))
    add_events(segmenter, "K", "seg_K_1", interleave(talk(5), tool_noise(50)))
    segmenter.bind_session("J", "seg_J_1")
    clean = segmenter.calculate_embedding_drift("new topic message", "seg_J_1")
    segmenter.bind_session("K", "seg_K_1")
    noisy = segmenter.calculate_embedding_drift("new topic message", "seg_K_1")
    assert clean == noisy == pytest.approx(0.5)  # centroid (1,0) vs message (0,1)


# --- REQ-16-01: config key, validation, docs ---------------------------------

def test_key_default_and_path():
    assert C.DEFAULT_CONFIG["centroid_exclude_tool_events"] is True
    assert C.KEY_PATHS["centroid_exclude_tool_events"] == \
        "segmentation.centroid_exclude_tool_events"


def test_invalid_value_warns_and_falls_back_to_true(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(C, "PLUGIN_DIR", str(tmp_path))
    caplog.set_level(logging.WARNING)
    (tmp_path / "config.yaml").write_text(
        "segmentation:\n  centroid_exclude_tool_events: maybe\n", encoding="utf-8")
    cfg = C.PluginConfig()
    assert cfg.get("centroid_exclude_tool_events") is True
    assert any("Ignoring invalid" in r.getMessage() for r in caplog.records)


def test_grouped_yaml_true_and_false_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PLUGIN_DIR", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "segmentation:\n  centroid_exclude_tool_events: false\n", encoding="utf-8")
    assert C.PluginConfig().get("centroid_exclude_tool_events") is False
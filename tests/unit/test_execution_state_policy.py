"""REQ-11-11…16: execution state policy (#9b).

The state distinguishes the source of its goal (`explicit` — owner plan via
set_plan, `derived` — heuristic from user messages / enrichment). On a topic
change (new segment) the derived part is reset while the explicit goal, the
plan, turn identity/counters and open tool pairs survive. A late enrichment
result from an older segment is dropped instead of overwriting the fresh
state. Segmentation stays drift-only: `segmentation_max_events` is not
introduced (owner decision C-4).
"""
import json
from concurrent.futures import Future

import pytest

from weftctx import enrichment, inbox
from weftctx.config import DEFAULT_CONFIG, PluginConfig
from weftctx.core import WeftCore
from weftctx.worker import Worker

SESSION = "sess-state-policy"
KEY = f"dummy:{SESSION}"


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


def _config(**overrides):
    values = {"adapter_capabilities": ["memory"], "llm_enrichment_enabled": True,
              "enricher_every_n_turns": 5, "enricher_every_n_tool_calls": 0,
              "enricher_on_segment_boundary": False,
              "reranker_enabled": False, "pass_through_overhead_initial": 0,
              "embedding_dim": 2, **overrides}
    return PluginConfig(values)


class _StubEnricher:
    """Answers like the enrichment model without a network call."""

    def __init__(self, decisions=None):
        self.calls = 0
        self._decisions = decisions if decisions is not None else [{"decision": "use the stub"}]

    def is_ready(self):
        return True

    def _resolve_endpoint(self):
        return {"endpoint": "stub://local", "model": "stub"}

    def enrich(self, recent):
        self.calls += 1
        return enrichment.EnrichmentResult(
            intent_label="stub-intent",
            topic_tags=["stub-tag"],
            decisions=list(self._decisions),
        )


class _Hook:
    def __init__(self, home, worker):
        self.home, self.worker = str(home), worker

    def send(self, event, **payload):
        return inbox.hook_main("dummy", event, json.dumps({"session_id": SESSION, **payload}),
                               self.home)

    def process(self):
        return self.worker.run_once()


def _run(home, cfg, stub=None, texts=(), plan=None, engine=None):
    home = str(home)
    factory = (lambda agent: engine) if engine is not None else (lambda agent: _make_engine(
        home + "/db/plugin.db", cfg, stub))
    worker = Worker(home=home, agents=["dummy"], config=cfg, engine_factory=factory)
    try:
        host = _Hook(home, worker)
        host.send("session_start", source="startup")
        for text in texts:
            host.send("user_message", text=text)
        if plan is not None:
            host.send("plan_update", plan=plan)
        stats = host.process()
    finally:
        worker.close()
    return worker, stats


def _make_engine(db_path, cfg, stub=None):
    core = WeftCore(db_path, cfg, agent="dummy")
    core.indexer.get_embedding = lambda text: [1.0, 0.0]
    core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
    if stub is not None:
        core.enricher = stub
    return core


# Reduced (post-apply) plan shape, for direct set_plan/state assertions.
PLAN_A = {"title": "Ship A", "items": [{"text": "write the parser", "status": "in_progress"}]}
PLAN_B = {"title": "Ship B", "items": [{"text": "write the renderer", "status": "in_progress"}]}
# Hook payload shape: plan_module.apply() takes an update op, not a full plan.
PLAN_A_UPDATE = {"op": "replace", "title": "Ship A",
                 "items": [{"text": "write the parser", "status": "in_progress"}]}
PLAN_B_UPDATE = {"op": "replace", "title": "Ship B",
                 "items": [{"text": "write the renderer", "status": "in_progress"}]}


# ----------------------------------------------------------------------
# REQ-11-13: goal updates on a new signal; explicit outranks derived
# ----------------------------------------------------------------------

def test_goal_fills_from_first_message_and_is_tagged_derived(tmp_path):
    """Within one topic the goal stays; the source tag is what makes the
    topic-change reset (and the explicit priority) possible."""
    worker, _ = _run(tmp_path / "home", _config(), texts=["work on alpha", "more on alpha"])
    state = worker.store.load_state(KEY)
    assert state["goal"] == "work on alpha"
    assert state["_goal_source"] == "derived"


def test_explicit_plan_goal_replaces_derived_and_wins_over_new_messages(tmp_path):
    worker, _ = _run(tmp_path / "home", _config(), texts=["work on alpha"], plan=PLAN_A_UPDATE)
    state = worker.store.load_state(KEY)
    assert state["goal"] == "Ship A — write the parser"
    assert state["_goal_source"] == "explicit"

    # A later user message is a derived signal — it must not touch the
    # explicit goal.
    host = _Hook(str(tmp_path / "home"), worker)
    host.send("user_message", text="work on beta instead")
    host.process()
    state = worker.store.load_state(KEY)
    assert state["goal"] == "Ship A — write the parser"
    assert state["_goal_source"] == "explicit"


def test_new_explicit_goal_replaces_old_explicit(tmp_path):
    worker, _ = _run(tmp_path / "home", _config(), plan=PLAN_A_UPDATE)
    assert worker.store.load_state(KEY)["goal"] == "Ship A — write the parser"
    host = _Hook(str(tmp_path / "home"), worker)
    host.send("plan_update", plan=PLAN_B_UPDATE)
    host.process()
    state = worker.store.load_state(KEY)
    assert state["goal"] == "Ship B — write the renderer"
    assert state["_goal_source"] == "explicit"


# ----------------------------------------------------------------------
# REQ-11-11/12: derived part resets on topic change, explicit survives
# ----------------------------------------------------------------------

def test_reset_derived_state_field_semantics(tmp_path):
    """Unit-level contract of _reset_derived_state(): what dies, what lives."""
    core = _make_engine(str(tmp_path / "db.sqlite3"), _config())
    core.session_id = "s1"
    core._current_segment_id = "seg_1"
    core._current_state.update({
        "session_id": "s1", "segment_id": "seg_1",
        "goal": "old topic", "_goal_source": "derived",
        "plan": PLAN_A,
        "turn_count": 7,
        "active_entities": ["alpha"],
        "open_loops": ["loop-1"],
        "decision_stack": [
            {"decision": "derived one", "source": "derived"},
            {"decision": "explicit one", "source": "explicit"},
            {"decision": "legacy untagged"},
        ],
        "enrichment": {"decision_summary": "derived one", "intent_label": "old intent",
                       "topic_tags": ["alpha"]},
    })
    core._pending_tool_calls = {"call-1": "ev-1"}
    core._legacy_tool_calls = ["ev-2"]

    core._reset_derived_state()

    state = core._current_state
    assert state["goal"] == ""
    assert state["_goal_source"] is None
    assert state["decision_stack"] == [{"decision": "explicit one", "source": "explicit"}]
    assert state["active_entities"] == []
    assert state["enrichment"]["topic_tags"] == []
    assert state["enrichment"]["decision_summary"] is None
    # Preserved: explicit plan, counters, identity, open tool pairs, intent.
    assert state["plan"] == PLAN_A
    assert state["turn_count"] == 7
    assert state["session_id"] == "s1"
    assert state["segment_id"] == "seg_1"
    assert state["enrichment"]["intent_label"] == "old intent"
    assert core._pending_tool_calls == {"call-1": "ev-1"}
    assert core._legacy_tool_calls == ["ev-2"]


def test_reset_keeps_explicit_goal(tmp_path):
    core = _make_engine(str(tmp_path / "db.sqlite3"), _config())
    core._current_state.update({"goal": "Ship A — write the parser",
                                "_goal_source": "explicit", "plan": PLAN_A})
    core._reset_derived_state()
    assert core._current_state["goal"] == "Ship A — write the parser"
    assert core._current_state["_goal_source"] == "explicit"


def test_topic_change_resets_derived_goal_in_pipeline(tmp_path):
    """A hard switch phrase cuts the segment; the goal follows the new topic."""
    worker, _ = _run(tmp_path / "home", _config(), texts=["work on alpha"])
    assert worker.store.load_state(KEY)["goal"] == "work on alpha"
    host = _Hook(str(tmp_path / "home"), worker)
    host.send("user_message", text="let's switch to beta work")
    host.process()
    state = worker.store.load_state(KEY)
    assert state["goal"] == "let's switch to beta work"
    assert state["_goal_source"] == "derived"


def test_topic_change_keeps_explicit_goal_in_pipeline(tmp_path):
    worker, _ = _run(tmp_path / "home", _config(), texts=["work on alpha"], plan=PLAN_A_UPDATE)
    host = _Hook(str(tmp_path / "home"), worker)
    host.send("user_message", text="let's switch to beta work")
    host.process()
    state = worker.store.load_state(KEY)
    assert state["goal"] == "Ship A — write the parser"
    assert state["_goal_source"] == "explicit"


def test_topic_change_drops_derived_decisions_and_tags(tmp_path):
    stub = _StubEnricher()
    worker, _ = _run(tmp_path / "home", _config(), stub,
                     texts=["one", "two", "three", "four", "five"])
    state = worker.store.load_state(KEY)
    assert state["decision_stack"] == [{"decision": "use the stub", "source": "derived"}]
    assert state["enrichment"]["topic_tags"] == ["stub-tag"]

    host = _Hook(str(tmp_path / "home"), worker)
    host.send("user_message", text="let's switch to beta work")
    host.process()
    state = worker.store.load_state(KEY)
    # The derived decisions and tags of the old topic are gone; the intent
    # label (not part of the reset contract) and the counters survive.
    assert state["decision_stack"] == []
    assert state["enrichment"]["topic_tags"] == []
    assert state["enrichment"]["decision_summary"] is None
    assert state["turn_count"] >= 6


# ----------------------------------------------------------------------
# REQ-11-14: late enrichment from an old segment is dropped
# ----------------------------------------------------------------------

def _landed_future(result):
    fut = Future()
    fut.set_result(result)
    return fut


def test_late_enrichment_from_old_segment_is_dropped(tmp_path):
    core = _make_engine(str(tmp_path / "db.sqlite3"), _config())
    core.session_id = "s1"
    core._current_segment_id = "seg_2"
    core._current_state.update({"session_id": "s1", "segment_id": "seg_2"})
    core._enrichment_future = _landed_future(
        enrichment.EnrichmentResult(intent_label="late", topic_tags=["old"],
                                    decisions=[{"decision": "old decision"}]))
    core._enrichment_pending_turn = 3
    core._enrichment_pending_session_id = "s1"
    core._enrichment_pending_segment_id = "seg_1"

    core._collect_finished_enrichment()

    state = core._current_state
    assert state["enrichment"]["intent_label"] is None
    assert state["enrichment"]["topic_tags"] == []
    assert state["decision_stack"] == []
    assert core._enrichment_future is None


def test_enrichment_from_current_segment_merges(tmp_path):
    core = _make_engine(str(tmp_path / "db.sqlite3"), _config())
    core.session_id = "s1"
    core._current_segment_id = "seg_2"
    core._current_state.update({"session_id": "s1", "segment_id": "seg_2"})
    core._enrichment_future = _landed_future(
        enrichment.EnrichmentResult(intent_label="fresh",
                                    decisions=[{"decision": "fresh decision"}]))
    core._enrichment_pending_turn = 3
    core._enrichment_pending_session_id = "s1"
    core._enrichment_pending_segment_id = "seg_2"

    core._collect_finished_enrichment()

    state = core._current_state
    assert state["enrichment"]["intent_label"] == "fresh"
    assert state["decision_stack"] == [
        {"decision": "fresh decision", "source": "derived"}]


def test_late_enrichment_late_session_still_dropped(tmp_path):
    """The pre-existing session guard keeps working next to the new one."""
    core = _make_engine(str(tmp_path / "db.sqlite3"), _config())
    core.session_id = "s2"
    core._current_segment_id = "seg_1"
    core._enrichment_future = _landed_future(enrichment.EnrichmentResult(intent_label="x"))
    core._enrichment_pending_session_id = "s1"
    core._enrichment_pending_segment_id = "seg_1"
    core._collect_finished_enrichment()
    assert core._current_state["enrichment"]["intent_label"] is None


# ----------------------------------------------------------------------
# REQ-11-15: segmentation stays drift-only
# ----------------------------------------------------------------------

def test_segmentation_max_events_not_introduced():
    assert "segmentation_max_events" not in DEFAULT_CONFIG


# ----------------------------------------------------------------------
# REQ-11-16: replay/resume and persistence do not break
# ----------------------------------------------------------------------

def test_goal_source_roundtrips_through_persistence(tmp_path):
    core = _make_engine(str(tmp_path / "db.sqlite3"), _config())
    core.session_id = "s1"
    core._current_state.update({"session_id": "s1", "goal": "Ship A",
                                "_goal_source": "explicit", "plan": PLAN_A})
    core.store.commit_state("s1", core._current_state)

    loaded = core.store.load_state("s1")
    assert loaded["_goal_source"] == "explicit"
    assert loaded["goal"] == "Ship A"

    # A resumed engine keeps the explicit goal across a topic change.
    resumed = _make_engine(str(tmp_path / "db2.sqlite3"), _config())
    resumed.session_id = "s1"
    resumed._current_state = loaded
    resumed._reset_derived_state()
    assert resumed._current_state["goal"] == "Ship A"
    assert resumed._current_state["_goal_source"] == "explicit"
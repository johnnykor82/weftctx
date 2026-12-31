"""Universal memory, step 6: the enrichment model runs for memory-only hosts.

A host that never assembles context still has its work described by the LLM:
every N user messages, every M tool calls and before a compaction, in the
background. A --once worker merges the finished result on the way out.
"""
import json

import pytest

from weftctx import enrichment, inbox
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.worker import Worker

SESSION = "sess-enrich"
KEY = f"dummy:{SESSION}"


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


class _StubEnricher:
    """Answers like the enrichment model without a network call."""

    def __init__(self):
        self.calls = []

    def is_ready(self):
        return True

    def _resolve_endpoint(self):
        return {"endpoint": "stub://local", "model": "stub"}

    def enrich(self, recent):
        self.calls.append(list(recent))
        return enrichment.EnrichmentResult(
            intent_label="stub-intent",
            topic_tags=["stub-tag"],
            decisions=[{"decision": "use the stub"}],
        )


def _config(**overrides):
    values = {"adapter_capabilities": ["memory"], "llm_enrichment_enabled": True,
              "enricher_every_n_turns": 5, "enricher_every_n_tool_calls": 50,
              "reranker_enabled": False, "pass_through_overhead_initial": 0,
              "embedding_dim": 2, **overrides}
    return PluginConfig(values)


def _engine_factory(db_path, cfg, stub):
    def make(agent):
        core = WeftCore(db_path, cfg, agent=agent)
        core.indexer.get_embedding = lambda text: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
        if stub is not None:
            core.enricher = stub
        return core

    return make


class _Hook:
    def __init__(self, home, worker):
        self.home, self.worker = str(home), worker

    def send(self, event, **payload):
        return inbox.hook_main("dummy", event, json.dumps({"session_id": SESSION, **payload}),
                               self.home)

    def process(self):
        return self.worker.run_once()


def _run(home, cfg, stub=None, texts=(), tools=0, plan=None, compact=False, engine=None):
    home = str(home)
    factory = (lambda agent: engine) if engine is not None else \
        _engine_factory(home + "/db/plugin.db", cfg, stub)
    worker = Worker(home=home, agents=["dummy"], config=cfg, engine_factory=factory)
    try:
        host = _Hook(home, worker)
        host.send("session_start", source="startup")
        for text in texts:
            host.send("user_message", text=text)
        for index in range(tools):
            host.send("tool", tool_use_id=f"t{index}", name="Bash",
                      input={"command": f"ls {index}"}, output="ok")
        if plan is not None:
            host.send("plan_update", plan=plan)
        if compact:
            host.send("pre_compact", trigger="auto")
        stats = host.process()
    finally:
        worker.close()
    return worker, stats


def test_five_user_messages_enrich_once_and_merge_on_the_way_out(tmp_path):
    stub = _StubEnricher()
    worker, stats = _run(tmp_path / "home", _config(), stub,
                         texts=["one", "two", "three", "four", "five"])

    assert stats["errors"] == 0
    assert len(stub.calls) == 1
    state = worker.store.load_state(KEY)
    assert state["enrichment"]["intent_label"] == "stub-intent"
    assert state["decision_stack"] == [{"decision": "use the stub", "source": "derived"}]


def test_four_user_messages_are_not_enough(tmp_path):
    stub = _StubEnricher()
    _run(tmp_path / "home", _config(), stub, texts=["one", "two", "three", "four"])
    assert stub.calls == []


@pytest.mark.parametrize("tools, expected", [(50, 1), (49, 0)])
def test_tool_calls_trigger_the_enricher(tmp_path, tools, expected):
    stub = _StubEnricher()
    _run(tmp_path / "home", _config(), stub, texts=["build it"], tools=tools)
    assert len(stub.calls) == expected


def test_the_tool_trigger_can_be_switched_off(tmp_path):
    stub = _StubEnricher()
    _run(tmp_path / "home", _config(enricher_every_n_tool_calls=0), stub,
         texts=["build it"], tools=50)
    assert stub.calls == []


def test_pre_compaction_enriches_even_after_one_message(tmp_path):
    stub = _StubEnricher()
    _run(tmp_path / "home", _config(), stub, texts=["build it"], compact=True)
    assert len(stub.calls) == 1


def test_disabled_enrichment_never_runs(tmp_path):
    stub = _StubEnricher()
    _run(tmp_path / "home", _config(llm_enrichment_enabled=False), stub,
         texts=["one", "two", "three", "four", "five"], tools=50, compact=True)
    assert stub.calls == []


def test_a_plan_alone_does_not_enrich_before_the_first_message(tmp_path):
    stub = _StubEnricher()
    plan = {"op": "replace", "title": None,
            "items": [{"id": None, "text": "step", "status": "pending"}]}
    _run(tmp_path / "home", _config(), stub, plan=plan, compact=True)
    assert stub.calls == []


class _BareEngine:
    """A core from another version: none of the new lifecycle methods."""

    def __init__(self):
        self.started, self.turns = [], []

    def on_session_start(self, session_id, **kwargs):
        self.started.append(session_id)

    def ingest_turn(self, messages, usage=None):
        self.turns.append(len(messages))


def test_a_core_without_the_new_methods_still_works(tmp_path):
    engine = _BareEngine()
    plan = {"op": "replace", "title": "Title",
            "items": [{"id": None, "text": "step", "status": "in_progress"}]}
    _, stats = _run(tmp_path / "home", _config(), engine=engine,
                    texts=["build it", "again"], plan=plan, compact=True)

    assert stats["errors"] == 0
    assert engine.started == [KEY]
    # A flush per new user message: the second one carries the first message.
    assert engine.turns == [1, 2]


def test_the_tool_trigger_stays_off_for_hermes_prompt_assembly(tmp_path):
    """Hermes' own trigger (`compress`) keeps its old cadence: turns and topic changes only."""
    stub = _StubEnricher()
    core = _engine_factory(str(tmp_path / "plugin.db"), _config(), stub)("hermes")
    core.session_id = "hermes-s1"
    core._current_state["turn_count"] = 1
    core._last_enrichment_turn = 1
    core._tool_calls_since_enrichment = 50

    core._maybe_enrich(False)
    assert stub.calls == []

    core.enrich_if_due()
    core._enrichment_executor.shutdown(wait=True)
    assert len(stub.calls) == 1

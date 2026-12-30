"""Multi-agent read rules: shared/isolated access, agent filter, source labels."""
import json
import os
import struct

import pytest

from weftctx_plugin import graph as G, index as I, store as S
from weftctx_plugin.tools import ContextTools

HOME = os.path.expanduser("~")
QUERY = "quasarprime"
SESSIONS = {"hermes-sess": "hermes", "claude-sess": "claude_code", "codex-sess": "codex"}


class _Engine:
    def __init__(self, agent, mode="shared"):
        self.agent = agent
        # remote_machine pinned empty: these tests are about read isolation and
        # source labels, not about the production machine name (default "main").
        self.config = {f"agent_{agent}_read": mode, "remote_machine": ""}
        self.session_id = "hermes-sess"
        self.current_segment_id = "seg-hermes-sess"


def _connect(store):
    return store._get_connection()


def _embed(store, event_id, segment, vector=(1.0, 0.0)):
    conn = _connect(store)
    try:
        conn.execute(
            "INSERT INTO embedding_index(event_id,segment_id,embedding,token_count,type,embedding_model_id) "
            "VALUES(?,?,?,?,?,?)",
            (event_id, segment, struct.pack("2f", *vector), 1, "user_message", "active"))
        conn.commit()
    finally:
        conn.close()


def _stamp(store, event_id, timestamp):
    conn = _connect(store)
    try:
        conn.execute("UPDATE events SET timestamp=? WHERE id=?", (timestamp, event_id))
        conn.commit()
    finally:
        conn.close()


def _add(store, session, segment, content, timestamp="2026-11-01T09:05:00+00:00"):
    event_id, _ = store.add_event(
        session_id=session, segment_id=segment, event_type="user_message", role="user",
        content=content, token_estimate=10)
    _embed(store, event_id, segment)
    _stamp(store, event_id, timestamp)
    return event_id


def _orphan(store, event_id, session, segment, content):
    """Event whose session has no `sessions` row."""
    conn = _connect(store)
    try:
        conn.execute(
            "INSERT INTO events(id,session_id,segment_id,timestamp,type,role,content) VALUES(?,?,?,?,?,?,?)",
            (event_id, session, segment, "2026-11-01T09:00:00+00:00", "user_message", "user", content))
        conn.execute(
            "INSERT INTO embedding_index(event_id,segment_id,embedding,token_count,type,embedding_model_id) "
            "VALUES(?,?,?,?,?,?)",
            (event_id, segment, struct.pack("2f", 1.0, 0.0), 1, "user_message", "active"))
        conn.commit()
    finally:
        conn.close()


def _matrix_db(tmp_path, monkeypatch):
    path = str(tmp_path / "memory.db")
    store = S.ContextStore(path, embedding_dim=2)
    idx = I.EmbeddingIndex(path, {"embedding_dim": 2, "embedding_model": "active"})
    monkeypatch.setattr(idx, "get_embedding", lambda text: [1.0, 0.0])
    store.create_session("hermes-sess", "cli")
    store.create_session("claude-sess", "cli", agent="claude_code",
                         cwd=os.path.join(HOME, "proj", "sub"))
    store.create_session("codex-sess", "cli", agent="codex", cwd="/opt/outside/work")
    for session in SESSIONS:
        _add(store, session, f"seg-{session}", f"{QUERY} in {session}")
    return store, idx


def _labels_db(tmp_path, monkeypatch):
    path = str(tmp_path / "memory.db")
    store = S.ContextStore(path, embedding_dim=2)
    idx = I.EmbeddingIndex(path, {"embedding_dim": 2, "embedding_model": "active"})
    monkeypatch.setattr(idx, "get_embedding", lambda text: [1.0, 0.0])
    store.create_session("claude-sess", "cli", agent="claude_code",
                         cwd=os.path.join(HOME, "proj", "sub"))
    store.create_session("hermes-cli", "cli")
    store.create_session("hermes-unknown", "unknown")
    ids = {
        "claude": _add(store, "claude-sess", "seg-claude", f"{QUERY} claude",
                       timestamp="2026-11-01T09:05:00+00:00"),
        "cli": _add(store, "hermes-cli", "seg-cli", f"{QUERY} cli",
                    timestamp="2026-11-01T09:06:00+00:00"),
        "unknown": _add(store, "hermes-unknown", "seg-unknown", f"{QUERY} unknown",
                        timestamp="2026-11-01T09:07:00+00:00"),
    }
    return store, idx, ids


def _local_time(timestamp):
    # The labels show local time with the UTC offset; the time helper itself is
    # covered in test_labels_main.py, where the zone is fixed.
    from weftctx.brief import local_date
    return local_date(timestamp)


@pytest.mark.parametrize("reader", ["hermes", "claude_code", "codex"])
@pytest.mark.parametrize("mode", ["shared", "isolated"])
@pytest.mark.parametrize("requested", ["all", "me", "hermes", "claude_code", "codex"])
def test_search_agent_matrix(tmp_path, monkeypatch, reader, mode, requested):
    store, idx = _matrix_db(tmp_path, monkeypatch)
    tools = ContextTools(store, idx, None, None, _Engine(reader, mode))

    result = json.loads(tools._context_search(
        {"query": QUERY, "session": "all", "segment": "all", "agent": requested}, "hermes-sess"))

    if mode == "isolated" and requested not in ("all", "me", reader):
        assert result == {"error": f"Records of agent '{requested}' are not available: "
                                   f"agent '{reader}' reads only its own records "
                                   f"(agents.{reader}.read: isolated)"}
        return

    assert isinstance(result, list) and result
    got = {SESSIONS[item["source_session_id"]] for item in result}
    if mode == "isolated" or requested == "me":
        assert got == {reader}
    elif requested == "all":
        assert got == set(SESSIONS.values())
    else:
        assert got == {requested}
    assert all(item["source"].startswith(f"{SESSIONS[item['source_session_id']]} · ")
               for item in result)


def test_non_string_agent_parameter_is_rejected(tmp_path, monkeypatch):
    store, idx = _matrix_db(tmp_path, monkeypatch)
    tools = ContextTools(store, idx, None, None, _Engine("claude_code"))

    for requested in (None, 1, ["hermes"], {"agent": "hermes"}):
        result = json.loads(tools._context_search(
            {"query": QUERY, "session": "all", "segment": "all", "agent": requested}, "hermes-sess"))
        assert result == {"error": "agent must be 'all', 'me' or an agent name"}


def test_isolated_reader_cannot_reach_foreign_session_by_id(tmp_path, monkeypatch):
    store, idx = _matrix_db(tmp_path, monkeypatch)
    args = {"query": QUERY, "session": "hermes-sess", "segment": "all"}

    isolated = json.loads(ContextTools(store, idx, None, None,
                                       _Engine("claude_code", "isolated"))._context_search(args, "claude-sess"))
    assert isolated == []

    shared = json.loads(ContextTools(store, idx, None, None,
                                     _Engine("claude_code", "shared"))._context_search(args, "claude-sess"))
    assert [item["source_session_id"] for item in shared] == ["hermes-sess"]


def test_index_agent_filter_over_null_agent_and_missing_session_rows(tmp_path, monkeypatch):
    path = str(tmp_path / "memory.db")
    store = S.ContextStore(path, embedding_dim=2)
    idx = I.EmbeddingIndex(path, {"embedding_dim": 2, "embedding_model": "active"})
    monkeypatch.setattr(idx, "get_embedding", lambda text: [1.0, 0.0])
    store.create_session("legacy", "cli")
    store.create_session("claude", "cli", agent="claude_code", cwd="/work")
    legacy = _add(store, "legacy", "seg-legacy", "alpha fact")
    _orphan(store, "orphan-event", "no-such-session", "seg-orphan", "beta fact")
    claude = _add(store, "claude", "seg-claude", "gamma fact")
    sessions = ["legacy", "no-such-session", "claude"]

    assert idx.search_hybrid("alpha", sessions, agents=[]) == []
    assert {r["event_id"] for r in idx.search_hybrid("alpha", sessions, agents=["hermes"])} == {
        legacy, "orphan-event"}
    assert {r["event_id"] for r in idx.search_hybrid("alpha", sessions, agents=["claude_code"])} == {claude}
    assert {r["event_id"] for r in idx.search_hybrid("alpha", sessions, agents=None)} == {
        legacy, "orphan-event", claude}

    # Both SQL backends must apply the filter: same assertions on the Python path.
    idx._vec_available = False
    assert idx.search_hybrid("alpha", sessions, agents=[]) == []
    assert {r["event_id"] for r in idx.search_hybrid("alpha", sessions, agents=["hermes"])} == {
        legacy, "orphan-event"}
    assert {r["event_id"] for r in idx.search_hybrid("alpha", sessions, agents=["claude_code"])} == {claude}


def test_source_labels_for_known_and_unknown_places(tmp_path, monkeypatch):
    store, idx, ids = _labels_db(tmp_path, monkeypatch)
    tools = ContextTools(store, idx, None, None, _Engine("hermes"))

    result = json.loads(tools._context_search(
        {"query": QUERY, "session": "all", "segment": "all", "k": 10}, "hermes-cli"))
    labels = {item["event_id"]: item["source"] for item in result}

    claude_time = _local_time("2026-11-01T09:05:00+00:00")
    cli_time = _local_time("2026-11-01T09:06:00+00:00")
    unknown_time = _local_time("2026-11-01T09:07:00+00:00")
    assert labels[ids["claude"]] == f"claude_code · {claude_time} · ~/proj/sub"
    assert labels[ids["cli"]] == f"hermes · {cli_time} · cli"
    assert labels[ids["unknown"]] == f"hermes · {unknown_time}"


def test_fetch_event_hides_foreign_events_from_isolated_reader(tmp_path, monkeypatch):
    path = str(tmp_path / "memory.db")
    store = S.ContextStore(path, embedding_dim=2)
    store.create_session("claude-sess", "cli", agent="claude_code", cwd=os.path.join(HOME, "work"))
    store.create_session("hermes-sess", "cli")
    foreign = _add(store, "hermes-sess", "seg-hermes", "foreign payload")

    isolated = ContextTools(store, None, None, None, _Engine("claude_code", "isolated"))
    result = json.loads(isolated._fetch_event({"event_id": foreign}))
    assert result == {"error": "Event not available: this agent reads only its own records (isolated mode)"}

    shared = ContextTools(store, None, None, None, _Engine("claude_code", "shared"))
    payload = json.loads(shared._fetch_event({"event_id": foreign}))
    assert payload["content"] == "foreign payload"
    assert payload["source"] == f"hermes · {_local_time(payload['timestamp'])} · cli"


def test_segment_expansion_labels_its_session(tmp_path, monkeypatch):
    store, idx, ids = _labels_db(tmp_path, monkeypatch)
    tools = ContextTools(store, idx, None, None, _Engine("hermes"))

    result = json.loads(tools._expand_context(
        {"mode": "segment", "seed_event_id": ids["claude"]}, "hermes-cli"))
    assert result["session_id"] == "claude-sess"
    assert result["source"] == f"claude_code · {_local_time('2026-11-01T09:05:00+00:00')} · ~/proj/sub"

    hidden = json.loads(ContextTools(store, idx, None, None,
                                     _Engine("codex", "isolated"))._expand_context(
        {"mode": "segment", "seed_event_id": ids["claude"]}, "codex-sess"))
    assert hidden == {"error": "Event not available: this agent reads only its own records (isolated mode)"}


def test_neighbors_drop_foreign_sessions_only_under_isolation(tmp_path, monkeypatch):
    path = str(tmp_path / "memory.db")
    store = S.ContextStore(path, embedding_dim=2)
    store.create_session("claude-sess", "cli", agent="claude_code", cwd="/work")
    store.create_session("hermes-sess", "cli")
    seed = _add(store, "claude-sess", "seg-claude", "seed question")
    local = _add(store, "claude-sess", "seg-claude", "local answer")
    foreign = _add(store, "hermes-sess", "seg-hermes", "foreign answer")
    graph = G.ExecutionGraph(path)
    graph.add_edge(seed, local, "follows", "claude-sess")
    graph.add_edge(seed, foreign, "follows", "claude-sess")

    isolated = json.loads(ContextTools(store, None, None, graph, _Engine("claude_code", "isolated"))
                          ._expand_context({"seed_event_id": seed}, "claude-sess"))
    assert [item["event_id"] for item in isolated] == [local]

    shared = json.loads(ContextTools(store, None, None, graph, _Engine("claude_code", "shared"))
                        ._expand_context({"seed_event_id": seed}, "claude-sess"))
    assert {item["event_id"] for item in shared} == {local, foreign}
    by_id = {item["event_id"]: item for item in shared}
    assert by_id[local]["source"].startswith("claude_code · ")
    assert by_id[foreign]["source"].startswith("hermes · ")

    foreign_seed = json.loads(ContextTools(store, None, None, graph, _Engine("codex", "isolated"))
                              ._expand_context({"seed_event_id": seed}, "codex-sess"))
    assert foreign_seed == {"error": "Event not available: this agent reads only its own records (isolated mode)"}


def test_find_last_active_session_ignores_other_agents(tmp_path):
    store = S.ContextStore(str(tmp_path / "memory.db"))
    store.create_session("old-hermes", "cli")
    store.create_session("new-claude", "cli", agent="claude_code")
    conn = _connect(store)
    try:
        conn.execute("UPDATE sessions SET last_active='2026-01-01T00:00:00+00:00' WHERE session_id='old-hermes'")
        conn.execute("UPDATE sessions SET last_active='2026-02-01T00:00:00+00:00' WHERE session_id='new-claude'")
        conn.commit()
    finally:
        conn.close()

    assert store.find_last_active_session(agent="hermes") == "old-hermes"
    assert store.find_last_active_session() == "new-claude"
    assert store.find_last_active_session(exclude_session_id="new-claude", agent="hermes") == "old-hermes"
    assert store.find_last_active_session(agent="codex") is None


@pytest.mark.parametrize("mode, expected", [("shared", {}), ("isolated", {"agents": ["hermes"]})])
def test_bootstrap_probe_respects_isolation(tmp_path, mode, expected):
    from weftctx_plugin.config import PluginConfig
    from weftctx_plugin.weftctx.core import WeftCore
    values = {"pass_through_overhead_initial": 0, "llm_enrichment_enabled": False,
              "reranker_enabled": False, "bootstrap_probe_enabled": True,
              "agent_hermes_read": mode}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / "probe.db"), config=cfg)
    calls = []
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.search_global = lambda query, top_k=None, **kw: calls.append(kw) or []
    eng.store.count_events = lambda session_id: 1
    eng.on_session_start("probe-sess")
    try:
        eng._gather_retrieval("what did we decide about the cache")
    except Exception:
        pass  # only the probe call matters here
    finally:
        for attr in ("_embed_executor", "_enrichment_executor"):
            executor = getattr(eng, attr, None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
    assert calls == [expected]

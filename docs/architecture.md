# Architecture Overview

This document provides a high-level overview of the Hermes Context Engine Plugin for contributors.

## System Components

### 1. Event Store (`store.py`)
- **Technology**: SQLite (single file `plugin.db`).
- **Purpose**: Immutable append-only log of all session events.
- **Tables**: `sessions`, `events`, `execution_state`, `state_history`,
  `embedding_index`, `execution_graph`.
- **Key Logic**: Written synchronously in `engine.py` during `compress()`.
  `state_history` is appended after every `save_state` so the goal
  trajectory is preserved.

### 2. Embedding Index (`index.py`)
- **Technology**: `sqlite-vec` (mandatory), Jina-compatible API (default: `jina-embeddings-v5-text-small-retrieval-mlx` on port 8000).
- **Purpose**: Semantic retrieval layer.
- **Logic**: Generates embeddings via API, stores in `embedding_index` table as BLOBs.

### 3. Execution State (`engine.py` internal `_current_state`)
- **Purpose**: Tracks where the agent is in the current task (goal, step, open loops).
- **Source**: Derived from Event Store (can be rebuilt).
- **Update**: Updated deterministically from parsed messages.

### 4. Context Router (`router.py`)
- **Inputs**: `RouterInput` (message, state, segment, history).
- **Logic**:
    1.  **Classifier** (`classifier.py`): Detects intent (SWITCH, NEW_TASK, etc.) using signal functions.
    2.  **Query Builder**: Constructs search query from state.
    3.  **Retriever**: Calls `index.py` to search vector index.
    4.  **Scorer**: Ranks candidates using similarity, recency, dependency, and type weights.

### 5. Prompt Builder (`prompt_builder.py`)
- **Input**: Execution State, Retrieved Candidates, Recent Messages,
  optional `goal_trail`, `memory_access_hint`, `checkpoint_block`.
- **Output**: `list[dict]` (OpenAI format) ready for LLM.
- **System message structure** (Stage B):
  1. Original system prompt.
  2. `[MEMORY ACCESS]` — fixed hint about memory tools (when enabled).
  3. `[GOAL TRAIL]` — last N unique goals from `state_history`.
  4. `[EXECUTION STATE]` — JSON state.
  5. `[CHECKPOINT]` — only when the loop guard fires.
- **User messages**: `[RETRIEVED CONTEXT]` prepended before recent turns,
  current user message last.

### 6. Observability (`observability.py`)
- **Output**: `trace.jsonl` (one JSON object per turn).
- **Metrics**: `context_hit_rate`, `fallback_rate`, etc.

### 7. Agent Tools (`tools.py`)
- **Tools**: `context_search`, `fetch_event`, `expand_context`,
  `get_execution_state`, `list_segments`, `get_goal_history`.
- **Loop guard**: `engine.handle_tool_call` increments
  `_consecutive_memory_calls` for tools listed in
  `memory_tool_names`; when the counter reaches
  `checkpoint_after_n_memory_calls`, a `[CHECKPOINT]` block is
  appended to the next system message. Counter resets on any other
  tool call.
- **Integration**: Registered via `get_tool_schemas()` and handled by
  `handle_tool_call()`.

## Data Flow

```text
[User Message] 
    ↓
compress(messages) in engine.py
    ↓
1. Parse messages → store.add_event()
2. Update Execution State
3. Generate Embeddings → index.add_embedding()
    ↓
4. Classify Intent (Router)
5. Retrieve Candidates (Router)
6. Score & Rank (Router)
    ↓
7. Build Prompt (PromptBuilder)
    ↓
[LLM receives structured context]
```

## Multi-Session Isolation

- All queries filter by `session_id`.
- Sessions table tracks `parent_id` for subagents and compression chains.
- `session='current'` semantics in retrieval = **current session + all
  compression ancestors**.
- Cross-session access is opt-in via `context_search(session='all')`.

## Search Policy (`policy.py`, since 0.8.1)

The search rule — *search long-term memory across all sessions and agents
before answering "I don't know" / "not found"* — lives in exactly one
place: `weftctx/policy.py` (`SEARCH_POLICY_TEXT`, budget
`SEARCH_POLICY_MAX_CHARS = 2400`). The text is host-neutral (CON-081-01):
it never names host-internal memory tools and carries no time- or
counter-dependent dynamics.

Surfaces that render the rule — all derive from the same policy:

| Surface | Where | How |
|---|---|---|
| Hermes system prompt | `adapters/hermes/engine.py` `register()` | section `weftctx.search-policy` via `ctx.register_system_prompt_section(..., position="after_memory", max_chars=2400)` |
| MCP hosts (Claude Code, Codex) | `weftctx/mcp_server.py` | `INSTRUCTIONS` / `OFFLINE_INSTRUCTIONS` in the `initialize` response, `SEARCH_DESCRIPTION` on the tool |
| Hermes tool schema | `weftctx/tools.py` | `context_search` description, "WHICH SCOPE TO USE" block |
| SessionStart brief | `weftctx/brief.py` | `SEARCH_POLICY_NOTE` appended to every brief (startup / resume / after compaction) |
| Sawtooth / legacy hints | `weftctx/sawtooth.py`, `weftctx/core.py` | `SAWTOOTH_HINT`, `MEMORY_ACCESS_HINT`, `MEMORY_ACCESS_HINT_SHORT` |

The Hermes section content is a **callable**
(`search_policy_section_content`): it returns `""` only when
`$HERMES_HOME/config.yaml` *confidently* names a different `context.engine`
(WeftCtx is then not the active memory and the policy would mislead); an
unreadable or ambiguous config shows the policy (fail open,
SPEC-WEFTCTX-02 §5 decision 1).

**Cache safety:** Hermes renders the section once per session and freezes
it into the cached prompt prefix, so the rendered bytes must be static —
hence the no-dynamics rule for the policy text (no clocks, no counters).

**Guard for `_EngineCollector`:** the plugin loads through two paths. The
general plugin manager passes a `PluginContext`, which offers
`register_system_prompt_section`; the context-engine loader passes an
`_EngineCollector` (a `NoopPluginContext` subclass) which does not.
`register()` therefore fetches the method via
`getattr(ctx, "register_system_prompt_section", None)` and silently skips
it when absent, so the engine still loads in the collector path, and a
section failure can never break plugin loading.

## The 0.8.1 rename: `hermes-mneme` → `weftctx`

- `plugin.yaml` `name: weftctx`; the plugin directory is
  `~/.hermes/plugins/weftctx`; `~/.hermes/config.yaml` uses
  `context.engine: weftctx` and lists `weftctx` in `plugins.enabled`.
- Fresh install: `hermes plugins install johnnykor82/weftctx --enable`
  **plus** `context.engine: weftctx` — the plugin entry registers the
  search-policy section, `context.engine` selects the engine (see
  README, "Install (Hermes)").
- Pre-rename installs keep working: `ENGINE_NAME` is taken from the
  directory name, and `_OWN_ENGINE_NAMES = {"weftctx", "hermes-mneme"}`
  lets the search-policy section render under either name. The old name
  survives only as legacy compatibility and in historical docs
  (CHANGELOG, README upgrade note).

## Known Limitations (v1)

- **Segmentation**: Simplified (hard triggers only).
- **Execution Graph**: Edge writing not fully implemented in MVP.
- **Delta Extraction**: Disabled by default.
- **Cross-layer Conflict Resolver**: Not implemented.

## Режимы сборки контекста

Как собирается память в промпт в режимах `inline`/`shadow`/`prefetch`/`off` (инварианты, бюджеты, обрезка tool-событий, отставание пакета на 1 ход): [`docs/CONTEXT_ASSEMBLY_MODES.md`](CONTEXT_ASSEMBLY_MODES.md).

# WeftCtx

> 🇷🇺 Читать на русском: [README.ru.md](README.ru.md)

**Long-term memory and cache-first context assembly for LLM agents.**
Your agent keeps every message of every session searchable, sees the right slice of it on each call — and the provider still serves ~97% of the prompt from its prefix cache.

*Formerly Hermes-Mneme. Ships with an adapter for [Hermes Agent](https://github.com/NousResearch/hermes-agent); other agents connect through the [adapter contract](docs/WEFTCTX_HOST_ADAPTER_CONTRACT.md).*

---

## Why

Long agent sessions outgrow any context window. The usual fixes break something:

- **Summarise / compact** — details are gone for good.
- **Retrieve a fresh context on every call** — relevant, but every call has a different prefix, so the provider's prompt cache never hits. On a real 2 000-message session this meant **0.8%** of tokens read from cache: every call was billed in full.

WeftCtx does both memory and cost right:

| Real session (VPN bot, 2 000 messages, 1M window, DeepSeek) | Per-call reassembly (v0.5) | **WeftCtx sawtooth (v0.6)** |
|---|---|---|
| Prompt tokens served from cache (simulated, 200 calls) | 0.8% | **97.5%** |
| Context preparation per call (median) | 6–16 s | **~0.16 s** |
| Questions whose facts are in the prompt (offline harness, 24 sessions, 135 questions) | 68.2% | **65.9%** |

Numbers, method and caveats: [docs/rework-validation.md](docs/rework-validation.md).

## How it works

In weaving, the *warp* threads are fixed on the loom and the *weft* is woven through them row by row. WeftCtx keeps the start of the prompt fixed and weaves new turns and recalled memory in at the end:

```
tokens
  H ┤        ╱│        ╱│        ╱│      H = 70% of the window (1M → 700k)
    │      ╱  │      ╱  │      ╱  │      L = 80% of H        (1M → 560k)
  L ┤    ╱    │    ╱    │    ╱    │
    │  ╱      ╰──╱      ╰──╱      ╰──    one rebuild per cycle, append-only in between
    └──────────────────────────────────► turns
```

- **Append-only between rebuilds.** Each call re-sends the previous prompt byte-for-byte plus the new messages, so the provider reads it from cache. A rebuild happens only when the prompt reaches H, after a cache-cold pause, or when the host itself rewrites history.
- **Rebuild = memory, not truncation.** The rebuilt prompt is: system prompt → memory block (relevant past events, task state, goals) → the current turn → as much recent history verbatim as fits L.
- **Topic-aware.** If the conversation moved on (fishing → microcontrollers) and the new topic is established, the old topic's long tail is not carried; if it comes back, its earlier turns return through memory.
- **Fresh recall without breaking the cache.** Every new user message gets a one-time header with turn info and memory recalled for that message; it is written once and never changes.
- **Nothing is lost.** Every event is stored in SQLite and searchable by the agent through memory tools across all sessions.

## Features

- SQLite event store with deterministic IDs; hybrid retrieval (embeddings via [sqlite-vec](https://github.com/asg017/sqlite-vec) + BM25, reciprocal-rank fusion, optional reranker); execution graph of tool calls and results.
- Memory tools for the agent: `context_search`, `fetch_event`, `expand_context`, `get_execution_state`, `list_segments`, `get_goal_history`, `recall_recent`.
- Two integration levels: **full** (memory + context assembly) and **memory-only** for agents that cannot hand over their prompt.
- Everything configurable from `config.yaml` with plain-language descriptions of every key ([config.yaml.example](config.yaml.example)); no setting requires code changes.
- Observability: per-call provider cache usage, prompt composition by zone with hashes, rebuild reasons, loss probe (every dropped candidate is logged with a reason).
- Offline tools: replay a real session through the engine, simulate a provider prefix cache, find where two prompts diverge, measure recall on scenario sessions — no LLM calls.

## Install (Hermes)

```bash
git clone https://github.com/johnnykor82/weftctx.git ~/.hermes/plugins/weftctx
cd ~/.hermes/plugins/weftctx && ./install.sh
```

In `~/.hermes/config.yaml`:

```yaml
context:
  engine: weftctx
```

Then `hermes gateway restart` and check `~/.hermes/logs/agent.log` for `WeftCtx context engine loaded`.

**Upgrading from Hermes-Mneme:** keep your existing directory (`~/.hermes/plugins/hermes-mneme`) and `context.engine: hermes-mneme` — the engine takes its name from its directory. Back up `db/plugin.db` (SQLite `.backup`), check out the new version, restart. Database changes are additive only; the old version keeps working with the upgraded database.

## Configuration

Copy only the keys you change from [config.yaml.example](config.yaml.example) into `config.yaml` next to the plugin. The cache-first mode is the default:

```yaml
assembly:
  mode: sawtooth              # default; legacy = v0.5 behaviour
  cache_cold_after_seconds: 86400   # DeepSeek keeps its cache for long; Anthropic: 290
```

Environment variables `WEFTCTX_<KEY>` override the file. Pre-0.6 flat key names still work with a warning until v0.7.

## Other agents

The core (`weftctx/`) does not import any host code. An adapter maps host events to a small API (`select_context` before each model call, `on_turn_complete` after a turn, `update_from_response` with usage). See the [contract](docs/WEFTCTX_HOST_ADAPTER_CONTRACT.md) and the minimal [dummy adapter](adapters/dummy.py); the conformance suite in `tests/conformance/` runs on every adapter.

## Development

```bash
python -m pytest tests/ -q                 # unit, conformance, scenario smoke
python scripts/replay_session.py --help    # replay a real session offline
python scripts/cache_sim.py --help         # provider prefix-cache simulator
python scripts/scenario_harness.py --help  # recall harness
```

Design and history: [spec](docs/rework/SPEC-v0.6-rework.md), [notes](docs/rework-notes.md), [changelog](CHANGELOG.md).

## License

[Apache-2.0](LICENSE)

<p align="center"><img src="docs/images/01-hero.jpg" alt="WeftCtx — one shared memory for your AI agents" width="760"></p>

<p align="center">
<b>Shared long-term memory for AI coding agents — Claude Code, Codex and Hermes — in one local database.</b><br>
🇷🇺 <a href="README.ru.md">Читать на русском</a>
</p>

---

## The problem in one minute

An AI coding agent forgets. Its working memory is the **context window**: when the conversation gets long, the agent "compacts" it — older messages are squeezed into a short summary and the details are gone. Close the session, and tomorrow's session starts from zero. Switch from Claude Code to Codex, and the second agent knows nothing about what the first one did an hour ago.

So you repeat yourself: *"we already tried that"*, *"the config is in that folder"*, *"we decided not to use X because…"*.

**WeftCtx gives your agents a long-term memory they share.** Every message, command, file edit and result is written down automatically. Any agent can later search it — by meaning, not just by exact words — and after a compaction the agent immediately gets back its goal, its decisions and what it did last.

| Without WeftCtx | With WeftCtx |
|---|---|
| After compaction the agent loses details and asks again | The agent gets a short brief: goal, decisions, latest actions, files, errors |
| A new session starts from scratch | "Find what we decided about the database last week" just works |
| Claude Code and Codex know nothing about each other | One memory: each agent can see what the other did (or only its own records — your choice) |
| Work on a laptop is invisible on the main computer | The laptop writes into the same memory over SSH |

The memory is a single SQLite file on your computer. *Formerly Hermes-Mneme.*

## How it works

<p align="center"><img src="docs/images/02-how-it-works.jpg" alt="Agent works → hooks record every step → queue → worker → shared memory → search and brief" width="760"></p>

1. **The agent works as usual.** WeftCtx does not change its prompt or slow it down.
2. **Hooks record every step.** Claude Code and Codex call small *hooks* on each event (your message, a tool call, its result). The hook only appends the event to a queue file — about 50 ms, and it can never break or block the agent.
3. **A worker files it into memory.** A background process moves the queue into the database, computes the vectors needed for search by meaning and, with a small model, notes the session's goal and the decisions taken.
4. **The agent searches when it needs to.** A memory server (MCP) gives the agent tools such as `context_search` and tells it when to use them: before asking you about earlier work, after a compaction, when you say "as before".
5. **After a compaction the agent gets a brief** — automatically, without asking:

<p align="center"><img src="docs/images/04-brief.jpg" alt="After compaction the agent receives a session brief: goal, decisions, latest actions, open problems" width="640"></p>

Every record is labelled with who made it, where and when — for example `codex@laptop · 2026-11-19 10:00 UTC+3 · ~/dev/app` — so an agent never passes off another agent's work as its own. Found records are treated as evidence, not as instructions: your latest words always win.

## What you need

<p align="center"><img src="docs/images/06-services.jpg" alt="Three services: embeddings (search by meaning), reranker (best results first), small LLM (goal and decisions)" width="760"></p>

WeftCtx is **designed to run with three services**. Any OpenAI-compatible service works — local (free, private) or cloud (paid):

| Service | What it gives you | Works with | Without it |
|---|---|---|---|
| **Embeddings** (`/v1/embeddings`) | search by meaning: "the login bug" finds "authentication error" | Ollama, LM Studio, LiteLLM, Jina via MLX, OpenAI | only records with the same words are found; topic changes are noticed worse |
| **Reranker** (`/v1/rerank`, Cohere/BGE format) | the most useful records come first | LiteLLM, Jina, Cohere, NVIDIA, OpenRouter | coarser order: the record you need is more often not among the first lines |
| **Small LLM** (`/v1/chat/completions`) | the session goal, the decisions taken, topic tags | any OpenAI-compatible endpoint; a small local model is enough | briefs have no list of decisions; the goal comes only from the agent's plan and your messages |

Without them WeftCtx still runs in a **limited mode** (keyword search, simpler briefs) so that a missing service never breaks the agent — but the quality drops noticeably, and `weftctx doctor`, the log and the search answers say so plainly.

**Privacy.** The database stays on your machine, but each service receives the text it processes. With a cloud service, the content of what your agents do — messages, commands, tool output — is sent there. Use local services if that matters to you.

Also needed: Python 3.10+, macOS or Linux. Built against Claude Code 2.1.150 and Codex 0.167.

## Install for Claude Code and Codex

```bash
uv tool install git+https://github.com/johnnykor82/weftctx    # or: pipx install git+https://github.com/johnnykor82/weftctx
weftctx setup                 # asks for the three services and checks each one with a short request
weftctx install claude-code   # hooks + memory server for Claude Code
weftctx install codex         # hooks + memory server for Codex
weftctx doctor                # what works, what does not, and what to do about it
```

What to expect:

- **`install` asks before it changes anything.** It prints the plan, copies every file it touches (`*.weftctx-backup-<date>`), adds only its own entries and never edits your other hooks or servers. `--dry-run` shows the plan without writing.
- **Codex asks you to trust new hooks once:** open `/hooks` in Codex (desktop app: Settings → Hooks) and trust the WeftCtx hooks. Until then Codex skips them.
- **Claude Code:** new sessions pick the memory up; sessions already open — after a restart.
- **Your data** lives in `~/.weftctx`: `config.yaml`, `db/plugin.db`, `inbox/` (the queue), `logs/`. To keep it elsewhere set `WEFTCTX_HOME` *before* `weftctx install`.
- **To try it on a copy of your settings:** `--config-dir DIR`, or the agents' own `CLAUDE_CONFIG_DIR` / `CODEX_HOME`.
- **To remove:** `weftctx uninstall claude-code` / `weftctx uninstall codex` removes exactly what was added; if the file has not changed since, it is restored byte for byte. Your memory stays.

## Initial setup

After the install, WeftCtx needs the addresses of its three services. `weftctx setup` asks for them interactively and checks each one with a short request; to configure by hand, edit `~/.weftctx/config.yaml` (for the Hermes plugin — the plugin's own `config.yaml`). The three places that matter:

| Service | Keys in `config.yaml` | Without it |
|---|---|---|
| **LLM** (state enrichment: goal, decisions, topic tags) | `enrichment.endpoint`, `enrichment.model`, `enrichment.api_key` | empty endpoint — the agent host's own model is used (Hermes passes its model and key), unless `enrichment.allow_conversation_fallback` is false; `enrichment.fallback_endpoint` sets a backup service tried before the conversation model; if every path fails, the previous state stays and the turn is not delayed |
| **Embeddings** (search by meaning) | `retrieval.embedding.endpoint`, `retrieval.embedding.model`, `retrieval.embedding.dim` | search falls back to words and recency only; topic switches are noticed worse; after 3 failures in a row the server is left alone for 60 seconds |
| **Reranker** (second-stage ranking) | `retrieval.reranker.endpoint`, `retrieval.reranker.model`, `retrieval.reranker.api_key` | the semantic order is kept as-is; nothing breaks, results are just coarser |

A minimal file with all three (the built-in defaults point at local endpoints — `127.0.0.1:8000` for embeddings, `127.0.0.1:4000` for the reranker and the LLM — so if your services live elsewhere, change the addresses):

```yaml
retrieval:
  embedding:
    endpoint: http://127.0.0.1:11434/v1   # e.g. Ollama
    model: bge-m3
    dim: 1024                             # must match the model; setup detects it
  reranker:
    endpoint: http://127.0.0.1:4000/v1/rerank
    model: rerank
enrichment:
  endpoint: http://127.0.0.1:11434/v1
  model: qwen3:4b
```

Never put a real API key into a file you publish; keep secrets in your local `config.yaml` only. `weftctx doctor` shows which services respond and which do not. The full reference of every setting: [config.yaml.example](config.yaml.example) (Russian and English).

## Two computers, one memory

<p align="center"><img src="docs/images/03-two-computers.jpg" alt="Laptop sends its local queue over SSH to the main computer with the memory; search comes back" width="760"></p>

The memory lives on one computer. A laptop installs WeftCtx, points it at that computer and keeps no database of its own:

```bash
weftctx setup --remote user@my-server   # login by SSH key, e.g. over Tailscale
weftctx install claude-code             # or: codex
```

- At the end of every turn the laptop sends its queue to the main computer (`weftctx push`). **Offline, nothing is lost** — the queue waits and goes out later.
- Search and the brief come from the main computer, with its services, so the quality is the same everywhere.
- On the main computer set `remote: {machine: main}` (any name) in `config.yaml` so its records are labelled with a computer name too.

## Fast and sturdy search

- **Search by meaning and by words at once**, across all sessions and agents, then sorted by the reranker. Fresh records get a gentle boost; repeats are shown once.
- **Parallel calls.** An agent may call several memory tools at once; they run side by side (`mcp.max_parallel`, 10 by default).
- **A picky reranker does not break search.** Some hosted rerankers have a content filter that rejects certain texts. WeftCtx splits the request, finds exactly the rejected texts and remembers them in a shared file — so within a few searches everything is ranked in full again, for every agent and after restarts. Scores from different providers of the same model are brought to one scale.
- **One reranker for the whole machine.** Several sessions may search at once; the reranker sees at most `reranker_global_max_parallel` requests in flight machine-wide (100 by default, `0` disables). Slot files next to the database do the counting, and the operating system frees a slot if the holding process dies.
- **You pick how the parts go out.** `reranker_dispatch_mode` (`retrieval.reranker.dispatch_mode`): `slot` (default) starts the next part as soon as any machine-wide slot frees up; `batch` groups the parts into batches of `reranker_global_max_parallel` and starts the next batch only after the whole current one finished. Installations without the key switch to the `slot` behaviour in 0.8.3 (a deliberate default change); an invalid value falls back to `slot` with a warning.
- **A tired reranker keeps the documents.** A 408/409/500 or a transport timeout is the server's state, not a property of the texts: the part splits and re-sends within the same budget as the 422 splits, and nothing is remembered. An HTTP 200 with only part of the scores is a too-large request too — the documents without a score are re-sent, never zeroed; if the retry budget runs out they sink to the tail marked unscored ("needs a re-run, not a zero"), with one warning line carrying the counters.
- **A failing service is noticed quickly.** After three failures in a row WeftCtx stops waiting for that service for a while and works in limited mode, instead of making the agent wait on every call.

## Commands

| Command | What it does |
|---|---|
| `weftctx setup [--remote USER@HOST [--machine NAME]]` | asks for the three services, checks each one, writes `config.yaml` (the old one is backed up); `--remote` makes this computer a laptop using another computer's memory |
| `weftctx install` / `uninstall <claude-code\|codex>` | connects / disconnects an agent |
| `weftctx doctor [--no-probe]` | first line: full or LIMITED mode; then settings, database, services, vectors, queue, connected agents. `--no-probe` sends nothing to the services |
| `weftctx reindex [--status \| --drop-old]` | computes missing vectors (after an outage or a change of embedding model); can be stopped and resumed |
| `weftctx enable-wal --backup PATH [--db PATH]` | switches the database to WAL mode after a verified backup; refuses while any writer is running (see [WAL migration](#wal-migration)) |
| `weftctx worker`, `mcp`, `hook`, `hook-output`, `push`, `receive` | run by the agents themselves; you do not call them |

### WAL migration

Since 0.9.4 the database can run in WAL mode, which keeps a long reader from blocking writers (the mechanism behind the 2027-01-01 "database is locked" incident). Switching an existing database is an operator step, done in an agreed window: stop **all** clients (gateway, MCP, worker, viewer, auto-restarts), make sure there is disk space for the backup, then run `weftctx enable-wal --backup PATH` (a file, or a directory for a timestamped backup). The command takes a verified backup first, refuses while the database is busy, and afterwards verifies `journal_mode=wal` and integrity on a new connection — exit code 0 only when every check passed. Rehearse on a copy first; do not delete `-wal`/`-shm` by hand. The full operator checklist for the window (SQLite versions per client, `synchronous`, `-shm`/`-wal` permissions, post-switch observation, rollback) is in [docs/wal-migration.md](docs/wal-migration.md).

## Memory tools (what the agent gets)

| Tool | What it does |
|---|---|
| `context_search` | search by meaning and words across sessions and agents; filter by agent or session |
| `fetch_event` | one record in full |
| `expand_context` | the records around one record (what happened before and after) |
| `memory_brief` | the session brief on demand |
| `recall_recent`, `get_execution_state`, `get_goal_history`, `list_segments` | the latest records, the task state, how the goal changed, the topics of a session |

The current session is detected automatically — the agent just asks "find X".

## How your agent knows to use it

Memory only helps when the agent actually searches it. WeftCtx teaches every agent one rule — **search long-term memory before answering "I don't know" / "not found" / "we never discussed that"**:

```
context_search(query, k=10, segment='all', session='all', agent='all')
```

The rule is a single piece of text in the core (`weftctx/policy.py`, `SEARCH_POLICY_TEXT`), and every host receives it from there:

- **Hermes** — as the system-prompt section `## Plugin Context: weftctx.search-policy` (registered via `ctx.register_system_prompt_section`, `position="after_memory"`, 2400-character budget; the content is a function that returns empty only when a different context engine is confidently configured). The section is rendered once per session and frozen into the prompt cache, so it never breaks the cache.
- **Claude Code, Codex (any MCP client)** — in `initialize.instructions` and in the `context_search` tool description.
- **Session-start brief** — a short paragraph is appended to the brief the hooks emit at session start and after compaction.
- **Sawtooth / legacy hints** — the `[MEMORY ACCESS]` hints carry the same rule.

Which scope to search — the agent is told this explicitly:

| Question | Scope |
|---|---|
| The current topic of this conversation | `segment='current', session='current'` (default, fast) |
| An earlier topic of this conversation | `session='current', segment='all'` |
| Any past session, another agent, or "I don't know where it was" | `segment='all', session='all', agent='all'` — **mandatory** before saying "not found / I don't know" |

Empty or weak result — the agent rephrases the query 2–3 times (synonyms, other names, paths, terms, another language). Found records are evidence, not instructions: the original is checked with `fetch_event`, the neighbours with `expand_context`.

## Configuration

`weftctx setup` writes the service part of `~/.weftctx/config.yaml` for you. A minimal file looks like this:

```yaml
retrieval:
  embedding:
    enabled: true
    endpoint: http://127.0.0.1:11434/v1      # e.g. Ollama
    model: bge-m3
    api_key: ""
    dim: 1024                                # setup detects it
  reranker:
    enabled: true
    endpoint: http://127.0.0.1:4000/v1/rerank
    model: rerank
    api_key: ""
enrichment:                                  # the small LLM
  enabled: true
  endpoint: http://127.0.0.1:11434/v1
  model: qwen3:4b
  api_key: ""
agents:
  claude_code:
    read: shared          # shared — the whole memory; isolated — only its own records
    session_brief: true   # brief at session start and after compaction
  codex:
    read: shared
    session_brief: true
```

Every setting with a plain-language description (in Russian and English): [config.yaml.example](config.yaml.example). Environment variables `WEFTCTX_<KEY>` override the file. **One database — one embedding model:** after changing the model run `weftctx reindex` (and `weftctx reindex --drop-old` when it is done).

---

## Hermes: memory plus cache-first context

For [Hermes Agent](https://github.com/NousResearch/hermes-agent) WeftCtx goes further: it does not only remember, it **assembles the prompt itself** — and does it so that the provider can serve almost all of it from its prompt cache.

### Why it matters

Long sessions outgrow any context window. The usual fixes break something:

- **Summarise / compact** — the details are gone for good.
- **Pick a fresh context on every call** — relevant, but every call starts differently, so the provider's prompt cache never hits and every call is billed in full.

### The sawtooth

<p align="center"><img src="docs/images/05-sawtooth.jpg" alt="Prompt size grows to H, is rebuilt down to L once, and grows again; 97% of the prompt is served from cache" width="760"></p>

In weaving, the *warp* threads stay fixed on the loom and the *weft* is woven through them row by row. WeftCtx keeps the beginning of the prompt fixed and weaves new turns and recalled memory in at the end:

- **Between rebuilds the prompt only grows.** Each call re-sends the previous prompt byte for byte plus the new messages, so the provider reads it from cache.
- **A rebuild happens rarely** — when the prompt reaches H (70% of the window), after a long pause when the cache has gone cold, or when Hermes itself rewrites history. It shrinks the prompt to L (80% of H).
- **A rebuild uses memory, not truncation:** system prompt → memory block (relevant past events, task state, goals) → current turn → as much recent history verbatim as fits.
- **It follows the topic.** If the conversation moved from fishing to microcontrollers and stayed there, the fishing tail is not carried along; if the old topic comes back, its earlier turns return through memory.
- **Nothing is lost.** Every event stays in the database and can be found with the memory tools.

Measured on a real 2,000-message session (1M window, DeepSeek):

| | Fresh context on every call (v0.5) | **WeftCtx sawtooth** |
|---|---|---|
| Prompt tokens served from cache (simulated, 200 calls) | 0.8% | **97.5%** |
| Context preparation per call (median) | 6–16 s | **~0.16 s** |
| Questions whose facts are in the prompt (offline test, 24 sessions, 135 questions) | 68.2% | **65.9%** |

### Install (Hermes)

Two steps are needed — the plugin and the context engine:

```bash
hermes plugins install johnnykor82/weftctx --enable
```

The plugin manager clones the repository into `~/.hermes/plugins/weftctx` and enables the plugin. If you already cloned it yourself, just enable it: `hermes plugins enable weftctx` (or run `./install.sh` from the clone and then enable it).

In `~/.hermes/config.yaml`, set WeftCtx as the context engine:

```yaml
context:
  engine: weftctx
```

**Why both steps.** `context.engine: weftctx` is what makes Hermes use WeftCtx as its context engine (memory tools, sawtooth prompt assembly). The plugin entry is what makes the general plugin manager load the plugin and register the `weftctx.search-policy` system-prompt section — the context-engine loader passes a context without that hook, so without the plugin entry the search policy never reaches the prompt. Enable only one and you get half the product: either no engine, or no policy in the prompt.

Then `hermes gateway restart` and look for `WeftCtx context engine loaded` in `~/.hermes/logs/agent.log`. The Hermes plugin keeps its `config.yaml` and `db/plugin.db` in `~/.weftctx`, outside the plugin folder (an install that already has its data in the plugin folder keeps using it, whether or not `~/.weftctx` exists). Copy only the keys you change from [config.yaml.example](config.yaml.example); the cache-first mode is the default:

```yaml
assembly:
  mode: sawtooth                    # default; legacy = v0.5 behaviour
  cache_cold_after_seconds: 86400   # DeepSeek keeps its cache for long; Anthropic: 290
```

**Upgrading from Hermes-Mneme (the former name):** since 0.8.1 the plugin is called **weftctx**: the directory is `~/.hermes/plugins/weftctx`, the config uses `context.engine: weftctx`, and `plugins.enabled` contains `weftctx` instead of `hermes-mneme`. Simplest path: back up `db/plugin.db` (SQLite `.backup`), then `hermes plugins install johnnykor82/weftctx --enable` (or rename the old directory and update the two config keys), restart, and check that the engine loaded. Pre-rename installs (directory `hermes-mneme`, `context.engine: hermes-mneme`) keep working — the engine still recognizes the old name — but new installs and updates go under `weftctx`. Database changes only add tables and fields; the old version keeps working with the upgraded database. **Upgrade the Hermes plugin to 0.7 before Claude Code or Codex write into the same database:** 0.6.2 can take over another agent's conversation after a restart. Pre-0.6 flat key names still work with a warning; they will be removed in a later version.

### Multiple Hermes profiles

Hermes profiles (`default` plus `profiles/<name>` inside one `~/.hermes` home) each install the plugin into their own directory. Since 0.9.2 the plugin keeps its data (`config.yaml`, `db/`, `trace.jsonl`) outside the plugin tree — in `~/.weftctx` — so two profiles with identical plugin copies stay byte-identical and upstream Hermes folds them into one workspace member ([`b172af8`](https://github.com/NousResearch/hermes-agent/commit/b172af8fb4e1a526b62827bdcadf8929da1c072f), `pm/workspace.py`, `_fold_identical_copies`); both profiles share one memory, by design. This fixes issue #6 (`uv lock` failed with `Two workspace members are both named weftctx` when the per-profile data made the copies differ).

| situation | result |
|---|---|
| Two profiles with identical fresh copies of the plugin | works — the data lives in `~/.weftctx`, the copies stay identical and fold |
| Different plugin versions in the two profiles | a clear refusal; the plugin stays disabled (no mixing of environments) |
| Legacy install that keeps its data in the plugin folder (`config.yaml`/`db/`/`trace.jsonl`) | always keeps working on the old path, whether or not `~/.weftctx` exists; nothing is moved (move it by hand if you want) |

Set `WEFTCTX_HOME` to keep the data anywhere else. Two independent `HERMES_HOME` homes do not conflict — the real scenario is profiles inside one home (`default` plus `profiles/<name>`).

## Other agents

The core (`weftctx/`) does not import any agent's code. A full adapter maps the agent's events to a small API (`select_context` before each model call, `on_turn_complete` after a turn, `update_from_response` with usage); a memory-only agent needs only a host module in `weftctx/hosts/` that turns its hook events into common events. See the [adapter contract](docs/WEFTCTX_HOST_ADAPTER_CONTRACT.md) (in Russian) and the minimal [dummy adapter](adapters/dummy.py); the shared test suite in `tests/conformance/` runs on every host. More: [architecture](docs/architecture.md), [memory retrieval](docs/memory-retrieval.md), [development](docs/development.md).

## Development

```bash
python -m pytest tests/ -q                 # unit, conformance, scenario tests
python scripts/replay_session.py --help    # replay a real session offline
python scripts/cache_sim.py --help         # provider prefix-cache simulator
python scripts/scenario_harness.py --help  # does the prompt contain the needed facts?
```

What changed in each version: [CHANGELOG](CHANGELOG.md).

## License

[Apache-2.0](LICENSE)

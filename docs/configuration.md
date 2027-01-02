# Configuration Reference

Selected configuration options of the Hermes plugin. Every key with a plain-language description is in [`config.yaml.example`](../config.yaml.example), shipped defaults in [`weftctx/config.py`](../weftctx/config.py); examples below are illustrative, not deployment-specific settings.

## Configuration Sources (Priority Order)

Highest to lowest priority:

1. **Explicit constructor values** (`PluginConfig(config_dict=...)`).
2. **Environment variables** prefixed with `WEFTCTX_` (the old `HERMES_CTX_` prefix still works).
3. **Plugin YAML**: `~/.hermes/plugins/weftctx/config.yaml`.
4. **Shipped defaults**: `DEFAULT_CONFIG` in `weftctx/config.py`.

Invalid known setting values are ignored with a diagnostic; environment settings override YAML. Numeric lists such as `drift_weights` and string lists such as `memory_tool_names` accept comma-separated environment values.

## Environment Variables

All plugin settings can be set via environment variables prefixed with `WEFTCTX_` (or the old `HERMES_CTX_`).

| Variable | Description | Default | Type |
|----------|-------------|---------|------|
| `HERMES_CTX_ACTIVE_WINDOW_TOKENS` | Absolute budget; `0` selects percentage mode | `0` | Integer |
| `HERMES_CTX_CONTEXT_WINDOW_USAGE_PERCENT` | Fraction used when absolute budget is disabled | `0.70` | Float |
| `HERMES_CTX_PROTECTED_TAIL_TURNS` | Requested number of recent protected turns | `64` | Integer |
| `HERMES_CTX_STATE_BUDGET_RATIO` | Budget ratio for execution state | `0.05` | Float |
| `HERMES_CTX_RETRIEVED_BUDGET_RATIO` | Budget ratio for retrieved context | `0.30` | Float |
| `HERMES_CTX_TOKEN_COUNTER` | Declared setting; the current prompt builder uses tiktoken | `tiktoken` | String |
| `HERMES_CTX_TOKENIZER_MODEL` | Model name for tokenizer (e.g., `cl100k_base`) | `cl100k_base` | String |
| `HERMES_CTX_EMBEDDING_PROVIDER` | Provider type (`jina_compatible`, `ollama`, `openai_compatible`) | `jina_compatible` | String |
| `HERMES_CTX_EMBEDDING_MODEL` | Embedding model name | `jina-embeddings-v5-text-small-retrieval-mlx` | String |
| `HERMES_CTX_EMBEDDING_ENDPOINT` | API endpoint for embeddings | `http://127.0.0.1:8000` | String |
| `HERMES_CTX_EMBEDDING_API_KEY` | API key for embedding service | `1234` | String |
| `HERMES_CTX_EMBEDDING_DIM` | Vector dimension; must match the embedding model | `1024` | Integer |
| `HERMES_CTX_SEGMENTATION_ENABLED` | Enable session segmenter | `true` | Boolean |
| `HERMES_CTX_CENTROID_EXCLUDE_TOOL_EVENTS` | Exclude `tool_call`/`tool_output` events from the drift centroid (`segmentation.centroid_exclude_tool_events`) | `true` | Boolean |
| `HERMES_CTX_DRIFT_THRESHOLD` | Normalized embedding drift threshold for topic boundaries | `0.35` | Float |
| `HERMES_CTX_LLM_ENRICHMENT_ENABLED` | Enable LLM enrichment of state | `true` | Boolean |
| `HERMES_CTX_DELTA_EXTRACTION_ENABLED` | Reserved setting; no delta extractor is activated | `false` | Boolean |
| `HERMES_CTX_TOOL_OUTPUT_COMPRESS_THRESHOLD_TOKENS` | Token threshold to summarize tool outputs | `500` | Integer |
| `HERMES_CTX_TOOL_OUTPUT_SUMMARY_TOKENS` | Max tokens for tool output summaries | `100` | Integer |
| `HERMES_CTX_REINDEX_ON_MODEL_CHANGE` | Reindex all events on model change | `false` | Boolean |
| `HERMES_CTX_DEBUG_MODE` | Enable synchronous segmenter and full tracing | `false` | Boolean |
| `HERMES_CTX_TRACE_LOG_MAX_MB` | Max size of trace.jsonl before rotation | `10` | Integer |
| `HERMES_CTX_TRACE_LOG_MAX_ROTATIONS` | Number of rotated log files to keep | `3` | Integer |
| `HERMES_CTX_MEMORY_ACCESS_HINT_ENABLED` | Inject `[MEMORY ACCESS]` hint into every system message | `true` | Boolean |
| `HERMES_CTX_GOAL_TRAIL_SIZE` | Number of latest unique goals shown in `[GOAL TRAIL]` | `3` | Integer |
| `HERMES_CTX_CHECKPOINT_AFTER_N_MEMORY_CALLS` | Inject a `[CHECKPOINT]` hint after N memory calls; this is not a search-attempt cap (`0` disables) | `5` | Integer |
| `HERMES_CTX_MEMORY_TOOL_NAMES` | CSV of tool names counted for the checkpoint hint | `context_search,fetch_event,expand_context,list_segments,get_goal_history` | List |

## YAML Config Example

Create `~/.hermes/plugins/weftctx/config.yaml`:

```yaml
active_window_tokens: 16000
protected_tail_turns: 6
state_budget_ratio: 0.05
retrieved_budget_ratio: 0.45

token_counter: "tiktoken"
tokenizer_model: "cl100k_base"

embedding_provider: "jina_compatible"
embedding_model: "jina-embeddings-v5-text-small-retrieval-mlx"
embedding_endpoint: "http://127.0.0.1:8000"
embedding_api_key: ""

segmentation_enabled: true
drift_threshold: 0.35

llm_enrichment_enabled: false
delta_extraction_enabled: false

tool_output_compress_threshold_tokens: 500
tool_output_summary_tokens: 100

reindex_on_model_change: false

debug_mode: false
trace_log_max_mb: 10
trace_log_max_rotations: 3

# Stage B — memory navigation
memory_access_hint_enabled: true
goal_trail_size: 10
checkpoint_after_n_memory_calls: 5
memory_tool_names:
  - context_search
  - fetch_event
  - expand_context
  - list_segments
  - get_goal_history
```

## Documented example: `config.yaml.example`

[`config.yaml.example`](../config.yaml.example) lists every setting in grouped form with a plain-Russian explanation, the default value and the old flat name. Copy it to `config.yaml` and keep only the lines you change. The file is generated from `config.py` and `config_docs.py` (`python scripts/gen_config_example.py`; `--check` fails when it is stale) and a unit test keeps it in sync, so edit the texts in `config_docs.py`, not the example.

## Fresh turn recall (`layout.turn_header`)

The fresh recall inserted into each new user turn header (`[WEFTCTX RECALL]`) is bounded by one formula shared by inline and background prefetch (SPEC-WEFTCTX-10 REQ-10-04/05). All three keys live under `layout.turn_header` (flat names `layout_turn_recall_*` are still accepted):

| YAML key | Type | Default | Description |
|---|---|---|---|
| `layout.turn_header.recall_ratio` | float | `0.05` | Share of H allocated to fresh recall under each new user message; `0` disables fresh recall between rebuilds. |
| `layout.turn_header.recall_min_tokens` | int | `4000` | Absolute floor in tokens for small windows. Never exceeds half of the growth gap `(H − L) // 2`. |
| `layout.turn_header.recall_max_tokens` | int | `0` | Absolute cap M in tokens for the whole fresh-recall block, including the `[WEFTCTX RECALL]` header, `PREFETCH_STALENESS_NOTE` and separators. If the computed budget is larger than M, M is used; otherwise the computed budget is unchanged. `0` = cap disabled (previous behaviour). Must be a non-negative integer; negative, fractional, non-numeric or bool values are rejected with a warning and fall back to `0`. The cap is not a relevance threshold and does not touch P0/P1, `[RETRIEVED CONTEXT]`, protected tail, current turn, tool results outside recall, manual search, H/L or hard_max. Read once at gateway start; a restart is required to change it. |

## Context preparation modes (`context_prepare`, SPEC-WEFTCTX-05 C5)

Mode keys for the prepare→attach memory pipeline (REQ-05-28/31, ADR-C-05). All defaults are safe: they reproduce the previous legacy behaviour with **no hidden activation** — the shipped configuration is golden byte-identical to the pre-C baseline. The keys are configuration-only for now; wiring into `prepare`/`try_attach` behaviour arrives with C6+ and changes no default.

| YAML key | Type | Default | Validation |
|---|---|---|---|
| `context_prepare.mode_text` | str | `inline` | enum `inline\|shadow\|prefetch\|off`; unknown → `inline` + warning (no crash) |
| `context_prepare.attach_deadline_ms` | int | `200` | valid range `[1, 200]` only; 0 / negative / >200 / NaN / bool / non-int → fallback `200` + warning (no hidden expansion, no bool→int coercion) |
| `context_prepare.tool_output_max_chars` | int | `0` | WEFTCTX-06 REQ-06-03: caps `tool_call`/`tool_output` candidate content in the `[WEFTCTX RECALL]` block only; `0` = no truncation; `N > 0` = first `N` chars + a note line carrying the event id (usable with `fetch_event`). user/assistant replies and tail/seed outside `[WEFTCTX RECALL]` are never truncated. Negative / non-int / bool → fallback `0` + warning |

Voice (WEFTCTX-06 phase 01): the voice config keys (`mode_voice`, `voice_enabled`, `mnemosyne_skip_voice`) were removed. The fast mode is driven solely by the per-turn host input `chat_voice_mode` (WEFTCTX-06 phase 03) — no competing voice switch remains.

Config-first (owner decision 2026-12-27 16:27 MSK): `chat_voice_mode=True` forces `prefetch`; in every other case (`False` or absent — legacy hosts included) the mode follows `mode_text`, whatever the source mode. When the host supplies no trusted admission, a local `unknown` admission is synthesized from `message_uid` (legacy hosts included). With no admitted turn the mode still follows `mode_text`; only `prefetch` falls back to inline (`no_trusted_turn_prefetch_fallback_inline`) — the packet pipeline requires an admitted turn.

Independence and rollback: `layout.tail_state` (phase B) is independent of all C modes — a C-off/inline rollback does **not** undo B, and toggling C modes does not change the B flag. The static memory-access hint prefix changes once, at activation — not per turn.

Migration/read: configs written before C5 carry no `context_prepare.*` keys and resolve to the defaults above (= legacy inline behaviour); old configs, unknown values and old hosts all fall back to the safe legacy path. Values are read from the usual `PLUGIN_DIR/config.yaml` → `~/.weftctx/config.yaml` chain with the standard `WEFTCTX_<KEY>` / `HERMES_CTX_<KEY>` environment overrides; enum/int/bool validation happens at load time (invalid → warning + default, never a crash).

## Prompt language (`prompts.language`, SPEC-WEFTCTX-11 §5.5)

The language of the plugin's agent-facing texts: the search-policy section,
session briefs (SessionStart/resume/compact), the `[MEMORY ACCESS]` and
`[CHECKPOINT]` hints, MCP `initialize` instructions, the offline/relay
messages and the service notes inside the prompt (`[WEFTCTX TURN …]`,
`[TOPIC HISTORY]`, truncation notes).

| YAML key | Type | Default | Validation |
|---|---|---|---|
| `prompts.language` | str | `en` | enum `en\|ru`; missing or unknown → `en` + warning (no crash) |

`en` renders the English texts; `ru` restores the Russian strings v0.9.0
shipped. The legacy flat name `prompt_language` and the environment variable
`WEFTCTX_PROMPT_LANGUAGE` also work. The language is read where a text is
built, so a config change applies to the next build — but a host that freezes
its prompt prefix per session (Hermes renders the policy section once) keeps
the language it started with until the session ends. This key affects
behavior: it changes the text the model sees, not the search results. Not
translated: the CLI/doctor/setup/install output and the Russian classification
keywords. The English translations are based on PR #10 by @wahidsaleemi.

## Hermes Main Config

In `~/.hermes/config.yaml`, activate the plugin:

```yaml
context:
  engine: weftctx
```

## Retrieval and provider settings

`embedding_endpoint`, `embedding_model`, `embedding_api_key` and `embedding_dim` belong to each index instance. Changing model semantics or dimension requires a deliberate reindex plan; it is not a transparent model swap. Configure real credentials locally, never in committed examples.

The shipped reranker defaults are `reranker_enabled: true`, `reranker_endpoint: http://127.0.0.1:4000/v1/rerank`, and `reranker_model: rerank`. Set the endpoint and credentials for your deployment or disable reranking explicitly. Tool search retains fused semantic/BM25 order if reranking is disabled or fails. `router_top_k: 0` is the automatic router's unlimited candidate setting, not the default `context_search` result count (`k=5`). See [retrieval behavior](memory-retrieval.md) for candidate pools, RRF, reranking and search scope.

By default both reranker paths send only `model`, `query`, and `documents`.
They omit `top_k` and `top_n`, including when the model is a LiteLLM alias such
as `rerank`. This supports NVIDIA NIM models whose request schema rejects
`top_k`. `reranker_top_k` limits automatic-router results locally after scoring
and is not sent to the endpoint by default. Tool search keeps its bounded pool
fully scored and applies the requested search result count separately.

To pass the limit to an endpoint that accepts it, set
`reranker_request_limit_param` (`retrieval.reranker.request_limit_param`) to
`top_n` or `top_k`. When the value is non-empty and `reranker_top_k` is greater
than 0, both reranker paths add `{<param>: reranker_top_k}` to the JSON body.
The default `""` sends nothing; any other value is ignored with a warning.
Related tunables: `reranker_search_pool` (40, candidates tool search sends to the
reranker), `reranker_doc_chars` (2000, document prefix length) and
`reranker_timeout_seconds` (45). The automatic router sends at most `reranker_max_docs` (300) candidates per call and stops calling the reranker for the rest of a request after `reranker_turn_budget_seconds` (60).

Rerank concurrency is capped machine-wide by `reranker_global_max_parallel`
(`retrieval.reranker.global_max_parallel`, default 2, `0` disables): every
WeftCtx process on the machine holds flock-guarded slot files next to the
database, so at most N rerank requests are in flight regardless of how many
live sessions there are. The operating system frees a slot when a holding
process dies, a part that misses its slot deadline stays unresolved instead
of failing the search, and any slot error fails open (one warning, search
proceeds as before). The value takes effect after a process restart.

`reranker_dispatch_mode` (`retrieval.reranker.dispatch_mode`, default `slot`)
picks how the parts of a round go out within that cap: `slot` starts the next
part as soon as any machine-wide slot frees up; `batch` groups the parts into
batches of `reranker_global_max_parallel` (the last batch may be smaller) and
starts the next batch only after every part of the current one finished. The
round barrier of the 422-retry cycle stays in both modes. Installations
without the key change behaviour to `slot` in 0.8.3; an invalid value falls
back to `slot` with a warning; `global_max_parallel: 0` turns the limit — and
with it the dispatch mode — off (the 0.8.2 wave remains). Reranker error
handling complements the key: capacity errors (408/409/500, transport
timeout) and HTTP 200 answers with an incomplete score set split and re-send
within the `reranker_rejection_retries` budget, and documents that never get
a score end up unscored (tail, one warning line) instead of zeroed.

If NVIDIA reports `extra_forbidden` for `top_k`, inspect the proxy deployment
and the calling client. LiteLLM can translate another client's `top_n` into
`top_k`. Hindsight uses a separate reranking client, so changing Mneme cannot
remove a parameter from Hindsight's requests.

Assembly stages can be switched off without code changes; every default keeps the current behavior. `fallback_wide_segment_enabled` (`retrieval.enable_wide_fallback`) gates the post-dedup search across all segments, `fallback_clean_query_enabled` (`retrieval.enable_clean_query_fallback`) gates the raw-message search, and `tail_extension_enabled` (`protected_tail.extend_to_fill`) gates filling spare budget with older turns. Their thresholds are `fallback_thin_pool_ratio` (0.2), `fallback_still_thin_ratio` (0.5, shares of the retrieved budget) and `tail_extension_safety_margin_tokens` (256). `state_cap_tokens` (1000) and `retrieved_min_partial_tokens` (200) set the execution-state cap and the smallest partial retrieved slice; `segmentation_cold_start_min_events` (3) and `segmentation_large_warn_events` (300) tune the segmenter; `trace_log_max_mb` and `trace_log_max_rotations` control trace rotation. The clean-query fallback pass runs through the same pipeline as the primary search (relevance gate, scoring, reranker, dedup) with a user-anchor-only query.

The recall query itself can be anchored on recent user messages and weighted at the embedding level: `query_anchor_user_messages` (`retrieval.query_anchor_user_messages`, default 0 = legacy behavior) takes the last N user messages into the query (the current message whole, previous ones truncated to 500 characters), and `query_user_weight` (`retrieval.query_user_weight`, default 0.0, range 0..1) mixes two normalized embeddings, `w * embed(anchor) + (1 - w) * embed(state)`, into a single search vector; with `w > 0` the reranker receives only the user anchor. Both defaults keep the historical combined-string query and single embedding.

`llm_enrichment_enabled` is enabled by default and can make auxiliary LLM requests. Empty `enricher_endpoint`, `enricher_model` and `enricher_api_key` use the model configuration supplied by Hermes. Set it to `false` to disable this enrichment.

The shipped `drift_threshold` is **0.35**. It applies directly to normalized `(1-cosine_similarity)/2` when only embeddings are available. Tune it for your embedding model and workload; a locally calibrated value is not a universal default. `segmentation_enabled: false` disables both hard and soft topic switches.

On native hosts, Mneme selects the outgoing request without shortening saved Hermes history. Gateway Hygiene may therefore still compress that history independently. Budget estimates use the configured tokenizer; if prompt assembly raises `PromptBudgetExceeded`, the host may fall back to its original request. Configure the real model context window and keep host overflow protection enabled.

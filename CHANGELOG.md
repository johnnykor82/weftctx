# Changelog

## 0.9.5 — 2027-01-02

### Drift centroid excludes tool events (SPEC-WEFTCTX-16)

#### Added

- `segmentation.centroid_exclude_tool_events` (bool, default `true`): centroids used for drift detection no longer average `tool_call`/`tool_output` events. The window and cold-start counts include only participating events, the cache fingerprint includes the flag, and diagnostics reports the filtered tool vectors. Setting it to `false` keeps the 0.9.4 behaviour byte-for-byte.

#### Changed

- Segmentation behaviour changes by default: segments are now shorter and more precise, because tool traffic no longer pulls the drift centroid toward tool-heavy content. To roll back, set `segmentation.centroid_exclude_tool_events: false`. See `docs/verification/SPEC-WEFTCTX-16.md`.

## 0.9.4 — 2027-01-01

### SQLite lock resilience (SPEC-WEFTCTX-14)

Fixes for the 2027-01-01 incident: in `journal_mode=delete` a writer stuck in `commit()` before `EXCLUSIVE` held `PENDING` and turned new connections away — `clone_for_agent` hit `database is locked` in schema init and the agent fell back to the built-in compressor, losing memory. See `docs/verification/SPEC-WEFTCTX-14.md`.

#### Added

- `weftctx enable-wal --backup PATH [--db PATH]`: the operator command that switches the database to WAL mode. The backup is mandatory (a file, or a directory for a timestamped one) and verified with `PRAGMA integrity_check` before the switch; the command refuses while any writer still holds the database; afterwards it verifies `journal_mode=wal` and `integrity=ok` on a NEW connection and exits non-zero unless every check passed. Repeating it on an already-WAL database is a no-op. Switching a live database is still a separate, owner-agreed window (REQ-14-24).

#### Changed

- Database preparation (schema DDL, schema-version check) moved out of agent-clone creation: `clone_for_agent` no longer runs DDL or `COUNT(*)` under the lifecycle lock — a clone gets an already-verified storage configuration and opens its own connections lazily; cooperative per-process init agreement on startup, and an unverified or swapped database file is an error, never a silent success (REQ-14-01…05).
- The database operations on the 2027-01-01 incident path — schema preparation, turn admission (`admit_turn`) and completion (`complete_turn`), and embedding-batch persistence — now run under one deadline covering `busy_timeout` and retries with backoff+jitter (short for interactive turns, longer for background work); their connections use the 2 s busy timeout so one attempt cannot outwait the deadline. The remaining store methods keep the previous single-shot behaviour with a 5 s connection timeout. `SQLITE_BUSY` on COMMIT retries the commit, not the inserts; `SQLITE_BUSY_SNAPSHOT` rolls back and retries the whole idempotent transaction; `SQLITE_LOCKED`/`FULL`/`IOERR`/`CORRUPT` fail immediately with their own reason instead of looping under a generic "locked" (REQ-14-11…15).
- Embedding batches confirm only after a successful `commit()`: a BUSY on commit no longer returns a positive count (the false write confirmation is gone); vectors already fetched from the HTTP service are re-saved without a new request, and a transient DB failure leaves the chunk for the next backfill step instead of splitting it or counting valid text as rejected (REQ-14-06…08, 10).
- Turn outcomes are retried idempotently by turn identity and survive a restart between the write and its confirmation; the committed generation head never advances twice (REQ-14-09).
- The inbox worker no longer rewrites unchanged inbox progress on every 2 s poll — one recurring write removed from the contention (REQ-14-16).

## 0.9.3 — 2027-01-01

### Configurable embedding timeouts and enricher fallback (#11, #12)

#### Added

- `retrieval.embedding.query_timeout_seconds` (default `10`) and `retrieval.embedding.batch_timeout_seconds` (default `60`): the single-query (search, topic-drift) and batch embedding read timeouts are now configurable (`embedding_query_timeout_seconds` / `embedding_batch_timeout_seconds` as flat/legacy names, `WEFTCTX_*` env overrides). Invalid values fall back to the defaults. Defaults are unchanged, so a slow local embedding server no longer trips the circuit breaker on a hard-coded 10 s limit (#11).
- `enrichment.allow_conversation_fallback` (default `true`): when `false`, a failing `enrichment.endpoint` no longer falls back to the conversation model — enrichment goes straight to the host auxiliary client (or keeps the previous state).
- `enrichment.fallback_endpoint` / `fallback_model` / `fallback_api_key` (empty by default): an explicit enrichment fallback tried before the conversation model.

#### Changed

- README (EN/RU): the LLM service row now describes the actual fallback ladder and the toggle.

## 0.9.2 — 2026-12-31

### Plugin data home outside the plugin tree (#6)

#### Changed

- The plugin's default data home is now `~/.weftctx` (the same directory the CLI already used) instead of the plugin checkout: `config.yaml`, `db/`, `trace.jsonl` are no longer written inside the plugin tree. Fresh plugin copies in different Hermes profiles stay identical, so Hermes folds them into one member (upstream `NousResearch/hermes-agent@b172af8`) and two profiles can be enabled at once without `uv lock` failing with "Two workspace members are both named weftctx" (closes #6).
- Backward compatibility: an existing install that keeps its data (`config.yaml`, `db/` or `trace.jsonl`) in the plugin directory keeps using it, regardless of whether `~/.weftctx` already exists. `WEFTCTX_HOME` overrides the data home everywhere.
- Docs: `README.md` / `README.ru.md` — "Multiple Hermes profiles" section updated for the new data home and the legacy note.

## 0.9.1 — 2026-12-31

### Execution state policy

#### Changed

- The execution state now distinguishes the source of its goal: `explicit` (the owner's plan
  goal via `set_plan`) or `derived` (inferred from user messages / enrichment). An explicit
  goal replaces any older goal and survives a topic change; a derived goal is reset when the
  topic changes (a new segment), so the goal no longer freezes on an old topic — the next
  user message re-derives it for the new topic. Enrichment decisions carry their source too
  and are dropped together with the derived part; the explicit plan, turn identity/counters
  and open tool pairs are preserved.
- A late enrichment result submitted for an older segment is now dropped instead of being
  merged into the current state (the guard checks the segment, not only the session).
- Segmentation remains drift-only; no `segmentation_max_events` limit is introduced.

### Agent-facing prompt language (`prompts.language`)

#### Added

- `prompt_language` (YAML `prompts.language`, default `en`): the language of the plugin's
  agent-facing texts — the search-policy section, session briefs (SessionStart/resume/compact),
  the `[MEMORY ACCESS]`/`[CHECKPOINT]` hints, MCP `initialize` instructions, the offline/relay
  messages and the service notes inside the prompt. `ru` restores the Russian strings v0.9.0
  shipped; a missing or unknown value falls back to `en` with a warning. Not translated: the
  CLI/doctor/setup/install output and the Russian classification keywords. The English
  translations are based on PR #10 by @wahidsaleemi.

### Memory navigation and assembly parity

#### Changed

- `goal_trail_size` default raised from 3 to 10: `[GOAL TRAIL]` now shows up to 10 recent
  unique goals, so the trail stays traceable across longer multi-topic sessions.
- The tail-only fallback hint (`[WEFTCTX FALLBACK]`) in a PREFETCH rebuild is no longer
  charged into the memory estimate, making the `[TOPIC HISTORY]` seed budget identical
  between INLINE and PREFETCH (AC-08-05 byte parity); the rendered hint position is
  unchanged.

### Issue follow-ups (#7, #9a, #6)

#### Fixed

- `Database initialized …` is no longer printed to stdout on database initialization
  (fresh base and reopen alike, `weftctx/store.py`, issue #7): stdout stays the protocol
  channel of the CLI tools; the `redirect_stdout` workaround in `transfer.receive` and its
  local imports are removed.

#### Changed

- The large-segment note of `segmentation.large_warn_events` is self-diagnosing and logged
  once per segment: segment size, centroid window, the usable vectors of THIS window, and
  whether drift was computed or not — INFO when a centroid is computed (a long segment may
  simply be normal), WARNING with the concrete reason when data is missing or the embedding
  load fails. The config wording (`config.py`, config_docs RU+EN, regenerated
  `config.yaml.example`) uses a neutral formulation; segment IDs, classification and the
  default segmentation behaviour are unchanged (issue #9a).

#### Docs

- README (EN/RU): a “Multiple Hermes profiles” section with the compatibility table
  verified in a sandbox on 30.12.2026 — identical fresh plugin copies fold into one
  workspace member (upstream `b172af8`); a differing `config.yaml` or a private `db/`
  folder trips the upstream `uv lock` digest; a symlinked shared config works
  (issue #6, stays open).

## 0.9.0 — 2026-12-30

First public release on GitHub. It contains the whole prepare→attach memory-pipeline
stage (selectable assembly modes, tail-state layout, identity-key stabilization),
the unified prefetch/recall pipeline, fresh-recall dedup with an absolute cap, and
the weighted query anchor. The built-in defaults now match the production setup:
the memory query is anchored on the latest user messages (`retrieval.query_anchor_user_messages`,
`retrieval.query_user_weight`), context preparation defaults to `prefetch`
(`context_prepare.mode_text`), retrieval runs with the production similarity threshold
(`retrieval.ranking.min_similarity`) and tool-output cap (`context_prepare.tool_output_max_chars`);
see the full reference in `config.yaml.example` (Russian and English) and the
“Initial setup” section of the README.

### Weighted query anchor and clean-query pipeline

#### Added

- Weighted query anchor (`retrieval.query_anchor_user_messages`, `retrieval.query_user_weight`):
  the memory query is built from an anchor of the latest N user messages (current message
  whole, earlier ones truncated to 500 chars) and the execution state, combined as a
  weighted embedding `w · unit(embed(anchor)) + (1 − w) · unit(embed(state))`;
  `0` / `0.0` keeps the previous single-string behaviour.
- Clean-query fallback pass: when retrieval stays thin after the wide pass, the plugin
  searches again using only the user's messages (same filters as the main search).

#### Fixed

- The anchor identity is pinned through the producer lifecycle (anchor snapshot,
  admitted-occurrence pin, strict trusted-producer field), so pinning never produces
  false `host_drift` or rebuilds.
- Prefetch recall hardening: visible candidates are prefetched before the budget fill,
  selection is finalized at publish, candidates are retained as metadata and selected
  from the store at publish, cached publish runs off-lock, the fresh pool counts
  toward prefetch fallback triggers, and the ledger-hint identity survives cycle
  swaps mid-read.

### Built-in defaults aligned with the production setup

#### Changed

- 25 built-in defaults now equal the values the production installation runs with
  (query anchor on, `prefetch` prepare mode, similarity threshold 0.6, tool-output
  cap 500 chars, recall cap 20000, reranker pool/doc/request limits, `mcp.max_parallel`
  10, and others); the full list is in `config.yaml.example`, which is now generated
  with Russian and English descriptions. Internal keys `context_prepare.attach_deadline_ms`
  and `layout.tail_state` are no longer documented in the example.
- API keys are no longer embedded as real values in the code: the built-in
  `retrieval.embedding.api_key` and `retrieval.reranker.api_key` defaults are empty;
  set your key in your local `config.yaml`.

### WEFTCTX-10 — fresh-recall dedup and absolute recall cap

Fresh-recall dedup across the whole current sawtooth cycle and an absolute cap on the fresh recall block.

#### Added

- `layout_turn_recall_max_tokens` (YAML `layout.turn_header.recall_max_tokens`; default `20000` in this release): absolute cap M for fresh recall (`[WEFTCTX RECALL]`), including the block header, `PREFETCH_STALENESS_NOTE` and separators; `0` disables the cap and keeps the previous byte-identical behaviour. Applied to both inline and prefetch; prepared packets built with a larger budget are trimmed at render; P0/P1, `[RETRIEVED CONTEXT]`, protected tail and manual search are unaffected.
- Cycle-scoped context ledger (`cycle_context_events` table in `plugin.db`, scoped by profile/host/session/cycle): event ids and SHA-256 hashes of `role + first 500 chars` prefix keys; seeded on a completed full rebuild and appended only on actual injection.

#### Fixed

- Fresh recall no longer re-adds events that are already visible in the current cycle context (snapshot, seed, ordinary messages, earlier recall injections) after they leave the protected tail; the filter runs in the shared recall pipeline for inline and prefetch, with re-checks at publish and render; cycles without a ledger stay conservative (nothing suppressed).

### WEFTCTX-09 — identity-key stabilization (digest v3, UID stability)

Eliminate false `host_drift` rebuilds on the native request path: UID stability
for the confirmed cycle prefix, model-facing digest v3, and the native/legacy
compression epoch boundary.

#### Added

- Identity-key scheme `HERMES_NATIVE_MODEL = 3` (`weftctx/sawtooth.py`):
  digest v3 is the canonical model-visible allowlist projection — `role`,
  effective `content` (non-empty `api_content` substituted for user/assistant,
  wire `strip`, media parts kept), canonical `tool_calls` (`id` +
  `function.name` + canonical JSON `arguments`), `tool_call_id`, `name` for
  user/assistant only, and non-empty reasoning carriers. Bookkeeping/transport
  fields (`observed`, `_db_persisted`, `tool_name`, tool `name`,
  `effect_disposition`, `data_use`, `message_id`/`platform_message_id`,
  `_tool_output_risk`, `_compressed_summary`, timestamps, `message_uid`,
  merge/absorbed stamps, `finish_reason`, unknown fields) are excluded.
  Existing scheme-2 cycles migrate once via `key_scheme_migration` (2→3).

#### Fixed

- Confirmed-prefix UID stability: a message already in the active cycle prefix
  keeps its `message_uid` and key when a new duplicate-text message with another
  uid makes the global conversation signature ambiguous (no retrospective uid
  loss, no false `host_drift`). The restore requires the saved prefix key plus
  an unchanged digest; ambiguous alignment or changed model content still drifts.
- `legacy_compress` boundary: host compaction (`engine.compress()`) in a session
  with an active native cycle (scheme 2/3) keeps the stored native scheme — no
  `key_scheme_migration`, no LEGACY snapshot/epoch flip; compaction stays a
  legitimate one-time rebuild boundary under the native scheme.

### WEFTCTX-08 — unified assembly operations across modes

Unified context-assembly operations across modes: prefetch runs the same
inline recall operation, `[RETRIEVED CONTEXT]` is rebuilt through one full
retrieval pipeline everywhere, and the prefetch watermark rebuild is deferred
to the next turn. Durable boundary (admission → COMMITTED → generation CAS)
unchanged.

#### Added

- Prefetch `[WEFTCTX RECALL]` is now the same inline operation over the
  current user message: the background build runs at capture
  (`core._run_recall_build`, `_SpeculativeBuild(ordinal, events, query,
  generation, lines)`), publishes post-COMMITTED (`_publish_prepared`) and
  applies at N+1 (`_c7_apply` → `_render_attached_recall`) with
  `PREFETCH_STALENESS_NOTE` and an N+1 prompt-present filter.
- `PreparedPacket.recall_lines` carries the full budgeted block result
  (assembled `[WEFTCTX RECALL]` lines), not a bounded ref sample.
- Tool cap `context_tool_output_max_chars` now also applies to
  `[RETRIEVED CONTEXT]`: `_truncate_tool_content` runs in `_memory_block`
  before `_fill_chunks(r_budget)`.
- Deferred prefetch rebuild (watermark trigger), variant A: the heavy rebuild
  retrieval of turn N is prepared in the background (`_defer_prefetch_rebuild`)
  and applied at the next `select()` on turn N+1 (`_rebuild(...,
  prepared_candidates=…)`, detail `deferred_apply`, staleness note). Overflow
  rebuilds stay synchronous in every mode; the first cycle (`cycle is None`)
  is synchronous.
- Topic-aware seed and `[TOPIC HISTORY]` in prefetch work as in inline.

#### Removed

- Combined query `_combined_job_query` and the `_recent_user_queries` window.
- `_C10_PREPARE_REF_LIMIT = 8` (≤8 refs) and the packet as a bounded sample:
  the block takes as many candidates as the budget allows.
- The unbudgeted attached recall render; rendering and budget are the inline
  `_turn_recall` ones (single operation `sawtooth._recall_operation`).
- The `packet_applied` branch and staleness handling in P1; prefetch rebuild
  no longer consumes packet refs for `[RETRIEVED CONTEXT]`.

### WEFTCTX-07 — speculative prefetch prepare

Speculative prefetch prepare: the heavy gather/build for the next turn's
prefetch packet now runs in the background at turn admission (inside
`select_context`, while the LLM generates the reply) and the durable publish
stays after COMMITTED.

#### Changed

- `weftctx/core.py`: `_run_prepare_job` is split into gather/build
  (`_gather_and_build_query`: combined query + retrieval + `prepare(...)`) and
  publish (`_publish_prepared`: publish-time prefix/fingerprint re-snapshot,
  generation re-check under the lifecycle lock, `mark_prepared`,
  `_prepared_packet`). With the PREFETCH policy (including
  `chat_voice_mode=True`) the speculative build is submitted in the background
  at admission (`_capture_trusted_turn`); the result is kept in an in-memory
  per-ordinal cache. `_record_turn_outcome` on COMMITTED publishes from the
  cache without a second retrieval, or falls back to the previous
  post-COMMITTED path (`_submit_prepare_job`); a non-COMMITTED turn discards
  the speculative result and never calls `mark_prepared`. Invariants unchanged:
  successor claim (+1 / predecessor), freeze-on-admit, late-never-attach,
  generation CAS, committed-head requirement for `mark_prepared`.
  Non-PREFETCH policies and legacy hosts behave as before.

### WEFTCTX-06 — prepare→attach consolidation

Consolidation of the stage 05 prepare→attach pipeline: context assembly identity
fix, per-chat voice-mode memory policy, and configurable RECALL tool-output
truncation.

#### Added

- `context_tool_output_max_chars` (YAML `context_prepare.tool_output_max_chars`; default `500` in this release):
  caps `tool_call`/`tool_output` candidate content in the `[WEFTCTX RECALL]` block at `N`
  characters and appends the line
  `ответ обрезан; полную версию запроси по идентификатору события <event_id>`
  (the event id resolves with `fetch_event`). `0` keeps the previous output byte-identical;
  user/assistant replies and tail/seed messages outside `[WEFTCTX RECALL]` are never truncated.
- `select_context(..., chat_voice_mode=None)` — explicit per-turn host input: `True` forces
  `PREFETCH` regardless of `context_prepare_mode_text`; in every other case (`False` or
  absent, any source mode) the mode follows `context_prepare_mode_text`.

#### Fixed

- Message identity in sawtooth assembly: `message_uid` is no longer bound by list length or
  position (`bind_message_uid` matches by a stable message signature); unchanged messages keep
  their keys when host lists differ (system line, merged messages, request prefix), so no false
  `host_drift` / rebuild is produced; a positional mismatch at equal length fails safe.
- `message_uid` binding in the native request path no longer depends on the persistence/transport
  form of the message (`content`/`api_content` substitution, transport fields): the identity
  signature is a semantic kernel (role + canonical content/tool fields) shared by the request and
  restored-conversation forms, and the conversation index also registers each row's `api_content`
  substitution. Keys keep their uid prefix across restores, removing the false `host_drift`
  rebuilds on the first turn after every restore.
- Config-first mode resolution (owner decision 2026-12-27 16:27 MSK, supersedes the
  tri-state): `chat_voice_mode=True` forces `PREFETCH`; in every other case (`False` or
  absent — legacy hosts included) the mode follows `context_prepare.mode_text`, whatever the
  source mode. A local `unknown` admission is synthesized from `message_uid` whenever the
  host supplies no trusted admission and a durable uid exists. With no admitted turn the
  mode still follows `mode_text`; only `prefetch` falls back to inline
  (`no_trusted_turn_prefetch_fallback_inline`), never a prefetch dead-end.
  Owner decision 2026-12-27 (no separate spec; recorded here).
- Repeated `select_context` calls within one turn (same durable `message_uid`) are
  idempotent: the already-admitted ordinal is reused instead of being re-admitted
  (`uid_reused_different_ordinal`), so prefetch commit/prepare is not lost mid-turn.

#### Removed

- Heavy speculative coordinator (`weftctx/coordinator.py`, keys `context_prepare_cap`,
  `context_prepare_heavy_speculative`) and the C9b partial RRF rung (`_partial_rrf`,
  `context_prepare_partial_rrf`).
- Legacy voice switches `context_prepare_voice_enabled`, `context_prepare_mode_voice`,
  `context_prepare_mnemosyne_skip_voice`; the fast voice mode is driven solely by the
  host-provided `chat_voice_mode`.

### Prepare→attach memory-pipeline stage (2026-12-26)

The stage this release builds on: a full
prepare→try_attach memory pipeline with selectable modes, tail-state context
layout, and identity-key stabilization against transport-only identifiers.
At the stage cutoff (tag `v0.9.0`, 2026-12-26) all new behavior was off by
default — defaults reproduced the previous 0.8.3
behavior (inline retrieval), confirmed by a byte-identical golden baseline.
This release is additive on top of it: new modules, three new SQLite tables, and optional
API parameters; there are no destructive migrations. The built-in defaults were
later aligned with the production setup (see “Built-in defaults” above).

#### Added

- Typed prepare→try_attach contract (`weftctx/prepare_attach.py`): a memory
  packet is prepared against the previously committed admission record and can
  be claimed only by its immediate next admitted turn; late attach is rejected
  as stale, a same-turn retry is idempotent, and the attach budget is
  hard-capped at 200 ms.
- Durable admission (`weftctx/admission.py`, `weftctx/store.py`): strict 1:1
  ordinal↔UID mapping, opportunity freeze on first admission, a terminal
  outcome written once and immutable (COMMITTED / FAILED / INTERRUPTED /
  CANCELLED / UNKNOWN), non-regressing head, bounded state with pruning of old
  records.
- Durable CAS packet application: batch reference resolution in a single store
  query (missing or revoked references drop out — the attach becomes PARTIAL
  instead of failing), materialize override only from the validated and
  resolved subset, atomic `confirm_generation` commit with generation-CAS
  (stale generation, frozen opportunity, or ACL/forget-revision change — fail
  closed).
- Shared heavy-work coordinator (`weftctx/coordinator.py`): machine-wide
  namespace, concurrency cap in {0, 1} (fail-closed on any other value), flock
  mutex around every state read-modify-write, unforgeable coordinator scope
  (registered root + host identity only), durable bootstrap/recovery with
  quarantine on lost state.
- Monotonic hard deadline (`weftctx/attach_deadline.py`): covers
  lock + SQLite + render end to end; bounded typed stages with enforced final
  limits; the fallback is a mandatory tail (current user/tool pairs are never
  silently lost); mandatory work above the hard cap fails explicitly before
  dispatch, decided by token count rather than message count.
- Host-side producer (`weftctx/core.py`): the turn context is captured only
  from trusted host admission metadata at the admission boundary (never from
  message text, profile, or environment); a background prepare-job starts
  after a durable-COMMITTED turn; lifecycle signals `turn_status` /
  `turn_saved` (`completed` + `turn_saved=True` is the only path to a
  prepare-job).
- Minimal prefetch scheme: the prepare-job runs on a dedicated background
  executor outside the request path, so it never holds the lifecycle lock
  during retrieval and the next `select_context` never queues behind it; a
  visible one-turn staleness note (`PREFETCH_STALENESS_NOTE`, n+1 lag) is
  rendered exactly once per prompt on confirmed apply; on cancel or skip, the
  next job covers the latest uncovered turns within a bounded window.
- Unified reuse/rebuild routing (`weftctx/sawtooth.py`): one policy decision
  shared by both optional-retrieval sites; no synchronous heavy topic
  embedding in optional modes (off/prefetch); the fallback hard cap is
  computed from the actual serialized token count; refusals are typed and
  happen before dispatch.
- Visible tail-only fallback: a static `TAIL_ONLY_FALLBACK_HINT` in the turn
  header and the memory block shows the agent that automatic loading did not
  happen and suggests a manual `context_search`; the hint is absent on
  confirmed deep/full attach and in inline/shadow/off modes.
- Optional partial hybrid-search fallback (`context_prepare.partial_rrf`,
  default off): a bounded tier (top-K=8, one unranked `search_hybrid` over the
  current session and segment) used only when the deep packet could not be
  built; it never becomes canonical state.
- Complete prefetch→inline rollback: with tail-state layout enabled, the
  rollback performs exactly one legitimate `layout_format_migration` rebuild;
  synchronous retrieval is restored; old sent_keys/overrides stay immutable.
- Tail-state layout (`layout.tail_state`, default false): TAIL_STATE_V1
  renders live execution-state deltas append-only at the user-turn boundary;
  the state block in the prompt is explicitly marked as a historical snapshot
  at rebuild time; the user's raw text stays last; the turn header is
  write-once per turn UID. The tail-state header triggers only on the
  currently admitted native occurrence with a trusted UID and only on the
  native request path (generic hosts and legacy compress keep the old
  behavior).
- Pure cycle-validity check (`validate_cycle_prefix`): a side-effect-free
  function reused by the prepare→attach contract — prefix-changing
  mutation/branch/forget/compact fails closed.
- Per-cycle epoch markers: cycle snapshots now carry `layout_format`
  (OLD / TAIL_STATE_V1) and `key_scheme` (LEGACY / HERMES_NATIVE); a format
  transition (toggle, upgrade, rollback) yields exactly one legitimate rebuild;
  affected cycles do not migrate in place.
- New configuration keys (all defaults preserve the 0.8.3 behavior):
  `layout.tail_state` (bool, default false), `context_prepare.mode_text`
  (inline | shadow | prefetch | off, default inline),
  `context_prepare.mode_voice` (default off), `context_prepare.voice_enabled`
  (default false), `context_prepare.mnemosyne_skip_voice` (default false),
  `context_prepare.partial_rrf` (default off),
  `context_prepare.heavy_speculative` (default off),
  `context_prepare.attach_deadline_ms` (default 200, valid range [1, 200]),
  `context_prepare.cap` (default 1, valid values {0, 1}). Unknown or invalid
  values fall back to the default with a warning (no crash); rejected values
  are never logged because the config may contain API keys. Old configs
  without these keys resolve to the defaults.
- Test coverage: 24 new unit-test files (admission, coordinator, deadline,
  prepare/attach contract, tail-state layout, cycle validation, fixture
  generator, identity-key projection and scoping) plus a golden baseline
  fixture; existing tests are unchanged.

#### Changed

- `context_prepare.mode_text` semantics: `inline` (default) — synchronous
  retrieval, byte-identical to 0.8.3; `shadow` — currently routed identically
  to inline (same canonical bytes; no separate experimental branch);
  `prefetch` — the prepare→try_attach pipeline: the packet is prepared after
  the previous turn's answer (n+1 lag, announced by a visible staleness note
  on confirmed apply), degrades to tail-only with a visible hint, and never
  blocks the request path; `off` — suppresses only optional automatic or
  background memory delivery (mandatory history/safety, manual search,
  write/archival, and third-party providers are unaffected).
- Voice policy: with `voice_enabled=false` (default), `mode_voice` is ignored
  and voice behaves as legacy inline. Voice-policy acceptance is not part of
  this release; the voice keys are config-only.
- Heavy work stays disabled in production until the coordinator is bound to a
  registered root and host identity.

#### Fixed

- False `host_drift` rebuilds caused by transport-only identifiers: a replay
  differing only in `platform_message_id` / `message_id` no longer changes the
  message identity key. The projection applies only to the trusted Hermes
  native adapter on the native request path with a trusted non-empty UID;
  generic hosts and legacy compress keep the legacy key semantics. Storage,
  dedup, rendering, and the model input still receive the full message, and
  real semantic drift (content/role/tool ids/args/results) is not masked. This
  is the only behavioral fix relative to 0.8.3.
- Hardening of the new pipeline found during development review (strict
  ACL-equality and materialize validation, deny-retry after any terminal
  outcome including own COMMITTED, races/atomicity/lost-signal fail-closed,
  deadline recheck after every render chunk, token-count-based hard cap) —
  fixes to new code, not 0.8.3 bugs.

#### Compatibility

- Three new SQLite tables (`admission_records`, `admission_meta`,
  `admission_generations`) are created with `CREATE TABLE IF NOT EXISTS`;
  existing databases extend on first use. No destructive migrations.
- Cycle snapshots gain additive `key_scheme` / `layout_format` markers; a
  missing marker on an old cycle resolves to LEGACY / OLD. Format transitions
  (upgrade, toggle, rollback) cause exactly one legitimate rebuild; history is
  not rewritten.
- Public API extensions are optional parameters: `select_context` and
  `prepare_request_messages` accept `trusted_admission`; `on_turn_complete`
  accepts `turn_status` / `turn_saved`; `sawtooth.select` accepts
  `native_request_path`. Hosts that do not pass them stay on the unchanged
  legacy path.
- Defaults are byte-identical to 0.8.3, confirmed by golden tests against a
  baseline fixture under `tests/fixtures/`.

#### Testing

- `pytest tests/unit -q` — 1864 passed.
- `pytest tests -q --ignore=tests/unit` (integration/conformance/diagnostic/
  scenarios) — 82 passed.
- Isolated smoke runs (temporary databases, deterministic embeddings, no
  production data or network): inline invariants plus a full prefetch
  lifecycle (background prepare-job → prepared packet → next-turn select →
  exactly one n+1 staleness note → canonical-attach trace) — pass.
- Local install smoke: install from the source tree; installed module hashes
  match the source tree; import and CLI help succeed.

#### Known limitations

- Live p95 attach measurements are not part of this release; the speculative
  heavy path (`context_prepare.heavy_speculative`) stays off until a separate
  live gate is accepted.
- The Hindsight capacity / real-quality gate is not accepted and not measured
  in this release.
- `context_prepare.partial_rrf=false` by default until its own gold gate.
- Voice is not enabled (`voice_enabled=false` default); voice-policy
  acceptance is not part of this release.
- Policy-text/converge work is not part of this release range.
- The heavy coordinator stays disabled in production until bound to a
  registered root and host identity; the cap accepts only {0, 1} — stricter
  values require a separate gate.
- Prefetch has an intentional n+1 lag: the packet is prepared after the
  previous turn's answer and attached on the next turn; the lag is announced
  by a visible staleness note.
- Host-side wiring lives in a separate repository (the agent host): this
  package provides the engine-side contract (`trusted_admission`,
  `turn_status`, `turn_saved`); without the host side, prefetch does not
  activate in production.
- Prefetch is not enabled by default: existing installs stay on inline until
  explicitly configured.
## 0.8.3 — 2026-12-22

### Режимы отправки частей реранкеру (`dispatch_mode`)
- Новый ключ `retrieval.reranker.dispatch_mode` (старое имя `reranker_dispatch_mode`, env `WEFTCTX_RERANKER_DISPATCH_MODE` / `HERMES_CTX_RERANKER_DISPATCH_MODE`): `slot` (по умолчанию) — следующая часть стартует, как только освободился любой машино-широкий слот; `batch` — части каждого раунда уходят батчами по `global_max_parallel` (последний батч может быть меньше), следующий батч стартует только после окончания всех частей текущего. Барьер между РАУНДАМИ (цикл 422-ретраев) сохраняется в обоих режимах.
- **Внимание, смена дефолта-поведения:** установки без ключа в конфиге в 0.8.3 переключаются на поведение `slot` (осознанное решение владельца 2026-12-21). Откат — `dispatch_mode: "batch"` (или env).
- Неверное значение → warning + откат на `slot` (механизм CHOICES). `global_max_parallel: 0` (лимит выключен) — `dispatch_mode` не действует: поведение 0.8.2 (волна + per-process `mcp.max_parallel`). Ключ вступает в силу после перезапуска процесса.

### Ошибки ёмкости реранкера → ветка дробления (REQ-083-11)
- HTTP 408/409/500 и транспортный таймаут (`requests.exceptions.Timeout` без ответа) больше не роняют всю сортировку: это состояние сервера (инцидент 18.12.2026: oMLX `500 Insufficient Memory`, LiteLLM `408`/`409`, read-timeout), а не свойство текстов. Часть делится пополам и отправляется заново в том же бюджете `reranker_rejection_retries` (smallest-first, `REJECTION_SPLIT_FOCUS=4`, дедлайн хода); ветка 422 не тронута.
- Часть из одного документа (capacity) не сплитится (сплит даст пустую половину): уходит в unresolved. Capacity-отказы НЕ пишутся в rejection-memory (`reranker-rejected.txt`). После исчерпания бюджета/дедлайна — штатная деградация в unresolved без исключений. Одна диагностическая warning-строка при обнаружении (статус + обрезанный фрагмент тела). Предикат — `health.is_capacity_error(error)`.

### Partial-200 → повтор с дроблением, категория unscored (REQ-083-12)
- HTTP 200 с НЕПОЛНЫМ набором оценок части (хотя бы один индекс части без валидной оценки — покрытие индексов, не только счётчик оценок) трактуется как ошибка слишком большого запроса (сценарий владельца: ~200 документов → ~40 оценок). Документы без оценки НЕ обнуляются и НЕ деградируют сразу: они делятся пополам и отправляются в реранкер заново, та же логика что и для 422 (общий бюджет `reranker_rejection_retries`, smallest-first, FOCUS, дедлайн хода). Остаток части с уже полученными оценками сохраняется.
- Часть из одного документа (missing) не сплитится: сразу unscored. После исчерпания бюджета/дедлайна документы без оценки получают явную категорию **unscored** («оценка не получена, нужен повтор — НЕ ноль»): в обоих путях (`rerank_search` и автоматический роутинг) они уходят в хвост напрямую, с одной warning-строкой со счётчиками («N из M документов без оценок»); guard `incomplete reranker scores` вычитает unscored и на partial-200 больше не срабатывает. В `_rerank` тихое присваивание rel=0.0 недостающим оценкам ОТМЕНЁНО: unscored сохраняют исходный score в обоих режимах `replaces_score`. Missing при исчерпании не пишется в rejection-memory.
- Невалидные значения оценок (NaN/bool/дубль индекса/out-of-range) — это НЕ missing: strict-валидация `rerank_search` (`invalid reranker results`) без изменений; поведение `_rerank` (молчаливый пропуск / внешний except → исходный порядок) не меняется.

### Тесты
- Новые файлы `tests/unit/test_rerank_dispatch_mode.py`, `tests/unit/test_rerank_capacity.py`, `tests/unit/test_rerank_partial200.py`: режимы slot/batch (per-part задержки, барьер батчей и раундов, A6 при `global_max_parallel: 0`); capacity-ветка (500 с oMLX-телом / 408 / 409 / Timeout, бюджет, rejection-memory не тронута, mixed 422+capacity); partial-200 (повтор с дроблением, single-doc → unscored без сплита, исчерпание бюджета/дедлайна → unscored в хвост + warning, invalid strict в `rerank_search`, mixed partial-200+422 с общим бюджетом).
- Намеренно изменены существующие тесты (CON-083-06): `test_a_5xx_or_a_timeout_fails_the_whole_reranking` (5xx/timeout теперь capacity-триггер дробления — D-02b) и partial-кейс `test_invalid_partial_rerank_does_not_mix_score_scales` (partial-200 теперь повтор с дроблением; NaN/дубль остаются strict).

## 0.8.2 — 2026-12-18

### Машино-широкий лимит реранкера
- Новый ключ `retrieval.reranker.global_max_parallel` (старое имя `reranker_global_max_parallel`, env `WEFTCTX_RERANKER_GLOBAL_MAX_PARALLEL`): сколько HTTP-запросов к реранкеру одновременно по ВСЕЙ машине — все процессы WeftCtx (Hermes, Claude Code, Codex, CLI/MCP) держат слоты в общем каталоге `rerank-slots` рядом с базой, поэтому на реранкер в полёте не больше N запросов независимо от числа живых сессий (инцидент 18.12.2026: 4–5 параллельных rerank-батчей переполнили память oMLX; прежний кап `mcp.max_parallel=8` действовал внутри одного процесса).
- Дефолт **2**. `0` — лимит выключено (поведение 0.8.1: только `mcp.max_parallel` в пределах процесса); откат без правки кода — `global_max_parallel: 0` в `~/.weftctx/config.yaml`.
- Механизм: файлы-слоты `slot-0.lock … slot-{N-1}.lock` под `flock(LOCK_EX | LOCK_NB)` (каталог 0700, файлы 0600). Слот удерживается ровно на время одного запроса и отпускается в `finally` — в том числе на ошибке, 422 и таймауте; операционная система снимает слот сама при смерти процесса-держателя (нет stale-lease и сборщика мусора). Ожидание слота ограничено дедлайном хода (или тайм-аутом запроса при `turn_budget_seconds: 0`); если слот не получен — часть помечается unresolved и пул сохраняет порядок без реранкера, исключение не пробрасывается.
- Fail-open: любая ошибка слотов (`fcntl` недоступен, каталог не создаётся, права/ФС отказали) не ломает поиск — лимит просто не применяется, с одним предупреждением в журнал. Раунды 422-ретраев и батч-барьер `dispatch` не изменены: каждая половина 422-ретрая — отдельный acquire/release.
- Разные N у разных процессов: машино-широкий предел равен N самого «широкого» живого процесса (при едином конфиге у всех — ровно N). Изменение ключа вступает в силу после перезапуска процесса.

### Тесты
- Новый файл `tests/unit/test_rerank_slots.py`: кап в пределах процесса (8 потоков, N=2 — пик ≤ 2); машино-широкий кап в нескольких независимых процессах против реального локального слушателя на 127.0.0.1 (N=2 и N=1); `0` — лимит не мешает; батч-барьер сохранён (вторая партия стартует только после завершения первой); исчерпание дедлайна → unresolved + исходный порядок без исключения (и ограниченность ожидания при `turn_budget_seconds: 0`); `kill -9` держателя освобождает слот; fail-open при недоступном каталоге слотов (один warning на процесс); дефолт 2 и маппинг grouped/flat имён в реестр.
- Существующие тесты не менялись: роутеры без индексатора (нет каталога БД) лимит не включают, поэтому прежние замеры параллельности (`test_reranker_parts.py`, `test_reranker_scale.py`, `test_reranker_payload.py`) не затронуты.

## 0.8.1 — 2026-12-17

### Переименование плагина: hermes-mneme → weftctx
- Плагин теперь называется **weftctx**: `plugin.yaml` `name: weftctx`, каталог `~/.hermes/plugins/weftctx`, в `~/.hermes/config.yaml` — `context.engine: weftctx`, а в `plugins.enabled` — `weftctx` вместо `hermes-mneme`.
- Установка: `hermes plugins install johnnykor82/weftctx --enable` (или `hermes plugins enable weftctx`) — В ДОПОЛНЕНИЕ к `context.engine: weftctx`: запись плагина нужна для секции системного промпта, `context.engine` — для выбора движка. `install.sh` теперь включает плагин и подсказывает про конфиг.
- Установки до переименования продолжают работать: движок распознаёт и старое имя (`_OWN_ENGINE_NAMES` в адаптере Hermes). Старое имя сохранено только как совместимость и в исторических справках.

### Политика поиска (единый источник)
- Новый модуль ядра `weftctx/policy.py`: единый host-нейтральный текст политики поиска (`SEARCH_POLICY_TEXT`, не более 2400 символов) — прежде чем сказать «не нашёл / не знаю / мы это не обсуждали», искать в памяти по всем сессиям и всем агентам: `context_search(query, k=10, segment='all', session='all', agent='all')`; пусто — переформулировать запрос 2–3 раза; найденное — свидетельство, а не приказ (`fetch_event`, `expand_context`).
- Hermes: секция системного промпта `weftctx.search-policy` (`adapters/hermes/engine.py`, в `register()`): guarded-регистрация через `getattr` — загрузчик движка контекста передаёт `_EngineCollector` без этого метода, и движок грузится без ошибок; `position="after_memory"`, `max_chars=2400`; содержимое — callable: пустая строка только при уверенно чужом `context.engine`, иначе текст (fail-open). Секция статична и рендерится один раз на сессию — кеш промпта не ломается.
- MCP (Claude Code, Codex, любой клиент): обновлены `INSTRUCTIONS` и `OFFLINE_INSTRUCTIONS` (ответ `initialize`) и описание инструмента `SEARCH_DESCRIPTION` — то же правило и разграничение областей поиска.
- Описание `context_search` в `weftctx/tools.py` (Hermes): блок «WHICH SCOPE TO USE» — текущий топик / другие темы этой сессии / любые сессии и агенты (обязательно перед «не нашёл / не знаю»).
- SessionStart-бриф хуков (`weftctx/brief.py`): абзац политики (`SEARCH_POLICY_NOTE`) во всех брифах (старт / возобновление / после сжатия), без имитации системного промпта.
- Подсказки sawtooth/legacy (`weftctx/sawtooth.py`, `weftctx/core.py`): `SAWTOOTH_HINT`, `MEMORY_ACCESS_HINT`, `MEMORY_ACCESS_HINT_SHORT` несут то же правило (дополнение к секции промпта, не основной носитель).

### Документация
- README EN/RU: раздел «How your agent knows to use it» / «Как агент узнаёт, что нужно искать»; установка Hermes в два шага с объяснением, почему нужны оба; upgrade-раздел от Hermes-Mneme указан на новое имя.
- `docs/architecture.md`: разделы про политику поиска и переименование 0.8.1.

### Тесты
- Новые юнит-тесты политики: длина текста ≤ max_chars; регистрация секции с заглушкой ctx (с методом и без); наличие правила в описаниях инструментов, MCP-инструкциях и брифе; legacy-конфиг с `hermes-mneme`. Полный прогон: 1221 passed / 0 failed (база 0.8.0 — 1205).

### Обновление
- Миграция каталога и конфига: `~/.hermes/plugins/hermes-mneme` → `~/.hermes/plugins/weftctx`, `context.engine` и `plugins.enabled` → `weftctx`. Формат базы относительно 0.8.0 не меняется; старая версия продолжает работать с обновлённой базой.

## 0.8.0 — 2026-12-17

### Общая память для Claude Code и Codex (0.7.0)
- Выпуск 0.7.0 (2026-11-20): общая память для Claude Code, Codex и Hermes — адаптеры хостов, MCP-сервер памяти, `weftctx install`/`uninstall`, `setup`/`doctor`, `backfill`/`reindex`, режим ноутбука. Подробные списки — в разделе 0.7.0 ниже.
- 0.8.0 выходит на этой основе без изменений формата базы; ниже — доработки §21 и §22/§22.1 и исправления совместимости.

### Параллельные вызовы инструментов памяти (§21)
- `weftctx mcp` выполняет вызовы инструментов (`tools/call`) в пуле потоков: ответы пишутся по мере готовности, каждый со своим `id`; `initialize`, `tools/list`, `ping` и ошибки разбора отвечаются сразу, в порядке прихода.
- Размер пула — `mcp.max_parallel` (по умолчанию 8; `1` — прежнее поведение). Предел действует на один процесс сервера памяти (у каждой сессии агента свой); запросы сверх пула ждут в очереди.
- Каждый вызов работает со своими данными и своим подключением к базе; при закрытии сервер дожидается выполняемых вызовов.
- Большой пул реранкера режется на части по объёму (`retrieval.reranker.max_request_chars`, по умолчанию 100 000 символов), части уходят параллельно (не больше `mcp.max_parallel` за раз), оценки собираются обратно по номерам.
- Живой замер 2026-11-19: три поиска сразу на сервере — 14,5 → 6,6 с; пул Hermes 300 × 2000 символов — 6 частей, 5,0 с, без запасного OpenRouter.

### Отбраковка результатов реранкера (§22, §22.1)
- Отказ фильтра безопасности по входу (ответ 422) больше не лишает сортировки весь пул: часть делится пополам и половины отправляются заново, пока отклонённый кусок не сократится до одного документа. Остальные документы получают оценки как обычно; 5xx и тайм-аут не дробятся.
- Отклонённые тексты запоминаются в общем файле рядом с базой (`db/reranker-rejected.txt`, до 2000 последних отпечатков) — его видят шлюз Hermes и все серверы памяти, в том числе после перезапуска; в следующих ходах такие документы сразу идут без оценки, а через несколько ходов пул снова сортируется целиком.
- Если после дробления что-то осталось неразобранным, весь пул сохраняет прежний порядок без реранкера; вниз опускаются только доказанно отклонённые документы. После первого раунда делятся сначала самые мелкие куски, не больше 4 за раунд.
- Предел дополнительных запросов на одну сортировку — `retrieval.reranker.rejection_retries` (по умолчанию 32); общий лимит времени на реранкер за запрос (`turn_budget_seconds`) действует на всё вместе.
- Оценки разных провайдеров одной модели приводятся к одной шкале 0…1 (у NVIDIA — «сырое» число модели, у OpenRouter — сигмоида), чтобы части, обработанные разными провайдерами, склеивались в правильный порядок.
- Отклонённый запрос (400/413/422) считается ответом, а не поломкой сервиса: предохранитель не открывается, сортировка с оценённой частью пула — успех.
- В журнал пишется одна строка на сортировку с отказами: сколько документов не принято, сколько ушло дополнительных запросов и номера записей.

### Исправлено в 0.8.0
- `bind_session_state` — приведён к контракту Hermes 0.23.6: позиционные `session_db` и `session_id`, keyword-only `persistence` (принимается и игнорируется).
- Конфигурация — документированный сентинел `-1.0` для `score_recency_weight` (отрицательное значение = веса по режиму вопроса) больше не даёт ложного предупреждения о значении вне границ.
- Проверка модели (`probe_llm`) — `max_tokens` 5 → 512, чтобы reasoning-модели успевали вернуть ответ, а не тратить весь лимит на размышление.

### Совместимость
- Формат базы относительно 0.7.0 не меняется.

## 0.7.0 — 2026-11-20 — общая память для Claude Code и Codex

### Claude Code и Codex
- Команда `weftctx` ставится как отдельная программа (`uv tool install` / `pipx`). Память теперь общая: Claude Code, Codex и Hermes пишут в одну базу, у каждой записи — агент, компьютер, время и папка. Каждый агент читает либо всю базу (`shared`, по умолчанию), либо только свои записи (`isolated`).
- Хуки записывают сообщения, вызовы инструментов и их результаты в очередь (около 50 мс на событие, агент никогда не ждёт и не падает); фоновый обработчик переносит очередь в базу.
- Сервер памяти MCP (`weftctx mcp`): поиск по смыслу и словам, запись целиком, соседние записи, справка. Несколько вызовов от агента выполняются параллельно (`mcp.max_parallel`, по умолчанию 8).
- Справка при старте сессии и после сжатия контекста: цель, решения, последние действия, затронутые файлы и ошибки.
- `weftctx install` / `uninstall` для Claude Code и Codex: сначала показывает изменения, делает копии файлов, трогает только свои записи; `uninstall` возвращает настройки как было.
- `weftctx setup` и `weftctx doctor`: три сервиса (эмбеддинги, реранкер, модель для служебных задач) проверяются одним коротким запросом; без них — ограниченный режим, и об этом сказано прямо.
- `weftctx reindex` после смены модели эмбеддингов; дозаполнение векторов для записей, сделанных, пока сервис не работал.

### Второй компьютер
- Режим ноутбука (`weftctx setup --remote USER@HOST`): база живёт на одном компьютере, ноутбук отправляет свою очередь по SSH в конце каждого хода и берёт поиск и справку с сервера. Пока ноутбук без сети, ничего не теряется.
- В подписях записей — имя компьютера и местное время со смещением от UTC.

### Реранкер
- Большой пул отправляется частями по размеру.
- Если фильтр реранкера отклоняет отдельные тексты (ответ 422), WeftCtx делит части и находит именно их. Найденные тексты запоминаются в общем файле рядом с базой, поэтому их видят все процессы и после перезапуска; через несколько ходов пул снова сортируется целиком. Пока не всё найдено, порядок остаётся прежним, без реранкера. `retrieval.reranker.rejection_retries` (по умолчанию 32).
- Оценки разных провайдеров одной модели приводятся к одной шкале 0…1 (один отдаёт «сырые» числа модели, другой — уже пересчитанные), поэтому части, обработанные разными провайдерами, сравниваются правильно.
- Отклонённый запрос (400/413/422) считается ответом, а не поломкой сервиса.

### Исправлено
- Устаревший обработчик очереди после обновления передаёт работу новому.
- Длинные или необычные аргументы инструментов больше не останавливают очередь сессии.

### Совместимость
- Изменения базы только добавляют таблицы и поля; 0.6.2 продолжает работать с обновлённой базой. **Обновите плагин Hermes до 0.7 до того, как в ту же базу начнут писать Claude Code или Codex:** 0.6.2 может после перезапуска перехватить чужой разговор.
- Внутренние рабочие документы (ТЗ, аудиты, журналы) убраны из репозитория.

## 0.6.2 — 2026-11-15

### Блок найденной памяти (`[WEFTCTX RECALL]`)
- Повторы убраны: одинаковый текст (без учёта дат, номеров процессов и пробелов) попадает в блок один раз — самый свежий экземпляр — и не дублирует то, что уже лежит в контексте. На реальных разговорах повторов было 16–19% блока, стало 0%; кеш не изменился. `retrieval.ranking.dedup_same_text`.
- Свежесть считается по месту записи в ряду найденного, а не по часам: последние 5% — 100%, к середине ряда ~25%, дальше мягкий спад, но не ниже 5%. Перерыв в месяц ничего не «состаривает». Свежесть умножается на близость к теме (`близость × (0,7 + 0,3 × свежесть)`), поэтому свежая, но далёкая запись не обгоняет старую точную. `retrieval.ranking.*`; прежнее поведение — `recency: clock`, `combine: sum`.
- Реранкер получает лучшие 300 кандидатов по эмбеддингам (раньше все), его оценка совмещается со свежестью, а не заменяет её (`retrieval.reranker.max_docs`, `replaces_score`).
- Таймаут реранкера 10 → 45 с; новый общий лимит ожидания реранкера на один запрос — 60 с (`retrieval.reranker.turn_budget_seconds`), чтобы несколько вызовов подряд не держали ход минутами.
- Порог похожести (`retrieval.ranking.min_similarity`) добавлен как настройка, по умолчанию выключен — в тестах он только ухудшал результат.
- Харнесс: 26 сценариев, 145 вопросов, окно 40k — было 95, стало 107 (с реранкером); новые сценарии «неделя плотной работы» и «проект раз в месяц».

## 0.6.1 — 2026-11-14

### Исправлено
- Сводка задачи (enrichment) снова работает. Ошибка: блок сводки получал собственный пустой словарь вместо общего, поэтому не видел модель, которую Hermes передаёт в `update_model()`, и всегда шёл во вспомогательный клиент Hermes (тот падал на ключе Google). Теперь сводку делает модель текущего разговора из Hermes — тот же провайдер, адрес и ключ; при смене модели или провайдера в Hermes сводка следует за ней. Вспомогательный клиент Hermes остался запасным путём. Явные ключи `enrichment.endpoint/model/api_key` по-прежнему важнее всего.

## 0.6.0 — 2026-11-14 — WeftCtx

Проект переименован из Hermes-Mneme в **WeftCtx**: независимое от хоста ядро памяти и кеш-дружественной сборки контекста, Hermes подключается адаптером. Ниже — изменения по фазам переработки.

### Пересборка по теме

- При пересборке дословно берутся сообщения текущей темы: если разговор ушёл с рыбалки на микроконтроллеры и новая тема устоялась (≥ 6 содержательных сообщений), хвост рыбалки не тащится. Если разговор вернулся к старой теме, её прошлые ходы попадают в блок памяти `[TOPIC HISTORY]`. Не меньше 30% L последних сообщений остаются всегда.
- Тема определяется по эмбеддингам сообщений пользователя (порог подобран на реальных сессиях); короткие реплики и служебные сообщения Hermes игнорируются. Группа настроек `topic.*`.

### Пила (cache-first)

- Новый режим сборки `assembly.mode: sawtooth` — **по умолчанию с 0.6.0** (`legacy` оставлен для отката). Контекст растёт до H (70% окна), один раз пересобирается до L (80% от H) и снова растёт; между пересборками промпт только дописывается, поэтому провайдер отдаёт его из кеша. На копиях реальных сессий (200 вызовов): 97,5–97,8% из кеша против 0,8%, подготовка ~0,16 c против 6–16 c на вызов; полнота фактов в харнессе (24 сценария) 65,9% против 68,2% у legacy.
- Изменяющиеся данные — только в конце: заголовок хода `[WEFTCTX TURN …]` (номер хода, тема, счётчик событий, изменения цели) и свежий поиск `[WEFTCTX RECALL]` под каждое новое сообщение пользователя; пишутся один раз и не меняются.
- Пересборка по простою/резюме, если кеш остыл (`assembly.cache_cold_after_seconds`, по умолчанию сутки) и есть что сжимать; при изменении истории хостом; при переполнении. Огромное новое сообщение обрезается, а не ломает кеш.
- Порядок найденных событий детерминирован (раньше «свежесть» считалась от текущего времени, и порядок менялся на каждом вызове) — исправление действует и в legacy.
- Новые таблицы (только добавление): `assembly_state`, `message_overrides`.

### Ядро и адаптеры, новое имя

- Проект переименовывается в **WeftCtx**. Ядро — независимый от хоста пакет `weftctx/` (`WeftCore`); Hermes подключается через `adapters/hermes/`. Для Hermes ничего не меняется: папка плагина, имя движка `hermes-mneme`, база и настройки на прежних местах.
- Режим «только память» (`adapter.capabilities: [memory]`): запись, граф, поиск и инструменты без подмены запросов — для агентов, которые не дают управлять контекстом.
- `adapters/dummy.py` — второй, тестовый хост; `tests/conformance/` — общие сценарии для любого адаптера; контракт — `docs/WEFTCTX_HOST_ADAPTER_CONTRACT.md`.
- Переменные окружения `WEFTCTX_<KEY>` (прежние `HERMES_CTX_<KEY>` работают); каталог данных можно задать `WEFTCTX_HOME`.

### Исправления и конфигурация

- #11: событие больше не теряется, когда dedup убрал его «как уже в хвосте», а хвост потом урезался — оно возвращается в [RETRIEVED CONTEXT]; финальная проверка размера сначала сбрасывает ходы tail extension, а не блок найденной памяти. `loss_probe` в trace: каждое событие пула либо в промпте, либо с причиной. Доля вопросов харнесса с фактами в промпте: 43,8% → 71,9%.
- Конфиг: единый реестр значений по умолчанию (#13), вынесены захардкоженные числа (#21), выключатели стадий (#23), `retrieval.reranker.request_limit_param` (#22; по умолчанию ничего не шлётся — совместимо с NVIDIA NIM). Поведение при настройках по умолчанию не изменилось.
- config.yaml можно писать группами (`segmentation: {drift_threshold: …}`); старые плоские имена работают с предупреждением до v0.7; неизвестные ключи — предупреждение. `config.yaml.example` с описанием каждой настройки на русском генерируется `scripts/gen_config_example.py`.
- trace `kind=overflow`, когда обязательный контент не помещается (#15).

### Наблюдаемость и инструменты проверки

Поведение сборки контекста не изменилось (legacy v0.5.3), все 248 исходных тестов зелёные без правок.

- trace.jsonl: запись `kind=usage` на каждый вызов модели — сколько токенов провайдер отдал из кеша (Hermes canonical, Anthropic, OpenRouter, DeepSeek); строка `cache: … hit=…%` в agent.log.
- trace.jsonl: `final_composition` — фактическая раскладка отправленного промпта по зонам (system с разбивкой по блокам, memory, tail, current) и хеши зон; запись `kind=call` для вызовов без сборки. `budget.protected_tail` и `budget.retrieved` теперь считаются по отправленному, исходные пулы — в `budget_pool` (#12, #16, #17).
- Оценка токенов у событий tool_call считается по самому вызову, а не по пустому тексту ассистента (#18). `datetime.utcnow()` заменён (#14).
- Новые ключи конфига: `log_cache_metrics`, `log_final_composition` (по умолчанию включены, на сборку не влияют).
- Скрипты: `replay_session.py` (офлайн-проигрыш реальной сессии на копии БД), `cache_sim.py` (симулятор префиксного кеша), `prompt_divergence.py` (где расходятся два промпта), `scenario_harness.py` (есть ли нужные факты в промпте), `cache_smoke_real_api.py` (короткий платный замер кеша провайдера — только с разрешения владельца).

## 0.5.3 — 2026-10-13

- Combine semantic and BM25 lexical candidates using reciprocal rank fusion and bounded reranking for distant memory.
- Show query-relevant excerpts with source role, session, segment and truncation metadata; preserve structured result identity when fetching and expanding source evidence.
- Exclude the current logical turn across native synthetic continuations and keep segment expansion scoped to its source session.
- Add generic guidance to search user statements and fetch primary evidence before attributing remembered facts.
- Build the derived FTS index atomically on first use without migrating or rewriting historical events. Keep the accepted 0.5.2 context architecture and drift configuration.
- Add hybrid retrieval, source excerpt, turn exclusion, expansion scope and memory guidance regressions.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.2] - 2026-10-10

### Fixed
- Recognize retained legacy history after resume even when provider call IDs were not stored, mixed assistant text was omitted, or compaction reordered the retained transcript. Matching consumes distinct historical occurrences within the active session and excludes explicitly new user input.
- Preserve repeated new input at reused transcript positions after compression, and distinguish tool calls with identical payloads but different provider IDs.
- Restore the provider-ID alias of an unfinished legacy tool call during replay so its eventual output keeps the original graph edge.
- Recognize Hermes's historical pruned-tool placeholder through the original call ID or a matched legacy graph edge, retaining the full stored result instead of duplicating it.
- Clarify the tool description for searching earlier topics in the same session, where `segment='all'` must be explicit.
- Report invalid search limits using the public `k` parameter and reject the unsupported `top_k` name instead of silently using the default limit.
- Export native context-tool argument schemas as OpenAI-compatible `parameters`, so Hermes and the provider receive the declared types and required fields.
- Repair malformed Mneme schemas retained in Hermes session tool pins before resume restores them; preserve the pin version, tool order, unrelated schemas and message history.

### Validation
- Added regressions for legacy transcript gaps, reordered/backfilled history, pruned tool results, distinct tool-call identities, compression boundaries and repeated native-hook requests.
- Existing event IDs and historical graph records are preserved. Legacy records without call IDs use occurrence matching; indistinguishable historical occurrences cannot be reconstructed exactly.

## [0.5.1] - 2026-10-10

### Fixed
- Preserve a new repeated user request after resume with either an empty or retained transcript. Native incoming-message boundaries separate new input from replay; identity namespaces survive restart and compression.

### Validation
- Added restart/repeated-request regressions, including identical assistant responses and compression after the resumed turn.
- Real configured embedding/rerank and Hermes LLM integration exercised request selection, ingestion, restart and retrieval of older events outside the protected tail. Operational reports and database backups remain private.

## [0.5.0] - 2026-10-10

### Fixed
- Session/segment/state lifecycle binding, persistent atomic counters, session/model/dimension scoped centroids and cache invalidation after background embeddings.
- Scoped exact vector recall before top-k, per-instance embedding endpoint/model/key/dimension, idempotent vec mappings and metadata after asynchronous reassignment.
- Configuration precedence and typed environment lists; effective segmentation settings.
- Current-topic tool filtering, mixed assistant text/tool events, provider-ID graph matching through restart/compression, replay deduplication and reset/ingestion serialization.
- Explicit estimated prompt overflow with complete field counting and atomic tool groups; current Hermes fail-open fallback remains a documented host limitation.

### Added
- Explicit read-only migration dry-run and atomic session-scoped legacy segment migration requiring SQLite backup API backup; protected-data digests, integrity checks and rollback tests.
- Offline regressions, independent review, full findings/acceptance report, 100k/1M diagnostic benchmarks and Linux/macOS CI matrix.

### Compatibility notes
- Embedding-only threshold now applies to normalized drift directly; real semantic calibration remains pending. Global recall requires `segment='all'` and may be expensive on large DBs.
- No automatic historical segment migration, semantic resegmentation or deletion; no Gateway Hygiene or model routing changes.

## [0.4.0] - 2026-09-16

### Added
- Native Hermes context-engine integration for current `main`:
  `select_context()` prepares request-only context before the provider call,
  and `on_turn_complete()` ingests the finalized turn after completion.
- Compatibility fallback for the pre-merge prototype hook
  `prepare_request_messages()`.
- Tests covering the native hook contract against current Hermes main.

### Changed
- `should_compress()` now disables the legacy every-turn compression path when
  the host Hermes exposes both native hooks, while preserving the old behavior
  on older Hermes builds.
- Prompt assembly preserves the current request tail during tool-continuation
  calls instead of re-appending the previous user message.
- Request-only prefill stays ahead of conversation history during assembly
  and is not ingested into the event store.
- Identical native request retries retain their selected memory context.
- `fetch_event` and `expand_context` accept unique event-id prefixes, matching
  the ids agents usually see in retrieved memory snippets.

## [0.3.0] - 2026-05-09

### Added — memory navigation
- New table `state_history` — append-only log of every `execution_state`
  update so the full goal trajectory of a session is preserved.
- New agent tools:
  - `list_segments(limit=10)` — table of contents of the current session.
  - `get_goal_history(limit=20)` — last N goals from `state_history`.
- `expand_context` gained `mode='segment'` — returns the spine of a
  segment (user messages + tool calls + last assistant message, max 15).
- `fetch_event` gained `full` flag; default content is capped to ~4000
  chars with a `truncated=true` marker.
- Prompt builder now emits up to three new blocks in the system message:
  - `[MEMORY ACCESS]` — fixed ~250-token hint listing the five cases when
    the agent must consult memory before asking the user or repeating work.
  - `[GOAL TRAIL]` — the last 3 unique goals with timestamps.
  - `[CHECKPOINT]` — injected once the loop guard trips.
- Loop guard: `_consecutive_memory_calls` counter in `engine.py` triggers
  a one-shot `[CHECKPOINT]` after N consecutive memory-tool calls without
  a productive action. Resets on any non-memory tool call.
- New config flags: `memory_access_hint_enabled`, `goal_trail_size`,
  `checkpoint_after_n_memory_calls`, `memory_tool_names`.

### Changed
- `prompt_builder.build()` signature accepts `goal_trail`,
  `memory_access_hint`, `checkpoint_block`. System message is composed of:
  override → memory hint → goal trail → execution state → checkpoint.
- Tool descriptions for `fetch_event`, `expand_context`,
  `get_execution_state` were rewritten to spell out when the agent should
  reach for them. `context_search` now documents cross-session recall via
  `segment='all', session='all'`.

### Notes
- The accumulated graph stays in the DB. The active window does **not**
  grow with session length: `[MEMORY ACCESS]` is fixed-size,
  `[GOAL TRAIL]` is ~50 tokens, `[RETRIEVED CONTEXT]` is bounded by
  `retrieved_budget_ratio`.
- Conscious non-goals: we do **not** replicate LCM-style hierarchical DAG
  injection (it inherits the "DAG eats the window" failure mode), and we
  do not externalize tool outputs to files.

## [0.2.0] - 2026-05-08

### Fixed — semantic tail
- After the first `compress()` of a session, retrieval returned `[]` for
  several turns because `index.search()` filtered by the literal current
  `session_id` and ignored the parent chain. Five-file fix:
  - `store.get_latest_compressed_session()` walks `sessions.parent_id`.
  - `index.search()` accepts a list of session ids and OR-filters the KNN.
  - `router._route()` resolves the lineage once per turn.
  - `engine` prefetches the lineage on session start.
  - `tools._context_search()` reuses the lineage when `session='current'`.
- The runtime semantics of `session='current'` are now "current session +
  all compression ancestors", not "literal current row".

## [0.1.0] - 2026-05-06

### Added
- Initial MVP implementation of the Context Engine Plugin.
- **Phase 0-6**: Event Store (SQLite), Parser, Embedding Index (Jina + sqlite-vec), Classifier, Context Router, Prompt Builder.
- **Phase 7**: Observability module with trace logging (`trace.jsonl`).
- **Phase 8**: Agent Tools (`context_search`, `fetch_event`, `expand_context`, `get_execution_state`).
- **Phase 9**: Session Segmenter (basic, hard triggers).
- **Phase 10**: Execution Graph (basic, adjacency list).
- **Phase 11**: Config system (`PluginConfig`, environment variables, YAML).
- **Phase 12**: Tests structure (`tests/unit/`, `tests/integration/`) with 9 passing tests.
- Documentation: `README.md`, `LICENSE`, `pyproject.toml`, `.gitignore`.
- Docs: `docs/architecture.md`, `docs/configuration.md`, `docs/development.md`.

### Notes
- This is an MVP (Minimal Viable Product) release.
- Segmentation, Graph traversal, and Delta Extraction are simplified.
- Performance optimization (async embedding, etc.) is left for future versions.

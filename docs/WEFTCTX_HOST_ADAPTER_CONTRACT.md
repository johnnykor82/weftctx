# WeftCtx: контракт ядра и адаптера хоста

Версия контракта: 0.6 (Ф2). Источник истины для обеих сторон: ядра `weftctx/` и любого адаптера в `adapters/`.
Хост — агентная система (Hermes и др.), адаптер — тонкий слой, переводящий события хоста в вызовы ядра.

## 1. Уровни подключения

| Уровень | `adapter.capabilities` | Что получает хост |
|---|---|---|
| Полный | `[memory, assembly]` | Запись ходов, память (граф, смысловой и лексический поиск), инструменты памяти **и** сборка контекста для каждого запроса к модели |
| Только память | `[memory]` | Запись ходов, память и инструменты. Запросы к модели не меняются: `select_context` записывает ход и возвращает `None` |

Хосту, который не умеет подменять сообщения запроса, нужен уровень «только память».

## 2. API ядра (`weftctx.core.WeftCore`)

Все методы потокобезопасны на уровне сессии. Сообщения — формат OpenAI chat (`role`, `content`, `tool_calls`, `tool_call_id`, `name`).

| Метод | Когда вызывать | Семантика |
|---|---|---|
| `update_model(model, context_length, base_url="", api_key="", provider="")` | при старте и смене модели | пересчитывает бюджет от окна модели; параметры модели нужны LLM-обогащению как запасной путь |
| `on_session_start(session_id, **kw)` | начало разговора | `boundary_reason="compression"` + `old_session_id` — хост сменил id той же беседы (состояние переносится); без них — новая или возобновлённая сессия (возобновление определяется по наличию событий в базе) |
| `select_context(request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0)` | перед **каждым** вызовом модели | ядро записывает новые сообщения и решает: `None` — отправить запрос хоста как есть; список — отправить его вместо запроса. Хост не должен изменять возвращённый список, кроме служебной разметки кеша |
| `on_turn_complete(messages, usage=None)` / `ingest_turn(messages, usage=None)` | после завершения хода пользователя | записывает ход полностью; повторный вызов с тем же транскриптом идемпотентен |
| `update_from_response(usage)` | после каждого ответа модели | usage в любом из форматов: канонический Hermes, Anthropic, OpenAI/OpenRouter, DeepSeek (см. `composition.extract_cache_metrics`); пишет метрики кеша в trace |
| `on_session_end(session_id, messages)`, `on_session_reset()` | конец разговора, `/new` | закрывает сессию в базе, сбрасывает привязку |
| `get_tool_schemas()` / `handle_tool_call(name, args, **kw)` | регистрация и вызов инструментов | инструменты памяти: `context_search`, `fetch_event`, `expand_context`, `list_segments`, `get_goal_history`, `get_execution_state`, `recall_recent`; ответ — JSON-строка |
| `get_status()` | по желанию хоста | бюджет, путь к базе, последнее переполнение |

### Что передавать в `select_context`

- `request_messages` — ровно то, что хост собирается отправить (system первым, если он есть).
- `conversation_messages` — полный транскрипт хоста **без** system, с полями хранения, если они есть (`message_uid` и др.). Ядро берёт идентичность сообщений отсюда.
- `incoming_message` — новое сообщение пользователя на первом вызове хода (`None` на продолжениях после вызова инструмента).
- `budget_tokens` — окно модели; ядро ограничит бюджет меньшим из собственного и этого.

## 3. Что хост обязан гарантировать ядру

1. **Стабильный транскрипт между вызовами**: уже переданные сообщения не переписываются и не переставляются. Если хост всё же сокращает или переписывает историю (своя гигиена/компакция), ядро обязано это пережить (в Ф3 — через пересборку с причиной `host_drift`); но каждая такая правка стоит кеша.
2. **Порядок tool-сообщений**: результат инструмента идёт после сообщения ассистента с соответствующим `tool_calls[].id`.
3. **Идентичность сообщений**: стабильный `message_uid` у каждого сообщения в `conversation_messages`; если хост его не даёт — ядро опирается на позицию и содержимое (адаптер может синтезировать uid = sha256 канонических байтов).
4. **Вызов `select_context` перед каждым вызовом модели**, включая продолжения после инструментов, и `on_turn_complete` после хода.

## 4. Что ядро гарантирует хосту

1. **Ничего не теряется молча**: каждое событие из пула сборки либо в промпте, либо в `trace.jsonl` (`loss_probe`) с причиной.
2. **Текущее сообщение последнее** (кроме продолжения после инструмента — там последним остаётся результат инструмента).
3. **Группы инструментов неделимы**: результат инструмента не попадает в промпт без своего вызова.
4. **Fail-safe**: при ошибке ядро не портит историю хоста — хост отправляет свой запрос.
5. **Переполнение явно**: если обязательный контент (system + текущий запрос + минимальный хвост) не помещается в бюджет, `select_context` бросает `PromptBudgetExceeded(actual_tokens, budget_tokens)` и пишет trace `kind=overflow`. **Адаптер обязан** поймать его и отправить исходный запрос хоста (Hermes делает это сам: его вызов `select_context` fail-open).
6. **Кеш-дружественность (с Ф3, режим `assembly.mode: sawtooth`)**: между пересборками каждый следующий промпт начинается побайтно с предыдущего (append-only); пересборки редкие, с причиной в trace.

## 5. Точки подключения адаптера (переопределяемые методы ядра)

| Метод | По умолчанию в ядре | Что делает адаптер Hermes |
|---|---|---|
| `_host_session_id()` | `None` | id сессии из `hermes_logging._session_context` (выставляется Hermes в начале каждого хода) |
| `_host_agent_session_id()` | `None` | `agent.session_id`, если хост прицепил объект агента |
| `_native_request_hook_name()` | `"select_context"` | проверяет, какой хук есть у установленной версии Hermes |
| `_native_hooks_available()` | `True` | `True`, если Hermes умеет `select_context` и `on_turn_complete`; иначе включается старый путь `compress()` |
| `_host_llm_call()` | `None` | клиент Hermes `auxiliary_client.call_llm(task="enrichment")` для LLM-обогащения |

Адаптеру, которому нужен базовый класс хоста, проще всего наследоваться так: `class MyEngine(WeftCore, HostBaseClass)` — ядро вызывает базовые `on_session_reset`/`get_status` хоста, если они есть.

### Optional `chat_voice_mode` (WEFTCTX-06)

`chat_voice_mode` — optional backward-compatible per-turn input. The host passes it to a
plugin only when the plugin declares the parameter in its own signature (an engine or
provider that accepts only `**kwargs` never receives it):

- `select_context(..., chat_voice_mode: bool | None = None)`: `True` forces `PREFETCH`
  regardless of `context_prepare_mode_text`; in every other case (`False` or `None`, any
  source mode) the mode follows `context_prepare_mode_text` (config-first, owner decision
  2026-12-27 16:27 MSK).
- `prefetch(..., chat_voice_mode: bool | None = None)` / `queue_prefetch(..., chat_voice_mode: bool | None = None)`
  on memory plugins: `True` means voice fast mode — the plugin returns its voice-mode notice
  (no automatic recall, nothing queued); `False`/`None` keeps the normal path.

The signal is a separate per-turn chat flag (`agent._turn_chat_voice_mode`, taken at the
admission boundary before `_voice_turn_pending` is consumed); it is not inferred from message
text or from `source_mode`.

Config-first for an absent `trusted_admission` (owner decision 2026-12-27 16:27 MSK,
supersedes the tri-state): whenever the host supplies no trusted admission but the incoming
message carries a durable `message_uid`, WeftCtx synthesizes a local `unknown` admission
(`turn_id` = `message_uid`) — for a modern host (`chat_voice_mode=False`) and a legacy host
(no `chat_voice_mode`, `None`) alike, and also for `chat_voice_mode=True` without a payload.
The mode then resolves through the config-first policy: `True` forces `PREFETCH`; any other
value follows `context_prepare.mode_text`. With no admitted trusted turn the mode still comes from `context_prepare.mode_text`
(config-first): inline/shadow/off apply literally; only `prefetch` falls back to inline
(`no_trusted_turn_prefetch_fallback_inline`) — the packet pipeline cannot run without an
admitted turn, so a prefetch-configured host without a durable uid never dead-ends.
Explicit-but-invalid admission payloads still clear the turn (never synthesized).
Repeated `select_context` calls within one unfinished turn (the same durable `message_uid`
re-presented, e.g. per LLM iteration) are idempotent: the already-admitted ordinal is
reused, never re-admitted, so the prefetch commit/prepare survives the whole turn.
On such a repeat the durable admission record is authoritative: a drifted or invalid
`trusted_admission` payload (different `turn_id`, unknown `source_mode`) does NOT clear
the in-flight turn; after a restart (in-memory state lost) the admitted identity
(`turn_id`/`source_mode`/predecessor/ordinal) is restored from the durable record.
`chat_voice_mode` is NOT stored in the admission record. A no-op repeat (in-memory
state intact) leaves the admitted context untouched — `tc.chat_voice_mode` stays the
ADMITTED value. Only the restore path (state lost, e.g. after a restart) re-reads the
host's CURRENT per-turn `chat_voice_mode` (the durable record does not store it). In a
real host the cvm is constant within a turn, so the difference is observable only when
the flag flips mid-turn; admission is never re-run either way.
The idempotency check restores the durable gate before the policy gate: a corrupt
admission snapshot raises inside the engine on ANY turn (including inline/off-configured
hosts) — the exception is not caught by `select_context` (the only engine-side exception
handled there is `PromptBudgetExceeded`), so the turn fails closed within the engine.

### Identity keys: `HERMES_NATIVE_MODEL` (WEFTCTX-09)

The trusted Hermes-native adapter binds `_identity_key_scheme()` to
`HERMES_NATIVE_MODEL = 3`. Digest v3 hashes only the model-visible allowlist
projection of a message: `role`, effective `content` (non-empty `api_content`
for user/assistant, wire `strip`, media parts), canonical `tool_calls`
(`id`/`function.name`/canonical `arguments`), `tool_call_id`, `name` for
user/assistant, non-empty reasoning carriers. Bookkeeping/transport fields are
excluded. On the first native call an existing scheme-2 cycle migrates once via
`key_scheme_migration` (2→3). `legacy_compress` (host `engine.compress()`) in an
active native cycle keeps the stored native scheme and does not switch to
LEGACY; compaction with changed history remains a legitimate rebuild boundary.

### Speculative prepare timing (WEFTCTX-07)

The host contract is unchanged (`select_context` before the LLM call,
`on_turn_complete` after the turn is persisted). Inside the plugin, the
prefetch packet is now built speculatively in the background at admission
(inside `select_context`, PREFETCH policy only) and published durably only
after the turn is COMMITTED (`on_turn_complete`). If the speculative build is
not ready at commit time, the previous post-commit prepare path runs as a
fallback; a non-committed turn discards the speculative result.

## 6. Данные и настройки

- Каталог данных (`config.yaml`, `db/plugin.db`, `trace.jsonl`): переменная `WEFTCTX_HOME`; по умолчанию — папка, содержащая пакет `weftctx/` (для Hermes это папка плагина, данные прежних версий остаются на месте).
- Настройки: `config.yaml` (группы, см. `config.yaml.example`), переменные `WEFTCTX_<KEY>` (прежние `HERMES_CTX_<KEY>` работают), явный словарь в `PluginConfig({...})`.
- База и схема: только аддитивные миграции; старая версия плагина работает с новой базой.

## 7. Как подключить новый хост — по шагам

1. Создайте `adapters/<host>.py`. Если хосту нужен свой базовый класс — `class <Host>Engine(WeftCore, <HostBase>)`, иначе используйте `WeftCore` напрямую.
2. Переопределите нужные точки подключения из §5 (часто — ни одной).
3. Решите уровень: умеет ли хост отправлять модели список сообщений, который вернул движок? Если нет — `adapter.capabilities: [memory]`.
4. Свяжите события хоста с API §2: старт сессии → `on_session_start`; перед вызовом модели → `select_context` (и отправьте результат, если он не `None`); после ответа → `update_from_response`; конец хода → `on_turn_complete`; инструменты хоста ← `get_tool_schemas`/`handle_tool_call`.
5. Оберните `select_context` в `try/except PromptBudgetExceeded` → отправить исходный запрос (если хост сам не fail-open).
6. Прогоните `tests/conformance/` со своим адаптером: добавьте его в параметры фикстуры `make_host`. Образец простейшего хоста — `adapters/dummy.py` (`DummyHost`).

## 8. Режим пилы (`assembly.mode: sawtooth`)

Что меняется для хоста:

- Пока весь запрос меньше верхней отметки H, `select_context` возвращает `None` (запрос хоста как есть).
- После этого ядро отправляет: system хоста + постоянная подсказка о памяти (P0), блок `[WEFTCTX MEMORY]` (P1), сообщения хоста от якоря дословно. К каждому новому сообщению пользователя спереди добавляются строка `[WEFTCTX TURN …]` и, если нашлось, `[WEFTCTX RECALL]`. Они пишутся один раз и дальше повторяются байт в байт.
- Каждый следующий вызов — это предыдущий промпт плюс новые сообщения (append-only), пока не случится пересборка. Причина пересборки пишется в trace (`call_mode=sawtooth_rebuild`, `reason`): `watermark`, `idle`, `resume`/`resume_cold`, `host_drift`, `overflow`.
- **host_drift**: если хост переписал, удалил или переставил уже отправленное сообщение, изменил system или префикс запроса — ядро пересобирает. Кеш в этот момент всё равно потерян правкой хоста.
- Состояние цикла хранится в базе (`assembly_state`, `message_overrides`). Перезапуск хоста продолжает цикл без пересборки, если кеш тёплый.
- Для сверки нужен стабильный `message_uid` в `conversation_messages`; без него ключ — хеш содержимого (дубликаты разрешаются по последовательности).
- `update_from_response(usage)` калибрует оценку токенов по фактическим `prompt_tokens` провайдера.

Conformance-набор прогоняет все сценарии §7 в обоих режимах (`legacy` и `sawtooth`) на обоих адаптерах.

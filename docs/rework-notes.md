# Rework notes (v0.6)

Расхождения ТЗ с кодом, факты о хосте и провайдере, решения по ходу работ.
ТЗ: `docs/rework/SPEC-v0.6-rework.md`.

## Ф0 — 2026-11-13

### Хост Hermes и метки кеша (ТЗ §3.1)

- `select_context` вызывается **до** расстановки меток кеша: `agent/turn_request_assembly.py:145` → `_apply_context_engine_selection`, затем `agent/turn_api_request.py:128` → `_redecorate_prompt_cache_for_provider` → `build_prompt_cache_plan` / `apply_anthropic_cache_control` (`agent/prompt_caching.py:345`).
- Раскладка меток для Anthropic-совместимых маршрутов: system (статический префикс хоста + весь system, если system начинается с префикса) + скользящие метки на 2-3 последних сообщениях. Второй breakpoint в адаптер добавлять не нужно.
- Для `provider: custom`, модель `default` (DeepSeek через LiteLLM → OpenRouter) метки, по политике `anthropic_prompt_cache_policy` (`agent/agent_runtime_helpers.py:1739`), скорее всего не ставятся; DeepSeek кеширует префикс автоматически, метки ему не нужны.
- Usage в `update_from_response` приходит в каноническом виде хоста (`agent/turn_usage.py:117`): `prompt_tokens`, `input_tokens` (без кеша), `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`. `composition.extract_cache_metrics` понимает и его, и сырые форматы Anthropic / OpenRouter / DeepSeek.
- `message_uid` есть в `conversation_messages` (persistence-поле), из `request_messages` хост его вычищает.

### Диагностика промахов кеша (ТЗ §3.2)

Инструмент: `scripts/replay_session.py` на копии `~/mneme-diag/home` (клон `~/.hermes`, живая установка не используется), `scripts/cache_sim.py --preset deepseek`, `scripts/prompt_divergence.py`.

VPN-сессия, 40 последних вызовов модели (legacy v0.5.3):
- все 40 вызовов — `assembled`; общий префикс соседних вызовов — **в среднем 1,18%** (только system);
- между ходами меняется system: блоки `memory_stats` («В сессии 2646 событий» → «2648»), `execution_state`, иногда `goal_trail`; внутри хода — `tail.first` (граница хвоста сдвигается);
- симулятор DeepSeek: **0,8%** токенов из кеша — сходится с наблюдением владельца (фиксированные ~5 400 токенов из кеша при 400k промпте);
- `select_context` занимает **6-16 c на вызов** (ingest + retrieval + сборка на 2 000 сообщений). Это отдельная проблема задержки, в ТЗ её не было — добавить в цели Ф3 (между пересборками промпт восстанавливается без сборки).

### Оценка токенов (проблема №30)

Пары «Prompt built. Total tokens» → «prompt_tokens» провайдера из `agent.log` (352 пары, без фоновой проверки): оценка mneme / факт — **медиана 1,22**, p10 1,07, p90 1,31. Mneme завышает размер промпта на ~22%, пороги срабатывают раньше, чем должны. Калибровка — Ф3.

### Сегментация (проблема №31)

`plugin.db` (копия): 109 192 события, 947 сессий, 979 сегментов. Из 35 сессий длиннее 500 событий у **23 один сегмент**, у 8 — два, максимум 9. Сегментатор почти не видит смену темы в длинных сессиях — тематическая пересборка (Ф4) без его настройки работать не будет. Замер и подстройка — первая задача Ф4.

### Побочный эффект при диагностике

`~/.hermes/hermes-agent/venv/bin/python` — не интерпретатор, а обёртка Hermes: при запуске она выполнила синхронизацию зависимостей живой установки (receipt `pm_20261113T151923Z-sync`, outcome ok, коммит и пакеты не изменились). Для работ используется отдельный venv `~/mneme-diag/venv`. Запрет внесён в ТЗ §1 п.4.

### Живой замер кеша DeepSeek через LiteLLM → OpenRouter (2026-11-13, разрешение владельца)

`scripts/cache_smoke_real_api.py --model default`, префикс ~9 900 токенов, к нему дописываются короткие сообщения. Два прогона, суммарно 16 запросов.

| Прогон | Пауза между запросами | Повторные запросы с кешем | Читалось из кеша |
|---|---|---|---|
| 1 | 2 c (+ 6 мин перед последним) | 4 из 6 (в 2 — ноль) | 9 856 токенов (98,9-99,5%) |
| 2 | 20 c | 6 из 6 | 9 856 токенов (98,9-99,5%) |

Выводы:
- кеш автоматический, метки не нужны; `usage.prompt_tokens_details.cached_tokens` (OpenRouter) приходит через LiteLLM — `extract_cache_metrics` его читает;
- **кеш строится не мгновенно**: префикс, отправленный 2 c назад, иногда ещё не читается, через 20 c — всегда. В симулятор добавлен `build_delay` (5 c, пресет deepseek). Риск для Ф3: вызовы внутри одного хода (tool-continuation) идут с интервалом в секунды — первый вызов после пересборки может не попасть в кеш, это нормально;
- после паузы 6 мин кеш жив (значение по умолчанию «холодный через сутки» не противоречит замеру; более длинные паузы не мерились);
- изменение одного байта в начале — 0 из кеша (как и ожидалось);
- прочитанная длина кратна 64 (9 856 = 154 × 64), но не росла вместе с дописанным хвостом (прирост был 16 токенов за запрос, меньше единицы кеша). Как кешируется дописываемый хвост, проверить в приёмке Ф3 на реалистичных ходах (тысячи токенов за ход);
- `raw_usage_keys`: completion_tokens, completion_tokens_details, cost, cost_details, is_byok, prompt_tokens, prompt_tokens_details, total_tokens. Поля «запись в кеш» нет.

## Ф1 — 2026-11-13

- **#11.** Причин потери две: (а) dedup убирает кандидата «он в хвосте», а хвост потом урезается или до него не дотягивается; (б) финальная проверка размера в `prompt_builder` при малейшем перерасходе выкидывала весь [RETRIEVED CONTEXT] раньше, чем ходы, добавленные tail extension только для заполнения места. Исправлено: после сборки кандидаты, убранные dedup и отсутствующие в итоговом хвосте, возвращаются в retrieved (одна пересборка); финальная проверка сначала сбрасывает ходы tail extension, потом retrieved. Остаток — в `loss_probe` trace с причиной (INV-3).
- **#15.** Поведение не менялось (исходный тест ждёт исключение): `PromptBudgetExceeded` уходит хосту, Hermes отрабатывает fail-open и отправляет свои сообщения. Добавлена запись trace `kind=overflow`. Обработка на стороне адаптера — Ф2.
- **#20.** В коде плагина orphan-метрики нет: «19 088 событий без lineage» считались внешним навыком Hermes (`~/.hermes/skills/devops-hermes-mneme-diagnostics`), где уже отмечено, что отсутствие строки lineage — не потеря. Изменений в плагине не требуется; ключ `adapter.strict_lineage_check` из ред. 1 не вводится.
- **Конфиг.** Внутренние имена ключей остаются плоскими (код не переписывается); в config.yaml документированы групповые имена (`segmentation.drift_threshold`), карта — `KEY_PATHS`. Плоские имена в config.yaml принимаются с предупреждением до v0.7, неизвестные ключи — с предупреждением. В реестр добавлены ключи, которые код читал с литеральными значениями по умолчанию: `embedding_batch_size`, `bootstrap_probe_enabled`, `bootstrap_probe_k`.

### Ф1 grep-аудит магических чисел

Просмотрены engine, prompt_builder, router, segmenter, index, tools, enrichment, observability, store, graph, classifier, compressor. Структурные константы (0, 1, +4 токена обрамления сообщения, индексы, множитель `* 0.9` в цикле усечения среза, SQL, размеры хешей) не трогались. Все новые ключи имеют значение по умолчанию, равное прежнему литералу, поэтому собранные промпты не изменились.

Вынесено в реестр (ключ → группа в config.yaml, прежний литерал):

| Где | Значение | Ключ |
|---|---|---|
| prompt_builder.py (`STATE_CAP_TOKENS`) | 1000 | `state_cap_tokens` → `tools.state_cap_tokens` |
| prompt_builder.py (`MIN_PARTIAL_TOKENS`) | 200 | `retrieved_min_partial_tokens` → `budget.retrieved_min_partial_tokens` |
| prompt_builder.py (`SAFETY_MARGIN`) | 256 | `tail_extension_safety_margin_tokens` → `protected_tail.extension_safety_margin_tokens` |
| engine.py:1766 (порог тонкого пула) | 0.2 | `fallback_thin_pool_ratio` → `retrieval.thin_pool_ratio` |
| engine.py (порог «всё ещё тонко») | 0.5 | `fallback_still_thin_ratio` → `retrieval.still_thin_ratio` |
| observability.py (`MAX_TRACE_MB`, `MAX_ROTATIONS`) | 10, 3 | уже были `trace_log_max_mb`, `trace_log_max_rotations`; теперь параметры `Observability(max_mb, rotations)`, engine передаёт значения |
| segmenter.py (`COLD_START_MIN_EVENTS`) | 3 | `segmentation_cold_start_min_events` → `segmentation.cold_start_min_events` |
| segmenter.py (`SEGMENT_LARGE_WARN`) | 300 | `segmentation_large_warn_events` → `segmentation.large_warn_events` |
| router.py `rerank_search` (пул) | 40 | `reranker_search_pool` → `retrieval.reranker.search_pool` |
| router.py обе ветки rerank (срез документа) | 2000 | `reranker_doc_chars` → `retrieval.reranker.doc_chars` |
| router.py обе ветки rerank (таймаут) | 10 с | `reranker_timeout_seconds` → `retrieval.reranker.timeout_seconds` |
| router.py:407 (запасной decay) | 0.6 | теперь `DEFAULT_CONFIG["dependency_decay"]` |

Новые переключатели: `fallback_wide_segment_enabled`, `fallback_clean_query_enabled`, `tail_extension_enabled`, `reranker_request_limit_param` (см. docs/configuration.md). `DRIFT_THRESHOLD`, `DEFAULT_WEIGHTS`, `DEFAULT_CENTROID_*` в segmenter.py и константы `DEFAULT_*` в router.py теперь берутся из `DEFAULT_CONFIG`; в рантайме порог, веса, окно и кеш центроидов читаются через `_cfg` из конфига.

Оставлено как есть (файл:строка, значение, причина):

| file:line | Значение | Причина |
|---|---|---|
| router.py:22 | `DEFAULT_TOTAL_TOKENS = 16000` | ключа нет (бюджет задаёт `active_window_tokens`=0 → процент); константа нигде не используется |
| prompt_builder.py `PromptBuilder(total_budget=16000)` | 16000 | сигнатурный дефолт без ключа в реестре; engine всегда передаёт бюджет |
| router.py:31-44 | `MODE_WEIGHTS`, `TYPE_WEIGHTS` | таблицы весов скоринга, не скалярные настройки; отдельный дизайн ключей (Ф4), изменение поведения недопустимо |
| router.py:375 | `len(msg) > 500` | эвристика выбора режима retrieval, часть классификации |
| router.py:388 | `lambda_val = 0.01` | коэффициент затухания recency внутри формулы скоринга |
| router.py:259 | `[:10]` | число сущностей в запросе CLARIFICATION, часть построения запроса |
| classifier.py:195 | `0.35` | порог из спецификации классификатора; совпадает с `drift_threshold` по значению, но другая сущность (нельзя связывать без смены смысла) |
| classifier.py:109,31-33 | `max_entities=30`, `{2,40}` | параметры эвристики извлечения сущностей |
| engine.py:761 | `128000` | запасной размер окна, пока Hermes не вызвал `update_model`; не настройка плагина |
| engine.py:232, store.py:407 | `86400` | возраст «пустой сессии» перед чисткой, служебная очистка |
| engine.py:580, 984 | `% 100`, `500` | частота лога и размер пачки при переиндексации |
| engine.py:822 | `lost[:50]` | лимит записей в trace `loss_probe` |
| engine.py:1997 | `[:5]` | число top-чанков в trace |
| engine.py:2056-2069, 2575 | `500/300/100/200` символов | усечение целей и шагов в execution state; формат состояния, менять — менять поведение продукта |
| engine.py:2413 | `limit=5` | число целей в блоке `[CHECKPOINT]`; кандидат на ключ вместе с `goal_trail_size` (Ф3) |
| prompt_builder.py:336,338,406 | `5`, `160`, `16` | формат блока `[CROSS-SESSION CANDIDATES]` и меток времени |
| prompt_builder.py:442-452 | `200`, `1000` | правила сжатия execution state (Component 3 спецификации) |
| index.py:62-63 | `3`, `300` с | circuit breaker эмбеддингов (A10), комментарий в коде: политика принадлежит index.py |
| index.py:139,141 | `64000`, `128` | границы кеша эмбеддингов в памяти |
| index.py:174 | `timeout=60` | таймаут запроса к эмбеддинг-серверу; кандидат на ключ вместе с circuit breaker |
| index.py:363-364 | `60`, `40` | размеры пулов hybrid-поиска; тест `test_bounded_pool_is_distinct_from_public_k` фиксирует 40 |
| index.py:391 | `60` в `1/(60+rank)` | константа RRF, стандартное значение |
| index.py:330 | `[:40]` | число термов лексического запроса |
| index.py, store.py (`top_k=20`, `limit=…`) | значения по умолчанию аргументов методов | дефолты API, переопределяются вызывающим |
| tools.py:21-31,66 | `8`, `128`, `64` | границы обхода и превью JSON-структур внутри инструментов |
| tools.py:79,563,613,632,677,686,694,703 | `500`, `4000`, `15`, `200`, `10`, `20`, `50` | лимиты ответов memory-инструментов; описаны в схеме инструментов, меняют контракт с моделью, нужны отдельным ключом `tools.*` (Ф3) |
| enrichment.py:105-106,158,164 | `800/600/200`, `[:6]`, `[:5]` | усечение входа и числа тегов/решений enricher |
| store.py:530 | `keepalive_seconds = 120` | окно «живой» сессии при ingest |
| store.py:802,1010,1046,1055 | `600`, `200`, `5` | усечения превью в store |
| compressor.py | `chars_per_token=4` | приближение tiktoken |

Проверено, что отключение действительно выключает стадию: `reranker_enabled=False` (обе ветки rerank), `segmentation_enabled=False`, `llm_enrichment_enabled=False` (enricher не опрашивается), `bootstrap_probe_enabled=False`, `memory_access_hint_enabled=False`, `checkpoint_after_n_memory_calls=0`, `dependency_max_depth=0` (граф не обходится). Исправлений не потребовалось.

### Ф1: проверка «сборка не изменилась» после рефакторинга конфига

Офлайн-проигрыш 4 последних вызовов VPN-сессии кодом до рефакторинга (5167cf1) и после: system (без таймстемпов [GOAL TRAIL]) и хвост — побайтно равны; различается только [RETRIEVED CONTEXT]. Он же различается между двумя запусками **одного и того же** кода: выдача поиска недетерминирована (живой реранкер / порядок кандидатов, проблема №10), а [GOAL TRAIL] содержит время ингеста (№3). Оба пункта — Ф3 (§4.6). Для сравнения сборок между версиями replay нужно запускать с `reranker_enabled: false` и нормализацией таймстемпов.

### Ф1: что нашлось при описании настроек (не исправлено, открытые пункты)

Описания в `config.yaml.example` честно помечают это; исправления — отдельными карточками (кандидаты в Ф3/Ф5, решение владельца):

- **Ключи, которые код не читает:** `tokenizer.counter` (всегда tiktoken), `retrieval.embedding.provider` (всегда OpenAI-формат `/v1/embeddings`; docs обещают ollama), `enrichment.delta_extraction`, `observability.debug_mode`, `segmentation.weights` (сигналы сущностей/фраз не передаются в `calculate_drift_score` — решает только расхождение эмбеддингов; возможная причина «одного сегмента на сессию», №31), `budget.state_ratio` (считается, но не используется; реальный потолок — `tools.state_cap_tokens`).
- **Ноль не выключает:** `int(x or default)` у `enrichment.every_n_turns / max_history_turns / timeout_seconds / max_tokens`, `retrieval.embedding.batch_size`, `cross_session_bootstrap.k`; `compression.tool_output_summary_tokens: 0` даёт весь текст; `observability.trace_rotations: 0` всё равно делает `.1`; `tools.state_cap_tokens: 0` — сжатие всегда.
- **Смешанная семантика:** `protected_tail.floor_turns` — это сообщения/группы, а не ходы; ещё и порог подсказки о памяти и окно для dedup/bootstrap.
- **Секреты в example** выведены пустыми: копировать example в config.yaml целиком нельзя — пустой ключ затрёт встроенный (это написано в шапке файла).

## Ф2 — 2026-11-13

- **Структура.** Ядро — пакет `weftctx/` (класс `WeftCore`, все модули памяти и сборки). Адаптер Hermes — `adapters/hermes/engine.py`: `CustomRouterContextEngine(WeftCore, ContextEngine)`; наследование выбрано потому, что Hermes требует подкласс своего `ContextEngine`, а тесты и Hermes обращаются к внутренним полям движка. Корень репозитория остаётся плагином Hermes: `__init__.py` с `register()` и словами `register_context_engine` / `ContextEngine` (по ним Hermes распознаёт папку движка — `plugins/context_engine/__init__.py:_is_context_engine_dir`).
- **Совместимость.** Имя папки и движка — `hermes-mneme` (так их знает `~/.hermes/config.yaml`); база, `config.yaml`, `trace.jsonl` — там же, в папке плагина. Старые пути модулей `<plugin>.store`, `<plugin>.engine` и т.д. — алиасы на новые модули (те же объекты, monkeypatch работает). Правка в исходных тестах — только путь импорта в `tests/integration/test_store.py` и путь `weftctx/` в `tests/conftest.py`; ожидания не менялись.
- **Отвязка от Hermes в ядре:** 5 точек подключения (`_host_session_id`, `_host_agent_session_id`, `_native_request_hook_name`, `_native_hooks_available`, `_host_llm_call`); `compress`/`should_compress`/`prepare_request_messages` — в адаптере. LLM-обогащение вызывало `agent.auxiliary_client` напрямую — теперь клиент передаёт адаптер.
- **Проверка «поведение не изменилось»:** офлайн-проигрыш VPN-сессии кодом Ф1 и Ф2 (реранкер выключен): system и хвост побайтно равны; в [RETRIEVED CONTEXT] тот же набор событий и та же длина, отличается только порядок. Порядок отличается и между двумя запусками одного кода — **сортировка кандидатов недетерминирована даже без реранкера** (равные оценки). Для Ф3 это блокер детерминизма префикса (§4.6): нужен стабильный tie-break по event_id.
- Загрузка проверена имитацией загрузчика Hermes (namespace `_hermes_user_context_engine`): движок распознаётся, тип/имя прежние, база в папке плагина, 7 инструментов. Живой Hermes не перезапускался.
- Харнесс: 23/32 (71,9%) — как после Ф1.

## Ф3 — 2026-11-13/14 (пила)

Реализация: `weftctx/sawtooth.py`, включается `assembly.mode: sawtooth` (по умолчанию `legacy`).

Отступления от ТЗ v2 и почему:
- **Нестабильный порядок поиска:** причина не только в равных оценках — в оценку входит «свежесть» от текущего времени, поэтому каждый вызов давал чуть другие оценки. Добавлен `router.reference_time` (на пересборке «сейчас» фиксируется на момент снапшота) и tie-break по event_id во всех сортировках кандидатов.
- **`assembly_state`:** строка на цикл; снапшот (P0/P1/якорь/бюджет) пишется один раз, а `progress_json` (отправленные ключи, время последнего вызова, калибровка) обновляется каждым вызовом. ТЗ просило неизменяемые строки — отдельная таблица прогресса не дала бы ничего, кроме лишнего JOIN.
- **Журнал отправленного не нужен** (как и предполагало ТЗ v2): хвост восстанавливается из буфера хоста от якоря; заголовки ходов и аварийные обрезки — в `message_overrides`.
- **Сверка с хостом:** ключ сообщения = `message_uid` хоста (если есть) + sha256 отправляемых байт. Изменение system или префикса запроса хоста — тоже `host_drift`.
- **Ключи `seed_floor_turns` / `seed_max_ratio` убраны** (не выпускались). Проверка на реальной сессии бота показала пинг-понг: в агентских сессиях 12 «ходов» пользователя = почти вся история, пересборка не сжимала. Порядок заполнения L теперь: system → текущий ход (обязательно) → память (до `retrieved_max_ratio`) → более старая история дословно на остаток L.
- **Огромное новое сообщение** (больше всего зазора H − L) обрезается так, чтобы промпт остался ниже H, — вместо пересборки; при пересборке обрезается в посеве. Обычный рост по-прежнему ведёт к пересборке.
- **Свежий поиск на каждом новом сообщении пользователя** (`layout.turn_header.recall_ratio`, доля H): найденное пишется в заголовок хода один раз, кеш не страдает. Без него между пересборками факты под новый вопрос появлялись только через инструменты агента — харнесс (без вызовов инструментов) показывал 41% против 72% у legacy.
- **Неверные отметки** (L ≥ H и т.п.) — ERROR в логе один раз за сессию и откат на legacy-сборку, а не исключение: падение `update_model` в Hermes опаснее. Отступление от «ошибки загрузки» ТЗ.
- **Обязательный контент не помещается** (system + текущий ход > hard max) — `PromptBudgetExceeded`, как в legacy (контракт §4.5).

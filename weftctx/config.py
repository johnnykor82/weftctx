import os
import copy
import logging
import math
import yaml
from typing import Any, Dict, Optional

# Default configuration
DEFAULT_CONFIG = {
    # Context window budget — EITHER absolute OR percentage, never both.
    # Absolute (priority): set active_window_tokens to a positive integer (e.g. 60000).
    #   If set, this value is used directly as the total context budget.
    # Percentage (fallback): set active_window_tokens to null/0 and use context_window_usage_percent.
    #   Budget = model_context_length * context_window_usage_percent.
    #   Keeps (100 - percent)% as headroom for tool results and agent replies.
    # ------------------------------------------------------------------
    # RU: Бюджет окна контекста — ЛИБО абсолютное число, ЛИБО процент, не оба.
    #   Абсолютный (приоритет): active_window_tokens = положительное число (напр. 60000) →
    #   используется напрямую как полный бюджет.
    #   Процентный (если absolute=0/null): бюджет = model_context_length * context_window_usage_percent.
    #   Оставшиеся (100-percent)% — запас под ответ модели и tool-результаты.
    "active_window_tokens": 0,               # 0 means "use percentage mode" / 0 = режим процента
    "context_window_usage_percent": 0.70,    # 70% of model context window / 70% от окна модели
    "protected_tail_turns": 64,              # Last N turns always included / последние N turn-ов всегда в промпте
    "tail_extension_enabled": True,          # Добирать хвост более старыми ходами до заполнения окна (шаг 4b сборки)
    "tail_extension_safety_margin_tokens": 256,  # Запас токенов, который extension не занимает (дрейф счётчика токенов)

    # Budget ratios (must sum to <= 1.0; remainder is headroom)
    # RU: Доли бюджета (сумма ≤ 1.0; остаток — запас).
    "state_budget_ratio": 0.05,              # 5% for execution state / 5% под execution state (goal, last_tool, open_loops)
    "retrieved_budget_ratio": 0.30,          # 30% for retrieved context / 30% под семантически-найденные чанки
    "protected_tail_ratio": 0.55,            # 55% for protected tail / 55% под последние N turn-ов
    "state_cap_tokens": 1000,                # Жёсткий лимит токенов execution state; сверх него state сжимается
    "retrieved_min_partial_tokens": 200,     # Меньше этого остатка бюджета retrieved не режем кандидата «по голове»
    # Headroom = 1.0 - 0.05 - 0.30 - 0.55 = 0.10 (запас под current_msg
    # и неточность tokenizer'а; spec, "Dynamic system prompt deduction").
    # RU: Headroom 10% — под current_user_message и tokenizer-погрешность.

    # Tokenizer
    # RU: Токенайзер для подсчёта длины сообщений.
    "token_counter": "tiktoken",
    "tokenizer_model": "cl100k_base",

    # Embedding
    # RU: Эмбеддинг-провайдер. Локальный Jina-совместимый сервер на 8000.
    "embedding_enabled": True,               # false — смысловой поиск выключен, ищем только по словам
    "embedding_provider": "jina_compatible",
    "embedding_model": "jina-embeddings-v5-text-small-retrieval-mlx",
    "embedding_endpoint": "http://127.0.0.1:8000",
    "embedding_api_key": "",
    "embedding_dim": 1024,
    "embedding_batch_size": 1,               # сколько текстов за один запрос к эмбеддинг-серверу
    # SPEC-WEFTCTX-13 (#11): read timeouts for embedding requests; the module
    # constants in index.py stay as the defaults.
    "embedding_query_timeout_seconds": 10,   # таймаут одиночного запроса (поиск, дрейф темы)
    "embedding_batch_timeout_seconds": 60,   # таймаут пакетного запроса (фоновая индексация)

    # Segmentation
    # RU: Сегментация сессии — детектит смену темы и режет сессию на сегменты.
    "segmentation_enabled": True,
    "segmentation_cold_start_min_events": 3,  # Пока в сегменте меньше стольких эмбеддингов, дрейф = 0
    "segmentation_large_warn_events": 300,    # Диагностика в лог, если сегмент вырос больше; долгий сегмент может быть нормой или признаком, что дрейф не срабатывает
    "drift_threshold": 0.33,                 # Порог дрейфа эмбеддинга для границы сегмента
    "drift_weights": [0.4, 0.3, 0.3],        # Веса сигналов: similarity / entity / explicit-switch
    # Centroid cache: how many segment centroids to keep in memory (LRU).
    # RU: Кеш центроидов: сколько центроидов сегментов держать в памяти (LRU).
    #   Один центроид ≈ 4 KB. 100 → 400 KB, 1000 → 4 MB. Поднимай если у тебя
    #   очень много активных сегментов и часто прыгаешь между ними.
    "centroid_cache_size": 100,
    # Sliding-window centroid: compute centroid over the last N embeddings of
    # the segment instead of all events. Lets the centroid drift as the topic
    # naturally evolves, while segment_id stays stable so semantic search
    # returns the WHOLE topic, not just recent slice.
    # 0 = use all segment events (no window).
    # RU: Скользящее окно центроида: считаем центроид по последним N эмбеддингам
    #   сегмента, а не по всем. Центроид плавно «скользит» вместе с темой,
    #   но segment_id не меняется — семантический поиск находит ВСЮ тему.
    #   Резкая смена темы всё равно ловится drift-порогом и режет сегмент.
    #   0 = по всем событиям сегмента (окна нет).
    "centroid_window": 200,
    # SPEC-WEFTCTX-16: не усреднять tool-события (tool_call/tool_output) в
    # центроиде дрейфа; окно centroid_window применяется после фильтра.
    # RU: Исключить tool-события из центроида дрейфа (default true).
    "centroid_exclude_tool_events": True,

    # Execution state
    # RU: Обогащение state через LLM. Когда включено — раз в N turn-ов и/или
    #   на сегмент-границе вызывается LLM, чтобы извлечь intent_label,
    #   topic_tags, decisions, open_loops, active_entities из последних N turn-ов.
    #   Если endpoint/model/api_key пустые — плагин использует параметры
    #   текущей LLM-модели Hermes (то что Hermes передал в update_model).
    "llm_enrichment_enabled": True,
    "delta_extraction_enabled": False,
    "enricher_endpoint": "http://127.0.0.1:4000/v1",  # пусто → берём от Hermes
    "enricher_model": "default",            # пусто → берём от Hermes
    "enricher_api_key": "",                 # пусто → берём от Hermes
    # SPEC-WEFTCTX-13 (#12): explicit fallback endpoint tried before the
    # conversation model, and a toggle for the conversation-model path.
    "enricher_allow_conversation_fallback": True,  # Path 2 (модель беседы) выключается здесь
    "enricher_fallback_endpoint": "",       # явный промежуточный endpoint; пусто → не используется
    "enricher_fallback_model": "",          # модель для fallback_endpoint; пусто → Path 1b пропускается
    "enricher_fallback_api_key": "",        # ключ для fallback_endpoint; пусто → без Authorization
    "enricher_every_n_turns": 5,            # вызывать каждые N turn-ов
    "enricher_every_n_tool_calls": 50,      # и каждые N вызовов инструментов (0 = не запускать)
    "enricher_on_segment_boundary": True,   # дополнительно при смене сегмента
    "enricher_max_history_turns": 10,       # сколько последних turn-ов отдавать LLM
    "enricher_timeout_seconds": 30,         # таймаут запроса; при отвале — fallback на старое значение
    # Cap on LLM completion tokens for the enrichment JSON response.
    # RU: Лимит токенов на ответ enricher-LLM. Слишком маленький → ответ
    #     обрезается, в логи летят "recovered partial JSON" сообщения; tier-3
    #     парсер восстанавливает intent_label / topic_tags, но decisions
    #     теряются. Подними если видишь частые recovery-логи.
    "enricher_max_tokens": 1500,
    # Initial estimate of the per-turn prompt overhead — bytes that the
    # plugin's content-only sum doesn't see (system prompt + tool schemas +
    # tool_call/tool_output JSON wrappers + reasoning). The pass-through
    # guard uses this so it doesn't tell Hermes "you can pass-through" when
    # the real prompt would be 30-40k tokens larger than `content_tokens`.
    # Recalibrated upwards on every update_from_response with the actually
    # observed delta; this default just protects the first compress() call.
    # RU: Стартовая оценка накладных расходов prompt-а (system prompt + tool
    #     schemas + JSON-обёртки). Pass-through guard прибавляет её к
    #     content_tokens, чтобы не пропускать буфер, который реально вылезет
    #     за бюджет. После первого ответа LLM значение перевычисляется по
    #     реальному prompt_tokens.
    "pass_through_overhead_initial": 16000,

    # Compression (for tool outputs)
    # RU: Сжатие выводов tool-call-ов: если больше threshold токенов — суммаризировать до summary_tokens.
    "tool_output_compress_threshold_tokens": 500,
    "tool_output_summary_tokens": 100,
    "reindex_on_model_change": False,        # Переиндексировать всё при смене модели эмбеддинга

    # Retrieval
    # router_top_k: max candidates returned by KNN before scoring/budget cut.
    #   0 (or missing) = unlimited — return everything semantically close,
    #   prompt_builder will trim by retrieved_budget anyway.
    #   Set to a positive integer to cap (e.g. 100, 200).
    # RU: router_top_k — макс. количество кандидатов после KNN до скоринга и бюджет-cut.
    #   0 / отсутствует = без ограничения (вернёт всё семантически близкое,
    #   prompt_builder всё равно обрежет по retrieved_budget).
    #   Положительное число = жёсткий cap (напр. 100, 200).
    "router_top_k": 0,
    # Cross-segment fallback threshold: if the per-segment KNN returns fewer
    # than this many candidates (cold start, drift-shredded sessions, post-
    # RESUME), the router does a second pass with segment_id="all" within
    # the current session and unions the results. Same threshold drives the
    # post-dedup fallback in engine.compress(): if dedup against
    # protected_tail leaves fewer than N candidates, we widen the search.
    # 0 disables the fallback entirely.
    # RU: Порог для cross-segment фолбэка. Если по текущему сегменту KNN
    #   нашёл меньше N кандидатов (или dedup-против protected_tail оставил
    #   меньше N), плагин делает второй проход по всей сессии. 0 = выкл.
    "router_min_candidates": 0,
    # RU: Фолбэки сборки в engine.compress(): широкий поиск по сессии после dedup
    #   и повторный поиск по «чистому» запросу. Пороги — доля retrieved-бюджета:
    #   пул тоньше thin_pool_ratio → широкий проход; всё ещё тоньше
    #   still_thin_ratio → поиск только по сообщению пользователя.
    "fallback_wide_segment_enabled": False,
    "fallback_clean_query_enabled": False,
    "fallback_thin_pool_ratio": 0.0,
    "fallback_still_thin_ratio": 0.0,
    # RU: Якорь запроса из последних сообщений пользователя. N — сколько
    #   последних user-сообщений входит в запрос (текущее сообщение целиком,
    #   предыдущие — обрезанные до 500 символов). 0 — прежнее поведение
    #   (запрос только из состояния и текущего сообщения).
    "query_anchor_user_messages": 3,
    # RU: Вес пользовательского якоря во ВЗВЕШЕННЫХ ЭМБЕДДИНГАХ запроса:
    #   v = w * unit(embed(якорь)) + (1 - w) * unit(embed(state)).
    #   Диапазон 0..1; 0 — прежнее поведение (один эмбеддинг склеенной строки).
    "query_user_weight": 0.7,
    # RU: Одноразовая проба прошлых сессий на старте новой сессии
    #   ([CROSS-SESSION CANDIDATES]); k — сколько сессий-кандидатов брать.
    "bootstrap_probe_enabled": True,
    "bootstrap_probe_k": 3,
    # Reranker (optional, off by default).
    #   When enabled, scored candidates are passed through reranker_endpoint
    #   for second-stage ranking. Endpoint must accept POST {query, documents:[...]}
    #   and return {scores: [...]} aligned with documents order.
    # RU: Реранкер (опционально). При enabled=true кандидаты после скоринга идут
    #   во второй этап ранжирования через reranker_endpoint. Поддерживаются Cohere/BGE
    #   ({results:[{index, relevance_score}]}) и Jina ({scores:[...]}) форматы.
    "reranker_enabled": True,
    "reranker_endpoint": "http://127.0.0.1:4000/v1/rerank",
    "reranker_model": "rerank",
    "reranker_api_key": "",
    "reranker_top_k": 0,                     # 0 = keep all after rerank / 0 = оставить все после rerank
    # RU: Имя параметра лимита в теле запроса к реранкеру: "" — не слать ничего
    #   (NVIDIA NIM отвергает top_k), "top_n" или "top_k". Шлётся только при
    #   reranker_top_k > 0, со значением reranker_top_k.
    "reranker_request_limit_param": "",
    "reranker_search_pool": 300,             # Сколько кандидатов context_search отдаёт реранкеру
    "reranker_doc_chars": 8000,              # Сколько первых символов документа уходит реранкеру
    "reranker_timeout_seconds": 45,          # Таймаут HTTP-запроса к реранкеру, с
    "reranker_turn_budget_seconds": 60,      # всего на реранкер за один запрос, с; 0 = без лимита
    "reranker_max_docs": 300,                # 0 = все кандидаты; N = только лучшие N идут на реранк
    # RU: Сколько всего символов документов (после резки doc_chars) можно
    #   отправить реранкеру одним запросом. Пул длиннее делится на части и
    #   уходит параллельно, не больше min(mcp.max_parallel,
    #   reranker_global_max_parallel) за раз; 0 — всегда один запрос.
    "reranker_max_request_chars": 8000,
    # RU: Сколько дополнительных запросов к реранкеру разрешено на обход отказов
    #   фильтра безопасности (§22). Часть, отвергнутая с 422 (отказ по входу, не
    #   5xx и не тайм-аут), делится пополам и отправляется снова, пока
    #   отклонённый кусок не сократится до одного документа: он остаётся без
    #   оценки и запоминается (общий файл отпечатков в папке базы). Пример из
    #   §22: 50 документов в части и один «плохой» — около 12 дополнительных
    #   запросов; при скоплениях плохих текстов несколько ходов подряд находят
    #   новые. 0 — не дробить, поведение §21: одна отвергнутая часть лишает
    #   сортировки пул.
    "reranker_rejection_retries": 32,
    # RU: Сколько HTTP-запросов к реранкеру одновременно по ВСЕЙ машине: все
    #   процессы WeftCtx (Hermes, Claude Code, Codex, CLI/MCP) держат слоты —
    #   файлы-блокировки в каталоге rerank-slots рядом с базой, — поэтому на
    #   реранкер в полёте не больше N запросов независимо от числа живых
    #   сессий. Операционная система снимает слот сама, если процесс-держатель
    #   завершился аварийно. Разные N у разных процессов: машино-широкий
    #   предел равен N самого «широкого» живого процесса. 0 — лимит выключен
    #   (прежний кап mcp.max_parallel в пределах процесса).
    "reranker_global_max_parallel": 100,
    # RU: Режим отправки частей реранкеру: "slot" (дефолт) — следующая часть
    #   стартует, как только освободился любой глобальный слот (машино-широкий
    #   кап — reranker_global_max_parallel); "batch" — части делятся на батчи
    #   по reranker_global_max_parallel, следующий батч — только после
    #   окончания всех частей текущего. При reranker_global_max_parallel: 0
    #   режим не действует (волна 0.8.2 с капом mcp.max_parallel).
    "reranker_dispatch_mode": "slot",
    "reranker_replaces_score": False,        # True = оценка реранкера целиком заменяет нашу (до 0.6.2)
    # Ranking of found memory (relevance gate, recency by rank, same-text dedup).
    "recall_dedup_same_text": True,
    "relevance_min_similarity": 0.6,         # 0 = без порога
    "relevance_min_pool": 0,
    "recency_mode": "rank",                  # clock | rank
    "recency_rank_plateau": 0.05,
    "recency_rank_mid": 0.25,
    "recency_rank_floor": 0.05,
    "recency_rank_shape": "power",           # exp | power
    "score_combine": "product",              # sum | product
    "score_recency_weight": -1.0,            # <0 = вес режима; иначе доля свежести
    "score_product_base": 0.7,

    # Dependency propagation (Stage 7).
    # Боним кандидатам, лежащим в графе выполнения близко к точке отсчёта
    # (последнему tool_output / assistant_message). Чем ближе по графу — тем
    # выше бонус: bonus = decay ** depth. depth=0 → 1.0, decay=0.6, depth=2 → 0.36.
    # max_depth = 0 отключает propagation.
    # RU: Распространение по графу зависимостей. Cобытия в причинно-следственной
    #   цепочке текущего сообщения получают бонус к dependency-score.
    "dependency_max_depth": 4,
    "dependency_decay": 0.6,

    # Observability
    # RU: Логирование трасс ретривала в trace.jsonl. Авто-ротация при превышении.
    "debug_mode": False,
    "trace_log_max_mb": 10,                  # Размер файла трассы до ротации (МБ)
    "trace_log_max_rotations": 3,            # Сколько ротированных файлов хранить
    # RU: Писать в trace.jsonl и agent.log, сколько токенов провайдер отдал из кеша
    #   на каждом вызове (запись kind="usage"). Выключение не влияет на сборку.
    "log_cache_metrics": True,
    # RU: Писать фактическую раскладку отправленного промпта по зонам
    #   (system/memory/tail/current) и хеши зон (поле final_composition).
    #   По хешам видно, какая часть промпта поменялась между вызовами.
    "log_final_composition": True,

    # Memory navigation hints (Stage 8: agent-side memory tools).
    # RU: Подсказки агенту о наличии БД и графа. См. plan sunny-forging-haven.
    "memory_access_hint_enabled": True,      # инжектить [MEMORY ACCESS] в system msg
    "goal_trail_size": 10,                   # сколько последних уникальных целей в [GOAL TRAIL]
    "checkpoint_after_n_memory_calls": 5,    # 0 = выкл; иначе подмешивать [CHECKPOINT]
    # MCP-сервер памяти (weftctx mcp). RU: сколько вызовов инструментов памяти
    #   одна сессия агента выполняет одновременно. У каждой сессии свой процесс
    #   сервера, поэтому это предел не на всю машину: у реранкера теперь свой
    #   машино-широкий предел — reranker_global_max_parallel. 1 — по одному,
    #   как раньше.
    "mcp_max_parallel": 10,
    # RU: Что умеет хост: "memory" — запись, поиск, инструменты памяти;
    #   "assembly" — ядро подменяет сообщения запроса собранным контекстом.
    #   Без "assembly" (режим «только память») select_context лишь записывает
    #   ход и возвращает None — хост отправляет свои сообщения как есть.
    "adapter_capabilities": ["memory", "assembly"],

    # Shared memory across agents (0.7). RU: см. группы agents, capture, brief.
    "agent_hermes_read": "shared",               # shared — читает всю базу; isolated — только своё
    "agent_claude_code_read": "shared",
    "agent_claude_code_session_brief": True,     # справка в начале сессии и после сжатия
    "agent_codex_read": "shared",
    "agent_codex_session_brief": True,
    "capture_max_tool_output_chars": 20000,      # длиннее — начало и конец, середина вырезается
    "capture_subagents": "summary",              # summary | full
    "capture_transcript_text": True,             # промежуточный текст ассистента из файла разговора
    "brief_max_chars": 6000,
    "brief_recent_sessions": 3,
    # Laptop mode (§20). RU: одна память на два компьютера: база на сервере,
    # ноутбук отправляет свою очередь по SSH. Пустой remote_ssh — этот
    # компьютер и есть сервер.
    "remote_ssh": "",                            # напр. user@my-server; пусто — память здесь
    "remote_command": "~/.local/bin/weftctx",    # программа weftctx на сервере
    # Имя машины в метках записей. На ноутбуке — имя ноутбука (пусто — короткое
    # имя хоста). На главном компьютере — имя его собственных записей в метках
    # (`claude_code@main`); задаётся без `remote.ssh`, чтобы это был не режим
    # ноутбука. Пусто на главном — метки без `@имя`, как раньше.
    "remote_machine": "main",
    "remote_ssh_options": [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "ServerAliveInterval=15",
        "-o", "ControlMaster=auto",
        "-o", "ControlPath=~/.ssh/weftctx-%r@%h:%p",
        "-o", "ControlPersist=10m",
    ],

    # Sawtooth assembly (0.6). RU: см. config.yaml.example, группа assembly.
    "assembly_mode": "sawtooth",                 # sawtooth (0.6 default) | legacy (v0.5 behaviour)
    "assembly_context_window_tokens": 0,         # 0 = окно, которое сообщил хост
    "assembly_high_watermark_tokens": 0,         # H; 0 = авто: окно × context_window_usage_percent
    "assembly_low_watermark_tokens": 0,          # L; 0 = авто: H × assembly_low_watermark_ratio
    "assembly_low_watermark_ratio": 0.4,
    "assembly_hard_max_tokens": 0,               # 0 = авто: окно × assembly_hard_max_ratio
    "assembly_hard_max_ratio": 0.85,
    "assembly_min_steps_between_rebuilds": 3,
    "assembly_cache_cold_after_seconds": 86400,  # 0 = кеш никогда не считается холодным
    "assembly_idle_min_savings_ratio": 0.1,      # доля H: пересборка по простою только если есть что сжать
    "assembly_resume_rebuild": "cold_cache_only",  # always | cold_cache_only | never
    "assembly_retrieved_min_ratio": 0.05,        # доля H, гарантированная найденной памяти
    "assembly_retrieved_max_ratio": 0.25,        # доля H, максимум найденной памяти
    "assembly_token_calibration": True,          # подстраивать оценку токенов по факту провайдера
    "layout_turn_header_enabled": True,
    "layout_turn_recall_ratio": 0.05,
    "layout_turn_recall_min_tokens": 4000,       # нижняя граница свежего поиска в токенах            # доля H на свежий поиск под каждое новое сообщение; 0 = выкл
    "layout_turn_recall_max_tokens": 20000,      # SPEC-WEFTCTX-10 REQ-10-04: абсолютный потолок свежего recall (включая заголовок/пометку/разделители); 0 = выкл
    "layout_memory_stats": "header",             # header | rebuild_snapshot | disabled
    "layout_goal_trail_with_timestamps": False,
    "layout_tail_state": False,                  # SPEC-WEFTCTX-05 B-7: tail-state layout (live state -> user-turn header, P1 state marked historical); default off = OLD layout (golden byte-identical); independent of C inline/shadow/prefetch

    # Context preparation modes (SPEC-WEFTCTX-05 C5, ADR-C-05; gate note 1).
    # RU: Режим prepare→try_attach (inline|shadow|prefetch|off) для текста.
    #   Все defaults безопасны: дефолт = прежнее legacy-поведение (no hidden
    #   activation). B-флаг layout.tail_state НЕЗАВИСИМ: C-off/inline rollback
    #   НЕ отменяет B. WEFTCTX-06 phase 01: voice-флаги (mode_voice/voice_enabled/
    #   mnemosyne_skip_voice), C3 heavy-ключи (heavy_speculative/cap) и C9b
    #   partial_rrf удалены; voice до chat_voice_mode (фаза 03) = legacy inline.
    "context_prepare_mode_text": "prefetch",       # режим prepare для explicit_text: inline (legacy) | shadow | prefetch | off; unknown → inline + warning (не crash)
    "context_prepare_attach_deadline_ms": 200,     # hard attach deadline, мс, допустимы только int [1,200] (incl lock/SQLite/render); невалидное (0/отриц./>200/NaN/bool) → 200 + warning
    # WEFTCTX-06 REQ-06-03: обрезка tool-кандидатов (tool_call/tool_output) ТОЛЬКО в блоке
    # [WEFTCTX RECALL]; user/assistant и tail/seed вне RECALL не обрезаются.
    "context_tool_output_max_chars": 500,          # 0 = не обрезать; N > 0 = первые N символов + строка с event id; невалидное (отриц./не-int/bool) → 0 + warning
    # Topic-aware rebuild (Ф4). Thresholds calibrated on real sessions, see weftctx/topic.py.
    "topic_aware_seed": True,
    "topic_window_messages": 3,
    "topic_similarity_threshold": 0.3,
    "topic_boundary_run": 3,
    "topic_min_new_topic_messages": 6,
    "topic_min_seed_ratio": 0.3,
    "topic_min_chars": 40,
    "topic_ignore_prefixes": ["Review the conversation above", "[IMPORTANT:", "[SYSTEM", "[Background"],
    "topic_history_enabled": True,
    "topic_early_rebuild": "never",              # never | threshold
    "topic_switch_min_tokens": 0,                # 0 = L
    "memory_tool_names": [
        "context_search", "fetch_event", "expand_context",
        "list_segments", "get_goal_history",
    ],

    # Prompt language for agent-facing texts (SPEC-WEFTCTX-11 §5.5).
    # RU: Язык текстов, которые плагин пишет агенту: правило поиска (policy),
    #     brief-справки, подсказки [MEMORY ACCESS]/[CHECKPOINT], MCP-инструкции
    #     и служебные пометки в промпте. "en" (default) — английские тексты;
    #     "ru" — прежние русские строки (v0.9.0). Влияет на поведение: меняет
    #     текст промпта. Вывод CLI (setup/doctor/install) и русские ключевые
    #     слова классификации не переводятся. Неизвестное значение → "en" +
    #     предупреждение в журнал.
    "prompt_language": "en",
}

# User-facing name of every registry key: config.yaml is written in groups
# (`segmentation: {drift_threshold: 0.35}`) and these dotted paths are the
# documented names. Code keeps using the flat registry keys internally.
# A flat key in config.yaml is still accepted (deprecated, warning) until v0.7.
KEY_PATHS: Dict[str, str] = {
    "active_window_tokens": "budget.absolute_tokens",
    "context_window_usage_percent": "budget.context_window_usage_percent",
    "pass_through_overhead_initial": "budget.pass_through_overhead_initial",
    "state_budget_ratio": "budget.state_ratio",
    "retrieved_budget_ratio": "budget.retrieved_ratio",
    "protected_tail_turns": "protected_tail.floor_turns",
    "protected_tail_ratio": "protected_tail.ratio",
    "tail_extension_enabled": "protected_tail.extend_to_fill",
    "tail_extension_safety_margin_tokens": "protected_tail.extension_safety_margin_tokens",
    "state_cap_tokens": "tools.state_cap_tokens",
    "retrieved_min_partial_tokens": "budget.retrieved_min_partial_tokens",
    "token_counter": "tokenizer.counter",
    "tokenizer_model": "tokenizer.model",
    "embedding_enabled": "retrieval.embedding.enabled",
    "embedding_provider": "retrieval.embedding.provider",
    "embedding_model": "retrieval.embedding.model",
    "embedding_endpoint": "retrieval.embedding.endpoint",
    "embedding_api_key": "retrieval.embedding.api_key",
    "embedding_dim": "retrieval.embedding.dim",
    "embedding_batch_size": "retrieval.embedding.batch_size",
    "embedding_query_timeout_seconds": "retrieval.embedding.query_timeout_seconds",
    "embedding_batch_timeout_seconds": "retrieval.embedding.batch_timeout_seconds",
    "reindex_on_model_change": "retrieval.embedding.reindex_on_model_change",
    "router_top_k": "retrieval.router_top_k",
    "router_min_candidates": "retrieval.min_candidates",
    "fallback_wide_segment_enabled": "retrieval.enable_wide_fallback",
    "fallback_clean_query_enabled": "retrieval.enable_clean_query_fallback",
    "fallback_thin_pool_ratio": "retrieval.thin_pool_ratio",
    "fallback_still_thin_ratio": "retrieval.still_thin_ratio",
    "query_anchor_user_messages": "retrieval.query_anchor_user_messages",
    "query_user_weight": "retrieval.query_user_weight",
    "bootstrap_probe_enabled": "retrieval.cross_session_bootstrap.enabled",
    "bootstrap_probe_k": "retrieval.cross_session_bootstrap.k",
    "reranker_enabled": "retrieval.reranker.enabled",
    "reranker_endpoint": "retrieval.reranker.endpoint",
    "reranker_model": "retrieval.reranker.model",
    "reranker_api_key": "retrieval.reranker.api_key",
    "reranker_top_k": "retrieval.reranker.top_k",
    "reranker_request_limit_param": "retrieval.reranker.request_limit_param",
    "reranker_search_pool": "retrieval.reranker.search_pool",
    "reranker_doc_chars": "retrieval.reranker.doc_chars",
    "reranker_timeout_seconds": "retrieval.reranker.timeout_seconds",
    "reranker_turn_budget_seconds": "retrieval.reranker.turn_budget_seconds",
    "reranker_max_docs": "retrieval.reranker.max_docs",
    "reranker_max_request_chars": "retrieval.reranker.max_request_chars",
    "reranker_rejection_retries": "retrieval.reranker.rejection_retries",
    "reranker_global_max_parallel": "retrieval.reranker.global_max_parallel",
    "reranker_dispatch_mode": "retrieval.reranker.dispatch_mode",
    "reranker_replaces_score": "retrieval.reranker.replaces_score",
    "recall_dedup_same_text": "retrieval.ranking.dedup_same_text",
    "relevance_min_similarity": "retrieval.ranking.min_similarity",
    "relevance_min_pool": "retrieval.ranking.min_pool",
    "recency_mode": "retrieval.ranking.recency",
    "recency_rank_plateau": "retrieval.ranking.recency_plateau",
    "recency_rank_mid": "retrieval.ranking.recency_mid",
    "recency_rank_floor": "retrieval.ranking.recency_floor",
    "recency_rank_shape": "retrieval.ranking.recency_shape",
    "score_combine": "retrieval.ranking.combine",
    "score_recency_weight": "retrieval.ranking.recency_weight",
    "score_product_base": "retrieval.ranking.product_base",
    "dependency_max_depth": "retrieval.dependency.max_depth",
    "dependency_decay": "retrieval.dependency.decay",
    "segmentation_enabled": "segmentation.enabled",
    "segmentation_cold_start_min_events": "segmentation.cold_start_min_events",
    "segmentation_large_warn_events": "segmentation.large_warn_events",
    "drift_threshold": "segmentation.drift_threshold",
    "drift_weights": "segmentation.weights",
    "centroid_cache_size": "segmentation.centroid_cache_size",
    "centroid_window": "segmentation.centroid_window",
    "centroid_exclude_tool_events": "segmentation.centroid_exclude_tool_events",
    "llm_enrichment_enabled": "enrichment.enabled",
    "delta_extraction_enabled": "enrichment.delta_extraction",
    "enricher_endpoint": "enrichment.endpoint",
    "enricher_model": "enrichment.model",
    "enricher_api_key": "enrichment.api_key",
    "enricher_allow_conversation_fallback": "enrichment.allow_conversation_fallback",
    "enricher_fallback_endpoint": "enrichment.fallback_endpoint",
    "enricher_fallback_model": "enrichment.fallback_model",
    "enricher_fallback_api_key": "enrichment.fallback_api_key",
    "enricher_every_n_turns": "enrichment.every_n_turns",
    "enricher_every_n_tool_calls": "enrichment.every_n_tool_calls",
    "enricher_on_segment_boundary": "enrichment.on_segment_boundary",
    "enricher_max_history_turns": "enrichment.max_history_turns",
    "enricher_timeout_seconds": "enrichment.timeout_seconds",
    "enricher_max_tokens": "enrichment.max_tokens",
    "tool_output_compress_threshold_tokens": "compression.tool_output_threshold_tokens",
    "tool_output_summary_tokens": "compression.tool_output_summary_tokens",
    "debug_mode": "observability.debug_mode",
    "trace_log_max_mb": "observability.trace_max_mb",
    "trace_log_max_rotations": "observability.trace_rotations",
    "log_cache_metrics": "observability.log_cache_metrics",
    "log_final_composition": "observability.log_final_composition",
    "memory_access_hint_enabled": "tools.memory_access_hint_enabled",
    "goal_trail_size": "tools.goal_trail_size",
    "checkpoint_after_n_memory_calls": "tools.checkpoint_after_n_memory_calls",
    "memory_tool_names": "tools.memory_tool_names",
    "mcp_max_parallel": "mcp.max_parallel",
    "adapter_capabilities": "adapter.capabilities",
    "agent_hermes_read": "agents.hermes.read",
    "agent_claude_code_read": "agents.claude_code.read",
    "agent_claude_code_session_brief": "agents.claude_code.session_brief",
    "agent_codex_read": "agents.codex.read",
    "agent_codex_session_brief": "agents.codex.session_brief",
    "capture_max_tool_output_chars": "capture.max_tool_output_chars",
    "capture_subagents": "capture.subagents",
    "capture_transcript_text": "capture.transcript_text",
    "brief_max_chars": "brief.max_chars",
    "brief_recent_sessions": "brief.recent_sessions",
    "remote_ssh": "remote.ssh",
    "remote_command": "remote.command",
    "remote_machine": "remote.machine",
    "remote_ssh_options": "remote.ssh_options",
    "assembly_mode": "assembly.mode",
    "assembly_context_window_tokens": "assembly.context_window_tokens",
    "assembly_high_watermark_tokens": "assembly.high_watermark_tokens",
    "assembly_low_watermark_tokens": "assembly.low_watermark_tokens",
    "assembly_low_watermark_ratio": "assembly.low_watermark_ratio",
    "assembly_hard_max_tokens": "assembly.hard_max_tokens",
    "assembly_hard_max_ratio": "assembly.hard_max_ratio",
    "assembly_min_steps_between_rebuilds": "assembly.min_steps_between_rebuilds",
    "assembly_cache_cold_after_seconds": "assembly.cache_cold_after_seconds",
    "assembly_idle_min_savings_ratio": "assembly.idle_min_savings_ratio",
    "assembly_resume_rebuild": "assembly.resume_rebuild",
    "assembly_retrieved_min_ratio": "assembly.retrieved_min_ratio",
    "assembly_retrieved_max_ratio": "assembly.retrieved_max_ratio",
    "assembly_token_calibration": "assembly.token_calibration",
    "layout_turn_header_enabled": "layout.turn_header.enabled",
    "layout_turn_recall_ratio": "layout.turn_header.recall_ratio",
    "layout_turn_recall_min_tokens": "layout.turn_header.recall_min_tokens",
    "layout_turn_recall_max_tokens": "layout.turn_header.recall_max_tokens",
    "layout_memory_stats": "layout.memory_stats",
    "layout_goal_trail_with_timestamps": "layout.goal_trail_with_timestamps",
    "layout_tail_state": "layout.tail_state",
    "context_prepare_mode_text": "context_prepare.mode_text",
    "context_prepare_attach_deadline_ms": "context_prepare.attach_deadline_ms",
    "context_tool_output_max_chars": "context_prepare.tool_output_max_chars",
    "topic_aware_seed": "topic.aware_seed",
    "topic_window_messages": "topic.window_messages",
    "topic_similarity_threshold": "topic.similarity_threshold",
    "topic_boundary_run": "topic.boundary_run",
    "topic_min_new_topic_messages": "topic.min_new_topic_messages",
    "topic_min_seed_ratio": "topic.min_seed_ratio",
    "topic_min_chars": "topic.min_chars",
    "topic_ignore_prefixes": "topic.ignore_prefixes",
    "topic_history_enabled": "topic.history_enabled",
    "topic_early_rebuild": "topic.early_rebuild",
    "topic_switch_min_tokens": "topic.switch_min_tokens",
    "prompt_language": "prompts.language",
}
# Internal keys: real registry keys, but deliberately absent from
# config.yaml.example (not user-facing tuning).
INTERNAL_KEYS = frozenset({"context_prepare_attach_deadline_ms", "layout_tail_state"})

# Keys restricted to a fixed set of values (anything else: warning + ignored).
CHOICES: Dict[str, tuple] = {
    "reranker_request_limit_param": ("", "top_n", "top_k"),
    "reranker_dispatch_mode": ("slot", "batch"),
    "assembly_mode": ("legacy", "sawtooth"),
    "assembly_resume_rebuild": ("always", "cold_cache_only", "never"),
    "layout_memory_stats": ("header", "rebuild_snapshot", "disabled"),
    "topic_early_rebuild": ("never", "threshold"),
    "agent_hermes_read": ("shared", "isolated"),
    "agent_claude_code_read": ("shared", "isolated"),
    "agent_codex_read": ("shared", "isolated"),
    "capture_subagents": ("summary", "full"),
    # SPEC-WEFTCTX-05 C5: режим prepare. Unknown → warning, НЕ crash (gate note 1).
    # mode_text: unknown → default inline (legacy).
    "context_prepare_mode_text": ("inline", "shadow", "prefetch", "off"),
    # SPEC-WEFTCTX-11 §5.5: язык agent-facing текстов. Unknown → "en" + warning.
    "prompt_language": ("en", "ru"),
}
PATH_KEYS: Dict[str, str] = {path: key for key, path in KEY_PATHS.items()}
# Flat names accepted in config.yaml for backward compatibility (removal: v0.7).
LEGACY_KEY_MAP: Dict[str, str] = dict(KEY_PATHS)


def cfg_value(config: Any, key: str) -> Any:
    """Registry key from a PluginConfig, a plain dict or an attribute object.

    DEFAULT_CONFIG stays the only source of defaults (#13): a config that does
    not carry the key (None, partial dict) falls back to DEFAULT_CONFIG[key].
    """
    default = DEFAULT_CONFIG[key]
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def agent_settings(config: Any, agent: str) -> Dict[str, Any]:
    """Per-agent switches (group `agents`) with defaults for agents the registry lacks.

    Hermes assembles its own context, so the hook brief never applies to it;
    an unknown agent reads the shared base and gets the brief.
    """
    read_key = f"agent_{agent}_read"
    brief_key = f"agent_{agent}_session_brief"
    return {
        "read": cfg_value(config, read_key) if read_key in DEFAULT_CONFIG else "shared",
        "session_brief": (cfg_value(config, brief_key) if brief_key in DEFAULT_CONFIG
                          else agent != "hermes"),
    }


# Data/config home: where config.yaml, db/ and trace.jsonl live. The default is
# ~/.weftctx, outside the plugin tree, so identical plugin copies in two Hermes
# profiles fold into one and share a single memory (SPEC-WEFTCTX-12). A legacy
# install that keeps its data in the plugin directory keeps using it, regardless
# of whether ~/.weftctx exists (it is often already created by CLI/hook paths).
# Other hosts set WEFTCTX_HOME.
def resolve_data_home(plugin_dir: Optional[str] = None,
                      default_home: Optional[str] = None,
                      environ: Optional[Dict[str, str]] = None) -> str:
    """Pick the data home (SPEC-WEFTCTX-12 REQ-12-01).

    1. ``WEFTCTX_HOME`` set (non-empty) wins;
    2. else a legacy plugin directory that holds data (``config.yaml``, ``db/``
       or ``trace.jsonl``) keeps being used — regardless of ``~/.weftctx``;
    3. else ``~/.weftctx``.
    """
    env = os.environ if environ is None else environ
    home = env.get("WEFTCTX_HOME")
    if home:
        return home
    if plugin_dir is None:
        plugin_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if default_home is None:
        default_home = os.path.expanduser("~/.weftctx")
    legacy = any(os.path.exists(os.path.join(plugin_dir, name))
                 for name in ("config.yaml", "db", "trace.jsonl"))
    if legacy:
        return plugin_dir
    return default_home


PLUGIN_DIR = resolve_data_home()
_log = logging.getLogger(__name__)


def flatten_yaml(values: Dict[str, Any]) -> Dict[str, Any]:
    """Turn grouped config.yaml into flat registry keys.

    Accepts grouped paths (documented), flat legacy names (warning) and
    unknown keys (warning, value kept so experimental keys still reach code).
    """
    flat: Dict[str, Any] = {}

    def walk(node: Dict[str, Any], prefix: str) -> None:
        for name, value in node.items():
            path = f"{prefix}.{name}" if prefix else str(name)
            if path in PATH_KEYS:
                flat[PATH_KEYS[path]] = value
            elif isinstance(value, dict) and any(p.startswith(path + ".") for p in PATH_KEYS):
                walk(value, path)
            elif not prefix and path in LEGACY_KEY_MAP:
                _log.warning("config.yaml: '%s' is deprecated, use '%s' (supported until v0.7)",
                             path, LEGACY_KEY_MAP[path])
                flat[path] = value
            else:
                _log.warning("config.yaml: unknown key '%s' (kept, but nothing documents it)", path)
                flat[path] = value

    walk(values, "")
    return flat

class PluginConfig:
    """Configuration manager for the context engine plugin."""

    def __init__(self, config_dict: Optional[Dict] = None):
        self._config = copy.deepcopy(DEFAULT_CONFIG)
        self._load_from_yaml()
        self._load_from_env()
        if config_dict:
            self._apply(config_dict, "explicit")

    def _apply(self, values, source):
        if not isinstance(values, dict):
            logging.getLogger(__name__).warning("Ignoring non-mapping %s configuration", source)
            return
        for key, value in values.items():
            if key not in DEFAULT_CONFIG:
                self._config[key] = value
                continue
            try:
                default = DEFAULT_CONFIG[key]
                if key == "active_window_tokens" and value is None:
                    value = 0
                elif isinstance(default, bool):
                    if isinstance(value, str):
                        normalized = value.lower().strip()
                        if normalized not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                            raise ValueError("invalid boolean")
                        value = normalized in ("1", "true", "yes", "on")
                    elif not isinstance(value, bool):
                        raise ValueError("expected boolean")
                elif isinstance(default, int):
                    if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
                        raise ValueError("expected integer")
                    value = int(value)
                    if value < 0 or key == "embedding_dim" and value == 0:
                        raise ValueError("out of bounds")
                elif isinstance(default, float):
                    if key == "query_user_weight" and isinstance(value, bool):
                        raise ValueError("expected number")
                    value = float(value)
                    # score_recency_weight uses <0 as the documented "mode weight" sentinel.
                    if not math.isfinite(value) or (value < 0 and key != "score_recency_weight"):
                        raise ValueError("out of bounds")
                    # query_user_weight — доля пользовательского якоря: строго [0, 1].
                    if key == "query_user_weight" and value > 1:
                        raise ValueError("out of bounds")
                    if key.endswith("ratio") or key in ("context_window_usage_percent", "dependency_decay"):
                        if value > 1:
                            raise ValueError("out of bounds")
                    if key in ("drift_threshold", "topic_similarity_threshold") and value > 1:
                        raise ValueError("out of bounds")
                elif isinstance(default, list):
                    if isinstance(value, str):
                        value = [item.strip() for item in value.split(",") if item.strip()]
                    if not isinstance(value, list):
                        raise ValueError("expected list")
                    if default and isinstance(default[0], str):
                        if not all(isinstance(item, str) for item in value):
                            raise ValueError("expected strings")
                    else:
                        value = [float(item) for item in value]
                        if len(value) != len(default) or any(not math.isfinite(item) or item < 0 for item in value) or sum(value) <= 0:
                            raise ValueError("invalid weights")
                elif not isinstance(value, str):
                    raise ValueError("expected string")
                if key == "adapter_capabilities" and (not set(value) <= {"memory", "assembly"}
                                                      or "memory" not in value):
                    raise ValueError("invalid capabilities")
                if key in CHOICES and value not in CHOICES[key]:
                    raise ValueError("invalid choice")
                # SPEC-WEFTCTX-05 C5 hard bounds (gate note 3): невалидное →
                # warning + default (deadline → 200), NO hidden expansion
                # (>200 мс не принимается).
                # NaN/bool/нестроковые-int отсекает тип-проверка int выше.
                if key == "context_prepare_attach_deadline_ms" and not 1 <= value <= 200:
                    raise ValueError("out of bounds")
                self._config[key] = value
            except (ValueError, TypeError, OverflowError):
                # Never echo a value: configuration can contain API keys.
                logging.getLogger(__name__).warning("Ignoring invalid %s configuration for %s", source, key)

    def _load_from_env(self):
        """Environment overrides YAML; explicit constructor values override both."""
        # WEFTCTX_<KEY> is the 0.6 name; HERMES_CTX_<KEY> still works (WEFTCTX_ wins).
        values = {}
        for key in DEFAULT_CONFIG:
            for prefix in ("HERMES_CTX_", "WEFTCTX_"):
                name = prefix + key.upper()
                if name in os.environ:
                    values[key] = os.environ[name]
        self._apply(values, "environment")

    def _load_from_yaml(self):
        yaml_path = os.path.join(PLUGIN_DIR, "config.yaml")
        if os.path.exists(yaml_path):
            try:
                with open(yaml_path, "r") as f:
                    loaded = yaml.safe_load(f) or {}
                if not isinstance(loaded, dict):
                    _log.warning("Ignoring non-mapping YAML configuration")
                    return
                self._apply(flatten_yaml(loaded), "YAML")
            except Exception:
                logging.getLogger(__name__).warning("Failed to load YAML configuration")

    def get(self, key: str, default: Any = None) -> Any:
        """Value from the registry-backed config.

        Registry keys always resolve (DEFAULT_CONFIG is the single source of
        defaults, #13); `default` only applies to keys outside the registry.
        """
        return self._config.get(key, default)

    def __getattr__(self, name: str) -> Any:
        if name in self._config:
            return self._config[name]
        raise AttributeError(f"'PluginConfig' object has no attribute '{name}'")

    @property
    def as_dict(self) -> Dict:
        return self._config.copy()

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

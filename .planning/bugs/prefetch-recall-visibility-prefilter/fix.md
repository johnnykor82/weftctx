# Bug Fix Record — prefetch-recall-visibility-prefilter

Date: 2026-12-28 (fix1), ревизия 2026-12-29 (fix2)
Assessment: .planning/bugs/prefetch-recall-visibility-prefilter/assessment.md

## Статус commits

- fix1 `bef83290f98546efef27720287021ddee551518a` — НЕ принят: независимое ревью
  Dot (Субагент №46, 28.12.2026) вынесло вердикт CHANGES_REQUIRED (блокеры 1–3,
  разбор в assessment.md «Ревизия 2026-12-29»). Первый слой fix1 (prefilter
  видимости до fill) признан полезным; второй слой (dobor на N+1 из
  `refill_pool`) — нарушает границу подтверждённого набора.
- fix2 (этот коммит, поверх `bef83290…`) — переделка по вердикту Dot: весь
  отбор/фильтрация/заполнение бюджета выполняются ОДИН раз на publish
  (после COMMITTED хода N, до `prepare`/CAS) из сохранённого ранжированного
  пула; в пакет и на N+1 идёт только подтверждённый финальный набор; никакого
  добора после CAS.

## Changes applied (fix2)

- What changed:
  1. `weftctx/sawtooth.py`
     - `_recall_budget_reserve` (:1130): бюджет + REQ-10-05.3 framing reserve
       (ранее инлайн-код внутри `_recall_operation`) — общий для inline и
       publish.
     - `_select_fill` (:1151): ЕДИНЫЙ shared pure-helper отбора/fill/guard —
       visibility filter (present keys + `id=<eid>]`-маркеры + ledger +
       same-text 79/80) → tool-cap (`_truncate_tool_content`) → ОДИН fill с
       начала ранжированного списка (`_fill_chunks`, sort `(-score, event_id)`,
       min_partial) → M guard (REQ-10-05.6). Параметр `exclude_ids` (только
       publish): DB64-исключённые id вычитаются из ВСЕГО пула ДО fill.
     - `_recall_operation` (:1207): inline-путь переведён на `_recall_budget_reserve`
       + `_select_fill`; возвращает 3-кортеж `(text, lines, events)`; поведение
       inline не изменилось (те же фильтры/cap/fill/guard в том же порядке).
     - `_recall_candidate_pool` (:1247): capture-половина prefetch-сборки —
       retrieval + ранжирование ТОЛЬКО (без prompt-фильтров и без fill):
       bounded-пул `_PREFETCH_POOL_MAX_CANDIDATES = 200` /
       `_PREFETCH_POOL_MAX_CHARS = 800_000` (:104-105), сортировка ранжированная
       — первым отсекается хвост. Пул живёт только capture → publish.
     - `_publish_visibility_view` (:1279): view на publish — `_ensure_loaded()`
       (cold restore) + frozen P1 + реально показанные overrides, ВКЛЮЧАЯ
       override самого хода N (publish идёт после render хода N — гонки capture
       нет). Заменил `_capture_visibility_view` (удалён).
     - `_recall_finalize` (:1302): ЕДИНЫЙ финальный отбор на publish — view +
       `exclude_ids` (DB64) + ledger/same-text/маркеры ко всему пулу + один fill
       с начала через `_select_fill`. Возвращает `(lines, events)` — финальный
       подтверждённый набор.
     - `_render_attached_recall` (:1586): добор УДАЛЁН; render только
       фильтрует/сокращает подтверждённые строки (live_refs/права, `id=`-маркеры
       N+1 prompt, ledger, same-text, M guard) и фиксирует фактический показ в
       `_last_attached_displayed` (:1646).
     - `_refill_attached_lines` — УДАЛЁН целиком.
     - Trace `_prefetch_consult` (:1526): поле `displayed_refs` рядом с
       `candidate_refs` (фактический показ; существующие ключи не тронуты).
  2. `weftctx/core.py`
     - `_SpeculativeBuild` (:107): поля `(ordinal, query, generation, pool)` —
       events/lines убраны (сборка больше не делает fill на capture).
     - `_run_recall_build` (:1353): возвращает только bounded-пул (или None при
       невалидных watermark); аннотация теперь соответствует возврату (замечание
       Dot Q5 закрыто).
     - `_publish_prepared` (:1377): сигнатура `(gate, tc, query_text, pool,
       generation)`; DB64 `recent_ids` (окно `get_recent_events(limit=
       protected_tail_turns)` не менялось) передаются в
       `sawtooth._recall_finalize(pool, exclude_ids=recent_ids)` (:1421) —
       исключение действует на весь пул ДО fill; отдельный ledger-повторный
       фильтр удалён (его заменяет `_cycle_filter_candidates` внутри
       `_select_fill` с тем же ledger-чтением); в `prepare` идёт только
       финальный набор. Ошибка finalize — fail closed (publish не выполняется).
     - `_run_speculative_build` / `_run_prepare_job` / `_record_turn_outcome`:
       пронос только пула.
  3. `weftctx/prepare_attach.py`
     - `PreparedPacket.refill_pool` — УДАЛЕНО (поле и упоминания).
     - `prepare(...)` (:536): восстановлена исходная совместимая сигнатура
       `(source, events, hint, limit=None, recall_lines=(), now=None)` —
       `refill_pool` (стоявший ДО `now` — ошибка позиционной совместимости,
       Dot Q5) удалён.
  4. Тесты: `tests/unit/test_prefetch_visibility_prefilter.py` — переписан
     под fix2 (21 тест; тесты, закреплявшие `refill_pool`/dobor, удалены);
     `test_dedup_context_cycle.py`, `test_recall_max_tokens.py`,
     `test_weftctx08_phase01.py` — хелперы `_build` (теперь пул) + новый
     `_finalize` (publish-отбор) и `_publish` (пул); `test_c10_producer.py` —
     spy-сигнатура `prepare` без `refill_pool`.

- Why: вердикт Dot CHANGES_REQUIRED по fix1 — (1) DB64 не действовал на резерв
  (исключённый ID мог вернуться при doборе на N+1); (2) dobor показывал ID вне
  подтверждённого набора (`packet.refs`/`attached_refs`/materialize/trace) —
  нарушение границы C7/B4; (3) потеря всех первичных refs делала валидный
  следующий недостижимым (`heavy_done=False` → tail-only до render). Плюс
  наблюдения: гонка capture-view/override N + cold restore (Q1), добор
  дописывал строки в конец вместо общего fill с начала (Q3), неограниченный пул
  и `fetchall()` на N+1 (Q4), аннотация/позиционная совместимость (Q5).
  Теперь capture = только retrieval+ранжирование (bounded пул), весь отбор и
  fill — один раз на publish до CAS, N+1 = только фильтр подтверждённого.

- Files changed: `weftctx/sawtooth.py`, `weftctx/core.py`,
  `weftctx/prepare_attach.py`, `tests/unit/test_prefetch_visibility_prefilter.py`
  (переписан), `tests/unit/test_dedup_context_cycle.py`,
  `tests/unit/test_recall_max_tokens.py`, `tests/unit/test_weftctx08_phase01.py`,
  `tests/unit/test_c10_producer.py`.

## Ключи видимости: что доступно и что выбрано (fix2)

- Capture: только retrieval + ранжирование; prompt-зависимые фильтры и fill на
  capture НЕ выполняются — кандидаты не отбрасываются безвозвратно.
- Publish (единственный отбор): `_publish_visibility_view` = `_ensure_loaded`
  (cold restore) + P1 + реально показанные overrides (включая override самого
  N — он записан до COMMITTED publish); DB64 `recent_ids` (окно не менялось);
  ledger (свежее чтение); same-text; `id=`-маркеры. Затем ОДИН fill с начала.
- N+1 render: только фильтр/сокращение подтверждённых строк (права/live_refs,
  `id=`-маркеры N+1 prompt, ledger, same-text, M guard). Новые ID не добавляются
  — показанное ⊆ подтверждённое ⊆ refs пакета.

## Requirement reference

- Defect violates: SPEC-WEFTCTX-08 r2 REQ-08-01.1, REQ-08-01.5, REQ-08-02.4,
  AC-08-01. Spec edits: none (bugfix против существующего требования).

## Deviations from assessment

- Предел пула (решение исполнителя, зафиксировано в EVIDENCE): 200 кандидатов /
  800 000 символов суммарного контента, ранжированный хвост отсекается первым.
  M=20000 токенов ≈ ~80k символов — пул ~10× бюджета покрывает любой добор после
  исключений и ограничивает память на огромных user/assistant-событиях.
- `_ensure_loaded` внутри `_publish_visibility_view`: при cycle=None в store нет
  ни cycle, ни overrides — в producción wiping не срабатывает на живом
  состоянии (early return при совпавшем session); cold restore восстанавливает
  P1/overrides из store.
- Tool-cap применяется в `_select_fill` (после фильтров, как в inline) к
  нерезаному контенту пула: порядок «фильтры (uncapped) → cap → fill» одинаков
  у inline и publish; пул хранит uncapped-контент под общим chars-лимитом.

## Notes

- Не тронуты: M=20000 default, `context_tool_output_max_chars: 500`,
  protected_tail/DB64=64 (семантика окна и тело `get_recent_events`),
  ledger-механизм, `_with_tail_dropped`, формат `[WEFTCTX RECALL]` /
  PREFETCH_STALENESS_NOTE, конфиг-ключи/defaults, SPEC/PLAN/APPROVAL.
- Ограничение (осознанное, как и в fix1): publish-view — подмножество полного
  inline prompt хода N+1 (host tail/request_prefix N+1 ещё не собраны);
  легальные изменения видимости/прав на N+1 покрываются фильтром render
  (только удаление) — расхождение с inline допустимо SPEC (n+1-лаг, staleness
  note), новые ID при этом не появляются.
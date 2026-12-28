# Bug Test Report — prefetch-recall-visibility-prefilter

Date: 2026-12-28 (fix1), ревизия 2026-12-29 (fix2)
Fix record: .planning/bugs/prefetch-recall-visibility-prefilter/fix.md

## Ревизия fix2 (2026-12-29)

Прежние тесты fix1, закреплявшие `refill_pool`/dobor на N+1, УДАЛЕНЫ и заменены
(вердикт Dot CHANGES_REQUIRED по `bef83290…`: dobor после CAS — вне scope
подтверждённого набора). Новый файл `tests/unit/test_prefetch_visibility_prefilter.py`
— 21 тест; минимальный список Dot («повторная приёмка») закрыт полностью.

## Покрытие обязательного минимума задачи (fix2)

- Реальный путь с фиксированным порядком (capture N → запись override N →
  publish COMMITTED → claim/CAS → N+1 header): `test_real_path_capture_override_publish_cas_render`
  (producer-harness, без fixture-инъекций: override хода N проверен ДО publish;
  кандидат, текст которого входит в сообщение хода N, не попадает в пакет —
  publish-view видел собственный override N; каждый показанный id ⊆
  confirmed refs; trace `displayed_refs ==` фактический показ и
  `candidate_refs >= displayed_refs`; ledger фиксирует реально показанные
  строки; ровно один durable commit).
- DB64 (блокеры 1 и 3): `test_db64_excluded_top_does_not_return_next_takes_budget`
  (исключённый верхний A не возвращается, B заполняет бюджет);
  `test_db64_drops_all_primary_valid_successor_still_published` (DB64 отсеял
  всех первичных, но есть валидный B — B показан, `heavy_done` по финальным
  events, «A или B, не оба» проверено без исключения);
  `test_db64_excluded_id_never_returns_inactive_ledger_no_marker` (исключённый
  ID не возвращается при неактивном ledger и без маркера в N+1 prompt).
- Порядок/обрезка как inline (Q3): `test_after_top_excluded_next_fills_whole_from_head`
  (A частично влезал, B после исключения A влезает ЦЕЛИКОМ с начала; байт-
  идентично эталонному inline-fill того же пула; без append-хвоста).
- Права: `test_render_shows_only_confirmed_and_resolved_ids` (кандидат, не
  разрешающийся на confirm, не показан; все показанные id ⊆ подтверждённых;
  изменение видимости/прав на N+1 только УДАЛЯЕТ id, не добавляет).
- Inline == prefetch на одинаковом входе: `test_inline_and_publish_selection_same_composition`
  (publish-отбор == inline-блок байт-в-байт при том же пуле/view/marks;
  staleness note — единственное различие, принадлежит N+1 render); различие
  только при реально новом N+1/отзыве — `test_render_shows_only_confirmed_and_resolved_ids`.
- M=20000 и M=0 на полном пути (итоговый блок с заголовком/note):
  `test_publish_selection_and_render_respect_cap_20000` (tokenizer(text) ≤ 20000
  включая note+header), `test_publish_selection_cap_zero`; существующие
  `test_rt09`/`test_rt11`/`test_rt12`/`test_cap_includes_prefetch_staleness_note`
  (test_recall_max_tokens) — проходят через новый `_finalize`-путь.
- Tool-cap 500: `test_tool_cap_applied_in_publish_selection` (+ существующий
  `test_prefetch_block_tool_cap_applied_at_build` phase01 и
  test_recall_tool_truncation).
- Same-text 79/80: `test_same_text_boundary_79_80_in_publish_view`.
- Ledger active/inactive: `test_publish_selection_suppresses_active_ledger_ids`,
  `test_publish_view_filters_without_cycle_ledger` (цикл без ledger-строк),
  `test_db64_excluded_id_never_returns_inactive_ledger_no_marker`.
- \>8 коротких строк: `test_no_eight_ref_limit_in_publish_selection`,
  `test_regression_cycle92_visible_candidates_never_spend_budget` (регрессия
  цикла 92/102→103 через publish-отбор).
- Empty-after-dedup — норма: `test_all_visible_empty_selection_is_normal`
  (+ существующий D-T09).
- Speculative и post-commit publish: `test_speculative_and_fallback_publish_final_set`
  (оба варианта; пакет без `refill_pool`), `test_producer_fallback_publishes_final_set`
  (producer fallback e2e), `test_real_path_...` (speculative e2e).
- Cold restore `_ensure_loaded`: `test_publish_view_cold_restore_ensure_loaded`
  (пересозданный engine: P1/overrides восстановлены из store до фильтрации пула).
- «No second retrieval/rerank/gather» со spy на РЕАЛЬНОМ пути:
  `test_no_second_retrieval_after_capture` (spy устанавливается ПОСЛЕ
  `_stub_gather` и ОБЁРТЫВАЕТ стаб — не затирается; capture = 1 gather,
  publish + render = 0 дополнительных).
- Пул bounded: `test_pool_is_bounded` (250 кандидатов → ровно
  `_PREFETCH_POOL_MAX_CANDIDATES=200`, ранжированная голова; 3×300k-символов →
  остановка по `_PREFETCH_POOL_MAX_CHARS=800_000`).
- Регрессия 102→103 (форма цикла 92): `test_regression_cycle92_visible_candidates_never_spend_budget`.

## Commands and results (fix2)

| Command | Exit code | Result |
| --- | --- | --- |
| `... -m pytest tests/unit/test_prefetch_visibility_prefilter.py -q` | 0 | 21 passed |
| targeted (16 файлов, как в fix1) | 0 | 250 passed — `artifacts/targeted.log` |
| `env -u PYTHONPATH .venv-build/bin/python -m pytest tests/unit -q` (baseline до правок: **2034 passed**, `artifacts/baseline_full.log`) | 0 | **2041 passed** = 2034 − 14 (старый файл) + 21 (новый) — `artifacts/full.log` |

Логи: `/Users/jkserv/AgentWorkspace/artifacts/orchestrator/2026-12-29-weftctx-prefetch-visibility-fix2/artifacts/`
(baseline_full.log, targeted.log, full.log).

Изменённые существующие тест-файлы — только адаптация к новому интерфейсу
(`_build` → пул, `_finalize` → publish-отбор, `_publish` → пул; spy-сигнатура
`prepare` без `refill_pool`); семантика проверок сохранена (dt01/dt06/dt07/
dt08/dt09/dt15, rt07/rt09/rt11/rt12/cap-note, phase01 (a)).

## Verdict

- Verdict: verified
- Rationale: все блокеры Dot (1–3) закрыты и покрыты тестами; минимальный
  список повторной приёмки Dot выполнен полностью (реальный путь с фиксированным
  порядком, DB64-частный/полный, частичный B → целый B, права, порядок/длины
  как у эталонного fill, cap блока с пометкой, отсутствие второго gather,
  bounded пул, пустой результат при отсутствии допустимых кандидатов). Полный
  набор зелёный: 2041 passed, 0 failed. Живой прогон цикла 92 на live-плагине
  вне scope задачи (плагин не трогался).

## Follow-up

- При следующем живом прогоне prefetch сверить фактические строки
  `[WEFTCTX RECALL]` на N+1 (ожидание: пакет не схлопывается, бюджет не
  расходуется на P1/override-дубли, показанное ⊆ подтверждённого) — вне рамок
  этой задачи.
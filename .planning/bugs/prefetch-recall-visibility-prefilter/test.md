# Bug Test Report — prefetch-recall-visibility-prefilter

Date: 2026-12-28
Fix record: .planning/bugs/prefetch-recall-visibility-prefilter/fix.md

## Reproduction re-run

- Original reproduction (проверка №45, цикл 92): prefetch при двух больших `user_message`-кандидатах, уже видимых в P1, + одном, показанном в прошлом override → пакет схлопывался (6 refs → 3 строки; 4 → 2), хотя inline по тому же входу показывал новые кандидаты.
- Result after fix: регрессия `test_regression_visible_candidates_prefiltered_before_fill` воспроизводит форму цикла 92 (P1 с двумя big-кандидатами + override с третьим + 12 новых коротких): build исключает visible ДО budget fill, пакет содержит только новые строки (>8, лимита 8 нет), пул добора их также исключает. Equivalence-тест `test_inline_and_prefetch_same_composition`: при одинаковых pool/P1/view/marks inline-блок и prefetch-блок байт-идентичны. Реальный живой прогон цикла 92 в рамках задачи не выполнялся (live-плагин не трогался — запрет задачи); проверка — на синтетических фикстурах, воспроизводящих зафиксированные №45 факты.

## Commands and results

| Command | Exit code | Result |
| --- | --- | --- |
| `env -u PYTHONPATH .venv-build/bin/python -m pytest tests/unit/test_prefetch_visibility_prefilter.py -q` (baseline до правок: n/a — файл новый) | 0 | 14 passed |
| `... -m pytest tests/unit/test_prefetch_visibility_prefilter.py tests/unit/test_dedup_context_cycle.py tests/unit/test_weftctx08_phase01.py tests/unit/test_weftctx08_phase02.py tests/unit/test_weftctx08_phase03.py tests/unit/test_speculative_prepare.py tests/unit/test_c10_producer.py tests/unit/test_c7_apply.py tests/unit/test_c8_config_mode_rollback.py tests/unit/test_c9_fallback_ladder.py tests/unit/test_prefetch_minimal_contract.py tests/unit/test_recall_max_tokens.py tests/unit/test_recall_tool_truncation.py tests/unit/test_recall_ranking.py tests/unit/test_f3_sawtooth.py tests/unit/test_c6a_reuse_rebuild.py -q` | 0 | 243 passed (log: artifacts/targeted.log) |
| `... -m pytest tests/unit -q` (baseline до правок: **2020 passed**, log: artifacts/baseline_full.log) | 0 | **2034 passed** = 2020 + 14 новых (log: artifacts/full.log) |

Все логи: `/Users/jkserv/AgentWorkspace/artifacts/orchestrator/2026-12-28-weftctx-prefetch-visibility-fix1/artifacts/` (baseline_full.log, targeted.log, full.log).

## Покрытие обязательного минимума задачи

- Регрессия 102→103 (prefilter до fill, >8 refs, лимита 8 нет): `test_regression_visible_candidates_prefiltered_before_fill`, `test_no_eight_ref_limit_in_prefetch_block`.
- Inline == prefetch при одинаковых pool/P1/view: `test_inline_and_prefetch_same_composition`.
- N+1: один новый видимый id → исчезает только затронутая строка, добор из пула, счётчик retrieval не растёт: `test_render_refills_dropped_rows_from_pool_without_retrieval` (spy на `_gather_retrieval`: `gathers == []` после build).
- Ledger inactive/active: `test_visibility_filter_without_cycle_ledger` (cycle=None), `test_refill_suppresses_active_ledger_ids`, `test_refill_skips_unresolved_and_ledger_ids` (также права: нерешаемый id не показывается).
- M=20000 и M=0: `test_prefilter_and_refill_with_cap_20000`, `test_prefilter_with_cap_zero`.
- Граница 79/80 (same-text dedup): `test_same_text_boundary_79_80_in_view_filter`.
- Tool-cap 500: существующий `test_prefetch_block_tool_cap_applied_at_build` (phase01) — проходит; пул несёт уже capped content.
- Пустой recall после удаления дублей — норма: `test_all_visible_empty_build_is_normal` (+ существующий D-T09).
- Speculative path и post-commit fallback: `test_speculative_and_fallback_paths_publish_pool`, `test_producer_packet_carries_refill_pool`, `test_producer_fallback_publishes_pool_without_speculative`.
- Существующие тесты: полный набор 2034 passed, 0 failed.

## Evidence

- artifacts/baseline_full.log — `2020 passed in 60.83s` (до правок кода).
- artifacts/targeted.log — `243 passed in 12.65s`.
- artifacts/full.log — `2034 passed in 60.18s`.

## Verdict

- Verdict: verified
- Rationale: дефект воспроизведён синтетически (форма цикла 92 из №45), фикс устраняет его на всех проверенных путях (build/publish/render, speculative/fallback, ledger active/inactive, M=0/20000, границы 79/80, tool-cap); полный набор тестов зелёный (2034). Живой прогон цикла 92 на live-плагине вне scope задачи (плагин не трогался) — live-подтверждением остаётся повторная проверка №45.

## Follow-up

- При следующем живом прогоне prefetch сверить фактические строки `[WEFTCTX RECALL]` на N+1 (ожидание: пакет не схлопывается, бюджет не расходуется на P1/override-дубли) — вне рамок этой задачи.
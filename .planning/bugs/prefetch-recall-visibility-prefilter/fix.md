# Bug Fix Record — prefetch-recall-visibility-prefilter

Date: 2026-12-28
Assessment: .planning/bugs/prefetch-recall-visibility-prefilter/assessment.md

## Changes applied

- What changed:
  1. `weftctx/sawtooth.py`
     - `_recall_operation` (:1119-1211): возвращает 4-кортеж `(text, lines, events, pool)`; `pool` — vidимость-отфильтрованный, tool-capped пул кандидатов ДО budget fill (ранние возвраты :1150/:1162/:1198/:1208 приведены к 4-кортежу). Порядок операций для inline и prefetch теперь один: gather → visibility filter (present / `id=`-маркеры / ledger / same-text) → tool-cap → fill → M guard.
     - `_capture_visibility_view` (:1213-1231): новый helper — prompt-view, доступный на capture хода N: frozen P1 текущего цикла (`cycle["snapshot"]["p1"]`) + реально выведенные overrides. Ledger читается свежим внутри `_cycle_filter_candidates` как и раньше.
     - `_turn_recall` (:1111): unpack 4-кортежа (pool inline не нужен).
     - `_render_attached_recall` (:1538-1543): после существующего фильтра (live_refs / `id=`-маркеры N+1 prompt / ledger / same-text) — добор из `packet.refill_pool`.
     - `_refill_attached_lines` (:1563-1650): новый метод — добор до того же бюджета, что и inline (`_turn_recall_budget(watermarks())` + REQ-10-05 overhead reserve при cap>0): исключает показанные id, ledger event_ids/prefix-keys, `id=`-маркеры в prompt_text, present-keys live_tail, same-text (≥80); права — один batched `fetch_events_by_ids` (нерешаемые id пропускаются); fill через `_fill_chunks` (тот же sort `(-score, event_id)` и min_partial). Без retrieval/rerank/LLM. Пустой результат — норма.
  2. `weftctx/core.py`
     - `_run_recall_build` (:1357-1392): передаёт `saw._capture_visibility_view()` в `_recall_operation` вместо `[]`; возвращает `(events, lines, pool)` — pool как кортежи `(event_id, type, content, score)` (content уже tool-capped).
     - `_SpeculativeBuild` (:107-127): поле `pool`.
     - `_run_speculative_build` / `_run_prepare_job`: пронос pool (speculative и post-commit fallback пути).
     - `_publish_prepared` (:1396+): новый параметр `pool=()` (в конце сигнатуры — старые позиционные вызовы совместимы); `prepare(..., refill_pool=pool)`.
     - `_record_turn_outcome`: publish из speculative-кэша передаёт `cached.pool`.
  3. `weftctx/prepare_attach.py`
     - `PreparedPacket.refill_pool` (:223) + `prepare(..., refill_pool=())` (:539, :555): плоские кортежи, in-memory (пакет не персистится); на refs/fingerprint/commit не влияет.
  4. Тесты: новый `tests/unit/test_prefetch_visibility_prefilter.py` (14 тестов); механические правки unpack-мест `_run_recall_build` (3-кортеж) в `test_dedup_context_cycle.py`, `test_weftctx08_phase01.py`, `test_recall_max_tokens.py` и сигнатуры spy в `test_c10_producer.py` (`refill_pool` pass-through).

- Why: root cause — prefetch-сборка вызывала общий `_recall_operation` с `prompt=[]`, поэтому все prompt-зависимые фильтры видимости на capture вырождались; бюджет расходовался на кандидатов, уже видимых в N (P1/override), которые на publish/apply отфильтровывались, а пул после fill терялся — добора не было (цикл 92: 6 refs → 3 строки). Теперь (a) тот же фильтр видимости, что и inline, применяется ДО fill (capture view = P1 + overrides + свежий ledger), и (b) упорядоченный пул сохраняется до окончательной упаковки и добора на N+1.

- Files changed: `weftctx/sawtooth.py`, `weftctx/core.py`, `weftctx/prepare_attach.py`, `tests/unit/test_prefetch_visibility_prefilter.py` (новый), `tests/unit/test_dedup_context_cycle.py`, `tests/unit/test_weftctx08_phase01.py`, `tests/unit/test_recall_max_tokens.py`, `tests/unit/test_c10_producer.py` (механические).

## Ключи видимости: что доступно и что выбрано

- На capture (build): доступны frozen P1 (`cycle["snapshot"]["p1"]`), shown overrides (`sawtooth.overrides`), cycle ledger (свежий store-read), marks. НЕ доступны: host tail, request_prefix, собранный prompt. Выбрано: view = P1 + overrides → те же inline-фильтры (present keys, `id=`-маркеры, same-text ≥80, ledger prefix-keys) ДО `_fill_chunks`. Tail-хвост покрывается publish-time exclusion (DB64, не тронут) + добором на N+1.
- На publish (`_publish_prepared`): committed-tail окно (`get_recent_events(limit=protected_tail_turns)` — без изменений) + текущий cycle ledger. Фильтрация строк возможна → пакет несёт `refill_pool` для добора.
- На N+1 render: полный prompt_text, live_tail, resolved live_refs, ledger + пул → добор до бюджета inline.

## Requirement reference

- Defect violates: SPEC-WEFTCTX-08 r2 REQ-08-01.1 (один и тот же набор операций над одним входом), REQ-08-01.5 (тот же рендер/бюджет), REQ-08-02.4 (N+1 блок эквивалентен inline-блоку по сообщению N), AC-08-01 (эквивалентный блок; отсутствие лимита 8 refs).
- Spec edits: none (спека не редактировалась; bugfix против существующего требования).

## Deviations from assessment

- None по scope. Уточнения по реализации (в пределах assessment):
  - `_recall_operation` изменил return на 4-кортеж → механические правки unpack-мест в 3 существующих тестовых файлах и spy-сигнатуры в `test_c10_producer.py` (семантика этих тестов не менялась; все проходят).
  - `prepare_attach.py` тронут (поле `refill_pool`): пакет — единственный артефакт, текущий от publish до render; альтернатива (side-атрибут на core) дублировала бы lifecycle пакета.
  - Producer-тесты используют `assembly_retrieved_min_ratio=0/max=0` (как существующий phase01 (a)): иначе post-rebuild ledger сидируется P1 id и marker фильтруется на publish — это поведение WEFTCTX-10, не relates к фиксу.

## Notes

- DB64 (`get_recent_events`) не изменён; `_with_tail_dropped`, M=20000 default, tool-cap 500, ledger-логика — не тронуты.
- Ограничение (осознанное): capture-view — подмножество inline prompt (нет tail/request_prefix); при расхождении строка отфильтровывается позже (publish/render) и заменяется добором — состав остаётся новым, бюджет не тратится на дубли.
- Refill использует tool-capped content из пула (кэп применён один раз на build); сверка прав — по факту резолвимости id в store.
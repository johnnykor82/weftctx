# Bug Assessment — prefetch-recall-visibility-prefilter

Date: 2026-12-28
Report source: независимая проверка №45 (`artifacts/REPORT-WEFTCTX-CYCLE92-INLINE-PREFETCH-45-20261228.md`), наблюдение живого цикла 92 (prefetch 20:36 — 2 строки/336 токенов, 20:38 — 3 строки/307 токенов; inline 20:40/20:43/20:59 — 54/52/32 строки, ~19 869–19 904 cl100k токенов).

## Report

- Symptom: prefetch-пакет `[WEFTCTX RECALL]` схлопывается: сборка на capture хода N находит 6 refs, но после publish/apply остаётся 3 показанные строки (4 → 2). Inline для того же входа (тот же query N, тот же P1, тот же бюджет, M=20000) показывает десятки новых строк.
- Reproduction steps:
  1. Режим prefetch; в контексте хода N уже видны: два больших `user_message`-события в frozen P1 текущего цикла + одно событие, показанное в прошлом override (turn header).
  2. Capture хода N → фоновая сборка `_run_recall_build` → `_recall_operation(query, [], marks, clock, skip_tail_dedup=True)`.
  3. Budget fill выбирает кандидатов, уже видимых в N (P1/override); на publish (`_publish_prepared`: committed-tail recent_ids + ledger) и на apply (`_render_attached_recall`: `id=<eid>]` в N+1 prompt, ledger, same-text) они отфильтровываются; добора нет → ранжированный хвост потерян.
- Expected behavior: prefetch до budget fill применяет тот же фильтр видимости, что и inline (минимум P1 + прошлые override); если строки отфильтрованы на publish/N+1 — добор следующими подходящими новыми из сохранённого упорядоченного пула без повторного retrieval/rerank/LLM.

## Context

- Related requirement: SPEC-WEFTCTX-08 r2 REQ-08-01.1 (один и тот же набор операций), REQ-08-01.5 (тот же рендер/бюджет), REQ-08-02.4 (блок на N+1 эквивалентен inline-блоку по сообщению N), AC-08-01 (эквивалентный блок для одного и того же сообщения). Spec: `artifacts/stage-weftctx-08/SPEC-WEFTCTX-08.md` (вне worktree; в репозитории spec.md отсутствует).
- Code paths examined (HEAD `0c5d166afc3d828f48311982e2f6f3ca72d88235`):
  - `weftctx/core.py:1337-1350` — capture query + `_submit_speculative_prepare`;
  - `weftctx/core.py:1352-1377` — `_run_recall_build` → `saw._recall_operation(query, [], marks, saw.clock(), skip_tail_dedup=...)` — **prompt=[]**;
  - `weftctx/core.py:1379-1477` — `_publish_prepared` (recent_ids из `get_recent_events(limit=protected_tail_turns)`, ledger-фильтр, `prepare_attach.prepare(..., recall_lines=lines)`);
  - `weftctx/core.py:1497-1517` — `_run_speculative_build` → `_SpeculativeBuild(ordinal, events, query, generation, lines)`;
  - `weftctx/core.py:1519-1559` — `_run_prepare_job` (post-commit fallback, `skip_tail_dedup=False`);
  - `weftctx/sawtooth.py:1119-1201` — `_recall_operation`: gather → `present = engine._tail_event_keys(prompt)` + `id=<eid>] in text_in_prompt` + `_cycle_filter_candidates(pool, prompt_messages=prompt)` + same-text (`text_key ≥ 80`) → tool-cap → `_fill_chunks(budget)` → M guard;
  - `weftctx/sawtooth.py:1463-1521` — `_render_attached_recall` (фильтр live_refs / `id=` в prompt_text / ledger / same-text, M guard — без добора);
  - `weftctx/sawtooth.py:1540-1574` — `_fill_chunks` (sort `(-score, event_id)`);
  - `weftctx/store.py:1532-1556` — `get_recent_events` (последние 64 события, не ходы) — оставить как есть.

## Diagnosis

- Root cause: prefetch-сборка вызывает общий `_recall_operation` с `prompt=[]`. Все prompt-зависимые фильтры видимости внутри операции (present keys, `id=`-маркеры в `text_in_prompt`, prompt-часть ledger-фильтра `_cycle_filter_candidates`, same-text против prompt) при пустом prompt вырождаются в no-op. В цикле 92 ledger `cycle_context_events` был `active=False` (нулевой вклад), поэтому не оставалось ни одного работающего фильтра: budget fill расходовал M на кандидатов, уже видимых в N (P1/прошлый override); на publish/apply они отфильтровываются, а упорядоченный пул кандидатов после fill теряется (в `_SpeculativeBuild`/пакет попадают только survivors `lines`) — добрать нечем.
- Evidence: чтение кода выше; факты №45 (6 refs → 3 строки; два огромных user-события в P1, третье в override 20:36:49; inline при том же входе — 54/52/32 строки). Прежние оценки Hermes («≤8 refs», «DB64», «превышение M») проверкой №45 опровергнуты и не используются.
- Real bug? yes — дефект против существующего требования (REQ-08-01.1/05, REQ-08-02.4, AC-08-01): «тот же pipeline над одним и тем же входом» не выполняется, т.к. вход фильтрации у prefetch пуст.

## Proposed remediation

- Approach (bugfix, спека не меняется):
  1. `sawtooth`: helper видимости на capture — `[snapshot.p1] + overrides` (P1 текущего цикла + реально выведенные override; ledger и так читается свежим внутри `_cycle_filter_candidates`). Core `_run_recall_build` передаёт этот view в `_recall_operation` вместо `[]` — те же фильтры, что и inline, ДО `_fill_chunks`.
  2. `_recall_operation` возвращает 4-м элементом ранжированный vidимость-отфильтрованный tool-capped пул (до fill). `_run_recall_build` → `(events, lines, pool)`; `_SpeculativeBuild` и `prepare_attach.prepare/PreparedPacket` несут `refill_pool` (плоские кортежи `(event_id, type, content, score)`, in-memory — пакет не персистится).
  3. `_render_attached_recall`: после существующего фильтра — добор из `packet.refill_pool` (исключить уже показанные id, ledger, `id=`-маркеры в N+1 prompt, present-keys `live_tail`, same-text; права — batched `fetch_events_by_ids`, нерешаемые — пропуск), fill до того же бюджета, что и inline (`_turn_recall_budget(watermarks())` + overhead при cap>0) через `_fill_chunks`, затем существующий M guard. Никакого повторного retrieval/rerank/LLM. Пустой результат после фильтрации — норма.
  4. DB64 (`get_recent_events`) — без изменений; exclusion на publish остаётся, добор на N+1 покрывает освободившийся бюджет.
- Files to change: `weftctx/sawtooth.py`, `weftctx/core.py`, `weftctx/prepare_attach.py` (поле `refill_pool` — действительно нужно: пакет — единственный артефакт, текущий от publish до render), `tests/unit/*` (новый файл регрессии + механические правки unpack-мест `_run_recall_build` в `test_dedup_context_cycle.py`, `test_weftctx08_phase01.py`).
- Out of scope: SPEC/PLAN/APPROVAL, `CHANGELOG.md`, `STATUS.md`, `docs/`, defaults `config.yaml*` (M=20000, tool-cap 500, ledger, `_with_tail_dropped`), live-плагин, gateway, БД, push/tag/merge.
- Известное ограничение (зафиксировать в fix.md/EVIDENCE): capture-view — подмножество inline prompt (нет tail и request_prefix — их нет в состоянии на capture); хвост покрывается publish-time exclusion (DB64) + добором на N+1.

## Review gate

- Diagnosis reviewed before fix: yes — owner approval 2026-12-28 («выполняй», предложение A по независимой проверке №45; TASK-ID 2026-12-28-weftctx-prefetch-visibility-fix1).
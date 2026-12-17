"""#11 / INV-3: dedup against the tail must not lose events when the tail is trimmed."""
import json

from weftctx_plugin import router
from tests.unit.test_f0_observability import _engine, _history, _records, _shutdown


def _router_returning(cands):
    def run(_inp):
        return router.RouterResult(intent="general", signals={}, query="q",
                                   candidates_retrieved=len(cands), candidates_selected=list(cands))
    return run


def test_candidate_deduped_against_trimmed_tail_is_restored(tmp_path):
    eng = _engine(tmp_path, budget=8_000)
    try:
        msgs = _history(80)  # ~11k tokens: assembled, the oldest turns do not fit the tail
        early = msgs[1]  # first user turn: certainly trimmed out of a 3k-token tail
        cand = router.RetrievalCandidate(event_id="ev-early", score=0.9, content=early["content"],
                                         type="user_message", timestamp="")
        eng.context_router.run = _router_returning([cand])
        eng.store.get_recent_events = lambda *a, **k: [{"id": "ev-early"}]  # dedup thinks it is in the tail
        out = eng.select_context(msgs, conversation_messages=msgs[1:])
        text = json.dumps(out, ensure_ascii=False)
        assert "id=ev-early]" in text, "event must come back via [RETRIEVED CONTEXT]"
        rec = [r for r in _records(tmp_path) if r.get("call_mode") == "assembled"][-1]
        assert rec["loss_probe"]["lost"] == 0
    finally:
        _shutdown(eng)


def test_unplaceable_candidate_is_reported_not_silent(tmp_path):
    eng = _engine(tmp_path, budget=3_000)
    try:
        msgs = _history(40)
        huge = router.RetrievalCandidate(event_id="ev-huge", score=0.9, content="zz " * 20_000,
                                         type="assistant_message", timestamp="")
        eng.context_router.run = _router_returning([huge])
        eng.store.get_recent_events = lambda *a, **k: []
        eng.select_context(msgs, conversation_messages=msgs[1:])
        rec = [r for r in _records(tmp_path) if r.get("call_mode") == "assembled"][-1]
        probe = rec["loss_probe"]
        assert probe["pool"] == 1 and probe["lost"] == 1
        assert probe["items"][0] == {"event_id": "ev-huge", "reason": "retrieved_budget"}
    finally:
        _shutdown(eng)

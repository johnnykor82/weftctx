"""SPEC-WEFTCTX-05 B-7: layout-format epoch (LayoutFormat) + config flag independence.

A-7 lesson guard: the two LayoutFormat members MUST stay distinct int literals (JSON-safe
snapshot markers). Per-cycle `layout_format` epoch; toggle/restart/rollback -> ONE legitimate
`layout_format_migration` rebuild; old sent_keys/overrides immutable; A-fix stays; golden
default (flag off) = OLD layout, byte-identical; independent of C inline/shadow/prefetch and
of the key_scheme/native path.
"""
import inspect
import json
import pathlib

import pytest

from weftctx.sawtooth import LayoutFormat, IdentityFormat
from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.observability import Observability

WINDOW = 20_000


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock=None, **overrides):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _host(db, clock=None, session="saw", **overrides):
    host = DummyHost(_engine(db, clock, **overrides), context_window=WINDOW,
                     system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start(session)
    return host


def _shutdown(*hosts):
    for host in hosts:
        for attr in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(host.engine, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


def _turn(i, words=150):
    return [{"role": "user", "content": f"question {i} " + "lorem " * words},
            {"role": "assistant", "content": f"answer {i} " + "ipsum " * words}]


def _calls(host, clock, start, turns, chat, step=30.0):
    sent = []
    for i in range(start, start + turns):
        user, reply = _turn(i)
        chat.append(user)
        clock.t += step
        sent.append(host.call(list(chat)))
        chat.append(reply)
    return sent


def _records(engine):
    with open(engine.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _all_content(sent):
    """Join all message content across assembled prompts (for label checks)."""
    parts = []
    for prompt in sent:
        for m in prompt:
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                parts.append(json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


# --- source-level guards (A-7 incident class) ---------------------------------

def test_layout_format_distinct_int_literals():
    assert int(LayoutFormat.OLD) == 1
    assert int(LayoutFormat.TAIL_STATE_V1) == 2
    assert int(LayoutFormat.OLD) != int(LayoutFormat.TAIL_STATE_V1)
    # JSON-safe snapshot markers
    assert json.loads(json.dumps({"layout_format": int(LayoutFormat.TAIL_STATE_V1)}))["layout_format"] == 2


def test_layout_format_source_guard():
    import weftctx.sawtooth as saw_mod
    src = pathlib.Path(inspect.getfile(saw_mod)).read_text(encoding="utf-8")
    assert "OLD = 1" in src and "TAIL_STATE_V1 = 2" in src


def test_identity_format_still_distinct_a7_guard_intact():
    assert int(IdentityFormat.LEGACY) == 1 and int(IdentityFormat.HERMES_NATIVE) == 2
    assert int(IdentityFormat.LEGACY) != int(IdentityFormat.HERMES_NATIVE)


# --- engine: golden default + marking -----------------------------------------

def test_layout_default_off_golden_old_layout(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "g.db", clock)  # flag OFF (default)
    h.engine.observability = Observability(trace_path=str(tmp_path / "g.jsonl"))
    chat = []
    sent = _calls(h, clock, 0, 60, chat)
    row = h.engine.store.load_latest_assembly_cycle(h.engine.session_id)
    assert row is not None and row["snapshot"]["layout_format"] == int(LayoutFormat.OLD)
    # OLD layout: P1 state label is the plain pre-B form (no historical marker)
    body = _all_content([s for s in sent if s and s[0] != h.system][0:1] or sent)
    assert "historical snapshot" not in body
    _shutdown(h)


def test_layout_on_marks_p1_state_historical(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "h.db", clock, layout_tail_state=True)  # flag ON
    h.engine.observability = Observability(trace_path=str(tmp_path / "h.jsonl"))
    chat = []
    sent = _calls(h, clock, 0, 60, chat)
    row = h.engine.store.load_latest_assembly_cycle(h.engine.session_id)
    assert row is not None and row["snapshot"]["layout_format"] == int(LayoutFormat.TAIL_STATE_V1)
    body = _all_content(sent)
    assert "historical snapshot at rebuild" in body  # P1 state explicitly historical
    _shutdown(h)


# --- engine: transition (one legitimate rebuild, both directions) -------------

def test_layout_transition_off_to_on_one_migration(tmp_path):
    clock = Clock()
    db = tmp_path / "t.db"
    h1 = _host(db, clock)  # OFF
    h1.engine.observability = Observability(trace_path=str(tmp_path / "t1.jsonl"))
    chat = []
    _calls(h1, clock, 0, 60, chat)
    row1 = h1.engine.store.load_latest_assembly_cycle(h1.engine.session_id)
    assert row1["snapshot"]["layout_format"] == int(LayoutFormat.OLD)
    cyc1 = row1["cycle_id"]
    _shutdown(h1)

    h2 = _host(db, clock, layout_tail_state=True)  # ON, same DB/session -> resume
    h2.engine.observability = Observability(trace_path=str(tmp_path / "t2.jsonl"))
    h2.call(list(chat))
    recs = [r for r in _records(h2.engine) if r.get("kind") == "call"]
    mig = [r for r in recs if r.get("call_mode") == "sawtooth_rebuild"
           and r.get("reason") == "layout_format_migration"]
    assert len(mig) == 1, f"expected exactly one layout_format_migration, got {len(mig)}"
    assert mig[0].get("detail", {}).get("from") == int(LayoutFormat.OLD)
    assert mig[0].get("detail", {}).get("to") == int(LayoutFormat.TAIL_STATE_V1)
    row2 = h2.engine.store.load_latest_assembly_cycle(h2.engine.session_id)
    assert row2["snapshot"]["layout_format"] == int(LayoutFormat.TAIL_STATE_V1)
    assert row2["cycle_id"] > cyc1  # new cycle; old stays as history (not rewritten)
    _shutdown(h2)


def test_layout_transition_on_to_off_one_migration(tmp_path):
    clock = Clock()
    db = tmp_path / "b.db"
    h1 = _host(db, clock, layout_tail_state=True)  # ON
    h1.engine.observability = Observability(trace_path=str(tmp_path / "b1.jsonl"))
    chat = []
    _calls(h1, clock, 0, 60, chat)
    row1 = h1.engine.store.load_latest_assembly_cycle(h1.engine.session_id)
    assert row1["snapshot"]["layout_format"] == int(LayoutFormat.TAIL_STATE_V1)
    _shutdown(h1)

    h2 = _host(db, clock)  # OFF (rollback), same DB -> resume
    h2.engine.observability = Observability(trace_path=str(tmp_path / "b2.jsonl"))
    h2.call(list(chat))
    recs = [r for r in _records(h2.engine) if r.get("kind") == "call"]
    mig = [r for r in recs if r.get("call_mode") == "sawtooth_rebuild"
           and r.get("reason") == "layout_format_migration"]
    assert len(mig) == 1
    assert mig[0].get("detail", {}).get("to") == int(LayoutFormat.OLD)
    _shutdown(h2)


def test_layout_restart_same_format_no_migration(tmp_path):
    # restart with the SAME layout format must NOT trigger a migration (stored == current)
    clock = Clock()
    db = tmp_path / "r.db"
    h1 = _host(db, clock, layout_tail_state=True)
    h1.engine.observability = Observability(trace_path=str(tmp_path / "r1.jsonl"))
    chat = []
    _calls(h1, clock, 0, 60, chat)
    _shutdown(h1)
    h2 = _host(db, clock, layout_tail_state=True)  # restart, same flag ON
    h2.engine.observability = Observability(trace_path=str(tmp_path / "r2.jsonl"))
    h2.call(list(chat))
    recs = [r for r in _records(h2.engine) if r.get("kind") == "call"]
    mig = [r for r in recs if r.get("reason") == "layout_format_migration"]
    assert not mig, "restart with same layout format must not migrate"
    _shutdown(h2)


def test_layout_epoch_independent_of_key_scheme(tmp_path):
    # B layout epoch is config-driven, independent of the key_scheme / native path.
    # DummyHost is a generic (LEGACY key scheme) host; flag ON still sets TAIL_STATE_V1.
    clock = Clock()
    h = _host(tmp_path / "k.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "k.jsonl"))
    chat = []
    _calls(h, clock, 0, 60, chat)
    row = h.engine.store.load_latest_assembly_cycle(h.engine.session_id)
    snap = row["snapshot"]
    # both markers coexist, independently recorded
    assert snap["layout_format"] == int(LayoutFormat.TAIL_STATE_V1)
    assert snap["key_scheme"] == int(IdentityFormat.LEGACY)  # generic host stays LEGACY
    _shutdown(h)
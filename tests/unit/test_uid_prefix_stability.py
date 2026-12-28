"""SPEC-WEFTCTX-09 REQ-09-01 / AC-09-01: uid stability for confirmed prefix messages (T2).

Regression T2 (repro 2026-12-28-weftctx-drift-t2-repro1): a new message with the
same text as an old one but a different uid makes the global identity signature
ambiguous. `_index_conversation_uids` then drops the signature and the old,
unchanged message in the already-confirmed cycle prefix loses its uid prefix
(`A1:<d>` -> `:<d>`, digest unchanged) -> `validate_cycle_prefix` fails ->
false `host_drift` rebuild.

Fix under test: a message already in the confirmed prefix (`progress.sent_keys`)
with a saved uid and an UNCHANGED model representation keeps its saved key/uid
even when the fresh global index is ambiguous. New messages are still NOT given
a guessed uid (T3); positional/length binding and text-only matching are not used;
a real model-representation change or a real new own uid still changes the key
(T6 / REQ-09-01.5). LEGACY scheme is untouched (REQ-09-01.6).
"""
from __future__ import annotations

import json

import pytest

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.observability import Observability
from weftctx_plugin.weftctx import sawtooth as sawtooth_mod
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.sawtooth import (
    IdentityFormat, _index_conversation_uids, bind_message_uid, message_key,
    validate_cycle_prefix,
)

SCHEME = int(IdentityFormat.HERMES_NATIVE_MODEL)  # current native scheme (digest v3)
SCHEMES = (int(IdentityFormat.HERMES_NATIVE), int(IdentityFormat.HERMES_NATIVE_MODEL))
LEGACY = int(IdentityFormat.LEGACY)


def _fresh(host, conv, scheme=SCHEME):
    """The fresh pipeline of sawtooth.select(): index -> bind -> key."""
    idx = _index_conversation_uids(conv)
    uids = [bind_message_uid(m, idx) for m in host]
    keys = [message_key(m, u, scheme) for m, u in zip(host, uids)]
    return uids, keys


def _base_turn():
    host = [{"role": "user", "content": "Яблоко?"},
            {"role": "assistant", "content": "Да."}]
    conv = [dict(host[0], message_uid="U1", timestamp="2026-12-28T00:00:00Z"),
            dict(host[1], message_uid="A1", timestamp="2026-12-28T00:00:01Z")]
    return host, conv


# --- T2 pure ------------------------------------------------------------------

@pytest.mark.parametrize("scheme", SCHEMES)
def test_t2_pure_duplicate_text_keeps_confirmed_prefix_uid(scheme):
    host1, conv1 = _base_turn()
    uids1, keys1 = _fresh(host1, conv1, scheme)
    assert uids1 == ["U1", "A1"]
    sent_keys = list(keys1)

    host2 = host1 + [{"role": "user", "content": "Груша?"},
                     {"role": "assistant", "content": "Да."}]
    conv2 = conv1 + [
        {"role": "user", "content": "Груша?", "message_uid": "U2",
         "timestamp": "2026-12-28T00:00:02Z"},
        {"role": "assistant", "content": "Да.", "message_uid": "A2",
         "timestamp": "2026-12-28T00:00:03Z"},
    ]
    fresh_uids, fresh_keys = _fresh(host2, conv2, scheme)
    # The fresh global index is ambiguous for "Да.": the old reply loses uid.
    assert fresh_uids[1] is None and fresh_keys[1].startswith(":")
    assert fresh_keys[1] != sent_keys[1]  # only the uid prefix differed

    restored_uids, restored_keys = sawtooth_mod._restore_confirmed_prefix_uids(
        host2, fresh_uids, fresh_keys, sent_keys, scheme)
    assert restored_uids[1] == "A1"
    assert restored_keys[1] == sent_keys[1]
    assert restored_keys[1] == message_key(host2[1], "A1", scheme)
    assert restored_keys[:2] == sent_keys
    # New duplicate is NOT given a guessed uid.
    assert restored_uids[3] is None and restored_keys[3].startswith(":")

    valid, start, first_diff = validate_cycle_prefix(sent_keys[0], sent_keys, restored_keys)
    assert (valid, start, first_diff) == (True, 0, None)


# --- T3 pure: new ambiguous messages stay None; own uid wins ------------------

@pytest.mark.parametrize("scheme", SCHEMES)
def test_t3_ambiguous_new_messages_not_guessed_and_own_uid_wins(scheme):
    host = [{"role": "user", "content": "Яблоко?"},
            {"role": "assistant", "content": "Да."},
            {"role": "user", "content": "Груша?"},
            {"role": "assistant", "content": "Да."}]
    conv = [dict(host[0], message_uid="U1"), dict(host[1], message_uid="A1"),
            dict(host[2], message_uid="U2"), dict(host[3], message_uid="A2")]
    uids, keys = _fresh(host, conv, scheme)
    assert uids[1] is None and uids[3] is None, "ambiguous identity must not guess a uid"
    index = _index_conversation_uids(conv)
    assert bind_message_uid(
        {"role": "assistant", "content": "Да.", "message_uid": "A9"}, index) == "A9"

    sent = [message_key(host[0], "U1", scheme), message_key(host[1], "A1", scheme)]
    restored_uids, restored_keys = sawtooth_mod._restore_confirmed_prefix_uids(
        host, uids, keys, sent, scheme)
    assert restored_uids[1] == "A1"           # confirmed old prefix keeps its uid
    assert restored_uids[3] is None           # new duplicate remains unbound
    assert restored_keys[0] == sent[0]

    # A real new own uid on the confirmed old message changes its key: no masking.
    host_own = [dict(m) for m in host]
    host_own[1] = dict(host_own[1], message_uid="A9")
    own_uids, own_keys = _fresh(host_own, conv, scheme)
    assert own_uids[1] == "A9"
    r_uids, r_keys = sawtooth_mod._restore_confirmed_prefix_uids(
        host_own, own_uids, own_keys, sent, scheme)
    assert r_keys[1] == message_key(host_own[1], "A9", scheme)
    assert r_keys[1] != sent[1]
    assert validate_cycle_prefix(sent[0], sent, r_keys)[0] is False


# --- T6 pure: real model-representation change still drifts -------------------

@pytest.mark.parametrize("scheme", SCHEMES)
def test_t6_changed_content_of_prefix_message_still_drifts(scheme):
    host1, conv1 = _base_turn()
    _uids1, keys1 = _fresh(host1, conv1, scheme)
    sent_keys = list(keys1)

    host2 = [host1[0], {"role": "assistant", "content": "Нет."}]
    uids2, keys2 = _fresh(host2, conv1, scheme)  # conversation still holds the old "Да." row
    assert uids2[1] is None
    restored_uids, restored_keys = sawtooth_mod._restore_confirmed_prefix_uids(
        host2, uids2, keys2, sent_keys, scheme)
    assert restored_uids[1] is None
    assert restored_keys[1] == keys2[1], "changed content must not borrow the saved uid"
    valid, start, first_diff = validate_cycle_prefix(sent_keys[0], sent_keys, restored_keys)
    assert (valid, start, first_diff) == (False, 0, 1)


# --- LEGACY scheme untouched --------------------------------------------------

def test_legacy_scheme_does_not_restore_uid():
    host1, conv1 = _base_turn()
    _u1, keys1 = _fresh(host1, conv1, scheme=LEGACY)
    sent_keys = list(keys1)
    host2 = host1 + [{"role": "user", "content": "Груша?"},
                     {"role": "assistant", "content": "Да."}]
    conv2 = conv1 + [
        {"role": "user", "content": "Груша?", "message_uid": "U2"},
        {"role": "assistant", "content": "Да.", "message_uid": "A2"},
    ]
    uids2, keys2 = _fresh(host2, conv2, scheme=LEGACY)
    restored_uids, restored_keys = sawtooth_mod._restore_confirmed_prefix_uids(
        host2, uids2, keys2, sent_keys, LEGACY)
    assert restored_uids == uids2 and restored_keys == keys2


# --- E2E select() on a temporary DB ------------------------------------------

SID = "uid-prefix-stability"
# Same watermarks/warm-up shape as the T2 repro script (artifacts/repro_t2.py).
WM = {"assembly_context_window_tokens": 6000, "assembly_high_watermark_tokens": 3000,
      "assembly_low_watermark_tokens": 2000, "assembly_hard_max_tokens": 5000}


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **WM}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng._identity_key_scheme = lambda: SCHEME
    eng.sawtooth.clock = clock
    eng.on_session_start(SID)
    eng.observability = Observability(trace_path=str(db) + ".trace.jsonl")
    return eng


def _shutdown(eng):
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(eng, attr, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def _select(eng, host, conv):
    cur = next((m["content"] for m in reversed(host)
                if m["role"] == "user" and str(m.get("content", "")).strip()), "")
    return eng.sawtooth.select(host_messages=host, conversation=conv, request_prefix=[],
                               system_prompt="SYSTEM", current_user_message=cur,
                               native_request_path=True)


def _calls(eng):
    try:
        with open(eng.observability.trace_path, encoding="utf-8") as f:
            return [r for r in (json.loads(line) for line in f if line.strip())
                    if r.get("kind") == "call"]
    except FileNotFoundError:
        return []


def _warm_cycle(eng, clock, host, conv):
    """Grow history until the first sawtooth cycle exists (repro T2 warm-up).
    Host rows carry NO own message_uid; conversation rows carry durable uids."""
    i = 0
    while eng.sawtooth.cycle is None and i < 80:
        u = f"question {i} " + "lorem " * 60
        a = f"answer {i} " + "ipsum " * 60
        host.append({"role": "user", "content": u})
        conv.append({"role": "user", "content": u, "message_uid": f"u{i}",
                     "timestamp": "2026-12-28T00:00:00Z"})
        clock.t += 30
        _select(eng, host, conv)
        host.append({"role": "assistant", "content": a})
        conv.append({"role": "assistant", "content": a, "message_uid": f"a{i}",
                     "timestamp": "2026-12-28T00:00:01Z"})
        clock.t += 1
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed"


def _absorb_old_reply(eng, clock, host, conv):
    """Append a user turn + one 'Да.' reply with uid aX and absorb it into
    progress.sent_keys on the existing cycle (reuse, no rebuild)."""
    host.append({"role": "user", "content": "Груша?"})
    conv.append({"role": "user", "content": "Груша?", "message_uid": "uX",
                 "timestamp": "2026-12-28T00:00:02Z"})
    clock.t += 30
    _select(eng, host, conv)
    old_reply = {"role": "assistant", "content": "Да."}
    host.append(old_reply)
    conv.append({"role": "assistant", "content": "Да.", "message_uid": "aX",
                 "timestamp": "2026-12-28T00:00:03Z"})
    host.append({"role": "user", "content": "Слива?"})
    conv.append({"role": "user", "content": "Слива?", "message_uid": "uY",
                 "timestamp": "2026-12-28T00:00:04Z"})
    clock.t += 30
    _select(eng, host, conv)
    return old_reply


def test_t2_e2e_duplicate_reply_no_rebuild_uid_stable(tmp_path):
    db = tmp_path / "t2.db"
    clock = Clock()
    eng = _engine(db, clock)
    host, conv = [], []
    try:
        _warm_cycle(eng, clock, host, conv)
        old_reply = _absorb_old_reply(eng, clock, host, conv)
        old_key = message_key(old_reply, "aX", SCHEME)
        sent_before = eng.sawtooth.cycle["progress"]["sent_keys"]
        assert old_key in sent_before, "old reply key was not absorbed into sent_keys"
        cid_before = eng.sawtooth.cycle["cycle_id"]
        reason_before = eng.sawtooth.cycle["reason"]

        # Second identical reply "Да." with a different uid -> ambiguous signature.
        host.append({"role": "assistant", "content": "Да."})
        conv.append({"role": "assistant", "content": "Да.", "message_uid": "aY",
                     "timestamp": "2026-12-28T00:00:05Z"})
        host.append({"role": "user", "content": "Абрикос?"})
        conv.append({"role": "user", "content": "Абрикос?", "message_uid": "uZ",
                     "timestamp": "2026-12-28T00:00:06Z"})
        clock.t += 30
        _select(eng, host, conv)

        assert eng.sawtooth.cycle["cycle_id"] == cid_before, \
            "T2 E2E: duplicate text must not force a rebuild"
        assert eng.sawtooth.cycle["reason"] == reason_before
        last = _calls(eng)[-1]
        assert last.get("call_mode") != "sawtooth_rebuild"
        assert last.get("reason") != "host_drift"
        sent_after = eng.sawtooth.cycle["progress"]["sent_keys"]
        assert old_key in sent_after, "old reply must keep its uid-prefixed key"
        # The new duplicate is not given a guessed uid: its own key is uid-less.
        new_key = message_key({"role": "assistant", "content": "Да."}, None, SCHEME)
        assert new_key in sent_after
        assert new_key != old_key
    finally:
        _shutdown(eng)


def test_t6_e2e_changed_content_of_confirmed_uid_message_still_drifts(tmp_path):
    db = tmp_path / "t6.db"
    clock = Clock()
    eng = _engine(db, clock)
    host, conv = [], []
    try:
        _warm_cycle(eng, clock, host, conv)
        old_reply = _absorb_old_reply(eng, clock, host, conv)
        old_key = message_key(old_reply, "aX", SCHEME)
        assert old_key in eng.sawtooth.cycle["progress"]["sent_keys"]
        cid_before = eng.sawtooth.cycle["cycle_id"]

        # Host rewrites the frozen reply content; the saved uid must not mask it.
        old_reply["content"] = "Нет."
        host.append({"role": "user", "content": "Абрикос?"})
        conv.append({"role": "user", "content": "Абрикос?", "message_uid": "uZ",
                     "timestamp": "2026-12-28T00:00:06Z"})
        clock.t += 30
        _select(eng, host, conv)

        last = _calls(eng)[-1]
        assert last.get("call_mode") == "sawtooth_rebuild"
        assert last.get("reason") == "host_drift"
        assert eng.sawtooth.cycle["cycle_id"] == cid_before + 1
    finally:
        _shutdown(eng)

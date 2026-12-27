"""SPEC-WEFTCTX-06 REQ-06-02 / AC-06-02: message-identity regressions T2/T3/T8.

Residual bug (repro 2026-12-26-weftctx05-repro-a-residual-exec): sawtooth bound
`message_uid` from `conversation` ONLY when `len(conversation) == len(host_messages)`,
and positionally otherwise. Any length divergence (merged conversation rows, a
system line inside host_messages) dropped ALL uids, so the uid prefix of every
`message_key` changed on an unchanged model series -> false `host_drift` rebuild
(sawtooth sawtooth). Equal lengths with shifted uids silently bound WRONG uids.

Fix under test: uid binding by IDENTITY, never by length/position —
1. a trustworthy host-message `message_uid` (str, non-empty) is used directly;
2. otherwise the message is matched against `conversation` by a durable
   signature (role + canonical content, uid-tracking metadata excluded);
3. ambiguous or absent match -> None (never a borrowed uid); the resulting
   prefix mismatch is a legitimate rebuild with an explicit reason.

Controls T1/T4/T5/T7 (from the same repro matrix) are kept: identical lists are
stable, a real content change is still detected (first_diff_offset), append-only
keeps the old prefix, and a changed system prompt still drifts on head_hash.

Harness: minimal engine/config/store stubs + preset cycle + stubbed `_rebuild`
(spy on `validate_cycle_prefix` delegating to the real function) — the assertions
are about the computed KEYS and the `host_drift` branch, not about the absence
of an exception. Dialogue content is synthetic (apples/pears/colors); UIDs A1..A6
are artificial. Grounding: repro_tests/test_repro_residual_t.py from
artifacts/orchestrator/2026-12-26-weftctx05-repro-a-residual-exec.
"""
from __future__ import annotations

import json

import pytest

from weftctx_plugin.weftctx import composition
from weftctx_plugin.weftctx import sawtooth as sawtooth_mod
from weftctx_plugin.weftctx.sawtooth import (
    IdentityFormat, LayoutFormat, SawtoothAssembler, message_key,
)

SCHEME = int(IdentityFormat.HERMES_NATIVE)  # native path + trusted uids (repro schema)
SESSION = "identity-binding-session"
SYS = "Ответ краткий."
SYS_T7 = "Ответ подробный."
TOK_PER_MSG = 2000  # stub: count_message_tokens -> const (overflow path is deterministic)

# --- synthetic data -----------------------------------------------------------

# Base unchanged model series (5 messages) WITH host-side uids: Hermes assigns
# `message_uid` on request messages (core._bind_native_turn reads them).
H = [
    {"role": "user", "content": "Сколько яблок на ветке?"},
    {"role": "user", "content": "А какого они цвета?"},
    {"role": "assistant", "content": "Три яблока: красные, зелёные и жёлтое."},
    {"role": "user", "content": "А груш сколько?"},
    {"role": "assistant", "content": "Одна груша."},
]
UIDS = ["A1", "A2", "A3", "A4", "A5"]


def host_of(msgs, uids=UIDS):
    """Host request messages carrying their own durable uids."""
    return [dict(m, message_uid=u) for m, u in zip(msgs, uids)]


def conv_of(msgs, uids=UIDS):
    """WeftCtx conversation record rows carrying uids (no host-side uid field)."""
    return [dict(m, message_uid=u) for m, u in zip(msgs, uids)]


def merge_users(msgs):
    """T2 transform: adjacent user rows merged into one (first uid kept, absorbed
    uids recorded — the production absorb shape, core.py `_absorbed_message_uids`)."""
    out = []
    for m in msgs:
        if out and out[-1]["role"] == "user" and m["role"] == "user":
            absorbed = out[-1].get("_absorbed_message_uids") or []
            out[-1] = dict(out[-1],
                           content=out[-1]["content"] + " " + m["content"],
                           _absorbed_message_uids=absorbed + [m.get("message_uid")])
        else:
            out.append(dict(m))
    return out


HOST = host_of(H)                                  # host request: 5 rows, own uids
HOST_KEYS = [message_key(HOST[i], UIDS[i], SCHEME) for i in range(len(H))]


def head_hash_of(system_prompt, request_prefix):
    """Replica of the sawtooth head_hash formula (system message + prefix)."""
    system_msg = {"role": "system", "content": system_prompt} if system_prompt is not None else None
    return composition._sha(json.dumps([system_msg, request_prefix], ensure_ascii=False, sort_keys=True))


# --- stubs --------------------------------------------------------------------

class _StubConfig:
    _VALUES = {
        "assembly_context_window_tokens": 10_000,
        "assembly_high_watermark_tokens": 5_000,
        "assembly_low_watermark_tokens": 1_000,
        "assembly_hard_max_tokens": 8_000,
        "assembly_low_watermark_ratio": 0.2,
        "assembly_hard_max_ratio": 0.8,
        "assembly_token_calibration": False,
        "layout_tail_state": False,
        "assembly_idle_min_savings_ratio": 0.5,
        "assembly_cache_cold_after_seconds": 60,
        "assembly_resume_rebuild": "cold_cache_only",
    }

    def get(self, key, default=None):
        return self._VALUES.get(key, default)


class _StubPromptBuilder:
    def count_message_tokens(self, message):
        return TOK_PER_MSG


class _StubStore:
    def load_latest_assembly_cycle(self, sid):
        raise AssertionError("store must not be touched (cycle preset)")

    def load_message_overrides(self, sid, cid):
        raise AssertionError("store must not be touched (cycle preset)")

    def update_assembly_progress(self, *a, **kw):
        raise AssertionError("store must not be written")


class _StubEngine:
    def __init__(self):
        self.config = _StubConfig()
        self.context_length = 10_000
        self._request_window_tokens = 0
        self._budget_tokens = 0
        self.prompt_builder = _StubPromptBuilder()
        self.session_id = SESSION
        self.store = _StubStore()

    def _identity_key_scheme(self):
        return SCHEME


def build_asm(anchor_key, sent_keys, head_hash):
    """SawtoothAssembler with a preset cycle (no DB) and stubbed `_rebuild`;
    `validate_cycle_prefix` is spied on, delegating to the real function."""
    asm = SawtoothAssembler(_StubEngine(), clock=lambda: 1_000_000.0)
    asm.cycle = {
        "session_id": SESSION,
        "cycle_id": 1,
        "snapshot": {
            "anchor_key": anchor_key,
            "head_hash": head_hash,
            "key_scheme": SCHEME,
            "layout_format": int(LayoutFormat.OLD),
            "p0": {"role": "system", "content": SYS},
            "base_tokens": 0,
        },
        "progress": {"sent_keys": list(sent_keys), "last_call_at": 0, "calls": 1,
                     "calibration": 1.0},
    }
    captured = {"rebuild": None, "validate": None}

    def fake_rebuild(reason, host_messages, keys, system_prompt, request_prefix,
                     head_hash_, current_user_message, marks, now, detail=None):
        captured["rebuild"] = {"reason": reason, "keys": list(keys),
                               "head_hash": head_hash_, "detail": detail}
        return "REBUILD_SENTINEL"

    asm._rebuild = fake_rebuild
    real_validate = sawtooth_mod.validate_cycle_prefix

    def spy_validate(anchor, sent, keys, revision=None):
        result = real_validate(anchor, sent, keys, revision)
        captured["validate"] = {"anchor": anchor, "sent": list(sent), "keys": list(keys),
                                "result": result}
        return result

    return asm, captured, spy_validate


def run_select(asm, captured, spy, monkeypatch, *, host_messages, conversation,
               system_prompt=SYS):
    monkeypatch.setattr(sawtooth_mod, "validate_cycle_prefix", spy)
    return asm.select(host_messages=host_messages, conversation=conversation,
                      request_prefix=[], system_prompt=system_prompt,
                      current_user_message="?", native_request_path=True)


def uid_count(keys):
    return sum(1 for k in keys if not k.startswith(":"))


def diff_positions(keys_a, keys_b):
    return [i for i, (a, b) in enumerate(zip(keys_a, keys_b)) if a != b]


# --- T1 control: identical lists -> keys stable, no drift ----------------------

def test_t1_identical_lists_keys_stable(monkeypatch):
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=HOST, conversation=conv_of(H))
    keys = cap["validate"]["keys"]
    assert keys == HOST_KEYS
    assert uid_count(keys) == 5
    assert cap["validate"]["result"][0] is True
    assert cap["rebuild"] is None or cap["rebuild"]["reason"] != "host_drift"


# --- T2 regression: merged conversation rows (4) vs unchanged host (5) --------

def test_t2_merge_conversation_keeps_host_keys(monkeypatch):
    conv = merge_users(conv_of(H))  # 4 rows != 5 host rows
    assert len(conv) == 4 and len(HOST) == 5
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=HOST, conversation=conv)
    keys = cap["validate"]["keys"]
    assert keys == HOST_KEYS, \
        "T2: unchanged model series must keep its keys despite a divergent conversation"
    assert uid_count(keys) == 5, "T2: no uid may be lost on the host-side uids"
    assert cap["validate"]["result"][0] is True, "T2: sent prefix must stay valid"
    assert cap["rebuild"] is None or cap["rebuild"]["reason"] != "host_drift", \
        "T2: no false host_drift on an unchanged model series"


# --- T3 regression: equal lengths, conversation uids on foreign positions -----

def test_t3_same_length_wrong_conv_positions_do_not_move_keys(monkeypatch):
    perm = [2, 3, 4, 0, 1]  # conversation uids shifted by 2 positions
    conv = conv_of(H, [UIDS[perm[i]] for i in range(len(H))])
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=HOST, conversation=conv)
    keys = cap["validate"]["keys"]
    assert keys == HOST_KEYS, \
        "T3: host-message uids must win over conversation position; no borrowed uid"
    assert diff_positions(keys, HOST_KEYS) == []
    assert cap["validate"]["result"][0] is True
    assert cap["rebuild"] is None or cap["rebuild"]["reason"] != "host_drift"


# --- T4 control: a real content change is still detected ----------------------

def test_t4_real_content_change_detected(monkeypatch):
    h2 = host_of(H)
    h2[1] = dict(h2[1], content="А груша какого цвета?")
    conv = conv_of(H)  # conversation still holds the OLD text (host rewrote history)
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=h2, conversation=conv)
    keys = cap["validate"]["keys"]
    assert uid_count(keys) == 5
    assert diff_positions(keys, HOST_KEYS) == [1], "T4: exactly the changed message"
    assert cap["validate"]["result"] == (False, 0, 1), "T4: first_diff_offset=1"
    assert cap["rebuild"] is not None and cap["rebuild"]["reason"] == "host_drift"


# --- T5 control: append-only keeps the old prefix -----------------------------

def test_t5_append_keeps_old_prefix_keys(monkeypatch):
    h6 = host_of(H + [{"role": "user", "content": "Спасибо за объяснение."}],
                UIDS + ["A6"])
    conv = conv_of(H + [{"role": "user", "content": "Спасибо за объяснение."}],
                   UIDS + ["A6"])
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=h6, conversation=conv)
    keys = cap["validate"]["keys"]
    assert keys[:5] == HOST_KEYS
    assert keys[5] not in HOST_KEYS and keys[5].startswith("A6:")
    assert cap["validate"]["result"][0] is True
    assert cap["rebuild"] is None or cap["rebuild"]["reason"] != "host_drift"


# --- T7 control: changed system prompt still drifts on head_hash --------------

def test_t7_system_prompt_change_drifts_head_hash(monkeypatch):
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=HOST, conversation=conv_of(H),
               system_prompt=SYS_T7)
    assert cap["rebuild"] is not None and cap["rebuild"]["reason"] == "host_drift"
    assert cap["rebuild"]["detail"] == {"what": "system_or_prefix_changed"}


# --- T8 regression: system line inside host_messages (5 conv / 6 host) --------

def test_t8_system_line_in_host_keeps_model_keys(monkeypatch):
    host6 = [{"role": "system", "content": "host-side system line"}] + host_of(H)
    conv = conv_of(H)  # conversation record has no system row -> 5 != 6
    hh = head_hash_of(SYS, [])
    asm, cap, spy = build_asm(HOST_KEYS[0], HOST_KEYS, hh)
    run_select(asm, cap, spy, monkeypatch, host_messages=host6, conversation=conv)
    keys = cap["validate"]["keys"]
    assert keys[1:] == HOST_KEYS, \
        "T8: the unchanged model series must keep its keys despite a system row"
    assert uid_count(keys[1:]) == 5
    assert keys[0].startswith(":"), "T8: the system row itself carries no uid"
    assert cap["validate"]["result"][0] is True, "T8: sent prefix must stay valid"
    assert cap["rebuild"] is None or cap["rebuild"]["reason"] != "host_drift", \
        "T8: no false host_drift when only the host list shape diverged"


# --- identity fallback (host message without its own uid) ---------------------

def test_fallback_binds_unique_conversation_identity():
    index = sawtooth_mod._index_conversation_uids(conv_of(H))
    bound = sawtooth_mod.bind_message_uid(dict(H[2]), index)  # assistant, no uid field
    assert bound == "A3"


def test_fallback_ignores_uid_tracking_metadata():
    conv = conv_of(H)
    conv[0] = dict(conv[0], _absorbed_message_uids=["A2"])  # absorb metadata on a conv row
    index = sawtooth_mod._index_conversation_uids(conv)
    # same content+role on the host side still matches despite the metadata field
    assert sawtooth_mod.bind_message_uid(dict(H[0]), index) == "A1"


def test_fallback_ambiguous_identity_binds_none():
    conv = conv_of(H)
    dup = dict(conv[0], message_uid="A9")  # same role+content, DIFFERENT uid
    index = sawtooth_mod._index_conversation_uids(conv + [dup])
    assert sawtooth_mod.bind_message_uid(dict(H[0]), index) is None, \
        "ambiguous identity must NOT silently pick one of the uids"


def test_fallback_missing_identity_binds_none():
    index = sawtooth_mod._index_conversation_uids(conv_of(H))
    assert sawtooth_mod.bind_message_uid(
        {"role": "user", "content": "совсем другой текст"}, index) is None


def test_fallback_untrusted_host_uid_falls_through():
    index = sawtooth_mod._index_conversation_uids(conv_of(H))
    # non-str / empty host uid is not trustworthy -> identity fallback decides
    assert sawtooth_mod.bind_message_uid(
        dict(H[1], message_uid=42), index) == "A2"
    assert sawtooth_mod.bind_message_uid(
        dict(H[1], message_uid=""), index) == "A2"


def test_host_uid_wins_over_conversation_identity():
    index = sawtooth_mod._index_conversation_uids(
        conv_of(H, [UIDS[perm] for perm in (2, 3, 4, 0, 1)]))
    # conv says A3 for this content, but the host message carries its own A1
    assert sawtooth_mod.bind_message_uid(dict(H[0], message_uid="A1"), index) == "A1"
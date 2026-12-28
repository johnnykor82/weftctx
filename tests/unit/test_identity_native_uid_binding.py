"""WEFTCTX-06 host_drift fix: message_uid binding in the LIVE native request path.

Diagnosis (artifacts/orchestrator/2026-12-27-weftctx06-hostdrift-diag1, Q4.2/Q4.5):
in the live native path `bind_message_uid` NEVER binds — the request-form messages
carry no `message_uid` (persistence fields are stripped before the plugin sees
them), and the old `_identity_signature` hashed the FULL message minus uid fields,
so the request form (no timestamp/display_metadata/api_content/persistence fields,
`content` substituted from the `api_content` sidecar) never matched the restored
conversation row's signature. Lost uids disabled the v2 transport projection in
`message_key`, so any restore-time field reshuffle changed the digest -> false
`host_drift` rebuild on the first turn after every restore.

Fix under test: the identity signature is a SEMANTIC kernel shared by both live
forms (role + canonical content/tool_calls/tool_call_id/name; persistence and
transport fields excluded), and the conversation index registers each uid row
under BOTH its own `content` and its `api_content` substitution form.

Controls kept: a real content change still changes the key; identical messages
with different uids stay ambiguous -> None (never a borrowed uid).
"""
from __future__ import annotations

import pytest

from weftctx_plugin.weftctx.sawtooth import (
    IdentityFormat, message_key,
)
from weftctx_plugin.weftctx import sawtooth as sawtooth_mod
from weftctx_plugin.weftctx.sawtooth import (
    _index_conversation_uids, bind_message_uid, validate_cycle_prefix,
)

SCHEME = int(IdentityFormat.HERMES_NATIVE)
SCHEMES = (SCHEME, int(IdentityFormat.HERMES_NATIVE_MODEL))  # v2 + digest v3 (REQ-09-02)

API_USER_CONTENT = ("[Sun 27.12.2026 15:12 MSK] оставляем как есть\n\n"
                    "<memory-context>\nrecall block\n</memory-context>")
RAW_USER_CONTENT = "оставляем как есть"

# Restored conversation row (durable form: persistence fields + api_content sidecar).
CONV_USER_ROW = {
    "role": "user",
    "content": RAW_USER_CONTENT,
    "api_content": API_USER_CONTENT,
    "message_uid": "U1",
    "timestamp": "2026-12-26T09:12:39Z",
    "display_kind": "text",
    "display_metadata": {"hindsight": "block"},
    "platform_message_id": "pm-155168",
}
# Live request form (what the native path actually hands to select(): persistence
# fields stripped, api_content substituted into content, no message_uid).
REQUEST_USER = {
    "role": "user",
    "content": API_USER_CONTENT,
}

CONV_TOOL_ROW = {
    "role": "tool",
    "content": "ok",
    "tool_call_id": "tc-1",
    "tool_name": "bash",
    "message_uid": "T1",
    "timestamp": "2026-12-26T09:12:41Z",
    "display_metadata": {},
}
REQUEST_TOOL = {
    "role": "tool",
    "content": "ok",
    "tool_call_id": "tc-1",
    "tool_name": "bash",
}

CONV_ASSISTANT_ROW = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call-1", "type": "function",
                    "function": {"name": "bash", "arguments": "{}"}}],
    "message_uid": "A1",
    "timestamp": "2026-12-26T09:12:40Z",
    "finish_reason": "tool_calls",
}
REQUEST_ASSISTANT = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call-1", "type": "function",
                    "function": {"name": "bash", "arguments": "{}"}}],
}


# --- the live case: api_content substitution must still bind ------------------

def test_live_api_content_case_binds_uid():
    index = _index_conversation_uids([CONV_USER_ROW])
    assert bind_message_uid(REQUEST_USER, index) == "U1", \
        "request form (content = api_content, no persistence fields) must bind the row uid"


def test_live_tool_row_binds_uid():
    index = _index_conversation_uids([CONV_TOOL_ROW])
    assert bind_message_uid(REQUEST_TOOL, index) == "T1"


def test_live_assistant_tool_calls_binds_uid():
    index = _index_conversation_uids([CONV_ASSISTANT_ROW])
    assert bind_message_uid(REQUEST_ASSISTANT, index) == "A1"


def test_own_uid_still_wins():
    index = _index_conversation_uids([CONV_USER_ROW])
    assert bind_message_uid(dict(REQUEST_USER, message_uid="Z9"), index) == "Z9"


# --- two turns + restore: keys keep their uid prefix, no host_drift -----------

@pytest.mark.parametrize("scheme", SCHEMES)
def test_keys_stable_across_restore_and_prefix_valid(scheme):
    conv = [CONV_USER_ROW, CONV_ASSISTANT_ROW, CONV_TOOL_ROW]
    index = _index_conversation_uids(conv)

    def keys_for(msgs):
        return [message_key(m, bind_message_uid(m, index), scheme) for m in msgs]

    turn1 = [REQUEST_USER, REQUEST_ASSISTANT, REQUEST_TOOL]
    keys_before = keys_for(turn1)
    assert all(k.split(":", 1)[0] for k in keys_before), \
        "every key must carry its uid prefix (no more ':digest' keys)"
    assert keys_before[0].startswith("U1:")
    assert keys_before[1].startswith("A1:")
    assert keys_before[2].startswith("T1:")

    # "restore": the host rebuilds the request form from the restored rows —
    # persistence fields stripped, api_content substituted into content.
    rebuilt = []
    for row in conv:
        msg = {k: v for k, v in row.items()
               if k not in ("message_uid", "timestamp", "display_kind",
                            "display_metadata", "platform_message_id",
                            "finish_reason", "api_content")}
        if isinstance(row.get("api_content"), str) and row["api_content"]:
            msg["content"] = row["api_content"]
        rebuilt.append(msg)
    keys_after = keys_for(rebuilt)

    assert keys_after == keys_before, \
        "keys rebuilt from restored rows must equal the pre-restore keys"
    valid, _start, _first = validate_cycle_prefix(keys_before[0], keys_before, keys_after)
    assert valid is True, "sent prefix must stay valid across restore (no host_drift)"


# --- controls ------------------------------------------------------------------

def test_real_content_change_changes_key():
    index = _index_conversation_uids([CONV_USER_ROW])
    changed = dict(REQUEST_USER, content=API_USER_CONTENT + " и ещё одно слово")
    assert bind_message_uid(changed, index) is None, \
        "a rewritten message must not borrow the old row's uid"
    assert message_key(changed, None, SCHEME) != message_key(REQUEST_USER, "U1", SCHEME)


def test_identical_messages_different_uids_stay_ambiguous():
    twin = dict(CONV_USER_ROW, message_uid="U2")  # same content+role, DIFFERENT uid
    index = _index_conversation_uids([CONV_USER_ROW, twin])
    assert bind_message_uid(REQUEST_USER, index) is None, \
        "ambiguous identity must NOT silently pick one of the uids"
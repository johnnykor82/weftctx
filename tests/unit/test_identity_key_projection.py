"""SPEC-WEFTCTX-05 A-1: identity-key stability across transport-only fields.

Proves the message_key identity projection excludes provably transport-only
delivery-bookkeeping fields (platform_message_id / message_id) so a message's
identity key is stable across replay, while real semantic drift is NOT hidden.
Grounding: Hermes agent/transports/chat_completions.py:37-45.
"""
from weftctx.sawtooth import message_key, _identity_projection, _IDENTITY_TRANSPORT_ONLY_FIELDS


def test_allowlist_is_minimal_proven_transport_only():
    # platform_message_id + message_id: delivery bookkeeping, never model input
    # (Hermes chat_completions.py:37-45). Minimal proven set; no other fields excluded.
    assert _IDENTITY_TRANSPORT_ONLY_FIELDS == frozenset({"platform_message_id", "message_id"})


def test_projection_fast_path_unchanged_without_transport_fields():
    msg = {"role": "user", "content": "hi", "_db_persisted": True}
    # fast path: same object -> byte-identical canonical form (and key) vs pre-A-1
    assert _identity_projection(msg) is msg


def test_key_stable_across_platform_message_id_presence():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    with_pmid = dict(base, platform_message_id="pm-123")
    # 69-case fix: platform_message_id present vs absent -> same identity key
    assert message_key(with_pmid, "uid1") == message_key(base, "uid1")


def test_key_stable_across_message_id_replay_alias():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    with_mid = dict(base, message_id="pm-123")  # replay alias of platform_message_id
    assert message_key(with_mid, "uid1") == message_key(base, "uid1")
    # present-pmid == replay-mid (same logical message, two delivery representations)
    assert message_key(dict(base, platform_message_id="pm-123"), "uid1") == \
           message_key(dict(base, message_id="pm-123"), "uid1")


def test_real_semantic_drift_not_hidden():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    k0 = message_key(base, "uid1")
    # content change -> different key (real drift still detected, REQ-05-02)
    assert message_key(dict(base, content="changed"), "uid1") != k0
    # role change -> different key
    assert message_key(dict(base, role="assistant"), "uid1") != k0
    # tool-related field NOT in the minimal allowlist -> still affects key
    assert message_key(dict(base, tool_name="x"), "uid1") != k0
    # transport field does NOT change the key
    assert message_key(dict(base, platform_message_id="pm-9"), "uid1") == k0
    assert message_key(dict(base, message_id="pm-9"), "uid1") == k0


def test_uid_part_of_key_unchanged():
    base = {"role": "user", "content": "hello"}
    # uid is a separate component; different uid -> different key even with same content
    assert message_key(base, "uidA") != message_key(base, "uidB")
    assert message_key(base, None).startswith(":")

"""SPEC-WEFTCTX-05 A-1 (rev per Astra review): identity-key stability + collision guards.

The transport-only projection (allowlist: platform_message_id, message_id) is applied
ONLY when the host supplied a trustworthy non-empty UID. Without it, the conservative
legacy hash is used so two identical deliveries differing only in platform_message_id
do NOT collapse onto one key/override (false reuse). Real semantic drift is never hidden.
Grounding: Hermes agent/transports/chat_completions.py:37-45; engine _bind_native_turn
trust rule (distinct durable UID proves a new occurrence; equal text alone cannot).
"""
import hashlib

from weftctx import composition
from weftctx.sawtooth import message_key, _identity_projection, _IDENTITY_TRANSPORT_ONLY_FIELDS


def test_allowlist_is_minimal_proven_transport_only():
    # platform_message_id + message_id: delivery bookkeeping, never model input
    # (Hermes chat_completions.py:37-45). Minimal proven set; no other fields excluded.
    assert _IDENTITY_TRANSPORT_ONLY_FIELDS == frozenset({"platform_message_id", "message_id"})


def test_projection_fast_path_unchanged_without_transport_fields():
    msg = {"role": "user", "content": "hi", "_db_persisted": True}
    # fast path: same object -> byte-identical canonical form (and key) vs pre-A-1
    assert _identity_projection(msg) is msg


def test_generic_host_semantic_identity_unchanged_no_regression():
    # A host that does NOT supply platform_message_id/message_id keeps the exact
    # pre-A-1 semantic hash (generic default key semantics; no regression, no rebuild).
    msg = {"role": "user", "content": "hello", "tool_name": "x"}
    expected = "u1:" + hashlib.sha256(
        composition.canonical_message(msg).encode("utf-8")).hexdigest()[:20]
    assert message_key(msg, "u1") == expected


def test_key_stable_across_platform_message_id_presence_with_trusted_uid():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    with_pmid = dict(base, platform_message_id="pm-123")
    # 69-case fix (trusted uid present): platform_message_id present vs absent -> same key
    assert message_key(with_pmid, "uid1") == message_key(base, "uid1")


def test_key_stable_across_message_id_replay_alias():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    with_mid = dict(base, message_id="pm-123")  # replay alias of platform_message_id
    assert message_key(with_mid, "uid1") == message_key(base, "uid1")
    # present-pmid == replay-mid under the same trusted uid (same logical message)
    assert message_key(dict(base, platform_message_id="pm-123"), "uid1") == \
           message_key(dict(base, message_id="pm-123"), "uid1")


def test_no_collision_without_trusted_uid():
    # Astra review issue 2: uid None/empty -> conservative legacy hash; two identical
    # deliveries differing only in platform_message_id must NOT collapse to one key.
    base = {"role": "user", "content": "hello"}
    d1 = dict(base, platform_message_id="pm-1")
    d2 = dict(base, platform_message_id="pm-2")
    assert message_key(d1, None) != message_key(d2, None)   # no false reuse (uid None)
    assert message_key(d1, "") != message_key(d2, "")       # empty uid also conservative
    # truly identical delivery (same pmid) with no uid -> same key (acceptable)
    assert message_key(dict(base, platform_message_id="pm-1"), None) == message_key(d1, None)
    # with a trusted uid, transport-field variance collapses (69-case fix)
    assert message_key(d1, "u1") == message_key(d2, "u1")


def test_distinct_trusted_uids_differ():
    base = {"role": "user", "content": "hello", "platform_message_id": "pm-1"}
    # same content+pmid, different trusted uid -> different key (uid disambiguates)
    assert message_key(base, "u1") != message_key(base, "u2")


def test_real_semantic_drift_not_hidden():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    k0 = message_key(base, "uid1")
    assert message_key(dict(base, content="changed"), "uid1") != k0   # content
    assert message_key(dict(base, role="assistant"), "uid1") != k0    # role
    assert message_key(dict(base, tool_name="x"), "uid1") != k0       # tool_name (not allowlisted)
    # transport field does NOT change the key (only with trusted uid)
    assert message_key(dict(base, platform_message_id="pm-9"), "uid1") == k0
    assert message_key(dict(base, message_id="pm-9"), "uid1") == k0


def test_nested_content_and_tool_call_ids_retained():
    # projection excludes ONLY top-level transport fields; nested content/tool_call
    # structure is semantic identity and must be retained (changing it -> different key).
    base = {"role": "assistant", "content": [
        {"type": "tool_call", "id": "call_1", "function": {"name": "f", "arguments": "{}"}}]}
    changed = {"role": "assistant", "content": [
        {"type": "tool_call", "id": "call_2", "function": {"name": "f", "arguments": "{}"}}]}
    k0 = message_key(base, "u1")
    assert message_key(changed, "u1") != k0
    # top-level transport field still excluded even with nested content present
    assert message_key(dict(base, platform_message_id="pm-9"), "u1") == k0


def test_uid_part_of_key():
    base = {"role": "user", "content": "hello"}
    assert message_key(base, "uidA") != message_key(base, "uidB")
    assert message_key(base, None).startswith(":")

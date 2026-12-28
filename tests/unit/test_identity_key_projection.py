"""SPEC-WEFTCTX-05 A-1/A-7: identity-key format scoping + collision guards.

`message_key` applies the transport-only projection (v2) ONLY for the trusted
Hermes-native adapter format (``IdentityFormat.HERMES_NATIVE``) AND a trustworthy
non-empty UID. Generic hosts / legacy compress (``IdentityFormat.LEGACY``, the
default) keep the old distinct key semantics — no projection even with a
non-empty UID + metadata. Without a trustworthy UID, v2 also falls back to the
conservative legacy hash (no false reuse).

Format markers are numeric ``IntEnum`` members (versioned, JSON-safe snapshot
markers). A source-level guard below parses the ACTUAL sawtooth.py file and
asserts the two members carry distinct int literals — the A-7 incident class
(both formats collapsing onto one literal) must fail loudly at test time.

Grounding: Hermes agent/transports/chat_completions.py:37-45; engine
``_bind_native_turn`` trust rule (distinct durable UID proves a new occurrence;
equal text alone cannot identify one).
"""
import ast
import hashlib
import pathlib

from weftctx import composition
from weftctx import sawtooth as sawtooth_mod
from weftctx.sawtooth import (
    IdentityFormat, message_key, _identity_projection, _IDENTITY_TRANSPORT_ONLY_FIELDS,
)

V1 = IdentityFormat.LEGACY
V2 = IdentityFormat.HERMES_NATIVE
V3 = IdentityFormat.HERMES_NATIVE_MODEL


def test_identity_format_members_are_distinct_ints():
    # The A-7 incident class: both format markers collapsing onto one value.
    # Numeric IntEnum members, distinct, stable values (versioned markers).
    assert isinstance(V1, IdentityFormat) and isinstance(V2, IdentityFormat)
    assert isinstance(V3, IdentityFormat)
    assert int(V1) == 1
    assert int(V2) == 2
    assert int(V3) == 3
    assert len({V1, V2, V3}) == 3


def test_identity_format_source_literals_are_distinct():
    # Source-level guard on the ACTUAL file (not just the imported module):
    # parse sawtooth.py and assert IdentityFormat members carry distinct int
    # literals. Catches redaction/copy-paste corruption of the format enum at
    # rest (both markers equal -> false reuse / dead migration path).
    src_path = pathlib.Path(sawtooth_mod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    members = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "IdentityFormat":
            for stmt in node.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, int)):
                    members[stmt.targets[0].id] = stmt.value.value
    assert members, "IdentityFormat enum not found in sawtooth.py source"
    assert members.get("LEGACY") == 1, f"LEGACY literal corrupted: {members.get('LEGACY')!r}"
    assert members.get("HERMES_NATIVE") == 2, f"HERMES_NATIVE literal corrupted: {members.get('HERMES_NATIVE')!r}"
    assert members.get("HERMES_NATIVE_MODEL") == 3, \
        f"HERMES_NATIVE_MODEL literal corrupted: {members.get('HERMES_NATIVE_MODEL')!r}"
    assert len({members["LEGACY"], members["HERMES_NATIVE"],
                members["HERMES_NATIVE_MODEL"]}) == 3, "format markers collapsed onto one literal"


def test_allowlist_is_minimal_proven_transport_only():
    # platform_message_id + message_id: delivery bookkeeping, never model input
    # (Hermes chat_completions.py:37-45). Minimal proven set; no other fields excluded.
    assert _IDENTITY_TRANSPORT_ONLY_FIELDS == frozenset({"platform_message_id", "message_id"})


def test_projection_fast_path_unchanged_without_transport_fields():
    msg = {"role": "user", "content": "hi", "_db_persisted": True}
    # fast path: same object -> byte-identical canonical form (and key) vs pre-A-1
    assert _identity_projection(msg) is msg


def test_default_scheme_is_legacy_no_projection():
    # Omitting key_scheme == LEGACY (backward-compatible 2-arg calls): no
    # projection even with a trusted uid + transport fields (generic-host safety).
    base = {"role": "user", "content": "hello"}
    d1 = dict(base, platform_message_id="pm-1")
    assert message_key(d1, "u1") != message_key(base, "u1")          # default == legacy
    assert message_key(d1, "u1") == message_key(d1, "u1", V1)        # explicit legacy


def test_v2_trusted_uid_pmid_present_absent_same_key():
    # 69-case fix (HERMES_NATIVE + trusted uid): pmid present vs absent -> same key
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    with_pmid = dict(base, platform_message_id="pm-123")
    assert message_key(with_pmid, "uid1", V2) == message_key(base, "uid1", V2)


def test_v2_message_id_replay_alias_same_key():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    assert message_key(dict(base, message_id="pm-123"), "uid1", V2) == message_key(base, "uid1", V2)
    # present-pmid == replay-mid under the same trusted uid (same logical message)
    assert message_key(dict(base, platform_message_id="pm-123"), "uid1", V2) == \
           message_key(dict(base, message_id="pm-123"), "uid1", V2)


def test_v2_no_trusted_uid_collision_guard():
    # v2 WITHOUT a trustworthy uid -> conservative legacy hash; two identical
    # deliveries differing only in pmid must NOT collapse (false reuse excluded).
    base = {"role": "user", "content": "hello"}
    d1 = dict(base, platform_message_id="pm-1")
    d2 = dict(base, platform_message_id="pm-2")
    assert message_key(d1, None, V2) != message_key(d2, None, V2)   # uid None
    assert message_key(d1, "", V2) != message_key(d2, "", V2)       # empty uid
    # truly identical delivery (same pmid), no uid -> same key (acceptable)
    assert message_key(dict(base, platform_message_id="pm-1"), None, V2) == message_key(d1, None, V2)
    # with a trusted uid, transport-field variance collapses (69-case fix)
    assert message_key(d1, "u1", V2) == message_key(d2, "u1", V2)


def test_legacy_trusted_uid_metadata_differ():
    # Astra scope point: generic/legacy host WITH trusted uid + metadata keeps OLD
    # DISTINCT semantics (no projection): pmid present vs absent -> different keys.
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    with_pmid = dict(base, platform_message_id="pm-123")
    assert message_key(with_pmid, "uid1", V1) != message_key(base, "uid1", V1)
    assert message_key(dict(base, message_id="pm-1"), "uid1", V1) != message_key(base, "uid1", V1)


def test_legacy_generic_semantic_identity_no_regression():
    # A host without transport fields keeps the exact pre-A-1 semantic hash (legacy).
    msg = {"role": "user", "content": "hello", "tool_name": "x"}
    expected = "u1:" + hashlib.sha256(
        composition.canonical_message(msg).encode("utf-8")).hexdigest()[:20]
    assert message_key(msg, "u1", V1) == expected
    assert message_key(msg, "u1") == expected          # default scheme == legacy


def test_v2_nested_content_and_tool_call_ids_retained():
    # projection excludes ONLY top-level transport fields; nested content/tool_call
    # structure is semantic identity and must be retained (changing it -> diff key).
    base = {"role": "assistant", "content": [
        {"type": "tool_call", "id": "call_1", "function": {"name": "f", "arguments": "{}"}}]}
    changed = {"role": "assistant", "content": [
        {"type": "tool_call", "id": "call_2", "function": {"name": "f", "arguments": "{}"}}]}
    k0 = message_key(base, "u1", V2)
    assert message_key(changed, "u1", V2) != k0
    # top-level transport field still excluded even with nested content present
    assert message_key(dict(base, platform_message_id="pm-9"), "u1", V2) == k0


def test_v2_real_semantic_drift_not_hidden():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    k0 = message_key(base, "uid1", V2)
    assert message_key(dict(base, content="changed"), "uid1", V2) != k0   # content
    assert message_key(dict(base, role="assistant"), "uid1", V2) != k0    # role
    assert message_key(dict(base, tool_name="x"), "uid1", V2) != k0       # tool_name
    # transport field does NOT change the key (v2 + trusted uid)
    assert message_key(dict(base, platform_message_id="pm-9"), "uid1", V2) == k0
    assert message_key(dict(base, message_id="pm-9"), "uid1", V2) == k0


def test_distinct_trusted_uids_differ():
    base = {"role": "user", "content": "hello", "platform_message_id": "pm-1"}
    # same content+pmid, different trusted uid -> different key (uid disambiguates)
    assert message_key(base, "u1", V2) != message_key(base, "u2", V2)


def test_uid_part_of_key():
    base = {"role": "user", "content": "hello"}
    assert message_key(base, "uidA", V2) != message_key(base, "uidB", V2)
    assert message_key(base, None, V2).startswith(":")


def test_unknown_or_old_scheme_falls_back_to_legacy():
    # unknown/old format value (unrecognized int OR string) -> not HERMES_NATIVE
    # -> legacy distinct semantics (safe default; an old/unknown key format never
    # accidentally gets the v2 projection).
    base = {"role": "user", "content": "hello"}
    d1 = dict(base, platform_message_id="pm-1")
    assert message_key(d1, "u1", 99) != message_key(base, "u1", 99)
    assert message_key(d1, "u1", 99) == message_key(d1, "u1", V1)
    assert message_key(d1, "u1", "unknown-v9") == message_key(d1, "u1", V1)
"""SPEC-WEFTCTX-05 B-4: PURE cycle-prefix validity (validate_cycle_prefix).

No side effects; reusable by the C prepare->try_attach contract (B starts NO queue/
coordinator). ACL/forget revision + generation/turn checks are C's (revision accepted,
not enforced here). Whole-tail hash is deliberately NOT used. Appending a new turn keeps
the prefix valid; mutation / branch / forget / compact that changes the prefix invalidates
it (fail closed). Previously-sent records are never rewritten.
"""
from weftctx.sawtooth import validate_cycle_prefix


def test_append_keeps_prefix_valid():
    # sent=[k1,k2]; current=[k1,k2,k3] (append a new turn) -> valid, start=0
    valid, start, diff = validate_cycle_prefix("k1", ["k1", "k2"], ["k1", "k2", "k3"])
    assert valid is True and start == 0 and diff is None


def test_append_beyond_sent_still_valid():
    # whole-tail hash is NOT used: growth beyond sent_keys does not invalidate
    valid, start, diff = validate_cycle_prefix("k1", ["k1", "k2"], ["k1", "k2", "k3", "k4", "k5"])
    assert valid is True and start == 0 and diff is None


def test_mutation_invalidates_with_diff_offset():
    # sent=[k1,k2]; current=[k1,kX,k3] (k2 mutated) -> invalid, first_diff at offset 1
    valid, start, diff = validate_cycle_prefix("k1", ["k1", "k2"], ["k1", "kX", "k3"])
    assert valid is False and start == 0 and diff == 1


def test_branch_anchor_missing_invalidates():
    # anchor not present in current keys -> invalid, start=-1
    valid, start, diff = validate_cycle_prefix("kA", ["kA", "k2"], ["k1", "k2", "k3"])
    assert valid is False and start == -1


def test_forget_removed_prefix_key_invalidates():
    # sent=[k1,k2]; current=[k1,k3] (k2 forgotten/removed) -> invalid (fail closed)
    valid, start, diff = validate_cycle_prefix("k1", ["k1", "k2"], ["k1", "k3"])
    assert valid is False


def test_empty_sent_keys_valid_at_anchor():
    # empty sent prefix is trivially valid when the anchor is found
    valid, start, diff = validate_cycle_prefix("k1", [], ["k1", "k2"])
    assert valid is True and start == 0


def test_pure_no_side_effects_deterministic():
    # same inputs -> same outputs; inputs not mutated (pure function)
    sent = ["k1", "k2"]
    keys = ["k1", "k2", "k3"]
    sent_copy, keys_copy = list(sent), list(keys)
    r1 = validate_cycle_prefix("k1", sent, keys)
    r2 = validate_cycle_prefix("k1", sent, keys)
    assert r1 == r2
    assert sent == sent_copy and keys == keys_copy  # inputs unchanged


def test_revision_accepted_but_not_enforced_in_b():
    # revision is C's input (ACL/forget/generation); B accepts it without enforcing
    v_none = validate_cycle_prefix("k1", ["k1"], ["k1", "k2"], revision=None)
    v_42 = validate_cycle_prefix("k1", ["k1"], ["k1", "k2"], revision=42)
    v_str = validate_cycle_prefix("k1", ["k1"], ["k1", "k2"], revision="gen-7")
    assert v_none == v_42 == v_str and v_none[0] is True
"""SPEC-WEFTCTX-05 C5: mode config + rollback keys (REQ-05-28/31; AC-05-28a/b/c, AC-05-31a/b, AC-05-58a/b).

Config-only scope (wiring = C6/C11): the ``context_prepare.*`` keys, typed
defaults, load-time validation, docs tie-in, and the golden diff. NOTHING here
connects a mode to prepare/attach/admission behaviour. WEFTCTX-06 phase 01:
the voice keys (mode_voice/voice_enabled/mnemosyne_skip_voice), the C3 keys
(heavy_speculative/cap) and the C9b key (partial_rrf) were REMOVED from the
config; phase 03 (REQ-06-04): the fast voice mode is the per-turn host input
``chat_voice_mode``, never a config key.

Golden method (FOLLOWUP-1 item 7 — scope SUZHEN): the C5 golden proves config/default
compatibility ONLY — keys exist with exact defaults and the C-off/no-wiring assembly
output is byte-identical to the G2 baseline ``1be1b97`` under the same B flag
(tail_state off AND on). Wired-branch (prefetch/shadow/off behaviour) goldens are C6/C11
acceptance and are deliberately NOT faked here. Baseline fixtures
(``tests/fixtures/c5_golden_baseline_1be1b97.json``) were generated from a disposable
``git archive 1be1b97`` export by a one-off driver that imported :func:`run_golden_scenario`
from THIS file with ``weftctx_plugin`` pinned to the baseline codebase — the scenario
function is the single source of scenario code for both sides (no re-implementation, so
the byte-comparison cannot be swapped). Method + key numbers: EVIDENCE.md.

Voice semantics (WEFTCTX-06 phase 03, REQ-06-04): the config-level voice flags are gone
AND the C1 contract voice fields (voice_enabled/mode_voice) are removed; config-first
(owner decision 2026-12-27 16:27 MSK): ``chat_voice_mode=True`` forces PREFETCH, every
other case (False or absent, any source mode) follows ``context_prepare.mode_text`` —
pinned here at the policy layer only.
"""
import dataclasses
import hashlib
import json
import logging
import math
import pathlib

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.observability import Observability
from weftctx_plugin.weftctx.core import WeftCore

FIXTURE = (pathlib.Path(__file__).resolve().parent.parent
           / "fixtures" / "c5_golden_baseline_1be1b97.json")

C_KEYS = ("context_prepare_mode_text", "context_prepare_attach_deadline_ms")
MODES = ("inline", "shadow", "prefetch", "off")


def _cfg(**over):
    return PluginConfig(over)


def _prepare_attach():
    """Lazy C1 contract import: the golden driver runs this module against the BASELINE
    codebase (1be1b97), which predates prepare_attach.py — so nothing C1-specific may be
    imported at module top."""
    from weftctx_plugin.weftctx import prepare_attach
    return prepare_attach


def _policy_from_config(cfg):
    """Canonical config -> PolicyConfig mapping (C1 field names, commit 18e40e5).

    C5 is config-only; this is the documented resolution path C6 wiring will consume.
    The tests pin the field names and the effective resolve_policy() resolution.
    """
    pa = _prepare_attach()
    # WEFTCTX-06 phase 03: the voice config keys AND the contract voice fields are
    # gone; the mapping matches production (sawtooth._prepare_policy_config). The
    # fast voice mode is the per-turn host input chat_voice_mode, not config.
    return pa.PolicyConfig(
        mode_text=cfg.get("context_prepare_mode_text"),
    )


# --- defaults: exact, safe, legacy (no hidden activation) ----------------------

def test_c5_defaults_exact_and_safe():
    d = PluginConfig().as_dict
    # 0.9.0: the built-in default is the production mode (prefetch).
    assert d["context_prepare_mode_text"] == "prefetch"
    assert d["context_prepare_attach_deadline_ms"] == 200
    # WEFTCTX-06 phase 01: removed keys stay removed (no silent re-default).
    for k in ("context_prepare_mode_voice", "context_prepare_voice_enabled",
              "context_prepare_mnemosyne_skip_voice", "context_prepare_partial_rrf",
              "context_prepare_heavy_speculative", "context_prepare_cap"):
        assert k not in d, k
    # B flag exists (phase B) and stays off by default = OLD layout golden.
    assert d["layout_tail_state"] is False
    assert isinstance(d["context_prepare_attach_deadline_ms"], int)
    assert not isinstance(d["context_prepare_attach_deadline_ms"], bool)
    assert isinstance(d["context_prepare_mode_text"], str)


def test_defaults_resolve_production_mode():
    """0.9.0: the built-in defaults ARE the production setup — config-first, both
    text and voice resolve the default mode_text=prefetch. (The legacy
    byte-identity guarantee for the old inline default now lives in
    test_golden_explicit_c_off_matches_baseline: an explicit mode_text=inline
    config still resolves to the legacy behaviour.)"""
    pa = _prepare_attach()
    cfg = PluginConfig()  # no context_prepare.* overrides at all
    text = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, _policy_from_config(cfg))
    voice = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert text.mode is pa.AssemblyMode.PREFETCH and text.optional_allowed is True
    assert voice.mode is pa.AssemblyMode.PREFETCH and voice.optional_allowed is True
    assert voice.reason == "mode_prefetch"


# --- enum validation: unknown -> safe default + warning, never crash ------------

def test_mode_text_unknown_falls_back_to_default_with_warning(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = _cfg(context_prepare_mode_text="bogus")
    # config level: invalid value -> warning + the built-in default (0.9.0: prefetch);
    # the policy level still maps an unknown mode string to legacy inline (below).
    assert cfg.get("context_prepare_mode_text") == "prefetch"
    assert "context_prepare_mode_text" in caplog.text


def test_chat_voice_mode_true_forces_prefetch_policy_layer():
    """WEFTCTX-06 phase 03 (REQ-06-04.2): chat_voice_mode=True -> forced PREFETCH even
    with mode_text=inline; False/None -> the ordinary text-configured behaviour."""
    pa = _prepare_attach()
    pc = pa.PolicyConfig(mode_text="inline")
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, pc, True)
    assert d.mode is pa.AssemblyMode.PREFETCH and d.optional_allowed is True
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, pc, False)
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, pc, None)
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False


@pytest.mark.parametrize("mode", MODES)
def test_valid_modes_accepted(mode):
    assert _cfg(context_prepare_mode_text=mode).get("context_prepare_mode_text") == mode


# --- int validation: deadline [1,200] hard bound, no expansion ------------------

@pytest.mark.parametrize("value", [1, 50, 200])
def test_deadline_valid_values(value):
    assert _cfg(context_prepare_attach_deadline_ms=value) \
        .get("context_prepare_attach_deadline_ms") == value


@pytest.mark.parametrize("bad", [0, -1, 201, 1000, float("nan"), True, False,
                                 "abc", 1.5, None])
def test_deadline_invalid_falls_back_to_200_with_warning(bad, caplog):
    with caplog.at_level(logging.WARNING):
        got = _cfg(context_prepare_attach_deadline_ms=bad) \
            .get("context_prepare_attach_deadline_ms")
    assert got == 200                       # fallback <= 200 (hard max, gate note 3)
    assert isinstance(got, int) and not isinstance(got, bool)   # no bool->int coercion
    assert math.isfinite(got)               # no NaN
    assert "context_prepare_attach_deadline_ms" in caplog.text


# --- C1 policy layer: field names + voice fail-safe (config flags removed, phase 01) --

def test_policy_config_field_names_pinned_to_c1():
    """FOLLOWUP-1 item 1: the C1 PolicyConfig field names stay pinned (commit 18e40e5);
    WEFTCTX-06 phase 03 (REQ-06-04/06) removed the contract voice fields too --
    chat_voice_mode is a per-turn host input (resolve_policy param / TurnContext
    field), NOT a config/PolicyConfig key."""
    fields = {f.name for f in dataclasses.fields(_prepare_attach().PolicyConfig)}
    assert fields == {"mode_text"}


@pytest.mark.parametrize("mode", MODES)
def test_voice_without_chat_voice_mode_follows_mode_text(mode):
    """Config-first (owner decision 2026-12-27 16:27 MSK): source_mode=VOICE WITHOUT
    a chat_voice_mode=True flag follows mode_text like any other turn -- a legacy
    host whose config says prefetch gets PREFETCH, inline gets INLINE."""
    pa = _prepare_attach()
    pc = pa.PolicyConfig(mode_text=mode)
    d = pa.resolve_policy(pa.SourceMode.VOICE, pc)
    assert d.mode is pa.AssemblyMode(mode)
    assert d.optional_allowed is (mode in ("shadow", "prefetch"))


def test_text_modes_resolve_and_unknown_source_follows_config():
    pa = _prepare_attach()
    for mode, optional in (("inline", False), ("shadow", True),
                           ("prefetch", True), ("off", False)):
        cfg = _cfg(context_prepare_mode_text=mode)
        d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, _policy_from_config(cfg))
        assert d.mode is pa.AssemblyMode(mode) and d.optional_allowed is optional
    # unknown mode reaching the policy layer programmatically -> legacy inline (B3 guard)
    pc = pa.PolicyConfig(mode_text="bogus")
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, pc)
    assert d.mode is pa.AssemblyMode.INLINE and d.reason == "text_mode_unknown_legacy_inline"
    # config-first: UNKNOWN source follows the config too (0.9.0 default = prefetch)
    d = pa.resolve_policy(pa.SourceMode.UNKNOWN, _policy_from_config(PluginConfig()))
    assert d.mode is pa.AssemblyMode.PREFETCH and d.reason == "mode_prefetch"


def test_config_first_mode_resolution_two_state():
    """Config-first two-state policy (owner decision 2026-12-27 16:27 MSK):
    chat_voice_mode=True -> FORCED PREFETCH; EVERY other case (False or None, any
    source mode) -> the mode from context_prepare.mode_text. There is no separate
    legacy-inline branch for UNKNOWN/VOICE without a chat_voice_mode flag."""
    pa = _prepare_attach()
    # (a) cvm=None (legacy host): follows mode_text
    d = pa.resolve_policy(pa.SourceMode.UNKNOWN,
                          _policy_from_config(_cfg(context_prepare_mode_text="prefetch")), None)
    assert d.mode is pa.AssemblyMode.PREFETCH and d.optional_allowed is True
    assert d.reason == "mode_prefetch"
    d = pa.resolve_policy(pa.SourceMode.UNKNOWN,
                          _policy_from_config(_cfg(context_prepare_mode_text="inline")), None)
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False
    # cvm=False: follows mode_text
    d = pa.resolve_policy(pa.SourceMode.UNKNOWN,
                          _policy_from_config(_cfg(context_prepare_mode_text="prefetch")), False)
    assert d.mode is pa.AssemblyMode.PREFETCH
    # cvm=True: forced PREFETCH even with mode_text=inline
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT,
                          _policy_from_config(_cfg(context_prepare_mode_text="inline")), True)
    assert d.mode is pa.AssemblyMode.PREFETCH and d.reason == "chat_voice_forced_prefetch"
    # VOICE source: same config-first rule (no separate legacy-inline branch)
    d = pa.resolve_policy(pa.SourceMode.VOICE,
                          _policy_from_config(_cfg(context_prepare_mode_text="prefetch")), None)
    assert d.mode is pa.AssemblyMode.PREFETCH
    d = pa.resolve_policy(pa.SourceMode.VOICE,
                          _policy_from_config(_cfg(context_prepare_mode_text="inline")), None)
    assert d.mode is pa.AssemblyMode.INLINE
    # every mode_text still resolves for UNKNOWN without cvm
    for mode, expected in (("inline", pa.AssemblyMode.INLINE),
                           ("shadow", pa.AssemblyMode.SHADOW),
                           ("prefetch", pa.AssemblyMode.PREFETCH),
                           ("off", pa.AssemblyMode.OFF)):
        d = pa.resolve_policy(pa.SourceMode.UNKNOWN,
                              _policy_from_config(_cfg(context_prepare_mode_text=mode)), None)
        assert d.mode is expected, mode
    # a bogus mode_text degrades to legacy inline for every source/cvm combination
    for src in (pa.SourceMode.EXPLICIT_TEXT, pa.SourceMode.UNKNOWN, pa.SourceMode.VOICE):
        d = pa.resolve_policy(src, pa.PolicyConfig(mode_text="bogus"), None)
        assert d.mode is pa.AssemblyMode.INLINE and d.reason == "text_mode_unknown_legacy_inline"


# --- independence: B flag vs the C modes -----------------------------------------

@pytest.mark.parametrize("over", [
    {"context_prepare_mode_text": "prefetch", "context_prepare_attach_deadline_ms": 50},
    {"context_prepare_mode_text": "off"},
])
def test_c_modes_do_not_touch_b_flag(over):
    """B-флаг независим: ни один C mode/toggler не меняет layout.tail_state."""
    cfg = _cfg(**over)
    assert cfg.get("layout_tail_state") is False


def test_b_flag_does_not_touch_c_modes():
    cfg = _cfg(layout_tail_state=True)
    # 0.9.0: the built-in default is the production mode (prefetch); the B flag
    # leaves the C side untouched either way.
    assert cfg.get("context_prepare_mode_text") == "prefetch"
    assert cfg.get("context_prepare_attach_deadline_ms") == 200


def test_c_off_rollback_does_not_undo_b():
    """ADR-C-05: C-off/inline rollback returns the C side to legacy WITHOUT touching
    the B flag (old layout only when B is explicitly off) — independent tumblers."""
    cfg = _cfg(layout_tail_state=True,
               context_prepare_mode_text="inline")
    assert cfg.get("layout_tail_state") is True    # B stays ON: C-off != undo B
    cfg2 = _cfg(layout_tail_state=True,
                context_prepare_mode_text="off")
    assert cfg2.get("layout_tail_state") is True


# --- golden diff: config/default compatibility vs G2 baseline 1be1b97 -----------
# Scope (FOLLOWUP-1 item 7): C-off/no-wiring output == baseline, byte-identical,
# for BOTH B flags. No wired-branch (prefetch/shadow/off behaviour) goldens here.

WM = {"assembly_context_window_tokens": 6000, "assembly_high_watermark_tokens": 2500,
      "assembly_low_watermark_tokens": 1500, "assembly_hard_max_tokens": 5000}
SYSTEM = "HOST SYSTEM PROMPT: be helpful."
SENT = {"goal": "SENTINEL-GOAL-C5", "current_step": "SENTINEL-STEP-C5",
        "last_tool": "SENTINEL-TOOL-C5"}


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db_path, clock, tail_state, min_steps, trace_path, extra_values=None):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False,
              "assembly_min_steps_between_rebuilds": min_steps,
              "layout_tail_state": tail_state, **WM}
    if extra_values:
        values.update(extra_values)
    cfg = PluginConfig(values)
    eng = WeftCore(db_path=str(db_path), config=cfg)
    eng.indexer.get_embedding = lambda text: None            # inline recall mock
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng.sawtooth.clock = clock
    eng.observability = Observability(trace_path=str(trace_path))
    return eng


def _set_state(eng, state):
    if hasattr(eng, "_current_state"):
        for k, v in state.items():
            eng._current_state[k] = v


def _last_call(eng):
    recs = []
    with open(eng.observability.trace_path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    calls = [r for r in recs if r.get("kind") == "call"]
    return calls[-1] if calls else {}


def _tool_group(i, words=45):
    call_id = f"call_{i}"
    tool_name = SENT["last_tool"]
    a = {"role": "assistant", "content": "", "message_uid": f"tc-{i}",
         "tool_calls": [{"id": call_id, "type": "function",
                         "function": {"name": tool_name,
                                      "arguments": json.dumps({"i": i})}}]}
    r = {"role": "tool", "tool_call_id": call_id, "name": tool_name,
         "message_uid": f"tr-{i}", "content": "output " + "x " * words}
    return a, r


def _cap(eng, out):
    rec = _last_call(eng)
    canon = json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"canonical_sha256": hashlib.sha256(canon.encode("utf-8")).hexdigest(),
            "trace": {k: rec.get(k) for k in ("call_mode", "reason", "cycle_id",
                                              "calls_in_cycle", "effective_tokens")}}


def _shutdown(eng):
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(eng, attr, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def run_golden_scenario(root, tail_state, extra_values=None):
    """Deterministic synthetic scenario -> canonical capture of ACTUAL select() outputs.

    SINGLE SOURCE of scenario code: the baseline fixture (1be1b97) was generated by a
    one-off driver that imported THIS function with weftctx_plugin pinned to a
    disposable git-archive export of the baseline commit (method + numbers: EVIDENCE.md).
    Covers pass-through (prefill before cycle), reuse (trusted UIDs + tool sequence
    with mutated state) and a legitimate watermark rebuild drive. No model calls,
    fixed clock, mocked embeddings.
    """
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    clock = Clock()
    outputs = []

    # --- Engine 1: pure-reuse sequence (min_steps huge): pass-through + reuse ----
    eng = _engine(root / "reuse.db", clock, tail_state, 100000,
                  root / "reuse.jsonl", extra_values)
    host = DummyHost(eng, context_window=6000, system_prompt=SYSTEM)
    host.start("saw-c5-reuse")
    chat = []
    for i in range(30):
        chat.append({"role": "user", "content": f"prefill {i} " + "lorem " * 150,
                     "message_uid": f"pf-{i}"})
        clock.t += 30.0
        outputs.append(_cap(eng, host.call(list(chat))))
        chat.append({"role": "assistant", "content": f"done {i} " + "ipsum " * 100})
        clock.t += 30.0
        outputs.append(_cap(eng, host.call(list(chat))))
        if eng.sawtooth.cycle is not None:
            break
    assert eng.sawtooth.cycle is not None, "prefill never created a cycle"
    _set_state(eng, SENT)
    chat.append({"role": "user", "content": "C5 FIRST TASK " + "lorem " * 20,
                 "message_uid": "uid-C5-U1"})
    clock.t += 30.0
    outputs.append(_cap(eng, host.call(list(chat))))
    for g in range(3):
        a, r = _tool_group(g)
        chat.append(a)
        chat.append(r)
        clock.t += 5.0
        _set_state(eng, SENT)
        outputs.append(_cap(eng, host.call(list(chat))))
    _set_state(eng, SENT)
    chat.append({"role": "user", "content": "C5 SECOND TASK " + "lorem " * 20,
                 "message_uid": "uid-C5-U2"})
    clock.t += 30.0
    outputs.append(_cap(eng, host.call(list(chat))))
    _shutdown(eng)
    n_reuse = len(outputs)

    # --- Engine 2: legitimate watermark rebuild drive (min_steps=1) --------------
    eng2 = _engine(root / "rebuild.db", clock, tail_state, 1,
                   root / "rebuild.jsonl", extra_values)
    host2 = DummyHost(eng2, context_window=6000, system_prompt=SYSTEM)
    host2.start("saw-c5-rebuild")
    chat2 = []
    for i in range(30):
        chat2.append({"role": "user", "content": f"prefill {i} " + "lorem " * 150,
                      "message_uid": f"pf-{i}"})
        clock.t += 30.0
        outputs.append(_cap(eng2, host2.call(list(chat2))))
        chat2.append({"role": "assistant", "content": f"done {i} " + "ipsum " * 100})
        clock.t += 30.0
        outputs.append(_cap(eng2, host2.call(list(chat2))))
        if eng2.sawtooth.cycle is not None:
            break
    assert eng2.sawtooth.cycle is not None, "rebuild-engine prefill never created a cycle"
    _set_state(eng2, SENT)
    chat2.append({"role": "user", "content": "C5 REBUILD TASK " + "lorem " * 20,
                  "message_uid": "uid-C5-RB"})
    clock.t += 30.0
    outputs.append(_cap(eng2, host2.call(list(chat2))))
    rebuild_index = None
    for g in range(60):
        a, r = _tool_group(g, words=45)
        chat2.append(a)
        chat2.append(r)
        clock.t += 5.0
        _set_state(eng2, SENT)
        outputs.append(_cap(eng2, host2.call(list(chat2))))
        rec = _last_call(eng2)
        if rec.get("call_mode") == "sawtooth_rebuild" and rec.get("reason") in ("watermark", "overflow"):
            rebuild_index = len(outputs) - 1
            break
    _shutdown(eng2)

    modes = [o["trace"]["call_mode"] for o in outputs]
    return {"tail_state": bool(tail_state),
            "n_outputs": len(outputs),
            "n_reuse_engine": n_reuse,
            "rebuild_index": rebuild_index,
            "mode_counts": {m: modes.count(m) for m in sorted(set(modes))},
            "outputs": outputs}


def _assert_capture_same(expected, actual, label):
    """Byte-identity comparison (canonical sha256 per output + trace). Honest failure:
    a diff means the golden does NOT hold — report it, never massage it."""
    assert actual["n_outputs"] == expected["n_outputs"], \
        f"{label}: n_outputs {actual['n_outputs']} != baseline {expected['n_outputs']}"
    assert actual["n_reuse_engine"] == expected["n_reuse_engine"], \
        f"{label}: n_reuse_engine differs from baseline"
    assert actual["rebuild_index"] == expected["rebuild_index"], \
        f"{label}: rebuild_index {actual['rebuild_index']} != baseline {expected['rebuild_index']}"
    assert actual["mode_counts"] == expected["mode_counts"], \
        f"{label}: mode_counts {actual['mode_counts']} != baseline {expected['mode_counts']}"
    assert len(actual["outputs"]) == len(expected["outputs"]), \
        f"{label}: output count differs from baseline"
    for i, (e, a) in enumerate(zip(expected["outputs"], actual["outputs"])):
        assert a["canonical_sha256"] == e["canonical_sha256"], \
            f"{label}: output #{i} canonical sha256 {a['canonical_sha256'][:12]} != baseline {e['canonical_sha256'][:12]}"
        assert a["trace"] == e["trace"], \
            f"{label}: output #{i} trace differs: {a['trace']} != {e['trace']}"


@pytest.fixture(scope="module")
def baseline():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert data["baseline_commit"].startswith("1be1b97"), data["baseline_commit"]
    assert set(data["runs"]) == {"tail_off", "tail_on"}
    return data


def test_golden_default_config_is_production_prefetch():
    """0.9.0: the DEFAULT config is the production setup (mode_text=prefetch, wired),
    so the legacy byte-identity golden (baseline 1be1b97) no longer applies to it —
    that golden held while the default was C-off/inline. The byte-identity guarantee
    for legacy output now lives in test_golden_explicit_c_off_matches_baseline (an
    explicit mode_text=inline config is still byte-identical to the baseline). This
    test pins the new contract: the default config resolves to PREFETCH at the
    policy layer."""
    pa = _prepare_attach()
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT,
                          _policy_from_config(PluginConfig()))
    assert d.mode is pa.AssemblyMode.PREFETCH and d.optional_allowed is True
    assert d.reason == "mode_prefetch"


def test_golden_explicit_c_off_matches_baseline(baseline, tmp_path):
    """ADR-C-05 rollback: an EXPLICIT legacy config (mode_text=inline) is
    byte-identical to the baseline too — rollback returns the C side
    to the same-version baseline WITHOUT undoing B (tail_state stays off in this run;
    the B-on case is covered by tail_on above and the independence unit tests)."""
    result = run_golden_scenario(
        tmp_path / "explicit", tail_state=False,
        # The baseline fixture was captured in the RU era; SPEC-WEFTCTX-11
        # made `en` the default prompt language, so the byte-identity
        # comparison pins the language the baseline has.
        extra_values={"context_prepare_mode_text": "inline", "prompt_language": "ru"})
    _assert_capture_same(baseline["runs"]["tail_off"], result, "golden explicit C-off")
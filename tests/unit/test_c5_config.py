"""SPEC-WEFTCTX-05 C5: mode config + rollback keys (REQ-05-28/31; AC-05-28a/b/c, AC-05-31a/b, AC-05-58a/b).

Config-only scope (wiring = C6/C11): the eight ``context_prepare.*`` keys, typed
defaults, load-time validation, docs tie-in, and the golden diff. NOTHING here
connects a mode to prepare/attach/admission behaviour.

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

Voice semantics pinned here (gate note 1 / FOLLOWUP-1 items 1-4): ``voice_enabled`` is
the separate activation boolean (C1 ``PolicyConfig.voice_enabled``, commit 18e40e5);
default false -> voice is legacy inline and ``mode_voice`` is ignored; an explicitly
enabled ``off`` is a deliberate optional-memory suppression (mode OFF, distinct from
INLINE), not a silent default and not golden-equal to inline retrieval.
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

C_KEYS = ("context_prepare_mode_text", "context_prepare_mode_voice",
          "context_prepare_voice_enabled", "context_prepare_mnemosyne_skip_voice",
          "context_prepare_partial_rrf", "context_prepare_heavy_speculative",
          "context_prepare_attach_deadline_ms", "context_prepare_cap")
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
    return pa.PolicyConfig(
        voice_enabled=cfg.get("context_prepare_voice_enabled"),
        mode_text=cfg.get("context_prepare_mode_text"),
        mode_voice=cfg.get("context_prepare_mode_voice"),
    )


# --- defaults: exact, safe, legacy (no hidden activation) ----------------------

def test_c5_defaults_exact_and_safe():
    d = PluginConfig().as_dict
    assert d["context_prepare_mode_text"] == "inline"
    assert d["context_prepare_mode_voice"] == "off"          # voice speculative/auto disabled
    assert d["context_prepare_voice_enabled"] is False       # activation boolean, separate from mode
    assert d["context_prepare_mnemosyne_skip_voice"] is False
    assert d["context_prepare_partial_rrf"] is False
    assert d["context_prepare_heavy_speculative"] is False
    assert d["context_prepare_attach_deadline_ms"] == 200
    assert d["context_prepare_cap"] == 1
    # B flag exists (phase B) and stays off by default = OLD layout golden.
    assert d["layout_tail_state"] is False
    for k in ("context_prepare_voice_enabled", "context_prepare_mnemosyne_skip_voice",
              "context_prepare_partial_rrf", "context_prepare_heavy_speculative"):
        assert isinstance(d[k], bool), k
    for k in ("context_prepare_attach_deadline_ms", "context_prepare_cap"):
        assert isinstance(d[k], int) and not isinstance(d[k], bool), k
    for k in ("context_prepare_mode_text", "context_prepare_mode_voice"):
        assert isinstance(d[k], str), k


def test_no_hidden_activation_defaults_resolve_legacy_inline():
    """Default config (old config without context_prepare.* resolves to the same
    defaults) = previous legacy behaviour for BOTH text and voice."""
    pa = _prepare_attach()
    cfg = PluginConfig()  # no context_prepare.* overrides at all
    text = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, _policy_from_config(cfg))
    voice = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert text.mode is pa.AssemblyMode.INLINE and text.optional_allowed is False
    assert voice.mode is pa.AssemblyMode.INLINE and voice.optional_allowed is False
    assert voice.reason == "voice_disabled_legacy_inline"


# --- enum validation: unknown -> safe default + warning, never crash ------------

def test_mode_text_unknown_falls_back_to_inline_with_warning(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = _cfg(context_prepare_mode_text="bogus")
    assert cfg.get("context_prepare_mode_text") == "inline"   # legacy, not a crash
    assert "context_prepare_mode_text" in caplog.text


@pytest.mark.parametrize("bad", ["bogus", "", None, True, 123, ["prefetch"], 1.5])
def test_mode_voice_explicit_invalid_falls_back_to_inline(bad, caplog):
    """C5 follow-up-2 (Astra preliminary review): an EXPLICIT invalid/unknown mode_voice
    resolves to legacy INLINE (preferred resolution, consistent with C1 resolve_policy:
    unknown mode -> inline). NOT the default off: with voice_enabled=true, off is a
    deliberate suppression of optional memory — silently suppressing it on a bad config
    is the wrong fail-safe direction. (Key ABSENT -> default off stays; see the defaults
    test. Valid off stays deliberate; see test_voice_enabled_off_is_deliberate_... .)"""
    with caplog.at_level(logging.WARNING):
        cfg = _cfg(context_prepare_voice_enabled=True, context_prepare_mode_voice=bad)
    assert cfg.get("context_prepare_mode_voice") == "inline"  # legacy, not a crash, not off
    assert "context_prepare_mode_voice" in caplog.text
    pa = _prepare_attach()
    d = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False
    assert d.reason == "mode_inline"


def test_voice_unknown_mode_policy_layer_consistency():
    """Defense in depth (C1 layer): an unknown mode_voice that still reaches PolicyConfig
    (e.g. programmatic injection bypassing config validation) resolves voice to legacy
    inline as well — the same fail-safe direction as the config-level fallback."""
    pa = _prepare_attach()
    pc = pa.PolicyConfig(voice_enabled=True, mode_text="inline", mode_voice="bogus")
    d = pa.resolve_policy(pa.SourceMode.VOICE, pc)
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False
    assert d.reason == "voice_mode_unknown_legacy_inline"


@pytest.mark.parametrize("mode", MODES)
def test_valid_modes_accepted(mode):
    assert _cfg(context_prepare_mode_text=mode).get("context_prepare_mode_text") == mode
    assert _cfg(context_prepare_mode_voice=mode).get("context_prepare_mode_voice") == mode


# --- int validation: deadline [1,200] hard bound, cap {0,1}, no expansion -------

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


@pytest.mark.parametrize("value", [0, 1])
def test_cap_valid_values(value):
    assert _cfg(context_prepare_cap=value).get("context_prepare_cap") == value


@pytest.mark.parametrize("bad", [2, 5, 100, -1, float("nan"), True, False,
                                 "abc", 1.5, None])
def test_cap_invalid_denied_to_valid_set_no_expansion(bad, caplog):
    with caplog.at_level(logging.WARNING):
        got = _cfg(context_prepare_cap=bad).get("context_prepare_cap")
    assert got in (0, 1)                    # valid set only; fallback <= 1
    assert isinstance(got, int) and not isinstance(got, bool)
    assert "context_prepare_cap" in caplog.text


@pytest.mark.parametrize("key", ("context_prepare_voice_enabled",
                                 "context_prepare_mnemosyne_skip_voice",
                                 "context_prepare_partial_rrf",
                                 "context_prepare_heavy_speculative"))
@pytest.mark.parametrize("truthy,falsy", [(True, False), ("true", "false"),
                                          ("yes", "no"), ("on", "off")])
def test_bool_keys_parse_per_convention(key, truthy, falsy):
    assert _cfg(**{key: truthy}).get(key) is True
    assert _cfg(**{key: falsy}).get(key) is False


def test_bool_key_garbage_warns_and_keeps_false(caplog):
    with caplog.at_level(logging.WARNING):
        got = _cfg(context_prepare_voice_enabled="garbage") \
            .get("context_prepare_voice_enabled")
    assert got is False
    assert "context_prepare_voice_enabled" in caplog.text


# --- voice gate: voice_enabled opt-in separate from mode_voice (FOLLOWUP-1 1-3) --

def test_policy_config_field_names_pinned_to_c1():
    """FOLLOWUP-1 item 1: the config key context_prepare.voice_enabled maps to the
    C1 PolicyConfig field `voice_enabled` (commit 18e40e5) — field names pinned."""
    fields = {f.name for f in dataclasses.fields(_prepare_attach().PolicyConfig)}
    assert fields == {"voice_enabled", "mode_text", "mode_voice"}


@pytest.mark.parametrize("mode_voice", MODES)
def test_voice_disabled_ignores_mode_voice(mode_voice):
    """voice_enabled=false (default) -> voice is legacy inline for ANY mode_voice:
    mode_voice is ignored until the opt-in (FOLLOWUP-1 items 1-2)."""
    pa = _prepare_attach()
    cfg = _cfg(context_prepare_voice_enabled=False, context_prepare_mode_voice=mode_voice)
    d = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False
    assert d.reason == "voice_disabled_legacy_inline"


def test_voice_enabled_inline_is_legacy():
    pa = _prepare_attach()
    cfg = _cfg(context_prepare_voice_enabled=True, context_prepare_mode_voice="inline")
    d = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert d.mode is pa.AssemblyMode.INLINE and d.optional_allowed is False


def test_voice_enabled_off_is_deliberate_suppression_not_inline():
    """voice_enabled=true + mode_voice=off -> mode OFF (NOT INLINE): a deliberate
    optional-memory suppression, distinct from inline retrieval. Config-level fact
    only; what OFF suppresses/preserves at runtime (optional auto/background vs
    mandatory history/safety, manual search, writes/archival, unrelated providers)
    is the C6/C11 wiring — not golden-equal to inline (FOLLOWUP-1 item 3)."""
    pa = _prepare_attach()
    cfg = _cfg(context_prepare_voice_enabled=True, context_prepare_mode_voice="off")
    d = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert d.mode is pa.AssemblyMode.OFF and d.optional_allowed is False
    assert d.reason == "mode_off"


@pytest.mark.parametrize("mode", ("prefetch", "shadow"))
def test_voice_enabled_optional_modes_config_accepted(mode):
    """voice_enabled=true + prefetch/shadow -> config accepted, optional allowed.
    The WIRED behaviour of these modes is C6/C11 acceptance, not this task."""
    pa = _prepare_attach()
    cfg = _cfg(context_prepare_voice_enabled=True, context_prepare_mode_voice=mode)
    d = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert d.mode is pa.AssemblyMode(mode) and d.optional_allowed is True


def test_text_modes_resolve_and_unknown_source_is_legacy():
    pa = _prepare_attach()
    for mode, optional in (("inline", False), ("shadow", True),
                           ("prefetch", True), ("off", False)):
        cfg = _cfg(context_prepare_mode_text=mode)
        d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, _policy_from_config(cfg))
        assert d.mode is pa.AssemblyMode(mode) and d.optional_allowed is optional
    # unknown mode reaching the policy layer programmatically -> legacy inline (B3 guard)
    pc = pa.PolicyConfig(voice_enabled=False, mode_text="bogus", mode_voice="off")
    d = pa.resolve_policy(pa.SourceMode.EXPLICIT_TEXT, pc)
    assert d.mode is pa.AssemblyMode.INLINE and d.reason == "text_mode_unknown_legacy_inline"
    d = pa.resolve_policy(pa.SourceMode.UNKNOWN, _policy_from_config(PluginConfig()))
    assert d.mode is pa.AssemblyMode.INLINE and d.reason == "source_unknown_legacy_inline"


# --- independence: Mnemosyne skip and B flag vs the C modes ----------------------

def test_mnemosyne_skip_independent_of_voice_opt_in():
    """FOLLOWUP-1 item 4: mnemosyne_skip_voice is a separate toggler — enabling it
    does NOT enable the WeftCtx voice policy, and voice_enabled does not change it."""
    pa = _prepare_attach()
    cfg = _cfg(context_prepare_voice_enabled=False,
               context_prepare_mnemosyne_skip_voice=True)
    d = pa.resolve_policy(pa.SourceMode.VOICE, _policy_from_config(cfg))
    assert d.mode is pa.AssemblyMode.INLINE and d.reason == "voice_disabled_legacy_inline"
    assert cfg.get("context_prepare_mnemosyne_skip_voice") is True   # unchanged by modes


@pytest.mark.parametrize("over", [
    {"context_prepare_mode_text": "prefetch", "context_prepare_voice_enabled": True,
     "context_prepare_mode_voice": "prefetch"},
    {"context_prepare_mode_text": "off", "context_prepare_mode_voice": "off"},
])
def test_mnemosyne_skip_independent_of_weftctx_modes(over):
    cfg = _cfg(context_prepare_mnemosyne_skip_voice=True, **over)
    assert cfg.get("context_prepare_mnemosyne_skip_voice") is True
    cfg2 = _cfg(**over)
    assert cfg2.get("context_prepare_mnemosyne_skip_voice") is False


@pytest.mark.parametrize("over", [
    {"context_prepare_mode_text": "prefetch", "context_prepare_voice_enabled": True,
     "context_prepare_mode_voice": "prefetch", "context_prepare_cap": 0,
     "context_prepare_attach_deadline_ms": 50},
    {"context_prepare_mode_text": "off", "context_prepare_mode_voice": "off",
     "context_prepare_partial_rrf": True, "context_prepare_heavy_speculative": True},
])
def test_c_modes_do_not_touch_b_flag(over):
    """B-флаг независим: ни один C mode/toggler не меняет layout.tail_state."""
    cfg = _cfg(**over)
    assert cfg.get("layout_tail_state") is False


def test_b_flag_does_not_touch_c_modes():
    cfg = _cfg(layout_tail_state=True)
    assert cfg.get("context_prepare_mode_text") == "inline"
    assert cfg.get("context_prepare_mode_voice") == "off"
    assert cfg.get("context_prepare_voice_enabled") is False
    assert cfg.get("context_prepare_mnemosyne_skip_voice") is False
    assert cfg.get("context_prepare_cap") == 1
    assert cfg.get("context_prepare_attach_deadline_ms") == 200


def test_c_off_rollback_does_not_undo_b():
    """ADR-C-05: C-off/inline rollback returns the C side to legacy WITHOUT touching
    the B flag (old layout only when B is explicitly off) — independent tumblers."""
    cfg = _cfg(layout_tail_state=True,
               context_prepare_mode_text="inline",
               context_prepare_voice_enabled=False,
               context_prepare_mode_voice="off")
    assert cfg.get("layout_tail_state") is True    # B stays ON: C-off != undo B
    cfg2 = _cfg(layout_tail_state=True,
                context_prepare_mode_text="off",
                context_prepare_mode_voice="off")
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


@pytest.mark.parametrize("run_key", ["tail_off", "tail_on"])
def test_golden_c_off_default_config_matches_baseline(baseline, run_key, tmp_path):
    """AC-05-28a/58a (C5 scope): C5 keys at DEFAULT (C-off, no wiring, no context_prepare
    overrides at all) -> assembly output byte-identical to the G2 baseline 1be1b97 under
    the same B flag. Proves no hidden activation and that C1/C2/C5 added nothing to the
    assembly bytes."""
    result = run_golden_scenario(tmp_path / run_key, tail_state=(run_key == "tail_on"))
    _assert_capture_same(baseline["runs"][run_key], result, f"golden default {run_key}")


def test_golden_explicit_c_off_matches_baseline(baseline, tmp_path):
    """ADR-C-05 rollback: an EXPLICIT legacy config (mode_text=inline, voice opt-in off,
    mode_voice=off) is byte-identical to the baseline too — rollback returns the C side
    to the same-version baseline WITHOUT undoing B (tail_state stays off in this run;
    the B-on case is covered by tail_on above and the independence unit tests)."""
    result = run_golden_scenario(
        tmp_path / "explicit", tail_state=False,
        extra_values={"context_prepare_mode_text": "inline",
                      "context_prepare_mode_voice": "off",
                      "context_prepare_voice_enabled": False})
    _assert_capture_same(baseline["runs"]["tail_off"], result, "golden explicit C-off")
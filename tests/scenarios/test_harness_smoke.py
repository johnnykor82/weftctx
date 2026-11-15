"""Fast smoke tests for the offline recall harness (no network, no LLM)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ORIGINAL_SIX = {"vpn_bot_long", "topic_switch_mcu", "topic_return_fishing", "decision_changed", "tool_heavy_debug", "short_control"}

generate = _load("scenario_generate", HERE / "generate.py")
harness = _load("scenario_harness_script", REPO / "scripts" / "scenario_harness.py")


def test_generator_is_deterministic(tmp_path):
    first = generate.generate(tmp_path / "a", seed=generate.DEFAULT_SEED)
    second = generate.generate(tmp_path / "b", seed=generate.DEFAULT_SEED)
    assert first == second
    assert generate.generate(tmp_path / "c", seed=generate.DEFAULT_SEED + 1) != first
    assert set(first) == {name for name, _ in generate.SCENARIOS} and len(first) == 26


def test_committed_data_matches_generator():
    for name, scenario in generate.build_all(generate.DEFAULT_SEED).items():
        committed = (generate.DATA_DIR / f"{name}.json").read_bytes()
        assert hashlib.sha256(committed).hexdigest() == hashlib.sha256(
            generate.dumps(scenario).encode("utf-8")).hexdigest(), f"{name}.json is stale: rerun generate.py"


def test_scenario_files_are_well_formed():
    files = sorted(generate.DATA_DIR.glob("*.json"))
    assert len(files) == 26
    for path in files:
        sc = json.loads(path.read_text(encoding="utf-8"))
        assert {"name", "description", "turns", "questions"} <= set(sc) <= {"name", "description", "turns", "questions", "timeline"}
        assert 4 <= len(sc["questions"]) <= 8
        if sc["name"] not in ORIGINAL_SIX:
            tokens = sum(len(harness.message_text(m)) for m in sc["turns"]) // 4
            assert 150 <= len(sc["turns"]) <= 300 and 50_000 <= tokens <= 120_000, (sc["name"], len(sc["turns"]), tokens)
            assert {q["depth"] for q in sc["questions"]} >= {"early", "middle"} or sc["name"].startswith("switch3")
        calls = {tc["id"] for m in sc["turns"] for tc in m.get("tool_calls", [])}
        answered = {m["tool_call_id"] for m in sc["turns"] if m["role"] == "tool"}
        assert calls == answered
        for q in sc["questions"]:
            assert q["depth"] in ("early", "middle", "recent") and q["evidence"] and q["ask"]


def test_check_evidence_zones():
    prompt = [
        {"role": "system", "content": "sys marker-S"},
        {"role": "user", "content": "[RETRIEVED CONTEXT]\nmarker-M"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                                                              "function": {"name": "t", "arguments": "{\"x\": \"marker-T\"}"}}]},
        {"role": "user", "content": "question marker-C"},
    ]
    res = harness.check_evidence(prompt, ["marker-S", "marker-M", "marker-T", "marker-C", "absent"])
    assert res["found_in"] == {"marker-S": ["system"], "marker-M": ["memory"], "marker-T": ["tail"],
                               "marker-C": ["current"], "absent": []}
    assert res["missing"] == ["absent"] and res["ok"] is False


def test_short_control_scenario_is_100_percent():
    report = harness.run(generate.DATA_DIR, only=["short_control"])
    assert report["overall"]["rate"] == 1.0, report["scenarios"][0]["results"]


def test_runner_end_to_end_report_keys():
    report = harness.run(generate.DATA_DIR, only=["short_control"], max_questions=2, context_window=40000,
                         config_overrides={"llm_enrichment_enabled": False})
    assert {"options", "scenarios", "overall", "seconds"} <= set(report)
    assert {"questions", "hits", "rate", "by_depth"} <= set(report["overall"])
    sc = report["scenarios"][0]
    assert sc["name"] == "short_control" and sc["questions"] == 2 and len(sc["results"]) == 2
    for key in ("messages", "session_tokens_est", "hits", "rate", "by_depth", "ingest_seconds"):
        assert key in sc
    row = sc["results"][0]
    for key in ("id", "depth", "topic", "ok", "present", "missing", "found_in", "prompt_chars",
                "prompt_tokens_est", "mode"):
        assert key in row
    json.dumps(report)  # machine output must be serializable

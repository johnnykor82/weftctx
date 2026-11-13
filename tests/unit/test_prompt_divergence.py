import copy
import importlib.util
import json
import pathlib

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "prompt_divergence.py"
_spec = importlib.util.spec_from_file_location("prompt_divergence_script", _SCRIPT)
pd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pd)

SYSTEM = ("You are an agent.\n\n[MEMORY STATS]\nfacts: 3\n\n"
          "[GOAL TRAIL]\ngoal: ship it\n\n[EXECUTION STATE]\nidle")


def _base():
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "first tail question"},
        {"role": "assistant", "content": "first tail answer"},
        {"role": "user", "content": "current question"},
    ]


def test_identical():
    r = pd.diverge(_base(), _base())
    assert r["identical"] and r["status"] == "identical"


def test_system_goal_trail_block():
    a, b = _base(), _base()
    b[0]["content"] = SYSTEM.replace("goal: ship it", "goal: ship it later")
    r = pd.diverge(a, b)
    assert r["message_index"] == 0
    assert r["zone"] == "system"
    assert r["system_block"] == "goal_trail"
    assert r["common_prefix_tokens"] > 0
    assert r["a_after"] != r["b_after"]
    assert r["common_prefix_chars"] == len(
        json.dumps(a[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))[:r["char_offset"]])


def test_first_tail_message():
    a, b = _base(), _base()
    b[1]["content"] = "first tail question edited"
    r = pd.diverge(a, b)
    assert (r["zone"], r["message_index"]) == ("tail", 1)
    assert r["system_block"] is None


def test_only_last_message():
    a, b = _base(), _base()
    b[-1]["content"] = "current question edited"
    r = pd.diverge(a, b)
    assert (r["zone"], r["message_index"]) == ("current", 3)


def test_memory_zone():
    a = _base()
    a.insert(1, {"role": "user", "content": "[RETRIEVED CONTEXT] foo"})
    b = copy.deepcopy(a)
    b[1]["content"] = "[RETRIEVED CONTEXT] bar"
    assert pd.diverge(a, b)["zone"] == "memory"


def test_load_prompt_formats(tmp_path):
    a, b = _base(), _base()
    b[2]["content"] = "other"
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "r.jsonl").write_text(json.dumps({"messages": a}) + "\n" + json.dumps({"messages": b}) + "\n")
    assert pd.load_prompt(str(tmp_path / "a.json")) == a
    assert pd.load_prompt(str(tmp_path / "r.jsonl") + ":1") == b
    assert pd.main([str(tmp_path / "r.jsonl:0"), str(tmp_path / "r.jsonl:1"), "--json"]) == 0

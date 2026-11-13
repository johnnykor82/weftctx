import importlib.util
import pathlib

import pytest

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "cache_sim.py"
_spec = importlib.util.spec_from_file_location("cache_sim_script", _SCRIPT)
cache_sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cache_sim)

UNIT = 64


def _system(n=520):
    return {"role": "system", "content": " ".join(f"alpha{i} beta{i % 7}" for i in range(n))}


def _msg(role, i):
    return {"role": role, "content": f"message {i} " + " ".join(f"w{i}x{j}" for j in range(40))}


def _append_only(n_requests, system=None):
    msgs = [system or _system(), _msg("user", 0)]
    reqs = []
    for k in range(n_requests):
        reqs.append({"t": 30.0 * k, "messages": list(msgs)})
        msgs += [_msg("assistant", 2 * k + 1), _msg("user", 2 * k + 2)]
    return reqs


def test_system_is_large_enough():
    assert cache_sim.message_tokens(_system()) >= 2000


def test_append_only_high_hit_rate_deepseek():
    res = cache_sim.simulate(_append_only(10))
    assert res["summary"]["total_hit_rate"] > 0.8
    assert res["calls"][0]["cache_read_tokens"] == 0
    assert res["summary"]["zero_read_after_first"] == 0
    for c in res["calls"]:
        assert c["cache_write_tokens"] == 0  # deepseek reports no writes
        assert c["input_tokens"] == c["prompt_tokens"] - c["cache_read_tokens"]


def test_changing_second_message_keeps_only_system_prefix():
    reqs = _append_only(2)
    reqs[1]["messages"][1] = {"role": "user", "content": "ZZZ different"}
    reqs[1]["messages"] += [_msg("assistant", 99)]
    sys_tokens = cache_sim.message_tokens(reqs[0]["messages"][0])
    read = cache_sim.simulate(reqs)["calls"][1]["cache_read_tokens"]
    assert sys_tokens - UNIT <= read <= sys_tokens + UNIT
    assert read % UNIT == 0


def test_ttl_expiry_gives_zero_read():
    msgs = [_system(), _msg("user", 0)]
    reqs = [{"t": 0, "messages": msgs}, {"t": 100, "messages": msgs}, {"t": 100 + 5000, "messages": msgs}]
    calls = cache_sim.simulate(reqs, ttl=1000)["calls"]
    assert calls[1]["cache_read_tokens"] > 0
    assert calls[2]["cache_read_tokens"] == 0  # 5000 s after the last refresh > ttl


def test_ttl_is_refreshed_by_hits():
    msgs = [_system(), _msg("user", 0)]
    reqs = [{"t": t, "messages": msgs} for t in (0, 800, 1600, 2400)]
    calls = cache_sim.simulate(reqs, ttl=1000)["calls"]
    assert all(c["cache_read_tokens"] > 0 for c in calls[1:])


def test_below_min_prefix_nothing_cached():
    msgs = [{"role": "system", "content": "short"}, {"role": "user", "content": "hi"}]
    reqs = [{"t": 0, "messages": msgs}, {"t": 1, "messages": msgs}]
    res = cache_sim.simulate(reqs)
    assert [c["cache_read_tokens"] for c in res["calls"]] == [0, 0]
    # raising min_prefix above a real request also disables caching
    res = cache_sim.simulate(_append_only(2), min_prefix=10**6)
    assert res["calls"][1]["cache_read_tokens"] == 0


def test_anthropic_default_breakpoint_is_last_message_only():
    reqs = _append_only(2)
    res = cache_sim.simulate(reqs, preset="anthropic")
    c0, c1 = res["calls"]
    assert c0["cache_write_tokens"] > 0
    assert c0["input_tokens"] == c0["prompt_tokens"] - c0["cache_read_tokens"]
    # request 2's only breakpoint is its new last message -> prefix never cached before
    assert c1["cache_read_tokens"] == 0
    assert c1["cache_write_tokens"] > 0


def test_anthropic_breakpoint_on_previous_last_message_hits():
    reqs = _append_only(2)
    n0 = len(reqs[0]["messages"])
    reqs[0]["breakpoints"] = [n0 - 1]
    reqs[1]["breakpoints"] = [n0 - 1, len(reqs[1]["messages"]) - 1]
    c0, c1 = cache_sim.simulate(reqs, preset="anthropic")["calls"]
    assert c0["cache_read_tokens"] == 0
    assert c1["prompt_tokens"] > c0["prompt_tokens"]
    assert c0["prompt_tokens"] - 128 < c1["cache_read_tokens"] <= c0["prompt_tokens"]
    assert c1["cache_read_tokens"] % 128 == 0
    assert 0 < c1["cache_write_tokens"] < c1["prompt_tokens"]


def test_anthropic_ttl_default_five_minutes():
    msgs = [_system(), _msg("user", 0)]
    reqs = [{"t": 0, "messages": msgs}, {"t": 200, "messages": msgs}, {"t": 600, "messages": msgs}]
    calls = cache_sim.simulate(reqs, preset="anthropic")["calls"]
    assert calls[1]["cache_read_tokens"] > 0
    assert calls[2]["cache_read_tokens"] == 0


def test_anthropic_max_four_breakpoints():
    msgs = [_system(), _msg("user", 0), _msg("assistant", 1), _msg("user", 2), _msg("assistant", 3)]
    with pytest.raises(ValueError):
        cache_sim.simulate([{"t": 0, "messages": msgs, "breakpoints": [0, 1, 2, 3, 4]}], preset="anthropic")
    cache_sim.simulate([{"t": 0, "messages": msgs, "breakpoints": [0, 1, 2, 3]}], preset="anthropic")


def test_deepseek_build_delay_hides_fresh_prefix():
    reqs = _append_only(3)
    reqs[1]["t"] = reqs[0]["t"] + 2.0  # faster than the cache is built
    res = cache_sim.simulate(reqs)
    assert res["calls"][1]["cache_read_tokens"] == 0
    assert res["calls"][2]["cache_read_tokens"] > 0  # 30 s later the first prefix is readable
    assert cache_sim.simulate(reqs, build_delay=0)["calls"][1]["cache_read_tokens"] > 0

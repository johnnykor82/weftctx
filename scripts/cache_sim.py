#!/usr/bin/env python3
"""Mock provider prefix-cache simulator.

Input: JSONL, one API request per line:
    {"t": <seconds>, "messages": [...], "breakpoints": [msg_idx, ...] (optional)}
Each request is serialized as the concatenation of canonical_message(m), tokenized
(cl100k_base) and matched against cached prefixes (hash per unit boundary, with TTL).

Usage: python scripts/cache_sim.py requests.jsonl [--preset deepseek|anthropic]
           [--ttl N] [--unit N] [--min-prefix N] [--json]

Note: tokenization is done per message and concatenated (so message boundaries are
exact token boundaries and results can be memoized across requests); this differs
from tokenizing the joined string only at rare cross-message BPE merges.
"""
import argparse
import hashlib
import json
import os
import sys
from array import array
from functools import lru_cache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weftctx"))
import composition  # noqa: E402

# Every number below is an ASSUMPTION about the provider; verify against the real API.
PRESETS = {
    # DeepSeek: automatic prefix cache, no breakpoints. Assumed 64-token cache units,
    # ~1024-token minimum, long TTL (hours-days, best effort), no cache-write field.
    # Live probe 2026-11-13 (OpenRouter, docs/rework-notes.md): a new prefix was NOT
    # readable 2 s later on 2 of 5 calls but always readable 20 s later -> build_delay;
    # still cached after a 6 min pause; cached length was a multiple of 64.
    "deepseek": {"unit": 64, "min_prefix": 1024, "ttl": 86400.0, "build_delay": 5.0,
                 "reports_write": False, "use_breakpoints": False, "max_breakpoints": 0},
    # Anthropic: only prefixes ending at a cache_control breakpoint are cacheable.
    # Assumed 128-token granularity, 1024-token minimum, 5 min TTL (refreshed on hit),
    # max 4 breakpoints, writes are reported (cache_creation_input_tokens).
    "anthropic": {"unit": 128, "min_prefix": 1024, "ttl": 300.0, "build_delay": 0.0,
                  "reports_write": True, "use_breakpoints": True, "max_breakpoints": 4},
}

_ENC = None


def _enc():
    global _ENC
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("cl100k_base")
    return _ENC


@lru_cache(maxsize=200_000)
def _tokenize(canon: str):
    """-> (token count, packed uint32 bytes) of one serialized message."""
    toks = _enc().encode_ordinary(canon)
    return len(toks), array("I", toks).tobytes()


def message_tokens(message) -> int:
    return _tokenize(composition.canonical_message(message))[0]


def simulate(requests, preset="deepseek", **overrides):
    cfg = dict(PRESETS[preset])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    unit, min_prefix, ttl = int(cfg["unit"]), int(cfg["min_prefix"]), float(cfg["ttl"])
    build_delay = float(cfg.get("build_delay", 0.0))
    cache = {}  # prefix key -> (readable_from, expires_at)

    def live(key, t):
        entry = cache.get(key)
        return entry is not None and entry[0] <= t <= entry[1]

    def store(key, t):
        entry = cache.get(key)
        ready = entry[0] if entry is not None and entry[1] >= t else t + build_delay
        cache[key] = (ready, t + ttl)
    calls = []
    for i, req in enumerate(requests):
        t = float(req.get("t", i))
        msgs = req["messages"]
        parts, ends, total = [], [], 0
        for m in msgs:
            n, b = _tokenize(composition.canonical_message(m))
            parts.append(b)
            total += n
            ends.append(total)
        data = b"".join(parts)
        step = unit * 4

        if cfg["use_breakpoints"]:
            bps = req.get("breakpoints")
            bps = [len(msgs) - 1] if bps is None else sorted(set(bps))
            if len(bps) > cfg["max_breakpoints"]:
                raise ValueError(f"request {i}: {len(bps)} breakpoints > max {cfg['max_breakpoints']}")
            lens = [(ends[b] // unit) * unit for b in bps if 0 <= b < len(msgs)]
            lens = [n for n in lens if n >= min_prefix]
            keys = {n: hashlib.sha256(data[: n * 4]).digest()[:16] for n in lens}
            read = 0
            for n in sorted(lens, reverse=True):
                if live(keys[n], t):
                    read = n
                    break
            cached_len = max(lens, default=0)
            for n in lens:  # hit or not, every breakpoint prefix is (re)cached
                store(keys[n], t)
        else:
            h = hashlib.sha256()
            read, matching = 0, True
            n_units = total // unit
            cached_len = n_units * unit if total >= min_prefix else 0
            for u in range(n_units):
                h.update(data[u * step:(u + 1) * step])
                key = h.digest()[:16]
                if matching and live(key, t):
                    read = (u + 1) * unit
                    store(key, t)
                else:
                    matching = False
                    if cached_len:
                        store(key, t)

        written = max(0, cached_len - read)
        write = written if cfg["reports_write"] else 0
        uncached = total - read - write
        calls.append({
            "idx": i, "t": t, "prompt_tokens": total, "cache_read_tokens": read,
            "cache_write_tokens": write, "input_tokens": uncached + write,
            "hit_rate": round(read / total, 4) if total else 0.0,
        })
    prompt = sum(c["prompt_tokens"] for c in calls)
    read = sum(c["cache_read_tokens"] for c in calls)
    summary = {
        "preset": preset, "requests": len(calls),
        "total_prompt_tokens": prompt, "total_cache_read_tokens": read,
        "total_hit_rate": round(read / prompt, 4) if prompt else 0.0,
        "zero_read_after_first": sum(1 for c in calls[1:] if c["cache_read_tokens"] == 0),
        "config": {k: cfg.get(k) for k in ("unit", "min_prefix", "ttl", "build_delay", "reports_write")},
    }
    return {"calls": calls, "summary": summary}


def load_requests(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="deepseek")
    ap.add_argument("--ttl", type=float)
    ap.add_argument("--unit", type=int)
    ap.add_argument("--min-prefix", type=int, dest="min_prefix")
    ap.add_argument("--build-delay", type=float, dest="build_delay")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = simulate(load_requests(a.file), a.preset, ttl=a.ttl, unit=a.unit, min_prefix=a.min_prefix,
                   build_delay=a.build_delay)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"{'idx':>5} {'prompt':>9} {'read':>9} {'write':>9} {'hit%':>6}")
    for c in res["calls"]:
        print(f"{c['idx']:>5} {c['prompt_tokens']:>9} {c['cache_read_tokens']:>9} "
              f"{c['cache_write_tokens']:>9} {c['hit_rate'] * 100:>5.1f}%")
    s = res["summary"]
    print(f"\npreset={s['preset']} requests={s['requests']} "
          f"total_hit_rate={s['total_hit_rate'] * 100:.1f}% "
          f"({s['total_cache_read_tokens']}/{s['total_prompt_tokens']}) "
          f"zero_read_after_first={s['zero_read_after_first']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

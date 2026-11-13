"""Short live probe of a provider's prefix cache through an OpenAI-compatible endpoint.

Spends real money: run only with the owner's explicit approval for that run.

Sends a fixed synthetic prefix (~--prefix-tokens) plus a growing append-only
tail, then a request with an early byte changed, then (optionally) the same
prefix after a pause, and prints cached tokens per call as reported in usage
(prompt_tokens_details.cached_tokens / prompt_cache_hit_tokens / ...).

    MNEME_SMOKE_API_KEY=... python scripts/cache_smoke_real_api.py \\
        --base-url http://127.0.0.1:4000/v1 --model default --calls 6 [--pause 0]

The API key is read from the environment only and is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weftctx"))
import composition  # noqa: E402

FILLER = ("Это служебный текст для проверки кеша провайдера; он одинаков во всех запросах. "
          "This is filler text used to probe the provider prefix cache. ")


def _post(base_url: str, api_key: str, model: str, messages, timeout: float = 120.0):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": 1,
                       "temperature": 0}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8")).get("usage") or {}


def build_requests(prefix_tokens: int, calls: int):
    system = {"role": "system", "content": "Ответь одной буквой.\n" + FILLER * max(1, prefix_tokens // 30)}
    history, requests = [], []
    for i in range(calls):
        history = history + [{"role": "user", "content": f"Шаг {i}: просто ответь «ок»."},
                             {"role": "assistant", "content": "ок"}]
        requests.append(("append", [system] + history[:-1]))
    changed = dict(system, content=system["content"].replace("Ответь одной", "Ответь  одной", 1))
    requests.append(("early-byte-changed", [changed] + history[:-1]))
    requests.append(("original-again", [system] + history[:-1]))
    return requests


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix-tokens", type=int, default=8000)
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait before the last request (TTL probe)")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests")
    args = ap.parse_args(argv)
    api_key = os.environ.get("MNEME_SMOKE_API_KEY", "")
    if not api_key:
        print("set MNEME_SMOKE_API_KEY", file=sys.stderr)
        return 2

    requests = build_requests(args.prefix_tokens, args.calls)
    print(f"{'#':>2} {'kind':>20} {'prompt':>8} {'cached':>8} {'hit%':>6}")
    rows = []
    for i, (kind, messages) in enumerate(requests):
        if kind == "original-again" and args.pause:
            time.sleep(args.pause)
        usage = _post(args.base_url, api_key, args.model, messages)
        m = composition.extract_cache_metrics(usage)
        rows.append({"kind": kind, **m, "raw_usage_keys": sorted(usage)})
        hit = f"{100 * m['hit_rate']:.1f}" if m["hit_rate"] is not None else "n/a"
        print(f"{i:>2} {kind:>20} {m['prompt_tokens']:>8} {m['cache_read_tokens']:>8} {hit:>6}")
        time.sleep(args.delay)
    print(json.dumps({"rows": rows}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

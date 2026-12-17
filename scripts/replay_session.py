"""Offline replay of a real Hermes session through the mneme engine — no LLM calls.

Rebuilds the requests Hermes would have sent for the last N API calls of a
session (an API call happens after every user message and after every tool
result), runs each through ``select_context`` exactly as the host does, and
reports how much of each request is a byte-identical prefix of the previous
one — i.e. what a prefix cache could have served.

The engine ingests while it runs, so it NEVER works on the given plugin.db:
the database is copied to a temporary directory first (APFS clone on macOS).

Usage:
    python scripts/replay_session.py --state-db ~/mneme-diag/home/state.db \\
        --plugin-db ~/mneme-diag/home/plugins/weftctx/db/plugin.db \\
        --session <id> [--calls 6] [--context-window 1000000] \\
        [--system-file system.txt] [--requests-out requests.jsonl] [--json]

``--requests-out`` writes one JSON line per call ({"t", "messages"}) in the
format scripts/cache_sim.py reads.

Limitation: Hermes does not store the system prompt per session; without
--system-file a constant placeholder is used. Only its size differs from the
real request — it is the same on every call, as it is in Hermes.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

REPO = pathlib.Path(__file__).resolve().parent.parent
PLACEHOLDER_SYSTEM = "HOST SYSTEM PROMPT (placeholder, identical on every call). " * 300


def load_package():
    """Import the plugin directory as package ``weftctx_plugin`` (the plugin directory name may differ from the package alias)."""
    if "weftctx_plugin" in sys.modules:
        return sys.modules["weftctx_plugin"]
    hermes_agent = pathlib.Path.home() / ".hermes" / "hermes-agent"
    if hermes_agent.is_dir() and str(hermes_agent) not in sys.path:
        sys.path.append(str(hermes_agent))  # agent.context_engine base class (import only)
    spec = importlib.util.spec_from_file_location("weftctx_plugin", REPO / "__init__.py",
                                                  submodule_search_locations=[str(REPO)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["weftctx_plugin"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def load_messages(state_db: str, session_id: str) -> List[Dict[str, Any]]:
    """Active messages of a session in OpenAI chat format, with host uids and timestamps."""
    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT role, coalesce(api_content, content), tool_calls, tool_call_id, tool_name, "
            "timestamp, message_uid FROM messages WHERE session_id=? AND active=1 ORDER BY id",
            (session_id,)).fetchall()
    finally:
        conn.close()
    messages = []
    for role, content, tool_calls, tool_call_id, tool_name, ts, uid in rows:
        msg: Dict[str, Any] = {"role": role, "content": content or ""}
        if tool_calls:
            try:
                msg["tool_calls"] = json.loads(tool_calls)
            except ValueError:
                pass
        if tool_call_id:
            msg["tool_call_id"] = tool_call_id
        if role == "tool" and tool_name:
            msg["name"] = tool_name
        msg["_ts"], msg["_uid"] = ts, uid
        messages.append(msg)
    return messages


def api_call_boundaries(messages: List[Dict[str, Any]]) -> List[int]:
    """Prefix lengths at which the host calls the model: after a user message or a tool result
    that is followed by an assistant reply (or is the last message)."""
    cuts = []
    for i, msg in enumerate(messages):
        if msg["role"] in ("user", "tool"):
            nxt = messages[i + 1]["role"] if i + 1 < len(messages) else None
            if nxt in (None, "assistant"):
                cuts.append(i + 1)
    return cuts


def strip_private(msg: Dict[str, Any], keep_uid: bool) -> Dict[str, Any]:
    out = {k: v for k, v in msg.items() if not k.startswith("_")}
    if keep_uid and msg.get("_uid"):
        out["message_uid"] = msg["_uid"]  # persistence field Hermes passes in conversation_messages
    return out


def clone_db(src: str, dst_dir: str) -> str:
    dst = os.path.join(dst_dir, "plugin.db")
    for suffix in ("", "-wal", "-shm"):
        if not os.path.exists(src + suffix):
            continue
        if sys.platform == "darwin":
            subprocess.run(["cp", "-c", src + suffix, dst + suffix], check=True)
        else:
            shutil.copy2(src + suffix, dst + suffix)
    return dst


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    lo, hi = 0, n  # binary search on equal prefixes: O(n log n) slicing, fast enough
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def replay(state_db: str, plugin_db: str, session_id: str, calls: int, context_window: int,
           system_prompt: str, config_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pkg = load_package()
    from weftctx_plugin import composition  # noqa: E402
    from weftctx_plugin.config import PluginConfig  # noqa: E402
    from weftctx_plugin.engine import CustomRouterContextEngine  # noqa: E402
    from weftctx_plugin.observability import Observability  # noqa: E402
    del pkg

    messages = load_messages(state_db, session_id)
    cuts = api_call_boundaries(messages)[-calls:]
    workdir = tempfile.mkdtemp(prefix="mneme-replay-")
    try:
        db = clone_db(plugin_db, workdir)
        cfg = PluginConfig(config_overrides or {})
        with contextlib.redirect_stdout(sys.stderr):  # store prints 'Database initialized'
            engine = CustomRouterContextEngine(db_path=db, config=cfg)
        engine.observability = Observability(trace_path=os.path.join(workdir, "trace.jsonl"))
        engine.update_model("replay", context_window)
        engine.on_session_start(session_id)
        system = {"role": "system", "content": system_prompt}

        results, previous, last_cut = [], None, None
        for n in cuts:
            history = messages[:n]
            if last_cut is not None and history[-1]["role"] == "user":
                # A new user message means the previous turn finished: Hermes calls
                # on_turn_complete with the transcript up to (not incl.) this message.
                done = [strip_private(m, keep_uid=True) for m in history[:-1]]
                engine.on_turn_complete(done, usage=None)
            last_cut = n
            request = [system] + [strip_private(m, keep_uid=False) for m in history]
            conversation = [strip_private(m, keep_uid=True) for m in history]
            incoming = conversation[-1] if conversation[-1]["role"] == "user" else None
            started = time.perf_counter()
            selected = engine.select_context(request, conversation_messages=conversation,
                                             incoming_message=incoming, budget_tokens=context_window)
            elapsed = time.perf_counter() - started
            sent = selected if selected is not None else request
            serial = "".join(composition.canonical_message(m) for m in sent)
            comp = engine._compose(sent, exact=False)
            row = {
                "history_messages": n,
                "t": history[-1]["_ts"],
                "mode": getattr(engine, "_last_call_mode", None) or "?",
                "sent_messages": len(sent),
                "chars": len(serial),
                "approx_tokens": comp["zones"]["total"],
                "select_seconds": round(elapsed, 3),
                "messages": sent,
                "hashes": comp["hashes"],
            }
            cycle = getattr(getattr(engine, "sawtooth", None), "cycle", None)
            if cycle and str(row["mode"]).startswith("sawtooth"):
                row["cycle_id"], row["cycle_reason"] = cycle["cycle_id"], cycle["reason"]
            if row["mode"] == "sawtooth_rebuild":
                with open(engine.observability.trace_path, encoding="utf-8") as tf:
                    last = [json.loads(l) for l in tf if '"sawtooth_rebuild"' in l][-1]
                row["rebuild"] = {k: last.get(k) for k in ("topic", "seed_messages", "seed_tokens", "memory_tokens")}
            if previous is not None:
                shared = common_prefix(previous["serial"], serial)
                row["prefix_shared_chars"] = shared
                row["prefix_shared_pct"] = round(100.0 * shared / max(len(serial), 1), 2)
                row["changed_zones"] = sorted(k for k, v in comp["hashes"].items()
                                              if previous["hashes"].get(k) != v)
            results.append(row)
            previous = {"serial": serial, "hashes": comp["hashes"]}
        for executor in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(engine, executor, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    adjacent = [r["prefix_shared_pct"] for r in results if "prefix_shared_pct" in r]
    return {
        "session_id": session_id,
        "history_total": len(messages),
        "calls": results,
        "summary": {
            "calls": len(results),
            "modes": {m: sum(1 for r in results if r["mode"] == m) for m in {r["mode"] for r in results}},
            "mean_prefix_shared_pct": round(sum(adjacent) / len(adjacent), 2) if adjacent else None,
            "min_prefix_shared_pct": min(adjacent) if adjacent else None,
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-db", required=True)
    ap.add_argument("--plugin-db", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--context-window", type=int, default=1_000_000)
    ap.add_argument("--system-file")
    ap.add_argument("--config-json", help="JSON object of plugin config overrides")
    ap.add_argument("--requests-out")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    live = str(pathlib.Path.home() / ".hermes")
    for path in (args.state_db, args.plugin_db):
        if os.path.realpath(path).startswith(os.path.realpath(live) + os.sep):
            print(f"refusing to read the live Hermes home ({path}); replay a copy instead", file=sys.stderr)
            return 2
    system = pathlib.Path(args.system_file).read_text(encoding="utf-8") if args.system_file else PLACEHOLDER_SYSTEM
    overrides = json.loads(args.config_json) if args.config_json else None
    report = replay(args.state_db, args.plugin_db, args.session, args.calls,
                    args.context_window, system, overrides)

    if args.requests_out:
        with open(args.requests_out, "w", encoding="utf-8") as f:
            for row in report["calls"]:
                f.write(json.dumps({"t": row["t"], "messages": row["messages"]}, ensure_ascii=False) + "\n")
    for row in report["calls"]:
        row.pop("messages")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return 0
    print(f"session {report['session_id']}: {report['history_total']} messages, "
          f"replayed {report['summary']['calls']} API calls")
    print(f"{'hist':>6} {'mode':>9} {'sent':>6} {'~tokens':>9} {'shared%':>8} {'sec':>6}  changed zones")
    for row in report["calls"]:
        shared = f"{row['prefix_shared_pct']:.1f}" if "prefix_shared_pct" in row else "-"
        print(f"{row['history_messages']:>6} {row['mode']:>9} {row['sent_messages']:>6} "
              f"{row['approx_tokens']:>9} {shared:>8} {row['select_seconds']:>6.2f}  "
              f"{', '.join(row.get('changed_zones', []))}")
    s = report["summary"]
    print(f"\nmodes: {s['modes']}; shared prefix between adjacent calls: "
          f"mean {s['mean_prefix_shared_pct']}%, min {s['min_prefix_shared_pct']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

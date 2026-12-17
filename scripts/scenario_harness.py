"""Offline recall harness: is the evidence needed to answer a question still in the prompt?

No LLM calls. Each scenario (tests/scenarios/data/*.json) is a synthetic long chat plus
questions with exact evidence strings. For every question the harness feeds the session
to a fresh mneme engine the way a host would (select_context at API-call boundaries),
appends the question as the final user message, calls select_context once more and
checks whether every evidence string occurs in the assembled prompt.

Metric: evidence-in-context rate = share of questions whose evidence strings are ALL
present in the prompt the model would receive (system + memory blocks + tail + question).

Usage:
    python scripts/scenario_harness.py [--scenarios DIR] [--only NAME[,NAME]]
        [--context-window 40000] [--config-json '{"key": value}']
        [--ingest-stride N] [--tool-boundaries] [--embeddings off|live]
        [--fresh-replay] [--json] [--out FILE]

Ingestion runs once per scenario into a temp plugin.db; each question then works on a
copy of that db with a brand-new engine (``--fresh-replay`` re-feeds the whole session
per question instead: slower, same semantics). Nothing under ~/.hermes is touched; the
engine uses a temp db and a temp trace file.

--ingest-stride N: select_context is called only at every Nth user-message boundary
(default 1 = every one). The engine still ingests every message, because each call is
given the full history so far. --tool-boundaries adds the tool-result boundaries.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import importlib.util
import json
import logging
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

REPO = pathlib.Path(__file__).resolve().parent.parent
SCENARIOS_DIR = REPO / "tests" / "scenarios" / "data"
SYSTEM_PROMPT = "You are a helpful assistant."
MEMORY_HEADER = "[RETRIEVED CONTEXT]"
ZONES = ("system", "memory", "tail", "current")


def load_package():
    """Import the plugin directory as package ``weftctx_plugin`` (the plugin directory name may differ from the package alias).

    Reuses scripts/replay_session.py's loader; under pytest the conftest has already
    registered the package (and the host-class stubs), so this is a no-op there.
    """
    if "weftctx_plugin" in sys.modules:
        return sys.modules["weftctx_plugin"]
    spec = importlib.util.spec_from_file_location("replay_session_script", REPO / "scripts" / "replay_session.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_package()


# --------------------------------------------------------------------------- helpers

def api_call_boundaries(messages: List[Dict[str, Any]], tool_boundaries: bool = True) -> List[int]:
    """Prefix lengths at which a host calls the model (same rule as replay_session.py)."""
    cuts = []
    for i, msg in enumerate(messages):
        if msg["role"] == "user" or (tool_boundaries and msg["role"] == "tool"):
            nxt = messages[i + 1]["role"] if i + 1 < len(messages) else None
            if nxt in (None, "assistant"):
                cuts.append(i + 1)
    return cuts


def message_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content") or ""
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        text += "\n" + str(fn.get("name", "")) + " " + str(fn.get("arguments", ""))
    return text


def classify(prompt: List[Dict[str, Any]]) -> List[str]:
    """Zone of every prompt message, composition.compose-style: system / memory / tail / current."""
    zones = ["tail"] * len(prompt)
    last = len(prompt) - 1
    for i, m in enumerate(prompt):
        if i == 0 and m.get("role") == "system":
            zones[i] = "system"
        elif i == last:
            zones[i] = "current"
        elif m.get("role") == "user" and message_text(m).startswith(MEMORY_HEADER):
            zones[i] = "memory"
    return zones


def check_evidence(prompt: List[Dict[str, Any]], evidence: List[str]) -> Dict[str, Any]:
    texts = [message_text(m) for m in prompt]
    zones = classify(prompt)
    found: Dict[str, List[str]] = {}
    for ev in evidence:
        found[ev] = sorted({z for z, t in zip(zones, texts) if ev in t})
    missing = [ev for ev, z in found.items() if not z]
    return {
        "present": [ev for ev in evidence if found[ev]],
        "missing": missing,
        "found_in": found,
        "ok": not missing,
        "prompt_messages": len(prompt),
        "prompt_chars": sum(len(t) for t in texts),
        "prompt_tokens_est": sum(len(t) for t in texts) // 4,
    }


def _with_uids(name: str, turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, m in enumerate(turns):
        m = copy.deepcopy(m)
        m["message_uid"] = f"{name}-{i:04d}"  # persistence field Hermes passes in conversation_messages
        out.append(m)
    return out


def _request_view(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {k: v for k, v in m.items() if k != "message_uid"} for m in history]


def _shutdown(engine, wait: bool = True) -> None:
    """Stop background work. wait=True lets queued embedding batches finish writing
    first — copying the database while they still write gives a torn copy
    ("database disk image is malformed") and silently missing embeddings."""
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(engine, attr, None)
        if ex is not None:
            ex.shutdown(wait=wait, cancel_futures=not wait)


class _EmbedCache:
    """Disk cache of document embeddings (harness only): variant runs over the same scenarios
    re-embed identical texts, which dominates their run time."""

    def __init__(self, path: str):
        import sqlite3
        import threading
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=120)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v TEXT)")

    def wrap(self, indexer) -> None:
        import hashlib
        original = indexer.get_embeddings_batch
        model = f"{indexer.model_id}|{indexer.embedding_dim}"

        def batch(texts):
            keys = [hashlib.sha256((model + "\0" + (t or "")).encode()).hexdigest() for t in texts]
            out = [None] * len(texts)
            with self._lock:
                for i, k in enumerate(keys):
                    row = self._db.execute("SELECT v FROM emb WHERE k=?", (k,)).fetchone()
                    if row:
                        out[i] = json.loads(row[0])
            todo = [i for i, v in enumerate(out) if v is None]
            if todo:
                got = original([texts[i] for i in todo])
                with self._lock:
                    for i, v in zip(todo, got):
                        out[i] = v
                        if v:
                            self._db.execute("INSERT OR REPLACE INTO emb VALUES (?, ?)", (keys[i], json.dumps(v)))
                    self._db.commit()
            return out

        indexer.get_embeddings_batch = batch


_EMBED_CACHE: Optional[_EmbedCache] = None


class _Clock:
    """Event timestamps for scenarios with a ``timeline`` ([[message_index, offset_days], ...]):
    the store stamps events with now(), so ingest runs under a shifted clock."""

    def __init__(self):
        self.now = None

    def install(self, engine) -> None:
        import datetime as _dt
        mod = sys.modules[type(engine.store).__module__]
        clock = self
        real = _dt.datetime

        class _DT(real):
            @classmethod
            def now(cls, tz=None):
                return clock.now.astimezone(tz) if clock.now is not None else real.now(tz)

        shim = type(sys)("datetime_shim")
        shim.__dict__.update(_dt.__dict__)
        shim.datetime = _DT
        mod.datetime = shim

    def set_for(self, timeline, index: int) -> None:
        import datetime as _dt
        if not timeline:
            self.now = None
            return
        offset = 0
        for start, days in timeline:
            if index >= start:
                offset = days
        # seconds keep the original order inside a visit
        self.now = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(days=offset, seconds=index - 600)


def make_engine(workdir: str, db_path: str, session: str, context_window: int,
                overrides: Dict[str, Any], embeddings: str):
    load_package()
    from weftctx_plugin.config import PluginConfig
    from weftctx_plugin.engine import CustomRouterContextEngine
    from weftctx_plugin.observability import Observability

    cfg = PluginConfig(overrides)
    with contextlib.redirect_stdout(io.StringIO()):  # store prints "Database initialized ..."
        eng = CustomRouterContextEngine(db_path=db_path, config=cfg)
    eng.observability = Observability(trace_path=os.path.join(workdir, f"trace-{os.path.basename(db_path)}.jsonl"))
    if embeddings != "live":
        eng.indexer.get_embedding = lambda text: None
        eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    elif _EMBED_CACHE is not None:
        _EMBED_CACHE.wrap(eng.indexer)
    eng.update_model("harness", context_window)
    eng.on_session_start(session)
    return eng


def feed_session(engine, history: List[Dict[str, Any]], context_window: int,
                 stride: int, tool_boundaries: bool, timeline=None) -> int:
    """Replay the session through the engine like a host. Returns the number of select_context calls."""
    clock = None
    if timeline:
        clock = _Clock()
        clock.install(engine)
    cuts = api_call_boundaries(history, tool_boundaries)
    user_cuts = [n for n in cuts if history[n - 1]["role"] == "user"]
    # stride applies to user-message boundaries; tool boundaries (if enabled) are all kept
    keep_user = set(user_cuts[::max(1, stride)])
    calls, first = 0, True
    for n in cuts:
        is_user = history[n - 1]["role"] == "user"
        if is_user and n not in keep_user:
            continue
        sub = history[:n]
        if is_user and not first:
            engine.on_turn_complete(copy.deepcopy(sub[:-1]), usage=None)
        first = False
        incoming = copy.deepcopy(sub[-1]) if is_user else None
        if clock:
            clock.set_for(timeline, n - 1)
        engine.select_context(_request_view(sub), conversation_messages=copy.deepcopy(sub),
                              incoming_message=incoming, budget_tokens=context_window)
        calls += 1
    if clock:
        _shutdown(engine)  # queued writes must still see the shifted clock
        clock.now = None
    return calls


def ask_question(engine, history: List[Dict[str, Any]], ask: str, context_window: int, name: str):
    """Append the question as the final user message and return (prompt, mode, seconds)."""
    engine.on_turn_complete(copy.deepcopy(history), usage=None)
    q = {"role": "user", "content": ask, "message_uid": f"{name}-q"}
    full = history + [q]
    t0 = time.perf_counter()
    selected = engine.select_context(_request_view(full), conversation_messages=copy.deepcopy(full),
                                     incoming_message=copy.deepcopy(q), budget_tokens=context_window)
    secs = time.perf_counter() - t0
    prompt = selected if selected is not None else _request_view(full)
    return prompt, getattr(engine, "_last_call_mode", None) or "?", secs


def _copy_db(src: str, dst: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(src + suffix):
            shutil.copy2(src + suffix, dst + suffix)


def _rate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    hits = sum(1 for r in rows if r["ok"])
    return {"questions": n, "hits": hits, "rate": round(hits / n, 4) if n else None}


def _by_depth(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {d: _rate([r for r in rows if r["depth"] == d]) for d in ("early", "middle", "recent")
            if any(r["depth"] == d for r in rows)}


# --------------------------------------------------------------------------- runner

def run_scenario(scenario: Dict[str, Any], *, context_window: int = 40000,
                 overrides: Optional[Dict[str, Any]] = None, ingest_stride: int = 1,
                 tool_boundaries: bool = False, embeddings: str = "off",
                 fresh_replay: bool = False, max_questions: Optional[int] = None) -> Dict[str, Any]:
    name = scenario["name"]
    history = _with_uids(name, scenario["turns"])
    cfg = {"llm_enrichment_enabled": False, "reranker_enabled": False}
    cfg.update(overrides or {})
    questions = scenario["questions"][:max_questions] if max_questions else scenario["questions"]
    session_tokens = sum(len(message_text(m)) for m in history) // 4
    workdir = tempfile.mkdtemp(prefix="mneme-scenario-")
    rows: List[Dict[str, Any]] = []
    ingest_secs = 0.0
    try:
        base_db = os.path.join(workdir, "base", "plugin.db")
        os.makedirs(os.path.dirname(base_db))
        if not fresh_replay:
            t0 = time.perf_counter()
            eng = make_engine(workdir, base_db, name, context_window, cfg, embeddings)
            feed_session(eng, history, context_window, ingest_stride, tool_boundaries, scenario.get("timeline"))
            _shutdown(eng)
            ingest_secs = time.perf_counter() - t0
        for qi, q in enumerate(questions):
            qdir = os.path.join(workdir, f"q{qi}")
            os.makedirs(qdir)
            db = os.path.join(qdir, "plugin.db")
            t0 = time.perf_counter()
            if fresh_replay:
                eng = make_engine(workdir, db, name, context_window, cfg, embeddings)
                feed_session(eng, history, context_window, ingest_stride, tool_boundaries, scenario.get("timeline"))
            else:
                _copy_db(base_db, db)
                eng = make_engine(workdir, db, name, context_window, cfg, embeddings)
            try:
                prompt, mode, select_secs = ask_question(eng, history, q["ask"], context_window, name)
            finally:
                _shutdown(eng)
            res = check_evidence(prompt, q["evidence"])
            rows.append({"id": q["id"], "depth": q["depth"], "topic": q["topic"], "ask": q["ask"],
                         "mode": mode, "select_seconds": round(select_secs, 3),
                         "seconds": round(time.perf_counter() - t0, 3), **res})
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return {"name": name, "description": scenario.get("description", ""), "messages": len(history),
            "session_tokens_est": session_tokens, "results": rows, "ingest_seconds": round(ingest_secs, 2),
            **_rate(rows), "by_depth": _by_depth(rows)}


def run(scenarios_dir=SCENARIOS_DIR, *, only: Optional[List[str]] = None, context_window: int = 40000,
        config_overrides: Optional[Dict[str, Any]] = None, ingest_stride: int = 1,
        tool_boundaries: bool = False, embeddings: str = "off", fresh_replay: bool = False,
        max_questions: Optional[int] = None) -> Dict[str, Any]:
    """Run every scenario file in ``scenarios_dir`` and return the report dict.

    Keys: ``options``, ``scenarios`` (per scenario: name, messages, session_tokens_est,
    results[...], questions (count), hits, rate, by_depth), ``overall`` (questions, hits, rate,
    by_depth), ``seconds``.
    """
    started = time.perf_counter()
    paths = sorted(pathlib.Path(scenarios_dir).glob("*.json"))
    if only:
        paths = [p for p in paths if p.stem in only]
    scenarios = []
    for path in paths:
        scenario = json.loads(path.read_text(encoding="utf-8"))
        scenarios.append(run_scenario(
            scenario, context_window=context_window, overrides=config_overrides, ingest_stride=ingest_stride,
            tool_boundaries=tool_boundaries, embeddings=embeddings, fresh_replay=fresh_replay,
            max_questions=max_questions))
    all_rows = [q for s in scenarios for q in s["results"]]
    return {
        "options": {"context_window": context_window, "config_overrides": config_overrides or {},
                    "ingest_stride": ingest_stride, "tool_boundaries": tool_boundaries,
                    "embeddings": embeddings, "fresh_replay": fresh_replay},
        "scenarios": scenarios,
        "overall": {**_rate(all_rows), "by_depth": _by_depth(all_rows)},
        "seconds": round(time.perf_counter() - started, 1),
    }


# --------------------------------------------------------------------------- output

def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:5.1f}%"


def print_report(report: Dict[str, Any]) -> None:
    opts = report["options"]
    print(f"context window {opts['context_window']}, embeddings={opts['embeddings']}, "
          f"stride={opts['ingest_stride']}, tool_boundaries={opts['tool_boundaries']}")
    for s in report["scenarios"]:
        print(f"\n== {s['name']}: {s['messages']} messages, ~{s['session_tokens_est']} session tokens")
        print(f"{'question':<16} {'depth':<7} {'ok':<3} {'~tok':>7} {'mode':<9} {'found in':<22} missing")
        for q in s["results"]:
            zones = sorted({z for zs in q["found_in"].values() for z in zs})
            print(f"{q['id']:<16} {q['depth']:<7} {'yes' if q['ok'] else 'NO':<3} {q['prompt_tokens_est']:>7} "
                  f"{q['mode']:<9} {','.join(zones) or '-':<22} {'; '.join(q['missing'])}")
        depth = ", ".join(f"{d} {v['hits']}/{v['questions']}" for d, v in s["by_depth"].items())
        print(f"-> {s['hits']}/{s['questions']} = {_pct(s['rate'])}   ({depth})")
    o = report["overall"]
    depth = ", ".join(f"{d} {_pct(v['rate']).strip()} ({v['hits']}/{v['questions']})" for d, v in o["by_depth"].items())
    print(f"\nOVERALL evidence-in-context: {o['hits']}/{o['questions']} = {_pct(o['rate'])}   by depth: {depth}")
    print(f"elapsed {report['seconds']}s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default=str(SCENARIOS_DIR))
    ap.add_argument("--only", help="comma-separated scenario names")
    ap.add_argument("--context-window", type=int, default=40000)
    ap.add_argument("--config-json", help="JSON object of plugin config overrides")
    ap.add_argument("--ingest-stride", type=int, default=1)
    ap.add_argument("--tool-boundaries", action="store_true")
    ap.add_argument("--embeddings", choices=("off", "live"), default="off")
    ap.add_argument("--fresh-replay", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--embed-cache", help="sqlite file caching document embeddings across runs")
    args = ap.parse_args(argv)
    global _EMBED_CACHE
    if args.embed_cache:
        _EMBED_CACHE = _EmbedCache(args.embed_cache)
    logging.basicConfig(level=logging.ERROR)
    report = run(args.scenarios, only=args.only.split(",") if args.only else None,
                 context_window=args.context_window,
                 config_overrides=json.loads(args.config_json) if args.config_json else None,
                 ingest_stride=args.ingest_stride, tool_boundaries=args.tool_boundaries,
                 embeddings=args.embeddings, fresh_replay=args.fresh_replay)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

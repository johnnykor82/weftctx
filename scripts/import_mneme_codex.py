#!/usr/bin/env python3
"""Перенос старой памяти mneme (адаптер Codex) в WeftCtx.

Старая служба сохраняла хуки Codex текстом в своей SQLite. Скрипт читает эту
базу только для чтения, собирает из каждой записи такой же payload, какой
прислал бы живой хук, и кладёт конверты в <home>/inbox/codex/ — ровно в тот
формат, который читает worker. Затем один раз запускает worker в этом
процессе, и события попадают в обычную базу WeftCtx с исходными датами.

    python scripts/import_mneme_codex.py OLD_DB --dry-run
    python scripts/import_mneme_codex.py OLD_DB

Векторы при импорте не считаются: после него нужен `weftctx reindex`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, TextIO, Tuple

# From a checkout the package lives next to scripts/ (same as the other
# one-off tools); from an installed copy this line changes nothing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HOOK_PREFIX = "Codex hook "
IMPORT_PREFIX = "import-mneme-"
# A live worker holds flock on this file; a second one cannot share the queue.
LOCK_WAIT_SECONDS = 600.0
LOCK_POLL_SECONDS = 2.0
AGENT = "codex"

# Content lines the old adapter wrote, in the order they appear. The
# multiline ones run to the end of the text: the prompt, the tool response
# and the assistant message may all contain newlines.
_FIELDS = (
    ("Session source: ", "source", False),
    ("Model: ", "model", False),
    ("CWD: ", "cwd", False),
    ("Permission mode: ", "permission_mode", False),
    ("Prompt: ", "prompt", True),
    ("Tool: ", "tool_name", False),
    ("Tool input: ", "tool_input", False),
    ("Tool response: ", "tool_response", True),
    ("Assistant message: ", "assistant_message", True),
    ("Reason: ", "reason", True),
    ("Payload keys: ", "payload_keys", False),
)

_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                   r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


# ------------------------------------------------------------------ old db


def _normalise_ts(value: Any) -> Optional[str]:
    """Old ISO timestamp as +00:00; None when it cannot be read."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return moment.astimezone(datetime.timezone.utc).isoformat()


def _connect_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _json_object(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        loaded = json.loads(value)
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _parse_hook_text(text: str) -> Tuple[Optional[str], Dict[str, str]]:
    """`Codex hook <Event>` plus its field lines → (event, fields)."""
    lines = (text or "").splitlines()
    if not lines or not lines[0].startswith(HOOK_PREFIX):
        return None, {}
    name = lines[0][len(HOOK_PREFIX):].strip()
    fields: Dict[str, str] = {}
    index = 1
    while index < len(lines):
        line = lines[index]
        for prefix, key, multiline in _FIELDS:
            if not line.startswith(prefix):
                continue
            if multiline:
                fields[key] = "\n".join([line[len(prefix):], *lines[index + 1:]])
                index = len(lines)
            else:
                fields[key] = line[len(prefix):]
                index += 1
            break
        else:
            index += 1
    return (name or None), fields


def _row_hook(row: sqlite3.Row) -> Tuple[Optional[str], Dict[str, str]]:
    """One old row as (hook event name, content fields); None when skipped.

    `CODEX_HOOK` rows carry the hook text verbatim; the two older capture
    modes kept the text alone and only imply the event.
    """
    kind = str(row["type"] or "").upper()
    role = str(row["role"] or "").lower()
    text = row["content_text"] or ""
    if kind == "CODEX_HOOK":
        return _parse_hook_text(text)
    if kind == "USER_MESSAGE":
        return "UserPromptSubmit", {"prompt": text}
    if kind in ("ASSISTANT_MESSAGE", "MESSAGE") and role == "assistant":
        return "Stop", {"assistant_message": text}
    return None, {}


def _session_cwd(meta: Dict[str, Any]) -> Optional[str]:
    """sessions.data.metadata.cwd, else project_isolation_key, else None."""
    data = meta.get("data")
    metadata = data.get("metadata") if isinstance(data, dict) else None
    cwd = metadata.get("cwd") if isinstance(metadata, dict) else None
    if isinstance(cwd, str) and cwd:
        return cwd
    project = meta.get("project_isolation_key")
    return project if isinstance(project, str) and project else None


def _tool_input(raw: Optional[str]) -> Dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        loaded = json.loads(raw)
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _payload(event: str, fields: Dict[str, str], meta: Dict[str, Any],
             base: Dict[str, Any]) -> Dict[str, Any]:
    """A hook payload with the fields a live Codex hook sends for this event."""
    payload = dict(base, hook_event_name=event)
    if event == "SessionStart":
        payload["source"] = (fields.get("source") or meta.get("codex_hook_source")
                             or "startup")
    elif event == "UserPromptSubmit":
        payload["prompt"] = fields.get("prompt") or ""
    elif event == "PostToolUse":
        payload["tool_name"] = fields.get("tool_name") or meta.get("tool_name") or ""
        payload["tool_input"] = _tool_input(fields.get("tool_input"))
        payload["tool_response"] = fields.get("tool_response") or ""
        payload["tool_use_id"] = meta.get("tool_use_id")
    elif event == "Stop":
        payload["last_assistant_message"] = fields.get("assistant_message") or ""
    elif event in ("PreCompact", "PostCompact"):
        # The old text kept no trigger value; "auto" is what Codex reports
        # for the compactions this capture mode was recording.
        payload["trigger"] = "auto"
    elif event == "SessionEnd":
        payload["reason"] = fields.get("reason") or None
    return payload


def _build_session(session_id: str, rows: List[sqlite3.Row],
                   meta: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild one old session as an ordered list of hook payloads."""
    parsed: List[Tuple[str, str, Dict[str, str], sqlite3.Row]] = []
    skipped_rows = 0
    undated = 0
    for row in rows:
        ts = _normalise_ts(row["timestamp"])
        if ts is None:
            undated += 1
            continue
        event, fields = _row_hook(row)
        if event is None or event not in ("SessionStart", "UserPromptSubmit", "PostToolUse",
                                          "Stop", "PreCompact", "PostCompact", "SessionEnd"):
            skipped_rows += 1
            continue
        parsed.append((ts, event, fields, row))
    parsed.sort(key=lambda item: item[0])
    if not parsed:
        return {"session_id": session_id, "events": [], "kinds": Counter(),
                "skipped_rows": skipped_rows, "undated": undated,
                "first_ts": None, "last_ts": None}

    start = next((fields for _ts, event, fields, _row in parsed
                  if event == "SessionStart"), None)
    cwd = (start or {}).get("cwd") or _session_cwd(meta)
    model = (start or {}).get("model") or None
    permission = (start or {}).get("permission_mode") or None
    turn_id = parsed[0][3]["turn_id"]

    events: List[Tuple[str, str, Dict[str, Any]]] = []
    if start is None:
        # A session without a SessionStart still needs one: the worker takes
        # the session's cwd and host_meta from that event.
        base = {"session_id": session_id, "turn_id": turn_id, "cwd": cwd,
                "transcript_path": None}
        fields = {"source": "startup"}
        if model:
            base["model"] = model
        if permission:
            base["permission_mode"] = permission
        events.append((parsed[0][0], "SessionStart",
                       _payload("SessionStart", fields, {}, base)))
    for ts, event, fields, row in parsed:
        row_meta = _json_object(row["event_json"]).get("metadata")
        row_meta = row_meta if isinstance(row_meta, dict) else {}
        base = {"session_id": session_id, "turn_id": row["turn_id"], "cwd": cwd,
                "transcript_path": None}
        if model:
            base["model"] = model
        # A session without its SessionStart still knows its mode from the
        # per-event metadata.
        mode = permission or row_meta.get("permission_mode")
        if mode:
            base["permission_mode"] = mode
        events.append((ts, event, _payload(event, fields, row_meta, base)))

    kinds = Counter(event for _ts, event, _payload in events)
    return {"session_id": session_id, "events": events, "kinds": kinds,
            "skipped_rows": skipped_rows, "undated": undated,
            "first_ts": events[0][0], "last_ts": events[-1][0]}


def _read_old_db(path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[sqlite3.Row]]]:
    conn = _connect_readonly(path)
    try:
        sessions: Dict[str, Dict[str, Any]] = {}
        for row in conn.execute(
                "SELECT session_id, data, project_isolation_key FROM sessions"):
            sessions[row["session_id"]] = {
                "data": _json_object(row["data"]),
                "project_isolation_key": row["project_isolation_key"],
            }
        grouped: Dict[str, List[sqlite3.Row]] = {}
        for row in conn.execute(
                "SELECT rowid, event_id, session_id, turn_id, type, role, timestamp, "
                "content_text, event_json FROM events "
                "ORDER BY timestamp, created_at_ms, rowid"):
            grouped.setdefault(row["session_id"], []).append(row)
    finally:
        conn.close()
    return sessions, grouped


# ------------------------------------------------------------------ target


def _target_has_session(db_path: Path, session_key: str) -> bool:
    if not db_path.is_file():
        return False
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT 1 FROM sessions WHERE session_id = ?",
                           (session_key,)).fetchone()
        return row is not None
    finally:
        conn.close()


def _import_path(home: str, session_id: str) -> str:
    return os.path.join(home, "inbox", AGENT, f"{IMPORT_PREFIX}{session_id}.jsonl")


def _write_queue(path: str, events: Iterable[Tuple[str, str, Dict[str, Any]]],
                 machine: Optional[str] = None) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = []
    for ts, event, payload in events:
        envelope = {"v": 1, "ts": ts, "agent": AGENT, "event": event, "payload": payload}
        if machine:
            # The old memory came from this laptop (§20): the sessions carry
            # `codex@<machine>` in search results and in the brief.
            envelope["machine"] = machine
        lines.append(json.dumps(envelope, ensure_ascii=False,
                                separators=(",", ":")) + "\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(lines)
    return len(lines)


def _wait_for_queue_lock(home: str) -> bool:
    """True when no live worker holds the codex queue; False after the timeout."""
    from weftctx import inbox

    deadline = time.monotonic() + LOCK_WAIT_SECONDS
    started = time.monotonic()
    announced = False
    while inbox.worker_running(home, AGENT):
        if time.monotonic() >= deadline:
            return False
        if not announced:
            print(f"Очередь codex занята живым worker — ждём до {int(LOCK_WAIT_SECONDS)} с…",
                  flush=True)
            announced = True
        time.sleep(min(LOCK_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
    if announced:
        print(f"Очередь освободилась через {int(time.monotonic() - started)} с.", flush=True)
    return True


def _run_worker(home: str) -> Optional[Dict[str, Any]]:
    """One in-process worker pass over the codex queue; None when blocked."""
    from weftctx.config import PluginConfig
    from weftctx.worker import Worker

    if not _wait_for_queue_lock(home):
        print("Очередь codex всё ещё занята живым worker. Файлы импорта остались на месте — "
              "он обработает их сам. Импорт можно проверить позже.")
        return None
    # The user's config.yaml stays authoritative; only these two switches are
    # forced: vectors are a separate (long) step, and enrichment must not run
    # per tool call over a whole imported session.
    config = PluginConfig({"embedding_enabled": False, "enricher_every_n_tool_calls": 0})
    worker = Worker(home=home, agents=[AGENT], config=config)
    try:
        return worker.run_once()
    finally:
        worker.close()


# ------------------------------------------------------------------ report


def _format_kinds(kinds: Counter) -> str:
    return ", ".join(f"{name} {count}" for name, count in sorted(kinds.items()))


def run(old_db: Path, home: str, dry_run: bool = False,
        include_smoke: bool = False, out: Optional[TextIO] = None,
        machine: Optional[str] = None) -> int:
    out = out or sys.stdout
    db_path = Path(home) / "db" / "plugin.db"
    sessions, grouped = _read_old_db(old_db)

    print("Импорт памяти mneme (Codex) → WeftCtx", file=out)
    print(f"Старая база: {old_db}", file=out)
    print(f"Папка данных: {home}", file=out)

    plan: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str]] = []
    for session_id, rows in grouped.items():
        if not _UUID.match(str(session_id or "")):
            if not include_smoke:
                skipped.append((str(session_id),
                                "не UUID — похоже на старый smoke-тест "
                                "(--include-smoke, чтобы всё же взять)"))
                continue
        built = _build_session(str(session_id), rows, sessions.get(session_id) or {})
        if not built["events"]:
            skipped.append((str(session_id), "нет событий, пригодных для импорта"))
            continue
        key = f"{AGENT}:{session_id}"
        if _target_has_session(db_path, key):
            skipped.append((str(session_id), f"уже есть в базе как {key} "
                                             "(живой захват или прошлый импорт)"))
            continue
        path = _import_path(home, str(session_id))
        if os.path.exists(path):
            skipped.append((str(session_id), f"файл импорта уже существует: {path}"))
            continue
        built["path"] = path
        plan.append(built)

    total = len(grouped)
    print(f"Сессий с событиями: {total}; к импорту: {len(plan)}; пропущено: {len(skipped)}",
          file=out)

    all_kinds: Counter = Counter()
    first_ts: Optional[str] = None
    last_ts: Optional[str] = None
    for item in plan:
        all_kinds.update(item["kinds"])
        if first_ts is None or item["first_ts"] < first_ts:
            first_ts = item["first_ts"]
        if last_ts is None or item["last_ts"] > last_ts:
            last_ts = item["last_ts"]
    for item in plan:
        cwd = ""
        start = next((payload for _ts, event, payload in item["events"]
                      if event == "SessionStart"), None)
        if start and start.get("cwd"):
            cwd = f", cwd {start['cwd']}"
        print(f"  {item['session_id']}: событий {len(item['events'])}, "
              f"с {item['first_ts']} по {item['last_ts']}{cwd}", file=out)
    if skipped:
        print("Пропущено:", file=out)
        for session_id, reason in skipped:
            print(f"  {session_id}: {reason}", file=out)

    print(f"События по видам: {_format_kinds(all_kinds) or '—'}", file=out)
    if first_ts:
        print(f"Диапазон дат: {first_ts} — {last_ts}", file=out)
    service_rows = sum(item["skipped_rows"] for item in plan)
    undated = sum(item["undated"] for item in plan)
    print(f"Пропущено записей внутри сессий: служебных (MEMORY_READ и др.) "
          f"{service_rows}, без читаемой даты {undated}.", file=out)

    if dry_run:
        print("Пробный запуск: ничего не записано. Уберите --dry-run, чтобы импортировать.",
              file=out)
        return 0

    if not plan:
        print("Новых сессий нет: всё уже импортировано.", file=out)
        return 0

    written = 0
    for item in plan:
        written += _write_queue(item["path"], item["events"], machine)
    print(f"Записей в очередь: {written} (файлов {len(plan)}).", file=out)

    stats = _run_worker(home)
    if stats is None:
        return 1
    if stats.get("skipped_agents"):
        print("Worker не смог взять очередь codex. Файлы импорта остались на месте — "
              "живой worker обработает их сам.", file=out)
        return 1
    print(f"Worker: файлов {stats.get('files', 0)}, строк {stats.get('lines', 0)}, "
          f"ошибок {stats.get('errors', 0)}.", file=out)
    print("Готово. Векторы импортированных событий не считались — выполните: "
          "weftctx reindex", file=out)
    return 0 if not stats.get("errors") else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Переносит память старого mneme (адаптер Codex) в WeftCtx.")
    parser.add_argument("old_db", type=Path, help="SQLite старой службы mneme")
    parser.add_argument("--home", help="папка данных WeftCtx (по умолчанию WEFTCTX_HOME "
                                       "или ~/.weftctx)")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="только показать, что будет импортировано")
    parser.add_argument("--include-smoke", action="store_true", dest="include_smoke",
                        help="взять и сессии с не-UUID id (старые smoke-тесты)")
    parser.add_argument("--machine", help="имя ноутбука, откуда переносится память: "
                                          "попадёт в подпись сессий (codex@имя)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    home = args.home or os.environ.get("WEFTCTX_HOME") or os.path.expanduser("~/.weftctx")
    if not args.old_db.is_file():
        print(f"Старая база не найдена: {args.old_db}", file=sys.stderr)
        return 2
    # config resolves its folder at import: point it at the same home the
    # queue and the database use, so config.yaml is the user's own.
    os.environ["WEFTCTX_HOME"] = home
    try:
        return run(args.old_db, home, dry_run=args.dry_run,
                   include_smoke=args.include_smoke, machine=args.machine)
    except sqlite3.Error as error:
        print(f"Ошибка чтения базы: {error}", file=sys.stderr)
        return 1
    except ImportError as error:
        print(f"Не найден пакет weftctx: {error}. Запустите скрипт из репозитория "
              "или установите пакет (pip install weftctx).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

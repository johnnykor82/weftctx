"""`weftctx doctor`: what works, what does not, and what to do — in plain Russian.

The check is read-only: the database is opened with `mode=ro`, nothing is
migrated or created, and no queue file is touched. The only network calls are
one short probe per configured service; `--no-probe` turns even those off.

The output is written for a non-programmer: each check starts with ✓ (works),
! (works, but worth attention) or ✗ (broken), followed by one sentence. For !
and ✗ the next line says what to do. The first line is the mode (§12: without
embeddings, the reranker or the internal LLM the engine works in a LIMITED
mode), the last line is the summary; the exit code is 1 only when something
is broken (✗).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

import yaml

from . import backfill, health, inbox, remote, services
from .config import PluginConfig, cfg_value, flatten_yaml
from .dbopen import connect_readonly
from .services import (LIMITED_HEADER, LOSSES, chat_completions_url, embedding_url,
                       probe_embedding, probe_llm, probe_reranker)

OK = "✓"
WARN = "!"
BAD = "✗"


@dataclass(frozen=True)
class _Spec:
    """One of the three services and the registry keys that describe it."""

    key: str
    title: str
    enabled: str
    endpoint: str
    model: str
    api_key: str


SPECS = (
    _Spec("embedding", "Эмбеддинги", "embedding_enabled", "embedding_endpoint",
          "embedding_model", "embedding_api_key"),
    _Spec("reranker", "Реранкер", "reranker_enabled", "reranker_endpoint",
          "reranker_model", "reranker_api_key"),
    _Spec("enrichment", "Языковая модель", "llm_enrichment_enabled", "enricher_endpoint",
          "enricher_model", "enricher_api_key"),
)


class _Report:
    """Collects the three kinds of check lines and counts the last two."""

    def __init__(self, out: TextIO):
        self.out = out
        self.warnings = 0
        self.errors = 0

    def ok(self, text: str) -> None:
        print(f"{OK} {text}", file=self.out)

    def warn(self, text: str, action: Optional[str] = None) -> None:
        self.warnings += 1
        print(f"{WARN} {text}", file=self.out)
        if action:
            print(f"    Что сделать: {action}", file=self.out)

    def bad(self, text: str, action: Optional[str] = None) -> None:
        self.errors += 1
        print(f"{BAD} {text}", file=self.out)
        if action:
            print(f"    Что сделать: {action}", file=self.out)

    def line(self, text: str = "") -> None:
        print(text, file=self.out)


# --------------------------------------------------------------------- entry


def run_doctor(home: Any, out: TextIO = sys.stdout, probe: bool = True) -> int:
    """Check one data folder; return 0 when nothing is broken, 1 otherwise."""
    home = os.path.abspath(os.path.expanduser(str(home or "")))
    report = _Report(out)
    config, config_state = _load_config(home)
    db_path = os.path.join(home, "db", "plugin.db")

    if remote.is_laptop(config):
        return _laptop_doctor(report, home, config, config_state, probe)

    missing = health.missing_services(config, memory_only=True)
    results: Dict[str, Optional[services.ProbeResult]] = {}
    endpoints: Dict[str, List[str]] = {}
    dead: List[str] = []
    for spec in SPECS:
        if spec.key in missing:
            continue
        if not probe:
            results[spec.key] = None
            endpoints[spec.key] = []
            continue
        try:
            result, lookup = _probe(spec, config)
        except Exception:  # a probe bug must not hide the rest of the check
            result, lookup = services.ProbeResult(False, "проверка не удалась"), []
        results[spec.key] = result
        endpoints[spec.key] = lookup
        if not result.ok:
            dead.append(spec.key)

    report.line(f"Режим: {services.mode_text(missing, dead)}")
    if missing or dead:
        report.line(LIMITED_HEADER)
        shown: List[str] = []
        for name in list(missing) + dead:
            if name in shown:
                continue
            shown.append(name)
            report.line(LOSSES.get(name, ""))
        report.line("Что сделать: weftctx setup")
    report.line()

    report.ok(f"Папка данных: {home}. Поменять: переменная WEFTCTX_HOME.")
    _check_config(report, home, config_state)

    conn = _check_database(report, db_path)
    try:
        _check_services(report, config, missing, results, endpoints, db_path)
        _check_vectors(report, config, missing, conn, db_path)
        _check_agents(report, home)
        _check_queue(report, home, conn)
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    report.line()
    return _finish(report)


def _finish(report: _Report) -> int:
    """Print the summary line and turn the counters into an exit code."""
    if report.errors:
        report.line(f"Итого: {_plural(report.warnings, 'замечание', 'замечания', 'замечаний')}, "
                    f"{_plural(report.errors, 'ошибка', 'ошибки', 'ошибок')}.")
        return 1
    if report.warnings:
        report.line(f"Итого: {_plural(report.warnings, 'замечание', 'замечания', 'замечаний')}, 0 ошибок.")
        return 0
    report.line("Итого: всё в порядке.")
    return 0


# ------------------------------------------------------------------- config


def _load_config(home: str):
    """Config from `<home>/config.yaml`; second value: ok / missing / bad."""
    path = os.path.join(home, "config.yaml")
    if not os.path.exists(path):
        return PluginConfig(), "missing"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config.yaml is not a mapping")
    except Exception:
        return PluginConfig(), "bad"
    try:
        return PluginConfig(flatten_yaml(loaded)), "ok"
    except Exception:
        return PluginConfig(), "bad"


def _check_config(report: _Report, home: str, state: str) -> None:
    path = os.path.join(home, "config.yaml")
    if state == "missing":
        report.warn("Файл настроек config.yaml не найден: сейчас действуют встроенные "
                    "значения — адреса сервисов автора.", "weftctx setup")
    elif state == "bad":
        report.bad("Файл настроек config.yaml не читается.",
                   "исправь файл или запусти weftctx setup")
    else:
        report.ok(f"Файл настроек: {path}.")


# ----------------------------------------------------------------- database


def _check_database(report: _Report, db_path: str):
    """Open the database read-only and describe it; None when there is none."""
    if not os.path.exists(db_path):
        report.warn("Базы пока нет: она появится с первым событием.")
        return None
    try:
        # Read-only: the check must not create, migrate or rewrite anything.
        conn = connect_readonly(db_path)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as error:
        report.bad(f"База не открывается: {error}.",
                   "проверь файл базы и права на папку данных")
        return None
    try:
        events = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        report.ok(f"База: {db_path}, {_size(db_path)}, событий {_ru(events)}.")
    except sqlite3.Error as error:
        report.bad(f"Не удалось прочитать базу: {error}.",
                   "проверь файл базы и права на папку данных")
        return conn
    try:
        rows = conn.execute(
            "SELECT COALESCE(NULLIF(agent, ''), 'hermes') AS name, COUNT(*) AS total "
            "FROM sessions GROUP BY name ORDER BY name").fetchall()
    except sqlite3.Error as error:
        report.bad(f"Не удалось посчитать сессии: {error}.")
        return conn
    if not rows:
        report.ok("Сессий пока нет.")
    else:
        report.ok("Сессии по агентам: "
                  + ", ".join(f"{row['name']} — {_ru(row['total'])}" for row in rows) + ".")
    return conn


# ----------------------------------------------------------------- services


def _probe(spec: _Spec, config: Any):
    """One probe plus the endpoint strings the shared breaker may know it by."""
    endpoint = services.text(cfg_value(config, spec.endpoint))
    model = services.text(cfg_value(config, spec.model))
    api_key = services.text(cfg_value(config, spec.api_key))
    if spec.key == "embedding":
        result = probe_embedding(endpoint, model, api_key)
        lookup = [embedding_url(endpoint), endpoint]
    elif spec.key == "reranker":
        result = probe_reranker(endpoint, model, api_key)
        lookup = [endpoint]
    else:
        result = probe_llm(endpoint, model, api_key)
        lookup = [chat_completions_url(endpoint), endpoint]
    return result, [item for item in lookup if item]


def _check_services(report: _Report, config: Any, missing: List[str],
                    results: Dict[str, Optional[services.ProbeResult]],
                    endpoints: Dict[str, List[str]], db_path: str) -> None:
    for spec in SPECS:
        endpoint = services.text(cfg_value(config, spec.endpoint))
        model = services.text(cfg_value(config, spec.model))
        key = services.mask_key(cfg_value(config, spec.api_key))
        if spec.key in missing:
            report.warn(f"{spec.title}: {services.NOT_CONFIGURED[spec.key]}.", "weftctx setup")
            continue
        report.ok(f"{spec.title}: адрес {endpoint}, модель {model or 'не задана'}, "
                  f"ключ {key}.")
        result = results.get(spec.key)
        if result is None:
            report.warn(f"{spec.title}: связь не проверялась — запуск с --no-probe.")
        elif result.ok:
            line = f"{spec.title}: {services.ANSWERS[spec.key]} за {result.seconds:.1f} с"
            if spec.key == "embedding" and result.dim:
                line += f", размер вектора {result.dim}"
            report.ok(line + ".")
            if spec.key == "embedding" and result.dim:
                configured = int(cfg_value(config, "embedding_dim") or 0)
                if int(result.dim) != configured:
                    report.bad(f"Эмбеддинги: сервис отдаёт векторы размера {result.dim}, "
                               f"а в настройке {configured}.",
                               f"укажи dim {result.dim} или запусти weftctx setup")
        else:
            report.bad(f"{spec.title}: {result.detail}.",
                       "проверь адрес и запусти weftctx setup")
        _check_breaker(report, spec, endpoints.get(spec.key) or [], db_path)


def _check_breaker(report: _Report, spec: _Spec, endpoints: List[str], db_path: str) -> None:
    """Show the shared breaker verdict for this endpoint, when it has one."""
    try:
        snapshot = health.for_db(db_path).snapshot()
    except Exception:
        return
    for endpoint in endpoints:
        entry = snapshot.get(f"{spec.key}|{endpoint}")
        if not isinstance(entry, dict):
            continue
        now = time.time()
        open_until = _as_float(entry.get("open_until"))
        if open_until > now:
            until = datetime.fromtimestamp(open_until).strftime("%H:%M:%S")
            report.warn(f"{spec.title}: предохранитель на паузе до {until} — "
                        f"повторная попытка будет позже.")
        last_error = str(entry.get("last_error") or "").strip()
        # A success resets the failure count; an error from before it is history.
        if last_error and _as_float(entry.get("failures")) > 0:
            at = _as_float(entry.get("last_error_at"))
            when = (datetime.fromtimestamp(at).strftime("%d.%m %H:%M:%S")
                    if at else "время неизвестно")
            report.warn(f"{spec.title}: последняя ошибка — {last_error} ({when}).")
        return


# ------------------------------------------------------------------ vectors


def _check_vectors(report: _Report, config: Any, missing: List[str],
                   conn: Optional[sqlite3.Connection], db_path: str) -> None:
    if conn is None or "embedding" in missing:
        return
    model = services.text(cfg_value(config, "embedding_model"))
    try:
        stats = backfill.counts(db_path, model)
    except Exception as error:
        report.bad(f"Не удалось посчитать векторы: {error}.")
        return
    if stats["missing"]:
        report.warn(f"Без вектора {_ru(stats['missing'])} событий — досчитаются сами "
                    f"в фоне, или сразу: weftctx reindex.")
    else:
        report.ok("У всех событий есть векторы.")
    for other, count in stats["other_models"].items():
        report.warn(f"Векторы другой модели ({other}): {_ru(count)} — запусти "
                    f"weftctx reindex, затем weftctx reindex --drop-old.")


# ------------------------------------------------------------------- agents


def _check_agents(report: _Report, home: str) -> None:
    """Who WeftCtx is connected to, and whether that agent's events arrive.

    Read-only: only the install records and the queue folder are read, nothing
    is written and no program is started.
    """
    from . import install  # lazy: the section is needed only here

    folder = os.path.join(home, "installs")
    try:
        names = sorted(name for name in os.listdir(folder) if name.endswith(".json"))
    except FileNotFoundError:
        names = []
    except OSError as error:
        report.bad(f"Папка записей об установке не читается: {error}.")
        return
    if not names:
        report.warn("Ни один агент не подключён: weftctx install claude-code / "
                    "weftctx install codex.")
        return

    now = time.time()
    for name in names:
        host = name[:-len(".json")]
        title = install.TITLES.get(host, host)
        try:
            with open(os.path.join(folder, name), "r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, ValueError):
            report.warn(f"{title}: запись об установке не читается.",
                        f"повтори weftctx install {host}")
            continue
        if not isinstance(state, dict):
            continue
        config_dir = str(state.get("config_dir") or "папка неизвестна")
        if _hooks_gone(install, state):
            report.warn(f"{title}: в настройках больше нет хуков WeftCtx.",
                        f"повтори weftctx install {host}")
        else:
            report.ok(f"{title}: хуки и сервер памяти установлены ({config_dir}).")
        newest = _newest_queue_file(home, str(state.get("agent") or ""))
        if newest is None:
            report.warn(f"{title}: событий от агента ещё не было.",
                        "проверь, что хуки доверены в /hooks" if host == "codex" else None)
        else:
            report.ok(f"{title}: последнее событие от агента — {_age(now - newest)} назад.")


def _hooks_gone(install: Any, state: Dict[str, Any]) -> bool:
    """True when the host's settings no longer carry any WeftCtx hook handler."""
    path = ""
    for entry in state.get("files") or []:
        if isinstance(entry, dict) and str(entry.get("path") or "").endswith(".json"):
            path = str(entry["path"])
            break
    if not path:
        return False  # nothing to look at: the record names no settings file
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError):
        return True  # the file is gone or broken, so our hooks are not there
    return not install.hooks_present(document)


def _newest_queue_file(home: str, agent: str) -> Optional[float]:
    """Modification time of the newest `inbox/<agent>/*.jsonl`; None when none yet."""
    folder = os.path.join(home, "inbox", agent)
    newest: Optional[float] = None
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    for name in names:
        if not name.endswith(".jsonl"):
            continue
        try:
            mtime = os.stat(os.path.join(folder, name)).st_mtime
        except OSError:
            continue
        newest = mtime if newest is None else max(newest, mtime)
    return newest


# -------------------------------------------------------------------- queue


def _check_queue(report: _Report, home: str, conn: Optional[sqlite3.Connection]) -> None:
    from .worker import INBOX_KEEP_DAYS  # lazy: doctor must stay quick to start

    root = os.path.join(home, "inbox")
    try:
        agents = sorted(entry.name for entry in os.scandir(root)
                        if entry.is_dir() and not entry.name.startswith("."))
    except FileNotFoundError:
        report.ok("Очередь пуста: событий в ожидании нет.")
        agents = []
    except OSError as error:
        report.bad(f"Папка очереди не читается: {error}.")
        agents = []

    now = time.time()
    cutoff = INBOX_KEEP_DAYS * 86400
    for agent in agents:
        folder = os.path.join(root, agent)
        try:
            names = sorted(name for name in os.listdir(folder) if name.endswith(".jsonl"))
        except OSError as error:
            report.bad(f"Очередь {agent}: папка не читается — {error}.")
            continue
        unprocessed: List[float] = []
        removable = 0
        for name in names:
            path = os.path.join(folder, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            offset = _queue_offset(conn, f"{agent}/{name}")
            if offset < stat.st_size:
                unprocessed.append(stat.st_mtime)
            elif now - stat.st_mtime >= cutoff:
                removable += 1
        worker = inbox.worker_running(home, agent)
        if worker:
            _check_worker_version(report, home, agent)
        if not names:
            report.ok(f"Очередь {agent}: пуста.")
        elif not unprocessed:
            report.ok(f"Очередь {agent}: все файлы разобраны ({len(names)}).")
        else:
            oldest = min(unprocessed)
            age = _age(now - oldest)
            if not worker and now - oldest > 600:
                report.bad(f"Очередь {agent}: не разобрано {_ru(len(unprocessed))} из "
                           f"{_ru(len(names))} файлов, самый старый ждёт {age}. "
                           f"Обработчик не запущен.",
                           "запусти weftctx worker --once или открой агента ещё раз")
            elif worker:
                report.ok(f"Очередь {agent}: не разобрано {_ru(len(unprocessed))} — "
                          f"обработчик работает, разберёт.")
            else:
                report.warn(f"Очередь {agent}: не разобрано {_ru(len(unprocessed))}, "
                            f"самый старый ждёт {age}; обработчик запустится "
                            f"при следующем ходе.")
        if removable:
            report.warn(f"Очередь {agent}: {_ru(removable)} разобранных файлов старше "
                        f"{INBOX_KEEP_DAYS} дней — обработчик удалит их сам.")

    _check_hook_errors(report, home, now)


def _check_worker_version(report: _Report, home: str, agent: str) -> None:
    """Warn when the worker holding this queue still runs the code from before.

    A worker writes who it is into its lock file; an empty or unreadable file
    means a version older than that note, which keeps recording until its
    session ends. This is an extra line: the queue lines above stay as they are.
    """
    from .worker import code_stamp  # lazy, like INBOX_KEEP_DAYS

    note: Any = None
    try:
        with open(inbox.worker_lock_path(home, agent), "r", encoding="utf-8") as handle:
            text = handle.read()
        note = json.loads(text) if text.strip() else None
    except (OSError, ValueError):
        note = None
    if isinstance(note, dict) and not _process_alive(note.get("pid")):
        # A note left by a worker that died holding the lock: whoever holds
        # the queue now wrote nothing.
        note = None
    if not isinstance(note, dict) or not str(note.get("code") or ""):
        report.warn(
            f"Очередь {agent}: её держит обработчик weftctx старше этого обновления, "
            f"без отметки о себе — он работает по старому коду до конца своей сессии.",
            "перезапусти сессии агента, открытые до обновления weftctx")
        return
    if str(note.get("code")) == code_stamp():
        return
    pid = note.get("pid")
    started = str(note.get("started_at") or "время неизвестно")
    report.warn(
        f"Очередь {agent}: её держит обработчик старой версии weftctx "
        f"(pid {pid}, запущен {started}). Он сам отдаст очередь в течение минуты.",
        f"если предупреждение не уходит — заверши процесс {pid}")


def _process_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # exists, owned by someone else
    return True


def _queue_offset(conn: Optional[sqlite3.Connection], key: str) -> int:
    if conn is None:
        return 0
    try:
        row = conn.execute("SELECT byte_offset FROM inbox_progress WHERE inbox_file=?",
                           (key,)).fetchone()
    except sqlite3.Error:
        return 0
    return int(row[0]) if row else 0


def _check_hook_errors(report: _Report, home: str, now: float) -> None:
    path = os.path.join(home, "logs", "hooks.log")
    if not os.path.exists(path):
        return
    cutoff = datetime.fromtimestamp(now, tz=timezone.utc) - timedelta(hours=24)
    count = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stamp = line.split(" ", 1)[0]
                try:
                    when = datetime.fromisoformat(stamp)
                except ValueError:
                    continue
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                if when >= cutoff:
                    count += 1
    except OSError as error:
        report.bad(f"Журнал hooks.log не читается: {error}.")
        return
    if count:
        report.warn(f"Ошибок в журнале hooks.log за последние 24 ч: {_ru(count)}.")
    else:
        report.ok("Ошибок в журнале hooks.log за последние 24 ч нет.")


# ------------------------------------------------------------------ laptop


def _laptop_doctor(report: _Report, home: str, config: Any, config_state: str,
                   probe: bool) -> int:
    """The check of a machine that keeps no memory of its own (§20).

    The database, the services and the vectors live on the server, so their
    local checks would say nothing. What matters here: is the server reachable
    on the same version, and is anything still waiting to be sent.
    """
    target = remote.text(config, "remote_ssh")
    machine = remote.machine_name(config)
    report.line(f"Режим: Ноутбук: память на сервере {target}.")
    report.line(f"База и сервисы — на сервере; эта машина — {machine}: она "
                f"отправляет события и читает память оттуда.")
    report.line()
    report.ok(f"Папка данных: {home}. Поменять: переменная WEFTCTX_HOME.")
    _check_config(report, home, config_state)
    _check_laptop_queue(report, home)
    if probe:
        _check_remote_version(report, config)
    else:
        report.warn("Связь с сервером не проверялась — запуск с --no-probe.")
    _check_hook_errors(report, home, time.time())
    report.line()
    return _finish(report)


def _check_laptop_queue(report: _Report, home: str) -> None:
    """What the queue holds for the server: bytes, lines and the oldest age."""
    from . import transfer  # lazy: only the laptop section needs the sender

    root = os.path.join(home, "inbox")
    try:
        agents = sorted(entry.name for entry in os.scandir(root)
                        if entry.is_dir() and not entry.name.startswith("."))
    except FileNotFoundError:
        report.ok("Очередь пуста: всё отправлено на сервер.")
        return
    except OSError as error:
        report.bad(f"Папка очереди не читается: {error}.")
        return
    if not agents:
        report.ok("Очередь пуста: всё отправлено на сервер.")
        return
    now = time.time()
    for agent in agents:
        info = transfer.waiting(home, agent)
        if not info["files"]:
            report.ok(f"Очередь {agent}: всё отправлено на сервер.")
            continue
        oldest = float(info["oldest"] or now)
        text = (f"Очередь {agent}: ждут отправки "
                f"{_plural(int(info['lines']), 'строка', 'строки', 'строк')} "
                f"({_bytes_text(info['bytes'])}), самый старый ждёт {_age(now - oldest)}.")
        if now - oldest > 600:
            report.warn(text, "проверь связь с сервером; отправить сейчас: weftctx push")
        else:
            report.ok(text + " Уйдут в ближайшую отправку.")


def _check_remote_version(report: _Report, config: Any) -> None:
    """One SSH round: does the server answer, and is it the same version?"""
    from .cli import _version  # lazy: the doctor must start quickly

    local = _version()
    code, raw, stderr = remote.run_remote(config, ("--version",), b"", 10.0)
    text = raw.decode("utf-8", errors="replace").strip()
    if code != 0:
        reason = next((line.strip() for line in stderr.splitlines() if line.strip()),
                      f"код {code}")
        report.bad(f"Сервер не отвечает по SSH: {reason}.",
                   "проверь remote.ssh, ключ SSH и Tailscale на обеих машинах")
        return
    words = text.split()
    version = words[-1] if words else ""
    if not version:
        report.warn("Сервер ответил, но версию weftctx не назвал.",
                    "проверь remote.command: там должен быть путь к weftctx на сервере")
    elif version != local:
        report.warn(f"Версии разные: на сервере weftctx {version}, здесь {local}.",
                    "поставь на обе машины одну версию weftctx")
    else:
        report.ok(f"Сервер отвечает: weftctx {local}.")


# ------------------------------------------------------------------ helpers


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _size(path: str) -> str:
    size = os.path.getsize(path)
    if size >= 1024 ** 3:
        return f"{size / 1024 ** 3:.1f} ГБ"
    return f"{size / 1024 ** 2:.1f} МБ"


def _bytes_text(number: Any) -> str:
    size = max(0, int(number or 0))
    if size < 1024:
        return f"{size} Б"
    return f"{max(1, int(round(size / 1024)))} КБ"


def _ru(number: Any) -> str:
    return f"{int(number):,}".replace(",", " ")


def _plural(number: int, one: str, few: str, many: str) -> str:
    """`1 замечание`, `2 замечания`, `5 замечаний` — plain Russian."""
    tail = number % 100
    if 11 <= tail <= 14:
        word = many
    elif number % 10 == 1:
        word = one
    elif 2 <= number % 10 <= 4:
        word = few
    else:
        word = many
    return f"{number} {word}"


def _age(seconds: float) -> str:
    if seconds < 60:
        return "меньше минуты"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} мин"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} ч"
    return f"{hours // 24} дн"

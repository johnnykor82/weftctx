"""The `weftctx` command (entry point of the installed package).

The command keeps its data in ~/.weftctx unless WEFTCTX_HOME says otherwise.
The Hermes plugin is not started through this command and keeps using its
plugin directory. Subcommands are added step by step:
`hook` writes one host event to the inbox and must stay small and fast.
"""
import argparse
import os
import sys

DEFAULT_HOME = os.path.join("~", ".weftctx")
# Kept here, not imported from weftctx.install: `hook` must not import it (§6).
INSTALL_HOSTS = ("claude-code", "codex")


def _version() -> str:
    # Imported here: the metadata lookup costs more than the whole hook path.
    from importlib import metadata

    try:
        return metadata.version("weftctx")
    except metadata.PackageNotFoundError:
        return "dev"


class _VersionAction(argparse.Action):
    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS,
                 help=None, **kwargs):
        kwargs.pop("nargs", None)
        super().__init__(option_strings=option_strings, dest=dest, default=default,
                         nargs=0, help=help, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        parser._print_message(f"weftctx {_version()}\n", sys.stdout)
        parser.exit()


def _hook(args) -> int:
    from . import inbox  # lazy: the hook path must not import config or core

    stream = getattr(sys.stdin, "buffer", sys.stdin)
    data = stream.read()
    raw = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return inbox.hook_main(args.agent, args.event, raw)


def _hook_output(args) -> int:
    """The server side of a laptop's brief: print it here, queue nothing (§20)."""
    from . import inbox  # lazy: the hook path must not import config or core

    stream = getattr(sys.stdin, "buffer", sys.stdin)
    data = stream.read()
    raw = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return inbox.hook_output(args.agent, args.event, raw)


def _worker(args) -> int:
    import threading

    from .worker import Worker  # lazy: `hook` must not import config or core

    worker = Worker(agents=args.agents)
    try:
        if args.once:
            worker.run_once()
        else:
            try:
                worker.run_forever(threading.Event())
            except KeyboardInterrupt:
                pass
    finally:
        worker.close()
    return 0


def _mcp(args) -> int:
    from . import mcp_server  # lazy: only the server needs the core and the worker

    return mcp_server.main(args.agent, args.no_worker, args.machine)


def _receive(args) -> int:
    # Lazy: `hook` must not import the database, yaml or the sender.
    from . import transfer
    from .config import PluginConfig
    from .inbox import home as data_home

    stream = getattr(sys.stdin, "buffer", sys.stdin)
    return transfer.receive(data_home(), args.machine, stream, sys.stdout, PluginConfig())


def _push(args) -> int:
    # Lazy: the hook path stays small; push runs in its own process anyway.
    from . import transfer
    from .inbox import home as data_home

    return transfer.push(data_home(), agent=args.agent)


def _ru(number: int) -> str:
    """Thousands separated by spaces, as Russian text writes them: 116 000."""
    return f"{int(number):,}".replace(",", " ")


def _reindex(args) -> int:
    # Lazy: `hook` must not import config, the database or the embedder.
    import time

    from . import backfill as backfill_module
    from .config import PluginConfig
    from .inbox import home as data_home

    home = data_home()
    db_path = os.path.join(home, "db", "plugin.db")
    config = PluginConfig()
    model_id = config.get("embedding_model")

    if args.status:
        if os.path.exists(db_path):
            stats = backfill_module.counts(db_path, model_id)
        else:
            stats = {"eligible": 0, "with_vector": 0, "missing": 0, "other_models": {}}
        print(f"Модель: {model_id}. Событий для поиска по смыслу: {_ru(stats['eligible'])}, "
              f"с вектором: {_ru(stats['with_vector'])}, без вектора: {_ru(stats['missing'])}.")
        for other, count in stats["other_models"].items():
            print(f"Векторы другой модели ({other}): {_ru(count)} — после досчёта их можно "
                  f"удалить: weftctx reindex --drop-old")
        return 0

    if args.drop_old:
        if not os.path.exists(db_path):
            print("База ещё пуста: удалять нечего.")
            return 0
        stats = backfill_module.counts(db_path, model_id)
        if stats["missing"]:
            print(f"Пока без вектора остаются {_ru(stats['missing'])} событий: сначала выполните "
                  f"weftctx reindex, иначе старые векторы удалять нельзя.")
            return 1
        if not stats["other_models"]:
            print("Векторов другой модели нет: удалять нечего.")
            return 0
        removed = backfill_module.drop_other_models(db_path, model_id)
        print(f"Удалено векторов другой модели: {_ru(removed)}.")
        return 0

    if not config.get("embedding_enabled") or not str(config.get("embedding_endpoint") or "").strip():
        print("Движок работает в ограниченном режиме: эмбеддинги выключены, считать нечего.")
        print("Включите сервис эмбеддингов в config.yaml и повторите команду.")
        return 1

    if not os.path.exists(db_path):
        print("База ещё пуста: досчитывать нечего.")
        return 0

    from .index import EmbeddingIndex

    indexer = EmbeddingIndex(db_path, config)
    total = backfill_module.counts(db_path, indexer.model_id)["missing"]
    if not total:
        print("Все события уже с вектором: досчитывать нечего.")
        return 0

    runner = backfill_module.Backfill(indexer, config)
    done = 0
    checkpoint = time.monotonic()
    try:
        while not runner.finished:
            done += runner.step(blocking=True)
            if indexer.health.is_open("embedding", indexer.embedding_endpoint):
                print("Сервис эмбеддингов перестал отвечать: досчёт остановлен.")
                print(f"Готово {_ru(done)} из {_ru(total)}. Уже посчитанное сохранится — "
                      f"повторите weftctx reindex, когда сервис вернётся.")
                return 1
            now = time.monotonic()
            if now - checkpoint >= 5:
                print(f"Готово {_ru(done)} из {_ru(total)}…", flush=True)
                checkpoint = now
    except KeyboardInterrupt:
        print()
        print(f"Остановлено: готово {_ru(done)} из {_ru(total)}. Уже посчитанные векторы сохранены.")
        print("Продолжить можно той же командой: weftctx reindex")
        return 130
    print(f"Готово: {_ru(done)} событий получили вектор.")
    return 0


def _setup(args) -> int:
    # Lazy: `hook` must not import config, yaml or the probes.
    from .inbox import home as data_home
    from .setup import run_setup

    return run_setup(data_home(), out=sys.stdout, remote_target=args.remote,
                     machine=args.machine)


def _doctor(args) -> int:
    # Lazy: the hook path must stay small.
    from .doctor import run_doctor
    from .inbox import home as data_home

    return run_doctor(data_home(), out=sys.stdout, probe=not args.no_probe)


def _enable_wal(args) -> int:
    # Lazy: `hook` must not import the database or the migration module.
    import sqlite3
    from datetime import datetime
    from pathlib import Path

    from . import migrations
    from .inbox import home as data_home

    db_path = args.db or os.path.join(data_home(), "db", "plugin.db")
    if not os.path.exists(db_path):
        print(f"База не найдена: {db_path}")
        return 1

    backup = Path(args.backup)
    if backup.is_dir():
        backup = backup / f"plugin-wal-backup-{datetime.now():%Y%m%d-%H%M%S}.db"

    # The switch needs an exclusive lock; refuse early while any writer (or a
    # long reader holding the journal) keeps the database busy.
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.rollback()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        print("База занята: остановите все клиенты (gateway, MCP, worker, viewer) и повторите.")
        print(f"Причина: {type(exc).__name__}: {exc}")
        return 1

    try:
        report = migrations.enable_wal(db_path, backup)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Перевод в WAL не выполнен: {type(exc).__name__}: {exc}")
        return 1

    if not report["changed"]:
        print("База уже в режиме WAL: менять ничего не нужно.")
        return 0

    # The operator's explicit result: verify on a NEW connection.
    try:
        conn = sqlite3.connect(db_path)
        try:
            mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
        finally:
            conn.close()
    except sqlite3.Error as exc:
        print(f"Переключение выполнено, но проверка не удалась: {type(exc).__name__}: {exc}")
        return 1
    backup_path = Path(report["backup_path"])
    if mode != "wal" or integrity != "ok" or not backup_path.exists():
        print(f"Проверка после переключения не пройдена: journal_mode={mode!r}, "
              f"integrity={integrity!r}, бэкап={'есть' if backup_path.exists() else 'НЕТ'}. "
              f"Бэкап: {backup_path}. Не запускайте клиентов, разберитесь с состоянием базы.")
        return 1
    print(f"База переведена в режим WAL. Проверка: journal_mode=wal, integrity=ok.")
    print(f"Бэкап: {backup_path}")
    return 0


def _install(args) -> int:
    # Lazy: only this command rewrites another program's settings.
    from . import install

    return install.run_install(args.host, config_dir=args.config_dir,
                               dry_run=args.dry_run, yes=args.yes, out=sys.stdout)


def _uninstall(args) -> int:
    from . import install

    return install.run_uninstall(args.host, config_dir=args.config_dir, yes=args.yes,
                                 out=sys.stdout)


def _parser(home: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weftctx",
        description="WeftCtx: shared long-term memory for coding agents (Claude Code, Codex, Hermes).",
        epilog=f"Data folder: {home}\n(set WEFTCTX_HOME to change it)",
        formatter_class=argparse.RawDescriptionHelpFormatter,  # keep the path on one line
    )
    parser.add_argument("--version", action=_VersionAction,
                        help="show program's version number and exit")
    sub = parser.add_subparsers(dest="command", metavar="command")
    hook = sub.add_parser("hook", help="append one agent event to the inbox (called by agent hooks)")
    hook.add_argument("agent", help="agent name, e.g. dummy")
    hook.add_argument("event", help="host event name, e.g. user_message")
    hook.set_defaults(func=_hook)
    hook_output = sub.add_parser(
        "hook-output", help="print the host output of one event, queue nothing (server side)")
    hook_output.add_argument("agent", help="agent name, e.g. codex")
    hook_output.add_argument("event", help="host event name, e.g. SessionStart")
    hook_output.set_defaults(func=_hook_output)
    worker = sub.add_parser("worker", help="record queued host events into memory")
    worker.add_argument("--once", action="store_true", help="one pass over every queue, then exit")
    worker.add_argument("--agent", action="append", dest="agents", metavar="AGENT",
                        help="agent to process (repeatable; default: every inbox folder)")
    worker.set_defaults(func=_worker)
    mcp = sub.add_parser("mcp", help="run the MCP server for one agent on stdio")
    mcp.add_argument("--agent", required=True, help="agent name, e.g. claude_code")
    mcp.add_argument("--machine", help="this computer's name in the memory (§20); "
                                       "on a laptop it is sent to the server")
    mcp.add_argument("--no-worker", action="store_true",
                     help="do not drain the queue in the background")
    mcp.set_defaults(func=_mcp)
    push = sub.add_parser("push", help="send the local queue to the server (laptop mode)")
    push.add_argument("--agent", help="only this agent's queue (default: every agent)")
    push.set_defaults(func=_push)
    receive = sub.add_parser("receive", help="take a laptop's queue from stdin (server side)")
    receive.add_argument("--machine", required=True,
                         help="the laptop's name; stamped on every event it sends")
    receive.set_defaults(func=_receive)
    reindex = sub.add_parser("reindex", help="compute embeddings for events that have none")
    reindex.add_argument("--status", action="store_true",
                         help="show how many events have a vector of the configured model")
    reindex.add_argument("--drop-old", action="store_true", dest="drop_old",
                         help="delete vectors of other models once no event is missing one")
    reindex.set_defaults(func=_reindex)
    setup = sub.add_parser("setup", help="set up the three services and check each one")
    setup.add_argument("--remote", metavar="USER@HOST",
                       help="this computer is a laptop: the memory lives on the server")
    setup.add_argument("--machine", metavar="NAME",
                       help="this computer's name in the memory (default: its hostname)")
    setup.set_defaults(func=_setup)
    doctor = sub.add_parser("doctor", help="check what works and what to do next")
    doctor.add_argument("--no-probe", action="store_true", dest="no_probe",
                        help="do not contact any service")
    doctor.set_defaults(func=_doctor)
    enable_wal = sub.add_parser(
        "enable-wal",
        help="switch the database to WAL mode after a verified backup (stop all writers first)")
    enable_wal.add_argument("--db", metavar="PATH",
                            help="database to migrate (default: <data home>/db/plugin.db)")
    enable_wal.add_argument("--backup", required=True, metavar="PATH",
                            help="backup file, or a directory (a timestamped file is created "
                                 "inside it); the file must not exist yet")
    enable_wal.set_defaults(func=_enable_wal)
    for name, func, text in (
            ("install", _install, "connect WeftCtx to an agent (hooks and the memory server)"),
            ("uninstall", _uninstall, "remove WeftCtx from an agent's settings")):
        command = sub.add_parser(name, help=text)
        command.add_argument("host", choices=list(INSTALL_HOSTS),
                             help="agent to connect: claude-code or codex")
        command.add_argument("--config-dir", dest="config_dir", metavar="DIR",
                             help="the agent's own settings folder (for tests, not ~/.claude)")
        if name == "install":
            command.add_argument("--dry-run", action="store_true", dest="dry_run",
                                 help="show the plan and change nothing")
        command.add_argument("--yes", action="store_true",
                             help="do not ask for confirmation")
        command.set_defaults(func=func)
    return parser


def main(argv=None) -> int:
    # Set before anything imports weftctx.config: it resolves the data folder at import.
    os.environ.setdefault("WEFTCTX_HOME", os.path.expanduser(DEFAULT_HOME))
    parser = _parser(os.environ["WEFTCTX_HOME"])
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["hook"]:
        # A host reads exit code 2 from a hook as "block the action": a wrong
        # hook command line must never stop the agent.
        try:
            args = parser.parse_args(argv)
        except SystemExit:
            from . import inbox
            inbox.log_error(os.environ["WEFTCTX_HOME"], f"bad hook command line: {argv!r}")
            return 0
        return args.func(args)
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""`weftctx install` / `weftctx uninstall`: hooks and the memory server in a host's settings.

Two hosts are connected here: Claude Code and
Codex. The installer shows every change in plain Russian before it touches
anything, keeps a copy of each file it rewrites, writes atomically and remembers
what it did in ``<WEFTCTX_HOME>/installs/<host>.json``. Uninstall uses that
record: a file nobody touched since is put back from the copy byte for byte; a
file that changed since loses only our own hook handlers and the marked block.

Only our own records are ever touched. A hook handler is ours when its command
runs ``weftctx hook <agent> <Event>`` (or ``python -m weftctx.cli …``), whatever
path to the program it carries; the Codex MCP server sits between the
``# >>> weftctx`` and ``# <<< weftctx`` marker lines of ``config.toml``. The
Claude Code MCP server is never written to a file: ``claude mcp add-json`` does
that, because Claude Code rewrites its own server file all the time.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

DEFAULT_CLAUDE_DIR = "~/.claude"
DEFAULT_CODEX_DIR = "~/.codex"
DEFAULT_HOME = "~/.weftctx"

# Claude Code fires these hooks; SessionEnd must answer quickly (§3).
CLAUDE_EVENTS: Tuple[Tuple[str, Optional[str], int, Dict[str, Any]], ...] = (
    ("SessionStart", None, 10, {}),
    ("UserPromptSubmit", None, 10, {}),
    ("PreToolUse", "mcp__weftctx__.*", 10, {}),
    ("PostToolUse", "*", 10, {}),
    ("PostToolUseFailure", "*", 10, {}),
    ("Stop", None, 10, {}),
    ("SubagentStop", None, 10, {}),
    ("PreCompact", None, 10, {}),
    ("PostCompact", None, 10, {}),
    ("SessionEnd", None, 5, {}),
)

# Codex has no PostToolUseFailure; SessionEnd allows at most 3 s; a session
# brief of up to 6000 characters needs more room than the default 2500 tokens.
CODEX_EVENTS: Tuple[Tuple[str, Optional[str], int, Dict[str, Any]], ...] = (
    ("SessionStart", None, 10, {"additionalContextLimit": 4000}),
    ("UserPromptSubmit", None, 10, {}),
    ("PreToolUse", "^mcp__weftctx__.*", 10, {}),
    ("PostToolUse", None, 10, {}),
    ("PreCompact", None, 10, {}),
    ("PostCompact", None, 10, {}),
    ("Stop", None, 10, {}),
    ("SessionEnd", None, 3, {}),
)

MARK_START = "# >>> weftctx — added by `weftctx install codex`, removed by `weftctx uninstall codex`"
MARK_END = "# <<< weftctx"

# A hook command of ours: the program (possibly quoted, possibly after
# `python -m`) followed by `hook <agent> <Event>`.
_OUR_HOOK = re.compile(r"(?:^|\s)(?P<prog>\"[^\"]*\"|'[^']*'|\S+)\s+hook\s+"
                       r"(?P<agent>claude_code|codex)(?:\s|$)")
_MCP_TABLE = re.compile(r"^\[\s*mcp_servers\s*\.\s*weftctx\s*(?:\.|\])")
_MCP_KEY = re.compile(r"^mcp_servers\s*\.\s*weftctx\s*=")


@dataclass(frozen=True)
class _Host:
    """One host: its setting files, its hook events and the name the host uses."""

    key: str
    agent: str
    title: str
    hooks_file: str
    events: Tuple[Tuple[str, Optional[str], int, Dict[str, Any]], ...]


HOSTS: Dict[str, _Host] = {
    "claude-code": _Host("claude-code", "claude_code", "Claude Code", "settings.json",
                         CLAUDE_EVENTS),
    "codex": _Host("codex", "codex", "Codex", "hooks.json", CODEX_EVENTS),
}
# How `weftctx doctor` names a host whose record it found.
TITLES: Dict[str, str] = {key: spec.title for key, spec in HOSTS.items()}


class _Refuse(Exception):
    """Nothing may be written: the message is shown to the user as it is."""


@dataclass
class _Change:
    """One host file: what it looked like and the text that replaces it."""

    path: str
    existed: bool
    original: bytes
    mode: int
    new_text: str
    backup: Optional[str] = None   # the copy uninstall will put back
    created: bool = False          # we created the file; uninstall deletes it
    keep: bool = False             # `backup` comes from an earlier install
    hooks_existed: Optional[bool] = None


@dataclass
class _Removal:
    """One host file on uninstall: restore a copy, delete the file, or edit it."""

    path: str
    mode: str                      # "restore" | "delete" | "edit"
    new_text: str = ""
    backup: Optional[str] = None
    file_mode: int = 0o600
    note: str = ""


@dataclass
class _McpPlan:
    """The MCP server entry: the program, its arguments and its environment."""

    command: str
    args: List[str]
    env: Dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------- entry


def run_install(host: str, config_dir: Optional[str] = None, dry_run: bool = False,
                yes: bool = False, out: TextIO = sys.stdout,
                input_fn: Callable[[str], str] = input) -> int:
    """Connect one host to WeftCtx; 0 on success, 130 when the user stopped."""
    spec = HOSTS[host]
    folder = _resolve_folder(spec, config_dir)
    home = _data_home()
    base, found = _command()
    try:
        changes, mcp, hook_commands = _plan_install(spec, folder, home, base, found)
    except _Refuse as refusal:
        print(str(refusal), file=out)
        return 1

    _print_install_plan(spec, folder, home, changes, mcp, found, out)
    if dry_run:
        print("Это проверка (--dry-run): ничего не изменено.", file=out)
        return 0
    if not yes:
        try:
            confirmed = _confirm("Изменить настройки? (да/нет): ", out, input_fn)
        except (KeyboardInterrupt, EOFError):
            print("Ничего не изменено.", file=out)
            return 130
        if not confirmed:
            print("Ничего не изменено.", file=out)
            return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        for change in changes:
            _apply_change(change, stamp, out)
    except _Refuse as refusal:
        print(str(refusal), file=out)
        return 1

    _write_mcp(spec, folder, mcp, out, install=True)
    _write_state(home, spec, folder, changes, mcp, hook_commands)

    _print_done(spec, out)
    return 0


def run_uninstall(host: str, config_dir: Optional[str] = None, yes: bool = False,
                  out: TextIO = sys.stdout,
                  input_fn: Callable[[str], str] = input) -> int:
    """Remove WeftCtx from one host's settings; 0 on success, 130 when stopped."""
    spec = HOSTS[host]
    home = _data_home()
    state = _load_state(home, host)
    folder = _resolve_folder(spec, config_dir, state)
    try:
        removals = _plan_uninstall(spec, folder, state, home, out)
    except _Refuse as refusal:
        print(str(refusal), file=out)
        return 1
    if not removals and state is None and not _mcp_present(spec, folder):
        print(f"{spec.title}: WeftCtx в настройках нет — убирать нечего.", file=out)
        return 0

    _print_uninstall_plan(spec, folder, removals, out)
    if not yes:
        try:
            confirmed = _confirm("Убрать подключение? (да/нет): ", out, input_fn)
        except (KeyboardInterrupt, EOFError):
            print("Ничего не изменено.", file=out)
            return 130
        if not confirmed:
            print("Ничего не изменено.", file=out)
            return 0

    failed = False
    for removal in removals:
        failed = not _apply_removal(removal, out) or failed
    _write_mcp(spec, folder, None, out, install=False)
    _drop_state(home, host)

    print(file=out)
    print(f"✓ Готово: {spec.title} больше не подключён к WeftCtx.", file=out)
    print("Папка данных и база не тронуты: они остаются на месте.", file=out)
    print("Проверка: weftctx doctor", file=out)
    return 1 if failed else 0


# ------------------------------------------------------------------- planner


def _plan_install(spec: _Host, folder: str, home: str, base: List[str],
                  found: bool) -> Tuple[List[_Change], _McpPlan, List[str]]:
    """Read and validate every file, build the new texts; write nothing."""
    prefix = _home_prefix(home)
    commands: List[Tuple[str, Optional[str], int, Dict[str, Any], str]] = [
        (event, matcher, timeout, extra,
         prefix + shlex.join([*base, "hook", spec.agent, event]))
        for event, matcher, timeout, extra in spec.events
    ]
    mcp = _mcp_plan(spec, home, base, found)
    previous = _load_state(home, spec.key) or {}

    hooks_path = os.path.join(folder, spec.hooks_file)
    document, existed, original, mode = _read_json(hooks_path)
    old = _previous_entry(previous, hooks_path)
    hooks_existed = (old.get("hooks_existed") if "hooks_existed" in old
                     else "hooks" in document)

    _add_hooks(document, commands)
    changes = [_make_change(hooks_path, document, existed, original, mode, old,
                            hooks_existed=bool(hooks_existed))]

    if spec.key == "codex":
        toml_path = os.path.join(folder, "config.toml")
        changes.append(_plan_codex_toml(toml_path, mcp, _previous_entry(previous, toml_path)))
    return changes, mcp, [command for *_rest, command in commands]


def _make_change(path: str, document: Dict[str, Any], existed: bool, original: bytes,
                 mode: int, old: Dict[str, Any], hooks_existed: bool) -> _Change:
    """The JSON change, reusing the copy of an earlier install when nothing moved."""
    new_text = _json_text(document)
    change = _Change(path, existed, original, mode, new_text, hooks_existed=hooks_existed,
                     created=not existed)
    _inherit(change, old)
    return change


def _inherit(change: _Change, old: Dict[str, Any]) -> None:
    """Re-install keeps the copy of the FIRST install while the file is ours.

    When the user edited the file in between, their version is copied and
    becomes what uninstall will bring back — their work is never lost.
    """
    if not old or not change.existed:
        return
    digest = hashlib.sha256(change.original).hexdigest()
    if old.get("sha256") != digest:
        return
    if old.get("created"):
        change.created, change.keep = True, True
    elif old.get("backup") and os.path.exists(str(old["backup"])):
        change.backup, change.keep = str(old["backup"]), True


def _plan_codex_toml(path: str, mcp: _McpPlan, old: Dict[str, Any]) -> _Change:
    """Append the marked MCP table; refuse a server the user already defined."""
    existed = os.path.exists(path)
    original = b""
    mode = 0o600
    text = ""
    if existed:
        try:
            with open(path, "rb") as handle:
                original = handle.read()
            mode = stat.S_IMODE(os.stat(path).st_mode)
        except OSError as error:
            raise _Refuse(f"Файл настроек {path} не читается: {error}. Ничего не изменено.")
        text = _decode(original, path)
        _refuse_foreign_server(text, path)
        ok, error = _toml_parses(text)
        if not ok:
            raise _Refuse(f"Файл {path} не разбирается как TOML ({error}). "
                          f"Чтобы не испортить настройки, я ничего не меняю: исправь файл "
                          f"и повтори weftctx install codex.")
        text, _found = _remove_block(text)

    new_text = _append_block(text, _toml_block(mcp))
    ok, error = _toml_parses(new_text)
    if not ok:
        raise _Refuse(f"Не получилось добавить сервер памяти в {path} ({error}). "
                      f"Ничего не изменено.")
    change = _Change(path, existed, original, mode, new_text, created=not existed)
    _inherit(change, old or {})
    return change


def _refuse_foreign_server(text: str, path: str) -> None:
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == MARK_START:
            inside = True
            continue
        if stripped == MARK_END:
            inside = False
            continue
        if inside:
            continue
        if _MCP_TABLE.match(stripped) or _MCP_KEY.match(stripped):
            raise _Refuse(
                f"В файле {path} уже есть свой сервер mcp_servers.weftctx — он добавлен "
                f"не мной, и я его не трогаю. Ничего не изменено. Убери его из файла "
                f"или назови иначе и повтори weftctx install codex.")


def _plan_uninstall(spec: _Host, folder: str, state: Optional[Dict[str, Any]],
                    home: str, out: TextIO) -> List[_Removal]:
    """What has to happen to bring the host's settings back; writes nothing."""
    if state is None:
        paths = [os.path.join(folder, spec.hooks_file)]
        if spec.key == "codex":
            paths.append(os.path.join(folder, "config.toml"))
        if _has_state_file(home, spec.key):
            print("! Запись об установке не читается: убираю записи WeftCtx по их виду.",
                  file=out)
        return [_plan_removal(spec, path, {}) for path in paths if os.path.exists(path)]

    removals: List[_Removal] = []
    for entry in state.get("files") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            continue
        removals.append(_plan_removal(spec, entry["path"], entry))
    return removals


def _plan_removal(spec: _Host, path: str, entry: Dict[str, Any]) -> _Removal:
    """Restore the copy when the file is untouched, else cut our records out."""
    if not os.path.exists(path):
        return _Removal(path, "missing", note="файла уже нет")
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        file_mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError as error:
        raise _Refuse(f"Файл настроек {path} не читается: {error}. Ничего не изменено.")

    digest = hashlib.sha256(raw).hexdigest()
    known = bool(entry)  # a record from the install tells the two ways apart
    touched = entry.get("sha256") != digest
    backup = entry.get("backup")
    created = bool(entry.get("created"))
    json_note = ("файл менялся после установки — уберу только хуки WeftCtx" if known
                 else "записи WeftCtx убраны по их виду")
    toml_note = ("файл менялся после установки — уберу только блок WeftCtx" if known
                 else "блок WeftCtx между метками убран")

    if not touched:
        if created:
            return _Removal(path, "delete", note="файл создан установкой — удалю его")
        if isinstance(backup, str) and os.path.exists(backup):
            return _Removal(path, "restore", backup=backup,
                            note=f"файл не менялся после установки — верну копию {backup}")
        return _Removal(path, "edit",
                        new_text=_strip_ours(spec, raw, path,
                                             bool(entry.get("hooks_existed", True))),
                        file_mode=file_mode,
                        note="файл не менялся, но копия пропала — уберу только записи WeftCtx")

    if path.endswith(".toml"):
        text, found = _remove_block(_decode(raw, path))
        if not found:
            return _Removal(path, "missing", note="блока WeftCtx в файле уже нет")
        return _Removal(path, "edit", new_text=text, file_mode=file_mode, note=toml_note)

    new_text = _strip_ours(spec, raw, path, bool(entry.get("hooks_existed", True)))
    if created and not new_text.strip():
        return _Removal(path, "delete", note="файл создан установкой — удалю его")
    return _Removal(path, "edit", new_text=new_text, file_mode=file_mode, note=json_note)


def _strip_ours(spec: _Host, raw: bytes, path: str, hooks_existed: bool = True) -> str:
    """The current settings with our handlers removed and nothing else changed."""
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _Refuse(f"Файл {path} не разбирается: в нём ошибка JSON. Чтобы ничего не "
                      f"испортить, я его не трогаю. Исправь файл и повтори "
                      f"weftctx uninstall {spec.key}.")
    if not isinstance(document, dict):
        raise _Refuse(f"Файл {path} устроен не так, как ожидалось. Чтобы ничего не "
                      f"испортить, я его не трогаю.")
    _remove_handlers(document, drop_empty_hooks=not hooks_existed)
    return _json_text(document)


# ---------------------------------------------------------------- host records


def _add_hooks(document: Dict[str, Any], commands: List[Tuple[str, Optional[str], int,
                                                             Dict[str, Any], str]]) -> None:
    """Drop our old handlers (any weftctx path) and add one fresh group per event."""
    hooks = document.get("hooks")
    if hooks is None:
        hooks = document["hooks"] = {}
    if not isinstance(hooks, dict):
        raise _Refuse("В настройках поле \"hooks\" устроено не так, как ожидалось. "
                      "Чтобы ничего не испортить, я ничего не меняю.")
    _remove_handlers(document, drop_empty_hooks=False)
    hooks = document["hooks"]
    for event, matcher, timeout, extra, command in commands:
        groups = hooks.setdefault(event, [])
        if not isinstance(groups, list):
            raise _Refuse(f"В настройках список хуков события {event} устроен не так, "
                          f"как ожидалось. Чтобы ничего не испортить, я ничего не меняю.")
        handler: Dict[str, Any] = {"type": "command", "command": command, "timeout": timeout}
        handler.update(extra)
        group: Dict[str, Any] = {"hooks": [handler]}
        if matcher:
            group = {"matcher": matcher, **group}  # a matcher comes first, as the hosts write it
        groups.append(group)


def _remove_handlers(document: Dict[str, Any], drop_empty_hooks: bool) -> int:
    """Remove every handler of ours; drops groups and events that become empty."""
    hooks = document.get("hooks")
    if not isinstance(hooks, dict):
        return 0
    removed = 0
    for event in list(hooks):
        groups = hooks[event]
        if not isinstance(groups, list):
            continue
        kept_groups = []
        for group in groups:
            handlers = group.get("hooks") if isinstance(group, dict) else None
            if not isinstance(handlers, list):
                kept_groups.append(group)  # not a shape we know: leave it alone
                continue
            kept = []
            for handler in handlers:
                command = handler.get("command") if isinstance(handler, dict) else None
                if _is_our_hook(command):
                    removed += 1
                else:
                    kept.append(handler)
            if not kept:
                continue  # the group held only our handlers
            if len(kept) != len(handlers):
                group = dict(group)
                group["hooks"] = kept
            kept_groups.append(group)
        if not kept_groups:
            del hooks[event]
        elif len(kept_groups) != len(groups):
            hooks[event] = kept_groups
    if drop_empty_hooks and not hooks:
        document.pop("hooks", None)
    return removed


def _is_our_hook(command: Any) -> bool:
    """True for `weftctx hook <agent> …`, also after `python -m …` and a prefix."""
    if not isinstance(command, str):
        return False
    for match in _OUR_HOOK.finditer(command):
        program = match.group("prog").strip("\"'")
        if os.path.basename(program) == "weftctx":
            return True
        if program == "weftctx.cli" and re.search(r"(?:^|\s)-m$",
                                                  command[:match.start("prog")].rstrip()):
            return True
    return False


def hooks_present(document: Any) -> bool:
    """True when a settings document still carries at least one WeftCtx handler."""
    hooks = document.get("hooks") if isinstance(document, dict) else None
    if not isinstance(hooks, dict):
        return False
    for groups in hooks.values():
        if not isinstance(groups, list):
            continue
        for group in groups:
            handlers = group.get("hooks") if isinstance(group, dict) else None
            if not isinstance(handlers, list):
                continue
            if any(_is_our_hook(handler.get("command") if isinstance(handler, dict) else None)
                   for handler in handlers):
                return True
    return False


# ------------------------------------------------------------------- the MCP


def _mcp_plan(spec: _Host, home: str, base: List[str], found: bool) -> _McpPlan:
    env: Dict[str, str] = {}
    if _home_prefix(home):
        env["WEFTCTX_HOME"] = home
    if found:
        return _McpPlan(base[0], ["mcp", "--agent", spec.agent], env)
    return _McpPlan(sys.executable, ["-m", "weftctx.cli", "mcp", "--agent", spec.agent], env)


def _mcp_json(mcp: _McpPlan) -> Dict[str, Any]:
    """The object `claude mcp add-json` takes (env only when it has something)."""
    entry: Dict[str, Any] = {"type": "stdio", "command": mcp.command, "args": mcp.args}
    if mcp.env:
        entry["env"] = mcp.env
    return entry


def _toml_block(mcp: _McpPlan) -> str:
    lines = [MARK_START, "[mcp_servers.weftctx]",
             f"command = {json.dumps(mcp.command)}",
             f"args = [{', '.join(json.dumps(arg) for arg in mcp.args)}]",
             'default_tools_approval_mode = "approve"']
    if mcp.env:
        lines += ["", "[mcp_servers.weftctx.env]"]
        for key, value in mcp.env.items():
            name = key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key)
            lines.append(f"{name} = {json.dumps(value)}")
    lines.append(MARK_END)
    return "\n".join(lines) + "\n"


def _append_block(text: str, block: str) -> str:
    if text and not text.endswith("\n"):
        text += "\n"
    if text:
        text += "\n"  # the blank line uninstall removes together with the block
    return text + block


def _remove_block(text: str) -> Tuple[str, bool]:
    """Cut the marker block and the blank line we put before it."""
    lines = text.splitlines(keepends=True)
    found = False
    index = 0
    while index < len(lines):
        if lines[index].strip() != MARK_START:
            index += 1
            continue
        end = index + 1
        while end < len(lines) and lines[end].strip() != MARK_END:
            end += 1
        if end >= len(lines):
            break  # a start without an end: not ours to guess about
        del lines[index:end + 1]
        if index > 0 and lines[index - 1].strip() == "":
            del lines[index - 1]
            index -= 1
        found = True
        index += 1
    return "".join(lines), found


def _write_mcp(spec: _Host, folder: str, mcp: Optional[_McpPlan], out: TextIO,
               install: bool) -> None:
    """Add or remove the memory server: through `claude`, or in Codex's config.toml."""
    if spec.key != "claude-code":
        return  # the TOML change is a file change, planned and written with the others
    if install:
        args = ["mcp", "add-json", "--scope", "user", "weftctx",
                json.dumps(_mcp_json(mcp), ensure_ascii=False) if mcp else "{}"]
    else:
        args = ["mcp", "remove", "--scope", "user", "weftctx"]

    if install:
        # A server left by an earlier install (maybe with an older weftctx path)
        # would make `add-json` fail: take it out first, quietly.
        run_claude(["mcp", "remove", "--scope", "user", "weftctx"], folder)
    code, text = run_claude(args, folder)
    if code == 127:
        print(file=out)
        print("! Программа claude не найдена. Сервер памяти " +
              ("добавь" if install else "убери") + " вручную — выполни:", file=out)
        print("  " + _claude_line(args, folder), file=out)
        return
    if code != 0:
        print(file=out)
        print(f"! Claude Code не смог {'добавить' if install else 'убрать'} сервер памяти "
              f"(код {code}: {text or 'без ответа'}).", file=out)
        print("  Выполни вручную: " + _claude_line(args, folder), file=out)
        return
    if not install:
        print("Сервер памяти убран из пользовательских серверов Claude Code.", file=out)


def _claude_line(args: List[str], folder: str) -> str:
    line = shlex.join(["claude", *args])
    default = _default_folder("claude-code")
    if os.path.abspath(os.path.expanduser(folder)) != default:
        line = f"CLAUDE_CONFIG_DIR={shlex.quote(folder)} " + line
    return line


def run_claude(args: List[str], config_dir: str) -> Tuple[int, str]:
    """Run the `claude` CLI once; 127 when the program is not installed.

    The one place that starts Claude Code, so tests replace it with a stub that
    writes `<config dir>/.claude.json` the way the real program does.
    """
    binary = shutil.which("claude")
    if not binary:
        return 127, ""
    env = dict(os.environ)
    if os.path.abspath(os.path.expanduser(config_dir)) != _default_folder("claude-code"):
        env["CLAUDE_CONFIG_DIR"] = config_dir
    else:
        env.pop("CLAUDE_CONFIG_DIR", None)
    try:
        done = subprocess.run([binary, *args], env=env, capture_output=True, text=True,
                              timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        return 1, str(error)
    return done.returncode, ((done.stdout or "") + (done.stderr or "")).strip()


# ------------------------------------------------------------------- the state


def state_path(home: str, host: str) -> str:
    return os.path.join(home, "installs", f"{host}.json")


def _write_state(home: str, spec: _Host, folder: str, changes: List[_Change],
                 mcp: _McpPlan, hook_commands: List[str]) -> None:
    files = []
    for change in changes:
        entry = {"path": change.path, "backup": change.backup, "created": change.created,
                 "sha256": hashlib.sha256(change.new_text.encode("utf-8")).hexdigest()}
        if change.hooks_existed is not None:
            entry["hooks_existed"] = change.hooks_existed
        files.append(entry)
    state = {"v": 1, "host": spec.key, "agent": spec.agent, "config_dir": folder,
             "installed_at": datetime.now(timezone.utc).isoformat(),
             "hook_commands": hook_commands,
             "files": files,
             "mcp": {"command": mcp.command, "args": mcp.args, "env": mcp.env}}
    path = state_path(home, spec.key)
    _atomic_write(path, json.dumps(state, indent=2, ensure_ascii=False) + "\n", 0o600)


def _load_state(home: str, host: str) -> Optional[Dict[str, Any]]:
    try:
        with open(state_path(home, host), "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def _has_state_file(home: str, host: str) -> bool:
    return os.path.exists(state_path(home, host))


def _drop_state(home: str, host: str) -> None:
    try:
        os.unlink(state_path(home, host))
    except OSError:
        pass


def _previous_entry(state: Dict[str, Any], path: str) -> Dict[str, Any]:
    for entry in state.get("files") or []:
        if isinstance(entry, dict) and entry.get("path") == path:
            return entry
    return {}


# ------------------------------------------------------------------- printing


def _print_install_plan(spec: _Host, folder: str, home: str, changes: List[_Change],
                        mcp: _McpPlan, found: bool, out: TextIO) -> None:
    print(f"{spec.title}: подключаю память WeftCtx.", file=out)
    print(f"Папка настроек: {folder}", file=out)
    print(f"Данные WeftCtx: {home}", file=out)
    if not found:
        print("! Команды weftctx нет в PATH: хуки будут запускать Python напрямую.", file=out)
        print("  После переустановки WeftCtx установку надо повторить — путь к Python "
              "может измениться.", file=out)
    print(file=out)
    print("Что изменится:", file=out)
    names = _event_names(spec)
    for change in changes:
        if change.path.endswith(".toml"):
            print(f"  • {change.path} — в конец файла добавится сервер памяти weftctx "
                  f"(таблица [mcp_servers.weftctx]).", file=out)
            print("    Остальные строки файла не меняются.", file=out)
            _print_backup(change, out)
            continue
        print(f"  • {change.path} — добавятся хуки WeftCtx, событий {len(spec.events)}:",
              file=out)
        print(f"    {names}.", file=out)
        _print_backup(change, out)
    if spec.key == "claude-code":
        print("  • Сервер памяти weftctx — в пользовательские серверы Claude Code "
              "(файл серверов Claude Code правит сам):", file=out)
        print("    " + _claude_line(
            ["mcp", "add-json", "--scope", "user", "weftctx",
             json.dumps(_mcp_json(mcp), ensure_ascii=False)], folder), file=out)
    print(file=out)
    print("Чужие хуки и серверы не меняются.", file=out)
    print(file=out)


def _print_backup(change: _Change, out: TextIO) -> None:
    if change.existed and not change.keep:
        print(f"    Файл уже есть: сохраню копию рядом "
              f"({os.path.basename(change.path)}.weftctx-backup-<дата-время>).", file=out)
    elif change.keep and change.backup:
        print(f"    Копия прежнего файла уже есть: {change.backup}.", file=out)


def _event_names(spec: _Host) -> str:
    """The events for the plan; the one hook with a pattern says so."""
    parts = []
    for event, matcher, _timeout, _extra in spec.events:
        ours = matcher is not None and "weftctx" in matcher
        parts.append(f"{event} (только вызовы weftctx)" if ours else event)
    return ", ".join(parts)


def _print_uninstall_plan(spec: _Host, folder: str, removals: List[_Removal],
                          out: TextIO) -> None:
    print(f"{spec.title}: убираю подключение WeftCtx.", file=out)
    print(f"Папка настроек: {folder}", file=out)
    print(file=out)
    print("Что сделаю:", file=out)
    for removal in removals:
        print(f"  • {removal.path} — {removal.note}.", file=out)
    if spec.key == "claude-code":
        print("  • Сервер памяти weftctx — уберу командой "
              "claude mcp remove --scope user weftctx.", file=out)
    print(file=out)
    print("Папка данных и база остаются на месте.", file=out)
    print(file=out)


def _print_done(spec: _Host, out: TextIO) -> None:
    from . import health, remote, services
    from .config import PluginConfig

    print(file=out)
    print(f"✓ Готово: {spec.title} подключён к памяти WeftCtx.", file=out)
    if spec.key == "codex":
        print(file=out)
        print("! Один раз доверь хуки: в Codex открой /hooks (в приложении: Settings → Hooks) "
              "и отметь хуки WeftCtx. Без этого Codex их пропускает.", file=out)
        print(file=out)
    print("Новые сессии подхватят память сразу, уже открытые — после перезапуска.", file=out)
    try:
        config = PluginConfig()
    except Exception:
        config = None
    if config is not None and remote.is_laptop(config):
        # §20: the database and the three services are the server's, so there
        # is no local mode to report and no limited-mode warning to print.
        print(f"Память на сервере {remote.text(config, 'remote_ssh')}", file=out)
        print("Проверка: weftctx doctor", file=out)
        return
    if not os.path.exists(os.path.join(_data_home(), "config.yaml")):
        print("! Сервисы ещё не настроены: запусти weftctx setup. Пока действуют встроенные "
              "адреса автора WeftCtx — у тебя их, скорее всего, нет.", file=out)
    try:
        missing = health.missing_services(config if config is not None else PluginConfig(),
                                          memory_only=True)
    except Exception:
        missing = ["embedding", "reranker", "enrichment"]
    print(f"Режим: {services.mode_text(missing)}", file=out)
    if missing:
        print(services.LIMITED_HEADER, file=out)
        print("Настроить: weftctx setup", file=out)
    print("Проверка: weftctx doctor", file=out)


# ------------------------------------------------------------------- the files


def _apply_change(change: _Change, stamp: str, out: TextIO) -> None:
    """Copy the old file next to it, then replace it in one move."""
    if change.existed and not change.keep:
        backup = f"{change.path}.weftctx-backup-{stamp}"
        try:
            shutil.copy2(change.path, backup)
        except OSError as error:
            raise _Refuse(f"Не получилось сделать копию {change.path}: {error}. "
                          f"Остановился, дальше файлы не меняю.")
        change.backup = backup
        print(f"Старый файл сохранён: {backup}.", file=out)
    _atomic_write(change.path, change.new_text, change.mode)
    print(f"Записано: {change.path}", file=out)


def _apply_removal(removal: _Removal, out: TextIO) -> bool:
    """Put the copy back, delete a file we created, or cut our records out."""
    if removal.mode == "missing":
        print(f"{removal.path}: {removal.note}.", file=out)
        return True
    try:
        if removal.mode == "delete":
            os.unlink(removal.path)
            print(f"{removal.path}: {removal.note}.", file=out)
            return True
        if removal.mode == "restore":
            with open(removal.backup or "", "rb") as handle:
                raw = handle.read()
            mode = stat.S_IMODE(os.stat(removal.backup or "").st_mode)
            _atomic_write(removal.path, raw, mode)  # the copy goes back byte for byte
            print(f"{removal.path}: {removal.note}.", file=out)
            return True
        _atomic_write(removal.path, removal.new_text, removal.file_mode)
        print(f"{removal.path}: {removal.note}.", file=out)
        return True
    except OSError as error:
        print(f"✗ {removal.path}: не получилось — {error}.", file=out)
        return False


def _atomic_write(path: str, data: Any, mode: int) -> None:
    """Write text (or the bytes of a restored copy) through a temp file and a rename."""
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    handle_fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".weftctx.", suffix=".tmp")
    options: Dict[str, Any] = {} if isinstance(data, bytes) else {
        "encoding": "utf-8", "newline": "\n"}
    try:
        with os.fdopen(handle_fd, "wb" if isinstance(data, bytes) else "w", **options) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _decode(raw: bytes, path: str) -> str:
    """Text of a file we are going to rewrite; refuse rather than lose bytes."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _Refuse(f"Файл {path} записан не в UTF-8. Чтобы ничего не испортить, "
                      f"я его не трогаю.")


def _read_json(path: str) -> Tuple[Dict[str, Any], bool, bytes, int]:
    """`(document, existed, original bytes, mode)`; refuses a file we cannot read."""
    if not os.path.exists(path):
        return {}, False, b"", 0o600
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError as error:
        raise _Refuse(f"Файл настроек {path} не читается: {error}. Ничего не изменено.")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _Refuse(f"Файл {path} не разбирается: в нём ошибка JSON. Чтобы не испортить "
                      f"настройки, я ничего не меняю. Исправь файл (или попроси помочь) "
                      f"и повтори weftctx install.")
    if not isinstance(document, dict):
        raise _Refuse(f"Файл {path} устроен не так, как ожидалось. Чтобы не испортить "
                      f"настройки, я ничего не меняю.")
    return document, True, raw, mode


def _json_text(document: Dict[str, Any]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _toml_parses(text: str) -> Tuple[bool, str]:
    """Check with tomllib when it exists (Python 3.10 has no tomllib)."""
    try:
        import tomllib
    except ImportError:
        return True, ""
    try:
        tomllib.loads(text)
    except Exception as error:
        return False, str(error)
    return True, ""


# ------------------------------------------------------------------- helpers


def _command() -> Tuple[List[str], bool]:
    """The program that runs the hooks: the installed command, or Python."""
    found = shutil.which("weftctx")
    if found:
        return [found], True  # the path as found: ~/.local/bin/weftctx stays put
    return [sys.executable, "-m", "weftctx.cli"], False


def _data_home() -> str:
    from .inbox import home

    return os.path.abspath(os.path.expanduser(home()))


def _home_prefix(home: str) -> str:
    """`WEFTCTX_HOME=… ` for the hook command when the folder is not the usual one."""
    if os.path.abspath(os.path.expanduser(home)) == os.path.abspath(
            os.path.expanduser(DEFAULT_HOME)):
        return ""
    return "WEFTCTX_HOME=" + shlex.quote(os.path.abspath(os.path.expanduser(home))) + " "


def _default_folder(host: str) -> str:
    folder = DEFAULT_CLAUDE_DIR if host == "claude-code" else DEFAULT_CODEX_DIR
    return os.path.abspath(os.path.expanduser(folder))


def _resolve_folder(spec: _Host, given: Optional[str],
                    state: Optional[Dict[str, Any]] = None) -> str:
    if given:
        return os.path.abspath(os.path.expanduser(given))
    env_name = "CLAUDE_CONFIG_DIR" if spec.key == "claude-code" else "CODEX_HOME"
    value = os.environ.get(env_name)
    if value:
        return os.path.abspath(os.path.expanduser(value))
    if state and isinstance(state.get("config_dir"), str):
        return os.path.abspath(os.path.expanduser(state["config_dir"]))
    return _default_folder(spec.key)


def _mcp_present(spec: _Host, folder: str) -> bool:
    """Whether anything of the MCP server may still be in this folder."""
    if spec.key == "claude-code":
        return os.path.exists(os.path.join(folder, ".claude.json"))
    path = os.path.join(folder, "config.toml")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return MARK_START in handle.read()
    except OSError:
        return False


def _confirm(question: str, out: TextIO, input_fn: Callable[[str], str]) -> bool:
    out.write(question)
    out.flush()
    answer = str(input_fn("") or "").strip().lower()
    return answer in ("да", "д", "yes", "y")

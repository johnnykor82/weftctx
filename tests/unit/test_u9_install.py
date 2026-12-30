"""Универсальная память, шаг 9: `weftctx install` и `weftctx uninstall`.

Ничего настоящего не трогаем: папки настроек хостов лежат в `tmp_path`,
`WEFTCTX_HOME` указывает туда же. `shutil.which` подменён, а `claude` (одна
функция `weftctx.install.run_claude`) заменена заглушкой, которая правит
`<папка>/.claude.json` так же, как это делает настоящая программа.
"""
import io
import json
import os
import pathlib
import shlex
import stat
import subprocess
import sys

import pytest

from weftctx import cli, config as config_module, doctor, inbox
from weftctx import install as install_cmd

ROOT = pathlib.Path(__file__).resolve().parents[2]
WEFTCTX = "/opt/weft-bin/weftctx"
CLAUDE = "/opt/claude-bin/claude"
OTHER_WEFTCTX = "/opt/old-bin/weftctx"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test owns its data folder; nothing outside tmp_path is touched."""
    folder = tmp_path / "home"
    monkeypatch.setenv("WEFTCTX_HOME", str(folder))
    monkeypatch.setattr(config_module, "PLUGIN_DIR", str(folder))
    return folder


@pytest.fixture
def claude_dir(tmp_path):
    folder = tmp_path / "claude"
    folder.mkdir()
    return folder


@pytest.fixture
def codex_dir(tmp_path):
    folder = tmp_path / "codex"
    folder.mkdir()
    return folder


# ------------------------------------------------------------------ helpers


def _which(monkeypatch, weftctx=WEFTCTX, claude=CLAUDE):
    """What `shutil.which` answers: the paths of the two programs, or None."""
    def which(name):
        return {"weftctx": weftctx, "claude": claude}.get(name)

    monkeypatch.setattr(install_cmd.shutil, "which", which)


class _Claude:
    """Stands in for the `claude` program: keeps `.claude.json` the real way."""

    def __init__(self):
        self.calls = []

    def __call__(self, args, config_dir):
        self.calls.append(list(args))
        folder = pathlib.Path(config_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ".claude.json"
        document = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        servers = document.setdefault("mcpServers", {})
        if args[:2] == ["mcp", "add-json"]:
            assert args[:5] == ["mcp", "add-json", "--scope", "user", "weftctx"]
            servers["weftctx"] = json.loads(args[-1])
            text = "Added stdio MCP server weftctx to user config"
        elif args[:2] == ["mcp", "remove"]:
            servers.pop("weftctx", None)
            text = "Removed MCP server weftctx from user config"
        else:  # pragma: no cover - a wrong command line is a test bug
            raise AssertionError(args)
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        return 0, text

    @property
    def added(self):
        return [call for call in self.calls if call[:2] == ["mcp", "add-json"]]

    @property
    def removed(self):
        return [call for call in self.calls if call[:2] == ["mcp", "remove"]]


@pytest.fixture
def claude_cli(monkeypatch):
    fake = _Claude()
    monkeypatch.setattr(install_cmd, "run_claude", fake)
    return fake


def _answers(values):
    queue = list(values)

    def input_fn(prompt):
        assert queue, f"unexpected prompt: {prompt!r}"
        return queue.pop(0)

    return input_fn


def _install(host, folder, home=None, yes=True, dry_run=False, answers=()):
    out = io.StringIO()
    code = install_cmd.run_install(host, config_dir=str(folder), dry_run=dry_run, yes=yes,
                                   out=out, input_fn=_answers(answers))
    return code, out.getvalue()


def _uninstall(host, folder, yes=True, answers=()):
    out = io.StringIO()
    code = install_cmd.run_uninstall(host, config_dir=str(folder), yes=yes, out=out,
                                     input_fn=_answers(answers))
    return code, out.getvalue()


def _prefix(home):
    return "WEFTCTX_HOME=" + shlex.quote(str(home)) + " "


def _settings(folder):
    return json.loads((pathlib.Path(folder) / "settings.json").read_text(encoding="utf-8"))


def _hooks(document):
    return document["hooks"]


def _ours(groups):
    """Our handlers of one event group list."""
    return [handler for group in groups for handler in group.get("hooks", [])
            if "weftctx" in str(handler.get("command", ""))]


def _handlers(document, event):
    return [group for group in document["hooks"][event]]


def _backups(folder, name="settings.json"):
    return sorted(pathlib.Path(folder).glob(name + ".weftctx-backup-*"))


def _state(home, host="claude-code"):
    return json.loads((pathlib.Path(home) / "installs" / f"{host}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------- Claude Code: install


def test_claude_install_into_an_empty_folder(claude_dir, home, monkeypatch, claude_cli):
    _which(monkeypatch)

    code, text = _install("claude-code", claude_dir)

    assert code == 0, text
    path = claude_dir / "settings.json"
    assert path.exists()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert path.read_text(encoding="utf-8").endswith("\n")

    document = _settings(claude_dir)
    expected = {
        "SessionStart": (None, 10), "UserPromptSubmit": (None, 10),
        "PreToolUse": ("mcp__weftctx__.*", 10), "PostToolUse": ("*", 10),
        "PostToolUseFailure": ("*", 10), "Stop": (None, 10), "SubagentStop": (None, 10),
        "PreCompact": (None, 10), "PostCompact": (None, 10), "SessionEnd": (None, 5),
    }
    assert set(_hooks(document)) == set(expected)
    for event, (matcher, timeout) in expected.items():
        groups = _handlers(document, event)
        assert len(groups) == 1, event
        group = groups[0]
        if matcher is None:
            assert "matcher" not in group
        else:
            assert group["matcher"] == matcher
        handler = group["hooks"][0]
        assert handler["type"] == "command"
        assert handler["timeout"] == timeout
        assert handler["command"] == _prefix(home) + f"{WEFTCTX} hook claude_code {event}"

    servers = json.loads((claude_dir / ".claude.json").read_text(encoding="utf-8"))["mcpServers"]
    assert servers["weftctx"] == {"type": "stdio", "command": WEFTCTX,
                                  "args": ["mcp", "--agent", "claude_code"],
                                  "env": {"WEFTCTX_HOME": str(home)}}
    assert len(claude_cli.added) == 1

    state = _state(home)
    assert state["host"] == "claude-code" and state["agent"] == "claude_code"
    assert state["config_dir"] == str(claude_dir)
    entry = state["files"][0]
    assert entry["path"] == str(path) and entry["created"] is True
    assert entry["sha256"] == install_cmd.hashlib.sha256(path.read_bytes()).hexdigest()
    assert state["hook_commands"][0].endswith("hook claude_code SessionStart")
    assert state["mcp"]["args"] == ["mcp", "--agent", "claude_code"]


def test_claude_install_keeps_the_users_hooks_and_their_place(claude_dir, home, monkeypatch,
                                                              claude_cli):
    _which(monkeypatch)
    original = {
        "model": "opus",
        "permissions": {"allow": ["Bash(ls:*)"]},
        "hooks": {
            "PostToolUse": [
                {"matcher": "Bash", "hooks": [
                    {"type": "command", "command": "echo mine", "timeout": 3}]},
            ],
            "Notification": [
                {"hooks": [{"type": "command", "command": "say hey"}]},
            ],
        },
    }
    path = claude_dir / "settings.json"
    path.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o640)

    code, text = _install("claude-code", claude_dir)

    assert code == 0, text
    document = _settings(claude_dir)
    assert document["model"] == "opus"
    assert document["permissions"] == {"allow": ["Bash(ls:*)"]}
    groups = document["hooks"]["PostToolUse"]
    assert groups[0] == original["hooks"]["PostToolUse"][0]  # theirs, untouched
    assert len(groups) == 2 and len(_ours(groups)) == 1      # ours is its own group
    assert document["hooks"]["Notification"] == original["hooks"]["Notification"]
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640

    backups = _backups(claude_dir)
    assert len(backups) == 1
    assert backups[0].read_bytes() == (json.dumps(original, indent=2) + "\n").encode()
    assert str(backups[0]) in text
    assert _state(home)["files"][0]["backup"] == str(backups[0])


def test_claude_uninstall_right_after_install_restores_the_bytes(claude_dir, home, monkeypatch,
                                                                 claude_cli):
    _which(monkeypatch)
    original = '{"model": "opus", "hooks": {"PostToolUse": [{"hooks": ' \
               '[{"type": "command", "command": "echo mine"}]}]}}\n'
    path = claude_dir / "settings.json"
    path.write_text(original, encoding="utf-8")

    assert _install("claude-code", claude_dir)[0] == 0
    backup = _backups(claude_dir)[0]
    assert backup.read_text(encoding="utf-8") == original

    code, text = _uninstall("claude-code", claude_dir)

    assert code == 0, text
    assert path.read_text(encoding="utf-8") == original  # byte for byte
    assert "верну копию" in text
    # One quiet remove before add-json at install, one at uninstall.
    assert len(claude_cli.removed) == 2
    assert not (pathlib.Path(home) / "installs" / "claude-code.json").exists()
    assert "Папка данных и база не тронуты" in text


def test_claude_uninstall_keeps_what_the_user_added_after_the_install(claude_dir, home,
                                                                     monkeypatch, claude_cli):
    _which(monkeypatch)
    user_hook = {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo mine"}]}
    path = claude_dir / "settings.json"
    path.write_text(json.dumps({"hooks": {"PostToolUse": [user_hook]}}, indent=2) + "\n",
                    encoding="utf-8")

    assert _install("claude-code", claude_dir)[0] == 0

    # The user edits the file after the install: a new hook and a new setting.
    document = _settings(claude_dir)
    document["hooks"]["PostToolUse"].append(
        {"matcher": "Edit", "hooks": [{"type": "command", "command": "echo later"}]})
    document["hooks"]["SessionStart"] = [
        {"hooks": [{"type": "command", "command": "echo start"}]}]
    document["env"] = {"FOO": "bar"}
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    code, text = _uninstall("claude-code", claude_dir)

    assert code == 0, text
    assert "файл менялся после установки" in text
    now = _settings(claude_dir)
    assert now["env"] == {"FOO": "bar"}
    assert now["hooks"]["PostToolUse"] == [
        user_hook,
        {"matcher": "Edit", "hooks": [{"type": "command", "command": "echo later"}]}]
    assert now["hooks"]["SessionStart"] == [
        {"hooks": [{"type": "command", "command": "echo start"}]}]
    assert not _ours(now["hooks"]["PostToolUse"])


def test_claude_install_twice_adds_nothing_and_a_new_path_replaces_the_old(
        claude_dir, home, monkeypatch, claude_cli):
    _which(monkeypatch)
    (claude_dir / "settings.json").write_text('{"model": "opus"}\n', encoding="utf-8")
    assert _install("claude-code", claude_dir)[0] == 0

    code, text = _install("claude-code", claude_dir)

    assert code == 0, text
    document = _settings(claude_dir)
    for event, groups in document["hooks"].items():
        assert len(groups) == 1, event
        assert len(groups[0]["hooks"]) == 1, event
    assert len(_backups(claude_dir)) == 1  # the first copy is kept, not doubled
    assert _state(home)["files"][0]["created"] is False

    _which(monkeypatch, weftctx=OTHER_WEFTCTX)
    assert _install("claude-code", claude_dir)[0] == 0

    document = _settings(claude_dir)
    commands = [handler["command"] for groups in document["hooks"].values()
                for group in groups for handler in group["hooks"]]
    assert len(commands) == 10
    assert all(OTHER_WEFTCTX in command for command in commands)
    assert all(WEFTCTX not in command for command in commands)


def test_claude_uninstall_without_a_record_removes_only_our_handlers(claude_dir, home,
                                                                     monkeypatch, claude_cli):
    _which(monkeypatch)
    assert _install("claude-code", claude_dir)[0] == 0
    (pathlib.Path(home) / "installs" / "claude-code.json").unlink()

    code, text = _uninstall("claude-code", claude_dir)

    assert code == 0, text
    document = _settings(claude_dir)
    assert not any(_ours(groups) for groups in document.get("hooks", {}).values())


@pytest.mark.parametrize("host, names", [("claude-code", ["settings.json"]),
                                         ("codex", ["hooks.json", "config.toml"])])
def test_uninstall_deletes_the_files_the_install_created(tmp_path, home, monkeypatch,
                                                         claude_cli, host, names):
    _which(monkeypatch)
    folder = tmp_path / host
    folder.mkdir()
    assert _install(host, folder)[0] == 0
    assert all((folder / name).exists() for name in names)

    code, text = _uninstall(host, folder)

    assert code == 0, text
    assert not any((folder / name).exists() for name in names)
    assert "файл создан установкой — удалю его" in text
    assert not (pathlib.Path(home) / "installs" / f"{host}.json").exists()


# ------------------------------------------------------------- Codex: install


CODEX_CONFIG = """# my own settings
model = "gpt-6-luna"

[profiles.fast]
model = "gpt-6-mini"
"""


def test_codex_install_and_uninstall_are_byte_exact(codex_dir, home, monkeypatch):
    _which(monkeypatch)
    config = codex_dir / "config.toml"
    config.write_text(CODEX_CONFIG, encoding="utf-8")
    hooks = codex_dir / "hooks.json"
    original_hooks = {"description": "my hooks",
                      "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo mine",
                                                     "timeout": 2}]}]}}
    hooks.write_text(json.dumps(original_hooks, indent=2) + "\n", encoding="utf-8")

    code, text = _install("codex", codex_dir)

    assert code == 0, text
    print(text)  # the owner reads this transcript (pytest -s)
    document = json.loads(hooks.read_text(encoding="utf-8"))
    assert document["description"] == "my hooks"
    assert document["hooks"]["Stop"][0] == original_hooks["hooks"]["Stop"][0]
    assert set(document["hooks"]) == {"SessionStart", "UserPromptSubmit", "PreToolUse",
                                      "PostToolUse", "PreCompact", "PostCompact", "Stop",
                                      "SessionEnd"}
    session_start = document["hooks"]["SessionStart"][0]["hooks"][0]
    assert session_start["additionalContextLimit"] == 4000
    assert session_start["timeout"] == 10
    assert session_start["command"] == _prefix(home) + f"{WEFTCTX} hook codex SessionStart"
    assert document["hooks"]["PreToolUse"][0]["matcher"] == "^mcp__weftctx__.*"
    assert "matcher" not in document["hooks"]["PostToolUse"][0]
    assert document["hooks"]["SessionEnd"][-1]["hooks"][0]["timeout"] == 3

    written = config.read_text(encoding="utf-8")
    assert written.startswith(CODEX_CONFIG)
    assert written.endswith(install_cmd.MARK_END + "\n")
    assert "\n\n" + install_cmd.MARK_START in written
    block = written[written.index(install_cmd.MARK_START):]
    assert "[mcp_servers.weftctx]" in block
    assert f"command = {json.dumps(WEFTCTX)}" in block
    assert 'args = ["mcp", "--agent", "codex"]' in block
    assert 'default_tools_approval_mode = "approve"' in block
    assert f'WEFTCTX_HOME = "{home}"' in block
    tomllib = pytest.importorskip("tomllib")  # Python 3.10 has none: the check is skipped
    parsed = tomllib.loads(written)
    assert parsed["mcp_servers"]["weftctx"]["args"] == ["mcp", "--agent", "codex"]
    assert parsed["mcp_servers"]["weftctx"]["env"]["WEFTCTX_HOME"] == str(home)
    assert parsed["profiles"]["fast"]["model"] == "gpt-6-mini"

    code, text = _uninstall("codex", codex_dir)

    assert code == 0, text
    assert config.read_text(encoding="utf-8") == CODEX_CONFIG
    assert hooks.read_text(encoding="utf-8") == json.dumps(original_hooks, indent=2) + "\n"
    assert not (pathlib.Path(home) / "installs" / "codex.json").exists()


def test_codex_refuses_a_server_it_did_not_add(codex_dir, home, monkeypatch):
    _which(monkeypatch)
    text = CODEX_CONFIG + '\n[mcp_servers.weftctx]\ncommand = "/usr/bin/other"\n'
    config = codex_dir / "config.toml"
    config.write_text(text, encoding="utf-8")

    code, printed = _install("codex", codex_dir)

    assert code == 1
    assert "уже есть свой сервер mcp_servers.weftctx" in printed
    assert config.read_text(encoding="utf-8") == text
    assert not (codex_dir / "hooks.json").exists()
    assert not (pathlib.Path(home) / "installs").exists()


def test_codex_uninstall_after_the_user_edited_config_removes_only_the_block(
        codex_dir, home, monkeypatch):
    _which(monkeypatch)
    config = codex_dir / "config.toml"
    config.write_text(CODEX_CONFIG, encoding="utf-8")
    assert _install("codex", codex_dir)[0] == 0

    edited = "# a line the user added later\n" + config.read_text(encoding="utf-8")
    config.write_text(edited, encoding="utf-8")

    code, text = _uninstall("codex", codex_dir)

    assert code == 0, text
    assert config.read_text(encoding="utf-8") == "# a line the user added later\n" + CODEX_CONFIG
    assert install_cmd.MARK_START not in config.read_text(encoding="utf-8")
    assert "файл менялся после установки" in text


def test_a_non_default_data_folder_goes_into_every_command(codex_dir, home, monkeypatch,
                                                           claude_cli):
    _which(monkeypatch)
    assert _install("codex", codex_dir)[0] == 0
    document = json.loads((codex_dir / "hooks.json").read_text(encoding="utf-8"))
    commands = [handler["command"] for groups in document["hooks"].values()
                for group in groups for handler in group["hooks"]]
    assert commands and all(command.startswith(_prefix(home)) for command in commands)
    block = (codex_dir / "config.toml").read_text(encoding="utf-8")
    assert f'WEFTCTX_HOME = "{home}"' in block

    claude = codex_dir.parent / "claude"
    claude.mkdir()
    assert _install("claude-code", claude)[0] == 0
    document = _settings(claude)
    commands = [handler["command"] for groups in document["hooks"].values()
                for group in groups for handler in group["hooks"]]
    assert all(command.startswith(_prefix(home)) for command in commands)
    servers = json.loads((claude / ".claude.json").read_text(encoding="utf-8"))
    assert servers["mcpServers"]["weftctx"]["env"] == {"WEFTCTX_HOME": str(home)}


def test_the_usual_data_folder_adds_no_prefix():
    # Only the comparison: nothing is written to the real folder.
    assert install_cmd._home_prefix("~/.weftctx") == ""
    assert install_cmd._home_prefix(os.path.expanduser("~/.weftctx")) == ""
    assert install_cmd._home_prefix("/tmp/other") == "WEFTCTX_HOME=/tmp/other "


# --------------------------------------------------------- questions and plans


def test_dry_run_writes_nothing_and_starts_no_program(claude_dir, home, monkeypatch,
                                                      claude_cli):
    _which(monkeypatch)

    code, text = _install("claude-code", claude_dir, dry_run=True)

    assert code == 0
    assert "--dry-run" in text
    assert "Что изменится" in text
    assert not (claude_dir / "settings.json").exists()
    assert not (pathlib.Path(home) / "installs").exists()
    assert claude_cli.calls == []


@pytest.mark.parametrize("answer", ["нет", "", "n", "no"])
def test_a_no_or_an_empty_answer_changes_nothing(claude_dir, home, monkeypatch, claude_cli,
                                                 answer):
    _which(monkeypatch)

    code, text = _install("claude-code", claude_dir, yes=False, answers=[answer])

    assert code == 0
    assert "Ничего не изменено." in text
    assert "Изменить настройки? (да/нет)" in text
    assert not (claude_dir / "settings.json").exists()
    assert claude_cli.calls == []


def test_only_an_explicit_yes_proceeds(claude_dir, home, monkeypatch, claude_cli):
    _which(monkeypatch)

    code, text = _install("claude-code", claude_dir, yes=False, answers=["да"])

    assert code == 0, text
    assert (claude_dir / "settings.json").exists()


def test_yes_skips_the_question(claude_dir, home, monkeypatch, claude_cli):
    _which(monkeypatch)

    def never(prompt):
        raise AssertionError("no question expected with --yes")

    out = io.StringIO()
    code = install_cmd.run_install("claude-code", config_dir=str(claude_dir), yes=True,
                                   out=out, input_fn=never)

    assert code == 0
    assert "да/нет" not in out.getvalue()


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_end_of_input_or_ctrl_c_writes_nothing(claude_dir, home, monkeypatch, claude_cli,
                                               error):
    _which(monkeypatch)

    def stopped(prompt):
        raise error

    out = io.StringIO()
    code = install_cmd.run_install("claude-code", config_dir=str(claude_dir), out=out,
                                   input_fn=stopped)

    assert code == 130
    assert "Ничего не изменено." in out.getvalue()
    assert not (claude_dir / "settings.json").exists()


def test_invalid_json_is_refused_before_anything_is_written(claude_dir, home, monkeypatch,
                                                            claude_cli):
    _which(monkeypatch)
    path = claude_dir / "settings.json"
    broken = '{"hooks": {"Stop": [}\n'
    path.write_text(broken, encoding="utf-8")

    code, text = _install("claude-code", claude_dir)

    assert code == 1
    assert "ошибка JSON" in text
    assert path.read_text(encoding="utf-8") == broken
    assert _backups(claude_dir) == []
    assert not (pathlib.Path(home) / "installs").exists()
    assert claude_cli.calls == []


def test_a_missing_claude_program_still_installs_the_hooks(claude_dir, home, monkeypatch):
    _which(monkeypatch, claude=None)

    code, text = _install("claude-code", claude_dir)

    assert code == 0, text
    assert (claude_dir / "settings.json").exists()
    assert "Программа claude не найдена" in text
    assert "claude mcp add-json --scope user weftctx" in text
    assert json.dumps(WEFTCTX) in text
    assert not (claude_dir / ".claude.json").exists()


def test_without_weftctx_in_path_the_hooks_run_python(claude_dir, home, monkeypatch,
                                                      claude_cli):
    _which(monkeypatch, weftctx=None)

    code, text = _install("claude-code", claude_dir)

    assert code == 0, text
    assert "Команды weftctx нет в PATH" in text
    assert "установку надо повторить" in text
    document = _settings(claude_dir)
    for event, groups in document["hooks"].items():
        command = groups[0]["hooks"][0]["command"]
        assert command == (_prefix(home) + shlex.join(
            [sys.executable, "-m", "weftctx.cli", "hook", "claude_code", event]))
    servers = json.loads((claude_dir / ".claude.json").read_text(encoding="utf-8"))
    assert servers["mcpServers"]["weftctx"] == {
        "type": "stdio", "command": sys.executable,
        "args": ["-m", "weftctx.cli", "mcp", "--agent", "claude_code"],
        "env": {"WEFTCTX_HOME": str(home)}}


def test_run_claude_sets_the_config_folder_of_a_non_default_install(claude_dir, monkeypatch):
    _which(monkeypatch, claude=CLAUDE)
    seen = {}

    def run(argv, env=None, capture_output=None, text=None, timeout=None):
        seen.update(argv=argv, env=env)
        return subprocess.CompletedProcess(argv, 0, "Added stdio MCP server weftctx\n", "")

    monkeypatch.setattr(install_cmd.subprocess, "run", run)

    code, output = install_cmd.run_claude(["mcp", "remove", "--scope", "user", "weftctx"],
                                          str(claude_dir))

    assert code == 0
    assert seen["argv"] == [CLAUDE, "mcp", "remove", "--scope", "user", "weftctx"]
    assert seen["env"]["CLAUDE_CONFIG_DIR"] == str(claude_dir)
    assert "Added stdio" in output


def test_the_final_message_names_the_mode_and_the_next_step(claude_dir, home, monkeypatch,
                                                            claude_cli):
    _which(monkeypatch)

    code, text = _install("claude-code", claude_dir)

    assert code == 0
    assert "Новые сессии подхватят память сразу, уже открытые — после перезапуска." in text
    # 0.9.0: the built-in defaults configure all three services (the author's
    # local addresses), so an empty home reports FULL mode — with the honest
    # warning that those addresses are the author's and probably not yours.
    assert "встроенные адреса автора WeftCtx" in text
    assert "Режим: полный" in text
    assert text.rstrip().endswith("Проверка: weftctx doctor")


def test_codex_text_asks_to_trust_the_hooks(codex_dir, home, monkeypatch):
    _which(monkeypatch)

    code, text = _install("codex", codex_dir)

    assert code == 0
    assert "Один раз доверь хуки: в Codex открой /hooks (в приложении: Settings → Hooks) " \
           "и отметь хуки WeftCtx. Без этого Codex их пропускает." in text
    assert "Проверка: weftctx doctor" in text


# --------------------------------------------------------------- end to end


@pytest.mark.parametrize("host, folder_name, event, payload, agent, session", [
    ("claude-code", "claude", "PostToolUse",
     {"session_id": "sess-claude", "tool_name": "Bash", "tool_input": {"command": "ls"},
      "tool_response": "out", "tool_use_id": "t1", "cwd": "/work"}, "claude_code", "sess-claude"),
    ("codex", "codex", "UserPromptSubmit",
     {"session_id": "sess-codex", "prompt": "привет", "cwd": "/work"}, "codex", "sess-codex"),
])
def test_a_generated_hook_really_writes_the_event(tmp_path, home, monkeypatch, host,
                                                  folder_name, event, payload, agent, session):
    _which(monkeypatch, weftctx=None)  # the python fallback, as on an unpackaged machine
    folder = tmp_path / folder_name
    folder.mkdir()
    assert _install(host, folder)[0] == 0
    name = "settings.json" if host == "claude-code" else "hooks.json"
    document = json.loads((folder / name).read_text(encoding="utf-8"))
    command = document["hooks"][event][0]["hooks"][0]["command"]

    env = {key: value for key, value in os.environ.items()
           if key not in ("WEFTCTX_HOME", "PYTHONPATH", "CLAUDE_CONFIG_DIR", "CODEX_HOME")}
    env.update(HOME=str(tmp_path), WEFTCTX_HOME=str(home), PYTHONPATH=str(ROOT))
    done = subprocess.run(command, shell=True, input=json.dumps(payload), text=True,
                          capture_output=True, env=env, cwd=str(ROOT), timeout=120)

    assert done.returncode == 0, done.stderr
    queued = home / "inbox" / agent / f"{session}.jsonl"
    assert queued.exists()
    envelopes = [json.loads(line) for line in queued.read_text(encoding="utf-8").splitlines()]
    assert [envelope["event"] for envelope in envelopes] == [event]
    assert envelopes[0]["agent"] == agent


# ------------------------------------------------------------------- doctor


def _doctor(home, **kwargs):
    out = io.StringIO()
    code = doctor.run_doctor(str(home), out=out, probe=False, **kwargs)
    return code, out.getvalue()


def _queue_file(home, agent, name="s1.jsonl", age=120):
    folder = pathlib.Path(home) / "inbox" / agent
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text('{"v": 1}\n', encoding="utf-8")
    os.utime(path, (path.stat().st_atime - age, path.stat().st_mtime - age))
    return path


def test_doctor_says_when_no_agent_is_connected(home):
    code, text = _doctor(home)

    assert "Ни один агент не подключён: weftctx install claude-code / " \
           "weftctx install codex." in text
    assert code == 0


def test_doctor_describes_an_installed_but_unused_agent(claude_dir, home, monkeypatch,
                                                        claude_cli):
    _which(monkeypatch)
    assert _install("claude-code", claude_dir)[0] == 0

    code, text = _doctor(home)

    assert f"✓ Claude Code: хуки и сервер памяти установлены ({claude_dir})." in text
    assert "! Claude Code: событий от агента ещё не было." in text
    # The new section comes before the queue section.
    assert text.index("Claude Code: хуки и сервер памяти") < text.index("Очередь")


def test_doctor_asks_to_trust_the_codex_hooks_while_nothing_came(codex_dir, home, monkeypatch):
    _which(monkeypatch)
    assert _install("codex", codex_dir)[0] == 0

    code, text = _doctor(home)

    assert "✓ Codex: хуки и сервер памяти установлены" in text
    assert "! Codex: событий от агента ещё не было." in text
    assert "проверь, что хуки доверены в /hooks" in text


def test_doctor_shows_when_events_started_to_arrive(claude_dir, home, monkeypatch, claude_cli):
    _which(monkeypatch)
    assert _install("claude-code", claude_dir)[0] == 0
    _queue_file(home, "claude_code", age=180)

    code, text = _doctor(home)

    assert "✓ Claude Code: последнее событие от агента — 3 мин назад." in text
    assert "событий от агента ещё не было" not in text


def test_doctor_notices_hooks_that_were_removed(claude_dir, home, monkeypatch, claude_cli):
    _which(monkeypatch)
    assert _install("claude-code", claude_dir)[0] == 0
    (claude_dir / "settings.json").write_text('{"model": "opus"}\n', encoding="utf-8")

    code, text = _doctor(home)

    assert "! Claude Code: в настройках больше нет хуков WeftCtx." in text
    assert "повтори weftctx install claude-code" in text
    assert "хуки и сервер памяти установлены" not in text


def test_the_command_line_wires_install_and_uninstall(home, claude_dir, monkeypatch,
                                                      claude_cli, capsys):
    _which(monkeypatch)
    parser = cli._parser(str(home))
    assert parser.parse_args(["install", "codex", "--dry-run"]).func is cli._install
    assert parser.parse_args(["uninstall", "claude-code", "--yes"]).func is cli._uninstall

    assert cli.main(["install", "claude-code", "--config-dir", str(claude_dir),
                     "--dry-run"]) == 0
    assert "Что изменится" in capsys.readouterr().out
    assert not (claude_dir / "settings.json").exists()

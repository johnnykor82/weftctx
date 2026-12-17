"""Универсальная память, шаг 1: команда weftctx, папка данных, новые группы настроек.
"""
import logging
import os
import pathlib
import subprocess
import sys

import pytest

from weftctx_plugin import config as C

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(tmp_path, monkeypatch, text):
    monkeypatch.setattr(C, "PLUGIN_DIR", str(tmp_path))
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    return C.PluginConfig()


def _run_cli(args, home, **env_extra):
    env = {k: v for k, v in os.environ.items() if k != "WEFTCTX_HOME"}
    env.update(HOME=str(home), **env_extra)
    return subprocess.run([sys.executable, "-m", "weftctx.cli", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)


# ------------------------------------------------------------------ settings


def test_new_groups_have_defaults(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, "")
    assert cfg.get("capture_max_tool_output_chars") == 20000
    assert cfg.get("capture_subagents") == "summary"
    assert cfg.get("capture_transcript_text") is True
    assert cfg.get("brief_max_chars") == 6000
    assert cfg.get("brief_recent_sessions") == 3
    assert cfg.get("embedding_enabled") is True


def test_grouped_yaml_sets_new_keys_without_warnings(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    cfg = _load(tmp_path, monkeypatch, (
        "agents:\n"
        "  hermes:\n    read: isolated\n"
        "  codex:\n    read: isolated\n    session_brief: off\n"
        "capture:\n  max_tool_output_chars: 5000\n  subagents: full\n  transcript_text: off\n"
        "brief:\n  max_chars: 3000\n  recent_sessions: 1\n"
        "retrieval:\n  embedding:\n    enabled: false\n"
    ))
    assert cfg.get("agent_hermes_read") == "isolated"
    assert cfg.get("agent_codex_read") == "isolated"
    assert cfg.get("agent_codex_session_brief") is False
    assert cfg.get("capture_max_tool_output_chars") == 5000
    assert cfg.get("capture_subagents") == "full"
    assert cfg.get("capture_transcript_text") is False
    assert cfg.get("brief_max_chars") == 3000
    assert cfg.get("brief_recent_sessions") == 1
    assert cfg.get("embedding_enabled") is False
    assert not caplog.records


def test_invalid_choices_fall_back_to_defaults(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, (
        "agents:\n  codex:\n    read: everyone\n"
        "capture:\n  subagents: some\n"
    ))
    assert cfg.get("agent_codex_read") == "shared"
    assert cfg.get("capture_subagents") == "summary"


def test_agent_settings_for_known_unknown_and_missing_config(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, "agents:\n  codex:\n    read: isolated\n")
    assert C.agent_settings(cfg, "codex") == {"read": "isolated", "session_brief": True}
    assert C.agent_settings(cfg, "claude_code") == {"read": "shared", "session_brief": True}
    # Hermes builds its own context, the hook brief does not apply to it.
    assert C.agent_settings(cfg, "hermes") == {"read": "shared", "session_brief": False}
    # An agent the config does not know yet reads the shared base and gets the brief.
    assert C.agent_settings(cfg, "gemini") == {"read": "shared", "session_brief": True}
    assert C.agent_settings(None, "codex") == {"read": "shared", "session_brief": True}


def test_agent_key_can_be_set_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("WEFTCTX_AGENT_CLAUDE_CODE_READ", "isolated")
    cfg = _load(tmp_path, monkeypatch, "")
    assert C.agent_settings(cfg, "claude_code")["read"] == "isolated"


# ------------------------------------------------------------------ command


def test_cli_help_shows_default_data_folder_and_creates_nothing(tmp_path):
    result = _run_cli(["--help"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "usage: weftctx" in result.stdout
    assert str(tmp_path / ".weftctx") in result.stdout
    assert not (tmp_path / ".weftctx").exists()


def test_cli_without_arguments_prints_help(tmp_path):
    result = _run_cli([], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "usage: weftctx" in result.stdout


def test_cli_respects_weftctx_home(tmp_path):
    custom = tmp_path / "custom-home"
    result = _run_cli(["--help"], tmp_path, WEFTCTX_HOME=str(custom))
    assert result.returncode == 0, result.stderr
    assert str(custom) in result.stdout


def test_cli_version(tmp_path):
    result = _run_cli(["--version"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("weftctx ")


def test_cli_sets_default_home_for_later_imports(tmp_path, monkeypatch):
    from weftctx import cli

    monkeypatch.delenv("WEFTCTX_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli.main([]) == 0
    assert os.environ["WEFTCTX_HOME"] == str(tmp_path / ".weftctx")


# ------------------------------------------------------------------ packaging


def test_pyproject_declares_package_and_command():
    tomllib = pytest.importorskip("tomllib")  # Python 3.10 has none: the check is skipped
    with open(ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)
    assert data["project"]["scripts"]["weftctx"] == "weftctx.cli:main"
    setuptools_cfg = data["tool"]["setuptools"]
    assert "py-modules" not in setuptools_cfg
    assert setuptools_cfg["packages"]["find"]["include"] == ["weftctx", "weftctx.*"]
    assert (ROOT / "weftctx" / "__init__.py").exists()

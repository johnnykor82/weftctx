"""Data home resolution matrix (SPEC-WEFTCTX-12 REQ-12-01/02/03)."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from weftctx_plugin import config as C

_REPO_WEFTCTX = str(Path(__file__).resolve().parents[2] / "weftctx")


# ---------------------------------------------------------------- matrix (unit)

def test_env_var_wins(tmp_path):
    # WEFTCTX_HOME wins even when legacy data and the default home both exist.
    (tmp_path / "config.yaml").write_text("x: 1", encoding="utf-8")
    default = tmp_path / "home" / ".weftctx"
    default.mkdir(parents=True)
    env_home = str(tmp_path / "env-home")
    assert C.resolve_data_home(str(tmp_path), str(default), {"WEFTCTX_HOME": env_home}) == env_home


def test_empty_env_var_falls_through(tmp_path):
    assert C.resolve_data_home(str(tmp_path), str(tmp_path / "no-home"), {"WEFTCTX_HOME": ""}) \
        == str(tmp_path / "no-home")


@pytest.mark.parametrize("marker", ["config.yaml", "db", "trace.jsonl"])
def test_legacy_plugin_without_default_home(tmp_path, marker):
    # REQ-12-03: legacy install keeps its plugin-directory path while ~/.weftctx is absent.
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    if marker == "db":
        (plugin / marker).mkdir()
    else:
        (plugin / marker).write_text("", encoding="utf-8")
    assert C.resolve_data_home(str(plugin), str(tmp_path / "no-home"), {}) == str(plugin)


def test_fresh_install_uses_default_home(tmp_path):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    default = tmp_path / "home" / ".weftctx"
    assert C.resolve_data_home(str(plugin), str(default), {}) == str(default)


def test_legacy_plugin_with_default_home_present_keeps_plugin_dir(tmp_path):
    # REQ-12-01 p.2 (rev2 fix): legacy data in the plugin dir wins even when
    # ~/.weftctx already exists (it is often created by CLI/hook paths).
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "config.yaml").write_text("x: 1", encoding="utf-8")
    default = tmp_path / "home" / ".weftctx"
    default.mkdir(parents=True)
    assert C.resolve_data_home(str(plugin), str(default), {}) == str(plugin)


def test_default_home_is_outside_the_plugin_tree(tmp_path, monkeypatch):
    # Fresh install: plugin dir derived from the module __file__; the resolved
    # home must be ~/.weftctx, never inside the plugin directory.
    plugin = tmp_path / "plugin"
    (plugin / "weftctx").mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(C, "__file__", str(plugin / "weftctx" / "config.py"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("WEFTCTX_HOME", raising=False)
    resolved = C.resolve_data_home()
    assert resolved == str(home / ".weftctx")
    assert not resolved.startswith(str(plugin))


# ------------------------------------------------- default scenario (subprocess)

_SCRIPT = textwrap.dedent("""
    import os, sys
    plugin = sys.argv[1]
    sys.path.insert(0, plugin)
    from weftctx import config, core, observability, store
    expected = os.path.join(os.path.expanduser("~"), ".weftctx")
    assert config.PLUGIN_DIR == expected, config.PLUGIN_DIR
    assert core.DEFAULT_DB_PATH == os.path.join(expected, "db", "plugin.db")
    assert observability.TRACE_LOG_PATH == os.path.join(expected, "trace.jsonl")
    # the config.yaml of the data home is the one PluginConfig reads
    os.makedirs(expected, exist_ok=True)
    with open(os.path.join(expected, "config.yaml"), "w", encoding="utf-8") as f:
        f.write("trace_log_max_mb: 7\\n")
    assert config.PluginConfig().get("trace_log_max_mb") == 7
    # a trace write and a db create land in the data home, not the plugin dir
    observability.Observability().log_record("t", {"x": 1})
    os.makedirs(os.path.dirname(core.DEFAULT_DB_PATH), exist_ok=True)
    store.ContextStore(core.DEFAULT_DB_PATH, embedding_dim=8)
""")


def test_default_scenario_writes_outside_the_plugin_tree(tmp_path):
    # REQ-12-02: fresh install (no WEFTCTX_HOME, no legacy data) creates nothing
    # in the plugin directory; config/trace/db go to ~/.weftctx.
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    os.symlink(_REPO_WEFTCTX, str(plugin / "weftctx"))
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home))
    env.pop("WEFTCTX_HOME", None)
    result = subprocess.run([sys.executable, "-c", _SCRIPT, str(plugin)],
                            env=env, cwd=str(tmp_path), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert sorted(os.listdir(plugin)) == ["weftctx"]  # only the symlink, nothing created
    assert (home / ".weftctx" / "trace.jsonl").exists()
    assert (home / ".weftctx" / "db" / "plugin.db").exists()
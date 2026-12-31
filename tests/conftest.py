"""Pytest bootstrap.

The plugin directory name (``weftctx`` in installs, or a release checkout
directory such as ``release-0.8.0``) is not always a valid Python package
name, while internal modules use relative imports (`from . import store`).
We register the plugin directory under the alias `weftctx_plugin` in
sys.modules so tests can do `from weftctx_plugin import classifier`. Hermes
itself loads the plugin through its own discovery — this shim is test-only.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import tempfile
import types
from typing import Any, Dict, Optional

_PLUGIN_DIR = pathlib.Path(__file__).resolve().parent.parent
# Pre-0.6 tests describe the legacy assembly; sawtooth tests set the mode explicitly
# (explicit config beats the environment).
os.environ.setdefault("WEFTCTX_ASSEMBLY_MODE", "legacy")
# SPEC-WEFTCTX-12: the data home defaults to ~/.weftctx (outside the plugin
# tree). Keep the whole test session off the developer's live home: point
# WEFTCTX_HOME at a private temp dir before any weftctx module is imported.
os.environ["WEFTCTX_HOME"] = tempfile.mkdtemp(prefix="weftctx-pytest-home-")
_PKG_NAME = "weftctx_plugin"


def _ensure_hermes_test_stubs() -> None:
    """Let standalone package tests import modules that normally run in Hermes."""
    try:
        import agent.context_engine  # noqa: F401
    except ModuleNotFoundError:
        agent_pkg = sys.modules.get("agent") or types.ModuleType("agent")
        ctx_mod = types.ModuleType("agent.context_engine")

        class ContextEngine:
            last_prompt_tokens: int = 0
            last_completion_tokens: int = 0
            last_total_tokens: int = 0
            threshold_tokens: int = 0
            context_length: int = 0
            compression_count: int = 0
            threshold_percent: float = 0.75
            protect_first_n: int = 3
            protect_last_n: int = 6

            def __init__(self) -> None:
                self.agent = None

            def on_session_reset(self) -> None:
                pass

            def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0):
                return None

            def on_turn_complete(self, messages, usage=None, **kwargs) -> None:
                return None

            def get_status(self) -> Dict[str, Any]:
                return {}

        ctx_mod.ContextEngine = ContextEngine
        agent_pkg.context_engine = ctx_mod
        sys.modules.setdefault("agent", agent_pkg)
        sys.modules["agent.context_engine"] = ctx_mod

    try:
        import hermes_logging  # noqa: F401
    except ModuleNotFoundError:
        hl_mod = types.ModuleType("hermes_logging")

        class _SessionContext:
            session_id: Optional[str] = None

        hl_mod._session_context = _SessionContext()
        sys.modules["hermes_logging"] = hl_mod


_ensure_hermes_test_stubs()

# Also keep raw plugin dir on sys.path for any legacy `import classifier`
# style imports, but the canonical way is `from weftctx_plugin import X`.
plugin_path = str(_PLUGIN_DIR)
if plugin_path not in sys.path:
    sys.path.insert(0, plugin_path)
# 0.6: core modules moved to weftctx/; keep `import parser`-style legacy imports working.
_core_path = os.path.join(plugin_path, "weftctx")
if _core_path not in sys.path:
    sys.path.insert(0, _core_path)

if _PKG_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        _PKG_NAME,
        _PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PKG_NAME] = module
    spec.loader.exec_module(module)


import pytest
import requests
import tiktoken

# Token counts in tests depend on the real tokenizer. Its data file is
# downloaded on first use, so fetch it once here, before HTTP is blocked;
# otherwise a fresh machine (CI) silently falls back to chars/4.
tiktoken.get_encoding("cl100k_base")


@pytest.fixture(autouse=True)
def _offline_http_only(monkeypatch):
    """Tests may mock HTTP responses, but must never reach real endpoints."""
    def blocked_request(*args, **kwargs):
        raise RuntimeError("External HTTP is disabled in the offline test suite")
    monkeypatch.setattr(requests.sessions.Session, "request", blocked_request)

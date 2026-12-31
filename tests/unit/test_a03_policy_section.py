"""A-03: host-neutral search policy + Hermes system-prompt section.

Covers REQ-081-02/-03 and CON-081-01: policy text budget and host-neutrality,
``register(ctx)`` with and without ``register_system_prompt_section`` (the
context-engine loader passes an ``_EngineCollector`` that lacks the method),
and the callable section body with its ``context.engine`` config gate
(SPEC-WEFTCTX-02 §5 decision 1: fail open when the config is unreadable).
"""
from __future__ import annotations

import re

import pytest

from weftctx_plugin import engine as engine_module
from weftctx_plugin.engine import (
    CustomRouterContextEngine,
    register,
    search_policy_section_content,
)
from weftctx_plugin.weftctx import strings
from weftctx_plugin.weftctx.policy import SEARCH_POLICY_MAX_CHARS

SEARCH_POLICY_TEXT = strings.t("policy.search_text", "en")

SECTION_ID = "weftctx.search-policy"


class _EngineOnlyCtx:
    """Like Hermes' ``_EngineCollector``: context-engine registration only."""

    def __init__(self):
        self.engines = []

    def register_context_engine(self, engine):
        self.engines.append(engine)


class _SectionCtx:
    """Like Hermes' ``PluginContext``: engine registration + prompt sections."""

    def __init__(self):
        self.engines = []
        self.sections = []

    def register_context_engine(self, engine):
        self.engines.append(engine)

    def register_system_prompt_section(self, id, content, *, position="after_memory", max_chars=4000):
        self.sections.append({"id": id, "content": content, "position": position, "max_chars": max_chars})


@pytest.fixture()
def isolated_engine_cls(tmp_path, monkeypatch):
    """``register()`` builds the engine with the default DB path (plugin dir);
    point it at a temporary DB so tests never touch real data."""
    real_cls = engine_module.CustomRouterContextEngine

    def _factory(config=None):
        return real_cls(db_path=str(tmp_path / "plugin.db"), config=config)

    monkeypatch.setattr(engine_module, "CustomRouterContextEngine", _factory)
    return real_cls


def test_policy_text_within_budget_and_host_neutral():
    assert SEARCH_POLICY_MAX_CHARS == 2400
    assert 0 < len(SEARCH_POLICY_TEXT) <= SEARCH_POLICY_MAX_CHARS
    lowered = SEARCH_POLICY_TEXT.lower()
    assert "memory_recall" not in lowered
    assert "mnemosyne" not in lowered


def test_register_passes_engine_and_policy_section(isolated_engine_cls):
    ctx = _SectionCtx()
    register(ctx)
    assert len(ctx.engines) == 1
    assert isinstance(ctx.engines[0], isolated_engine_cls)
    assert len(ctx.sections) == 1
    section = ctx.sections[0]
    assert section["id"] == SECTION_ID
    # Hermes validates section ids against ^[a-z0-9][a-z0-9._-]{0,127}$
    assert re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", section["id"])
    assert section["position"] == "after_memory"
    assert section["max_chars"] == 2400
    assert callable(section["content"])


def test_register_tolerates_ctx_without_section_support(isolated_engine_cls):
    ctx = _EngineOnlyCtx()  # _EngineCollector shape: no register_system_prompt_section
    register(ctx)  # must not raise
    assert len(ctx.engines) == 1
    assert isinstance(ctx.engines[0], isolated_engine_cls)


def test_register_survives_section_registration_failure(isolated_engine_cls):
    ctx = _SectionCtx()

    def _boom(*args, **kwargs):
        raise ValueError("system prompt section is already registered")

    ctx.register_system_prompt_section = _boom
    register(ctx)  # a section failure must not break engine loading
    assert len(ctx.engines) == 1
    assert isinstance(ctx.engines[0], isolated_engine_cls)


def test_section_body_follows_configured_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"

    # No config at all -> unreadable -> fail open, show the policy.
    assert search_policy_section_content({}) == SEARCH_POLICY_TEXT

    config.write_text("context:\n  engine: weftctx\n", encoding="utf-8")
    assert search_policy_section_content({}) == SEARCH_POLICY_TEXT

    config.write_text("context:\n  engine: hermes-mneme\n", encoding="utf-8")
    # Pre-rename install name: same plugin, same database -> still shown.
    assert search_policy_section_content({}) == SEARCH_POLICY_TEXT

    config.write_text("context:\n  engine: some-other-engine\n", encoding="utf-8")
    assert search_policy_section_content({}) == ""

    config.write_text("context: 5\n", encoding="utf-8")  # wrong shape -> ambiguous
    assert search_policy_section_content({}) == SEARCH_POLICY_TEXT

    config.write_text("context:\n  engine: [unclosed\n", encoding="utf-8")  # invalid YAML
    assert search_policy_section_content({}) == SEARCH_POLICY_TEXT

    config.write_text("budget:\n  max_tokens: 100\n", encoding="utf-8")  # no context key
    assert search_policy_section_content({}) == SEARCH_POLICY_TEXT
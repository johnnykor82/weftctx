"""A-04: the search policy on every surface an agent reads (REQ-081-04..-07).

The Hermes tool description and the MCP texts carry the scope split plus the
mandatory wide search; the SessionStart brief carries the policy note within
the hook limit; the sawtooth/legacy hints repeat the obligation. CON-081-01:
every surface stays host-neutral — no ``memory_recall``/mnemosyne by name.
"""
from __future__ import annotations

import pytest

from weftctx import brief, mcp_server
from weftctx.config import PluginConfig
from weftctx.core import MEMORY_ACCESS_HINT, MEMORY_ACCESS_HINT_SHORT
from weftctx.sawtooth import SAWTOOTH_HINT
from weftctx.tools import ContextTools

WIDE = "segment='all', session='all', agent='all'"
BANNED = ("memory_recall", "mnemosyne")


def _config(**overrides):
    values = {"adapter_capabilities": ["memory"], "llm_enrichment_enabled": False,
              "reranker_enabled": False, "pass_through_overhead_initial": 0,
              "embedding_dim": 2, **overrides}
    return PluginConfig(values)


def _search_description() -> str:
    for schema in ContextTools(None, None, None, None).get_tool_schemas():
        if schema["name"] == "context_search":
            return schema["description"]
    raise AssertionError("the context_search schema is missing")


# --------------------------------------------------------------- tools.py


def test_context_search_description_splits_the_search_scopes():
    description = _search_description()

    assert "WHICH SCOPE TO USE" in description
    assert WIDE in description
    assert "MANDATORY before saying" in description
    # The guidance that was there before stays.
    assert "top-k result that omits a fact does not show" in description
    for word in BANNED:
        assert word not in description.lower()


# --------------------------------------------------------------- mcp_server


def test_mcp_search_description_splits_the_search_scopes():
    text = mcp_server.SEARCH_DESCRIPTION

    assert "WHICH SCOPE TO USE" in text
    assert WIDE in text
    assert "MANDATORY before saying" in text
    # The MCP default stays, the narrow Hermes defaults are called out.
    assert "by default the whole memory you may read" in text
    assert "narrow defaults" in text
    for word in BANNED:
        assert word not in text.lower()


def test_mcp_instructions_carry_the_wide_search_rule():
    for text in (mcp_server.INSTRUCTIONS, mcp_server.OFFLINE_INSTRUCTIONS):
        assert WIDE in text
        assert "not found" in text
    assert "k=10" in mcp_server.INSTRUCTIONS
    assert "fetch_event(event_id, full=true)" in mcp_server.INSTRUCTIONS
    for word in BANNED:
        assert word not in mcp_server.INSTRUCTIONS.lower()
        assert word not in mcp_server.OFFLINE_INSTRUCTIONS.lower()


def test_mcp_instructions_first_line_stays_self_contained():
    first = mcp_server.INSTRUCTIONS.splitlines()[0]

    assert len(first) <= 512
    assert "context_search" in first and "memory_brief" in first


# --------------------------------------------------------------- brief


def test_startup_brief_carries_the_policy_note(tmp_path):
    home = str(tmp_path / "empty")

    text = brief.build(home, "claude_code", "sess-a04", "startup", "/work/proj", _config())

    assert 'do NOT say "not found"' in text
    assert "context_search(query, segment='all', session='all', agent='all')" in text
    assert brief.SEARCH_POLICY_NOTE in text  # verbatim, never clipped
    assert len(text) <= 4000  # the SessionStart additionalContextLimit (install.py)
    for word in BANNED:
        assert word not in text.lower()


def test_resume_and_compact_briefs_carry_the_policy_note(tmp_path):
    home = str(tmp_path / "empty")

    resume = brief.build(home, "claude_code", "sess-a04", "resume", "/work/proj", _config())
    compact = brief.build(home, "claude_code", "sess-a04", "compact", "/work/proj", _config())

    assert brief.SEARCH_POLICY_NOTE in resume
    assert brief.SEARCH_POLICY_NOTE in compact


def test_the_policy_note_is_never_clipped(tmp_path):
    home = str(tmp_path / "empty")
    config = _config(brief_max_chars=800)

    text = brief.build(home, "claude_code", "sess-a04", "startup", "/work/proj", config)

    assert brief.SEARCH_POLICY_NOTE in text
    assert len(text) <= 800


def test_briefs_off_stay_off(tmp_path):
    home = str(tmp_path / "empty")

    assert brief.build(home, "claude_code", "sess-a04", "startup", "/work/proj",
                       _config(agent_claude_code_session_brief=False)) is None


# --------------------------------------------------------------- hints


@pytest.mark.parametrize("hint", [MEMORY_ACCESS_HINT_SHORT, MEMORY_ACCESS_HINT, SAWTOOTH_HINT])
def test_hints_carry_the_wide_search_rule(hint):
    assert WIDE in hint
    assert "not found" in hint and "don't know" in hint
    for word in BANNED:
        assert word not in hint.lower()
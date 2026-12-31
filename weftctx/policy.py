"""Host-neutral WeftCtx long-term-memory search policy (REQ-081-02).

Single source of truth for the search rules shown to agents. Host adapters
render this text: Hermes registers it as a system-prompt section
(``adapters/hermes/engine.py``), MCP hosts embed it in tool descriptions and
initialize instructions. The text must stay host-neutral (CON-081-01): it
never names host-internal memory tools (``memory_recall``/mnemosyne) and
carries no time- or counter-dependent dynamics — rendered bytes are frozen
into the session prompt cache, so anything dynamic would break the cache.

The text itself lives in ``strings.MESSAGES`` (SPEC-WEFTCTX-11 §5.5): the
language comes from ``prompt_language`` and is resolved where the section is
rendered — still static per session, which is what the prompt cache needs.
"""
from typing import Any

from . import strings

# Budget for the rendered section. Hermes allows up to 4000 chars per section;
# WeftCtx keeps a tighter 2400-char budget so the policy never crowds out
# other prompt context.
SEARCH_POLICY_MAX_CHARS = 2400


def search_policy_text(config: Any = None) -> str:
    """The policy section in the configured prompt language (default ``en``)."""
    return strings.t("policy.search_text", strings.prompt_lang(config))
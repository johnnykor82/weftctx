"""Hermes adapter: exposes WeftCore as a Hermes ``ContextEngine``.

Everything Hermes-specific lives here: the ContextEngine base class, how the
current session id is discovered (hermes_logging thread-local, agent object),
which native hooks the running Hermes supports, and the legacy
``compress``/``should_compress`` path for Hermes builds without native hooks.
"""
import os
from typing import Any, Dict, List, Optional

from agent.context_engine import ContextEngine

from ...weftctx.core import WeftCore
from ...weftctx import policy
from ...weftctx.policy import SEARCH_POLICY_MAX_CHARS

# Hermes knows a user context engine by its plugin directory name (context.engine
# in ~/.hermes/config.yaml). Report whichever directory this copy was installed in.
ENGINE_NAME = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) or "weftctx"

# Names this plugin is installed under: "weftctx" since the 0.8.1 rename, the
# former name for pre-rename installs (same plugin, same database). The
# search-policy section is shown only while one of these is the configured
# context engine; any other engine means WeftCtx is not the active memory.
_OWN_ENGINE_NAMES = frozenset({"weftctx", "hermes-mneme"})


class CustomRouterContextEngine(WeftCore, ContextEngine):
    """WeftCtx engine as seen by Hermes (class name kept for compatibility)."""

    @property
    def name(self) -> str:
        return ENGINE_NAME

    # --- host hooks ----------------------------------------------------------

    def _host_session_id(self) -> Optional[str]:
        # Set by Hermes at the top of every turn; authoritative when present.
        try:
            from hermes_logging import _session_context
            return getattr(_session_context, "session_id", None)
        except Exception:
            return None

    def _host_agent_session_id(self) -> Optional[str]:
        agent = getattr(self, "agent", None)
        return getattr(agent, "session_id", None) if agent else None

    def _host_llm_call(self):
        """Hermes auxiliary_client (provider/model from auxiliary.enrichment.* in Hermes config)."""
        try:
            from agent.auxiliary_client import call_llm
        except Exception:
            return None
        return lambda **kwargs: call_llm(task="enrichment", **kwargs)

    def _identity_key_scheme(self) -> int:
        """Trusted Hermes-native adapter: identity-key format HERMES_NATIVE_MODEL
        (SPEC-WEFTCTX-09 REQ-09-02; model-visible allowlist digest v3). Applies on
        the native request path; generic hosts stay on LEGACY. This override is the
        trusted-adapter binding that scopes the native projection to the Hermes
        native runtime."""
        from ...weftctx.sawtooth import IdentityFormat
        return IdentityFormat.HERMES_NATIVE_MODEL

    def _native_request_hook_name(self) -> Optional[str]:
        """Return the native request hook supported by this Hermes host."""
        if callable(getattr(ContextEngine, "select_context", None)):
            return "select_context"
        if callable(getattr(ContextEngine, "prepare_request_messages", None)):
            return "prepare_request_messages"
        return None

    def _native_hooks_available(self) -> bool:
        """True when the host Hermes supports native observe + request hooks."""
        return (
            callable(getattr(ContextEngine, "on_turn_complete", None))
            and self._native_request_hook_name() is not None
        )

    # --- Hermes legacy API ---------------------------------------------------

    def should_compress(self, prompt_tokens: int = None) -> bool:
        """Legacy fallback for Hermes versions without native hooks."""
        return not self._native_hooks_available()

    def compress(self, messages: List[Dict[str, Any]], current_tokens: int = None,
                 focus_topic: str = None, force: bool = False, **kwargs) -> List[Dict[str, Any]]:
        """Legacy Hermes entry point for hosts without native hooks."""
        return self._process_context_messages(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            assemble=True,
            caller="legacy_compress",
        )

    def prepare_request_messages(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        incoming_message: Optional[Dict[str, Any]] = None,
        budget_tokens: int = 0,
        **kwargs: Any,
    ) -> Optional[List[Dict[str, Any]]]:
        """Compatibility hook for the pre-merge Hermes prototype."""
        return self._prepare_native_request_context(
            request_messages,
            conversation_messages=conversation_messages,
            incoming_message=incoming_message,
            budget_tokens=budget_tokens,
            caller="prepare_request_messages",
        )


def _configured_context_engine() -> Optional[str]:
    """Return ``context.engine`` from the Hermes config, or None when it cannot
    be read with confidence (missing file, unreadable, malformed YAML, or no
    ``context.engine`` key). Hermes home = ``$HERMES_HOME`` or ``~/.hermes``.
    """
    try:
        import yaml

        hermes_home = os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes")
        with open(os.path.join(hermes_home, "config.yaml"), "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            return None
        context = data.get("context")
        if not isinstance(context, dict):
            return None
        engine = context.get("engine")
        if isinstance(engine, str) and engine.strip():
            return engine.strip()
        return None
    except Exception:
        return None


def search_policy_section_content(session_info=None) -> str:
    """Body of the ``weftctx.search-policy`` system-prompt section.

    Hermes renders it once per session and freezes it into the cached prompt
    prefix, so the result must be static per session. Returns "" when the
    Hermes config *confidently* names a different context engine (WeftCtx is
    not the active memory — the policy would mislead); the policy text is
    returned when the engine is ours or the config is unreadable/ambiguous
    (spec SPEC-WEFTCTX-02 §5 decision 1: fail open).
    """
    engine = _configured_context_engine()
    if engine is not None and engine not in _OWN_ENGINE_NAMES:
        return ""
    # The language is resolved here, once per session (SPEC-WEFTCTX-11 §5.5);
    # an unreadable config fails open to the default language, like the engine
    # gate above.
    try:
        from ...weftctx import config as config_module
        cfg = config_module.PluginConfig()
    except Exception:
        cfg = None
    return policy.search_policy_text(cfg)


def register(ctx) -> None:
    """Hermes plugin entry point — register the WeftCtx context engine."""
    import logging

    from ...weftctx import config as config_module

    log = logging.getLogger(__name__)
    engine = CustomRouterContextEngine(config=config_module.PluginConfig())
    register_engine = getattr(ctx, "register_context_engine", None)
    if callable(register_engine):
        register_engine(engine)
    else:
        log.warning("WeftCtx: host context has no register_context_engine; engine NOT registered.")
    # System-prompt section: only the general plugin manager's PluginContext
    # offers register_system_prompt_section; the context-engine loader passes
    # an _EngineCollector (NoopPluginContext subclass) which does not. Guard
    # so the engine still loads there, and never let a section failure break
    # plugin loading.
    register_section = getattr(ctx, "register_system_prompt_section", None)
    if callable(register_section):
        try:
            register_section(
                "weftctx.search-policy",
                search_policy_section_content,
                position="after_memory",
                max_chars=SEARCH_POLICY_MAX_CHARS,
            )
        except Exception:
            log.warning("WeftCtx: failed to register the search-policy system prompt section.", exc_info=True)
    log.info("WeftCtx context engine loaded (Hermes adapter).")

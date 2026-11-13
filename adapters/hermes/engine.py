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

# Hermes knows a user context engine by its plugin directory name (context.engine
# in ~/.hermes/config.yaml): "weftctx" for new installs, "hermes-mneme" for installs
# made before the rename. Report whichever directory this copy was installed in.
ENGINE_NAME = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) or "weftctx"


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


def register(ctx) -> None:
    """Hermes plugin entry point — register the WeftCtx context engine."""
    import logging

    from ...weftctx import config as config_module

    engine = CustomRouterContextEngine(config=config_module.PluginConfig())
    ctx.register_context_engine(engine)
    logging.getLogger(__name__).info("WeftCtx context engine loaded (Hermes adapter).")

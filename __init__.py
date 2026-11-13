"""WeftCtx — Hermes plugin entry (ContextEngine via ctx.register_context_engine).

Hermes detects context-engine plugin directories by the words
``register_context_engine`` / ``ContextEngine`` in this file — keep them here.

The repository root is what Hermes installs as a plugin directory, so it stays
a Hermes plugin: ``register`` delegates to the Hermes adapter. The engine core
is the host-agnostic ``weftctx`` package; other hosts use it via adapters/.

Pre-0.6 module paths (``<plugin>.store``, ``<plugin>.engine``, ...) are aliased
to their new homes so existing imports and monkeypatches keep working.
"""
import importlib
import sys

_CORE_MODULES = (
    "classifier", "composition", "compressor", "config", "config_docs", "enrichment",
    "graph", "index", "migrations", "observability", "parser", "prompt_builder",
    "router", "sawtooth", "segmenter", "store", "tools", "topic",
)


def _alias_legacy_modules() -> None:
    for name in _CORE_MODULES:
        module = importlib.import_module(f"{__name__}.weftctx.{name}")
        sys.modules[f"{__name__}.{name}"] = module
        globals()[name] = module
    engine = importlib.import_module(f"{__name__}.adapters.hermes.engine")
    sys.modules[f"{__name__}.engine"] = engine
    globals()["engine"] = engine


try:
    _alias_legacy_modules()
except ImportError:  # e.g. Hermes ContextEngine unavailable outside Hermes
    pass


def register(ctx):
    """Plugin entry point — register the WeftCtx context engine with Hermes."""
    from .adapters.hermes.engine import register as _register

    _register(ctx)

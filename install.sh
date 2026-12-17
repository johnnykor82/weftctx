#!/usr/bin/env bash
# WeftCtx installer (Hermes plugin).
# Detects the Hermes venv and installs plugin dependencies into it.

set -euo pipefail

PLUGIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERMES_VENV="${HERMES_VENV:-$HOME/.hermes/hermes-agent/venv}"

echo "WeftCtx installer"
echo "  Plugin dir: $PLUGIN_DIR"
echo "  Hermes venv: $HERMES_VENV"
echo

if [[ ! -x "$HERMES_VENV/bin/pip" ]]; then
  echo "ERROR: Hermes venv not found at $HERMES_VENV"
  echo "Set HERMES_VENV=/path/to/venv and re-run, or install Hermes first."
  exit 1
fi

echo "Installing plugin dependencies into $HERMES_VENV ..."
"$HERMES_VENV/bin/pip" install -q -r "$PLUGIN_DIR/requirements.txt"

echo "Verifying installation ..."
"$HERMES_VENV/bin/python" - <<'PY'
import importlib.util, sys
mods = ["tiktoken", "yaml", "requests", "numpy", "sqlite_vec"]
missing = [m for m in mods if not importlib.util.find_spec(m)]
if missing:
    print("MISSING:", missing); sys.exit(1)
print("OK — all deps present.")
PY

# --- Enable the plugin in Hermes (both steps are needed since 0.8.1) --------
# `context.engine: weftctx` in ~/.hermes/config.yaml selects WeftCtx as the
# context engine, but the weftctx.search-policy system-prompt section is
# registered only when the general plugin manager loads the plugin. Enable it
# here so both paths work. The name is the plugin.yaml name ("weftctx"), not
# necessarily the directory name.
PLUGIN_NAME="weftctx"
if command -v hermes >/dev/null 2>&1; then
  echo
  echo "Enabling the '$PLUGIN_NAME' plugin in Hermes ..."
  if hermes plugins enable "$PLUGIN_NAME"; then
    echo "OK — plugin '$PLUGIN_NAME' enabled."
  else
    echo "WARNING: 'hermes plugins enable $PLUGIN_NAME' failed."
    echo "  Enable it manually:    hermes plugins enable $PLUGIN_NAME"
    echo "  Or reinstall instead:  hermes plugins install johnnykor82/weftctx --enable"
  fi
else
  echo
  echo "Hermes CLI not found in PATH — enable the plugin manually:"
  echo "  hermes plugins install johnnykor82/weftctx --enable"
  echo "  (or, from an existing clone: hermes plugins enable $PLUGIN_NAME)"
fi

echo
echo "Also check ~/.hermes/config.yaml — the context engine must be set:"
echo "  context:"
echo "    engine: $PLUGIN_NAME"
echo
echo "WeftCtx installed at: $PLUGIN_DIR"
echo "Restart Hermes to activate:"
echo "  hermes gateway restart"
echo
echo "Verify:"
echo "  tail -f ~/.hermes/logs/agent.log | grep -i weftctx"
echo "  grep 'weftctx.search-policy' ~/.hermes/logs/gateway.log   # policy section in a new session"

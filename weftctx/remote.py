"""Laptop mode: where the one memory lives, and the one SSH call that reaches it.

The server keeps the only database. On a laptop the same ``weftctx`` writes its
queue locally and ``weftctx push`` copies the new lines to the server over SSH
(``weftctx receive``). This module holds only the settings of that link and the
single function that runs ``ssh``; everything here is stdlib-only, so the hook
(``weftctx.inbox``) may import it without slowing down.
"""
from __future__ import annotations

import socket
import subprocess
from typing import Any, List, Optional, Tuple

# The options keep one connection open for the whole session (ControlMaster):
# an agent's hooks call push often, and each fresh SSH handshake is slow.
DEFAULT_SSH_OPTIONS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=5",
    "-o", "ServerAliveInterval=15",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=~/.ssh/weftctx-%r@%h:%p",
    "-o", "ControlPersist=10m",
]
DEFAULT_COMMAND = "~/.local/bin/weftctx"


def setting(config: Any, key: str, default: Any = None) -> Any:
    """One registry value from a PluginConfig, a plain dict or an object."""
    if config is None:
        return default
    try:
        if hasattr(config, "get"):
            value = config.get(key, default)
        else:
            value = getattr(config, key, default)
    except Exception:
        return default
    return default if value is None else value


def text(config: Any, key: str, default: str = "") -> str:
    value = setting(config, key, default)
    return str(value).strip() if value is not None else ""


def is_laptop(config: Any) -> bool:
    """True when this machine sends its queue to another one over SSH."""
    return bool(text(config, "remote_ssh"))


def machine_name(config: Any) -> str:
    """This machine's label: remote.machine, else the short hostname."""
    name = text(config, "remote_machine")
    if name:
        return name
    return socket.gethostname().split(".")[0].lower()


def ssh_argv(config: Any, *remote_args: str) -> List[str]:
    """The command that runs ``weftctx`` on the server: ssh … <command> args."""
    options = setting(config, "remote_ssh_options", DEFAULT_SSH_OPTIONS)
    if isinstance(options, str):
        options = options.split()
    options = [str(item) for item in (options or [])]
    target = text(config, "remote_ssh")
    command = text(config, "remote_command", DEFAULT_COMMAND) or DEFAULT_COMMAND
    return ["ssh", *options, "-T", target, command, *remote_args]


def run_remote(config: Any, args: Tuple[str, ...], stdin_bytes: bytes,
               timeout: float) -> Tuple[int, bytes, str]:
    """Run ``weftctx <args>`` on the server; never raises.

    Returns ``(returncode, stdout_bytes, stderr_text)``. A missing ``ssh``, a
    timeout or any other failure to start is reported as code 255 with the
    reason in the stderr text, so the caller has a single "did not answer" path.
    """
    argv = ssh_argv(config, *args)
    try:
        finished = subprocess.run(argv, input=stdin_bytes, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 255, b"", f"ssh timeout after {timeout:g} s"
    except (OSError, subprocess.SubprocessError) as error:
        return 255, b"", f"ssh failed: {error}"
    stderr = finished.stderr.decode("utf-8", errors="replace") if finished.stderr else ""
    return finished.returncode, finished.stdout or b"", stderr


def spawn_remote(config: Any, args: Tuple[str, ...]) -> subprocess.Popen:
    """Start ``weftctx <args>`` on the server with piped stdio; stderr dropped.

    The MCP server of a laptop *is* the server's MCP server: the relay copies
    lines between the agent and this process, so the child's stdout is the
    protocol and its stderr must not reach the agent's terminal. Raises when
    ``ssh`` itself cannot be started; the relay then answers the agent alone.
    """
    argv = ssh_argv(config, *args)
    return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)

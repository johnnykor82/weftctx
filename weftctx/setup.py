"""`weftctx setup`: ask for the three services, check each one, write config.yaml.

The wizard is built for a non-programmer: it shows the current value, accepts
Enter to keep it, `-` (or `нет`) to work without the service, and explains in
one sentence what is lost without that service before asking to confirm. Every address is probed once, so "setup
finished" means the engine will reach the same URLs.

Only the service keys of `config.KEY_PATHS` are written; every other key and
group of an existing config.yaml is kept. The file holds API keys, so it is
written atomically with mode 0600, and the old file is copied next to it.
Ctrl-C or end of input at any prompt writes nothing and exits with code 130.
"""

from __future__ import annotations

import getpass
import os
import shutil
import sys
import tempfile
from datetime import datetime
from typing import Any, Callable, Dict, Optional, TextIO, Tuple

import yaml

from . import backfill, health, remote, services
from .config import DEFAULT_CONFIG, KEY_PATHS, flatten_yaml
from .services import LIMITED_HEADER, LOSSES


class _Spec:
    """One service: how to ask about it and which registry keys it owns."""

    def __init__(self, key: str, title: str, genitive: str, enabled: str,
                 endpoint: str, model: str, api_key: str):
        self.key = key
        self.title = title
        self.genitive = genitive
        self.enabled = enabled
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key


SPECS = (
    _Spec("embedding", "Эмбеддинги", "эмбеддингов", "embedding_enabled",
          "embedding_endpoint", "embedding_model", "embedding_api_key"),
    _Spec("reranker", "Реранкер", "реранкера", "reranker_enabled",
          "reranker_endpoint", "reranker_model", "reranker_api_key"),
    _Spec("enrichment", "Языковая модель", "языковой модели для целей и решений",
          "llm_enrichment_enabled", "enricher_endpoint", "enricher_model",
          "enricher_api_key"),
)

# Only these keys are written; everything else in config.yaml stays as it is.
UPDATED_KEYS = (
    "embedding_enabled", "embedding_endpoint", "embedding_model",
    "embedding_api_key", "embedding_dim",
    "reranker_enabled", "reranker_endpoint", "reranker_model", "reranker_api_key",
    "llm_enrichment_enabled", "enricher_endpoint", "enricher_model", "enricher_api_key",
)
# A laptop keeps no memory of its own: only the link to the server is written,
# and the service keys — the server's business now — are left alone (§20).
REMOTE_KEYS = ("remote_ssh", "remote_machine")


# --------------------------------------------------------------------- entry


def run_setup(home: Any, input_fn: Callable[[str], str] = input,
              secret_fn: Callable[[str], str] = getpass.getpass,
              out: TextIO = sys.stdout,
              probe_fns: Optional[Dict[str, Callable[..., services.ProbeResult]]] = None,
              remote_target: Optional[str] = None,
              machine: Optional[str] = None) -> int:
    """Ask about each service, check it, write `<home>/config.yaml`.

    ``remote_target`` (``--remote USER@HOST``) makes this computer a laptop:
    then only the link to the server is written — the services, the database
    and the quality are the server's (§20).
    """
    home = os.path.abspath(os.path.expanduser(str(home or "")))
    path = os.path.join(home, "config.yaml")
    document, _state = _load_document(path, out)

    values: Dict[str, Any] = dict(DEFAULT_CONFIG)
    if document:
        try:
            values.update(flatten_yaml(document))
        except Exception:
            pass
    previous = dict(values)

    probes = {"embedding": services.probe_embedding,
              "reranker": services.probe_reranker,
              "enrichment": services.probe_llm}
    if probe_fns:
        probes.update(probe_fns)

    try:
        _intro(home, out)
        target, name = _remote_block(values, input_fn, out, remote_target, machine)
        if target:
            return _run_laptop(path, document, values, previous, target, name, out)
        _services_intro(out)
        for spec in SPECS:
            _service_block(spec, document, values, input_fn, secret_fn, out, probes)
            if spec.key == "embedding" and values.get("embedding_enabled"):
                _warn_model_change(home, values, out)
    except (KeyboardInterrupt, EOFError):
        print("Ничего не изменено.", file=out)
        return 130

    keys: Tuple[str, ...] = UPDATED_KEYS
    back_to_server_less = bool(services.text(previous.get("remote_ssh")))
    if back_to_server_less:
        # The answer was "no": the memory is this computer's again, and the
        # address left from an earlier laptop setup must stop redirecting it.
        values["remote_ssh"] = ""
        keys = UPDATED_KEYS + ("remote_ssh",)
    _write_config(path, document, values, previous, out, keys=keys)

    missing = health.missing_services(values, memory_only=True)
    print(f"Режим: {services.mode_text(missing)}", file=out)
    for name in missing:
        print(LOSSES[name], file=out)
    print("Проверка: weftctx doctor", file=out)
    return 0


# ------------------------------------------------------------------- laptop


def _remote_block(values: Dict[str, Any], input_fn: Callable[[str], str], out: TextIO,
                  remote_target: Optional[str], machine: Optional[str]) -> Tuple[str, str]:
    """``(USER@HOST, machine name)`` of a laptop, or ``("", "")`` for a server.

    The same question is always asked first, so a second computer is set up by
    the same wizard; ``--remote`` just answers it in advance. An empty answer
    keeps the current mode.
    """
    current = services.text(values.get("remote_ssh"))
    target = services.text(remote_target)
    if not target:
        answer = _ask_text(
            input_fn, out,
            "Это второй компьютер, память которого живёт на сервере? (да/нет): "
        ).strip().lower()
        if not answer:
            answer = "да" if current else "нет"
        if answer not in ("да", "д", "yes", "y"):
            return "", ""
        target = _ask_text(
            input_fn, out,
            f"Адрес сервера для SSH (например, user@server) [{current or 'не задан'}]: "
        ).strip() or current
        if not target:
            print("Адрес не задан: остаётся обычный режим, память на этом компьютере.",
                  file=out)
            return "", ""
    name = services.text(machine) or services.text(values.get("remote_machine"))
    return target, name or _short_hostname()


def _short_hostname() -> str:
    import socket

    return socket.gethostname().split(".")[0].lower()


def _run_laptop(path: str, document: Dict[str, Any], values: Dict[str, Any],
                previous: Dict[str, Any], target: str, machine: str, out: TextIO) -> int:
    """Write the link to the server and check it; the services stay the server's."""
    values["remote_ssh"] = target
    values["remote_machine"] = machine
    _write_config(path, document, values, previous, out, keys=REMOTE_KEYS)

    print(file=out)
    print("Память живёт на сервере: этот компьютер её не хранит — он отправляет события "
          "и читает готовое.", file=out)
    print("Эмбеддинги, реранкер и языковая модель тоже работают на сервере, поэтому "
          "качество поиска и справки будет серверным; настраивать их здесь не нужно.",
          file=out)
    _report_remote(values, out)
    print(f"Режим: ноутбук — память на сервере {target}", file=out)
    print("Проверка: weftctx doctor", file=out)
    return 0


def _report_remote(values: Dict[str, Any], out: TextIO) -> None:
    """One SSH round: does the server answer, and is it the same version?"""
    from .cli import _version  # lazy: only this check needs the metadata lookup

    config = {
        "remote_ssh": services.text(values.get("remote_ssh")),
        "remote_command": services.text(values.get("remote_command")) or remote.DEFAULT_COMMAND,
        "remote_ssh_options": values.get("remote_ssh_options") or remote.DEFAULT_SSH_OPTIONS,
    }
    code, raw, stderr = remote.run_remote(config, ("--version",), b"", 10.0)
    if code != 0:
        reason = next((line.strip() for line in stderr.splitlines() if line.strip()),
                      f"код {code}")
        print(f"! Сервер не отвечает по SSH: {reason}.", file=out)
        print("  Проверь вход по ключу (без пароля) и Tailscale на обеих машинах; "
              "адрес — в config.yaml, ключ remote.ssh.", file=out)
        return
    words = raw.decode("utf-8", errors="replace").strip().split()
    version = words[-1] if words else ""
    local = _version()
    if not version:
        print("! Сервер ответил, но версию weftctx не назвал: проверь remote.command — "
              "там должен быть путь к weftctx на сервере.", file=out)
    elif version != local:
        print(f"! Версии разные: на сервере weftctx {version}, здесь {local}. Поставь "
              f"на оба компьютера одну и ту же версию.", file=out)
    else:
        print(f"✓ Сервер отвечает: weftctx {local}.", file=out)


def _intro(home: str, out: TextIO) -> None:
    print(f"Папка данных: {home}", file=out)
    print("Поменять её можно переменной WEFTCTX_HOME.", file=out)
    print(file=out)


def _services_intro(out: TextIO) -> None:
    print(LIMITED_HEADER, file=out)
    print(file=out)
    print("Для полного качества нужны все три сервиса: эмбеддинги, реранкер и "
          "языковая модель для внутренних нужд.", file=out)
    print("Подойдёт любой сервис в формате OpenAI — локальный или платный.", file=out)
    print(file=out)


# ------------------------------------------------------------------ service


def _service_block(spec: _Spec, document: Dict[str, Any], values: Dict[str, Any],
                   input_fn: Callable[[str], str], secret_fn: Callable[[str], str],
                   out: TextIO,
                   probes: Dict[str, Callable[..., services.ProbeResult]]) -> None:
    """One service: address, model, key, one probe; `-` means "work without it"."""
    suggested = services.text(values.get(spec.endpoint))
    builtin = not _file_has(document, spec.endpoint)
    while True:
        answer = _ask_text(input_fn, out, _address_prompt(spec, suggested, builtin)).strip()
        address = suggested if not answer else answer
        if answer.lower() in ("-", "нет", "no"):
            address = ""
        if not address:
            if _confirm_without(spec, out, input_fn):
                values[spec.enabled] = False
                return
            builtin = not _file_has(document, spec.endpoint)
            continue

        model_default = services.text(values.get(spec.model))
        answer = _ask_text(input_fn, out, f"Модель [{model_default or 'не задана'}]: ").strip()
        model = model_default if not answer else ("" if answer == "-" else answer)

        api_default = services.text(values.get(spec.api_key))
        answer = _ask_secret(
            secret_fn, out,
            f"Ключ [{services.mask_key(api_default)}] (Enter — оставить, "
            f"- — очистить): ").strip()
        api_key = api_default if not answer else ("" if answer == "-" else answer)

        result = _call_probe(probes[spec.key], address, model, api_key)
        if result.ok:
            print(f"✓ {spec.title}: {services.ANSWERS[spec.key]} за {result.seconds:.1f} с", file=out)
            values[spec.enabled] = True
            values[spec.endpoint] = address
            values[spec.model] = model
            values[spec.api_key] = api_key
            if spec.key == "embedding" and result.dim:
                print(f"✓ Эмбеддинги: размер вектора {result.dim}", file=out)
                values["embedding_dim"] = result.dim
            return

        print(f"✗ {result.detail}", file=out)
        while True:
            choice = _ask_text(input_fn, out,
                               "[1] ввести заново, [2] сохранить как есть, "
                               "[3] без этого сервиса: ").strip()
            if choice == "2":
                values[spec.enabled] = True
                values[spec.endpoint] = address
                values[spec.model] = model
                values[spec.api_key] = api_key
                return
            if choice == "3":
                if _confirm_without(spec, out, input_fn):
                    values[spec.enabled] = False
                    return
                break
            if choice in ("", "1"):
                break
            print("Ответь цифрой: 1, 2 или 3.", file=out)
        suggested = address
        builtin = False


def _confirm_without(spec: _Spec, out: TextIO, input_fn: Callable[[str], str]) -> bool:
    print(LOSSES[spec.key], file=out)
    # The services are required (§12): only an explicit "да" means "without it".
    answer = _ask_text(input_fn, out, "Продолжить без него? (да/нет): ").strip().lower()
    return answer in ("да", "д", "yes", "y")


def _call_probe(probe: Callable[..., services.ProbeResult], address: str, model: str,
                api_key: str) -> services.ProbeResult:
    """A probe never raises by contract; keep the wizard alive even if one does."""
    try:
        return probe(address, model, api_key)
    except Exception:
        return services.ProbeResult(False, "не получилось проверить сервис")


def _address_prompt(spec: _Spec, suggested: str, builtin: bool) -> str:
    shown = suggested or "не задан"
    tail = ", встроенное значение" if builtin and suggested else ""
    return f"Адрес сервиса {spec.genitive} [{shown}{tail}]: "


def _ask_text(input_fn: Callable[[str], str], out: TextIO, prompt: str) -> str:
    out.write(prompt)
    out.flush()
    return str(input_fn("") or "")


def _ask_secret(secret_fn: Callable[[str], str], out: TextIO, prompt: str) -> str:
    # The prompt is printed here, so the transcript shows it; getpass itself
    # gets an empty prompt and keeps the typed key off the screen.
    out.write(prompt)
    out.flush()
    return str(secret_fn("") or "")


def _file_has(document: Dict[str, Any], registry_key: str) -> bool:
    found, _value = _get_path(document, KEY_PATHS[registry_key])
    return found


# ------------------------------------------------------------ model mismatch


def _warn_model_change(home: str, values: Dict[str, Any], out: TextIO) -> None:
    db_path = os.path.join(home, "db", "plugin.db")
    if not os.path.exists(db_path):
        return
    try:
        stats = backfill.counts(db_path, services.text(values.get("embedding_model")))
    except Exception:
        return
    others = stats.get("other_models") or {}
    if not others:
        return
    listed = ", ".join(f"{name} — {_ru(count)}" for name, count in others.items())
    print(f"! В базе уже есть векторы другой модели: {listed}.", file=out)
    print("  Поиск по смыслу увидит только события, пересчитанные заново. "
          "Запусти weftctx reindex — досчёт идёт и в фоне.", file=out)


# -------------------------------------------------------------------- write


def _load_document(path: str, out: TextIO) -> Tuple[Dict[str, Any], str]:
    if not os.path.exists(path):
        return {}, "missing"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError("config.yaml is not a mapping")
        return loaded, "ok"
    except Exception:
        print("! Существующий config.yaml не читается: его значения будут заменены, "
              "старый файл сохранится рядом.", file=out)
        return {}, "bad"


def _write_config(path: str, document: Dict[str, Any], values: Dict[str, Any],
                  previous: Dict[str, Any], out: TextIO,
                  keys: Tuple[str, ...] = UPDATED_KEYS) -> None:
    home = os.path.dirname(path) or "."
    os.makedirs(home, exist_ok=True)
    if os.path.exists(path):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = f"{path}.weftctx-backup-{stamp}"
        shutil.copy2(path, backup)
        print(f"Старый файл сохранён: {backup}.", file=out)
        print("Комментарии из него не сохраняются: в новом файле только значения.",
              file=out)

    for registry_key in keys:
        _set_path(document, KEY_PATHS[registry_key], values.get(registry_key))

    handle_fd, tmp_path = tempfile.mkstemp(dir=home, prefix=".config.", suffix=".yaml")
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            yaml.safe_dump(document, handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)  # the file holds API keys
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    print(f"Настройки записаны: {path}", file=out)
    _print_changes(out, values, previous, keys)


def _print_changes(out: TextIO, values: Dict[str, Any], previous: Dict[str, Any],
                   keys: Tuple[str, ...] = UPDATED_KEYS) -> None:
    changed = [key for key in keys if previous.get(key) != values.get(key)]
    if not changed:
        print("Значения не изменились.", file=out)
        return
    print("Что изменилось:", file=out)
    for key in changed:
        print("  • " + _describe(key, values.get(key)), file=out)


def _describe(key: str, value: Any) -> str:
    """One plain line per changed key; a key itself is never printed."""
    groups = {
        "embedding": "Эмбеддинги",
        "reranker": "Реранкер",
        "enricher": "Языковая модель",
    }
    if key == "remote_ssh":
        return (f"Память: на сервере {value}" if services.text(value)
                else "Память: на этом компьютере (адрес сервера убран)")
    if key == "remote_machine":
        return f"Имя этой машины в памяти: {value or 'не задано'}"
    if key == "embedding_enabled":
        return "Эмбеддинги: включены" if value else "Эмбеддинги: выключены"
    if key == "reranker_enabled":
        return "Реранкер: включён" if value else "Реранкер: выключен"
    if key == "llm_enrichment_enabled":
        return "Языковая модель: включена" if value else "Языковая модель: выключена"
    if key == "embedding_dim":
        return f"Эмбеддинги: размер вектора {value}"
    if key.endswith("_api_key"):
        prefix = groups[key.split("_")[0]]
        return f"{prefix}: ключ задан" if services.text(value) else f"{prefix}: ключ очищен"
    prefix = groups[key.split("_")[0]]
    if key.endswith("_endpoint"):
        return f"{prefix}: адрес {value or 'не задан'}"
    return f"{prefix}: модель {value or 'не задана'}"


# ------------------------------------------------------------------ helpers


def _get_path(document: Dict[str, Any], dotted: str) -> Tuple[bool, Any]:
    node: Any = document
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _set_path(document: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = document
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def _ru(number: Any) -> str:
    return f"{int(number):,}".replace(",", " ")

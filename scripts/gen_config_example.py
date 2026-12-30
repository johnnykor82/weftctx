#!/usr/bin/env python3
"""Генерирует config.yaml.example из config.DEFAULT_CONFIG и config_docs.

Usage:
    python scripts/gen_config_example.py          # перезаписать файл
    python scripts/gen_config_example.py --check  # exit 1, если файл устарел
"""
import json
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "weftctx"))

import config  # noqa: E402
import config_docs  # noqa: E402

OUTPUT = os.path.join(ROOT, "config.yaml.example")
WIDTH = 78

HEADER = """\
Справочник настроек WeftCtx — плагин weftctx для Hermes (файл создан автоматически).

Как пользоваться:
  1. Скопируйте этот файл в config.yaml рядом с плагином
     (~/.hermes/plugins/weftctx/config.yaml).
  2. Оставьте в config.yaml ТОЛЬКО те строки, которые хотите изменить.
     Всё, чего в config.yaml нет, берётся из встроенных значений.
  3. Значения ниже — это и есть значения по умолчанию.
  4. После правки config.yaml перезапустите Hermes.

Настройки собраны в группы (budget, retrieval, ...). Пишите название
группы, а ниже, с отступом в два пробела, её ключи — как в этом файле.
Старые плоские имена (например, drift_threshold вместо
segmentation.drift_threshold) пока работают, но с предупреждением
в журнале. Каждый ключ можно переопределить переменной окружения
WEFTCTX_<СТАРОЕ_ИМЯ_ЗАГЛАВНЫМИ>, например WEFTCTX_DRIFT_THRESHOLD=0.3
(прежний префикс HERMES_CTX_ тоже работает, WEFTCTX_ важнее).
Переменная окружения важнее config.yaml, а config.yaml важнее встроенных
значений.

Ключи с пометкой «секрет» содержат пароли доступа — не публикуйте такой
config.yaml. Неверные значения плагин игнорирует с предупреждением и
использует встроенное."""

HEADER_EN = """\
WeftCtx settings reference — the weftctx plugin for Hermes (file generated automatically).

How to use:
  1. Copy this file to config.yaml next to the plugin
     (~/.hermes/plugins/weftctx/config.yaml).
  2. Keep in config.yaml ONLY the lines you want to change.
     Everything absent from config.yaml is taken from the built-in values.
  3. The values below ARE the defaults.
  4. After editing config.yaml, restart Hermes.

Settings are grouped (budget, retrieval, ...). Write the group name and,
indented by two spaces below it, its keys — as in this file.
Old flat names (e.g. drift_threshold instead of
segmentation.drift_threshold) still work, with a warning in the log.
Every key can be overridden by an environment variable
WEFTCTX_<LEGACY_KEY_NAME_IN_CAPS>, e.g. WEFTCTX_DRIFT_THRESHOLD=0.3
(the old HERMES_CTX_ prefix also works; WEFTCTX_ wins).
The environment variable beats config.yaml, and config.yaml beats the
built-in values.

Keys marked as secret hold access passwords — do not publish such a
config.yaml. Invalid values are ignored by the plugin with a warning and
the built-in value is used."""


def scalar(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(scalar(v) for v in value) + "]"
    raise TypeError("unsupported default type: %r" % (value,))


def comment_lines(text, indent):
    pad = " " * indent
    out = []
    for line in text.splitlines():
        if not line.strip():
            out.append(pad + "#")
            continue
        for part in textwrap.wrap(line, WIDTH, break_long_words=False, break_on_hyphens=False):
            out.append(pad + "# " + part)
    return out


def key_comment(key, path):
    """RU paragraph, then EN paragraph, then the default/legacy-name lines."""
    default = scalar(config.DEFAULT_CONFIG[key])
    ru = config_docs.DESCRIPTIONS[path]
    en = config_docs.DESCRIPTIONS_EN[path]
    return "%s\n\n%s\n\nПо умолчанию: %s. Старое имя: %s.\nDefault: %s. Legacy key name: %s." % (
        ru, en, default, key, default, key)


def build_tree():
    """{group: {leaf: key | subgroup...}} ordered by KEY_PATHS.

    Internal keys (config.INTERNAL_KEYS) are excluded: they are real
    registry keys but not user-facing tuning.
    """
    tree = {}
    for key, path in config.KEY_PATHS.items():
        if key in config.INTERNAL_KEYS:
            continue
        node = tree
        parts = path.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = key
    return tree


def group_order(prefix, names):
    """Subgroups follow GROUP_TITLES order."""
    order = list(config_docs.GROUP_TITLES)
    return sorted(names, key=lambda n: order.index(prefix + n))


def render_node(node, prefix, depth, out):
    indent = depth * 2
    leaves = [(n, v) for n, v in node.items() if isinstance(v, str)]
    groups = group_order(prefix, [n for n, v in node.items() if isinstance(v, dict)])
    for name, key in leaves:
        path = prefix + name
        out.append("")
        out.extend(comment_lines(key_comment(key, path), indent))
        out.append("%s%s: %s" % (" " * indent, name, scalar(config.DEFAULT_CONFIG[key])))
    for name in groups:
        path = prefix + name
        title, intro = config_docs.GROUP_TITLES[path]
        title_en, intro_en = config_docs.GROUP_TITLES_EN[path]
        out.append("")
        bar = "=" * (WIDTH - indent) if depth == 0 else "-" * (WIDTH - indent)
        out.append(" " * indent + "# " + bar[2:])
        out.extend(comment_lines("%s (%s)\n%s" % (title, path, intro), indent))
        out.append("#")
        out.extend(comment_lines("%s (%s)\n%s" % (title_en, path, intro_en), indent))
        out.append(" " * indent + "# " + bar[2:])
        out.append("%s%s:" % (" " * indent, name))
        render_node(node[name], path + ".", depth + 1, out)


def render():
    out = comment_lines(HEADER, 0)
    out.append("#")
    out.extend(comment_lines(HEADER_EN, 0))
    render_node(build_tree(), "", 0, out)
    # top-level groups need no leading blank-line duplication
    return "\n".join(out) + "\n"


def main(argv):
    text = render()
    if "--check" in argv:
        try:
            with open(OUTPUT, encoding="utf-8") as f:
                current = f.read()
        except FileNotFoundError:
            current = None
        if current != text:
            print("config.yaml.example is stale: run python scripts/gen_config_example.py",
                  file=sys.stderr)
            return 1
        return 0
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", OUTPUT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

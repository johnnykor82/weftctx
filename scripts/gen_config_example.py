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
SECRET_KEYS = {"embedding_api_key", "reranker_api_key", "enricher_api_key"}

HEADER = """\
Справочник настроек WeftCtx — плагин hermes-mneme для Hermes (файл создан автоматически).

Как пользоваться:
  1. Скопируйте этот файл в config.yaml рядом с плагином
     (~/.hermes/plugins/hermes-mneme/config.yaml).
  2. Оставьте в config.yaml ТОЛЬКО те строки, которые хотите изменить.
     Всё, чего в config.yaml нет, берётся из встроенных значений.
  3. Значения ниже — это и есть значения по умолчанию.
  4. После правки config.yaml перезапустите Hermes.

Настройки собраны в группы (budget, retrieval, ...). Пишите название
группы, а ниже, с отступом в два пробела, её ключи — как в этом файле.
Старые плоские имена (например, drift_threshold вместо
segmentation.drift_threshold) работают до версии 0.7, но с предупреждением
в журнале. Каждый ключ можно переопределить переменной окружения
WEFTCTX_<СТАРОЕ_ИМЯ_ЗАГЛАВНЫМИ>, например WEFTCTX_DRIFT_THRESHOLD=0.3
(прежний префикс HERMES_CTX_ тоже работает, WEFTCTX_ важнее).
Переменная окружения важнее config.yaml, а config.yaml важнее встроенных
значений.

Ключи с пометкой «секрет» содержат пароли доступа — не публикуйте такой
config.yaml. Неверные значения плагин игнорирует с предупреждением и
использует встроенное."""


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


def shown_default(key):
    """Value written to the example (secrets are blanked)."""
    return "" if key in SECRET_KEYS else config.DEFAULT_CONFIG[key]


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
    text = config_docs.DESCRIPTIONS[path]
    if key in SECRET_KEYS:
        default = "встроенное значение скрыто" if key != "enricher_api_key" else "пусто"
    else:
        default = scalar(config.DEFAULT_CONFIG[key])
    return "%s\nПо умолчанию: %s. Старое имя: %s." % (text, default, key)


def build_tree():
    """{group: {leaf: key | subgroup...}} ordered by KEY_PATHS."""
    tree = {}
    for key, path in config.KEY_PATHS.items():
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
        if key in SECRET_KEYS and key != "enricher_api_key":
            out.append(" " * indent + "# (пустая строка здесь — только для примера, см. выше)")
        out.append("%s%s: %s" % (" " * indent, name, scalar(shown_default(key))))
    for name in groups:
        path = prefix + name
        title, intro = config_docs.GROUP_TITLES[path]
        out.append("")
        bar = "=" * (WIDTH - indent) if depth == 0 else "-" * (WIDTH - indent)
        out.append(" " * indent + "# " + bar[2:])
        out.extend(comment_lines("%s (%s)\n%s" % (title, path, intro), indent))
        out.append(" " * indent + "# " + bar[2:])
        out.append("%s%s:" % (" " * indent, name))
        render_node(node[name], path + ".", depth + 1, out)


def render():
    out = comment_lines(HEADER, 0)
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

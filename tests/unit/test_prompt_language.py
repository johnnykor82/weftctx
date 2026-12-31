"""prompt_language (SPEC-WEFTCTX-11 §5.5, REQ-11-20…24).

The config key (`prompts.language`, default `en`), the en/ru message table in
`weftctx.strings` and the point-of-use language selection: a config change
applies to the next rendered text, an unknown value falls back to `en` with a
warning. The `ru` side must stay byte-identical to the v0.9.0 strings (the
table was verified against the pre-change sources; here the key markers pin
both locales for every translated module).
"""
from __future__ import annotations

import logging

import pytest

from weftctx import brief, config as config_module, config_docs, inbox, mcp_server
from weftctx import policy, prompt_builder, strings
from weftctx.config import PluginConfig


# --------------------------------------------------------------- the key


def test_default_is_en():
    assert strings.DEFAULT_LANG == "en"
    assert config_module.DEFAULT_CONFIG["prompt_language"] == "en"
    assert config_module.KEY_PATHS["prompt_language"] == "prompts.language"
    assert config_module.CHOICES["prompt_language"] == ("en", "ru")
    assert strings.prompt_lang(None) == "en"
    assert strings.prompt_lang({}) == "en"


def test_the_key_is_documented_in_both_languages():
    assert config_docs.DESCRIPTIONS["prompts.language"].strip()
    assert config_docs.DESCRIPTIONS_EN["prompts.language"].strip()
    assert "prompts" in config_docs.GROUP_TITLES
    assert "prompts" in config_docs.GROUP_TITLES_EN


def test_grouped_yaml_reads_the_value():
    assert config_module.flatten_yaml({"prompts": {"language": "ru"}}) == \
        {"prompt_language": "ru"}


def test_flat_legacy_key_still_works_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        flat = config_module.flatten_yaml({"prompt_language": "ru"})
    assert flat == {"prompt_language": "ru"}
    assert "deprecated" in caplog.text


def test_unknown_yaml_value_falls_back_to_en_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"prompt_language": "fr"})
    assert cfg.get("prompt_language") == "en"
    assert "prompt_language" in caplog.text


def test_unknown_env_value_falls_back_to_en_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("WEFTCTX_PROMPT_LANGUAGE", "fr")
    with caplog.at_level(logging.WARNING):
        assert PluginConfig().get("prompt_language") == "en"


def test_env_override_is_read(monkeypatch):
    monkeypatch.setenv("WEFTCTX_PROMPT_LANGUAGE", "ru")
    assert PluginConfig().get("prompt_language") == "ru"


def test_prompt_lang_rejects_unknown_values_with_a_warning(caplog):
    # a plain-dict config bypasses PluginConfig validation; the guard holds
    with caplog.at_level(logging.WARNING):
        assert strings.prompt_lang({"prompt_language": "fr"}) == "en"
    assert "prompt_language" in caplog.text


def test_unknown_language_renders_en():
    assert strings.t("policy.search_text", "fr") == strings.t("policy.search_text", "en")


# ------------------------------------------------- both locales, per module


@pytest.mark.parametrize("key", sorted(strings.MESSAGES))
def test_every_message_has_both_languages(key):
    entry = strings.MESSAGES[key]
    assert set(entry) == {"en", "ru"}
    assert entry["en"].strip() and entry["ru"].strip()


# (message key, en marker, ru marker) — one per translated module
MODULE_MARKERS = [
    ("policy.search_text", "## WeftCtx long-term memory",
     "## Долговременная память WeftCtx"),
    ("sawtooth.hint", "Your context is assembled dynamically",
     "Твой контекст собирается"),
    ("sawtooth.memory_header", "Snapshot of memory at the time",
     "Снимок памяти на момент сборки"),
    ("sawtooth.tail_only_fallback_hint", "Memory auto-load did not fire",
     "Автоподгрузка памяти"),
    ("sawtooth.prefetch_staleness_note", "lags by 1 turn", "отстаёт на 1 ход"),
    ("sawtooth.recall_header", "Found in memory for this message",
     "Найдено в памяти по этому сообщению"),
    ("sawtooth.tail_state_header", "NOT instructions", "НЕ инструкции"),
    ("sawtooth.topic_history_header", "Earlier turns on the current topic",
     "Более ранние ходы по текущей теме"),
    ("sawtooth.execution_state_historical", "historical snapshot at rebuild",
     "исторический снимок на rebuild"),
    ("sawtooth.goal_trail_header", "(recent session goals; the last one is current)",
     "(последние цели сессии, последняя — актуальная)"),
    ("core.memory_access_hint_short", "Memory tools are available",
     "Memory tools доступны"),
    ("core.memory_access_hint", "This session is a long one", "Эта сессия — длинная"),
    ("core.checkpoint_header", "You have made {consecutive} memory calls",
     "Ты сделал {consecutive} memory-вызовов"),
    ("brief.search_policy_note", 'do NOT say "not found"', "НЕ говори «не нашёл»"),
    ("brief.header_first", "WeftCtx memory connected", "Память WeftCtx подключена"),
    ("brief.checkpoint_header", "This is memory call #{count} in a row",
     "Это {count}-й вызов памяти подряд"),
    ("mcp.instructions", "WeftCtx is long-term memory",
     "WeftCtx — долговременная память"),
    ("mcp.offline_instructions", "it lives on the server and is unavailable",
     "она живёт на сервере и сейчас недоступна"),
    ("mcp.tool_unavailable", "unavailable right now (no SSH connection)",
     "сейчас недоступна (нет связи по SSH)"),
    ("mcp.note_keyword_only", "The search used words only",
     "Поиск шёл только по словам"),
    ("prompt_builder.goal_trail_header", "(recent session goals)",
     "(последние цели сессии)"),
    ("prompt_builder.cross_session_intro", "resemble the current request",
     "похожи на текущий запрос"),
    ("inbox.offline_brief", "will reach the server later",
     "уйдут на сервер позже"),
]


@pytest.mark.parametrize("key,en_marker,ru_marker", MODULE_MARKERS)
def test_module_markers_in_both_locales(key, en_marker, ru_marker):
    assert en_marker in strings.t(key, "en")
    assert ru_marker in strings.t(key, "ru")


def test_parameterized_messages_render_in_both_languages():
    assert strings.t("sawtooth.turn_number", "en", turn=3) == "turn 3"
    assert strings.t("sawtooth.turn_number", "ru", turn=3) == "ход 3"
    assert strings.t("sawtooth.goal_updated", "en", goal="g") == \
        "Goal (updated, supersedes the previous): g"
    assert strings.t("sawtooth.goal_updated", "ru", goal="g") == \
        "Цель (обновлено, перекрывает предыдущее): g"
    note_en = strings.t("sawtooth.truncation_note", "en", keep_chars=10, total_chars=20)
    note_ru = strings.t("sawtooth.truncation_note", "ru", keep_chars=10, total_chars=20)
    assert note_en == ("[WEFTCTX: message truncated to ~10 characters of 20 "
                       "to fit the window; the full text is in memory — "
                       "fetch_event / context_search]")
    assert note_ru == ("[WEFTCTX: сообщение обрезано до ~10 символов из 20, "
                       "чтобы поместиться в окно; полный текст есть в памяти — "
                       "fetch_event / context_search]")
    assert strings.t("brief.previous_stopped", "en", stopped="s") == 'stopped at: "s"'
    assert strings.t("brief.previous_stopped", "ru", stopped="s") == "остановились на: «s»"


# ------------------------------------------------- point-of-use selection


def test_policy_text_follows_the_config():
    assert policy.search_policy_text().startswith("## WeftCtx long-term memory")
    assert policy.search_policy_text({"prompt_language": "ru"}).startswith(
        "## Долговременная память WeftCtx")


def test_brief_follows_the_config_language(tmp_path):
    home = str(tmp_path / "empty")
    en = brief.build(home, "claude_code", "s1", "startup", "/work/proj",
                     PluginConfig({"agent_claude_code_session_brief": True}))
    ru = brief.build(home, "claude_code", "s1", "startup", "/work/proj",
                     PluginConfig({"agent_claude_code_session_brief": True,
                                   "prompt_language": "ru"}))
    assert en is not None and ru is not None
    assert en.startswith("WeftCtx memory connected.")
    assert ru.startswith("Память WeftCtx подключена.")
    assert strings.t("brief.search_policy_note", "en") in en
    assert strings.t("brief.search_policy_note", "ru") in ru


def test_mcp_initialize_and_offline_answers_follow_the_language():
    assert mcp_server.MemoryServer._initialize({})["instructions"] == \
        strings.t("mcp.instructions", "en")
    assert mcp_server.MemoryServer._initialize({}, "ru")["instructions"] == \
        strings.t("mcp.instructions", "ru")
    message = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    en = mcp_server._offline_answer(message)["result"]["instructions"]
    ru = mcp_server._offline_answer(message, "ru")["result"]["instructions"]
    assert en == strings.t("mcp.offline_instructions", "en")
    assert ru == strings.t("mcp.offline_instructions", "ru")
    call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "context_search", "arguments": {}}}
    assert mcp_server._offline_answer(call)["result"]["content"][0]["text"] == \
        strings.t("mcp.tool_unavailable", "en")
    assert mcp_server._offline_answer(call, "ru")["result"]["content"][0]["text"] == \
        strings.t("mcp.tool_unavailable", "ru")


def test_truncation_notes_follow_the_language():
    text = "x" * (mcp_server.ANSWER_MAX_CHARS + 10)
    _, en_note = mcp_server._fit_answer(text)
    _, ru_note = mcp_server._fit_answer(text, lang="ru")
    assert en_note.startswith("The answer was shortened")
    assert ru_note.startswith("Ответ сокращён")


def test_core_hints_and_checkpoint_follow_the_config(tmp_path):
    from weftctx.core import WeftCore

    def engine(language):
        values = {"memory_access_hint_enabled": True}
        if language:
            values["prompt_language"] = language
        eng = WeftCore(db_path=str(tmp_path / f"{language or 'en'}.db"),
                       config=PluginConfig(values))
        return eng

    # no session bound yet -> the short hint
    assert engine(None)._build_memory_access_hint().startswith(
        "[MEMORY ACCESS]\nMemory tools are available")
    assert engine("ru")._build_memory_access_hint().startswith(
        "[MEMORY ACCESS]\nMemory tools доступны")
    assert engine(None)._format_checkpoint_block(5).startswith(
        "[CHECKPOINT] You have made 5 memory calls in a row")
    assert engine("ru")._format_checkpoint_block(5).startswith(
        "[CHECKPOINT] Ты сделал 5 memory-вызовов подряд")


def test_goal_trail_follows_the_language():
    builder = prompt_builder.PromptBuilder(total_budget=100)
    trail = [{"timestamp": "2026-12-31T00:00", "goal": "g1"}]
    en = builder._format_goal_trail(trail, "en")
    ru = builder._format_goal_trail(trail, "ru")
    assert en.startswith("[GOAL TRAIL] (recent session goals)")
    assert en.endswith("← current")
    assert ru.startswith("[GOAL TRAIL] (последние цели сессии)")
    assert ru.endswith("← текущая")


def test_offline_brief_reads_the_language_from_config_yaml(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    # the hook path stays stdlib-only: a tiny line scan, not a YAML parse
    assert inbox._offline_brief(str(home)).startswith(
        "WeftCtx memory on the server is unavailable")
    (home / "config.yaml").write_text("prompts:\n  language: ru\n", encoding="utf-8")
    assert inbox._offline_brief(str(home)).startswith("Память WeftCtx на сервере")
    (home / "config.yaml").write_text("prompt_language: fr\n", encoding="utf-8")
    assert inbox._offline_brief(str(home)).startswith(
        "WeftCtx memory on the server is unavailable")
    (home / "config.yaml").write_text("prompts: {language: ru}\n", encoding="utf-8")
    assert inbox._offline_brief(str(home)).startswith("Память WeftCtx на сервере")


def test_hook_path_warns_on_unknown_prompt_language(tmp_path, caplog):
    """The hook path falls back to `en` with a warning too, like the main
    path (strings.prompt_lang / PluginConfig) — the value is not echoed."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("prompt_language: fr\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert inbox._offline_brief(str(home)).startswith(
            "WeftCtx memory on the server is unavailable")
    assert "prompt_language" in caplog.text
    assert "fr" not in caplog.text
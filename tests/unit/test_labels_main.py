"""The main computer's name in labels and the UTC offset of the shown time.

The zone is fixed here, so the expectations never depend on the
machine that runs the tests.
"""
import re
import time

import pytest

from weftctx import brief
from weftctx.config import PluginConfig
from weftctx.store import ContextStore
from weftctx.tools import ContextTools

SEARCH_RULE = (
    "Ищи в памяти сам, не дожидаясь просьбы: прежде чем спрашивать пользователя о прошлой "
    "работе, решениях, договорённостях, предпочтениях или незнакомых названиях; при возврате "
    "к работе и перед сменой направления; после сжатия контекста — сначала memory_brief, "
    "потом context_search."
)
NOTES_RULE = (
    "Заметки в файлах (MEMORY.md и подобные) — короткие; подробная история работы, в том "
    "числе других агентов, — здесь."
)


class _Engine:
    """Only what a label needs from the engine: its config."""

    def __init__(self, agent="hermes", **config):
        self.agent = agent
        self.config = config


@pytest.fixture
def zone(monkeypatch):
    """Set TZ and rebuild the C library's zone; restore both after the test."""
    def set_zone(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()
    yield set_zone
    monkeypatch.undo()
    time.tzset()


def _store(tmp_path):
    path = tmp_path / "db"
    path.mkdir(parents=True, exist_ok=True)
    return ContextStore(str(path / "plugin.db"))


def _session(store, session_id, agent, cwd="/work/proj", machine=None):
    store.create_session(session_id, "cli", agent=agent, cwd=cwd,
                         host_meta={"machine": machine} if machine else None)
    store.add_event(session_id=session_id, segment_id=f"seg-{session_id}",
                    event_type="user_message", role="user", content="work",
                    token_estimate=5)


# ------------------------------------------------------------------- header


def test_the_brief_header_carries_the_search_rules():
    header = brief._header("claude_code", "s1", "/work/proj", "shared")
    lines = header.splitlines()

    assert lines[2].startswith("Поиск: context_search(query)")
    assert lines[3] == SEARCH_RULE
    assert lines[4] == NOTES_RULE


def test_the_rules_reach_the_startup_brief(tmp_path):
    text = brief.build(str(tmp_path), "claude_code", "s1", "startup", "/work/proj",
                       PluginConfig()) or ""

    assert SEARCH_RULE in text and NOTES_RULE in text


# -------------------------------------------------------------- time helper


def test_local_date_moscow(zone):
    zone("Europe/Moscow")
    assert brief.local_date("2026-11-19T07:21:00+00:00") == "2026-11-19 10:21 UTC+3"


def test_local_date_half_hour_zone(zone):
    zone("Asia/Kolkata")
    assert brief.local_date("2026-11-19T04:51:00+00:00") == "2026-11-19 10:21 UTC+5:30"


def test_local_date_summer_offset(zone):
    zone("America/New_York")
    assert brief.local_date("2026-07-15T14:00:00+00:00") == "2026-07-15 10:00 UTC-4"


def test_local_date_utc(zone):
    zone("UTC")
    assert brief.local_date("2026-11-19T10:21:00+00:00") == "2026-11-19 10:21 UTC"


def test_unparseable_time_is_returned_as_is():
    assert brief.local_date("not-a-time") == "not-a-time"
    assert brief.local_date("") == ""


# -------------------------------------------------------------------- labels


def test_a_server_session_is_labelled_with_the_configured_name(tmp_path, zone):
    zone("Europe/Moscow")
    store = _store(tmp_path)
    _session(store, "claude-sess", "claude_code")
    tools = ContextTools(store, None, None, None, _Engine(remote_machine="main"))

    label = tools._source_label("2026-11-19T07:21:00+00:00",
                                store.get_session_sources(["claude-sess"])["claude-sess"])

    assert label == "claude_code@main · 2026-11-19 10:21 UTC+3 · /work/proj"


def test_a_laptop_session_keeps_its_own_name(tmp_path):
    store = _store(tmp_path)
    _session(store, "codex-sess", "codex", machine="laptop")
    tools = ContextTools(store, None, None, None, _Engine(remote_machine="main"))

    label = tools._source_label("2026-11-18T10:00:00+00:00",
                                store.get_session_sources(["codex-sess"])["codex-sess"])

    assert label.split(" · ")[0] == "codex@laptop"


def test_without_a_configured_name_there_is_no_machine(tmp_path):
    store = _store(tmp_path)
    _session(store, "claude-sess", "claude_code")
    # remote_machine pinned empty: the test is about the no-name case, and the
    # built-in default is now the production name "main".
    tools = ContextTools(store, None, None, None, _Engine(remote_machine=""))

    label = tools._source_label("2026-11-18T10:00:00+00:00",
                                store.get_session_sources(["claude-sess"])["claude-sess"])

    assert label.split(" · ")[0] == "claude_code"


def test_a_hermes_record_is_labelled_too(tmp_path):
    store = _store(tmp_path)
    _session(store, "hermes-sess", None)
    tools = ContextTools(store, None, None, None, _Engine(remote_machine="main"))

    label = tools._source_label("2026-11-18T10:00:00+00:00",
                                store.get_session_sources(["hermes-sess"])["hermes-sess"])

    assert label.split(" · ")[0] == "hermes@main"


# ----------------------------------------------------------- the brief rows


def test_the_previous_rows_show_the_name_and_the_offset(tmp_path, zone):
    zone("Europe/Moscow")
    store = _store(tmp_path)
    _session(store, "codex:old", "codex")
    config = PluginConfig({"remote_machine": "main", "adapter_capabilities": ["memory"],
                           "embedding_dim": 2})

    text = brief.build(str(tmp_path), "codex", "now", "startup", "/work/proj", config) or ""
    rows = [line[2:] for line in text.splitlines() if line.startswith("- ")]

    assert len(rows) == 1
    assert rows[0].startswith("codex@main · ")
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC\+3", rows[0])


def test_the_previous_rows_stay_unlabelled_without_a_name(tmp_path):
    store = _store(tmp_path)
    _session(store, "codex:old", "codex")
    # remote_machine pinned empty: the test is about the no-name case, and the
    # built-in default is now the production name "main".
    config = PluginConfig({"adapter_capabilities": ["memory"], "embedding_dim": 2,
                           "remote_machine": ""})

    text = brief.build(str(tmp_path), "codex", "now", "startup", "/work/proj", config) or ""
    rows = [line[2:] for line in text.splitlines() if line.startswith("- ")]

    assert rows and re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", rows[0])

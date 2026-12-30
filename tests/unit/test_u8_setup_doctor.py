"""Универсальная память, шаг 8c: `weftctx setup` и `weftctx doctor`.

Мастер спрашивает адреса
трёх сервисов, проверяет каждый одним коротким запросом и пишет config.yaml.
Проверка `doctor` в том же смысле отвечает на вопрос «что работает, что нет и
что делать» и не меняет ни базу, ни очередь.

Все HTTP-запросы подменены; все данные лежат в `tmp_path`, WEFTCTX_HOME
указывает туда же.
"""
import io
import json
import os
import sqlite3
import stat
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests
import yaml

from weftctx import config as config_module
from weftctx import doctor, health, services
from weftctx import setup as setup_cmd
from weftctx.config import PluginConfig
from weftctx.enrichment import LLMEnricher
from weftctx.index import EmbeddingIndex
from weftctx.services import ProbeResult
from weftctx.store import ContextStore

EMBEDDING = "http://embed.test:8100"
RERANKER = "http://rerank.test:4000/v1/rerank"
LLM = "http://llm.test:4000/v1"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test owns its data folder; nothing outside tmp_path is touched."""
    folder = tmp_path / "home"
    monkeypatch.setenv("WEFTCTX_HOME", str(folder))
    monkeypatch.setattr(config_module, "PLUGIN_DIR", str(folder))
    return folder


# ------------------------------------------------------------------ helpers


class _Response:
    def __init__(self, payload, status=200, broken=False):
        self._payload = payload
        self.status_code = status
        self._broken = broken

    def json(self):
        if self._broken:
            raise ValueError("bad json")
        return self._payload


def _chat_payload():
    return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


def _answers(values):
    queue = list(values)

    def input_fn(prompt):
        assert queue, f"unexpected prompt: {prompt!r}"
        return queue.pop(0)

    return input_fn, queue


def _secrets(values):
    queue = list(values)

    def secret_fn(prompt):
        assert queue, f"unexpected secret prompt: {prompt!r}"
        return queue.pop(0)

    return secret_fn, queue


def _probe_ok(dim=None, seconds=0.2):
    def probe(endpoint, model, api_key, timeout=None):
        return ProbeResult(True, "", dim, seconds)
    return probe


def _probe_fail(detail="не отвечает (сервис не запущен?)"):
    def probe(endpoint, model, api_key, timeout=None):
        return ProbeResult(False, detail, None, 0.1)
    return probe


def _probes(embedding=None, reranker=None, enrichment=None):
    return {"embedding": embedding or _probe_ok(8),
            "reranker": reranker or _probe_ok(),
            "enrichment": enrichment or _probe_ok()}


def _config_text(embedding=True, reranker=True, enrichment=True, dim=8):
    return (
        "retrieval:\n"
        "  embedding:\n"
        f"    enabled: {'true' if embedding else 'false'}\n"
        f"    endpoint: {EMBEDDING}\n"
        "    model: test-model\n"
        "    api_key: embed-key-1234\n"
        f"    dim: {dim}\n"
        "  reranker:\n"
        f"    enabled: {'true' if reranker else 'false'}\n"
        f"    endpoint: {RERANKER}\n"
        "    model: rerank\n"
        "    api_key: rerank-key-5678\n"
        "enrichment:\n"
        f"  enabled: {'true' if enrichment else 'false'}\n"
        f"  endpoint: {LLM}\n"
        "  model: small-model\n"
        "  api_key: llm-key-9999\n"
    )


def _write_config(home, text):
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _read_yaml(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


def _doctor_text(home, **kwargs):
    out = io.StringIO()
    code = doctor.run_doctor(str(home), out=out, **kwargs)
    return code, out.getvalue()


def _make_db(home, sessions=(), events=()):
    db_path = home / "db" / "plugin.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ContextStore(str(db_path))
    conn = sqlite3.connect(str(db_path))
    try:
        stamp = datetime.now(timezone.utc).isoformat()
        for session_id, agent in sessions:
            conn.execute(
                "INSERT OR REPLACE INTO sessions (session_id, interface, created_at, "
                "last_active, status, agent) VALUES (?,?,?,?,?,?)",
                (session_id, "cli", stamp, stamp, "active", agent))
        for index, (session_id, content) in enumerate(events):
            conn.execute(
                "INSERT OR REPLACE INTO events (id, session_id, segment_id, timestamp, "
                "type, role, content) VALUES (?,?,?,?,?,?,?)",
                (f"ev-{index}", session_id, "seg", stamp, "user_message", "user", content))
        conn.commit()
    finally:
        conn.close()
    return db_path


# ------------------------------------------------------------------- probes


def test_embedding_probe_reports_the_vector_size(monkeypatch):
    sent = {}

    def post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, json=json, headers=headers, timeout=timeout)
        return _Response({"data": [{"index": 0, "embedding": [0.5] * 8}]})

    monkeypatch.setattr(requests, "post", post)
    result = services.probe_embedding(EMBEDDING, "test-model", "key-1234")

    assert result.ok is True
    assert result.dim == 8
    assert result.seconds >= 0
    assert sent["url"] == EMBEDDING + "/v1/embeddings"
    assert sent["json"] == {"input": ["weftctx check"], "model": "test-model"}
    assert sent["headers"]["Authorization"] == "Bearer key-1234"
    assert sent["timeout"] == services.PROBE_TIMEOUT


@pytest.mark.parametrize("error, expected", [
    (requests.ConnectionError("refused"), "не отвечает"),
    (requests.Timeout("slow"), f"не ответил за {int(services.PROBE_TIMEOUT[1])} с"),
])
def test_probe_translates_connection_problems(monkeypatch, error, expected):
    def post(url, **kwargs):
        raise error

    monkeypatch.setattr(requests, "post", post)
    result = services.probe_embedding(EMBEDDING, "m", "")

    assert result.ok is False
    assert expected in result.detail


@pytest.mark.parametrize("status, expected", [
    (401, "отказ в доступе"),
    (403, "отказ в доступе"),
    (404, "нет такого адреса или модели"),
])
def test_probe_translates_http_statuses(monkeypatch, status, expected):
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Response({}, status=status))
    result = services.probe_reranker(RERANKER, "rerank", "k")

    assert result.ok is False
    assert expected in result.detail


def test_probe_says_when_the_answer_has_the_wrong_shape(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Response({}, broken=True))
    assert "ответ не в том формате" in services.probe_llm(LLM, "m", "").detail

    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Response({"data": []}))
    assert "ответ не в том формате" in services.probe_embedding(EMBEDDING, "m", "").detail

    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Response({"scores": []}))
    assert "ответ не в том формате" in services.probe_reranker(RERANKER, "m", "").detail


def test_probes_never_raise(monkeypatch):
    def post(url, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(requests, "post", post)
    for probe in (services.probe_embedding, services.probe_reranker, services.probe_llm):
        result = probe("http://x.test:1", "m", "k")
        assert result.ok is False
        assert result.dim is None
    # An empty address is answered without any HTTP call.
    assert services.probe_embedding("", "m", "").ok is False
    assert services.probe_llm(None, "m", "").ok is False


def test_reranker_probe_sends_the_router_payload(monkeypatch, tmp_path):
    sent = {}

    def post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, json=json)
        return _Response({"results": [{"index": 0, "relevance_score": 0.9},
                                      {"index": 1, "relevance_score": 0.1}]})

    monkeypatch.setattr(requests, "post", post)
    result = services.probe_reranker(RERANKER, "rerank-model", "")

    assert result.ok is True
    assert sent["json"] == {"model": "rerank-model", "query": "test", "documents": ["a", "b"]}
    # Jina-style scores are accepted too.
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Response({"scores": [0.9, 0.1]}))
    assert services.probe_reranker(RERANKER, "m", "").ok is True


def test_probe_urls_are_built_exactly_like_the_engine(monkeypatch, tmp_path):
    for endpoint in ("http://e.test:1", "http://e.test:1/v1",
                     "http://e.test:1/v1/embeddings"):
        indexer = EmbeddingIndex(str(tmp_path / "u.db"),
                                 PluginConfig({"embedding_endpoint": endpoint, "embedding_dim": 2}))
        assert indexer.embedding_endpoint == services.embedding_url(endpoint)

    captured = {}

    def post(url, **kwargs):
        captured["url"] = url
        return _Response(_chat_payload())

    monkeypatch.setattr(requests, "post", post)
    enricher = LLMEnricher(PluginConfig({}), health=health.ServiceHealth(None))
    for endpoint in ("http://llm.test:4000", "http://llm.test:4000/v1"):
        enricher._call_direct({"endpoint": endpoint, "model": "m", "api_key": ""},
                              [{"role": "user", "content": "hi"}], 5)
        assert captured["url"] == services.chat_completions_url(endpoint)


# -------------------------------------------------------------------- setup


def test_setup_with_all_services_ok_writes_the_config(home):
    # The wizard now asks first whether this is a second computer (a laptop).
    input_fn, answers = _answers([
        "нет", EMBEDDING, "embed-model", RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, secrets = _secrets(["embed-key-abcd", "rerank-key-efgh", "llm-key-ijkl"])
    out = io.StringIO()

    code = setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes())
    text = out.getvalue()

    assert code == 0
    assert not answers and not secrets
    path = home / "config.yaml"
    assert path.exists()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    config = PluginConfig()
    assert config.get("embedding_enabled") is True
    assert config.get("embedding_endpoint") == EMBEDDING
    assert config.get("embedding_model") == "embed-model"
    assert config.get("embedding_api_key") == "embed-key-abcd"
    assert config.get("embedding_dim") == 8
    assert config.get("reranker_endpoint") == RERANKER
    assert config.get("reranker_model") == "rerank-model"
    assert config.get("reranker_api_key") == "rerank-key-efgh"
    assert config.get("enricher_endpoint") == LLM
    assert config.get("enricher_model") == "small-model"
    assert config.get("enricher_api_key") == "llm-key-ijkl"
    assert config.get("llm_enrichment_enabled") is True

    assert "Режим: полный" in text
    assert "Проверка: weftctx doctor" in text
    assert "ключ задан" in text or "Ключ [не задан]" in text


def test_setup_warns_when_the_database_has_vectors_of_another_model(home):
    db_path = _make_db(home, events=[("h1", "a long enough text")])
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "INSERT INTO embedding_index (event_id, segment_id, embedding, token_count, "
            "type, embedding_model_id) VALUES (?,?,?,?,?,?)",
            ("ev-0", "seg", b"\x00" * 16, 4, "user_message", "old-model"))
        conn.commit()
    finally:
        conn.close()

    input_fn, _ = _answers([
        "нет", EMBEDDING, "new-model", RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _ = _secrets(["k1", "k2", "k3"])
    out = io.StringIO()

    assert setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes()) == 0

    text = out.getvalue()
    assert "В базе уже есть векторы другой модели: old-model — 1." in text
    assert "weftctx reindex" in text


def test_setup_without_embeddings_is_limited_and_asks_to_confirm(home):
    input_fn, answers = _answers([
        "нет", "-", "да", RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _secrets_queue = _secrets(["rerank-key-efgh", "llm-key-ijkl"])
    out = io.StringIO()

    code = setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes())
    text = out.getvalue()

    print(text)  # the owner reads this transcript (pytest -s)

    assert code == 0
    assert not answers
    document = _read_yaml(home)
    assert document["retrieval"]["embedding"]["enabled"] is False
    assert services.LOSSES["embedding"] in text
    assert "Продолжить без него? (да/нет)" in text
    assert "Режим: ОГРАНИЧЕННЫЙ" in text
    assert "нет: эмбеддингов" in text


def test_setup_answering_no_to_the_confirmation_asks_the_address_again(home):
    input_fn, answers = _answers([
        "нет", "-", "нет", "http://embed.test:1", "embed-model",
        RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _secrets_queue = _secrets(["k1", "k2", "k3"])
    out = io.StringIO()

    code = setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes())

    assert code == 0
    assert not answers
    document = _read_yaml(home)
    assert document["retrieval"]["embedding"]["enabled"] is True
    assert document["retrieval"]["embedding"]["endpoint"] == "http://embed.test:1"
    assert out.getvalue().count("Адрес сервиса эмбеддингов") == 2


def test_setup_keeps_other_keys_and_makes_a_backup(home):
    original = (
        "brief:\n  max_chars: 1234\n"
        "retrieval:\n  embedding:\n"
        f"    endpoint: {EMBEDDING}\n    model: old-model\n    api_key: old-key\n    dim: 4\n"
    )
    path = _write_config(home, original)
    before = path.read_bytes()

    # Enter keeps every shown value; only the two missing services are filled in.
    input_fn, answers = _answers(["", "", "", RERANKER, "", LLM, ""])
    secret_fn, _secrets_queue = _secrets(["", "rerank-key", "llm-key"])
    out = io.StringIO()

    code = setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes(embedding=_probe_ok(4)))

    assert code == 0
    assert not answers
    document = _read_yaml(home)
    assert document["brief"]["max_chars"] == 1234
    assert document["retrieval"]["embedding"]["endpoint"] == EMBEDDING
    assert document["retrieval"]["embedding"]["model"] == "old-model"
    assert document["retrieval"]["embedding"]["api_key"] == "old-key"
    assert document["retrieval"]["embedding"]["dim"] == 4

    backups = list(home.glob("config.yaml.weftctx-backup-*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == before
    assert "Комментарии из него не сохраняются" in out.getvalue()


def test_setup_probe_failure_offers_three_choices(home):
    def first_fails(endpoint, model, api_key, timeout=None):
        if endpoint == "http://bad.test:1":
            return ProbeResult(False, "не отвечает (сервис не запущен?)", None, 0.1)
        return ProbeResult(True, "", 8, 0.2)

    # [1] ввести заново: the second address is probed and stored.
    input_fn, answers = _answers([
        "нет", "http://bad.test:1", "embed-model", "1",
        "http://good.test:1", "embed-model",
        RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _ = _secrets(["k1", "k2", "k3", "k4", "k5"])
    out = io.StringIO()
    assert setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out,
                                  probe_fns=_probes(embedding=first_fails)) == 0
    document = _read_yaml(home)
    assert document["retrieval"]["embedding"]["endpoint"] == "http://good.test:1"
    assert "[1] ввести заново" in out.getvalue()
    assert "✗ не отвечает" in out.getvalue()

    # [2] сохранить как есть: no dim, the address is kept.
    second = home.parent / "second-home"
    input_fn, _ = _answers([
        "нет", "http://bad.test:1", "embed-model", "2",
        RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _ = _secrets(["k1", "k2", "k3"])
    assert setup_cmd.run_setup(str(second), input_fn=input_fn, secret_fn=secret_fn,
                                  out=io.StringIO(), probe_fns=_probes(embedding=_probe_fail())) == 0
    saved = yaml.safe_load((second / "config.yaml").read_text(encoding="utf-8"))
    assert saved["retrieval"]["embedding"]["endpoint"] == "http://bad.test:1"
    assert saved["retrieval"]["embedding"]["enabled"] is True

    # [3] без этого сервиса: behaves like `-`, with the loss explanation.
    third = home.parent / "third-home"
    input_fn, _ = _answers([
        "нет", "http://bad.test:1", "embed-model", "3", "да",
        RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _ = _secrets(["k1", "k2", "k3"])
    out = io.StringIO()
    assert setup_cmd.run_setup(str(third), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes(embedding=_probe_fail())) == 0
    saved = yaml.safe_load((third / "config.yaml").read_text(encoding="utf-8"))
    assert saved["retrieval"]["embedding"]["enabled"] is False
    assert services.LOSSES["embedding"] in out.getvalue()


def test_setup_ctrl_c_writes_nothing(home):
    def interrupted(prompt):
        raise KeyboardInterrupt

    out = io.StringIO()
    code = setup_cmd.run_setup(str(home), input_fn=interrupted,
                                  secret_fn=lambda prompt: "", out=out)

    assert code == 130
    assert not (home / "config.yaml").exists()
    assert "Ничего не изменено." in out.getvalue()


def test_setup_output_never_contains_the_api_key(home):
    marker = "SECRET-KEY-ABCD"
    _write_config(home, (
        "retrieval:\n  embedding:\n"
        f"    endpoint: {EMBEDDING}\n    model: embed-model\n"
        f"    api_key: {marker}\n    dim: 8\n"
    ))
    input_fn, _ = _answers(["", "", "", RERANKER, "", LLM, ""])
    secret_fn, _ = _secrets(["", "k2", "k3"])
    out = io.StringIO()

    assert setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                                  out=out, probe_fns=_probes()) == 0

    assert marker not in out.getvalue()
    assert "••••ABCD" in out.getvalue()
    assert _read_yaml(home)["retrieval"]["embedding"]["api_key"] == marker


# ------------------------------------------------------------------- doctor


def test_doctor_on_an_empty_home_is_readable_and_does_not_crash(home):
    code, text = _doctor_text(home, probe=False)

    # 0.9.0: the built-in defaults point at local services (embedding, reranker,
    # enrichment), so an empty home reads as FULL mode — services configured,
    # not probed here. The limited-mode path is covered by the setup/decline tests.
    assert text.startswith("Режим: полный")
    assert services.LIMITED_HEADER not in text
    assert "Итого:" in text
    assert "Traceback" not in text
    assert code == 0  # warnings only: nothing is broken yet


def test_doctor_full_mode_with_a_database(home, monkeypatch):
    _write_config(home, _config_text())
    _make_db(home, sessions=[("h1", None), ("h2", ""), ("c1", "claude_code"), ("x1", "codex")],
             events=[("h1", None), ("c1", None)])
    monkeypatch.setattr(doctor, "probe_embedding", _probe_ok(8))
    monkeypatch.setattr(doctor, "probe_reranker", _probe_ok())
    monkeypatch.setattr(doctor, "probe_llm", _probe_ok())

    code, text = _doctor_text(home)

    print(text)  # the owner reads this transcript (pytest -s)

    assert code == 0, text
    assert text.splitlines()[0] == "Режим: полный"
    assert "Сессии по агентам: claude_code — 1, codex — 1, hermes — 2." in text
    assert "событий 2" in text
    assert "У всех событий есть векторы." in text
    # Step 9 added the «Подключение к агентам» section: with no install record it
    # is the one warning left, so the summary counts it instead of saying "всё в порядке".
    assert "! Ни один агент не подключён: weftctx install claude-code / " \
           "weftctx install codex." in text
    assert "Итого: 1 замечание, 0 ошибок." in text
    assert "ключ ••••1234" in text


def test_doctor_says_limited_when_a_configured_service_is_dead(home, monkeypatch):
    _write_config(home, _config_text())
    db_dir = home / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    resolved = services.embedding_url(EMBEDDING)
    (db_dir / "service_health.json").write_text(json.dumps({
        f"embedding|{resolved}": {
            "failures": 3, "open_until": time.time() + 60,
            "last_error": "ConnectionError: connection refused",
            "last_error_at": time.time() - 5, "last_ok_at": 0,
        }}), encoding="utf-8")
    monkeypatch.setattr(doctor, "probe_embedding", _probe_fail())
    monkeypatch.setattr(doctor, "probe_reranker", _probe_ok())
    monkeypatch.setattr(doctor, "probe_llm", _probe_ok())

    code, text = _doctor_text(home)

    assert text.startswith("Режим: ОГРАНИЧЕННЫЙ — не отвечает: эмбеддинги")
    assert "предохранитель на паузе до" in text
    assert "ConnectionError: connection refused" in text


def test_doctor_no_probe_makes_no_http_call(home, monkeypatch):
    _write_config(home, _config_text())

    def boom(*args, **kwargs):
        raise AssertionError("no HTTP call expected with --no-probe")

    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(doctor, "probe_embedding", boom)
    monkeypatch.setattr(doctor, "probe_reranker", boom)
    monkeypatch.setattr(doctor, "probe_llm", boom)

    code, text = _doctor_text(home, probe=False)

    assert "--no-probe" in text
    assert code in (0, 1)


def test_doctor_queue_and_hook_log(home):
    config = _write_config(home, "retrieval:\n  embedding:\n    enabled: false\n")
    folder = home / "inbox" / "codex"
    folder.mkdir(parents=True)
    queued = folder / "sess.jsonl"
    queued.write_text('{"v": 1, "event": "user_message"}\n', encoding="utf-8")
    old = time.time() - 3600
    os.utime(queued, (old, old))

    logs = home / "logs"
    logs.mkdir()
    now = datetime.now(timezone.utc)
    (logs / "hooks.log").write_text(
        f"{now.isoformat()} agent=codex event=Stop failed: boom\n"
        f"{(now - timedelta(days=3)).isoformat()} agent=codex old failure\n",
        encoding="utf-8")

    code, text = _doctor_text(home, probe=False)

    assert code == 1
    assert "✗ Очередь codex: не разобрано 1 из 1 файлов" in text
    assert "Обработчик не запущен." in text
    assert "за последние 24 ч: 1." in text
    assert "за последние 24 ч: 2." not in text


def test_doctor_opens_the_database_read_only(home):
    _write_config(home, _config_text())
    db_path = _make_db(home, sessions=[("h1", None)], events=[("h1", None)])

    # Move the WAL content into the main file so the snapshot is complete.
    settle = sqlite3.connect(str(db_path))
    try:
        settle.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        settle.close()

    before = db_path.read_bytes()
    before_mtime = os.stat(db_path).st_mtime_ns

    code, text = _doctor_text(home, probe=False)

    assert db_path.read_bytes() == before
    assert os.stat(db_path).st_mtime_ns == before_mtime
    assert "МБ" in text or "ГБ" in text


def test_command_line_wires_doctor_and_setup(home, capsys):
    from weftctx import cli

    parser = cli._parser(str(home))
    assert parser.parse_args(["setup"]).func is cli._setup
    assert parser.parse_args(["doctor", "--no-probe"]).func is cli._doctor

    code = cli.main(["doctor", "--no-probe"])
    assert code in (0, 1)
    assert "Режим:" in capsys.readouterr().out


def test_setup_enter_at_the_confirmation_does_not_drop_the_service(home):
    # The services are required: only an explicit «да» means "work without it".
    input_fn, answers = _answers([
        "нет", "-", "", "http://embed.test:1", "embed-model",
        RERANKER, "rerank-model", LLM, "small-model",
    ])
    secret_fn, _secrets_queue = _secrets(["k1", "k2", "k3"])
    out = io.StringIO()

    code = setup_cmd.run_setup(str(home), input_fn=input_fn, secret_fn=secret_fn,
                               out=out, probe_fns=_probes())

    assert code == 0
    assert not answers
    assert _read_yaml(home)["retrieval"]["embedding"]["enabled"] is True
    assert out.getvalue().count("Адрес сервиса эмбеддингов") == 2


def test_reranker_probe_accepts_a_plain_score_field(monkeypatch):
    # The router reads `relevance_score` and falls back to `score`.
    monkeypatch.setattr(services.requests, "post", lambda url, **kwargs: _Response(
        {"results": [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]}))

    assert services.probe_reranker(RERANKER, "rerank", "").ok


def test_doctor_does_not_repeat_an_error_the_service_has_recovered_from(home, monkeypatch):
    _write_config(home, _config_text())
    db_dir = home / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    resolved = services.embedding_url(EMBEDDING)
    (db_dir / "service_health.json").write_text(json.dumps({
        f"embedding|{resolved}": {
            "failures": 0, "open_until": 0,
            "last_error": "ConnectionError: connection refused",
            "last_error_at": time.time() - 86400, "last_ok_at": time.time() - 5,
        }}), encoding="utf-8")
    monkeypatch.setattr(doctor, "probe_embedding", _probe_ok(8))
    monkeypatch.setattr(doctor, "probe_reranker", _probe_ok())
    monkeypatch.setattr(doctor, "probe_llm", _probe_ok())

    code, text = _doctor_text(home)

    assert text.startswith("Режим: полный")
    assert "connection refused" not in text

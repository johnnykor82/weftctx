"""One short request to each of the three services (step 8c).

`weftctx setup` and `weftctx doctor` both need the same answer: "does this
service work right now, and does it understand the model I configured?". The
engine is designed to run with embeddings, a reranker and an internal LLM, so both commands ask each service once with
the smallest meaningful request and never raise: a probe result is a sentence
a non-programmer can act on.

The URLs are built exactly as the engine builds them — `EmbeddingIndex.__init__`
for `/v1/embeddings`, `LLMEnricher._call_direct` for `/v1/chat/completions` —
so "setup says it answers" means "the engine will reach the same address".
The reranker endpoint is used as given, as the router does.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import requests

try:
    from . import health
except ImportError:  # imported as a top-level module
    import health

# One short request: fast connect, a bounded wait for the answer.
PROBE_TIMEOUT: Tuple[float, float] = (health.CONNECT_TIMEOUT, 15.0)

# Plain Russian, one sentence each: what the user loses without the service.
LOSSES = {
    "embedding": "Без эмбеддингов пропадает поиск по смыслу: находятся только "
                 "записи с теми же словами, а смена темы разговора определяется хуже.",
    "reranker": "Без реранкера порядок результатов грубее: нужная запись чаще "
                "оказывается не в первых строках.",
    "enrichment": "Без языковой модели в справке нет списка принятых решений и "
                  "истории целей: цель берётся только из плана агента и "
                  "сообщений пользователя.",
}

LIMITED_HEADER = (
    "WeftCtx рассчитан на работу с эмбеддингами, реранкером и языковой моделью "
    "для внутренних нужд. Без них он работает в ограниченном режиме: "
    "возможности сильно урезаны, качество поиска и справки заметно ниже."
)

# How the mode line names each service.
SERVICE_NAMES: Dict[str, str] = {
    "embedding": "эмбеддинги",
    "reranker": "реранкер",
    "enrichment": "языковая модель",
}
# Russian agreement: «эмбеддинги» is plural, «языковая модель» feminine.
ANSWERS: Dict[str, str] = {"embedding": "отвечают", "reranker": "отвечает",
                           "enrichment": "отвечает"}
NOT_CONFIGURED: Dict[str, str] = {"embedding": "не настроены", "reranker": "не настроен",
                                  "enrichment": "не настроена"}
SERVICE_NAMES_GENITIVE: Dict[str, str] = {
    "embedding": "эмбеддингов",
    "reranker": "реранкера",
    "enrichment": "языковой модели",
}


@dataclass
class ProbeResult:
    """Outcome of one probe: works or not, a plain reason, vector size, seconds."""

    ok: bool
    detail: str = ""
    dim: Optional[int] = None
    seconds: float = 0.0


def text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def mask_key(value: Any) -> str:
    """`••••1234` — enough to recognise a key, never enough to use it."""
    key = text(value)
    if not key:
        return "не задан"
    if len(key) <= 4:
        return "••••"
    return "••••" + key[-4:]


def embedding_url(endpoint: Any) -> str:
    """The embeddings URL, built as `EmbeddingIndex.__init__` builds it."""
    base = text(endpoint).rstrip("/")
    if not base:
        return ""
    if base.endswith("/embeddings"):
        return base
    return base + ("/embeddings" if base.endswith("/v1") else "/v1/embeddings")


def chat_completions_url(endpoint: Any) -> str:
    """The chat URL, built as `LLMEnricher._call_direct` builds it."""
    url = text(endpoint).rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    return url + "/v1/chat/completions" if "/v1" not in url else url + "/chat/completions"


def mode_text(missing: list, dead: Optional[list] = None) -> str:
    """`полный` or `ОГРАНИЧЕННЫЙ — нет: …; не отвечает: …` for the first line."""
    dead = [name for name in (dead or []) if name not in missing]
    if not missing and not dead:
        return "полный"
    parts = []
    if missing:
        parts.append("нет: " + ", ".join(SERVICE_NAMES_GENITIVE.get(name, name) for name in missing))
    if dead:
        parts.append("не отвечает: " + ", ".join(SERVICE_NAMES.get(name, name) for name in dead))
    return "ОГРАНИЧЕННЫЙ — " + "; ".join(parts)


# --------------------------------------------------------------------- probes


def probe_embedding(endpoint: Any, model: Any, api_key: Any,
                    timeout: Tuple[float, float] = PROBE_TIMEOUT) -> ProbeResult:
    """One text in, one vector out: proves the address, the model and the size."""
    url = embedding_url(endpoint)
    if not url:
        return ProbeResult(False, "адрес не указан")
    payload = {"input": ["weftctx check"], "model": text(model)}
    return _ask("embedding", url, payload, api_key, timeout, _embedding_dim)


def probe_reranker(endpoint: Any, model: Any, api_key: Any,
                   timeout: Tuple[float, float] = PROBE_TIMEOUT) -> ProbeResult:
    """Two short documents, one query: the payload is the router's own shape."""
    url = text(endpoint)
    if not url:
        return ProbeResult(False, "адрес не указан")
    # Same payload the router sends: model, query, documents (Cohere/BGE shape).
    payload: Dict[str, Any] = {"model": text(model) or "rerank",
                               "query": "test", "documents": ["a", "b"]}
    return _ask("reranker", url, payload, api_key, timeout, _rerank_shape)


def probe_llm(endpoint: Any, model: Any, api_key: Any,
              timeout: Tuple[float, float] = PROBE_TIMEOUT) -> ProbeResult:
    """One user message, a short answer: is this a working chat endpoint?

    512 tokens gives reasoning models room to spend budget before content.
    """
    url = chat_completions_url(endpoint)
    if not url:
        return ProbeResult(False, "адрес не указан")
    payload = {
        "model": text(model),
        "messages": [{"role": "user", "content": "Reply with one word: ok"}],
        "temperature": 0,
        "max_tokens": 512,
    }
    return _ask("enrichment", url, payload, api_key, timeout, _chat_shape)


# ------------------------------------------------------------------- internals


def _ask(service: str, url: str, payload: Dict[str, Any], api_key: Any,
         timeout: Tuple[float, float],
         parse) -> ProbeResult:
    """POST once and translate every outcome into a plain sentence. Never raises."""
    started = time.monotonic()
    try:
        headers = {"Content-Type": "application/json"}
        key = text(api_key)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
        status = int(getattr(response, "status_code", 200) or 200)
        if status >= 400:
            return ProbeResult(False, _status_detail(status), None, _elapsed(started))
        data = response.json()
        parse(data)
        return ProbeResult(True, "", _dim_of(service, data), _elapsed(started))
    except Exception as error:  # a probe must never break the command that runs it
        return ProbeResult(False, _error_detail(error, timeout), None, _elapsed(started))


def _elapsed(started: float) -> float:
    return max(0.0, time.monotonic() - started)


def _dim_of(service: str, data: Any) -> Optional[int]:
    if service != "embedding":
        return None
    try:
        return _embedding_dim(data)
    except Exception:
        return None


def _embedding_dim(data: Any) -> int:
    items = (data or {}).get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("no data")
    first = items[0]
    vector = first.get("embedding") if isinstance(first, dict) else None
    if not isinstance(vector, list) or not vector:
        raise ValueError("no vector")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in vector):
        raise ValueError("bad vector")
    return len(vector)


def _rerank_shape(data: Any) -> None:
    """Accept both shapes the router accepts: Cohere results and Jina scores."""
    if not isinstance(data, dict):
        raise ValueError("not an object")
    results = data.get("results")
    if isinstance(results, list) and results:
        first = results[0]
        # The router reads `relevance_score`, falling back to `score`.
        if not isinstance(first, dict) or ("relevance_score" not in first and "score" not in first):
            raise ValueError("bad results")
        return
    scores = data.get("scores")
    if isinstance(scores, list) and scores:
        return
    raise ValueError("no scores")


def _chat_shape(data: Any) -> None:
    choices = (data or {}).get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError("no choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("no content")


def _status_detail(status: int) -> str:
    if status in (401, 403):
        return "отказ в доступе — проверь ключ"
    if status == 404:
        return "нет такого адреса или модели"
    return f"сервис ответил ошибкой {status}"


def _error_detail(error: BaseException, timeout: Tuple[float, float]) -> str:
    read = int(timeout[1]) if isinstance(timeout, tuple) and len(timeout) > 1 else 15
    if isinstance(error, requests.ConnectTimeout):
        return "не отвечает (сервис не запущен?)"
    if isinstance(error, requests.Timeout):
        return f"не ответил за {read} с"
    if isinstance(error, requests.ConnectionError):
        return "не отвечает (сервис не запущен?)"
    if isinstance(error, ValueError):
        # Bad JSON or a body that does not carry the expected fields.
        return "ответ не в том формате"
    return "не получилось проверить сервис"

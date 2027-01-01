"""LLM-driven enrichment of execution_state (Stage 5.1).

Extracts higher-level signals from recent conversation history:
    intent_label, topic_tags, decisions

Endpoint resolution priority:
  1. Config keys (enricher_endpoint + enricher_model + enricher_api_key) →
     direct HTTP call to that OpenAI-compatible endpoint.
  1b. Explicit fallback (enricher_fallback_endpoint + enricher_fallback_model
     + enricher_fallback_api_key, SPEC-WEFTCTX-13 #12) — tried when the
     fallback endpoint is set and differs from path 1.
  2. The model of the current conversation, as the host reported it through
     update_model() (Hermes: the agent's own base_url/model/api_key) — direct
     HTTP call. Follows the host when the user switches provider or model.
     Only while enricher_allow_conversation_fallback is true.
  3. Hermes auxiliary_client.call_llm(task="enrichment") — Hermes resolves
     provider/model from config.yaml (auxiliary.enrichment.*) or auto-fallback.

Same pattern as hermes-lcm/extraction.py.
"""

import json
import logging
import re
import requests
from . import health as health_module
from .config import DEFAULT_CONFIG, cfg_value
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable

logger = logging.getLogger(__name__)


PROMPT_TEMPLATE = """You are a context analyzer. Read the recent conversation between a user and an AI assistant. Extract structured signals as JSON.

Return ONLY valid JSON, no prose, no markdown fences. Schema:
{{
  "intent_label": "<short phrase, what the user is currently trying to accomplish, max 120 chars>",
  "topic_tags": ["<2-6 short topical keywords, lowercase>"],
  "decisions": [
    {{"decision": "<what was decided>", "rationale": "<why, max 200 chars>"}}
  ]
}}

Rules:
- Use the same language as the conversation (e.g. respond in Russian if the user writes in Russian).
- intent_label must reflect the LATEST user turn, not older ones.
- topic_tags: short nouns/noun phrases (e.g. "reranker", "vec0 knn", "compressor").
- decisions: only INCLUDE decisions that were explicitly made or confirmed; do not invent.
- If nothing was decided, return decisions: [].
- Output must be parseable by json.loads. No comments, no trailing commas.

CONVERSATION:
{history}
"""


@dataclass
class EnrichmentResult:
    intent_label: Optional[str] = None
    topic_tags: List[str] = field(default_factory=list)
    decisions: List[Dict[str, str]] = field(default_factory=list)
    raw: Optional[str] = None


class LLMEnricher:
    """Calls a chat-completion endpoint to extract enrichment signals."""

    def __init__(self, config, hermes_llm: Optional[Dict[str, str]] = None,
                 host_llm_resolver: Optional[Callable[[], Optional[Callable[..., Any]]]] = None,
                 health: Optional["health_module.ServiceHealth"] = None):
        self.config = config
        # Keep the caller's dict itself (even while empty): the engine fills it in
        # place on update_model(), after this enricher is created.
        self.hermes_llm = hermes_llm if hermes_llm is not None else {}
        # Returns the host's own LLM client (e.g. Hermes auxiliary_client.call_llm
        # bound to task="enrichment"), or None when the host has none.
        self.host_llm_resolver = host_llm_resolver or (lambda: None)
        # Shared breaker per database; a standalone enricher keeps its own state.
        self.health = health if health is not None else health_module.ServiceHealth(None)

    def _cfg(self, key, default=None):
        """Registry keys fall back to DEFAULT_CONFIG; `default` is for other keys."""
        if key in DEFAULT_CONFIG:
            return cfg_value(self.config, key)
        if hasattr(self.config, "get"):
            return self.config.get(key, default)
        return getattr(self.config, key, default)

    def _resolve_endpoint(self) -> Dict[str, str]:
        """Endpoint/model/key — config first; empty values fall back to the
        conversation's model only while allow_conversation_fallback is true
        (SPEC-WEFTCTX-13 #12)."""
        endpoint = self._cfg("enricher_endpoint")
        model = self._cfg("enricher_model")
        api_key = self._cfg("enricher_api_key")
        if self._cfg("enricher_allow_conversation_fallback"):
            endpoint = endpoint or self.hermes_llm.get("base_url", "")
            model = model or self.hermes_llm.get("model", "")
            api_key = api_key or self.hermes_llm.get("api_key", "")
        return {"endpoint": endpoint, "model": model, "api_key": api_key}

    def is_ready(self) -> bool:
        """Explicit config endpoint OR fallback endpoint OR (while allowed)
        the conversation's model from the host OR the host's auxiliary client."""
        cfg = self._resolve_endpoint()
        if cfg["endpoint"] and cfg["model"]:
            return True
        if self._cfg("enricher_fallback_endpoint") and self._cfg("enricher_fallback_model"):
            return True
        if self._cfg("enricher_allow_conversation_fallback") \
                and self.hermes_llm.get("base_url") and self.hermes_llm.get("model"):
            return True
        return self.host_llm_resolver() is not None

    def _format_history(self, recent_events: List[Dict[str, Any]], max_turns: int) -> str:
        events = recent_events[-max_turns * 2:]  # rough: 1 turn ~= user + assistant
        lines = []
        for ev in events:
            role = ev.get("role") or ev.get("type") or "?"
            content = (ev.get("content") or "").strip()
            if not content:
                continue
            if len(content) > 800:
                content = content[:600] + " ...[truncated]... " + content[-200:]
            lines.append(f"[{role}] {content}")
        return "\n".join(lines)

    def enrich(self, recent_events: List[Dict[str, Any]]) -> Optional[EnrichmentResult]:
        if not recent_events:
            return None

        max_turns = int(self._cfg("enricher_max_history_turns") or DEFAULT_CONFIG["enricher_max_history_turns"])
        timeout = int(self._cfg("enricher_timeout_seconds") or DEFAULT_CONFIG["enricher_timeout_seconds"])

        history = self._format_history(recent_events, max_turns)
        if not history.strip():
            return None

        prompt = PROMPT_TEMPLATE.format(history=history)
        messages = [
            {"role": "system", "content": "You output only valid JSON."},
            {"role": "user", "content": prompt},
        ]

        cfg = self._resolve_endpoint()
        content: Optional[str] = None

        # Path 1: explicit config endpoint; with no config keys and the
        # conversation fallback allowed, `cfg` already is the conversation's
        # model reported by the host (see _resolve_endpoint).
        tried = None
        if cfg["endpoint"] and cfg["model"]:
            content = self._call_direct(cfg, messages, timeout)
            tried = (cfg["endpoint"], cfg["model"])

        # Path 1b (SPEC-WEFTCTX-13 #12): explicit fallback endpoint, tried
        # before the conversation's model when set and different from Path 1.
        fallback_endpoint = str(self._cfg("enricher_fallback_endpoint") or "").strip()
        fallback_model = str(self._cfg("enricher_fallback_model") or "").strip()
        if content is None and fallback_endpoint and fallback_model \
                and fallback_endpoint != cfg["endpoint"]:
            content = self._call_direct(
                {"endpoint": fallback_endpoint, "model": fallback_model,
                 "api_key": self._cfg("enricher_fallback_api_key") or ""},
                messages, timeout)

        # Path 2: the current conversation's model, as reported by the host —
        # only while allow_conversation_fallback is true.
        if content is None and self._cfg("enricher_allow_conversation_fallback") \
                and self.hermes_llm.get("base_url") and self.hermes_llm.get("model") \
                and isinstance(self.hermes_llm.get("api_key", ""), str) \
                and tried != (self.hermes_llm["base_url"], self.hermes_llm["model"]):
            conversation_cfg = {
                "endpoint": self.hermes_llm["base_url"],
                "model": self.hermes_llm["model"],
                "api_key": self.hermes_llm.get("api_key", ""),
            }
            content = self._call_direct(conversation_cfg, messages, timeout)

        # Path 3: the host's own auxiliary LLM client.
        if content is None:
            content = self._call_via_auxiliary(messages, timeout)

        if content is None:
            logger.warning("Enricher: all LLM paths failed.")
            return None

        parsed = self._safe_parse_json(content)
        if not parsed:
            logger.warning(f"Enricher: failed to parse JSON from response: {content[:200]!r}")
            return EnrichmentResult(raw=content)

        return EnrichmentResult(
            intent_label=(parsed.get("intent_label") or None),
            topic_tags=[str(t).strip().lower() for t in (parsed.get("topic_tags") or []) if str(t).strip()][:6],
            decisions=[
                {"decision": str(d.get("decision", "")).strip(),
                 "rationale": str(d.get("rationale", "")).strip()}
                for d in (parsed.get("decisions") or [])
                if isinstance(d, dict) and d.get("decision")
            ][:5],
            raw=content,
        )

    def _call_direct(self, cfg: Dict[str, str], messages: List[Dict[str, str]], timeout: int) -> Optional[str]:
        """Direct OpenAI-compatible HTTP POST."""
        url = cfg["endpoint"].rstrip("/")
        if not url.endswith("/chat/completions"):
            url = url + "/v1/chat/completions" if "/v1" not in url else url + "/chat/completions"
        if not self.health.allow("enrichment", url):
            return None
        headers = {"Content-Type": "application/json"}
        if isinstance(cfg.get("api_key"), str) and cfg["api_key"]:
            headers["Authorization"] = f"Bearer {cfg['api_key']}"
        # Configurable max_tokens. Default 1500: 600 was the original cap;
        # long Russian/Cyrillic sessions with non-trivial decisions arrays
        # (3-4 chars/token) hit it mid-string and produced truncated JSON
        # noise. 1500 closes the brace in every observed case. If you see
        # repeated "recovered partial JSON" info-logs, raise via config.
        max_tokens = int(self._cfg("enricher_max_tokens") or DEFAULT_CONFIG["enricher_max_tokens"])
        payload = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        try:
            r = requests.post(url, json=payload, headers=headers,
                              timeout=(health_module.CONNECT_TIMEOUT, timeout))
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            self.health.success("enrichment", url)
            return content
        except Exception as e:
            logger.warning(f"Enricher direct call failed ({url}): {e}")
            self.health.failure("enrichment", url, e)
            return None

    def _call_via_auxiliary(self, messages: List[Dict[str, str]], timeout: int) -> Optional[str]:
        """Use Hermes auxiliary_client.call_llm — picks up provider/model from
        config.yaml (auxiliary.enrichment.*) or auto-fallback chain. This is
        the same path hermes-lcm uses for extraction."""
        call_llm = self.host_llm_resolver()
        if call_llm is None:
            logger.debug("Enricher: host LLM client unavailable")
            return None
        max_tokens = int(self._cfg("enricher_max_tokens") or DEFAULT_CONFIG["enricher_max_tokens"])
        try:
            response = call_llm(
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            content = response.choices[0].message.content
            if isinstance(content, str):
                return content
            return str(content) if content else None
        except Exception as e:
            logger.warning(f"Enricher: auxiliary_client.call_llm failed: {e}")
            return None

    @staticmethod
    def _safe_parse_json(text: str) -> Optional[Dict[str, Any]]:
        """Three-tier JSON recovery (Fix F):

        1. Strict parse. Most healthy responses land here.
        2. Find the first ``{...}`` block. Catches models that add prose
           around the JSON despite the prompt instruction.
        3. Truncation recovery. Long Russian/Cyrillic responses can hit
           the LLM's max_tokens limit mid-string, producing
           ``{"intent_label": "…длинный текст``. Close the open string and
           any open structural delimiters in reverse order so we recover
           at least the partial intent_label / topic_tags. Always better
           than returning None and degrading downstream tools.
        """
        if not text:
            return None
        text = text.strip()
        # Strip markdown fences if the model added them despite the instruction.
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        try:
            return json.loads(text)
        except Exception:
            pass
        # Tier 2: find the first {...} block.
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        # Tier 3: truncation recovery. Walk forward, track open structures,
        # then synthesize the missing closers. We only handle the common
        # case: truncated inside a string value or after a partial array.
        start = text.find("{")
        if start < 0:
            return None
        body = text[start:]
        stack: List[str] = []   # tracks '{' / '[' / '"'
        i = 0
        n = len(body)
        while i < n:
            ch = body[i]
            top = stack[-1] if stack else None
            if top == '"':
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    stack.pop()
            else:
                if ch == '"':
                    stack.append('"')
                elif ch == "{":
                    stack.append("{")
                elif ch == "[":
                    stack.append("[")
                elif ch == "}" and top == "{":
                    stack.pop()
                elif ch == "]" and top == "[":
                    stack.pop()
            i += 1
        # Build a closing tail that matches the still-open structures.
        repaired = body
        # If we ended inside a string, close it. Also drop a trailing comma
        # or partial key (e.g. "intent_label":) that json refuses.
        if stack and stack[-1] == '"':
            repaired += '"'
            stack.pop()
        # Strip trailing commas / dangling colons.
        repaired = re.sub(r"[,:\s]+$", "", repaired)
        for opener in reversed(stack):
            repaired += "}" if opener == "{" else "]"
        try:
            result = json.loads(repaired)
        except Exception:
            return None
        # Mark recovered keys so the operator can scan logs for how often
        # truncation actually fires. INFO (not WARNING) — this is graceful
        # degradation, not a failure; bump enricher_max_tokens if it spams.
        try:
            recovered_keys = sorted(k for k in result.keys()) if isinstance(result, dict) else []
        except Exception:
            recovered_keys = []
        logger.info(
            "Enricher: recovered partial JSON via tier-3 truncation parser "
            "(repaired_len=%d, original_len=%d, keys=%s)",
            len(repaired), len(text), recovered_keys,
        )
        return result

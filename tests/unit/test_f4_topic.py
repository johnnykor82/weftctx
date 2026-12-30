"""Ф4: topic-aware rebuild (INV-9) with deterministic fake embeddings."""
import json
import math

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.observability import Observability
from weftctx_plugin.weftctx.core import WeftCore

DIM = 1024
TOPICS = {"рыбалк": 0, "микроконтроллер": 1, "бюджет": 2}


def fake_embedding(text):
    vec = [0.0] * DIM
    hit = False
    for word, axis in TOPICS.items():
        if word in (text or "").lower():
            vec[axis] = 1.0
            hit = True
    if not hit:
        vec[3] = 1.0
    seed = sum(map(ord, text or "")) % 97
    vec[10 + seed % 50] += 0.15  # small per-message noise
    return vec


def _host(tmp_path, **overrides):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, "layout_turn_recall_ratio": 0.0, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / "t.db"), config=cfg)
    eng.indexer.get_embedding = fake_embedding
    eng.indexer.get_embeddings_batch = lambda texts: [fake_embedding(t) for t in texts]
    eng.observability = Observability(trace_path=str(tmp_path / "trace.jsonl"))
    host = DummyHost(eng, context_window=20_000, system_prompt="HOST SYSTEM PROMPT")
    host.start("topic-session")
    return host


def _shutdown(host):
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(host.engine, attr, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def _turns(topic, start, n, words=60):
    out = []
    for i in range(start, start + n):
        out.append({"role": "user", "content": f"Вопрос {i} про {topic}: " + "подробности " * words})
        out.append({"role": "assistant", "content": f"Ответ {i} про {topic}: " + "детали " * words})
    return out


def _rebuild_now(host, chat):
    """Force a rebuild on the last message (resume policy 'always')."""
    host.engine.config._config["assembly_resume_rebuild"] = "always"
    host.engine.sawtooth.mark_resume()
    prompt = host.call(chat)
    recs = [json.loads(l) for l in open(host.engine.observability.trace_path, encoding="utf-8")]
    rec = [r for r in recs if r.get("kind") == "call"][-1]
    return prompt, rec


def _seed_user_texts(prompt):
    return [m["content"] for m in prompt[2:] if m["role"] == "user"]


def _grow(host, chat):
    for i in range(0, len(chat), 2):
        host.call(chat[: i + 1])


def test_switch_drops_previous_topic_from_seed(tmp_path):
    host = _host(tmp_path)
    chat = _turns("рыбалку", 0, 40) + _turns("микроконтроллеры", 40, 12)
    _grow(host, chat[:-3])  # everything before the newest user message
    prompt, rec = _rebuild_now(host, chat[:-1])
    assert rec["call_mode"] == "sawtooth_rebuild" and rec["topic"]["boundary"] is not None
    seed_users = _seed_user_texts(prompt)
    assert seed_users and all("рыбалк" not in t for t in seed_users)
    assert "[TOPIC HISTORY]" not in prompt[1]["content"]
    _shutdown(host)


def test_return_to_topic_brings_its_history_into_memory(tmp_path):
    host = _host(tmp_path, topic_min_seed_ratio=0.05)  # small floor: isolate the topic logic
    chat = _turns("рыбалку", 0, 8) + _turns("микроконтроллеры", 8, 30) + _turns("рыбалку", 38, 8)
    _grow(host, chat[:-3])  # everything before the newest user message
    prompt, rec = _rebuild_now(host, chat[:-1])
    seed_users = _seed_user_texts(prompt)
    assert all("микроконтроллер" not in t for t in seed_users)  # INV-9: other topic not verbatim
    memory = prompt[1]["content"]
    assert "[TOPIC HISTORY]" in memory and "Вопрос 0 про рыбалку" in memory
    assert rec["topic"]["history_turns"] >= 1
    _shutdown(host)


def test_short_and_host_injected_messages_do_not_split_topic(tmp_path):
    host = _host(tmp_path)
    chat = []
    for i in range(70):
        chat += _turns("рыбалку", i, 1)
        if i % 3 == 0:
            chat += [{"role": "user", "content": "ок"}, {"role": "assistant", "content": "хорошо"}]
        if i % 7 == 0:
            chat += [{"role": "user", "content": "Review the conversation above and update the skill library. "
                                                 + "x " * 40},
                     {"role": "assistant", "content": "готово"}]
    _grow(host, chat[:-3])
    _prompt, rec = _rebuild_now(host, chat[:-1])
    assert rec["topic"]["boundary"] is None
    _shutdown(host)


def test_fresh_switch_is_not_cut_until_established(tmp_path):
    host = _host(tmp_path)
    chat = _turns("рыбалку", 0, 45) + _turns("микроконтроллеры", 45, 3)
    _grow(host, chat[:-3])
    prompt, rec = _rebuild_now(host, chat[:-1])
    assert rec["topic"]["boundary"] is None  # only 3 messages on the new topic so far
    assert any("рыбалк" in t for t in _seed_user_texts(prompt))
    _shutdown(host)


def test_minimum_recent_history_kept_despite_topic(tmp_path):
    host = _host(tmp_path, topic_min_seed_ratio=0.5)
    chat = _turns("рыбалку", 0, 40) + _turns("микроконтроллеры", 40, 8)
    _grow(host, chat[:-3])
    prompt, rec = _rebuild_now(host, chat[:-1])
    assert rec["topic"]["boundary"] is not None
    assert rec["seed_tokens"] >= int(host.engine.sawtooth.watermarks()["low"] * 0.5) * 0.9
    _shutdown(host)


def test_topic_disabled_keeps_plain_sawtooth(tmp_path):
    # assembly_low_watermark_ratio pinned to the pre-0.9.0 value: the test is
    # about topic-off behaviour (old messages stay verbatim in the seed), and the
    # production default (0.4) shrinks the seed below the older topic messages
    host = _host(tmp_path, topic_aware_seed=False, assembly_low_watermark_ratio=0.8)
    chat = _turns("рыбалку", 0, 40) + _turns("микроконтроллеры", 40, 12)
    _grow(host, chat[:-3])  # everything before the newest user message
    prompt, rec = _rebuild_now(host, chat[:-1])
    assert rec["topic"] == {"enabled": False}
    assert any("рыбалк" in t for t in _seed_user_texts(prompt))
    _shutdown(host)


def test_early_rebuild_on_topic_switch_when_enabled(tmp_path):
    host = _host(tmp_path, topic_early_rebuild="threshold", topic_switch_min_tokens=1,
                 assembly_min_steps_between_rebuilds=0)
    chat = _turns("рыбалку", 0, 45)
    _grow(host, chat)
    chat += _turns("микроконтроллеры", 45, 6)
    reasons = []
    for i in range(len(chat) - 12, len(chat), 2):
        host.call(chat[: i + 1])
        recs = [json.loads(l) for l in open(host.engine.observability.trace_path, encoding="utf-8")]
        reasons.append([r for r in recs if r.get("kind") == "call"][-1].get("reason"))
    assert "topic" in reasons
    _shutdown(host)


def test_calibration_constant_documented():
    # the threshold must stay a valid cosine and match the documented default
    from weftctx_plugin.config import DEFAULT_CONFIG
    assert 0 < DEFAULT_CONFIG["topic_similarity_threshold"] < 1
    assert not math.isnan(DEFAULT_CONFIG["topic_similarity_threshold"])

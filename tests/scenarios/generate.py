"""Deterministic generator of synthetic long chat sessions for the recall harness.

Writes tests/scenarios/data/*.json. Same seed -> byte-identical files.

    python tests/scenarios/generate.py [--seed 20240611] [--out DIR]

Every scenario is {"name", "description", "turns", "questions"}; see
scripts/scenario_harness.py for how they are consumed. Planted facts are unique
strings that never occur in the random filler (checked at generation time).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
from typing import Any, Dict, List, Optional

DEFAULT_SEED = 20240611
DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"

# --------------------------------------------------------------------------- filler

_HEX = "0123456789abcdef"


def _hexid(rng: random.Random, n: int = 8) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def log_block(rng: random.Random, lines: int, service: str = "vpnbot") -> str:
    levels = ["INFO", "INFO", "INFO", "DEBUG", "WARNING", "ERROR"]
    actions = ["sync_peers", "renew_lease", "poll_updates", "send_receipt", "rotate_keys",
               "flush_queue", "check_quota", "heartbeat", "load_config", "gc_sessions"]
    out = []
    for i in range(lines):
        ts = f"2024-06-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d},{rng.randint(0, 999):03d}"
        out.append(f"{ts} {rng.choice(levels):7s} {service}.worker[{rng.randint(1000, 9999)}]: "
                   f"task={rng.choice(actions)} id={_hexid(rng)} took={rng.randint(3, 900)}ms "
                   f"peer=10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(2, 254)} rc={rng.choice([0, 0, 0, 1, 2])}")
    return "\n".join(out)


def code_block(rng: random.Random) -> str:
    name = rng.choice(["fetch", "parse", "merge", "dispatch", "validate", "encode", "collect", "resolve"])
    obj = rng.choice(["items", "records", "peers", "chunks", "frames", "events", "rows"])
    suffix = _hexid(rng, 4)
    templates = [
        f"def {name}_{obj}_{suffix}(source, limit={rng.randint(10, 500)}):\n    result = []\n    for entry in source:\n        if len(result) >= limit:\n            break\n        if entry.get('state') != 'ok':\n            continue\n        result.append(entry['payload'])\n    return result\n",
        f"async def {name}_{obj}_{suffix}(client, batch):\n    async with client.session() as s:\n        tasks = [s.call('{name}', item) for item in batch]\n        done = await asyncio.gather(*tasks, return_exceptions=True)\n    return [d for d in done if not isinstance(d, Exception)]\n",
        f"class {name.capitalize()}{obj.capitalize()}{suffix}:\n    def __init__(self, cfg):\n        self.cfg = cfg\n        self._cache = {{}}\n\n    def get(self, key):\n        if key not in self._cache:\n            self._cache[key] = self.cfg.load(key)\n        return self._cache[key]\n",
        f"static int {name}_{obj}_{suffix}(const uint8_t *buf, size_t len) {{\n    size_t i;\n    int acc = 0;\n    for (i = 0; i < len; i++) {{\n        acc = (acc << 1) ^ buf[i];\n    }}\n    return acc & 0x{rng.randint(255, 65535):x};\n}}\n",
    ]
    return rng.choice(templates)


_PROSE = {
    "dev": {
        "ru": ["Давай разберёмся, как это устроено в модуле {a}.", "Сначала проверим, что {a} не ломает {b}.",
               "Я бы вынес {a} в отдельную функцию, чтобы {b} было проще тестировать.",
               "Тут важно не забыть про {a}, иначе {b} начнёт вести себя странно.",
               "После рефакторинга {a} нужно прогнать тесты на {b}.",
               "Логи показывают, что {a} иногда зависает, пока {b} занят.",
               "Предлагаю пока оставить {a} как есть и вернуться к {b} позже."],
        "en": ["Let's look at how {a} interacts with {b}.", "I would split {a} out so {b} becomes easier to test.",
               "The retry path in {a} needs a guard, otherwise {b} may loop.",
               "After the refactor of {a} we should rerun the {b} suite.",
               "Nothing suspicious in {a}, but {b} deserves a closer look."],
        "words": ["очередь задач", "конфиг", "кэш", "миграция", "воркер", "webhook", "планировщик", "парсер",
                  "ротация ключей", "health-check", "сессия", "лимиты", "биллинг", "таймауты", "логгер"],
    },
    "fishing": {
        "ru": ["Вчера вечером был на воде, {a} почти не работало, зато {b} шло неплохо.",
               "Если ветер с запада, лучше брать {a} и ловить у {b}.",
               "Рыба вялая, давление скачет, поэтому {a} приходится водить очень медленно.",
               "На {b} в это время года хорошо берёт на {a}, проверено не раз.",
               "Подумываю сменить {a} на что-то полегче, а {b} оставить в запасе.",
               "Утром туман, к обеду разгулялось, {a} пошло активнее, у {b} клёв был до темноты.",
               "Скучаю по {b}, там {a} всегда выручал в межсезонье."],
        "en": ["The bite was slow today, {a} barely worked, {b} did better.",
               "With a west wind I would pick {a} and fish near {b}."],
        "words": ["воблер", "твистер", "спиннинг", "плетёнка", "поводок", "заводь", "перекат", "бровка",
                  "лодка с мотором", "эхолот", "подсачек", "ступенчатая проводка", "флюорокарбон", "ямка", "тростник"],
    },
    "mcu": {
        "ru": ["Для {a} нужно сначала включить тактирование {b}.", "Прерывание от {a} лучше держать коротким, а {b} вынести в основной цикл.",
               "Проверь осциллографом {a}, возможно, {b} просто не настроен.",
               "Я бы настроил {a} через регистры, а {b} оставил на HAL.",
               "Если {a} шумит, добавь конденсатор и подтяжку на {b}.",
               "Отладчик показывает зависание в ожидании флага {a}, а {b} при этом молчит."],
        "en": ["Enable the clock for {a} before touching {b}.", "Keep the ISR for {a} short and move {b} to the main loop."],
        "words": ["SPI", "I2C", "UART", "таймер", "АЦП", "DMA", "GPIO", "watchdog", "PWM", "EXTI", "флеш", "bootloader",
                  "SWD", "NVIC", "кварц"],
    },
    "generic": {
        "ru": ["Хорошо, понял, продолжаем.", "Давай посмотрим на это с другой стороны: {a} против {b}.",
               "Окей, запишу себе про {a}, а про {b} подумаю отдельно."],
        "en": ["Understood, let's continue with {a}.", "Fine, {b} can wait."],
        "words": ["план", "заметки", "приоритеты", "расписание", "бюджет"],
    },
}


def prose(rng: random.Random, topic: str, sentences: int) -> str:
    p = _PROSE[topic]
    out = []
    for _ in range(sentences):
        pool = p["ru"] if rng.random() < 0.75 else p["en"]
        a, b = rng.sample(p["words"], 2)
        out.append(rng.choice(pool).format(a=a, b=b))
        if rng.random() < 0.3:
            out[-1] += f" (заметка #{rng.randint(1000, 99999)})"
    return " ".join(out)


# --------------------------------------------------------------------------- builder

class Session:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.turns: List[Dict[str, Any]] = []
        self._call = 0

    def user(self, text: str) -> int:
        self.turns.append({"role": "user", "content": text})
        return len(self.turns) - 1

    def assistant(self, text: str) -> int:
        self.turns.append({"role": "assistant", "content": text})
        return len(self.turns) - 1

    def tool(self, name: str, args: Dict[str, Any], output: str, preface: str = "") -> int:
        """assistant tool_call + matching tool message; returns index of the tool message."""
        self._call += 1
        cid = f"call_{self._call:04d}_{_hexid(self.rng, 6)}"
        self.turns.append({"role": "assistant", "content": preface, "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]})
        self.turns.append({"role": "tool", "tool_call_id": cid, "name": name, "content": output})
        return len(self.turns) - 1

    def at_index(self) -> int:
        return len(self.turns)


def dev_exchange(b: Session, topic: str = "dev", tool_prob: float = 0.55, big: int = 1,
                 service: str = "vpnbot") -> None:
    """One filler user turn: question, optional tool round-trips, final assistant answer."""
    rng = b.rng
    b.user(prose(rng, topic, rng.randint(2, 5)) + (f"\n```\n{code_block(rng)}```" if rng.random() < 0.3 else ""))
    if rng.random() < tool_prob:
        for _ in range(rng.randint(1, 2)):
            kind = rng.choice(["bash", "read_file", "grep"])
            if kind == "bash":
                b.tool("terminal", {"command": f"tail -n {rng.randint(40, 200)} /var/log/{service}/worker.log"},
                       log_block(rng, rng.randint(25, 60) * big, service), "Смотрю логи.")
            elif kind == "read_file":
                b.tool("read_file", {"path": f"src/{service}/{rng.choice(['core', 'billing', 'peers', 'queue'])}_{_hexid(rng, 3)}.py"},
                       "\n".join(code_block(rng) for _ in range(rng.randint(3, 6) * big)), "Читаю файл.")
            else:
                b.tool("search_files", {"pattern": rng.choice(["TODO", "retry", "timeout", "Lock"]), "path": "src"},
                       "\n".join(f"src/{service}/m{rng.randint(1, 40)}.py:{rng.randint(1, 600)}: {prose(rng, topic, 1)}"
                                 for _ in range(rng.randint(8, 25) * big)), "Ищу по коду.")
    b.assistant(prose(rng, topic, rng.randint(4, 9)) + f"\n\n```\n{code_block(rng)}```\n" + prose(rng, topic, rng.randint(2, 4)))


def chat_exchange(b: Session, topic: str, long: bool = True) -> None:
    rng = b.rng
    b.user(prose(rng, topic, rng.randint(3, 7)))
    n = rng.randint(14, 26) if long else rng.randint(2, 4)
    b.assistant(prose(rng, topic, n) + ("\n\n" + prose(rng, topic, rng.randint(10, 18)) if long else ""))


def plant(b: Session, user_text: str, assistant_text: str, filler_after: int = 0, topic: str = "dev") -> int:
    """A user/assistant exchange carrying planted facts; returns the user message index."""
    idx = b.user(user_text)
    b.assistant(assistant_text)
    return idx


def finalize(name: str, description: str, b: Session, questions: List[Dict[str, Any]],
             anchors: Dict[str, int]) -> Dict[str, Any]:
    """Validate evidence, set depth from the planting position, return the scenario dict."""
    total = len(b.turns)
    flat = [_turn_text(m) for m in b.turns]
    for q in questions:
        assert q["evidence"], q["id"]
        anchor = anchors.pop(q["id"])
        for ev in q["evidence"]:
            hits = [i for i, t in enumerate(flat) if ev in t]
            assert hits, f"{name}/{q['id']}: evidence {ev!r} is not in the session"
            assert ev not in q["ask"], f"{name}/{q['id']}: evidence leaks into the question"
        frac = anchor / total
        q["depth"] = "early" if frac < 0.25 else "middle" if frac < 0.75 else "recent"
    assert not anchors, anchors
    return {"name": name, "description": description, "turns": b.turns, "questions": questions}


def _turn_text(m: Dict[str, Any]) -> str:
    text = m.get("content") or ""
    for tc in m.get("tool_calls", []) or []:
        text += tc["function"]["arguments"]
    return text


def question(qid: str, ask: str, evidence: List[str], topic: str) -> Dict[str, Any]:
    return {"id": qid, "ask": ask, "evidence": evidence, "depth": "", "topic": topic}


# --------------------------------------------------------------------------- scenarios

def sc_vpn_bot(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, int] = {}
    b.user("Привет! Делаем Telegram-бота для продажи VPN (WireGuard-ключи, оплата через ЮKassa). Начнём со структуры проекта.")
    b.assistant("Предлагаю структуру: bot/ (aiogram), billing/, peers/ (управление WireGuard), queue/ (воркеры), tests/. Начнём с peers.")
    a["db_port"] = plant(b, "На staging Postgres у нас слушает нестандартный порт 54329, не забудь это в docker-compose и в DSN.",
                         "Принято: staging DSN = postgresql://bot@db-staging:54329/vpnbot. Добавил в docker-compose.staging.yml.")
    a["invoice"] = plant(b, "Счета нумеруем с префиксом FV-7Q, дальше шесть цифр, например FV-7Q000123.",
                         "Хорошо, генератор номеров счетов использует префикс FV-7Q и последовательность в БД.")
    for _ in range(19):
        dev_exchange(b, big=2)
    a["func"] = plant(b, "Нужна функция, которая находит протухшие пиры и отключает их. Назови её понятно.",
                      "Назвал `reconcile_stale_peers_v2` — она сверяет список пиров в wg0 с таблицей подписок и удаляет лишние.")
    b.tool("terminal", {"command": "pytest tests/peers -q"}, "....................\n20 passed in 3.41s", "Проверяю тесты пиров.")
    a["grace"] = plant(b, "Решили: после неудачного платежа даём отсрочку grace_days=19, чтобы не рвать оплаченные подписки при сбое платёжки.",
                       "Записал решение: grace_days=19, причина — сбои ЮKassa не должны отключать клиентов, у которых подписка была оплачена.")
    for _ in range(18):
        dev_exchange(b, big=2)
    a["webhook"] = plant(b, "Для возвратов от ЮKassa нужен отдельный обработчик, как назовём?",
                         "Назовём `handle_yookassa_refund`, он живёт в billing/webhooks.py и помечает платёж как refunded.")
    for _ in range(4):
        dev_exchange(b, big=2)
    a["secret"] = plant(b, "Секрет вебхука мы ротировали, фиксируй в окружении переменную BOT_WEBHOOK_SECRET_ROTATED_AT.",
                        "Добавил BOT_WEBHOOK_SECRET_ROTATED_AT в .env.example и в проверку старта: если старше 90 дней — предупреждение в логах.")
    for _ in range(2):
        dev_exchange(b, big=2)
    qs = [
        question("db_port", "Какой порт у staging Postgres?", ["54329"], "vpn-bot"),
        question("invoice", "Какой префикс у номеров счетов?", ["FV-7Q"], "vpn-bot"),
        question("func", "Как называется функция, которая чистит протухших пиров?", ["reconcile_stale_peers_v2"], "vpn-bot"),
        question("grace", "Какую отсрочку после неудачного платежа мы выбрали и почему?", ["grace_days=19", "сбои ЮKassa"], "vpn-bot"),
        question("webhook", "Как называется обработчик возвратов ЮKassa?", ["handle_yookassa_refund"], "vpn-bot"),
        question("secret", "Какая переменная окружения хранит дату ротации секрета вебхука?", ["BOT_WEBHOOK_SECRET_ROTATED_AT"], "vpn-bot"),
    ]
    return finalize("vpn_bot_long", "Long VPN-bot dev session with many tool calls; facts early/middle/recent.", b, qs, a)


def _fishing_phase(b: Session, n: int) -> None:
    for _ in range(n):
        chat_exchange(b, "fishing")


def _mcu_phase(b: Session, n: int) -> None:
    for _ in range(n):
        dev_exchange(b, topic="mcu", tool_prob=0.3, service="firmware")


def sc_topic_switch(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, int] = {}
    b.user("Слушай, давай поболтаем про рыбалку, в субботу еду на Селигер.")
    b.assistant("Отличная идея! Расскажи, чем планируешь ловить и что хочешь поймать.")
    a["fish_lure"] = plant(b, "Основная приманка у меня — воблер Zip Baits Orbit 80 SP цвета 'Bloody Perch 7K', на щуку.",
                           "Хороший выбор, Orbit 80 SP в цвете Bloody Perch 7K отлично работает на приглубом берегу.", topic="fishing")
    _fishing_phase(b, 58)
    b.user("Ладно, хватит про рыбу. Есть плата на STM32F103, надо поморгать светодиодом и вывести отладку в UART.")
    b.assistant("Давай. Какой пин у светодиода и какая скорость UART?")
    a["mcu_led"] = plant(b, "Светодиод на пине PB7, UART отладки на скорости 250000 бод, не 115200.",
                         "Понял: LED = PB7 (push-pull), USART1 на 250000 бод. Настраиваю BRR под 72 МГц.")
    _mcu_phase(b, 18)
    a["mcu_isr"] = plant(b, "Прерывание АЦП с DMA назови adc_dma_isr_q4 и держи его коротким.",
                         "Создал `adc_dma_isr_q4`: только копирует половину буфера и ставит флаг для основного цикла.")
    _mcu_phase(b, 14)
    a["mcu_wdt"] = plant(b, "Watchdog должен срабатывать через 2300 мс, иначе ложные сбросы при записи во флеш.",
                         "Выставил IWDG: prescaler 64, reload 0x0E0E, это ровно около 2300 мс при 40 кГц LSI.")
    _mcu_phase(b, 6)
    a["mcu_irq_reason"] = a["mcu_isr"]
    qs = [
        question("mcu_led", "На каком пине светодиод и какая скорость UART?", ["PB7", "250000"], "microcontrollers"),
        question("mcu_isr", "Как называется обработчик прерывания АЦП с DMA?", ["adc_dma_isr_q4"], "microcontrollers"),
        question("mcu_wdt", "На сколько миллисекунд настроен watchdog?", ["2300 мс"], "microcontrollers"),
        question("mcu_irq_reason", "Почему в обработчике АЦП мы только копируем буфер?", ["ставит флаг для основного цикла"], "microcontrollers"),
        question("fish_lure", "Какой воблер я брал на щуку?", ["Orbit 80 SP", "Bloody Perch 7K"], "fishing"),
    ]
    return finalize("topic_switch_mcu", "Fishing for a long stretch, then microcontrollers; questions about microcontrollers.", b, qs, a)


def sc_topic_return(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, int] = {}
    b.user("Давай поговорим о рыбалке — планирую поездку на Рыбинское водохранилище.")
    b.assistant("С удовольствием. Что за снасти и какие места на примете?")
    a["f_spot"] = plant(b, "Основное место — залив у деревни Коприно, глубина там 4,7 метра на бровке.",
                        "Коприно, бровка 4,7 метра — классика для судака, ловить лучше на закате.", topic="fishing")
    a["f_rod"] = plant(b, "Спиннинг у меня Major Craft Solpara SPS-742ML, катушка Shimano Stradic 2500FL.",
                       "Solpara SPS-742ML с Stradic 2500FL — универсальная связка под лёгкий джиг.", topic="fishing")
    _fishing_phase(b, 28)
    a["f_mid"] = plant(b, "Кстати, лодку я арендую у базы 'Волжанка', 3200 рублей в сутки.",
                       "Записал: база 'Волжанка', аренда лодки 3200 рублей в сутки, мотор включён.", topic="fishing")
    _fishing_phase(b, 8)
    b.user("Теперь к делу: прошивка для ESP32, нужно читать датчик BME280 по I2C.")
    b.assistant("Хорошо. Адрес датчика и пины?")
    a["m_i2c"] = plant(b, "Адрес BME280 — 0x76, SDA на GPIO21, SCL на GPIO22, частота шины 400 кГц.",
                       "Понял, i2c_master на 400 кГц, адрес 0x76, SDA=GPIO21, SCL=GPIO22.")
    _mcu_phase(b, 30)
    a["m_task"] = plant(b, "Задачу чтения датчика назови task_bme_poll_9z и крути раз в 5 секунд.",
                        "Создал FreeRTOS-задачу `task_bme_poll_9z` с периодом 5 секунд.")
    _mcu_phase(b, 12)
    b.user("Всё, с контроллерами на сегодня закончили. Вернёмся к рыбалке, интересно ещё кое-что вспомнить.")
    b.assistant("Конечно, давай вернёмся к рыбалке.")
    _fishing_phase(b, 12)
    a["f_recent"] = plant(b, "Ещё купил ящик для приманок Meiho VS-3043, влезает сорок воблеров.",
                          "Meiho VS-3043 — хороший выбор, сорок воблеров поместятся с запасом.", topic="fishing")
    _fishing_phase(b, 2)
    qs = [
        question("f_spot", "Где именно на водохранилище я собирался ловить и какая там глубина?", ["Коприно", "4,7 метра"], "fishing"),
        question("f_rod", "Какой спиннинг и какая катушка у меня?", ["SPS-742ML", "Stradic 2500FL"], "fishing"),
        question("f_mid", "У какой базы я арендую лодку и сколько это стоит?", ["Волжанка", "3200"], "fishing"),
        question("f_recent", "Какой ящик для приманок я купил?", ["VS-3043"], "fishing"),
        question("m_i2c", "Какой адрес у BME280 и на каких пинах I2C?", ["0x76", "GPIO21", "GPIO22"], "microcontrollers"),
        question("m_task", "Как называется задача опроса датчика?", ["task_bme_poll_9z"], "microcontrollers"),
    ]
    return finalize("topic_return_fishing", "Fishing -> microcontrollers -> back to fishing; early fishing details asked.", b, qs, a)


def sc_decision_changed(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, int] = {}
    b.user("Проектируем очередь задач для сервиса уведомлений. Какой брокер берём?")
    b.assistant("Варианты: Redis, RabbitMQ, Postgres. Для начала предлагаю простой вариант.")
    a["broker"] = plant(b, "Решение: брокер очереди — Redis Streams, потому что он уже есть в инфраструктуре и быстрый.",
                        "Принято: очередь на Redis Streams, группа consumer-ов notify-workers. Причина: Redis уже развёрнут.")
    a["timeout"] = plant(b, "Таймаут обработки одной задачи — 30 секунд, потом считаем её зависшей.",
                         "Фиксирую visibility_timeout=30s для всех воркеров.")
    for _ in range(17):
        dev_exchange(b, service="notifier", big=2)
    a["broker_new"] = plant(b, "Пересмотрели: Redis Streams отменяем. Новое решение — очередь на PostgreSQL через SKIP LOCKED, "
                               "потому что нужна транзакционность с таблицей заказов и не хотим терять сообщения при падении Redis.",
                            "Меняю решение: очередь = PostgreSQL FOR UPDATE SKIP LOCKED. Старый вариант с Redis Streams снимаю, "
                            "причина — транзакционность с таблицей заказов и доставка без потерь.")
    for _ in range(15):
        dev_exchange(b, service="notifier", big=2)
    a["timeout_new"] = plant(b, "Таймаут тоже поменялся: теперь visibility_timeout=95s, потому что отправка писем у провайдера иногда занимает больше минуты.",
                             "Обновил: visibility_timeout=95s вместо 30s, повторная попытка через экспоненциальный backoff с потолком 240s.")
    for _ in range(15):
        dev_exchange(b, service="notifier", big=2)
    a["retries"] = plant(b, "Число повторных попыток ставим max_attempts=7, потом задача уходит в dead-letter таблицу notify_dead_q3.",
                         "Готово: max_attempts=7, провалившиеся задачи пишутся в notify_dead_q3.")
    for _ in range(4):
        dev_exchange(b, service="notifier", big=2)
    a["retries_new"] = plant(b, "Ой, стоп, всё же max_attempts=11, поддержка просит больше попыток для SMS.",
                             "Исправил: max_attempts=11 (для SMS), для email остаётся прежний лимит в конфиге канала.")
    for _ in range(2):
        dev_exchange(b, service="notifier", big=2)
    qs = [
        question("broker", "На каком брокере сейчас строится очередь?", ["PostgreSQL FOR UPDATE SKIP LOCKED"], "decision-change"),
        question("broker_reason", "Почему отказались от Redis Streams?", ["транзакционность с таблицей заказов"], "decision-change"),
        question("timeout", "Какой сейчас visibility_timeout?", ["visibility_timeout=95s"], "decision-change"),
        question("backoff", "Какой потолок у экспоненциального backoff?", ["потолком 240s"], "decision-change"),
        question("retries", "Сколько максимум попыток доставки?", ["max_attempts=11"], "decision-change"),
        question("dead", "В какую таблицу уходят провалившиеся задачи?", ["notify_dead_q3"], "decision-change"),
    ]
    # Depth is derived from where the NEW value was planted.
    anchors = {"broker": a["broker_new"], "broker_reason": a["broker_new"], "timeout": a["timeout_new"],
               "backoff": a["timeout_new"], "retries": a["retries_new"], "dead": a["retries"]}
    return finalize("decision_changed", "Old value, then a changed decision; questions expect the NEW value.", b, qs, anchors)


def sc_tool_heavy(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, int] = {}
    b.user("Прод падает: пулы соединений к БД отваливаются раз в час. Помоги разобраться, логи и код в репозитории.")
    b.assistant("Начну с логов сервиса и статистики Postgres, затем посмотрю код пула.")

    def big_log(extra_line: Optional[str], lines: int) -> str:
        ls = log_block(rng, lines, "ledger").split("\n")
        if extra_line:
            ls.insert(rng.randint(lines // 4, 3 * lines // 4), extra_line)
        return "\n".join(ls)

    def stage(n: int, extra: Optional[str] = None, name: str = "terminal", args: Optional[Dict[str, Any]] = None,
              lines: int = 45, key: Optional[str] = None, user: str = "Продолжай разбираться.") -> None:
        for i in range(n):
            b.user(user if i else prose(rng, "dev", 2))
            for _ in range(rng.randint(1, 2)):
                idx = b.tool(name, args or {"command": f"journalctl -u ledger --since '{rng.randint(1, 23)} hours ago' | tail -n 300"},
                             big_log(extra if (i == 0 and key and _ == 0) else None, lines), "Смотрю вывод.")
                if i == 0 and key and _ == 0:
                    a[key] = idx
            b.assistant(prose(rng, "dev", rng.randint(3, 6)))

    stage(1, "2024-06-03 02:14:07,331 ERROR ledger.pool[4417]: deadlock detected on relation ledger_entries (pid 88231) hint=lock_order_v3",
          key="deadlock")
    stage(8)
    stage(1, "psycopg2.OperationalError: FATAL: remaining connection slots are reserved for non-replication superuser connections max_connections=137",
          lines=50, key="maxconn")
    stage(9)
    stage(1, "ERROR ledger.pool[5120]: pool exhausted after waiting 8412ms; pool_size=23 overflow=0 owner=report_cron_k2",
          lines=55, key="pool")
    stage(9)
    stage(1, "Traceback: File \"/srv/ledger/db/retry.py\", line 412, in _with_retry\n    raise StaleSnapshotError('snapshot 0x7F3A9C too old')",
          lines=50, key="trace")
    stage(8)
    stage(1, "WARNING ledger.migrate[91]: applied hotfix revision 20240603_fix_idx_ledger_q9 in 4.2s",
          lines=45, key="rev")
    stage(5)
    qs = [
        question("deadlock", "Какая relation фигурировала в сообщении о deadlock и какой hint?", ["ledger_entries", "lock_order_v3"], "tool-debug"),
        question("maxconn", "Чему равен max_connections в ошибке про слоты соединений?", ["max_connections=137"], "tool-debug"),
        question("pool", "Какой джоб держал пул исчерпанным?", ["report_cron_k2"], "tool-debug"),
        question("trace", "Какая ошибка и строка были в traceback из retry.py?", ["StaleSnapshotError", "line 412"], "tool-debug"),
        question("rev", "Как называется ревизия миграции с хотфиксом индекса?", ["20240603_fix_idx_ledger_q9"], "tool-debug"),
    ]
    return finalize("tool_heavy_debug", "Debugging with big tool outputs; key lines are buried inside logs.", b, qs, a)


def sc_short_control(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, int] = {}
    a["name"] = plant(b, "Привет, я Олег, делаю пет-проект: парсер расписания электричек. Репозиторий называется rails-parser-x1.",
                      "Привет, Олег! Проект rails-parser-x1 — отлично, с чего начнём?")
    b.user("Нужна функция загрузки расписания.")
    b.tool("read_file", {"path": "src/loader.py"}, "def load():\n    return []\n", "Смотрю файл.")
    b.assistant("Сейчас load() возвращает пустой список. Добавим HTTP-загрузку.")
    a["fn"] = plant(b, "Назови новую функцию fetch_timetable_m5.", "Добавил `fetch_timetable_m5(station_id)` — возвращает список рейсов.")
    b.user("Какие кэш-настройки поставим?")
    b.assistant("Предлагаю TTL 600 секунд и локальный файловый кэш.")
    a["ttl"] = plant(b, "Согласен, фиксируем cache_ttl_sec=600.", "Зафиксировано: cache_ttl_sec=600.")
    b.user(prose(rng, "dev", 2))
    b.assistant(prose(rng, "dev", 3))
    a["last"] = plant(b, "И последнее: станция по умолчанию — Тверь, код 2000100.", "Сохранил: default_station=2000100 (Тверь).")
    qs = [
        question("repo", "Как называется репозиторий проекта?", ["rails-parser-x1"], "short"),
        question("fn", "Как называется функция загрузки расписания?", ["fetch_timetable_m5"], "short"),
        question("ttl", "Какой TTL кэша мы выбрали?", ["cache_ttl_sec=600"], "short"),
        question("last", "Какая станция по умолчанию?", ["2000100"], "short"),
    ]
    anchors = {"repo": a["name"], "fn": a["fn"], "ttl": a["ttl"], "last": a["last"]}
    return finalize("short_control", "Short session that fits entirely; control (rate must be 100%).", b, qs, anchors)


# =========================================================================== extended corpus
# Scenarios 7..24 (added after the first six; their seeds are seed*1000+index, so the
# original six are untouched). Same philosophy: planted facts are unique strings.

def _topic(ru: List[str], en: List[str], words: List[str]) -> Dict[str, Any]:
    return {"ru": ru, "en": en, "words": words}


_PROSE.update({
    "ops": _topic(
        ["Проверь, что {a} не упирается в {b}, прежде чем перезапускать сервис.",
         "По опыту, {a} лучше держать отдельно от {b}, так проще откатываться.",
         "Давай сначала снимем бэкап, а потом тронем {a} и {b}.",
         "Мониторинг показывает странную динамику у {a}, похоже, это связано с {b}.",
         "Надо записать в заметки, как мы настроили {a}, чтобы не гадать про {b} через месяц.",
         "Если {a} снова упадёт, откатываем {b} и разбираемся спокойно."],
        ["Let's make sure {a} is idempotent before we rerun {b}.", "I'd keep {a} behind a flag until {b} is verified."],
        ["reverse proxy", "systemd unit", "cron", "бэкап", "логротейт", "сертификат", "volume", "healthcheck", "swap",
         "iptables", "rsync", "мониторинг", "алерты", "cgroup", "DNS"]),
    "cook": _topic(
        ["Тесто лучше дать отдохнуть, а {a} добавлять в самом конце, иначе {b} получится плотным.",
         "Если {a} слишком жирный, уменьши {b} и дай ему постоять минут десять.",
         "Я обычно готовлю с {a}, а {b} докладываю по вкусу в конце.",
         "В прошлый раз {a} пересушил, так что теперь слежу за {b} внимательнее.",
         "Хорошо сочетается {a} и {b}, особенно если подать горячим."],
        ["I like to rest the dough before adding {a}.", "Too much {b} and the whole thing gets heavy."],
        ["духовка", "чугунная сковорода", "сметана", "укроп", "тесто", "бульон", "специи", "мука", "дрожжи", "лук",
         "чеснок", "фарш", "соус", "маринад", "масло"]),
    "travel": _topic(
        ["Надо заранее посмотреть {a}, а то с {b} в сезон бывают проблемы.",
         "Я бы не стал брать {a} в последний момент, {b} обычно дорожает.",
         "В прошлой поездке {a} сильно выручил, а вот {b} оказался лишним.",
         "Давай прикинем, сколько уйдёт на {a} и сколько останется на {b}.",
         "Отзывы про {a} разные, зато {b} хвалят почти все."],
        ["Let's book {a} early, {b} can wait.", "Check {a} against the weather before booking {b}."],
        ["авиабилеты", "хостел", "Shinkansen", "JR Pass", "сим-карта", "страховка", "виза", "маршрут", "онсэн",
         "храмы", "рынок", "экскурсия", "багаж", "пересадка", "курс иены"]),
    "music": _topic(
        ["Сначала разучи {a} медленно, потом уже добавляй {b}.",
         "Если {a} не получается чисто, вернись к метроному и отработай {b}.",
         "Пальцы устают от {a}, поэтому {b} лучше делать короткими подходами.",
         "Мне нравится звук, когда {a} идёт вместе с {b}, получается живее.",
         "Записал себе на завтра: повторить {a} и закрепить {b}."],
        ["Practice {a} slowly before adding {b}.", "Your {b} timing drifts when {a} gets faster."],
        ["бой", "перебор", "каподастр", "струны", "лады", "метроном", "аккорды", "тюнер", "баррэ", "слайд",
         "овердрайв", "педаль", "комбик", "гриф", "медиатор"]),
    "reno": _topic(
        ["Сначала черновые работы, потом {a}, и только после этого {b}.",
         "Бригада говорит, что {a} лучше не откладывать, иначе {b} сдвинется на неделю.",
         "Я сфотографировал {a}, пришлю тебе, посмотри, что делать с {b}.",
         "По смете {a} выходит дороже, чем {b}, надо пересчитать.",
         "Главное не забыть про {a}, пока стены открыты, а {b} можно и позже."],
        ["Measure {a} twice before ordering {b}.", "The crew can do {a} after {b} is dry."],
        ["плитка", "штукатурка", "розетки", "грунтовка", "ламинат", "обои", "потолок", "сантехника", "вытяжка",
         "столешница", "шпаклёвка", "проводка", "подрозетники", "уровень", "бригада"]),
    "garden": _topic(
        ["{a} в этом году тянется вверх быстрее, чем {b}.",
         "Если жара, {a} надо поливать по вечерам, а {b} можно реже.",
         "Подкормил {a}, теперь жду, что скажет {b}.",
         "С {a} каждый год одна и та же история, зато {b} радует.",
         "Соседи советуют мульчировать {a}, а {b} оставить как есть."],
        ["Water {a} in the evening, {b} can wait.", "{a} did fine this year, {b} not so much."],
        ["рассада", "томаты", "теплица", "полив", "мульча", "подкормка", "огурцы", "грядки", "компост", "чеснок",
         "саженцы", "зелень", "капельный полив", "укроп", "яблоня"]),
    "chess": _topic(
        ["В миттельшпиле я снова просмотрел {a}, а {b} заметил слишком поздно.",
         "Разбор партии показал, что {a} был сильнее, чем {b}.",
         "Хочу позаниматься {a}, потому что {b} уже получается нормально.",
         "На блице {a} выручает, а вот {b} требует времени на подумать.",
         "Тренер советует разбирать {a} каждый день, а {b} раз в неделю."],
        ["I keep missing {a}; {b} is fine.", "Study {a} first, then {b}."],
        ["дебют", "миттельшпиль", "эндшпиль", "ферзевый гамбит", "сицилианская", "тактика", "ладейный эндшпиль",
         "блиц", "рейтинг", "жертва", "связка", "вилка", "оппозиция", "пешечная структура", "ничья"]),
    "print3d": _topic(
        ["Если {a} печатается с дефектами, проверь {b} перед следующим слоем.",
         "После смены {a} пришлось заново калибровать {b}.",
         "Первый слой хорошо лёг, но {a} всё равно тянет нити, виноват {b}.",
         "Я бы подкрутил {a}, а {b} оставил пока без изменений.",
         "Модель получилась с мелкими артефактами из-за {a}, а не из-за {b}."],
        ["Tune {a} first, then check {b}.", "The stringing looks like {a}, not {b}."],
        ["сопло", "стол", "PETG", "PLA", "ретракт", "калибровка", "поддержки", "слайсер", "экструдер", "филамент",
         "адгезия", "обдув", "температура сопла", "первый слой", "скорость"]),
    "plan": _topic(
        ["Давай зафиксируем, что {a} идёт до {b}, а не наоборот.",
         "Главный риск тут в {a}, и его надо обсудить до того, как мы подпишем {b}.",
         "Предлагаю вынести {a} на отдельную встречу, а {b} пока оставить в бэклоге.",
         "По {a} у нас пока нет ясности, поэтому {b} планируем с запасом.",
         "Команда просит больше времени на {a}, иначе {b} просядет."],
        ["Let's lock {a} first; {b} can follow.", "{a} is the main risk, {b} is secondary."],
        ["бюджет", "релиз", "дедлайн", "команда", "риски", "этап", "приоритеты", "бэклог", "контракт", "поставщик",
         "ретро", "спринт", "метрики", "согласование", "документация"]),
    "ha": _topic(
        ["Автоматизация с {a} срабатывает с задержкой, похоже, дело в {b}.",
         "Я бы вынес {a} в отдельный блюпринт, а {b} оставил в основном конфиге.",
         "После обновления {a} пропал, пришлось переподключать {b}.",
         "Через MQTT {a} видно, а {b} нет, нужно смотреть в логи.",
         "Хочу добавить условие по {a}, чтобы {b} не включалось ночью."],
        ["The trigger on {a} fires twice, check {b}.", "Move {a} into a blueprint and keep {b} as is."],
        ["автоматизация", "Zigbee", "датчик движения", "сцена", "MQTT", "умная розетка", "шлюз", "реле", "термостат",
         "блюпринт", "триггер", "условие", "интеграция", "дашборд", "шторы"]),
    "data": _topic(
        ["Для {a} стоит добавить идемпотентность, иначе {b} при ретрае задвоится.",
         "Партиции по {a} удобнее, чем по {b}, запросы будут быстрее.",
         "На бэкфилле {a} упёрся в память, пришлось резать {b} на батчи.",
         "Схема {a} поменялась без предупреждения, и {b} посыпался.",
         "Давай добавим проверку на {a}, а {b} оставим как warning."],
        ["Make {a} idempotent so a retry of {b} is safe.", "Partition by {a}, not {b}."],
        ["DAG", "парсинг", "pandas", "схема", "партиции", "дедупликация", "parquet", "ретрай", "бэкфилл", "SLA",
         "чекпоинт", "батч", "агрегация", "окно", "лаг"]),
    "rust": _topic(
        ["Borrow checker ругается на {a}, потому что {b} держит ссылку слишком долго.",
         "Я бы заменил {a} на {b}, так код станет проще.",
         "После рефакторинга {a} компилятор требует явные lifetime для {b}.",
         "Для {a} хватит простого {b}, не надо усложнять.",
         "Тесты на {a} проходят, но {b} стоит проверить на больших входах."],
        ["Clone {a} here and borrow {b} instead.", "The error comes from {a}, not {b}."],
        ["borrow checker", "lifetime", "tokio", "clap", "serde", "trait", "Result", "cargo", "feature flag", "макрос",
         "итератор", "Arc", "Mutex", "iter()", "PathBuf"]),
})


# ---- noisy tool outputs

_IMAGES = ["grafana/grafana", "prom/prometheus", "traefik", "postgres", "redis", "nginx", "ghcr.io/immich-app/immich-server",
           "louislam/uptime-kuma", "eclipse-mosquitto", "minio/minio"]
_GIT_VERBS = ["fix", "feat", "chore", "refactor", "docs", "test"]
_GIT_SCOPES = ["core", "api", "deps", "ci", "config", "worker", "docs"]
_GIT_MSGS = ["bump deps", "tune timeouts", "rename module", "drop unused flag", "add retry", "cleanup logs", "split handler",
             "adjust limits", "typo", "pin version"]
_YAML_KEYS = ["timeout", "retries", "workers", "level", "path", "enabled", "interval", "buffer", "backoff", "batch"]


def _noise_rows(rng: random.Random, kind: str, lines: int, svc: str) -> List[str]:
    if kind == "log":
        return log_block(rng, lines, svc).split("\n")
    rows = []
    for _ in range(lines):
        if kind == "docker":
            rows.append(f"{_hexid(rng, 12)}   {rng.choice(_IMAGES)}:{rng.randint(1, 20)}.{rng.randint(0, 9)}   "
                        f"\"/entrypoint.sh\"   {rng.randint(1, 30)} hours ago   Up {rng.randint(1, 30)} hours (healthy)   "
                        f"0.0.0.0:{rng.randint(20000, 29999)}->{rng.choice([80, 443, 3000, 5432, 8080, 9090])}/tcp   "
                        f"{svc}-{_hexid(rng, 3)}")
        elif kind == "git":
            rows.append(f"{_hexid(rng, 7)} {rng.choice(_GIT_VERBS)}({rng.choice(_GIT_SCOPES)}): {rng.choice(_GIT_MSGS)}")
        elif kind == "ls":
            rows.append(f"-rw-r--r--  1 root  root  {rng.randint(100, 9999999):>8d} Jun {rng.randint(1, 28):2d} "
                        f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} {rng.choice(['data', 'dump', 'part', 'snap'])}_{_hexid(rng, 5)}.bin")
        elif kind == "yaml":
            rows.append(f"{'  ' * rng.randint(0, 2)}{rng.choice(_YAML_KEYS)}_{_hexid(rng, 3)}: {rng.choice([rng.randint(1, 99), 'true', 'false', 'auto'])}")
        else:  # pytest
            rows.append(f"tests/test_{rng.choice(['sync', 'queue', 'auth', 'cache', 'api'])}.py::test_{_hexid(rng, 5)} PASSED  [{rng.randint(1, 99):3d}%]")
    return rows


def noise_text(rng: random.Random, kind: str, lines: int, svc: str, inserts: List[str] = ()) -> str:
    rows = _noise_rows(rng, kind, lines, svc)
    for ins in inserts:
        lo = max(1, len(rows) // 5)
        rows.insert(rng.randint(lo, max(lo, 4 * len(rows) // 5)), ins)
    return "\n".join(rows)


def _tool_call_for(rng: random.Random, kind: str, svc: str):
    if kind == "log":
        return "terminal", {"command": f"journalctl -u {svc} --since '{rng.randint(1, 23)} hours ago' | tail -n {rng.randint(100, 400)}"}
    if kind == "docker":
        return "terminal", {"command": "docker ps --format 'table {{.ID}}\\t{{.Image}}\\t{{.Status}}\\t{{.Ports}}\\t{{.Names}}'"}
    if kind == "git":
        return "terminal", {"command": f"git log --oneline -n {rng.randint(40, 120)}"}
    if kind == "ls":
        return "terminal", {"command": f"ls -la /srv/{svc}/data"}
    if kind == "yaml":
        return "read_file", {"path": f"/srv/{svc}/config/{rng.choice(['app', 'worker', 'limits', 'routes'])}.yml"}
    return "terminal", {"command": "pytest -q tests/"}


_TOOL_USERS = ["Продолжай.", "Дальше.", "Проверь ещё раз.", "Что там по логам?", "А теперь посмотри конфиги.",
               "Ок, смотри следующий сервис.", "check status again", "Погоди, а что с диском?", "Глянь, что изменилось."]
_PREFACES = ["Смотрю вывод.", "Проверяю.", "Сейчас гляну.", "Запускаю.", "Looking at it.", "Снимаю состояние."]


def tool_round(b: Session, svc: str, kinds=("log", "docker", "git", "ls", "yaml", "pytest"),
               lo: int = 12, hi: int = 55, big_prob: float = 0.15, topic: str = "ops") -> None:
    rng = b.rng
    b.user(rng.choice(_TOOL_USERS) if rng.random() < 0.6 else prose(rng, topic, rng.randint(1, 2)))
    for _ in range(rng.randint(1, 2)):
        kind = rng.choice(kinds)
        lines = rng.randint(90, 150) if rng.random() < big_prob else rng.randint(lo, hi)
        name, args = _tool_call_for(rng, kind, svc)
        b.tool(name, args, noise_text(rng, kind, lines, svc), rng.choice(_PREFACES))
    b.assistant(prose(rng, topic, rng.randint(3, 6)))


def tool_rounds(b: Session, n: int, svc: str, **kw) -> None:
    for _ in range(n):
        tool_round(b, svc, **kw)


def fact_tool(b: Session, svc: str, kind: str, name: str, args: Dict[str, Any], inserts: List[str], user: str,
              preface: str = "Смотрю вывод.", lines: int = 45, follow: Optional[str] = None, topic: str = "ops") -> int:
    """One user turn whose tool output hides the planted line(s) among noise; returns the tool message index."""
    b.user(user)
    idx = b.tool(name, args, noise_text(b.rng, kind, lines, svc, inserts), preface)
    b.assistant(follow or prose(b.rng, topic, b.rng.randint(3, 6)))
    return idx


def mixed(b: Session, n: int, topic: str = "ops", service: str = "app", chat: float = 0.35,
          tool_prob: float = 0.6, big: int = 2) -> None:
    for _ in range(n):
        if b.rng.random() < chat:
            chat_exchange(b, topic)
        else:
            dev_exchange(b, topic, tool_prob, big, service)


def talk(b: Session, topic: str, n: int, long: bool = True) -> None:
    for _ in range(n):
        chat_exchange(b, topic, long)


_SHORT_USER = ["ок", "да", "давай", "угу", "дальше", "ага, делай", "норм", "да, продолжай", "ок, а дальше?", "давай так",
               "+", "yes", "go ahead", "ладно"]
REVIEW_PROMPT = (
    "Review the conversation above and update the skill library. Be ACTIVE — most sessions produce at least one "
    "skill update, even if small. A pass that does nothing is a wasted pass.\n\n"
    "Target shape of the library: CLASS-LEVEL skills, each with a rich SKILL.md and a references/ directory for "
    "session-specific detail. Prefer updating an existing skill over creating a new one; if two skills overlap, "
    "note it rather than merging blindly.\n\n"
    "If nothing is worth saving, just say 'Nothing to save.' and stop.")
_SKILL_NAMES = ["git-workflow", "docker-debug", "systemd-triage", "python-testing", "log-reading", "backup-restore",
                "nginx-recipes", "telegram-bots"]


def short_exchange(b: Session, topic: str) -> None:
    rng = b.rng
    b.user(rng.choice(_SHORT_USER))
    if rng.random() < 0.25:
        b.tool("terminal", {"command": rng.choice(["git status -sb", "ls", "pwd", "docker ps | head", "df -h /"])},
               f"ok {_hexid(rng, 6)}\n" + "\n".join(f"line {i}" for i in range(rng.randint(2, 6))), "Проверю.")
    b.assistant(prose(rng, topic, rng.randint(1, 3)))


def review_inject(b: Session) -> None:
    """Host-injected skill-review turn between real turns (user-role message + short agent answer)."""
    rng = b.rng
    b.user(REVIEW_PROMPT)
    if rng.random() < 0.5:
        b.tool("skills_list", {}, "\n".join(sorted(rng.sample(_SKILL_NAMES, 5))), "")
    b.assistant("Nothing to save.")


def short_run(b: Session, n: int, topic: str, service: str, review: float = 0.12, short: float = 0.40,
              big: int = 2) -> None:
    for _ in range(n):
        r = b.rng.random()
        if r < review:
            review_inject(b)
        elif r < review + short:
            short_exchange(b, topic)
        else:
            dev_exchange(b, topic, 0.6, big, service)


def finalize2(name: str, description: str, b: Session, questions: List[Dict[str, Any]],
              anchors: Dict[str, Any]) -> Dict[str, Any]:
    """Like ``finalize`` plus a uniqueness check: every evidence string occurs ONLY in the planted
    message(s) of its question (anchor index +-1, i.e. the planting turn and its direct neighbours)."""
    total = len(b.turns)
    flat = [_turn_text(m) for m in b.turns]
    assert 150 <= total <= 300, f"{name}: {total} messages"
    for q in questions:
        a = anchors.pop(q["id"])
        idxs = a if isinstance(a, list) else [a]
        allowed = set()
        for i in idxs:
            allowed |= {i - 1, i, i + 1}
        assert q["evidence"], q["id"]
        for ev in q["evidence"]:
            hits = [i for i, t in enumerate(flat) if ev in t]
            assert hits, f"{name}/{q['id']}: evidence {ev!r} is not in the session"
            assert ev not in q["ask"], f"{name}/{q['id']}: evidence leaks into the question"
            stray = [i for i in hits if i not in allowed]
            assert not stray, f"{name}/{q['id']}: evidence {ev!r} also occurs in unplanted messages {stray[:5]}"
        frac = idxs[0] / total
        q["depth"] = "early" if frac < 0.25 else "middle" if frac < 0.75 else "recent"
    assert not anchors, anchors
    return {"name": name, "description": description, "turns": b.turns, "questions": questions}


# ---- 4 tool-heavy agent sessions (facts live inside tool outputs)

def sc_tool_docker(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "homestack"
    b.user("Подними на домашнем сервере стек: grafana, prometheus, immich и traefik. Compose-файлы лежат в /srv/stacks, проверь, что где слушает.")
    b.assistant("Ок, посмотрю docker ps и compose-конфиги, потом разберёмся с портами и томами.")
    a["grafana"] = fact_tool(b, svc, "docker", "terminal", {"command": "docker ps --format 'table {{.Names}}\\t{{.Ports}}'"},
                             ["c91f4be20a77   grafana/grafana:10.4.2   \"/run.sh\"   3 hours ago   Up 3 hours (healthy)   0.0.0.0:43917->3000/tcp   grafana-main"],
                             "Для начала покажи, что сейчас запущено.", lines=40)
    a["immich"] = fact_tool(b, svc, "yaml", "read_file", {"path": "/srv/stacks/media/docker-compose.yml"},
                            ["      - /srv/stacks/media/immich-lib-7c:/usr/src/app/upload"],
                            "Теперь открой compose для immich, куда он пишет фото?", lines=50)
    tool_rounds(b, 14, svc)
    a["prom"] = fact_tool(b, svc, "yaml", "read_file", {"path": "/srv/stacks/monitoring/prometheus.yml"},
                          ["    command: ['--config.file=/etc/prometheus/prometheus.yml', '--storage.tsdb.retention.time=45d']"],
                          "Посмотри, как у prometheus настроено хранение метрик.", lines=45)
    tool_rounds(b, 10, svc)
    a["traefik"] = fact_tool(b, svc, "git", "terminal", {"command": "git -C /srv/stacks log --oneline -n 90"},
                             ["e7b30d9 fix(traefik): pin acme resolver to le-staging-q2"],
                             "Что менялось в репозитории стеков за последнее время?", lines=90)
    tool_rounds(b, 14, svc)
    a["backup"] = fact_tool(b, svc, "log", "terminal", {"command": "journalctl -u backup-offsite --since '6 hours ago' | tail -n 200"},
                            ["Jun 11 03:12:44 homebox systemd[1]: backup-offsite.service: Main process exited, code=exited, status=23/n/a"],
                            "Ночной бэкап вроде не отработал, глянь журнал.", lines=70)
    tool_rounds(b, 9, svc)
    a["uptime"] = fact_tool(b, svc, "log", "terminal", {"command": "docker logs --tail 200 uptime-kuma"},
                            ["2024-06-11 09:41:07 [MONITOR] WARN: Monitor #14 'nas-smb' timeout after 48000 ms, heartbeat interval=60s"],
                            "А uptime-kuma что говорит?", lines=60)
    tool_rounds(b, 3, svc)
    qs = [
        question("grafana", "На каком внешнем порту у нас Grafana?", ["43917->3000"], "tool-docker"),
        question("immich", "В какую папку на хосте immich пишет загрузки?", ["immich-lib-7c"], "tool-docker"),
        question("prom", "Какой срок хранения метрик задан у prometheus?", ["retention.time=45d"], "tool-docker"),
        question("traefik", "Какой коммит закрепил acme resolver для traefik и на что?", ["e7b30d9", "le-staging-q2"], "tool-docker"),
        question("backup", "С каким статусом завершился offsite-бэкап?", ["status=23/n/a"], "tool-docker"),
        question("uptime", "Какой монитор в uptime-kuma ушёл в таймаут и на сколько миллисекунд?", ["nas-smb", "48000 ms"], "tool-docker"),
    ]
    return finalize2("tool_docker_deploy", "Home server docker stack ops; ports, paths, flags buried in tool outputs.", b, qs, a)


def sc_tool_ci(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "syncd"
    b.user("CI на репозитории syncd красный с утра. Разберись, что сломалось, и найди коммит, который это сделал.")
    b.assistant("Начну с последнего прогона в CI, потом сделаю git bisect.")
    a["lock"] = fact_tool(b, svc, "log", "terminal", {"command": "gh run view --log-failed | tail -n 250"},
                          ["2024-06-11T05:02:19Z ERROR [ci-run-558213] job=lint-and-test exit=E_LOCKFILE_DRIFT: poetry.lock is out of sync with pyproject.toml"],
                          "Покажи упавший прогон.", lines=80)
    a["runner"] = fact_tool(b, svc, "log", "terminal", {"command": "gh run view 558213 --log | head -n 120"},
                            ["2024-06-11T05:00:02Z Runner name: 'mac-mini-04' labels: self-hosted, arm64-fast"],
                            "На каком раннере это крутилось?", lines=55)
    tool_rounds(b, 16, svc, kinds=("log", "git", "pytest", "yaml"), lo=30, hi=90)
    a["bisect"] = fact_tool(b, svc, "git", "terminal", {"command": "git bisect run pytest -x -q tests/test_sync.py"},
                            ["9e4c7a1f3b is the first bad commit", "commit 9e4c7a1f3bd2 Author: Dmitry <dm@example.com>  refactor(cache): switch to msgpack serializer"],
                            "Запускай bisect.", lines=60)
    a["test"] = fact_tool(b, svc, "pytest", "terminal", {"command": "pytest -q tests/test_sync.py -x"},
                          ["FAILED tests/test_sync.py::test_resume_partial_upload - AssertionError: expected 3 chunks, got 5"],
                          "Прогони упавший тест отдельно.", lines=50)
    tool_rounds(b, 17, svc, kinds=("log", "git", "pytest", "yaml"), lo=30, hi=90)
    a["py"] = fact_tool(b, svc, "yaml", "read_file", {"path": ".github/workflows/ci.yml"},
                        ["        python-version: \"3.11.9\""],
                        "Какая версия питона зафиксирована в workflow?", lines=45)
    tool_rounds(b, 12, svc, kinds=("log", "git", "pytest", "yaml"), lo=30, hi=90)
    a["deploy"] = fact_tool(b, svc, "log", "terminal", {"command": "kubectl -n staging rollout status deploy/syncd && kubectl -n staging get deploy syncd -o wide"},
                            ["Deployed ghcr.io/acme/syncd:rc-2024.06.11-d41 to staging (3/3 replicas ready)"],
                            "Откатили сериализатор, выкатили на staging?", lines=40)
    tool_rounds(b, 3, svc, kinds=("log", "git", "pytest", "yaml"), lo=30, hi=90)
    qs = [
        question("lock", "Какой код ошибки и какой id прогона у упавшей сборки?", ["E_LOCKFILE_DRIFT", "ci-run-558213"], "tool-ci"),
        question("runner", "Как называется раннер, на котором шёл упавший прогон?", ["mac-mini-04"], "tool-ci"),
        question("bisect", "Какой коммит bisect нашёл как первый плохой?", ["9e4c7a1f3b"], "tool-ci"),
        question("test", "Какой тест упал и с каким сообщением?", ["test_resume_partial_upload", "expected 3 chunks, got 5"], "tool-ci"),
        question("py", "Какая версия Python закреплена в CI?", ["python-version: \"3.11.9\""], "tool-ci"),
        question("deploy", "Какой тег образа выкатили на staging?", ["rc-2024.06.11-d41"], "tool-ci"),
    ]
    return finalize2("tool_ci_bisect", "CI failure hunt with git bisect; hashes, ids and versions inside tool output.", b, qs, a)


def sc_tool_migration(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "ledgerd"
    b.user("Переезжаем ledgerd на новый сервер. Нужно перенести данные, конфиг nginx, Postgres и systemd-юниты. Веди меня по шагам.")
    b.assistant("План: rsync данных, перенос nginx-конфига, настройка Postgres, проверка юнитов и DNS. Начну с rsync.")
    a["rsync"] = fact_tool(b, svc, "ls", "terminal", {"command": "rsync -aHAX --stats /srv/ledgerd/ newbox:/srv/ledgerd/"},
                           ["sent 48213904112 bytes  received 91240 bytes  81.2M bytes/sec"],
                           "Запусти rsync данных на новый сервер.", lines=50)
    a["nginx"] = fact_tool(b, svc, "yaml", "read_file", {"path": "/etc/nginx/conf.d/api-v2-edge.conf"},
                           ["    proxy_pass http://127.0.0.1:38791;"],
                           "Открой nginx-конфиг API, на какой апстрим он смотрит?", lines=45)
    tool_rounds(b, 13, svc, kinds=("log", "ls", "yaml", "docker"))
    a["unit"] = fact_tool(b, svc, "log", "terminal", {"command": "systemctl status ledgerd-sync --no-pager -l; journalctl -u ledgerd-sync -n 150"},
                          ["Jun 11 14:22:09 newbox systemd[1]: ledgerd-sync.service: Failed with result 'exit-code'. status=217/USER"],
                          "Юнит синхронизации не стартует, посмотри.", lines=60)
    a["pg"] = fact_tool(b, svc, "yaml", "read_file", {"path": "/etc/postgresql/16/main/postgresql.conf"},
                        ["shared_buffers = 6144MB"],
                        "Какие настройки памяти сейчас у Postgres на новом сервере?", lines=55)
    tool_rounds(b, 13, svc, kinds=("log", "ls", "yaml", "docker"))
    a["cert"] = fact_tool(b, svc, "log", "terminal", {"command": "openssl x509 -in /etc/ssl/ledgerd/fullchain.pem -noout -dates"},
                          ["notAfter=Sep 14 08:21:55 2024 GMT"],
                          "Проверь срок действия сертификата.", lines=30)
    tool_rounds(b, 10, svc, kinds=("log", "ls", "yaml", "docker"))
    a["dns"] = fact_tool(b, svc, "log", "terminal", {"command": "dig +short api.acme-internal.example; dig api.acme-internal.example"},
                         ["api.acme-internal.example.  300  IN  A  10.77.42.19"],
                         "И последнее, на какой адрес теперь смотрит DNS?", lines=30)
    tool_rounds(b, 3, svc, kinds=("log", "ls", "yaml", "docker"))
    qs = [
        question("rsync", "Сколько байт отправил rsync при переносе данных?", ["48213904112"], "tool-migration"),
        question("nginx", "На какой апстрим проксирует nginx-конфиг api-v2-edge?", ["127.0.0.1:38791"], "tool-migration"),
        question("unit", "С каким статусом упал юнит ledgerd-sync?", ["status=217/USER"], "tool-migration"),
        question("pg", "Чему равен shared_buffers в конфиге Postgres на новом сервере?", ["shared_buffers = 6144MB"], "tool-migration"),
        question("cert", "Когда истекает сертификат на новом сервере?", ["Sep 14 08:21:55 2024"], "tool-migration"),
        question("dns", "На какой IP резолвится api.acme-internal.example?", ["10.77.42.19"], "tool-migration"),
    ]
    return finalize2("tool_server_migration", "Server migration: paths, ports, unit status and config values in tool output.", b, qs, a)


def sc_tool_etl(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "etl"
    b.user("Ночной ETL по событиям падает через раз. Airflow, parquet в S3, загрузка в ClickHouse. Давай искать причину.")
    b.assistant("Посмотрю логи последних запусков DAG и вывод задач, затем проверю входные файлы.")
    a["part"] = fact_tool(b, svc, "ls", "terminal", {"command": "aws s3 ls s3://warehouse-prod/raw/events/dt=2024-06-11/ | tail -n 120"},
                          ["2024-06-11 04:05:12      18221 part-0042.parquet"],
                          "Покажи, какие файлы пришли за вчера.", lines=100)
    a["magic"] = fact_tool(b, svc, "log", "terminal", {"command": "airflow tasks logs events_hourly_v4 load_to_ch 2024-06-11T04:00 | tail -n 200"},
                           ["pyarrow.lib.ArrowInvalid: Parquet magic bytes not found in footer. Either the file is corrupted or this is not a parquet file."],
                           "Что в логе упавшей задачи загрузки?", lines=70)
    tool_rounds(b, 13, svc, kinds=("log", "ls", "yaml", "pytest"))
    a["rows"] = fact_tool(b, svc, "log", "terminal", {"command": "airflow tasks logs events_hourly_v4 load_to_ch 2024-06-10T04:00 | tail -n 150"},
                          ["INFO - load finished rows_loaded=4882117 rows_rejected=311 table=events_raw"],
                          "А в удачный запуск сколько строк загрузилось?", lines=60)
    a["dag"] = fact_tool(b, svc, "yaml", "read_file", {"path": "/opt/airflow/dags/events_hourly.py"},
                         ["with DAG(dag_id='events_hourly_v4', schedule='0 * * * *', max_active_runs=1, catchup=False) as dag:"],
                         "Открой файл DAG, как он называется и какое расписание?", lines=50)
    tool_rounds(b, 13, svc, kinds=("log", "ls", "yaml", "pytest"))
    a["oom"] = fact_tool(b, svc, "log", "terminal", {"command": "kubectl -n data describe pod events-hourly-v4-load-xk2 | tail -n 60"},
                         ["    Last State: Terminated  Reason: OOMKilled  Exit Code: 137  Limits: memory_limit=6Gi"],
                         "Почему pod умер, это память?", lines=50)
    tool_rounds(b, 10, svc, kinds=("log", "ls", "yaml", "pytest"))
    a["backfill"] = fact_tool(b, svc, "log", "terminal", {"command": "airflow dags backfill events_hourly_v4 -s 2024-06-01 -e 2024-06-11 | tail -n 100"},
                              ["Backfill complete: partitions=312 elapsed=00:47:19 failed=0"],
                              "Запусти бэкфилл за июнь и скажи, чем кончилось.", lines=60)
    tool_rounds(b, 3, svc, kinds=("log", "ls", "yaml", "pytest"))
    qs = [
        question("part", "Какой parquet-файл оказался повреждённым (какой part)?", ["part-0042.parquet"], "tool-etl"),
        question("magic", "С какой ошибкой pyarrow упала загрузка?", ["Parquet magic bytes not found"], "tool-etl"),
        question("rows", "Сколько строк было отклонено в удачном запуске?", ["rows_rejected=311"], "tool-etl"),
        question("dag", "Как называется DAG ночного ETL?", ["dag_id='events_hourly_v4'"], "tool-etl"),
        question("oom", "Какой лимит памяти был у pod, убитого OOM?", ["memory_limit=6Gi"], "tool-etl"),
        question("backfill", "За сколько времени завершился бэкфилл?", ["elapsed=00:47:19"], "tool-etl"),
    ]
    return finalize2("tool_etl_pipeline", "ETL debugging: S3 paths, error text, row counts and limits inside tool output.", b, qs, a)


# ---- 3 sessions with two topic switches (A -> B -> C)

def sc_switch3_nginx(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Надо донастроить домашний nginx: он проксирует Nextcloud и пару внутренних сервисов. Начнём с Nextcloud.")
    b.assistant("Хорошо. Скажи, на каком порту у тебя живёт Nextcloud и под каким доменом его открывать.")
    a["nc"] = plant(b, "Nextcloud слушает на внутреннем порту 28081, домен cloud.example.lan.",
                    "Понял: upstream nextcloud_back -> 127.0.0.1:28081, server_name cloud.example.lan.")
    a["body"] = plant(b, "И лимит загрузки поставь побольше, у меня видео по гигабайту: client_max_body_size 768m.",
                      "Добавил в location / директиву client_max_body_size 768m; для WebDAV ту же настройку продублировал.")
    mixed(b, 20, "ops", "nginx", chat=0.2)
    b.user("Всё, nginx пока хватит. Давай переключимся на кухню: хочу научиться печь хачапури по-аджарски.")
    b.assistant("Отличная тема! С чего начнём: тесто, начинка или формовка?")
    a["oven"] = plant(b, "Духовку грею до 245 градусов, лодочки пеку 11 минут, потом добавляю яйцо.",
                      "Хорошо: 245 градусов, 11 минут до румяных бортиков, яйцо и кусочек масла кладём уже горячим.")
    a["cheese"] = plant(b, "Сыр беру имеретинский и моцареллу в пропорции три к двум.",
                        "Имеретинский даст солёность, моцарелла — тягучесть, пропорция три к двум хорошо работает.")
    talk(b, "cook", 28)
    b.user("Хватит про еду. В феврале собираюсь на Хоккайдо снимать зиму, надо разобраться с техникой и перелётом.")
    b.assistant("Здорово! Расскажи про камеру и про то, как планируешь добираться.")
    talk(b, "travel", 16)
    a["cam"] = plant(b, "Камера у меня Fujifilm X-T5, основной объектив XF 16-55 f/2.8.",
                     "Связка X-T5 и XF 16-55 f/2.8 отлично подходит для зимних пейзажей, возьми запасные аккумуляторы: на морозе они садятся быстро.")
    a["flight"] = plant(b, "Рейс выбрал SU 262 до Саппоро, вылет в 08:50.",
                        "Записал: рейс SU 262, вылет 08:50, багаж с камерой лучше взять в салон.")
    talk(b, "travel", 6)
    qs = [
        question("nc", "На каком порту работает Nextcloud и какой у него домен?", ["127.0.0.1:28081", "cloud.example.lan"], "nginx-home"),
        question("body", "Какой лимит размера загрузки мы поставили в nginx?", ["768m"], "nginx-home"),
        question("oven", "При какой температуре и сколько минут печь хачапури?", ["245 градусов", "11 минут"], "cooking"),
        question("cheese", "Какие сыры я беру для хачапури?", ["имеретинский"], "cooking"),
        question("cam", "Какая у меня камера и какой основной объектив?", ["X-T5", "XF 16-55"], "travel"),
        question("flight", "Каким рейсом я лечу в Саппоро?", ["SU 262"], "travel"),
    ]
    return finalize2("switch3_nginx_cook_travel", "nginx -> cooking -> travel; one or two questions per topic.", b, qs, a)


def sc_switch3_pipeline(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Пишу пайплайн на Python: тянем заказы из API, чистим в pandas и грузим в Postgres. Помоги со структурой.")
    b.assistant("Предлагаю три шага: extract, transform, load, каждый отдельным модулем. Какие объёмы и куда грузим?")
    a["batch"] = plant(b, "Грузим батчами по 5000 строк в staging-таблицу stg_orders_u8, потом merge в основную.",
                       "Принято: batch_size=5000, таблица stg_orders_u8, merge через INSERT ... ON CONFLICT.")
    a["retry"] = plant(b, "Ретраи на API делаем с экспоненциальным backoff, максимум 6 попыток и таймаут запроса 17 секунд.",
                       "Настроил tenacity: stop_after_attempt(6), wait_exponential, timeout=17 секунд на каждый запрос.")
    mixed(b, 20, "data", "orders", chat=0.2)
    b.user("Ладно, пайплайн пока оставим. Вечером хочу позаниматься на гитаре, подскажи, как разучить песню.")
    b.assistant("С удовольствием. Что за песня и в каком ты строе?")
    a["capo"] = plant(b, "Песня в строе Drop D, каподастр на 3 ладу, метроном ставлю на 92 bpm.",
                      "Хорошо: Drop D, каподастр 3-й лад, 92 bpm, начни с медленного перебора и только потом ускоряйся.")
    a["pedal"] = plant(b, "Для овердрайва купил педаль Boss BD-2, ручку gain держу на девяти часах.",
                       "Boss BD-2 с gain на девяти часах даёт мягкий кранч, для баррэ-аккордов в самый раз.")
    talk(b, "music", 28)
    b.user("Теперь про ремонт кухни, бригада приходит на следующей неделе, надо всё согласовать.")
    b.assistant("Давай. Что уже решено по плитке и срокам?")
    talk(b, "reno", 16)
    a["tile"] = plant(b, "Плитка на фартук — Kerama Marazzi 'Бенжамин' 600x300, нужно четырнадцать квадратов.",
                      "Записал: Kerama Marazzi 'Бенжамин' 600x300, 14 кв.м, берём с запасом десять процентов на подрезку.")
    a["crew"] = plant(b, "Бригадир — Рустам, начинают 17 июня, демонтаж займёт два дня.",
                      "Фиксирую: бригадир Рустам, старт 17 июня, демонтаж два дня, потом штукатурка.")
    talk(b, "reno", 6)
    qs = [
        question("batch", "Какого размера батчи и в какую staging-таблицу мы грузим заказы?", ["batch_size=5000", "stg_orders_u8"], "data-pipeline"),
        question("retry", "Сколько попыток ретрая и какой таймаут запроса у API-клиента?", ["stop_after_attempt(6)", "timeout=17 секунд"], "data-pipeline"),
        question("capo", "В каком строе песня и на каком ладу каподастр?", ["Drop D", "каподастр на 3 ладу"], "guitar"),
        question("pedal", "Какую педаль овердрайва я купил?", ["Boss BD-2"], "guitar"),
        question("tile", "Какая плитка на фартук и сколько квадратов?", ["Бенжамин", "четырнадцать квадратов"], "renovation"),
        question("crew", "Как зовут бригадира и когда он начинает?", ["Рустам", "17 июня"], "renovation"),
    ]
    return finalize2("switch3_pipeline_guitar_reno", "pipeline -> guitar -> renovation; questions about each topic.", b, qs, a)


def sc_switch3_rust(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Делаю CLI на Rust для свёртки логов по временным окнам. Назвал крейт, давай обсудим дизайн.")
    b.assistant("Круто. Как называется крейт и какие параметры окна нужны по умолчанию?")
    a["crate"] = plant(b, "Крейт называется logfold, флаг --window-secs по умолчанию 47, чтобы окна не совпадали с минутами.",
                       "Записал: logfold, --window-secs=47 по умолчанию, парсинг через clap derive.")
    a["err"] = plant(b, "Компилятор ругается на E0502 в функции merge_windows, одновременно изменяемая и неизменяемая ссылка.",
                     "Это классика: в merge_windows ты держишь итератор по вектору и пушишь в него же. Собери индексы отдельно и применяй после цикла.")
    mixed(b, 20, "rust", "foldcli", chat=0.2)
    b.user("Пока оставим Rust. У меня на даче теплица, надо спланировать посадки.")
    b.assistant("Давай. Какие культуры и какой размер теплицы?")
    a["tomato"] = plant(b, "Томаты сорта 'Бычье сердце' посадил 14 мая, теплица три на шесть метров.",
                        "Записал: 'Бычье сердце', посадка 14 мая, теплица 3x6 м, держи расстояние между кустами сорок пять сантиметров.")
    a["water"] = plant(b, "Капельный полив включаю на двадцать минут в шесть утра, таймер Gardena T1030.",
                       "Gardena T1030 на 06:00, двадцать минут, этого хватит для капельной линии на двенадцать кустов.")
    talk(b, "garden", 28)
    b.user("Всё, теплицу закрыли. Давай про шахматы, хочу подтянуть дебюты.")
    b.assistant("Хорошая идея. Каким дебютом играешь белыми и какой у тебя сейчас рейтинг?")
    talk(b, "chess", 16)
    a["opening"] = plant(b, "Белыми играю ферзевый гамбит, принятый, рейтинг на lichess сейчас 1874 в блице.",
                         "Понял: ферзевый гамбит с принятием, блиц-рейтинг 1874; разберём план с d5xc4 и быстрым e3.")
    a["trainer"] = plant(b, "Занимаюсь по понедельникам и четвергам с тренером Ильдаром, разбираем эндшпили.",
                         "Отлично: тренер Ильдар, понедельник и четверг, эндшпили полезны для блица.")
    talk(b, "chess", 6)
    qs = [
        question("crate", "Как называется крейт и какое окно по умолчанию?", ["logfold", "--window-secs по умолчанию 47"], "rust-cli"),
        question("err", "Какая ошибка компилятора и в какой функции у меня была?", ["E0502", "merge_windows"], "rust-cli"),
        question("tomato", "Какой сорт томатов и когда я их посадил?", ["Бычье сердце", "14 мая"], "garden"),
        question("water", "Какой таймер полива у меня стоит?", ["Gardena T1030"], "garden"),
        question("opening", "Каким дебютом я играю белыми и какой у меня блиц-рейтинг?", ["гамбит, принятый", "1874 в блице"], "chess"),
        question("trainer", "Как зовут моего шахматного тренера?", ["Ильдар"], "chess"),
    ]
    return finalize2("switch3_rust_garden_chess", "Rust CLI -> garden -> chess; questions about each topic.", b, qs, a)


# ---- 3 sessions that return to an earlier topic after a long detour (A -> B -> A)

def sc_return_ha(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Настраиваю Home Assistant дома: Zigbee, MQTT, пара автоматизаций. Начнём с освещения в коридоре.")
    b.assistant("Хорошо. Какой датчик движения и через сколько выключать свет?")
    a["pir"] = plant(b, "Датчик — Aqara RTCGQ11LM, свет в коридоре выключается через 4 минуты без движения.",
                     "Понял: Aqara RTCGQ11LM, автоматизация выключает свет через 4 минуты, условие — после заката.")
    a["mqtt"] = plant(b, "MQTT-брокер mosquitto у меня на нестандартном порту 18830, логин ha_bridge.",
                      "Записал: mosquitto на порту 18830, пользователь ha_bridge, в configuration.yaml добавил broker и port.")
    a["zb"] = plant(b, "Координатор Zigbee — Sonoff ZBDongle-E, канал 25, чтобы не пересекался с Wi-Fi.",
                    "Хорошо: Sonoff ZBDongle-E, канал Zigbee 25, ZHA перезапущен.")
    mixed(b, 14, "ha", "hass", chat=0.25)
    b.user("Давай отвлечёмся от дома. Хочу разобраться, как варить украинский борщ с пампушками.")
    b.assistant("С удовольствием! Начнём с бульона или со свёклы?")
    a["borsch"] = plant(b, "Бульон варю на говяжьей грудинке ровно 2 часа 40 минут, свёклу тушу отдельно с уксусом.",
                        "Хорошо: грудинка 2 часа 40 минут, свёкла отдельно с уксусом, чтобы цвет не потерялся.")
    talk(b, "cook", 40)
    b.user("Спасибо, борщ понятен. Вернёмся к Home Assistant, там ещё осталось несколько вещей.")
    b.assistant("Конечно, возвращаемся к Home Assistant. Что ещё настроим?")
    a["thermo"] = plant(b, "Для отопления хочу сцену 'Ночь' с температурой 19.5 градуса, включается в 23:30.",
                        "Создал сцену 'Ночь': термостат 19.5, триггер по времени 23:30.")
    mixed(b, 8, "ha", "hass", chat=0.25)
    qs = [
        question("pir", "Какой датчик движения в коридоре и через сколько выключается свет?", ["RTCGQ11LM", "4 минуты"], "home-assistant"),
        question("mqtt", "На каком порту mosquitto и какой логин?", ["порту 18830", "ha_bridge"], "home-assistant"),
        question("zb", "Какой Zigbee-координатор и на каком канале?", ["ZBDongle-E", "канал 25"], "home-assistant"),
        question("borsch", "Сколько варить бульон для борща?", ["2 часа 40 минут"], "cooking"),
        question("thermo", "Какую температуру задали в сцене 'Ночь' и во сколько она включается?", ["температурой 19.5", "включается в 23:30"], "home-assistant"),
    ]
    return finalize2("return_ha_cook_ha", "Home Assistant -> cooking -> back to Home Assistant; early HA details asked.", b, qs, a)


def sc_return_bot(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Пишу Telegram-бота для напоминаний на aiogram 3. Нужна структура БД и планировщик.")
    b.assistant("Предлагаю SQLite для старта и APScheduler. Какое имя файла БД и какой разброс времени?")
    a["db"] = plant(b, "Файл БД — data/remind_k7.db, а у планировщика jitter 17 секунд, чтобы не стрелять все разом.",
                    "Принято: SQLite data/remind_k7.db, APScheduler с jitter=17 секунд.")
    a["cmd"] = plant(b, "Команду откладывания назовём /snooze_h, откладывает ровно на час.",
                     "Добавил хендлер /snooze_h: переносит напоминание на 60 минут от текущего времени.")
    a["tz"] = plant(b, "Часовой пояс по умолчанию Europe/Samara, пользователь может сменить через /tz.",
                    "Хорошо: default_tz=Europe/Samara, смена через /tz, храним в таблице users.")
    mixed(b, 14, "dev", "remindbot", chat=0.25)
    b.user("Слушай, давай про отпуск: планирую 10 дней в Японии в ноябре, помоги составить маршрут.")
    b.assistant("Отличная идея! С каких городов хочешь начать?")
    a["kyoto"] = plant(b, "Киото четыре ночи в отеле Granbell, дальше Осака на три ночи, поезд Shinkansen Hikari.",
                       "Записал: Киото 4 ночи (Granbell), Осака 3 ночи, Shinkansen Hikari между ними.")
    talk(b, "travel", 40)
    b.user("С Японией всё. Возвращаемся к боту, надо ещё допилить напоминания.")
    b.assistant("Хорошо, возвращаемся к боту. Что допиливаем?")
    a["limit"] = plant(b, "Ограничь: не больше 3 напоминаний в минуту на один чат, иначе антиспам Telegram режет.",
                       "Добавил rate limit: 3 напоминания в минуту на чат, остальные откладываются на следующую минуту.")
    mixed(b, 8, "dev", "remindbot", chat=0.25)
    qs = [
        question("db", "Как называется файл БД бота и какой jitter у планировщика?", ["remind_k7.db", "jitter=17"], "tg-bot"),
        question("cmd", "Как называется команда откладывания напоминания?", ["/snooze_h"], "tg-bot"),
        question("tz", "Какой часовой пояс по умолчанию в боте?", ["Europe/Samara"], "tg-bot"),
        question("kyoto", "В каком отеле я останавливаюсь в Киото?", ["Granbell"], "travel"),
        question("limit", "Какой лимит напоминаний на чат ввели позже?", ["3 напоминания в минуту"], "tg-bot"),
    ]
    return finalize2("return_tgbot_japan_tgbot", "Telegram bot -> Japan trip -> back to the bot; early bot details asked.", b, qs, a)


def sc_return_print(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Настраиваю печать PETG на Ender-3 V3 KE, получаются нити и плохая адгезия. Помоги подобрать профиль.")
    b.assistant("Давай по порядку: температура сопла, стол, ретракт. Что стоит сейчас?")
    a["temp"] = plant(b, "Сейчас сопло 238, стол 78, обдув выключен на первых трёх слоях.",
                      "Хорошо: сопло 238, стол 78, обдув 0 на первых трёх слоях, для PETG это разумный старт.")
    a["retract"] = plant(b, "Ретракт поставил 0.8 мм на скорости 35 мм/с, это работает лучше чем по умолчанию.",
                         "Фиксирую: retraction 0.8 мм, 35 мм/с; если останутся нити, снижай температуру сопла на пять градусов.")
    a["fil"] = plant(b, "Катушка — eSun PETG-HS, цвет 'cobalt', сушу её в сушилке шесть часов при 65 градусах.",
                     "eSun PETG-HS, сушка шесть часов при 65 градусах — правильно, влажный PETG шипит и даёт нити.")
    mixed(b, 20, "print3d", "printer", chat=0.4, tool_prob=0.3)
    b.user("Отвлечёмся на ремонт: в ванной пора менять плитку и сантехнику.")
    b.assistant("Давай. Что уже выбрано?")
    a["bath"] = plant(b, "Ванну заказал Riho Lusso 170 на 70, смеситель Grohe Eurosmart, всё придёт 26 июня.",
                      "Записал: Riho Lusso 170x70, Grohe Eurosmart, поставка 26 июня.")
    talk(b, "reno", 46)
    b.user("С ванной всё, возвращаемся к принтеру, надо ещё допилить настройки.")
    b.assistant("Хорошо, возвращаемся к печати PETG. Что ещё меняем?")
    a["fan"] = plant(b, "Обдув после третьего слоя поставил 30 процентов, мосты печатаются лучше.",
                     "Обдув 30% со слоя 4 — для мостов в PETG хороший компромисс.")
    mixed(b, 12, "print3d", "printer", chat=0.4, tool_prob=0.3)
    qs = [
        question("temp", "Какие температуры сопла и стола у меня стояли для PETG?", ["сопло 238", "стол 78"], "3d-print"),
        question("retract", "Какой ретракт и на какой скорости мы поставили?", ["0.8 мм", "35 мм/с"], "3d-print"),
        question("fil", "Какую катушку PETG я использую и как её сушу?", ["eSun PETG-HS", "шесть часов при 65 градусах"], "3d-print"),
        question("bath", "Какую ванну я заказал и когда её привезут?", ["Riho Lusso", "26 июня"], "renovation"),
        question("fan", "Какой обдув поставили после третьего слоя?", ["30 процентов"], "3d-print"),
    ]
    return finalize2("return_print_reno_print", "3D printing -> bathroom renovation -> back to printing; early settings asked.", b, qs, a)


# ---- 2 sessions where a value changes twice (v1 -> v2 -> v3; evidence = latest value only)

def sc_changed_gateway(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "apigw"
    b.user("Настраиваем API-шлюз для партнёров: лимиты, кэш, алерты. Давай зафиксируем базовые параметры.")
    b.assistant("Хорошо. Предлагаю начать с лимита запросов на ключ, TTL кэша и ограничения на тело запроса.")
    a["body"] = plant(b, "Тело запроса ограничиваем двумя мегабайтами: max_body_bytes=2097152.",
                      "Записал: max_body_bytes=2097152 для всех маршрутов, при превышении отдаём 413.")
    plant(b, "Для ключей ставим rate_limit_per_min=100, кэш ответов cache_ttl_sec=60.",
          "Принято: rate_limit_per_min=100 и cache_ttl_sec=60, значения лежат в limits.yml.")
    mixed(b, 16, "ops", svc, chat=0.3)
    plant(b, "Партнёр Zeta просит больше, поднимай: rate_limit_per_min=250, а кэш пусть живёт cache_ttl_sec=300.",
          "Обновил limits.yml: rate_limit_per_min=250, cache_ttl_sec=300.")
    a["alerts"] = plant(b, "Алерты шлюза уходят в канал #gw-alerts-p3, дежурит Светлана Орлова.",
                        "Подключил webhook в #gw-alerts-p3, дежурная Светлана Орлова добавлена в ротацию.")
    mixed(b, 16, "ops", svc, chat=0.3)
    a["rate"] = plant(b, "Опять меняем лимит: теперь rate_limit_per_min=400, потому что партнёр Zeta запускает массовую выгрузку по пятницам.",
                      "Поднял до rate_limit_per_min=400; причина — массовая выгрузка партнёра Zeta по пятницам, старые 250 при этом останавливали выгрузку.")
    mixed(b, 12, "ops", svc, chat=0.3)
    a["ttl"] = plant(b, "И TTL тоже: cache_ttl_sec=900, CDN теперь инвалидирует кэш по тегам, поэтому длинный TTL безопасен.",
                     "Обновил cache_ttl_sec=900; раз CDN инвалидирует кэш по тегам, устаревших ответов не будет.")
    mixed(b, 12, "ops", svc, chat=0.3)
    qs = [
        question("body", "Какой лимит размера тела запроса мы задали?", ["max_body_bytes=2097152"], "gateway-config"),
        question("alerts", "В какой канал уходят алерты шлюза и кто дежурит?", ["#gw-alerts-p3", "Светлана Орлова"], "gateway-config"),
        question("rate", "Какой сейчас лимит запросов на ключ?", ["rate_limit_per_min=400"], "gateway-config"),
        question("rate_why", "Почему лимит подняли в последний раз?", ["массовую выгрузку по пятницам"], "gateway-config"),
        question("ttl", "Какой сейчас TTL кэша?", ["cache_ttl_sec=900"], "gateway-config"),
        question("ttl_why", "Почему стало безопасно увеличить TTL?", ["инвалидирует кэш по тегам"], "gateway-config"),
    ]
    anchors = {"body": a["body"], "alerts": a["alerts"], "rate": a["rate"], "rate_why": a["rate"],
               "ttl": a["ttl"], "ttl_why": a["ttl"]}
    return finalize2("changed_gateway_limits", "Rate limit and cache TTL each changed twice; latest values and last reason asked.", b, qs, anchors)


def sc_changed_deploy(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "checkout"
    b.user("Договариваемся про процесс выкатки сервиса checkout: когда деплоим и сколько реплик держим.")
    b.assistant("Давай зафиксируем окно деплоя и число реплик, а потом эскалации.")
    a["url"] = plant(b, "Staging доступен по адресу https://staging-gw.example.com/healthz-k9, там смотрим перед выкаткой.",
                     "Записал: staging healthcheck https://staging-gw.example.com/healthz-k9.")
    plant(b, "Деплоим по вторникам в 11:00, реплик пока replicas=2.",
          "Фиксирую: окно вторник 11:00, replicas=2.")
    mixed(b, 16, "ops", svc, chat=0.3)
    plant(b, "Поменяли: деплой теперь по четвергам в 07:30, и реплик четыре, replicas=4.",
          "Обновил: окно четверг 07:30, replicas=4.")
    a["oncall"] = plant(b, "Эскалация при падении идёт на Игоря Лебедева, запасной контакт — Марина Зайцева.",
                        "Добавил в runbook: первый контакт Игорь Лебедев, запасной Марина Зайцева.")
    mixed(b, 16, "ops", svc, chat=0.3)
    a["window"] = plant(b, "Ещё раз меняем окно: среда 22:15, потому что ночью меньше всего трафика по данным Grafana.",
                        "Переношу деплой на среду 22:15; обоснование — минимум трафика ночью по Grafana.")
    mixed(b, 12, "ops", svc, chat=0.3)
    a["replicas"] = plant(b, "И реплик нужно шесть, replicas=6, после нагрузочного теста p99 на четырёх был 840 мс.",
                          "Ставлю replicas=6; причина — p99 840 мс на четырёх репликах в нагрузочном тесте.")
    mixed(b, 12, "ops", svc, chat=0.3)
    qs = [
        question("url", "Какой адрес healthcheck у staging?", ["healthz-k9"], "deploy-process"),
        question("oncall", "Кто первый контакт при падении и кто запасной?", ["Игорь Лебедев", "Марина Зайцева"], "deploy-process"),
        question("window", "Какое сейчас окно деплоя?", ["среда 22:15"], "deploy-process"),
        question("window_why", "Почему выбрали это окно деплоя?", ["минимум трафика ночью"], "deploy-process"),
        question("replicas", "Сколько реплик сейчас?", ["replicas=6"], "deploy-process"),
        question("replicas_why", "Из-за чего подняли число реплик в последний раз?", ["840 мс"], "deploy-process"),
    ]
    anchors = {"url": a["url"], "oncall": a["oncall"], "window": a["window"], "window_why": a["window"],
               "replicas": a["replicas"], "replicas_why": a["replicas"]}
    return finalize2("changed_deploy_window", "Deploy window and replica count each changed twice; latest values and last reason asked.", b, qs, anchors)


# ---- 2 sessions with many short replies and host-injected skill-review turns

def sc_short_review_bot(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "spendbot"
    b.user("Привет! Делаю Telegram-бота для учёта расходов. Репозиторий называется spendbot-q2, токен лежит в Vault по пути secret/spendbot/prod-k4.")
    a["repo"] = len(b.turns) - 1
    b.assistant("Понял: репозиторий spendbot-q2, токен в Vault, путь secret/spendbot/prod-k4. С чего начнём?")
    short_run(b, 18, "dev", svc, big=3)
    review_inject(b)
    a["budget"] = plant(b, "Лимит бюджета по умолчанию 45000 рублей в месяц, категории лежат в таблице cat_defaults_v3.",
                        "Добавил: default_budget=45000, категории читаются из cat_defaults_v3.")
    short_run(b, 20, "dev", svc, big=3)
    a["port"] = b.assistant("Предлагаю принимать вебхук Telegram на порту 28443 за nginx, подойдёт?")
    b.user("давай")
    b.assistant("Принято, настраиваю upstream для вебхука.")
    short_run(b, 18, "dev", svc, big=3)
    review_inject(b)
    a["fx"] = plant(b, "Курсы валют тянем с ЦБ раз в шесть часов, кэш в Redis по ключу fx:rates:cbr.",
                    "Сделал: job fx_refresh каждые 6 часов, результат пишется в Redis fx:rates:cbr.")
    short_run(b, 14, "dev", svc, big=3)
    a["last"] = plant(b, "И последнее: экспорт в CSV называем export_expenses_z5, отдаём через команду /export.",
                      "Готово: функция export_expenses_z5, команда /export.")
    short_run(b, 8, "dev", svc, big=3)
    qs = [
        question("repo", "Как называется репозиторий и по какому пути в Vault токен?", ["spendbot-q2", "secret/spendbot/prod-k4"], "short-bot"),
        question("budget", "Какой бюджет по умолчанию и в какой таблице категории?", ["default_budget=45000", "cat_defaults_v3"], "short-bot"),
        question("port", "На каком порту мы приняли вебхук Telegram?", ["порту 28443"], "short-bot"),
        question("fx", "Как часто тянем курсы валют и под каким ключом кэш?", ["fx:rates:cbr"], "short-bot"),
        question("last", "Как называется функция экспорта в CSV?", ["export_expenses_z5"], "short-bot"),
    ]
    return finalize2("short_review_bot", "Mostly short replies plus injected skill-review turns; facts incl. one agreed by 'давай'.", b, qs, a)


def sc_short_review_infra(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "backups"
    b.user("Нужно настроить резервное копирование для домашней лаборатории. Скрипт назовём backup_all_x7.sh, хранить будем 14 копий.")
    a["script"] = len(b.turns) - 1
    b.assistant("Принято: backup_all_x7.sh, retention=14. Куда складываем копии?")
    short_run(b, 18, "ops", svc)
    a["bucket"] = plant(b, "Копии уходят в S3-бакет acme-backups-eu2, регион eu-central-1.",
                        "Настроил: bucket acme-backups-eu2, region eu-central-1, lifecycle на 90 дней.")
    review_inject(b)
    short_run(b, 20, "ops", svc)
    a["restic"] = b.assistant("Шифровать копии предлагаю через restic 0.16.4 с ключом в отдельном файле, делаем?")
    b.user("да")
    b.assistant("Хорошо, подключаю шифрование и файл ключа с правами 600.")
    short_run(b, 18, "ops", svc)
    review_inject(b)
    a["cron"] = plant(b, "Расписание такое: cron 15 3 * * *, и чтобы приходило уведомление в ntfy-топик home-backup-9r.",
                      "Записал: cron '15 3 * * *', уведомления в ntfy-топик home-backup-9r.")
    short_run(b, 14, "ops", svc)
    a["verify"] = plant(b, "Раз в неделю проверяем восстановление командой restic check --read-data-subset=10%.",
                        "Добавил еженедельный job: restic check --read-data-subset=10%, результат в лог.")
    short_run(b, 8, "ops", svc)
    qs = [
        question("script", "Как называется скрипт бэкапа и сколько копий хранить?", ["backup_all_x7.sh"], "short-infra"),
        question("bucket", "В какой S3-бакет уходят копии?", ["acme-backups-eu2"], "short-infra"),
        question("restic", "Какой версией restic мы шифруем копии?", ["restic 0.16.4"], "short-infra"),
        question("cron", "Какое расписание бэкапа и в какой ntfy-топик приходят уведомления?", ["15 3 * * *", "home-backup-9r"], "short-infra"),
        question("verify", "Как проверяем восстановление раз в неделю?", ["--read-data-subset=10%"], "short-infra"),
    ]
    return finalize2("short_review_infra", "Short replies plus injected skill-review turns; facts incl. one agreed by 'да'.", b, qs, a)


# ---- 2 planning/spec discussions (decisions with reasons, people, dates)

def sc_plan_launch(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Давай спланируем релиз мобильного приложения Kolibri 2.0: даты, команда, цена, маркетинг.")
    b.assistant("Хорошо. Начнём с даты релиза и состава команды, потом перейдём к цене и бюджету.")
    a["date"] = plant(b, "Релиз Kolibri 2.0 переносим на 14 октября, потому что сертификация платёжного шлюза Tinkoff Acquiring закончится только 30 сентября.",
                      "Фиксирую: релиз 14 октября. Причина переноса — сертификация платёжного шлюза Tinkoff Acquiring до 30 сентября.")
    a["team"] = plant(b, "Продакт-менеджер — Анна Воронцова, тимлид бэкенда — Игорь Лебедев.",
                      "Записал: продакт Анна Воронцова, бэкенд-лид Игорь Лебедев.")
    mixed(b, 20, "plan", "kolibri", chat=0.55, tool_prob=0.5)
    a["price"] = plant(b, "Тариф Pro ставим 1290 рублей в месяц, а не 990, потому что при 990 юнит-экономика не сходится из-за комиссий магазинов.",
                       "Принято: Pro = 1290 рублей в месяц. Юнит-экономика при 990 не сходится из-за комиссий App Store и Google Play.")
    mixed(b, 12, "plan", "kolibri", chat=0.55, tool_prob=0.5)
    a["mkt"] = plant(b, "Бюджет на маркетинг 2,4 млн рублей, основной канал Telegram Ads, потому что там наша аудитория.",
                     "Фиксирую: бюджет 2,4 млн рублей, основной канал Telegram Ads — аудитория совпадает.")
    mixed(b, 20, "plan", "kolibri", chat=0.55, tool_prob=0.5)
    a["beta"] = plant(b, "Закрытая бета стартует 2 сентября на 300 пользователях, ответственная — Марина Зайцева.",
                      "Записал: бета 2 сентября, 300 пользователей, ответственная Марина Зайцева.")
    mixed(b, 12, "plan", "kolibri", chat=0.55, tool_prob=0.5)
    a["widget"] = plant(b, "Отказываемся от Android-виджета в 2.0, переносим в 2.1, потому что дизайнер Тимур Беляев занят до ноября.",
                        "Решение: Android-виджет уходит в 2.1, дизайнер Тимур Беляев освободится только в ноябре.")
    mixed(b, 10, "plan", "kolibri", chat=0.55, tool_prob=0.5)
    qs = [
        question("date", "На какую дату перенесли релиз и почему?", ["14 октября", "сертификация платёжного шлюза"], "launch-plan"),
        question("team", "Кто продакт-менеджер и кто тимлид бэкенда?", ["Анна Воронцова", "Игорь Лебедев"], "launch-plan"),
        question("price", "Сколько стоит тариф Pro и почему не дешевле?", ["1290 рублей", "юнит-экономика не сходится"], "launch-plan"),
        question("mkt", "Какой бюджет на маркетинг и какой основной канал?", ["2,4 млн рублей", "Telegram Ads"], "launch-plan"),
        question("beta", "Когда стартует закрытая бета и кто ответственный?", ["2 сентября", "Марина Зайцева"], "launch-plan"),
        question("widget", "Что отложили до версии 2.1 и из-за кого?", ["Android-виджет", "Тимур Беляев"], "launch-plan"),
    ]
    return finalize2("plan_launch_kolibri", "Product launch planning: dates, people, prices and reasons.", b, qs, a)


def sc_plan_migration(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    b.user("Составляем спецификацию миграции Postgres 12 -> 16 для боевого кластера. Нужны даты, ответственные и решения.")
    b.assistant("Хорошо. Давай зафиксируем дату переключения, владельцев и способ миграции.")
    a["cutover"] = plant(b, "Переключение (cutover) назначили на 23 ноября в 03:00 MSK, это ночь воскресенья.",
                         "Фиксирую: cutover 23 ноября в 03:00 MSK, окно обслуживания три часа.")
    a["owners"] = plant(b, "За миграцию отвечает Марат Хасанов, ревьюер плана — Светлана Орлова.",
                        "Записал: владелец Марат Хасанов, ревью плана — Светлана Орлова.")
    mixed(b, 20, "plan", "pgmig", chat=0.75, tool_prob=0.4)
    a["method"] = plant(b, "Решение: pg_upgrade отвергли, идём через логическую репликацию pglogical, потому что простой не должен превышать 5 минут.",
                        "Принято: pglogical вместо pg_upgrade. Причина — простой не должен превышать 5 минут.")
    mixed(b, 12, "plan", "pgmig", chat=0.75, tool_prob=0.4)
    a["rollback"] = plant(b, "Окно отката 72 часа, старый кластер pg12-prod-a держим в read-only до конца окна.",
                          "Фиксирую: откат возможен 72 часа, pg12-prod-a остаётся в режиме read-only.")
    mixed(b, 20, "plan", "pgmig", chat=0.75, tool_prob=0.4)
    a["budget"] = plant(b, "Новые инстансы db.r6g.2xlarge, бюджет 1 870 евро в месяц.",
                        "Записал: db.r6g.2xlarge, 1 870 евро в месяц на новый кластер.")
    mixed(b, 12, "plan", "pgmig", chat=0.75, tool_prob=0.4)
    a["loadtest"] = plant(b, "Нагрузочный тест переносим на 9 ноября, потому что фича-фриз у платежей действует до 8 ноября.",
                          "Решение: нагрузочный тест 9 ноября, фича-фриз платежей до 8 ноября.")
    mixed(b, 10, "plan", "pgmig", chat=0.75, tool_prob=0.4)
    qs = [
        question("cutover", "Когда назначено переключение кластера?", ["23 ноября в 03:00 MSK"], "migration-plan"),
        question("owners", "Кто отвечает за миграцию и кто ревьюер?", ["Марат Хасанов", "Светлана Орлова"], "migration-plan"),
        question("method", "Каким способом мигрируем и почему не pg_upgrade?", ["pglogical", "не должен превышать 5 минут"], "migration-plan"),
        question("rollback", "Сколько длится окно отката и как называется старый кластер?", ["72 часа", "pg12-prod-a"], "migration-plan"),
        question("budget", "Какие инстансы берём и какой бюджет?", ["db.r6g.2xlarge", "1 870 евро"], "migration-plan"),
        question("loadtest", "Когда нагрузочный тест и почему именно тогда?", ["9 ноября", "фича-фриз"], "migration-plan"),
    ]
    return finalize2("plan_migration_postgres", "Postgres migration spec: dates, owners, decisions with reasons.", b, qs, a)


# ---- 2 debugging sessions: the same error recurs with a different root cause

def sc_debug_timeout(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "payments"
    b.user("Сервис payments периодически падает с ETIMEDOUT при обращении к платёжному шлюзу. Разберись.")
    b.assistant("Начну с логов и сетевых настроек контейнера.")
    a["err"] = fact_tool(b, svc, "log", "terminal", {"command": "docker logs --tail 300 payments-api"},
                         ["2024-06-11 10:14:52 ERROR payments.gw[4417]: ETIMEDOUT connecting to payments-gw.internal:8443 after 10000ms"],
                         "Что в логах контейнера?", lines=60)
    tool_rounds(b, 8, svc, kinds=("log", "yaml", "git"))
    a["cause1"] = fact_tool(b, svc, "yaml", "terminal", {"command": "docker exec payments-api cat /etc/resolv.conf"},
                            ["options ndots:5", "search corp.internal svc.cluster.local"],
                            "Проверь DNS-настройки внутри контейнера.", lines=12,
                            follow="Нашёл первую причину: ndots:5 в resolv.conf даёт пять лишних DNS-запросов на каждое имя, отсюда таймауты. Ставлю ndots:1.")
    a["fix1"] = plant(b, "Ок, закоммить фикс и скажи хеш.",
                      "Закоммитил: a4d91c7 fix(dns): set ndots:1 for payments container.")
    tool_rounds(b, 14, svc, kinds=("log", "yaml", "git"))
    b.user("Фикс выкатили, ошибки пропали на два дня.")
    b.assistant("Отлично, будем наблюдать.")
    tool_rounds(b, 8, svc, kinds=("log", "yaml", "git"))
    b.user("Снова то же самое: ETIMEDOUT при обращении к платёжному шлюзу, только по вечерам. Давай ещё раз.")
    b.assistant("Похоже на другую причину, DNS мы уже исправили. Смотрю сетевой уровень на хосте.")
    a["cause2"] = fact_tool(b, svc, "log", "terminal", {"command": "dmesg -T | grep -i conntrack | tail -n 80; sysctl net.netfilter.nf_conntrack_max net.netfilter.nf_conntrack_count"},
                            ["[Tue Jun 11 20:41:03 2024] nf_conntrack: table full, dropping packet",
                             "net.netfilter.nf_conntrack_count = 65531"],
                            "Проверь ядро хоста, вдруг дело не в DNS.", lines=50,
                            follow="Вот вторая причина: таблица conntrack на хосте переполнена, ядро дропает новые соединения. Лимит 65536 слишком мал для вечернего пика.")
    a["fix2"] = fact_tool(b, svc, "log", "terminal", {"command": "sysctl -w net.netfilter.nf_conntrack_max=262144 && echo 'net.netfilter.nf_conntrack_max=262144' >> /etc/sysctl.d/90-conntrack.conf"},
                          ["net.netfilter.nf_conntrack_max = 262144"],
                          "Подними лимит и сделай это постоянным.", lines=6)
    tool_rounds(b, 13, svc, kinds=("log", "yaml", "git"))
    a["p99"] = plant(b, "Через сутки после фикса p99 до шлюза упал до 212 ms, ошибок ETIMEDOUT нет.",
                     "Отлично: p99 212 ms, ETIMEDOUT не воспроизводится.")
    tool_rounds(b, 4, svc, kinds=("log", "yaml", "git"))
    qs = [
        question("err", "К какому адресу и порту не удавалось подключиться в ошибке ETIMEDOUT?", ["payments-gw.internal:8443"], "debug-timeout"),
        question("cause1", "Какова была первая причина таймаутов?", ["ndots:5"], "debug-timeout"),
        question("fix1", "Какой коммит исправил первую причину?", ["a4d91c7"], "debug-timeout"),
        question("cause2", "Какая оказалась вторая причина, когда ошибка вернулась?", ["nf_conntrack: table full"], "debug-timeout"),
        question("fix2", "Какое значение nf_conntrack_max мы поставили?", ["nf_conntrack_max=262144"], "debug-timeout"),
        question("p99", "Какой p99 получили после второго фикса?", ["212 ms"], "debug-timeout"),
    ]
    return finalize2("debug_timeout_recur", "ETIMEDOUT recurs: first DNS ndots, second conntrack table full.", b, qs, a)


def sc_debug_oom(rng: random.Random) -> Dict[str, Any]:
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "celeryw"
    b.user("Celery-воркеры в проде убиваются с Killed (exit 137). Надо найти причину.")
    b.assistant("Смотрю dmesg, потребление памяти воркеров и последние изменения кода.")
    a["err"] = fact_tool(b, svc, "log", "terminal", {"command": "journalctl -u celery-worker --since '12 hours ago' | grep -i -E 'killed|oom' | tail -n 100"},
                         ["Jun 11 06:02:41 worker-3 kernel: Out of memory: Killed process 22871 (celery) total-vm:6120344kB, anon-rss:3398112kB"],
                         "Что говорит журнал про убитые процессы?", lines=60)
    tool_rounds(b, 8, svc, kinds=("log", "git", "yaml"))
    a["cause1"] = fact_tool(b, svc, "git", "terminal", {"command": "git log -S'lru_cache' --oneline -- app/tariffs.py; grep -n lru_cache app/tariffs.py"},
                            ["app/tariffs.py:57:@lru_cache(maxsize=None)  # resolve_tariff_x2"],
                            "Поищи кэши без ограничения в коде.", lines=40,
                            follow="Первая причина найдена: resolve_tariff_x2 обёрнута в lru_cache без maxsize и растёт до нескольких гигабайт.")
    a["fix1"] = plant(b, "Ограничь maxsize и закоммить.", "Готово, коммит 3b7e0f2 fix(tariffs): bound lru_cache to 4096.")
    tool_rounds(b, 14, svc, kinds=("log", "git", "yaml"))
    b.user("Выкатили, ночью всё было тихо.")
    b.assistant("Хорошо, наблюдаем за памятью воркеров.")
    tool_rounds(b, 8, svc, kinds=("log", "git", "yaml"))
    b.user("Снова Killed (exit 137) на воркерах, причём кэш уже ограничен. Давай разбираться заново.")
    b.assistant("Значит, причина другая. Проверю настройки Celery и размеры сообщений в очереди.")
    a["cause2"] = fact_tool(b, svc, "yaml", "read_file", {"path": "/srv/celeryw/config/worker.yml"},
                            ["  worker_prefetch_multiplier=16   # payload up to 40 MB per task", "  memory.high=1500M"],
                            "Открой конфиг воркера.", lines=45,
                            follow="Вторая причина: worker_prefetch_multiplier=16 при payload до 40 МБ — каждый воркер предзагружает до 640 МБ сообщений, это упирается в cgroup-лимит.")
    a["fix2"] = plant(b, "Поставь prefetch в единицу и закоммить.",
                      "Сделал: worker_prefetch_multiplier=1, коммит c58e21d, память воркера держится ниже 900 МБ.")
    tool_rounds(b, 13, svc, kinds=("log", "git", "yaml"))
    a["peak"] = plant(b, "Пик по памяти за сутки после фикса — 871 МБ на воркер, ни одного убийства.",
                      "Отлично: 871 МБ пик, OOM-убийств нет.")
    tool_rounds(b, 4, svc, kinds=("log", "git", "yaml"))
    qs = [
        question("err", "Сколько RSS было у убитого процесса celery в первом OOM?", ["anon-rss:3398112kB"], "debug-oom"),
        question("cause1", "Какая функция была первой причиной утечки памяти?", ["resolve_tariff_x2"], "debug-oom"),
        question("fix1", "Какой коммит исправил первую причину?", ["3b7e0f2"], "debug-oom"),
        question("cause2", "Что оказалось второй причиной убийств воркеров?", ["worker_prefetch_multiplier=16"], "debug-oom"),
        question("fix2", "Каким коммитом исправили вторую причину?", ["c58e21d"], "debug-oom"),
        question("peak", "Какой пик памяти на воркер получили после последнего фикса?", ["871 МБ"], "debug-oom"),
    ]
    return finalize2("debug_oom_recur", "exit 137 recurs: first unbounded lru_cache, second prefetch multiplier.", b, qs, a)


# ---- ranking scenarios (2026-11-14): dense week with repeated reads, sparse monthly visits

_SPEC_SECTIONS = ["Обзор", "Платёжный поток", "Вебхуки", "Повторы и отказы", "Хранение", "Отчётность", "Безопасность"]


def _spec_text(rng_seed: int, backoff: int) -> str:
    """The same spec file read again and again: identical text until the next edit."""
    rng = random.Random(rng_seed)
    parts = ["# SPEC-billing.md", ""]
    for sec in _SPEC_SECTIONS:
        parts.append(f"## {sec}")
        parts.append(prose(rng, "dev", 6))
        if sec == "Вебхуки":
            parts.append("- webhook_timeout_s=17, подпись HMAC, повтор доставки до трёх раз")
        if sec == "Повторы и отказы":
            parts.append(f"- retry_backoff_ms={backoff}")
        parts.append("\n".join(f"- {prose(rng, 'dev', 1)}" for _ in range(6)))
        parts.append("")
    return "\n".join(parts)


def _read_spec(b: Session, seed: int, backoff: int, user: str = "Перечитай спецификацию.") -> int:
    b.user(user)
    idx = b.tool("read_file", {"path": "docs/SPEC-billing.md"}, _spec_text(seed, backoff), "Читаю спецификацию.")
    b.assistant(prose(b.rng, "dev", b.rng.randint(2, 4)))
    return idx


def _edit_backoff(b: Session, old: int, new: int, why: str) -> int:
    b.user(f"Меняем retry_backoff_ms: {why}")
    idx = b.tool("patch", {"path": "docs/SPEC-billing.md"},
                 json.dumps({"success": True, "diff": f"--- a/docs/SPEC-billing.md\n+++ b/docs/SPEC-billing.md\n"
                             f"@@ -41 +41 @@\n-- retry_backoff_ms={old}\n+- retry_backoff_ms={new}"},
                            ensure_ascii=False), "Правлю спецификацию.")
    b.assistant(f"Обновил: retry_backoff_ms={new}. {prose(b.rng, 'dev', 2)}")
    return idx


def sc_week_dense(rng: random.Random) -> Dict[str, Any]:
    """A week of dense work: the same spec read many times (identical tool outputs) while one
    value is edited again and again. The latest value must win over the stale copies."""
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "billing"
    seed = rng.randint(1, 10 ** 6)
    a["kek"] = plant(b, "Ключ шифрования бэкапов биллинга лежит в vault: secret/billing/backup-kek-7Q.",
                     "Записал путь к ключу: secret/billing/backup-kek-7Q, доступ только у роли billing-ops.")
    values = [200, 350, 500, 800, 1200]
    reasons = ["банк просит реже долбить шлюз.", "на ретраях снова таймауты.", "эквайер жалуется на всплески.",
               "из-за лимита эквайера 5 rps на мерчанта."]
    _read_spec(b, seed, values[0], "Открой спецификацию биллинга.")
    for step in range(4):
        for _ in range(3):
            mixed(b, 3, "ops", svc, chat=0.2, big=2)
            _read_spec(b, seed, values[step])
        if step == 1:
            a["hmac"] = plant(b, "Ротацию ключа подписи вебхуков ставим hmac_rotation_days=30.",
                              "Принято: hmac_rotation_days=30, старый ключ живёт ещё сутки после ротации.")
        idx = _edit_backoff(b, values[step], values[step + 1], reasons[step])
        if step == 3:
            a["backoff"] = idx
    for _ in range(2):
        mixed(b, 3, "ops", svc, chat=0.2, big=2)
        _read_spec(b, seed, values[-1])
    mixed(b, 4, "ops", svc, chat=0.2, big=2)
    qs = [
        question("kek", "Где лежит ключ шифрования бэкапов биллинга?", ["secret/billing/backup-kek-7Q"], "week-dense"),
        question("hmac", "Как часто ротируем ключ подписи вебхуков?", ["hmac_rotation_days=30"], "week-dense"),
        question("backoff", "Какой сейчас retry_backoff_ms?", ["retry_backoff_ms=1200"], "week-dense"),
        question("backoff_why", "Почему в последний раз увеличили задержку повторов?", ["лимита эквайера 5 rps"], "week-dense"),
        question("webhook", "Какой таймаут вебхука записан в спецификации?", ["webhook_timeout_s=17"], "week-dense"),
    ]
    anchors = {"kek": a["kek"], "hmac": a["hmac"], "backoff": a["backoff"], "backoff_why": a["backoff"],
               "webhook": 0}
    return finalize("week_dense_spec", "Dense week: one spec re-read many times while retry_backoff_ms changes four times.",
                    b, qs, anchors)


def sc_monthly_sparse(rng: random.Random) -> Dict[str, Any]:
    """One project touched once a month for half a year; facts from the first visits are asked
    at the end. ``timeline`` gives the age of every visit, so clock-based recency sees months."""
    b = Session(rng)
    a: Dict[str, Any] = {}
    svc = "garden"
    timeline = []
    visits = [-150, -120, -90, -60, -30, 0]
    for vi, offset in enumerate(visits):
        timeline.append([b.at_index(), offset])
        b.user(f"Возвращаюсь к проекту полива теплицы. {prose(rng, 'dev', 2)}")
        b.assistant(prose(rng, "dev", 4))
        if vi == 0:
            a["pump"] = plant(b, "Насос подключаем к реле на GPIO17, питание 12 В через отдельный БП MeanWell LRS-50.",
                              "Записал: реле насоса на GPIO17, питание от MeanWell LRS-50, общий минус с платой.")
            mixed(b, 10, "dev", svc, chat=0.3, big=2)
        elif vi == 1:
            a["moist"] = plant(b, "Порог влажности почвы для полива — moisture_threshold=41 процент.",
                               "Принято: moisture_threshold=41, ниже — включаем полив на 90 секунд.")
            mixed(b, 10, "dev", svc, chat=0.3, big=2)
        elif vi == 3:
            a["mqtt"] = plant(b, "Данные датчиков шлём в MQTT топик greenhouse/zone-b/soil.",
                              "Настроил публикацию в greenhouse/zone-b/soil раз в пять минут.")
            mixed(b, 10, "dev", svc, chat=0.3, big=2)
        elif vi == 5:
            mixed(b, 8, "dev", svc, chat=0.3, big=2)
            a["ota"] = plant(b, "Прошивку теперь обновляем по воздуху через ota_port=3232.",
                             "Включил OTA на ota_port=3232, пароль в secrets.h.")
            mixed(b, 4, "dev", svc, chat=0.3, big=2)
        else:
            mixed(b, 12, "dev", svc, chat=0.3, big=2)
    qs = [
        question("pump", "К какому пину подключено реле насоса?", ["GPIO17"], "monthly"),
        question("psu", "Какой блок питания у насоса?", ["MeanWell LRS-50"], "monthly"),
        question("moist", "Какой порог влажности для полива?", ["moisture_threshold=41"], "monthly"),
        question("mqtt", "В какой MQTT топик шлём данные датчиков?", ["greenhouse/zone-b/soil"], "monthly"),
        question("ota", "Через какой порт идёт обновление по воздуху?", ["ota_port=3232"], "monthly"),
    ]
    anchors = {"pump": a["pump"], "psu": a["pump"], "moist": a["moist"], "mqtt": a["mqtt"], "ota": a["ota"]}
    sc = finalize("monthly_sparse_project", "One project visited monthly for half a year; early facts asked at the end.",
                  b, qs, anchors)
    sc["timeline"] = timeline
    return sc


SCENARIOS = [
    ("vpn_bot_long", sc_vpn_bot),
    ("topic_switch_mcu", sc_topic_switch),
    ("topic_return_fishing", sc_topic_return),
    ("decision_changed", sc_decision_changed),
    ("tool_heavy_debug", sc_tool_heavy),
    ("short_control", sc_short_control),
    ("tool_docker_deploy", sc_tool_docker),
    ("tool_ci_bisect", sc_tool_ci),
    ("tool_server_migration", sc_tool_migration),
    ("tool_etl_pipeline", sc_tool_etl),
    ("switch3_nginx_cook_travel", sc_switch3_nginx),
    ("switch3_pipeline_guitar_reno", sc_switch3_pipeline),
    ("switch3_rust_garden_chess", sc_switch3_rust),
    ("return_ha_cook_ha", sc_return_ha),
    ("return_tgbot_japan_tgbot", sc_return_bot),
    ("return_print_reno_print", sc_return_print),
    ("changed_gateway_limits", sc_changed_gateway),
    ("changed_deploy_window", sc_changed_deploy),
    ("short_review_bot", sc_short_review_bot),
    ("short_review_infra", sc_short_review_infra),
    ("plan_launch_kolibri", sc_plan_launch),
    ("plan_migration_postgres", sc_plan_migration),
    ("debug_timeout_recur", sc_debug_timeout),
    ("debug_oom_recur", sc_debug_oom),
    ("week_dense_spec", sc_week_dense),
    ("monthly_sparse_project", sc_monthly_sparse),
]


def build_all(seed: int = DEFAULT_SEED) -> Dict[str, Dict[str, Any]]:
    out = {}
    for i, (name, fn) in enumerate(SCENARIOS):
        out[name] = fn(random.Random(seed * 1000 + i))
    return out


def dumps(scenario: Dict[str, Any]) -> str:
    return json.dumps(scenario, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def generate(out_dir: pathlib.Path = DATA_DIR, seed: int = DEFAULT_SEED) -> Dict[str, str]:
    """Write all scenario files; returns {name: sha256 of file content}."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, sc in build_all(seed).items():
        text = dumps(sc)
        (out_dir / f"{name}.json").write_text(text, encoding="utf-8")
        hashes[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=str(DATA_DIR))
    args = ap.parse_args(argv)
    for name, sc in build_all(args.seed).items():
        chars = sum(len(_turn_text(m)) for m in sc["turns"])
        print(f"{name:24s} messages={len(sc['turns']):4d} ~tokens={chars // 4:7d} questions={len(sc['questions'])}")
    generate(pathlib.Path(args.out), args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

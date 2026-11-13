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


SCENARIOS = [
    ("vpn_bot_long", sc_vpn_bot),
    ("topic_switch_mcu", sc_topic_switch),
    ("topic_return_fishing", sc_topic_return),
    ("decision_changed", sc_decision_changed),
    ("tool_heavy_debug", sc_tool_heavy),
    ("short_control", sc_short_control),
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

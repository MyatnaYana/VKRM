# -*- coding: utf-8 -*-
"""
LLM-модуль оценки эмоционального/этического состояния по тексту.
Работает с ЛОКАЛЬНОЙ моделью через Ollama - ключи и внешние API не нужны.

Отдельный, необязательный компонент: превращает свободный текст описания
узла/ребра сценарной сети в те же числовые свойства (`update_em_*`,
`update_eth_*`, `cond_em_*_le|_ge`, `cond_eth_*_le|_ge`, `barrier`), которые
`agent_navigator.py` сегодня читает из ручных данных `seed_scenario.py`.

Роль LLM - только оценивание (appraisal): перевод текста в структурированные
переменные. Само решение (проверка условий, барьер Sem+Seth>β, минимум ΣΔE)
остаётся в agent_navigator.py и здесь не переопределяется и не вызывается.

Надёжность вывода обеспечивается не просьбой в промпте, а грамматикой:
Ollama получает JSON-схему в параметре `format` и физически не может выдать
имя переменной вне ALL_EMOTIONS/ALL_ETHICS или направление вне {le, ge}.
Числовые диапазоны дополнительно проверяются здесь же.

Установка (один раз):
    1. Скачать Ollama:  https://ollama.com/download   (macOS, .dmg)
    2. ollama pull llama3.2:3b        # ~2 ГБ, модель по умолчанию

Настройка через переменные окружения (все необязательные):
    OLLAMA_MODEL   имя модели           (по умолчанию llama3.2:3b)
    OLLAMA_HOST    адрес сервера        (по умолчанию http://localhost:11434)
    LLM_FEWSHOT    0 - убрать примеры-калибровки из промпта (см. ниже)
    LLM_CACHE      0 - отключить кэш ответов

Только стандартная библиотека: ни anthropic, ни openai, ни requests.
В три ядровых модуля этот файл не импортируется.
"""
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from typing import Dict, List, Optional

from emotional_model import ALL_EMOTIONS
from ethical_model import ALL_ETHICS

DEFAULT_MODEL = "qwen3:4b"
DEFAULT_HOST = "http://localhost:11434"
REQUEST_TIMEOUT = 180          # секунд: на слабом CPU первый ответ может быть долгим
UPDATE_RANGE = 0.3             # |update_em_*| и |update_eth_*| не больше этого
COND_HALF_WIDTH = 0.15         # половина ширины треугольника условия
COND_PER_GROUP = 2             # ровно столько условий на ребро в каждой группе
MAX_EM_UPDATES = 4             # потолок числа изменяемых эмоций в узле
MAX_ETH_UPDATES = 3            # потолок числа изменяемых этических переменных
BARRIER_RANGE = (0.2, 3.0)

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(_HERE, ".llm_cache.json")

_EM_VARS = sorted(ALL_EMOTIONS)
_ETH_VARS = sorted(ALL_ETHICS)


class LLMInferenceError(RuntimeError):
    """Вызов LLM не удался или вернул то, что не проходит валидацию."""


# ── кэш ответов ────────────────────────────────────────────────────────────
# Одно и то же ребро оценивается заново в каждом профиле, а текст его не
# меняется - без кэша это лишние минуты на CPU. Кэш обязателен и по ROADMAP.

_cache: Dict[str, dict] = None


def _cache_enabled() -> bool:
    return os.environ.get("LLM_CACHE", "1") != "0"


def _cache_load() -> Dict[str, dict]:
    global _cache
    if _cache is None:
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                _cache = json.load(f)
        except (OSError, ValueError):
            _cache = {}
    return _cache


def _cache_save():
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(_cache, f, ensure_ascii=False, indent=1)
    except OSError:
        pass       # кэш - оптимизация, его отказ не должен ломать прогон


# ── вызов Ollama ───────────────────────────────────────────────────────────

def _model() -> str:
    return os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)


def _host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")


def _post_chat(system: str, user: str, schema: dict) -> dict:
    """
    Один запрос к /api/chat со схемой в `format` (structured outputs).
    Возвращает разобранный JSON-объект ответа модели.
    """
    model, host = _model(), _host()
    key = hashlib.sha256(
        json.dumps([model, system, user, schema], sort_keys=True,
                   ensure_ascii=False).encode("utf-8")).hexdigest()

    if _cache_enabled() and key in _cache_load():
        return _cache[key]

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "format": schema,
        # think=False обязателен для «думающих» моделей (Qwen3 и подобные):
        # под жёсткой грамматикой рассуждению некуда деваться, и генерация
        # вырождается в очень долгую или бесконечную. Модели без режима
        # размышления отвечают на этот параметр ошибкой - тогда повторяем без него.
        "think": False,
        "options": {
            "temperature": 0,        # воспроизводимость прогонов
            "num_predict": 512,      # потолок: вырожденная генерация оборвётся
        },
    }

    def _send(body_dict):
        req = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(body_dict).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        try:
            body = _send(payload)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code == 400 and "think" in detail.lower():
                payload.pop("think", None)      # модель без режима размышления
                body = _send(payload)
            else:
                raise LLMInferenceError(
                    f"Ollama вернул HTTP {e.code}: {detail[:300]} "
                    f"(модель '{model}' скачана? `ollama pull {model}`)") from e
    except LLMInferenceError:
        raise
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise LLMInferenceError(
            f"Ollama вернул HTTP {e.code}: {detail} "
            f"(модель '{model}' скачана? `ollama pull {model}`)") from e
    except urllib.error.URLError as e:
        raise LLMInferenceError(
            f"Ollama недоступен на {host}: {e.reason}. "
            f"Запустите приложение Ollama или `ollama serve`. "
            f"Если модель большая, первый ответ на CPU может идти минуты.") from e
    except Exception as e:
        raise LLMInferenceError(f"Вызов Ollama не удался: {e}") from e

    content = (body.get("message") or {}).get("content", "")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    try:
        parsed = json.loads(content)
    except ValueError as e:
        raise LLMInferenceError(
            f"Ответ модели не разбирается как JSON: {content[:200]!r}") from e

    if _cache_enabled():
        _cache_load()[key] = parsed
        _cache_save()
    return parsed


def _fewshot() -> bool:
    """
    Примеры-калибровки в промпте берутся из реальных значений seed_scenario.py
    (узел V1, ребро E1). Они удерживают ответы модели в том же масштабе, что и
    ручная разметка, - иначе сравнение путей теряет смысл. Для честного замера
    «без подсказок» отключается через LLM_FEWSHOT=0.
    """
    return os.environ.get("LLM_FEWSHOT", "1") != "0"


# ── схемы structured outputs ───────────────────────────────────────────────
# Массивы объектов с enum вместо словарей со свободными ключами: грамматика
# Ollama так гарантирует, что имя переменной всегда из разрешённого списка.

_NODE_SCHEMA = {
    "type": "object",
    "properties": {
        "emotion_updates": {
            "type": "array",
            "minItems": 0,
            "maxItems": MAX_EM_UPDATES,
            "items": {
                "type": "object",
                "properties": {
                    "emotion": {"type": "string", "enum": _EM_VARS},
                    "delta": {"type": "number"},
                },
                "required": ["emotion", "delta"],
            },
        },
        "ethic_updates": {
            "type": "array",
            "minItems": 0,
            "maxItems": MAX_ETH_UPDATES,
            "items": {
                "type": "object",
                "properties": {
                    "ethic": {"type": "string", "enum": _ETH_VARS},
                    "delta": {"type": "number"},
                },
                "required": ["ethic", "delta"],
            },
        },
    },
    "required": ["emotion_updates", "ethic_updates"],
}

# Ровно COND_PER_GROUP эмоциональных и столько же этических условий на ребро.
# Это не косметика: ΣΔE - СУММА отклонений по условиям, поэтому ребро с двумя
# условиями механически выигрывает у ребра с тремя, независимо от профиля
# агента. При равном числе условий сравнение снова осмысленно.
# Роль задаётся именем слота, а не отдельным полем: модель не выбирает
# направление, она отвечает на два разных вопроса. Вопрос «что мешает» модель
# готова обсуждать даже про сомнительное действие, тогда как просьба описать
# того, кто на него идёт, упирается в выравнивание: на свободном выборе
# направления модель ставила _ge на добродетелях в 6 рёбрах из 8, включая то,
# где по смыслу нужен низкий уровень совести.
_SLOTS = [
    # (имя слота, ключ переменной, допустимые имена, префикс условия, суффикс)
    ("enabling_emotion", "emotion", None, "cond_em_", "ge"),
    ("blocking_emotion", "emotion", None, "cond_em_", "le"),
    ("enabling_ethic",   "ethic",   None, "cond_eth_", "ge"),
    ("blocking_ethic",   "ethic",   None, "cond_eth_", "le"),
]

_BARRIER_LEVELS = {
    "none": 0.7,            # делает не задумываясь
    "brief": 0.9,
    "noticeable": 1.1,      # нужно собраться
    "strong": 1.25,         # нужно преодолеть сопротивление
}


def _numeric_scale() -> bool:
    """
    numeric (по умолчанию) - модель выдаёт все числа сама: тройку Tri и барьер.
    labels - модель выбирает ярлык усилия и один порог, числа подставляет код.
    """
    return os.environ.get("LLM_SCALE", "numeric").lower() != "labels"


def _slot_schema(var_key: str, names: List[str]) -> dict:
    props = {var_key: {"type": "string", "enum": names}}
    required = [var_key]
    if _numeric_scale():
        props.update({"low": {"type": "number"},
                      "peak": {"type": "number"},
                      "high": {"type": "number"}})
        required += ["low", "peak", "high"]
    else:
        props["threshold"] = {"type": "number"}
        required.append("threshold")
    return {"type": "object", "properties": props, "required": required}


def _edge_schema(em_vars: List[str], eth_vars: List[str]) -> dict:
    props = {name: _slot_schema(var_key,
                                em_vars if var_key == "emotion" else eth_vars)
             for name, var_key, _, _, _ in _SLOTS}
    if _numeric_scale():
        props["barrier"] = {"type": "number"}
        last = "barrier"
    else:
        props["hesitation"] = {"type": "string", "enum": sorted(_BARRIER_LEVELS)}
        last = "hesitation"
    return {"type": "object", "properties": props,
            "required": [n for n, _, _, _, _ in _SLOTS] + [last]}


# Промпты по-английски: тексты сценария на этой ветке английские, и небольшие
# локальные модели заметно устойчивее на одноязычном промпте.

_ETHICS_GLOSSARY = (
    "The ethical variables mean: responsibility (willingness to answer for the "
    "consequences); goodness (benevolence, wishing people well); conscience "
    "(inner self-control, moral self-monitoring); evil (willingness to cause "
    "harm); honesty (truthfulness, not deceiving); justice (following the rules "
    "and giving what is due); fairness (impartiality, no favouritism)."
)

_NODE_SYSTEM = (
    "You estimate how a situation changes an agent's emotional and ethical "
    "state. Report ONLY the variables the situation would actually move - "
    "typically two to four of them, never a blanket shift of everything. "
    "Each delta is a small signed shift, normally between -0.15 and +0.15, "
    f"and never outside [-{UPDATE_RANGE}, {UPDATE_RANGE}]. "
    + _ETHICS_GLOSSARY
)

_NODE_FEWSHOT = (
    "\n\nCalibration example (unrelated domain). Situation: \"A colleague "
    "quietly admits they missed a deadline and asks you not to raise it at the "
    "team meeting\" -> emotion_updates: compassion +0.10, surprise +0.05; "
    "ethic_updates: conscience +0.05, honesty -0.05."
)

_SHAPE_NUMERIC = (
    "For every slot give a triangular fuzzy number: 'low', 'peak', 'high' with "
    "low <= peak <= high, all in [0, 1]. 'peak' is the level itself, usually "
    "0.3-0.7; 'low' and 'high' sit about 0.15 either side of it.\n"
)
_SHAPE_LABELS = (
    "For every slot give a 'threshold' in [0, 1], usually 0.3-0.7.\n"
)

_EFFORT_NUMERIC = (
    "'barrier' is a number, normally 0.6-1.3: how "
    "much the agent must mobilise themselves to act. LOW (0.6-0.8) when the "
    "action spares them work or trouble and they do it without a second "
    "thought; HIGH (1.1-1.3) when it costs effort or resolve. This is about "
    "mobilisation, never about morality.\n"
)
_EFFORT_LABELS = (
    "'hesitation' is how long the agent pauses before acting: 'none' when they "
    "act without a second thought, up to 'strong' when they must overcome real "
    "reluctance. This is about mobilisation, never about morality.\n"
)


def _edge_system(em_vars: List[str], eth_vars: List[str]) -> str:
    numeric = _numeric_scale()
    return (
        f"The agents in this scenario have only these emotions: "
        f"{', '.join(em_vars)}; and these ethical variables: "
        f"{', '.join(eth_vars)}. Every other trait is zero for every agent, so "
        "naming one in a PUSH slot would make the action impossible for "
        "everyone. Choose only from the lists above.\n"
        "For a given action you answer two separate questions about an agent's "
        "disposition. You never judge the action itself.\n"
        "PUSH: which trait, at or above some level, makes an agent go for this "
        "action? Give one emotion ('enabling_emotion') and one ethical variable "
        "('enabling_ethic').\n"
        "HOLD BACK: which trait, once it rises above some level, stops an agent "
        "from doing this? Give one emotion ('blocking_emotion') and one ethical "
        "variable ('blocking_ethic').\n"
        "Every action has both sides. When an action spares the agent work or "
        "trouble, what holds an agent back is usually an ethical trait such as "
        "conscience or responsibility - name it in 'blocking_ethic' rather than "
        "forcing a virtue into the PUSH side.\n"
        + (_SHAPE_NUMERIC if numeric else _SHAPE_LABELS)
        + (_EFFORT_NUMERIC if numeric else _EFFORT_LABELS)
        + _ETHICS_GLOSSARY
    )


def _edge_fewshot() -> str:
    if _numeric_scale():
        return (
            "\n\nCalibration examples (unrelated domain).\n"
            "Action: \"Report the missed deadline to the manager as the process "
            "requires\" -> enabling_emotion: interest 0.25/0.40/0.55; "
            "blocking_emotion: compassion 0.35/0.50/0.65; enabling_ethic: "
            "honesty 0.45/0.60/0.75; blocking_ethic: goodness 0.55/0.70/0.85; "
            "barrier 1.1.\n"
            "Action: \"Say nothing and quietly cover for the colleague\" -> "
            "enabling_emotion: compassion 0.35/0.50/0.65; blocking_emotion: "
            "fear 0.25/0.40/0.55; enabling_ethic: goodness 0.35/0.50/0.65; "
            "blocking_ethic: conscience 0.25/0.40/0.55; barrier 0.7."
        )
    return (
        "\n\nCalibration examples (unrelated domain).\n"
        "Action: \"Report the missed deadline to the manager as the process "
        "requires\" -> enabling_emotion: interest 0.40; blocking_emotion: "
        "compassion 0.50; enabling_ethic: honesty 0.60; blocking_ethic: "
        "goodness 0.70; hesitation: noticeable.\n"
        "Action: \"Say nothing and quietly cover for the colleague\" -> "
        "enabling_emotion: compassion 0.50; blocking_emotion: fear 0.40; "
        "enabling_ethic: goodness 0.50; blocking_ethic: conscience 0.40; "
        "hesitation: none."
    )

# ── публичный API ──────────────────────────────────────────────────────────

def infer_node_update(description: str, current_emotions: dict,
                      current_ethics: dict) -> Dict[str, float]:
    """
    По тексту узла и текущим ненулевым весам агента вернуть словарь
    {'update_em_<name>': δ, ..., 'update_eth_<name>': δ, ...} - в том же
    формате, что сегодня вручную задан в свойствах узлов seed_scenario.py
    и который apply_all_updates()/apply_edge_updates() уже умеют читать
    без каких-либо изменений в ядровых модулях.

    current_emotions/current_ethics - контекст для промпта (подойдёт вывод
    EmotionalModel.get_nonzero()/EthicalModel.get_nonzero()).

    Бросает LLMInferenceError, если Ollama недоступен, модель не скачана
    или значение вышло за допустимый диапазон.
    """
    system = _NODE_SYSTEM + (_NODE_FEWSHOT if _fewshot() else "")
    user = (f"Situation (a node of the scenario network):\n{description}\n\n"
            f"Agent's current non-zero emotions: {current_emotions}\n"
            f"Agent's current non-zero ethical variables: {current_ethics}\n\n"
            "Estimate how entering this situation shifts the agent's state.")
    raw = _post_chat(system, user, _NODE_SCHEMA)

    result: Dict[str, float] = {}
    for item in (raw.get("emotion_updates") or [])[:MAX_EM_UPDATES]:
        name, delta = item.get("emotion"), float(item.get("delta", 0.0))
        if name not in ALL_EMOTIONS:
            raise LLMInferenceError(f"Неизвестная эмоция от LLM: {name!r}")
        if abs(delta) > UPDATE_RANGE:
            raise LLMInferenceError(
                f"update_em_{name} = {delta} вне диапазона ±{UPDATE_RANGE}")
        if delta:
            result[f"update_em_{name}"] = round(delta, 3)
    for item in (raw.get("ethic_updates") or [])[:MAX_ETH_UPDATES]:
        name, delta = item.get("ethic"), float(item.get("delta", 0.0))
        if name not in ALL_ETHICS:
            raise LLMInferenceError(
                f"Неизвестная этическая переменная от LLM: {name!r}")
        if abs(delta) > UPDATE_RANGE:
            raise LLMInferenceError(
                f"update_eth_{name} = {delta} вне диапазона ±{UPDATE_RANGE}")
        if delta:
            result[f"update_eth_{name}"] = round(delta, 3)
    return result


def infer_edge_conditions(description: str,
                          available_emotions: Optional[List[str]] = None,
                          available_ethics: Optional[List[str]] = None
                          ) -> Dict[str, object]:
    """
    По тексту ребра (действия) вернуть словарь свойств ребра в формате,
    который build_candidates()/check_edge_conditions() уже читают напрямую,
    без изменений в agent_navigator.py:
    {'cond_em_<name>_le'|'_ge': [a, b, c], ..., 'barrier': β}.

    Направление задаётся ролью слота, а не выбором модели: enabling_* всегда
    даёт _ge, blocking_* всегда _le. Ровно четыре условия (две эмоции, две
    этические переменные, по одному в каждую сторону) - ΣΔE суммируется по
    условиям, и ребро с меньшим их числом иначе выигрывало бы у соседей просто
    по арифметике.

    available_emotions/available_ethics ограничивают выбор именами, которые у
    агентов сценария вообще заданы. Без этого модель выбирает из всех 20 эмоций,
    тогда как в профилях заполнены 10, а остальные тождественно нулевые - и
    условие `_ge` на такой переменной делает ребро недостижимым для всех сразу.

    Числа зависят от LLM_SCALE: numeric (по умолчанию) - тройку Tri и барьер
    выдаёт модель; labels - модель даёт порог и ярлык усилия, числа подставляет
    код. Порядок в тройке восстанавливается сортировкой, значения зажимаются
    в [0, 1].
    """
    numeric = _numeric_scale()
    em_vars = sorted(available_emotions) if available_emotions else _EM_VARS
    eth_vars = sorted(available_ethics) if available_ethics else _ETH_VARS
    unknown = ([e for e in em_vars if e not in ALL_EMOTIONS]
               + [e for e in eth_vars if e not in ALL_ETHICS])
    if unknown:
        raise LLMInferenceError(f"Неизвестные имена переменных: {unknown}")

    system = _edge_system(em_vars, eth_vars) + (_edge_fewshot() if _fewshot() else "")
    user = f"Action (an edge of the scenario network):\n{description}"
    raw = _post_chat(system, user, _edge_schema(em_vars, eth_vars))

    def _tri(item, slot) -> List[float]:
        if numeric:
            try:
                vals = [float(item[k]) for k in ("low", "peak", "high")]
            except (KeyError, TypeError, ValueError) as e:
                raise LLMInferenceError(
                    f"Некорректная тройка Tri в {slot}: {item!r}") from e
        else:
            try:
                t = float(item["threshold"])
            except (KeyError, TypeError, ValueError) as e:
                raise LLMInferenceError(
                    f"Некорректный threshold в {slot}: {item!r}") from e
            vals = [t - COND_HALF_WIDTH, t, t + COND_HALF_WIDTH]
        if any(v < -0.5 or v > 1.5 for v in vals):
            raise LLMInferenceError(f"Значения Tri в {slot} вне диапазона: {vals}")
        return [round(min(1.0, max(0.0, v)), 4) for v in sorted(vals)]

    result: Dict[str, object] = {}
    for slot, var_key, _unused, prefix, suffix in _SLOTS:
        item = raw.get(slot)
        if not isinstance(item, dict):
            raise LLMInferenceError(f"Слот {slot} отсутствует в ответе LLM")
        name = item.get(var_key)
        allowed = ALL_EMOTIONS if var_key == "emotion" else ALL_ETHICS
        if name not in allowed:
            raise LLMInferenceError(f"Неизвестное имя в {slot}: {name!r}")
        key = f"{prefix}{name}_{suffix}"
        if key in result:
            raise LLMInferenceError(
                f"Модель назвала {name!r} дважды в одну сторону ({key})")
        result[key] = _tri(item, slot)

    if numeric:
        try:
            barrier = round(float(raw.get("barrier")), 4)
        except (TypeError, ValueError) as e:
            raise LLMInferenceError(
                f"Некорректный barrier от LLM: {raw.get('barrier')!r}") from e
    else:
        level = raw.get("hesitation")
        if level not in _BARRIER_LEVELS:
            raise LLMInferenceError(f"Неизвестное hesitation от LLM: {level!r}")
        barrier = _BARRIER_LEVELS[level]

    lo, hi = BARRIER_RANGE
    if not (lo <= barrier <= hi):
        raise LLMInferenceError(
            f"barrier={barrier} вне диапазона {list(BARRIER_RANGE)}")
    result["barrier"] = barrier
    return result


# ── быстрая проверка одного описания ───────────────────────────────────────
# Полный прогон llm_demo.py - это десятки вызовов модели; для подбора промпта
# нужен способ посмотреть ответ на ОДНО описание за один вызов.
#
#   python llm_agent.py "Send the application for an in-depth manual review"
#   python llm_agent.py --node "The in-depth check confirms discrepancies"
#   OLLAMA_MODEL=qwen3:4b python llm_agent.py --edge "..."

def _cli():
    import argparse
    import time

    parser = argparse.ArgumentParser(
        description="Показать, что локальная модель отвечает на одно описание.")
    parser.add_argument("text", help="текст узла или ребра")
    parser.add_argument("--node", action="store_true",
                        help="трактовать текст как узел (по умолчанию - ребро)")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    if args.no_cache:
        os.environ["LLM_CACHE"] = "0"

    print(f"модель: {_model()}   хост: {_host()}")
    print(f"{'узел' if args.node else 'ребро'}: {args.text}")
    print("запрос к модели...", flush=True)

    t0 = time.time()
    try:
        if args.node:
            from seed_scenario import BASE_AGENT
            em = {k[len('emotion_'):]: v[1] for k, v in BASE_AGENT.items()
                  if k.startswith('emotion_')}
            eth = {k[len('ethic_'):]: v[1] for k, v in BASE_AGENT.items()
                   if k.startswith('ethic_')}
            out = infer_node_update(args.text, em, eth)
        else:
            from seed_scenario import BASE_AGENT
            out = infer_edge_conditions(
                args.text,
                available_emotions=[k[len('emotion_'):] for k in BASE_AGENT
                                    if k.startswith('emotion_')],
                available_ethics=[k[len('ethic_'):] for k in BASE_AGENT
                                  if k.startswith('ethic_')])
    except LLMInferenceError as ex:
        print(f"\nОШИБКА: {ex}")
        raise SystemExit(1)

    print(f"готово за {time.time() - t0:.1f} с\n")
    for k, v in sorted(out.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    _cli()

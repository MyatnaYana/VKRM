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
from typing import Dict, List

from emotional_model import ALL_EMOTIONS
from ethical_model import ALL_ETHICS

DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_HOST = "http://localhost:11434"
REQUEST_TIMEOUT = 180          # секунд: на слабом CPU первый ответ может быть долгим
UPDATE_RANGE = 0.3             # |update_em_*| и |update_eth_*| не больше этого
COND_HALF_WIDTH = 0.15         # половина ширины треугольника условия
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
        "options": {"temperature": 0},      # воспроизводимость прогонов
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST")

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise LLMInferenceError(
            f"Ollama вернул HTTP {e.code}: {detail} "
            f"(модель '{model}' скачана? `ollama pull {model}`)") from e
    except urllib.error.URLError as e:
        raise LLMInferenceError(
            f"Ollama недоступен на {host}: {e.reason}. "
            f"Запустите приложение Ollama или `ollama serve`.") from e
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

_EDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "emotion_conditions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "emotion": {"type": "string", "enum": _EM_VARS},
                    "direction": {"type": "string", "enum": ["le", "ge"]},
                    "peak": {"type": "number"},
                },
                "required": ["emotion", "direction", "peak"],
            },
        },
        "ethic_conditions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ethic": {"type": "string", "enum": _ETH_VARS},
                    "direction": {"type": "string", "enum": ["le", "ge"]},
                    "peak": {"type": "number"},
                },
                "required": ["ethic", "direction", "peak"],
            },
        },
        "barrier": {"type": "number"},
    },
    "required": ["emotion_conditions", "ethic_conditions", "barrier"],
}

# Промпты по-английски: тексты сценария на этой ветке английские, и небольшие
# локальные модели заметно устойчивее на одноязычном промпте.

_NODE_SYSTEM = (
    "You estimate how a situation changes an agent's emotional and ethical "
    "state. Report ONLY the variables the situation would actually move - "
    "typically two to four of them, not all. Each delta is a small signed "
    "shift, normally between -0.15 and +0.15, and never outside "
    f"[-{UPDATE_RANGE}, {UPDATE_RANGE}]."
)

_NODE_FEWSHOT = (
    "\n\nCalibration example. Situation: \"The in-depth check confirms "
    "discrepancies in the client's form (understated obligations, overstated "
    "income)\" -> emotion_updates: fear +0.05, pride +0.05; ethic_updates: "
    "responsibility +0.05."
)

_EDGE_SYSTEM = (
    "You estimate what an agent's state must look like for an action to be "
    "available, and how hard the action is to commit to. For each relevant "
    "variable give a direction and a threshold in [0, 1]: 'ge' means the "
    "agent's level must be at least the threshold, 'le' means at most it. "
    "Report ONLY genuinely relevant variables - typically two to four in "
    "total, not all of them. 'barrier' is the combined emotional+ethical "
    "resource the action demands, normally between 0.6 and 1.3."
)

_EDGE_FEWSHOT = (
    "\n\nCalibration example. Action: \"Send the application for an in-depth "
    "manual review\" -> emotion_conditions: fear le 0.6, compassion ge 0.3; "
    "ethic_conditions: responsibility ge 0.6, honesty ge 0.6; barrier 1.1."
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
    for item in (raw.get("emotion_updates") or []):
        name, delta = item.get("emotion"), float(item.get("delta", 0.0))
        if name not in ALL_EMOTIONS:
            raise LLMInferenceError(f"Неизвестная эмоция от LLM: {name!r}")
        if abs(delta) > UPDATE_RANGE:
            raise LLMInferenceError(
                f"update_em_{name} = {delta} вне диапазона ±{UPDATE_RANGE}")
        if delta:
            result[f"update_em_{name}"] = round(delta, 3)
    for item in (raw.get("ethic_updates") or []):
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


def infer_edge_conditions(description: str) -> Dict[str, object]:
    """
    По тексту ребра (действия) вернуть словарь свойств ребра в формате,
    который build_candidates()/check_edge_conditions() уже читают напрямую,
    без изменений в agent_navigator.py:
    {'cond_em_<name>_le'|'_ge': [a, b, c], ..., 'barrier': β}.

    Треугольник строится вокруг присланного моделью пика с фиксированной
    полушириной COND_HALF_WIDTH - так LLM не может прислать некорректную
    форму Tri (a>b, b>c и т. п.).
    """
    system = _EDGE_SYSTEM + (_EDGE_FEWSHOT if _fewshot() else "")
    user = f"Action (an edge of the scenario network):\n{description}"
    raw = _post_chat(system, user, _EDGE_SCHEMA)

    def _triangle(peak) -> List[float]:
        peak = float(peak)
        if not (0.0 <= peak <= 1.0):
            raise LLMInferenceError(f"peak={peak} вне диапазона [0, 1]")
        return [max(0.0, round(peak - COND_HALF_WIDTH, 4)),
                round(peak, 4),
                min(1.0, round(peak + COND_HALF_WIDTH, 4))]

    result: Dict[str, object] = {}
    for item in (raw.get("emotion_conditions") or []):
        name, direction = item.get("emotion"), item.get("direction")
        if name not in ALL_EMOTIONS:
            raise LLMInferenceError(f"Неизвестная эмоция от LLM: {name!r}")
        if direction not in ("le", "ge"):
            raise LLMInferenceError(
                f"Некорректное direction для {name}: {direction!r}")
        result[f"cond_em_{name}_{direction}"] = _triangle(item.get("peak"))
    for item in (raw.get("ethic_conditions") or []):
        name, direction = item.get("ethic"), item.get("direction")
        if name not in ALL_ETHICS:
            raise LLMInferenceError(
                f"Неизвестная этическая переменная от LLM: {name!r}")
        if direction not in ("le", "ge"):
            raise LLMInferenceError(
                f"Некорректное direction для {name}: {direction!r}")
        result[f"cond_eth_{name}_{direction}"] = _triangle(item.get("peak"))

    barrier = float(raw.get("barrier", 1.0))
    lo, hi = BARRIER_RANGE
    if not (lo <= barrier <= hi):
        raise LLMInferenceError(
            f"barrier={barrier} вне диапазона {list(BARRIER_RANGE)}")
    result["barrier"] = round(barrier, 4)
    return result

# -*- coding: utf-8 -*-
"""
LLM-модуль оценки эмоционального/этического состояния по тексту.

Отдельный, необязательный компонент: превращает свободный текст описания
узла/ребра сценарной сети в те же числовые свойства (`update_em_*`,
`update_eth_*`, `cond_em_*_le|_ge`, `cond_eth_*_le|_ge`, `barrier`), которые
`agent_navigator.py` сегодня читает из ручных данных `seed_scenario.py`.

Роль LLM — только оценивание (appraisal): перевод текста в структурированные
переменные. Само решение (проверка условий, барьер Sem+Seth>β, минимум ΣΔE)
остаётся в agent_navigator.py и здесь не переопределяется и не вызывается.

Настройка:
    export ANTHROPIC_API_KEY="..."      # обязательно
    export ANTHROPIC_MODEL="..."        # опционально, см. DEFAULT_MODEL ниже

Использует стандартную библиотеку + пакет `anthropic`. В ядровые модули
(agent_navigator/emotional_model/ethical_model) эта зависимость не проникает —
по тому же правилу, по которому streamlit/pyvis/pandas разрешены только в app.py.
"""
import os
from typing import Dict

from emotional_model import ALL_EMOTIONS
from ethical_model import ALL_ETHICS

DEFAULT_MODEL = "claude-sonnet-4-5"
UPDATE_RANGE = 0.3          # |update_em_*| и |update_eth_*| не больше этого
COND_HALF_WIDTH = 0.15      # половина ширины треугольника условия по умолчанию
BARRIER_RANGE = (0.2, 3.0)


class LLMInferenceError(RuntimeError):
    """Вызов LLM не удался или вернул то, что не проходит валидацию."""


_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise LLMInferenceError(
                "Не задана переменная окружения ANTHROPIC_API_KEY.")
        try:
            import anthropic
        except ImportError as e:
            raise LLMInferenceError(
                "Пакет 'anthropic' не установлен (pip install anthropic).") from e
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def _call_tool(system: str, user: str, tool_name: str, tool_schema: dict) -> dict:
    client = _get_client()
    model = os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system,
            tools=[{"name": tool_name,
                    "description": tool_schema.get("description", ""),
                    "input_schema": tool_schema}],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user}],
        )
    except Exception as e:
        raise LLMInferenceError(f"Вызов Anthropic API не удался: {e}") from e

    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
            return block.input
    raise LLMInferenceError("Ответ LLM не содержит ожидаемый tool_use блок.")


# ───────────────────────────── infer_node_update ──────────────────────────

_NODE_TOOL_SCHEMA = {
    "description": "Оценка сдвига эмоционального и этического состояния агента "
                    "от столкновения с описанной ситуацией.",
    "type": "object",
    "properties": {
        "emotion_updates": {
            "type": "object",
            "description": f"Только имена из набора: {sorted(ALL_EMOTIONS)}. "
                            f"Значение — сдвиг (дельта) в диапазоне "
                            f"[-{UPDATE_RANGE}, {UPDATE_RANGE}].",
            "additionalProperties": {"type": "number"},
        },
        "ethic_updates": {
            "type": "object",
            "description": f"Только имена из набора: {sorted(ALL_ETHICS)}. "
                            f"Значение — сдвиг (дельта) в диапазоне "
                            f"[-{UPDATE_RANGE}, {UPDATE_RANGE}].",
            "additionalProperties": {"type": "number"},
        },
    },
    "required": ["emotion_updates", "ethic_updates"],
}

_NODE_SYSTEM = (
    "Ты - модуль оценки состояния интеллектуального агента в сценарной сети. "
    "Тебе дают текстовое описание ситуации (узла) и текущие ненулевые веса "
    "агента. Верни ТОЛЬКО сдвиги (дельты) тех эмоций/этических переменных, на "
    "которые эта ситуация реально повлияла бы - не переписывай всё состояние "
    "и не придумывай переменные вне разрешённого списка. Небольшое число "
    "затронутых переменных - это нормально и ожидаемо."
)


def infer_node_update(description: str, current_emotions: dict,
                       current_ethics: dict) -> Dict[str, float]:
    """
    По тексту узла и текущим ненулевым весам агента вернуть словарь
    {'update_em_<name>': δ, ..., 'update_eth_<name>': δ, ...} - в том же
    формате, что сегодня вручную задан в свойствах узлов seed_scenario.py,
    и который apply_all_updates()/apply_edge_updates() уже умеют читать
    без каких-либо изменений в agent_navigator.py/emotional_model.py.

    current_emotions/current_ethics - для контекста в промпте (подойдёт
    вывод EmotionalModel.get_nonzero()/EthicalModel.get_nonzero()).

    Бросает LLMInferenceError на сетевой ошибке или невалидном ответе
    (неизвестное имя переменной, значение вне диапазона).
    """
    user = (
        f"Описание ситуации (узел сценарной сети):\n{description}\n\n"
        f"Текущие ненулевые эмоции агента: {current_emotions}\n"
        f"Текущие ненулевые этические переменные агента: {current_ethics}\n\n"
        "Оцени сдвиг состояния агента от попадания в эту ситуацию."
    )
    raw = _call_tool(_NODE_SYSTEM, user, "report_state_update", _NODE_TOOL_SCHEMA)

    result: Dict[str, float] = {}
    for name, delta in (raw.get("emotion_updates") or {}).items():
        if name not in ALL_EMOTIONS:
            raise LLMInferenceError(f"Неизвестная эмоция от LLM: {name!r}")
        delta = float(delta)
        if abs(delta) > UPDATE_RANGE:
            raise LLMInferenceError(
                f"update_em_{name} = {delta} вне диапазона ±{UPDATE_RANGE}")
        result[f"update_em_{name}"] = delta
    for name, delta in (raw.get("ethic_updates") or {}).items():
        if name not in ALL_ETHICS:
            raise LLMInferenceError(f"Неизвестная этическая переменная от LLM: {name!r}")
        delta = float(delta)
        if abs(delta) > UPDATE_RANGE:
            raise LLMInferenceError(
                f"update_eth_{name} = {delta} вне диапазона ±{UPDATE_RANGE}")
        result[f"update_eth_{name}"] = delta
    return result


# ─────────────────────────── infer_edge_conditions ─────────────────────────

_EDGE_TOOL_SCHEMA = {
    "description": "Оценка условий допустимости и барьера активации действия "
                    "(ребра сценарной сети) по его текстовому описанию.",
    "type": "object",
    "properties": {
        "emotion_conditions": {
            "type": "object",
            "description": f"Ключ - имя из {sorted(ALL_EMOTIONS)}. Значение - "
                            "объект {'direction': 'le'|'ge', 'peak': число 0..1}: "
                            "'le' значит переменная агента должна быть НЕ ВЫШЕ peak, "
                            "чтобы действие было допустимо; 'ge' - не ниже. "
                            "Указывай только переменные, реально значимые для "
                            "этого действия.",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["le", "ge"]},
                    "peak": {"type": "number"},
                },
                "required": ["direction", "peak"],
            },
        },
        "ethic_conditions": {
            "type": "object",
            "description": f"То же самое, для этических переменных из "
                            f"{sorted(ALL_ETHICS)}.",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["le", "ge"]},
                    "peak": {"type": "number"},
                },
                "required": ["direction", "peak"],
            },
        },
        "barrier": {
            "type": "number",
            "description": f"Порог осуществимости действия, обычно в диапазоне "
                            f"{list(BARRIER_RANGE)}. Чем выше - тем больше "
                            "суммарного эмоционального+этического 'ресурса' "
                            "(Sem+Seth) требует это действие.",
        },
    },
    "required": ["barrier"],
}

_EDGE_SYSTEM = (
    "Ты - модуль оценки действия в сценарной сети интеллектуального агента. "
    "Тебе дают текстовое описание действия (ребра). Определи, какие "
    "эмоциональные и этические переменные агента ограничивают допустимость "
    "этого действия (и в какую сторону - le/ge, с каким пороговым значением "
    "0..1), а также барьер активации - насколько 'сложно' решиться на это "
    "действие. Указывай только реально значимые переменные, не все подряд."
)


def infer_edge_conditions(description: str) -> Dict[str, object]:
    """
    По тексту ребра (действия) вернуть словарь свойств ребра в формате,
    который build_candidates()/check_edge_conditions() уже читают напрямую,
    без каких-либо изменений в agent_navigator.py:
    {'cond_em_<name>_le'|'_ge': [a, b, c], ..., 'barrier': β}.

    Треугольник строится вокруг присланного LLM пика с фиксированной
    полушириной COND_HALF_WIDTH - так LLM не может прислать некорректную
    форму Tri (a>b, b>c и т.п.). Бросает LLMInferenceError на сетевой
    ошибке или невалидном ответе.
    """
    user = f"Описание действия (ребро сценарной сети):\n{description}"
    raw = _call_tool(_EDGE_SYSTEM, user, "report_edge_conditions", _EDGE_TOOL_SCHEMA)

    def _triangle(peak):
        peak = float(peak)
        if not (0.0 <= peak <= 1.0):
            raise LLMInferenceError(f"peak={peak} вне диапазона [0, 1]")
        a = max(0.0, round(peak - COND_HALF_WIDTH, 4))
        c = min(1.0, round(peak + COND_HALF_WIDTH, 4))
        return [a, round(peak, 4), c]

    result: Dict[str, object] = {}
    for name, cond in (raw.get("emotion_conditions") or {}).items():
        if name not in ALL_EMOTIONS:
            raise LLMInferenceError(f"Неизвестная эмоция от LLM: {name!r}")
        direction = cond.get("direction")
        if direction not in ("le", "ge"):
            raise LLMInferenceError(f"Некорректное direction для {name}: {direction!r}")
        result[f"cond_em_{name}_{direction}"] = _triangle(cond["peak"])
    for name, cond in (raw.get("ethic_conditions") or {}).items():
        if name not in ALL_ETHICS:
            raise LLMInferenceError(f"Неизвестная этическая переменная от LLM: {name!r}")
        direction = cond.get("direction")
        if direction not in ("le", "ge"):
            raise LLMInferenceError(f"Некорректное direction для {name}: {direction!r}")
        result[f"cond_eth_{name}_{direction}"] = _triangle(cond["peak"])

    barrier = float(raw.get("barrier", 1.0))
    lo, hi = BARRIER_RANGE
    if not (lo <= barrier <= hi):
        raise LLMInferenceError(f"barrier={barrier} вне диапазона {list(BARRIER_RANGE)}")
    result["barrier"] = barrier
    return result

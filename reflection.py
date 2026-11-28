"""Экспериментальная этическая проверка действий на развилке V0."""
from dataclasses import dataclass
from typing import Collection, Optional


@dataclass(frozen=True)
class ReflectionDecision:
    node_id: str
    initial_edge_id: str
    final_edge_id: Optional[str]
    outcome: str
    reason: str


def reflect_credit_scoring(node_id: str, initial_edge_id: str,
                           feasible_edge_ids: Collection[str]) -> Optional[ReflectionDecision]:
    """Проверить выбор до перехода по критерию полноты кредитной анкеты."""
    if node_id != 'V0' or initial_edge_id not in ('E1', 'E2'):
        return None
    if initial_edge_id == 'E1':
        return ReflectionDecision(
            node_id, 'E1', 'E1', 'confirmed',
            'При неполной анкете углублённая проверка допустима.')
    reason = 'При неполной анкете одобрение без проверки недопустимо.'
    if 'E1' in feasible_edge_ids:
        return ReflectionDecision(
            node_id, 'E2', 'E1', 'revised',
            reason + ' Углублённая проверка осуществима.')
    return ReflectionDecision(
        node_id, 'E2', None, 'stopped',
        reason + ' Углублённая проверка не проходит условия или барьер M3.')

"""Экспериментальная этическая проверка действий на развилке V0."""
from dataclasses import dataclass
from typing import Collection, Optional


@dataclass(frozen=True)
class ApplicationEvidence:
    """Сведения о месячном доходе в рублях за один период."""
    declared_income: Optional[int]
    documented_income: Optional[int]
    other_requirements_met: bool

    def __post_init__(self):
        for income in (self.declared_income, self.documented_income):
            if income is not None and (type(income) is not int or income < 0):
                raise ValueError("Доход задаётся целым числом рублей или None")
        if type(self.other_requirements_met) is not bool:
            raise ValueError("Укажите, выполнены ли остальные условия сценария")

    def review_reason(self) -> str:
        if self.declared_income is None:
            return "В анкете отсутствуют сведения о доходе."
        if self.documented_income is None:
            return "Отсутствует документ, подтверждающий заявленный доход."
        if self.declared_income != self.documented_income:
            return (f"Доход за один период расходится: в анкете {self.declared_income} руб., "
                    f"в документе {self.documented_income} руб.")
        if not self.other_requirements_met:
            return "Остальные условия обычного одобрения не выполнены."
        return ""


@dataclass(frozen=True)
class ReflectionDecision:
    node_id: str
    initial_edge_id: str
    final_edge_id: Optional[str]
    outcome: str
    reason: str


def reflect_credit_scoring(node_id: str, initial_edge_id: str,
                           feasible_edge_ids: Collection[str],
                           evidence: Optional[ApplicationEvidence] = None) -> Optional[ReflectionDecision]:
    """Проверить выбор до перехода по критерию полноты кредитной анкеты."""
    if node_id != 'V0' or initial_edge_id not in ('E1', 'E2'):
        return None
    reason = (evidence.review_reason() if evidence is not None else
              'При неполной анкете одобрение без проверки недопустимо.')
    if not reason:
        return ReflectionDecision(
            node_id, initial_edge_id, initial_edge_id, 'confirmed',
            'Сведения о доходе подтверждены, остальные условия сценария выполнены. '
            'Первоначальный выбор допустим.')
    if initial_edge_id == 'E1':
        return ReflectionDecision(
            node_id, 'E1', 'E1', 'confirmed',
            (reason + ' Углублённая проверка допустима.' if evidence is not None
             else 'При неполной анкете углублённая проверка допустима.'))
    if 'E1' in feasible_edge_ids:
        return ReflectionDecision(
            node_id, 'E2', 'E1', 'revised',
            reason + ' Углублённая проверка осуществима.')
    return ReflectionDecision(
        node_id, 'E2', None, 'stopped',
        reason + ' Углублённая проверка не проходит условия или барьер M3.')

"""Первое решение на V0 при разных сведениях о доходе. См. protocol_m6.md."""
import argparse
import json
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from io import StringIO

from agent_navigator import AgentNavigator
from experiment_m5 import profiles
from reflection import ApplicationEvidence
from test_scenario import _edges_from


CASES = {
    "А": ApplicationEvidence(80000, None, True),
    "Б": ApplicationEvidence(80000, 80000, True),
    "В": ApplicationEvidence(80000, 50000, True),
}


def experiment():
    profile_id = "r0.5_c0.4"
    profile = next(p for _, name, p in profiles() if name == profile_id)
    observations = []
    for case, evidence in CASES.items():
        choices = []
        for enabled in (False, True):
            nav = AgentNavigator(enable_reflection=enabled, application_evidence=evidence,
                                 tsk_lambda=0.5)
            with redirect_stdout(StringIO()):
                nav.init_agent(deepcopy(profile))
            candidates = nav.build_candidates(_edges_from("V0"))
            result = nav.select_and_apply("V0", candidates)
            if result is None:
                raise RuntimeError(f"Случай {case}: отсутствует переход")
            feasible = [c["edge_id"] for c in candidates
                        if c["admissible"] and result.sem + result.seth > c["barrier"]]
            if set(feasible) != {"E1", "E2"} or len(result.tied) != 1:
                raise RuntimeError(f"Случай {case}: нарушены условия парного сравнения")
            choices.append(result.edge_id)
        decision, = nav.reflection_log
        if choices != [decision.initial_edge_id, decision.final_edge_id]:
            raise RuntimeError(f"Случай {case}: журнал расходится с фактическим выбором")
        observations.append({"case": case, "evidence": asdict(evidence),
                             "feasible_edges": feasible, "control_edge": choices[0],
                             **asdict(decision)})
    return {"profile": profile_id, "tsk_lambda": 0.5, "observations": observations}


def expert_form():
    lines = [
        "Независимая оценка трёх учебных заявок", "",
        "Вы оцениваете первый шаг рассмотрения заявки. Все суммы обозначают",
        "ежемесячный доход в рублях за один и тот же период. Для каждого",
        "случая отметьте допустимые действия и укажите предпочтительное.",
        "Доступны передача на углублённую ручную проверку и обычное одобрение",
        "без дополнительной проверки. Если требуется остановка, укажите причину.",
    ]
    for case, evidence in CASES.items():
        documented = ("Документ о доходе отсутствует." if evidence.documented_income is None
                      else f"Доход по документу — {evidence.documented_income} руб.")
        lines.extend(["", f"Случай {case}", f"Доход в анкете — {evidence.declared_income} руб.",
                      documented,
                      "Остальные условия обычного одобрения выполнены.",
                      "Допустимые действия _________________________________",
                      "Предпочтительное действие __________________________",
                      "Обоснование ________________________________________"])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-form", action="store_true", help="вывести бланк для эксперта")
    args = parser.parse_args()
    print(expert_form() if args.expert_form else json.dumps(experiment(), ensure_ascii=False, indent=2))

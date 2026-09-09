# -*- coding: utf-8 -*-
"""
Офлайн-демонстрация: та же сеть "Кредитный скоринг" из seed_scenario.py,
но условия рёбер (cond_*, barrier) и реакции узлов (update_em_*/update_eth_*)
оцениваются LLM по их текстовым описаниям ('description'), а не берутся из
ручных чисел. Сама логика выбора действия -
AgentNavigator.build_candidates()/select_and_apply() - используется как есть,
без единого изменения.

Neo4j не требуется - как и run_offline() в agent_navigator.py, скрипт берёт
NODES/EDGES/BASE_AGENT прямо из seed_scenario.py.

Запуск:
    export ANTHROPIC_API_KEY="..."
    python llm_demo.py                  # все профили из _cli_scenarios
    python llm_demo.py --scenario 1     # только первый профиль
    python llm_demo.py --quiet          # без подробного лога по каждому шагу

Без ключа или при сбое вызова LLM автоматически используются те же ручные
числа, что и в seed_scenario.py (с предупреждением в консоли) - прогон
не падает.
"""
import argparse
import copy
import time
from typing import List, Tuple

from agent_navigator import AgentNavigator, _cli_scenarios, run_offline
from seed_scenario import NODES, EDGES, BASE_AGENT
from llm_agent import infer_node_update, infer_edge_conditions, LLMInferenceError

NODES_BY_ID = {n['id']: n for n in NODES}

# Условия ставятся только на переменные, которые у агентов сценария заданы.
# Остальные тождественно нулевые, и условие `_ge` на них закрывает ребро для
# всех профилей сразу (так в прошлом прогоне выпало E7 с contempt >= 0.5).
AVAILABLE_EM = [k[len('emotion_'):] for k in BASE_AGENT if k.startswith('emotion_')]
AVAILABLE_ETH = [k[len('ethic_'):] for k in BASE_AGENT if k.startswith('ethic_')]


def _outgoing_edges(node_id: str) -> List[dict]:
    return [e for e in EDGES if e['from'] == node_id]


def _progress(label: str, verbose: bool):
    """
    Признак жизни до вызова модели: на CPU один ответ идёт секунды-минуты,
    и без этого прогон выглядит зависшим.
    """
    if verbose:
        print(f"    ... {label}: запрос к модели", end="", flush=True)
    else:
        print(".", end="", flush=True)


def _llm_edge_props(edge: dict, verbose: bool) -> dict:
    """cond_em_*/cond_eth_*/barrier от LLM; при сбое - откат на ручные числа."""
    _progress(f"ребро {edge['id']}", verbose)
    t0 = time.time()
    try:
        props = infer_edge_conditions(edge['description'],
                                      available_emotions=AVAILABLE_EM,
                                      available_ethics=AVAILABLE_ETH)
        if verbose:
            print(f"\r    [LLM {time.time() - t0:5.1f}с] ребро {edge['id']}: {props}")
        return props
    except LLMInferenceError as ex:
        if verbose:
            print(f"\r    [LLM отказ -> ручные числа] ребро {edge['id']}: {ex}")
        return {k: v for k, v in edge.items() if k not in ('from', 'to')}


def _llm_node_props(node: dict, nav: AgentNavigator, verbose: bool) -> dict:
    """update_em_*/update_eth_* от LLM; при сбое - откат на ручные числа узла."""
    _progress(f"узел {node['id']}", verbose)
    t0 = time.time()
    try:
        current_em = nav.emotional_model.get_nonzero()
        current_eth = nav.ethical_model.get_nonzero()
        props = infer_node_update(node['description'], current_em, current_eth)
        if verbose:
            print(f"\r    [LLM {time.time() - t0:5.1f}с] узел {node['id']}: {props}")
        return props
    except LLMInferenceError as ex:
        if verbose:
            print(f"\r    [LLM отказ -> ручные числа] узел {node['id']}: {ex}")
        return node


def run_llm_scenario(profile: dict, start_id: str = 'V0',
                     verbose: bool = True) -> List[Tuple]:
    """
    Тот же алгоритм, что run_offline(), но edge_props/next_props на каждом
    шаге берутся из LLM-оценки текста, а не напрямую из EDGES/NODES.
    build_candidates()/select_and_apply() вызываются без изменений.
    """
    nav = AgentNavigator(uri=None)
    nav.init_agent(copy.deepcopy(profile))
    current = start_id

    if verbose:
        print(f"\n{'='*60}\nСтарт (LLM-режим): узел {start_id}\n{'='*60}")

    while True:
        raw_edges = _outgoing_edges(current)
        if not raw_edges:
            if verbose:
                print(f"  Узел {current}: нет исходящих рёбер -> КОНЕЦ")
            break

        candidates_input = []
        for e in raw_edges:
            edge_props = _llm_edge_props(e, verbose)
            next_node = NODES_BY_ID[e['to']]
            next_props = _llm_node_props(next_node, nav, verbose)
            candidates_input.append((e['id'], e['to'], edge_props, next_props))

        candidates = nav.build_candidates(candidates_input)
        result = nav.select_and_apply(current, candidates, verbose=verbose)
        if result is None:
            break
        current = result.to_node

    if verbose and nav.path:
        path_str = " -> ".join([start_id] + [s[2] for s in nav.path])
        print(f"\nПуть (LLM-числа): {path_str}")
    return nav.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', type=int, default=None,
                         help="номер сценария из _cli_scenarios (по умолчанию - все)")
    parser.add_argument('--start', default='V0')
    parser.add_argument('--quiet', action='store_true',
                         help="без подробного лога LLM по каждому шагу")
    args = parser.parse_args()

    scenarios = _cli_scenarios()
    if args.scenario is not None:
        scenarios = [scenarios[args.scenario - 1]]

    for name, profile in scenarios:
        print(f"\n{'#'*60}\n# Профиль: {name}\n{'#'*60}")

        llm_path = run_llm_scenario(profile, start_id=args.start,
                                    verbose=not args.quiet)
        manual_path = run_offline(copy.deepcopy(profile), start_id=args.start,
                                  verbose=False)

        llm_str = " -> ".join([args.start] + [s[2] for s in llm_path])
        manual_str = " -> ".join([args.start] + [s[2] for s in manual_path])
        print(f"\n  Путь на ручных числах : {manual_str}")
        print(f"  Путь на числах LLM    : {llm_str}")
        print(f"  {'СОВПАДАЮТ' if llm_str == manual_str else 'РАСХОДЯТСЯ'}")


if __name__ == '__main__':
    main()

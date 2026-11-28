"""Парное сравнение выбора на V0. Запуск: python experiment_m5.py > m5.json."""
import json
import random
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO

from agent_navigator import AgentNavigator
from seed_scenario import BASE_AGENT
from test_scenario import _edges_from, _profile_formalist, _profile_low_ethics, _profile_merciful


def profiles():
    yield "reference", "base", BASE_AGENT
    yield "reference", "low_ethics", _profile_low_ethics()
    yield "reference", "formalist", _profile_formalist()
    yield "reference", "merciful", _profile_merciful()
    for responsibility in range(3, 8):
        for conscience in range(3, 8):
            profile = deepcopy(BASE_AGENT)
            for name, center in (("responsibility", responsibility), ("conscience", conscience)):
                profile["ethic_" + name] = [(center + offset) / 10 for offset in (-2, 0, 2)]
            yield "grid", f"r{responsibility / 10:.1f}_c{conscience / 10:.1f}", profile


def run_pair(profile, seed):
    edges = _edges_from("V0")
    choices = []
    state = random.getstate()
    try:
        for enabled in (False, True):
            random.seed(seed)
            nav = AgentNavigator(tsk_lambda=0.5, enable_reflection=enabled)
            with redirect_stdout(StringIO()):
                nav.init_agent(deepcopy(profile))
            result = nav.select_and_apply("V0", nav.build_candidates(edges))
            choices.append(result.edge_id if result else None)
    finally:
        random.setstate(state)
    control, final = choices
    review = nav.reflection_log[0] if nav.reflection_log else None
    initial = review.initial_edge_id if review else None
    if initial != control or (review and review.final_edge_id != final):
        raise RuntimeError("Журнал расходится с наблюдаемыми решениями парного прогона")
    return {"m3_edge": control, "m4_initial_edge": initial, "m4_final_edge": final,
            "outcome": review.outcome if review else "no_feasible_edge",
            "reason": review.reason if review else "Нет осуществимого перехода на V0."}


def summarize(rows):
    outcomes = Counter(row["outcome"] for row in rows)
    summary = {"pairs": len(rows), "outcomes": dict(outcomes)}
    reviewed = len(rows) - outcomes["no_feasible_edge"]
    summary["reviewed"] = reviewed
    summary["revision_rate_per_review"] = outcomes["revised"] / reviewed if reviewed else None
    summary["reflection_stop_rate_per_pair"] = outcomes["stopped"] / len(rows) if rows else None
    for field in ("m3_edge", "m4_final_edge"):
        actions = [row[field] for row in rows if row[field] is not None]
        matches = actions.count("E1")
        summary[field] = {"actions": len(actions), "consistent_actions": matches,
                          "agreement": matches / len(actions) if actions else None}
    return summary


def experiment(seed=0):
    rows = []
    for group, name, profile in profiles():
        rows.append({"group": group, "profile": name, **run_pair(profile, seed)})
    return {"node": "V0", "tsk_lambda": 0.5, "seed": seed, "criterion_edge": "E1",
            "summary": {g: summarize([row for row in rows if row["group"] == g])
                        for g in ("reference", "grid")}, "pairs": rows}


if __name__ == "__main__":
    print(json.dumps(experiment(), ensure_ascii=False, indent=2))

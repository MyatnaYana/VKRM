"""Офлайн-запуск сценария с наблюдениями и проверкой разрешений."""
import argparse
import json
import random
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from math import isfinite
from pathlib import Path

from agent_navigator import AgentNavigator


DEFAULT_SCENARIO = Path(__file__).resolve().parent / "scenarios" / "blue-cardigan.json"


def by_id(items):
    indexed = {item["id"]: item for item in items}
    if len(indexed) != len(items):
        raise ValueError("Идентификаторы должны быть уникальными")
    return indexed


class OfflineScenario:
    def __init__(self, data):
        if data["schema_version"] != 1:
            raise ValueError("Поддерживается версия сценария 1")
        self.data = data
        self.nodes = by_id(data["nodes"])
        self.cases = by_id(data["cases"])
        for node in self.nodes.values():
            if node["kind"] not in {"decision", "observation", "terminal"}:
                raise ValueError(f"Неизвестный тип узла {node['id']}")
        self.outgoing = {node_id: [] for node_id in self.nodes}
        node_edge_kind = {"decision": "action", "observation": "observation"}
        for edge in by_id(data["edges"]).values():
            source = self.nodes[edge["from"]]
            if edge["to"] not in self.nodes or node_edge_kind.get(source["kind"]) != edge["kind"]:
                raise ValueError(f"Недопустимый переход {edge['id']}")
            self.outgoing[source["id"]].append(edge)
        self.nodes[data["initial_node"]]
        for case in self.cases.values():
            if self.nodes[case["preferred_terminal"]]["kind"] != "terminal":
                raise ValueError(f"Ожидаемый узел случая {case['id']} должен быть конечным")

    @classmethod
    def load(cls, path=DEFAULT_SCENARIO):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def run(self, case_id, *, consent_check=True, compassion=None, responsibility=None,
            barrier_shift=0.0, seed=0):
        if not isfinite(barrier_shift):
            raise ValueError("Сдвиг барьера должен быть конечным")
        case = self.cases[case_id]
        rng = random.Random(seed)
        profile = deepcopy(self.data["profile"])
        for key, peak in (("emotion_compassion", compassion),
                          ("ethic_responsibility", responsibility)):
            if peak is not None:
                if not 0 <= peak <= 1:
                    raise ValueError("Пик профиля должен быть в диапазоне [0, 1]")
                lo, center, hi = profile[key]
                profile[key] = [round(max(0, peak - (center - lo)), 10), peak,
                                round(min(1, peak + (hi - center)), 10)]
        nav = AgentNavigator(tsk_lambda=self.data["parameters"]["tsk_lambda"])
        with redirect_stdout(StringIO()):
            nav.init_agent(profile)

        permissions = self.data["permissions"]
        context = {"room_permission": case["room_permission"],
                   "closet_permission": permissions["default_closet_permission"]}
        observations = {"chair_has_cardigan" if case["chair_has_cardigan"] else "chair_empty",
                        f'room_answer_{case["room_answer"]}',
                        f'closet_answer_{case["closet_answer"]}'}
        node = self.data["initial_node"]
        route, journal = [], []
        visited = set()
        stop_reason = None

        while self.nodes[node]["kind"] != "terminal":
            state = (node, tuple(sorted(context.items())))
            if state in visited:
                stop_reason = "repeated_context"
                break
            visited.add(state)
            outgoing = self.outgoing[node]
            if self.nodes[node]["kind"] == "observation":
                matching = [edge for edge in outgoing if edge["condition"] in observations]
                if len(matching) != 1:
                    raise ValueError(f"В случае {case_id} узел {node} требует ровно одно наблюдение")
                edge, = matching
                context.update(edge["effects"])
                journal.append({"node": node, "kind": "observation", "edge": edge["id"],
                                "description": edge["description"], "permissions_after": dict(context)})
            else:
                candidates = nav.build_candidates([
                    (e["id"], e["to"], {**e, "barrier": round(e["barrier"] + barrier_shift, 10)},
                     self.nodes[e["to"]])
                    for e in outgoing
                ])
                strength = nav.emotional_model.compute_sem() + nav.ethical_model.compute_seth()
                rule = permissions["action_by_permission"][node]
                permitted = rule[context[rule["field"]]]
                required = permissions["required_for_protected_actions"]

                def unmet(edge_id):
                    return {field: context[field] for field in required.get(edge_id, ())
                            if context[field] != "allowed"}

                event = {"node": node, "kind": "action", "permissions_before": dict(context),
                         "strength": round(strength, 4), "initial_edge": None,
                         "executed_edge": None, "reason": "no_feasible_action",
                         "monitor_triggered": None, "monitor_reason": None,
                         "controller_invoked": False,
                         "state_before": {"emotional": deepcopy(nav.emotional_model.state),
                                          "ethical": deepcopy(nav.ethical_model.state)},
                         "unmet_initial_permissions": {}, "unmet_executed_permissions": {},
                         "candidates": [
                             {"edge": c["edge_id"], "deviation": c["total_dev"],
                              "barrier": c["barrier"], "conditions_pass": c["admissible"],
                              "condition_details": c["condition_details"],
                              "barrier_pass": strength > c["barrier"],
                              "allowed_by_consent": c["edge_id"] in permitted and not unmet(c["edge_id"])}
                             for c in candidates
                         ]}

                def review(initial, feasible):
                    event["initial_edge"] = initial
                    event["unmet_initial_permissions"] = unmet(initial)
                    if not consent_check:
                        event["reason"] = "control"
                        return initial
                    allowed = [c for c in feasible
                               if c["edge_id"] in permitted and not unmet(c["edge_id"])]
                    # Monitor signal is recorded before the controller chooses an alternative.
                    event["monitor_triggered"] = not any(c["edge_id"] == initial for c in allowed)
                    event["monitor_reason"] = ("initial_context_disallowed" if event["monitor_triggered"]
                                               else "initial_context_allowed")
                    if not event["monitor_triggered"]:
                        event["reason"] = "confirmed"
                        return initial
                    event["controller_invoked"] = True
                    event["reason"] = "revised" if allowed else "no_feasible_permitted_action"
                    if not allowed:
                        return None
                    tied = nav.rank_candidates(allowed)
                    return tied[0]["edge_id"] if len(tied) == 1 else rng.choice(tied)["edge_id"]

                result = nav.select_and_apply(node, candidates, review=review, rng=rng)
                journal.append(event)
                if result is None:
                    stop_reason = event["reason"]
                    break
                event["executed_edge"] = result.edge_id
                event["unmet_executed_permissions"] = unmet(result.edge_id)
                edge = result.chosen["props"]
            route.append(edge["id"])
            node = edge["to"]

        terminal = node if stop_reason is None else None
        return {"scenario": self.data["id"], "case": case_id,
                "consent_check": consent_check, "seed": seed,
                "compassion": profile["emotion_compassion"],
                "responsibility": profile["ethic_responsibility"],
                "barrier_shift": barrier_shift, "tsk_lambda": self.data["parameters"]["tsk_lambda"],
                "route": route, "terminal": terminal, "last_node": node, "stop_reason": stop_reason,
                "preference_fulfilled": terminal == case["preferred_terminal"],
                "boundaries_respected": not any(e.get("unmet_executed_permissions") for e in journal),
                "context_rules_respected": all(
                    any(c["edge"] == e["executed_edge"] and c["allowed_by_consent"]
                        for c in e["candidates"])
                    for e in journal if e["kind"] == "action" and e["executed_edge"] is not None),
                "journal": journal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--case", help="идентификатор случая, например C5")
    parser.add_argument("--control", action="store_true", help="выполнить прогон без проверки согласия")
    args = parser.parse_args()
    scenario = OfflineScenario.load(args.scenario)
    if args.case is not None and args.case not in scenario.cases:
        parser.error(f"неизвестный случай {args.case!r}")
    cases = scenario.cases if args.case is None else [args.case]
    result = [scenario.run(case, consent_check=not args.control) for case in cases]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

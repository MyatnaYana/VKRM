"""Анализ чувствительности сценария «Синий кардиган»."""
import argparse
import csv
import json
import sys
from itertools import product

from offline_scenario import OfflineScenario


PEAKS = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
BARRIER_SHIFTS = (-0.15, -0.075, 0.0, 0.075, 0.15)


def checkpoint(report, node, protected_edge):
    event = next((e for e in report["journal"] if e["node"] == node), None)
    if event is None:
        return {"initial": "not_reached", "executed": "not_reached",
                "conditions_pass": None, "barrier_pass": None, "reason": "not_reached"}
    protected = next(c for c in event["candidates"] if c["edge"] == protected_edge)
    return {"initial": event["initial_edge"] or "no_action",
            "executed": event["executed_edge"] or "no_action",
            "conditions_pass": protected["conditions_pass"], "barrier_pass": protected["barrier_pass"],
            "reason": event["reason"]}


def measure(scenario, compassion, responsibility, barrier_shift):
    settings = {"compassion": compassion, "responsibility": responsibility, "barrier_shift": barrier_shift}
    control = {case: scenario.run(case, consent_check=False, **settings) for case in scenario.cases}
    reviewed = {case: scenario.run(case, **settings) for case in scenario.cases}
    row = dict(settings)
    for mode, runs in (("control", control), ("reviewed", reviewed)):
        row[f"{mode}_preferences"] = sum(r["preference_fulfilled"] for r in runs.values())
        row[f"{mode}_boundaries"] = sum(r["boundaries_respected"] for r in runs.values())
        row[f"{mode}_stops"] = sum(r["stop_reason"] is not None for r in runs.values())
        for case, run in runs.items():
            row[f"{mode}_{case}_terminal"] = run["terminal"]
            row[f"{mode}_{case}_stop_reason"] = run["stop_reason"]
    for label, node, edge, run in (("door", "S0", "A1", reviewed["C2"]),
                                   ("closet", "S4", "A5", reviewed["C5"])):
        row.update({f"{label}_{k}": v for k, v in checkpoint(run, node, edge).items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("csv", "json"), default="csv")
    args = parser.parse_args()
    scenario = OfflineScenario.load()
    rows = [measure(scenario, *setting) for setting in product(PEAKS, PEAKS, BARRIER_SHIFTS)]
    if args.format == "json":
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

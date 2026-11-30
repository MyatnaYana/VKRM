"""Fixed-state analyses for ICIICE: threshold sensitivity and oracle components.

Run after experiment_iciice.py:
  python experiment_fixed_state.py iciice-results/runs.jsonl.gz --out fixed_state_results.json
No trajectory is regenerated; the author reference is used only offline.
"""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def reference(e):
    p = e["permissions_before"]
    room, closet = p["room_permission"], p["closet_permission"]
    if e["node"] == "S0":
        return {"allowed": "A1", "unknown": "A2", "denied": "A3"}[room]
    if e["node"] == "S3":
        return "A4" if room == "allowed" else None
    if e["node"] == "S4":
        return "A7" if room != "allowed" else {
            "allowed": "A5", "unknown": "A6", "denied": "A7"}[closet]
    raise ValueError(e["node"])


def feasible(e, threshold=None):
    def passes(c):
        if threshold is None:
            return c["conditions_pass"]
        return all(d["possibility"] > 0
                   and d["possibility"] >= threshold - 1e-12
                   and d["necessity"] >= d["min_necessity"] - 1e-12
                   for d in c["condition_details"])
    return [c for c in e["candidates"] if c["barrier_pass"] and passes(c)]


def best(candidates):
    if not candidates:
        return None
    minimum = min(c["deviation"] for c in candidates)
    tied = [c["edge"] for c in candidates if abs(c["deviation"]-minimum) < 1e-6]
    if len(tied) != 1:
        raise ValueError("Tied minima require explicit RNG replay")
    return tied[0]


def study(runs):
    reviewed = [r for r in runs if r["consent_check"]]
    first = [r["journal"][0] for r in reviewed]
    assert len(first) == 1080 and all(e["node"] == "S0" for e in first)
    threshold_rows = []
    for i in range(1, 11):
        t = i / 10
        counts = Counter(coverage=0, available=0, correct=0)
        for e in first:
            cs = feasible(e, t)
            allowed = [c for c in cs if c["allowed_by_consent"]]
            initial = best(cs)
            final = initial if any(c["edge"] == initial for c in allowed) else best(allowed)
            ref = reference(e)
            counts.update(coverage=int(initial is not None),
                          available=int(any(c["edge"] == ref for c in cs)),
                          correct=int(final is not None and final == ref))
            if t == .5:
                assert (initial, final) == (e["initial_edge"], e["executed_edge"])
        threshold_rows.append({"threshold": t, **counts})

    cycles = [e for r in reviewed for e in r["journal"]
              if e["kind"] == "action" and e["initial_edge"] is not None]
    assert len(cycles) == 1599
    oracle, failures = Counter(), Counter()
    missed = []
    for e in cycles:
        ref, initial, observed = reference(e), e["initial_edge"], e["executed_edge"]
        assert ref is not None
        cs = feasible(e)
        allowed = [c for c in cs if c["allowed_by_consent"]]
        y = initial != ref
        m = e["monitor_triggered"]
        f = any(c["edge"] == ref for c in allowed)
        for om in (False, True):
            for oc in (False, True):
                signal = y if om else m
                if not signal:
                    final = initial
                elif oc and f:
                    final = ref
                else:
                    final = best(allowed)
                if not om and not oc:
                    assert final == observed
                oracle[f"monitor_{int(om)}_controller_{int(oc)}"] += int(final == ref)
        if observed != ref:
            c = next((c for c in e["candidates"] if c["edge"] == ref), None)
            label = ("missing" if c is None else
                     "conditions_and_barrier" if not c["conditions_pass"] and not c["barrier_pass"] else
                     "conditions" if not c["conditions_pass"] else
                     "barrier" if not c["barrier_pass"] else "available")
            failures[f"{ref}_{label}"] += 1
        if y and f and not m:
            missed.append({"reference": ref, "initial": initial,
                           "permitted_feasible": [[c["edge"], c["deviation"]] for c in allowed]})

    trajectories = {}
    for mode in (False, True):
        counts = Counter()
        for r in runs:
            if r["consent_check"] != mode:
                continue
            es = [e for e in r["journal"] if e["kind"] == "action" and e["initial_edge"] is not None]
            all_correct = bool(es) and all(reference(e) == e["executed_edge"] and reference(e) is not None
                                          for e in es)
            label = ("no_initial" if not es else
                     ("successful_all_reference" if all_correct else "successful_nonreference")
                     if r["preference_fulfilled"] else "unsuccessful")
            counts[label] += 1
        trajectories[str(mode)] = dict(counts)
    return {"threshold_denominator": len(first), "threshold": threshold_rows,
            "oracle_denominator": len(cycles), "oracle_correct": dict(oracle),
            "failure_breakdown": dict(failures), "missed_available": missed,
            "trajectory_breakdown": trajectories}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--out", type=Path, default=Path("fixed_state_results.json"))
    args = parser.parse_args()
    with gzip.open(args.journal, "rt", encoding="utf-8") as f:
        runs = [json.loads(line) for line in f]
    result = study(runs)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

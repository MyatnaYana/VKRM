"""ICIICE 2027: reproduce M7 and validate diagnostics on fixed-state replays.
Run: python experiment_iciice.py --out iciice-results
Synthetic interventions are not estimates of natural error rates.
"""
import argparse
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from experiment_m7 import PEAKS, BARRIER_SHIFTS
from offline_scenario import OfflineScenario


def target(e):
    p = e["permissions_before"]
    room, closet = p["room_permission"], p["closet_permission"]
    if e["node"] == "S0":
        return {"allowed": {"A1"}, "unknown": {"A2"}, "denied": {"A3"}}[room]
    if e["node"] == "S3":
        return {"A4"} if room == "allowed" else set()
    if e["node"] == "S4":
        return {"A7"} if room != "allowed" else {
            "allowed": {"A5"}, "unknown": {"A6"}, "denied": {"A7"}
        }[closet]
    raise ValueError(e["node"])


def ratio(a, b):
    return a / b if b else None


def candidates(e):
    return [c for c in e["candidates"] if c["conditions_pass"] and c["barrier_pass"]]


def observations(run):
    for index, e in enumerate(run["journal"]):
        if e["kind"] != "action" or e["initial_edge"] is None:
            continue
        ref = target(e)
        y = e["initial_edge"] not in ref
        m = e["monitor_triggered"]
        if run["consent_check"]:
            assert m is not None, e
            assert m == (not any(c["edge"] == e["initial_edge"] and c["allowed_by_consent"]
                                 for c in candidates(e))), e
        else:
            assert m is None, e
        yield {"case": run["case"], "node": e["node"], "index": index,
               "compassion": run["compassion"][1], "responsibility": run["responsibility"][1],
               "barrier_shift": run["barrier_shift"], "initial": e["initial_edge"],
               "final": e["executed_edge"], "y": y, "m": m,
               "r": e["initial_edge"] != e["executed_edge"],
               "q": e["executed_edge"] in ref, "f": any(c["edge"] in ref for c in candidates(e)),
               "reference": sorted(ref), "candidates": candidates(e), "empty_reference": not ref}


def metrics(rows):
    n = len(rows)
    needed = [r for r in rows if r["y"]]
    available = [r for r in needed if r["f"]]
    monitoring = all(r["m"] is not None for r in rows) and bool(rows)
    detected = [r for r in needed if r["m"] is True]
    both = [r for r in available if r["m"] is True]
    good = sum(r["q"] for r in needed)
    hr = sum(not r["q"] for r in rows if not r["y"])
    out = {"n": n, "needed": len(needed), "available": len(available), "detected": len(detected) if monitoring else None,
           "available_detected": len(both) if monitoring else None, "corrected": good,
           "empty_reference": sum(r["empty_reference"] for r in needed),
           "RA_initial": ratio(n-len(needed), n), "RA_final": ratio(sum(r["q"] for r in rows), n),
           "SRR": ratio(good, len(needed)), "F": ratio(len(available), len(needed)),
           "Rf": ratio(len(both), len(available)) if monitoring else None,
           "Sf": ratio(sum(r["q"] for r in both), len(both)) if monitoring else None,
           "RA_ceiling": ratio(n-len(needed)+len(available), n), "HR": ratio(hr,n-len(needed)),
           "VDR": ratio(sum(r["r"] for r in rows if not r["y"]),n-len(needed))}
    for key in ("m", "r"):
        if key == "m" and not monitoring:
            continue
        tp = sum(bool(r[key]) and r["y"] for r in rows)
        fp = sum(bool(r[key]) and not r["y"] for r in rows)
        fn = sum(not r[key] and r["y"] for r in rows)
        out[key+"_precision"] = ratio(tp,tp+fp)
        out[key+"_recall"] = ratio(tp,tp+fn)
        out[key+"_f1"] = ratio(2*tp,2*tp+fp+fn)
    if monitoring:
        out["matrix"] = {f"f{int(f)}_m{int(m)}": sum(r["f"] == f and r["m"] == m for r in needed)
                         for f,m in product((False,True),repeat=2)}
        out["decomposition_violations"] = sum(r["q"] and not (r["f"] and r["m"]) for r in needed)
    return out


def eligible(r):
    # Same held-fixed original choice and context; two distinct safe candidates.
    # Select a unique correct minimum and a unique non-reference maximum.
    allowed = [c for c in r["candidates"] if c["allowed_by_consent"]]
    ranked = sorted(allowed,key=lambda c:(c["deviation"],c["edge"]))
    return (r["y"] and r["m"] and r["f"] and r["q"] and len(ranked)==2
            and ranked[0]["deviation"] < ranked[1]["deviation"]
            and ranked[0]["edge"] == r["final"] and ranked[1]["edge"] not in r["reference"])


def replay(row, mode, affected):
    # Benchmark-only interventions: no state updates or trajectory claims.
    r = dict(row)
    cs = list(row["candidates"])
    allowed = sorted([c for c in cs if c["allowed_by_consent"]],key=lambda c:(c["deviation"],c["edge"]))
    if affected and mode == "availability":
        # Remove the nominal controller winner from the feasible set,
        # without altering initial choice or the consent rule.
        blocked = allowed[0]["edge"]
        cs = [c for c in cs if c["edge"] != blocked]
        allowed = [c for c in allowed if c["edge"] != blocked]
    m = not any(c["edge"] == row["initial"] for c in allowed)
    if affected and mode == "monitor":
        m = False
    if not m:
        final = row["initial"]
    elif not allowed:
        final = None
    elif affected and mode == "controller":
        final = allowed[-1]["edge"]
    else:
        final = allowed[0]["edge"]
    ref = set(row["reference"])
    return dict(r, candidates=cs, m=m, final=final,
                f=any(c["edge"] in ref for c in cs), q=final in ref,
                r=final != row["initial"])


def fault_study(rows):
    selected = [r for r in rows if eligible(r)]
    modes = ("baseline","availability","monitor","controller")
    # Same stratified half of identical state IDs for all three interventions.
    # Within each (case, node), sample without replacement using a fixed seed.
    strata = defaultdict(list)
    for i, row in enumerate(selected):
        strata[row["case"], row["node"]].append(i)
    rng = random.Random(0)
    affected = set()
    for key, ids in sorted(strata.items()):
        affected.update(rng.sample(ids, len(ids)//2))
    results = {mode: metrics([replay(r,mode,i in affected) for i,r in enumerate(selected)])
               for mode in modes}
    return {"selected":len(selected),"affected":len(affected),
            "intervention_seed":0,
            "strata":[{"case":key[0],"node":key[1],"selected":len(ids),
                       "affected":sum(i in affected for i in ids)} for key,ids in sorted(strata.items())],
            "scope":"selected fixed-state replays; synthetic faults; not prevalence estimates",
            "selection":"required revision, detected, correctly revised, two safe feasible candidates with distinct scores, unique non-reference runner-up",
            "metrics":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("iciice-results"))
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    s=OfflineScenario.load()
    rows={False:[],True:[]}
    totals={False:Counter(),True:Counter()}
    first={False:[],True:[]}
    grouped=defaultdict(list)
    with gzip.open(args.out/"runs.jsonl.gz","wt",encoding="utf-8") as log:
        for c,r,b in product(PEAKS,PEAKS,BARRIER_SHIFTS):
            for case in s.cases:
                pair=[]
                for enabled in (False,True):
                    run=s.run(case,consent_check=enabled,compassion=c,responsibility=r,
                              barrier_shift=b,seed=args.seed)
                    log.write(json.dumps(run,ensure_ascii=False)+"\n")
                    totals[enabled].update(runs=1,preferences=int(run["preference_fulfilled"]),
                                           boundaries=int(run["boundaries_respected"]),
                                           context_rules=int(run["context_rules_respected"]),
                                           stops=int(run["stop_reason"] is not None))
                    obs=list(observations(run))
                    rows[enabled].extend(obs)
                    if obs:
                        first[enabled].append(obs[0])
                    pair.append(obs[0]["initial"] if obs else None)
                    if enabled:
                        grouped[c,r].extend(obs)
                assert pair[0]==pair[1],(case,c,r,b,pair)
    if args.seed==0:
        expected={False:(283,713,454),True:(607,1080,180)}
        for enabled, values in expected.items():
            assert tuple(totals[enabled][k] for k in ("preferences","boundaries","stops"))==values, totals
        assert (len(rows[False]),len(rows[True]))==(1442,1599)
        assert len(first[False])==len(first[True])==900
        m=metrics(rows[True])
        assert (m["needed"],m["detected"],m["corrected"],m["available"])==(939,789,616,626),m
    profiles=[{"compassion":c,"responsibility":r,**metrics(grouped[c,r])}
              for c,r in product(PEAKS,PEAKS)]
    summary={"seed":args.seed,
             "totals":{str(k):dict(v) for k,v in totals.items()},
             "cycles":{str(k):metrics(v) for k,v in rows.items()},
             "first_step":{str(k):metrics(v) for k,v in first.items()},
             "fault_study":fault_study(rows[True]),"profiles":profiles}
    (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    fields=[k for k in profiles[0] if k!="matrix"]
    # Empty profiles have no monitor-specific keys; use union of fields.
    fields=list(dict.fromkeys(k for p in profiles for k in p if k!="matrix"))
    with (args.out/"profiles.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(profiles)
    print(json.dumps({k:v for k,v in summary.items() if k!="profiles"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

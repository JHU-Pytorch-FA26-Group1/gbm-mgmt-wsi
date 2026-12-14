"""Confirm sufficient N for the two population sensitivities using remaining MC error budget.

Primary checks are closed before registration. All spent error, including failed
attempts, is charged. Fresh secondary checks spend only the remaining .05 budget.
Conditional union bounds therefore protect the combined 36 recommendations.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from scipy.stats import beta
import mgmt_power_followup as study


def candidate(curve):
    """Pick a sufficient candidate; never claim it is the minimum cohort size."""
    passing=[r for r in curve if r["target_met"]]
    if not passing:
        return int(25*math.ceil(1.25*max(r["patients"] for r in curve)/25))
    failed=[r["patients"] for r in curve if not r["target_met"]]
    if not failed:
        return min(r["patients"] for r in passing)
    lower=max(failed)
    higher=[r["patients"] for r in passing if r["patients"]>lower]
    if not higher:
        return int(25*math.ceil(1.25*lower/25))
    upper=min(higher)
    return upper if upper-lower<=50 else int(25*math.ceil((lower+upper)/50))


def check(job):
    folder=Path(job["out"])/"sensitivity_confirmation";folder.mkdir(exist_ok=True)
    path=folder/(study.key(job)+f"_round{job['round']}.npz")
    pvalues,statistics,summaries=[],[],[];previous=0.
    if path.exists():
        with np.load(path,allow_pickle=False) as d:
            if str(d["signature"])!=job["signature"]:raise ValueError("Checkpoint signature mismatch")
            pvalues=d["pvalues"].tolist();statistics=d["mmd2"].tolist();summaries=list(d["fold_summaries"]);previous=float(d["seconds"])
    start=time.perf_counter()
    for i in range(len(pvalues),5000):
        if time.time()>job["stop_at"]:break
        p,stat,details=study.one_replicate(job,2000000+job["round"]*100000+i)
        pvalues.append(p);statistics.append(stat);summaries.append(details)
        if (i+1)%100==0:study.save_checkpoint(path,job,pvalues,statistics,summaries,previous+time.perf_counter()-start)
    seconds=previous+time.perf_counter()-start
    if not pvalues:return None
    study.save_checkpoint(path,job,pvalues,statistics,summaries,seconds)
    r=study.summary(job,np.asarray(pvalues),np.asarray(statistics),seconds)
    lower=float(beta.ppf(job["mc_error_spent"],r["detections"],r["replicates"]-r["detections"]+1)) if r["detections"] else 0.
    r.update({"round":job["round"],"mc_error_spent":job["mc_error_spent"],"protected_mc_lower":lower,
              "confirmed_sufficient":r["replicates"]==5000 and lower>=.8})
    study.atomic_json(path.with_suffix(".json"),r)
    return r


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--budget-seconds",type=int,default=5400)
    parser.add_argument("--register-only",action="store_true")
    args=parser.parse_args();root=args.out
    primary=[json.loads(p.read_text()) for p in (root/"confirmation").glob("*.json")]
    assert sum(r["confirmed_sufficient"] for r in primary)==12
    assert all(r["replicates"]==5000 for r in primary)
    spent=sum(r["mc_error_spent"] for r in primary);remaining=.05-spent
    assert remaining>0
    protocol_path=root/"sensitivity_confirmation_protocol.json"
    if not protocol_path.exists():
        study.atomic_json(protocol_path,{"registered_utc":datetime.now(timezone.utc).isoformat(),
            "primary_checks_closed":True,"primary_checks":len(primary),"primary_error_spent_including_failures":spent,
            "remaining_error_budget":remaining,"secondary_curves":24,"maximum_rounds":4,
            "error_per_secondary_attempt":"remaining_error_budget / (24 * 2**round)",
            "candidate_rule":"above all failing tested points; midpoint of a bracket wider than 50 patients, rounded up to 25; otherwise passing upper point; if none pass, 1.25 times maximum tested N",
            "next_candidate":"increase by max(25, 5% of N rounded up to 25) after failed confirmation",
            "replicates":5000,"seed_index_offset":"2000000 + round*100000 + replicate_index",
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "interpretation":"Sequentially allocated, predictable error spending with fresh cohorts; combined primary/secondary Monte Carlo overstatement probability at most .05. This is conditional on the generators, not a biological recruitment confidence statement."})
    else:
        protocol=json.loads(protocol_path.read_text())
        assert abs(protocol["remaining_error_budget"]-remaining)<1e-14
    if args.register_only:
        print(json.dumps({"spent_primary":spent,"remaining_for_secondary":remaining,"maximum_combined_spending":spent+remaining*sum(1/2**j for j in range(1,5))}));return
    manifest=json.loads((root/"manifest.json").read_text());curves=study.read_results(root)
    stop_at=time.time()+args.budget_seconds
    for round_no in range(1,5):
        old=[json.loads(p.read_text()) for p in (root/"sensitivity_confirmation").glob("*.json")]
        jobs=[]
        for mode in ("site_balanced","bootstrap_refit"):
            for arm in study.ARMS:
                for pc in (1,5):
                    for effect in (.35,.65,1.):
                        records=[r for r in old if r["mode"]==mode and r["arm"]==arm and r["pc"]==pc and r["shift"]==effect]
                        if any(r["confirmed_sufficient"] for r in records):continue
                        if any(r["round"]==round_no and r["replicates"]>=5000 for r in records):continue
                        if round_no==1:
                            curve=[r for r in curves if r["mode"]==mode and r["arm"]==arm and r["pc"]==pc and r["shift"]==effect]
                            if not curve:continue
                            n=candidate(curve)
                        else:
                            previous=next((r for r in records if r["round"]==round_no-1),None)
                            if previous is None:continue
                            n=previous["patients"]+max(25,int(25*math.ceil(.05*previous["patients"]/25)))
                        jobs.append({"mode":mode,"arm":arm,"pc":pc,"shift":effect,"patients":n,"round":round_no,
                                     "out":str(root.resolve()),"signature":manifest["signature"],"stop_at":stop_at,
                                     "mc_error_spent":remaining/(24*2**round_no)})
        if jobs:
            print('Fresh sensitivity confirmations:',len(jobs),'round',round_no,flush=True)
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),initializer=study.initialize,initargs=(str(args.archive.resolve()),)) as pool:
                for future in as_completed([pool.submit(check,j) for j in jobs]):
                    r=future.result()
                    if r is not None:print(f"{r['mode']} {r['arm']} PC{r['pc']} d={r['shift']:.2f}: N={r['patients']} power={r['power']:.4f} protected lower={r['protected_mc_lower']:.4f} pass={r['confirmed_sufficient']}",flush=True)
        records=[json.loads(p.read_text()) for p in sorted((root/"sensitivity_confirmation").glob("*.json"))]
        study.csv_write(root/"sensitivity_independent_confirmation.csv",records)
        if time.time()>stop_at:break


if __name__=="__main__":main()

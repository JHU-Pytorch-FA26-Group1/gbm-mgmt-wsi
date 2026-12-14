"""Independent Monte Carlo confirmation of primary sufficient cohort sizes.

Discovery curve points select candidate N. Fresh cohorts confirm sufficiency with
an exact one-sided binomial lower bound. Alpha spending protects the full set of
12 primary recommendations against Monte Carlo overstatement at familywise .05.
This is conditional on the empirical generator, not a population recruitment CI.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import beta
import mgmt_power_followup as study

PROTOCOL = {"replicates_per_confirmation": 5000, "recommendations": 12,
            "familywise_mc_error": .05, "maximum_rounds": 4,
            "round_error": ".05 / (12 * 2**round), round starts at 1",
            "bound": "one-sided exact Clopper-Pearson lower bound",
            "acceptance": "lower bound >= .80 after all 5000 fresh cohorts",
            "next_candidate": "increase total N by 25 after a failed confirmation",
            "replicate_seed_offset": "1000000 + round*100000 + replicate_index",
            "interpretation": "Monte Carlo familywise protection conditional on the prespecified generator; not a confidence statement about the actual biological effect."}


def confirmation(job):
    root = Path(job["out"]) / "confirmation"
    root.mkdir(exist_ok=True)
    path = root / (study.key(job) + f"_round{job['round']}.npz")
    pvalues, mmd, summaries = [], [], []
    previous_seconds = 0.
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if str(d["signature"]) != job["signature"]:
                raise ValueError("Confirmation checkpoint identity differs")
            pvalues = d["pvalues"].tolist(); mmd = d["mmd2"].tolist()
            summaries = list(d["fold_summaries"]); previous_seconds = float(d["seconds"])
    started = time.perf_counter()
    for i in range(len(pvalues), PROTOCOL["replicates_per_confirmation"]):
        if time.time() > job["stop_at"]:
            break
        p, stat, detail = study.one_replicate(job, 1000000 + job["round"] * 100000 + i)
        pvalues.append(p); mmd.append(stat); summaries.append(detail)
        if (i+1) % 100 == 0:
            study.save_checkpoint(path, job, pvalues, mmd, summaries, previous_seconds + time.perf_counter() - started)
    seconds = previous_seconds + time.perf_counter() - started
    study.save_checkpoint(path, job, pvalues, mmd, summaries, seconds)
    result = study.summary(job, np.array(pvalues), np.array(mmd), seconds)
    error = .05 / (12 * 2**job["round"])
    k, n = result["detections"], result["replicates"]
    lower = float(beta.ppf(error, k, n-k+1)) if k else 0.
    result.update({"round": job["round"], "mc_error_spent": error,
                   "simultaneous_mc_lower": lower,
                   "confirmed_sufficient": n == PROTOCOL["replicates_per_confirmation"] and lower >= .8})
    study.atomic_json(path.with_suffix(".json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--budget-seconds", type=int, default=3600)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.out/"manifest.json").read_text())
    protocol_path = args.out/"confirmation_protocol.json"
    if not protocol_path.exists():
        study.atomic_json(protocol_path, {**PROTOCOL, "registered_utc": datetime.now(timezone.utc).isoformat(),
                                         "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                         "main_protocol_signature": manifest["signature"]})
    if args.register_only:
        print("Independent confirmation protocol registered before final crossing selection."); return
    stop_at = time.time() + args.budget_seconds
    curves = study.read_results(args.out)
    for round_no in range(1, PROTOCOL["maximum_rounds"]+1):
        completed = [json.loads(p.read_text()) for p in (args.out/"confirmation").glob("*.json")]
        jobs=[]
        for arm in study.ARMS:
            for pc in (1,5):
                for effect in (.35,.65,1.):
                    old=sorted((r for r in completed if r["arm"]==arm and r["pc"]==pc and r["shift"]==effect),key=lambda r:r["round"])
                    if any(r["confirmed_sufficient"] for r in old):continue
                    if any(r["round"]==round_no and r["replicates"]>=5000 for r in old):continue
                    if round_no>1:
                        previous=next((r for r in old if r["round"]==round_no-1),None)
                        if previous is None:continue
                        n=previous["patients"]+25
                    else:
                        passing=[r for r in curves if r["mode"]=="empirical" and r["arm"]==arm and r["pc"]==pc and r["shift"]==effect and r["target_met"]]
                        if not passing:continue
                        n=min(r["patients"] for r in passing)
                    jobs.append({"mode":"empirical","arm":arm,"pc":pc,"shift":effect,"patients":n,
                                 "round":round_no,"out":str(args.out.resolve()),"signature":manifest["signature"],"stop_at":stop_at})
        if jobs:
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),initializer=study.initialize,initargs=(str(args.archive.resolve()),)) as pool:
                for result in as_completed([pool.submit(confirmation,j) for j in jobs]):
                    r=result.result()
                    print(f"Confirmation {r['arm']} PC{r['pc']} {r['shift']:.2f} SD: N={r['patients']}, power={r['power']:.4f}, protected lower={r['simultaneous_mc_lower']:.4f}, pass={r['confirmed_sufficient']}",flush=True)
        records=[json.loads(p.read_text()) for p in sorted((args.out/"confirmation").glob("*.json"))]
        study.csv_write(args.out/"independent_confirmation.csv",records)
        if time.time()>stop_at:break


if __name__=="__main__":
    main()

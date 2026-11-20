"""Once-only scheduler accounting, including unsuccessful/partial allocations."""
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess

from t5_adaptation.common import atomic_json, read_json
from .paths import ACCOUNT, ROOT


def write_csv(path,rows):
    assert rows
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def timestamp(value): return datetime.fromisoformat(value.replace("Z","+00:00")).timestamp()


def audit():
    rows=[]
    intervals={"V1":[],"V2":[]}
    submitted={"V1":[],"V2":[]}
    ids=set()
    for path in sorted((ROOT/"jobs").glob("*.submission.json")):
        receipt=read_json(path)
        job=receipt["id"]
        assert receipt["account"]==ACCOUNT and job not in ids
        ids.add(job)
        v=json.loads(subprocess.check_output(["eai","job","get","--account",ACCOUNT,job,"--format","json"],text=True))
        assert v["account"]==ACCOUNT
        atomic_json(ROOT/"jobs"/(v["name"]+".terminal.json"),v)
        cmd=v["command"][-1]
        if "direct_l5.anchors" in cmd: stage="shared source scores"
        elif "direct_l5.smoke" in cmd: stage="shared disposable verification"
        elif "direct_l5.train" in cmd: stage=cmd.split("--arm ")[1].split()[0]
        elif "direct_l5.evaluate" in cmd: stage="generation and supporting evaluation"
        elif "direct_l5.features" in cmd: stage="MAUVE features"
        else: raise ValueError(cmd)
        if stage in submitted: submitted[stage].append(timestamp(v["created"]))
        for i,r in enumerate(v.get("runs") or [{}]):
            start,end=r.get("startedOn"),r.get("endedOn")
            assert (start is None and end is None) or bool(end), f"Allocation still running: {job}"
            s,e=(timestamp(start),timestamp(end)) if start else (0.,0.)
            gpu=v["resources"]["gpu"]
            rows.append({"stage":stage,"attempt":v["name"],"job_id":job,"run":i+1,"state":r.get("state",v["state"]),
                         "account":v["account"],"H100s":gpu,"requested_cpus":v["resources"]["cpu"],"RAM_GB":v["resources"]["mem"],
                         "start_utc":start,"end_utc":end,"wall_seconds":e-s,"H100_hours":gpu*(e-s)/3600,
                         "exit_code":r.get("exitCode"),"basis":"scheduler startedOn to endedOn, including startup"})
            if stage in intervals and start: intervals[stage].append((s,e))
    overlap=sum(max(0.,min(e,h)-max(s,g)) for s,e in intervals["V1"] for g,h in intervals["V2"])
    progress_path=ROOT/"treatment_progress.jsonl"
    observed=None
    if progress_path.exists():
        points=[json.loads(line) for line in progress_path.read_text().splitlines()]
        together=[p["utc_posix"] for p in points if 0<p["V1"]<2000 and 0<p["V2"]<2000]
        observed=sum(max(0.,min(e,h,max(together))-max(s,g,min(together))) for s,e in intervals["V1"] for g,h in intervals["V2"]) if together else 0.
    scoring=read_json(ROOT/"mauve/scoring.json")
    rows+=[{"stage":"input validation, data plan and Base artifact verification","H100s":0,"H100_hours":0.,"basis":"local CPU; no cluster allocation; elapsed time uninstrumented"},
           {"stage":"official MAUVE clustering","H100s":0,"H100_hours":0.,"wall_seconds":scoring["ended"]-scoring["started"],"basis":"local CPU run wall time"},
           {"stage":"historical MAUVE reference, cached Base-4 features, saved Base texts and GenPPL","H100s":0,"H100_hours":0.,"basis":"reused; historical allocations excluded"}]
    short_path=ROOT/"smoke/shortest_sources.json"
    if short_path.exists():
        short=read_json(short_path)
        rows.append({"stage":"shortest-source scorer verification","H100s":0,"H100_hours":0.,"wall_seconds":short["end"]-short["start"],"basis":"local CPU; two source lengths"})
    recovery=read_json(ROOT/"CHECKPOINT_AUDIT.json")
    rows.append({"stage":"recovery file verification","H100s":0,"H100_hours":0.,"wall_seconds":recovery["end"]-recovery["start"],"basis":"local CPU; all recovery hashes"})
    write_csv(ROOT/"compute.csv",rows)
    result={"scheduler_gpu_hours":sum(r["H100_hours"] for r in rows),"treatment_overlap_seconds":overlap,"observed_in_training_window_overlap_seconds":observed,
        "initial_treatment_submission_gap_seconds":abs(min(submitted["V1"])-min(submitted["V2"])),
        "intervals":intervals,"job_count":len(ids),"by_stage":{t:sum(r["H100_hours"] for r in rows if r["stage"]==t) for t in sorted({r["stage"] for r in rows})},
        "unsuccessful_gpu_hours":sum(r["H100_hours"] for r in rows if r.get("job_id") and r.get("state")!="SUCCEEDED")}
    atomic_json(ROOT/"compute_summary.json",result)
    return result

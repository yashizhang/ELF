"""Advance fixed stages as their source artifacts and scheduler receipts become available."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import re
import subprocess
import time

from .paths import ACCOUNT, PROJECT, ROOT
from t5_adaptation.common import file_hash, read_json


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--account",choices=[ACCOUNT],required=True)
    cli.add_argument("--eval-release",required=True)
    args=cli.parse_args()
    lock=(ROOT/"jobs/coordinator.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    smoke=read_json(ROOT/"smoke/passed.json")
    train_release=smoke["release"]
    assert smoke["passed"] and smoke["plan_sha256"]==file_hash(ROOT/"plan.json")
    eval_release=args.eval_release
    for release in (eval_release,train_release): assert (ROOT/"releases"/release).is_dir()
    py=str(PROJECT/".venv-gpu/bin/python")
    last={}
    def receipt(label):
        names=sorted((ROOT/"jobs").glob(f"elf_dl5_{label}_*.submission.json"))
        names=[p for p in names if re.fullmatch(r"elf_dl5_"+label+r"_\d+\.submission\.json",p.name)]
        return read_json(names[-1]) if names else None
    def state(label):
        rec=receipt(label)
        if not rec: return None
        assert rec["account"]==args.account==ACCOUNT
        if last.get(label)==(rec["id"],"SUCCEEDED"): return "SUCCEEDED"
        raw=subprocess.check_output(["eai","job","get","--account",args.account,rec["id"],"--fields","state","--no-header"],text=True)
        value=raw.strip()
        if last.get(label)!=(rec["id"],value):
            print(label,rec["id"],value,flush=True); last[label]=(rec["id"],value)
        if value in ("FAILED","CANCELLED","INTERRUPTED"):
            raise RuntimeError(f"{label} {rec['id']} reached {value}")
        return value
    def launch(label,stage,release,work):
        if receipt(label): return
        assert args.account==ACCOUNT
        path=ROOT/"releases"/release
        subprocess.run([py,"-m","direct_l5.submit","--account",args.account,"--release",release,"--stage",stage,"--label",label,"--",*work],
                       cwd=path,env=os.environ|{"PYTHONPATH":f"{path}:{path}/src"},check=True)
    while True:
        co=state("control")
        anc=state("anchors")
        if co=="SUCCEEDED":
            assert read_json(ROOT/"Control/completed.json")["updates"]==2000
            if anc=="SUCCEEDED":
                assert read_json(ROOT/"anchors/manifest.json")["sources"]==128000
                with ThreadPoolExecutor(2) as pool:
                    list(pool.map(lambda a:launch(a.lower(),"train",train_release,["--arm",a]),("V1","V2")))
            launch("eval_control","evaluate",eval_release,["--arms","Control"])
        if state("eval_control")=="SUCCEEDED":
            launch("features_control","features",eval_release,["--arms","Base","Control"])
        treatments=[state(a) for a in ("v1","v2")]
        if treatments==["SUCCEEDED","SUCCEEDED"]:
            for arm in ("V1","V2"): assert read_json(ROOT/arm/"completed.json")["updates"]==2000
            launch("eval_treat","evaluate",eval_release,["--arms","V1","V2"])
        if state("eval_treat")=="SUCCEEDED":
            launch("features_treat","features",eval_release,["--arms","V1","V2"])
        if state("features_control")=="SUCCEEDED" and state("features_treat")=="SUCCEEDED": break
        time.sleep(45)
    path=ROOT/"releases"/eval_release
    env=os.environ|{"PYTHONPATH":f"{path}:{path}/src:{ROOT.parent/'mauve_saved_outputs/deps'}","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    subprocess.run([py,"-u","-m","direct_l5.score"],cwd=path,env=env,check=True)
    print("All GPU stages and 24 pooled MAUVE comparisons finished.",flush=True)


if __name__=="__main__":
    main()

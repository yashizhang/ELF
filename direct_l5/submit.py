"""Validate an account-explicit dry run and submit a pinned, single-node EAI job."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

import yaml
from .paths import ACCOUNT, ART, ROOT, FEW_RELEASE, PROJECT

IMAGE="docker.io/pytorch/pytorch@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755"


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--account",choices=[ACCOUNT],required=True)
    cli.add_argument("--release",required=True)
    cli.add_argument("--stage",choices=["anchors","smoke","train","evaluate","features"],required=True)
    cli.add_argument("--label",required=True)
    cli.add_argument("work_args",nargs=argparse.REMAINDER)
    args=cli.parse_args()
    release=ROOT/"releases"/args.release
    assert release.is_dir() and len(args.release)==40
    jobs=ROOT/"jobs"
    jobs.mkdir(exist_ok=True)
    name=f"elf_dl5_{args.label}_{int(time.time())}"
    gpu=1 if args.stage=="features" else 8
    cpu,mem=(16,128) if gpu==1 else (64,640)
    py=str(PROJECT/".venv-gpu/bin/python")
    params=[py,"-u"]
    if gpu==8: params+=["-m","torch.distributed.run","--standalone","--nnodes=1","--nproc-per-node=8"]
    params+=["-m","direct_l5."+args.stage]+[x for x in args.work_args if x!="--"]
    env={"PYTHONPATH":f"{release}:{release}/src:{FEW_RELEASE}:{ART/'mauve_saved_outputs/deps'}",
         "PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"4","TOKENIZERS_PARALLELISM":"false",
         "CC":str(ART/"compiler/bin/x86_64-conda-linux-gnu-cc"),"CXX":str(ART/"compiler/bin/x86_64-conda-linux-gnu-c++"),
         "CUBLAS_WORKSPACE_CONFIG":":4096:8","NCCL_ALGO":"Ring","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "DIRECT_ACCOUNT":args.account,"DIRECT_RELEASE":args.release,"DIRECT_ATTEMPT":name,"PIVOT_RELEASE":FEW_RELEASE.name}
    if args.stage=="features":
        env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",DISABLE_TQDM="1")
    if args.stage=="evaluate":
        env.update(TORCHINDUCTOR_CACHE_DIR=str(ROOT/"evaluation/inductor"),TRITON_CACHE_DIR=str(ROOT/"evaluation/triton"),
                   PIVOT_ACCOUNT=ACCOUNT)
    base=["eai","job","new","--account",args.account,"--preemptable","--gpu",str(gpu),"--gpu-model-filter","H100","--cpu",str(cpu),"--mem",str(mem),
          "--data","snow.home.yashi_zhang:/home/toolkit:rw","--image",IMAGE,"--name",name,"--workdir",str(release)]
    for k,v in env.items(): base+=["--env",f"{k}={v}"]
    command=["--","/bin/bash","-c",f"exec {shlex.join(params)} > {shlex.quote(str(jobs/(name+'.log')))} 2>&1"]
    assert base.count("--account")==1 and base[base.index("--account")+1]==ACCOUNT
    dry=subprocess.check_output(base+["--dry-run"]+command,text=True)
    spec=yaml.safe_load(dry)
    assert spec["resources"]["gpu"]==gpu and spec["resources"]["gpuModel"]=="H100" and spec["resources"]["cpu"]==cpu and spec["resources"]["mem"]==mem
    assert f"DIRECT_ACCOUNT={ACCOUNT}" in spec["environmentVars"] and spec["workdir"]==str(release) and spec["command"]==command[1:]
    assert spec.get("account",ACCOUNT)==ACCOUNT
    (jobs/(name+".yml")).write_text(dry)
    args_submit=base+["--format","json"]+command
    (jobs/(name+".command.json")).write_text(json.dumps(args_submit,indent=2))
    proc=subprocess.run(args_submit,check=True,text=True,capture_output=True)
    receipt=json.loads(proc.stdout)
    assert receipt["account"]==ACCOUNT and receipt["resources"]["gpu"]==gpu
    (jobs/(name+".submission.json")).write_text(json.dumps(receipt,indent=2))
    print(name,receipt["id"],receipt["state"],receipt["account"],flush=True)


if __name__=="__main__":
    main()

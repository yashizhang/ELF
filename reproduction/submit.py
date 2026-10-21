"""Submit only the pinned single reproduction allocation, explicitly under ER."""
import argparse,fcntl,io,json,os,subprocess,tarfile,time
from pathlib import Path
import yaml
from reproduction.common import ROOT,OUTPUT,digest,write_json,read_json
a=argparse.ArgumentParser();a.add_argument("--submit",action="store_true");a.add_argument("--attempt",type=int,default=1);args=a.parse_args()
assert read_json(OUTPUT/"asset-audit.json")["status"]=="passed"
account="snow.research.er";base_name="elf_reproduction_original_t5_20261021";name=base_name if args.attempt==1 else base_name+f"_attempt{args.attempt}"
lock=open(OUTPUT/"submit.lock","w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
raw=subprocess.check_output(["eai","job","ls","--account",account,"--name",base_name,"--state","all","--format","json"],text=True)
jobs=[json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
related=[j for j in jobs if j["name"]==base_name or j["name"].startswith(base_name+"_attempt")]
assert not any(j["state"] in ["QUEUING","QUEUED","RUNNING","CANCELLING"] for j in related),"Existing live reproduction job; refuse duplicate"
jobs=[j for j in related if j["name"]==name]
if jobs:
    print(json.dumps({"existing":[{k:j[k] for k in ["id","name","state","account"]} for j in jobs],"submitted":False}))
    raise SystemExit(0)
assert not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip()
commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
release=OUTPUT/"releases"/commit
if not release.exists():
    release.mkdir(parents=True)
    archive=subprocess.check_output(["git","archive",commit],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as t:t.extractall(release,filter="data")
    (release/"evaluation-release").symlink_to(ROOT/"evaluation-release",target_is_directory=True)
cluster=yaml.safe_load(Path("/home/toolkit/ELF/cluster/eai.yml").read_text())
assert cluster["account"]==account
command=["eai","job","new","--account",account,"--restartable","--name",name,"--image",cluster["image"],
  "--cpu","64","--mem","512","--gpu","8","--gpu-model-filter","H100","--max-run-time","115200",
  "--data",cluster["data"],"--workdir",str(release)]
env={"PYTHONPATH":str(release/"src")+":"+str(release),"PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4",
     "TOKENIZERS_PARALLELISM":"false","CC":cluster["cc"],"CXX":cluster["cxx"],"REPRO_ACCOUNT":account,"REPRO_RELEASE":commit,
     "TORCHINDUCTOR_CACHE_DIR":str(OUTPUT/"inductor"),"TRITON_CACHE_DIR":str(OUTPUT/"triton"),
     "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
for k,v in env.items():command.extend(["--env",k+"="+v])
entry=["/home/toolkit/ELF/.venv-gpu/bin/python","-u","-m","reproduction.pipeline"]
assert command[command.index("--account")+1]=="snow.research.er"
spec=subprocess.check_output(command+["--dry-run","--",*entry],text=True)
(OUTPUT/"job.yml").write_text(spec)
write_json(OUTPUT/"submission-intent.json",{"name":name,"account":account,"commit":commit,"release":str(release),
 "command":command+["--",*entry],"spec_sha256":digest(OUTPUT/"job.yml"),"time":time.time()})
if not args.submit:
    print(json.dumps({"dry_run":True,"account":account,"resources":{"gpu":8,"cpu":64,"ram_gb":512},"commit":commit,"max_runtime_hours":32}))
else:
    raw=subprocess.check_output(command+["--format","json","--",*entry],text=True,stderr=subprocess.PIPE)
    job=json.loads(raw)
    assert job["account"]==account and job["resources"]["gpu"]==8
    receipt={k:job[k] for k in ["id","name","account","state","resources","created"]}
    receipt.update(commit=commit,release=str(release),spec_sha256=digest(OUTPUT/"job.yml"))
    history=read_json(OUTPUT/"submission-history.json") if (OUTPUT/"submission-history.json").exists() else []
    if (OUTPUT/"submission.json").exists():
        prior=read_json(OUTPUT/"submission.json")
        if not any(x["id"]==prior["id"] for x in history):history.append(prior)
    if not any(x["id"]==receipt["id"] for x in history):history.append(receipt)
    write_json(OUTPUT/"submission-history.json",history)
    write_json(OUTPUT/"submission.json",receipt)
    print(json.dumps(receipt))

"""Use the existing audited sampler/scorer at fixed SC=3, without a sweep."""
import argparse, os, time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from guidance_sweep.run import Study
from t5_adaptation.common import read_json,atomic_json
p=argparse.ArgumentParser();p.add_argument("--root",required=True);a=p.parse_args()
root=Path(a.root)
rank=int(os.environ["LOCAL_RANK"]);torch.cuda.set_device(rank)
dist.init_process_group("gloo",timeout=timedelta(hours=2))
assert dist.get_world_size()==8
torch.set_num_threads(4);torch.set_float32_matmul_precision("high")
args=SimpleNamespace(arm="R",phase="confirmation",root=str(root),inputs=str(root/"evaluation-inputs.json"),plan=str(root/"evaluation-plan.json"),selection=None)
(root/"R").mkdir(exist_ok=True)
try:
    study=Study(args,read_json(args.inputs),read_json(args.plan))
    study.run_arm("R",anchor=True)
    if rank==0:atomic_json(root/"evaluation-completed.json",{"state":"completed","samples":6000,"ended":time.time()})
finally:dist.destroy_process_group()

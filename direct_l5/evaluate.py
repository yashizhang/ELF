"""Run only the two prespecified SDE settings on strict-loaded final EMAs."""
import argparse
from datetime import timedelta
import gc
import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

from .paths import ACCOUNT, ARMS, FEW_RELEASE
sys.path[:0]=[str(FEW_RELEASE),str(FEW_RELEASE/"src")]
from pivot_eval.run import Worker
from t5_adaptation.common import atomic_json
from .evaluation_io import CELLS, SEEDS, EVAL, export_arm, verified


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    args=parser.parse_args()
    assert os.environ["DIRECT_ACCOUNT"]==ACCOUNT
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo",timeout=timedelta(hours=4))
    assert dist.get_world_size()==torch.cuda.device_count()==8 and all("H100" in torch.cuda.get_device_name(i) for i in range(8))
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    for arm in args.arms:
        if dist.get_rank()==0: export_arm(arm)
        dist.barrier()
        worker=Worker(SimpleNamespace(root=EVAL,inputs=EVAL/arm/"inputs.json"))
        base,model,cfg,tok=worker.load(arm)
        for cell in CELLS:
            for seed in SEEDS:
                worker.setting(arm,cell,3.,seed,1000,"confirmation",model,cfg,tok)
                if worker.rank==0: verified(arm,cell,seed)
        end=worker.finish_model(base,arm)
        if worker.rank==0: atomic_json(EVAL/arm/"completed.json",{"final_ema_sha256":end,"samples":6000,"cells":list(CELLS),"seeds":list(SEEDS)})
        worker.release_scorer()
        del base,model,cfg,tok,worker
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main()

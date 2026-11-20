"""Score the 250 scheduled OWT batches once and bind their exact source IDs."""
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from datasets import load_from_disk

from equal_length.objective import source_content
from method_b_losses.anchors import membership_hash, serialize, source_key
from posttrain.common import rank, world
from posttrain.data import load_visits
from t5_adaptation.common import atomic_json, file_hash, init_distributed, object_hash, read_json
from teacher_qualification.scorer import PrefixFreeScorer, load_teacher
from .paths import ACCOUNT, CODE, ROOT

DIRECTORY = ROOT / "anchors"


def precision():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def namespace():
    inp = read_json(ROOT / "INPUTS.json")
    return object_hash({"teacher": inp["teacher"]["files"], "contract": file_hash(CODE/"teacher_qualification/scorer_contract_v2.json"),
                        "dataset": read_json(ROOT/"DATA_PLAN.json")["visits_sha256"],
                        "scorer":file_hash(CODE/"teacher_qualification/scorer.py"), "dtype":"original FP32", "serializer":"source_content"})


def ids_for(visits, update, worker):
    return visits[(update-1)*512+worker:update*512:8]


def shard_path(update, worker):
    return DIRECTORY / "shards" / f"u{update:04d}-r{worker}.npz"


def get_shard(update, worker, rows, ns):
    path = shard_path(update,worker)
    with np.load(path, allow_pickle=False) as data:
        assert data["namespace"].item()==ns and np.array_equal(data["rows"],rows)
        assert data["nll"].shape==(64,) and np.isfinite(data["nll"]).all() and (data["nll"]>0).all()
        assert (data["lengths"]>0).all() and (data["lengths"]<=1024).all()
        assert data["keys"].shape==(64,32)
        return {k:data[k] for k in ("rows","nll","lengths","keys")}


def finalize(visits, ns):
    arrays = {k:np.empty(shape,dtype=dt) for k,shape,dt in [
        ("rows",(250,512),np.int64),("nll",(250,512),np.float32),("lengths",(250,512),np.int32),("keys",(250,512,32),np.uint8)]}
    membership=np.empty((250,8),dtype="U64")
    for idx in range(250):
        update=8*(idx+1)
        for worker in range(8):
            d=get_shard(update,worker,ids_for(visits,update,worker),ns)
            for k,arr in arrays.items():
                arr[idx,worker::8]=d[k]
            membership[idx,worker]=membership_hash(d["rows"],d["keys"])
    path=DIRECTORY/"batch_scores.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**arrays,means=arrays["nll"].mean(1,dtype=np.float64),rank_membership=membership)
    os.replace(tmp,path)
    atomic_json(DIRECTORY/"manifest.json",{"namespace":ns,"arrays_sha256":file_hash(path),"batches":250,"sources":128000,
        "scored_content_tokens":int(arrays["lengths"].sum()),"min_length":int(arrays["lengths"].min()),"max_length":int(arrays["lengths"].max()),
        "plan_sha256":file_hash(ROOT/"plan.json"),"release":os.environ["DIRECT_RELEASE"],"aggregation":"arithmetic FP64 mean of 512 per-sequence FP32 NLLs"})


class Cache:
    def __init__(self):
        manifest=read_json(DIRECTORY/"manifest.json")
        path=DIRECTORY/"batch_scores.npz"
        self.namespace=namespace()
        assert self.namespace==manifest["namespace"] and manifest["arrays_sha256"]==file_hash(path)
        with np.load(path,allow_pickle=False) as data:
            self.membership=data["rank_membership"]
            self.means=data["means"]
            self.rows=data["rows"]
            assert np.array_equal(self.means,data["nll"].mean(1,dtype=np.float64))

    def mean(self, update, rows, ids, masks):
        idx=update//8-1
        assert update%8==0 and np.array_equal(rows,self.rows[idx,rank()::8])
        keys=[source_key(source_content(x,m),self.namespace) for x,m in zip(ids.cpu(),masks.cpu())]
        assert membership_hash(rows,keys)==self.membership[idx,rank()]
        return float(self.means[idx])


def main():
    assert os.environ["DIRECT_ACCOUNT"]==ACCOUNT
    device=init_distributed()
    assert world()==torch.cuda.device_count()==8 and "H100" in torch.cuda.get_device_name(device)
    torch.set_num_threads(4)
    precision()
    torch.use_deterministic_algorithms(True)
    visits,spec=load_visits(ROOT)
    dataset=load_from_disk(spec["dataset_path"]).with_format("numpy",columns=["input_ids"])
    ns=namespace()
    (DIRECTORY/"shards").mkdir(parents=True,exist_ok=True)
    scorer=PrefixFreeScorer(load_teacher(read_json(ROOT/"INPUTS.json")["teacher"]["path"],device,torch.float32),32100)
    versions=[p._version for p in scorer.model.parameters()]
    for update in range(8,2001,8):
        rows=ids_for(visits,update,rank())
        path=shard_path(update,rank())
        if path.exists():
            get_shard(update,rank(),rows,ns)
            continue
        tick=time.monotonic()
        seqs=[serialize(x[:1024]) for x in dataset[rows.tolist()]["input_ids"]]
        keys=np.array([np.frombuffer(source_key(x,ns),np.uint8) for x in seqs])
        lengths=np.asarray(list(map(len,seqs)),dtype=np.int32)
        # Stable length sorting reduces padding in the frozen teacher. Restore original row order.
        order=np.argsort(lengths,kind="stable")
        nll=np.empty(64,dtype=np.float32)
        for group in np.array_split(order,8):
            nll[group]=scorer.score_ids([seqs[i] for i in group]).nll.cpu().numpy()
        if update==8:
            sample=int(order[-1])
            single=scorer.score_ids([seqs[sample]]).nll.item()
            assert abs(single-nll[sample])<1e-4
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,namespace=ns,rows=rows,keys=keys,lengths=lengths,nll=nll)
        os.replace(tmp,path)
        if rank()==0 and (update==8 or update%80==0):
            print(f"Anchor batch {update//8}/250, {time.monotonic()-tick:.2f}s/rank batch",flush=True)
    dist.barrier()
    assert not scorer.model.training and all(not p.requires_grad and p.grad is None and p._version==v for p,v in zip(scorer.model.parameters(),versions))
    if rank()==0:
        finalize(visits,ns)
        print("Verified 128000 source scores.",flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main()

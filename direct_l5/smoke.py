"""Disposable preproduction checks on default native draws, long OWT rows and actual DDP."""
import gc
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from equal_length.objective import source_content
from method_b_losses.anchors import membership_hash, source_key
from method_b_losses.losses import fluency_loss
from posttrain.common import atomic_json, file_hash, rank, seed_update, state_hash, world
from posttrain.data import loader
from posttrain.gradient_checks import distributed_reduction_checks
from posttrain.smoke import native_parity
from t5_adaptation.common import init_distributed
from utils.data_utils import prepare_batch
from .anchors import get_shard, ids_for, namespace
from .objective import Teacher
from .paths import ROOT
from .train import new_pilot, preflight


def true_anchor(p,batch,teacher):
    ns=namespace()
    rows=ids_for(p.visits,8,rank())
    sh=get_shard(8,rank(),rows,ns)
    seqs=[source_content(x,m) for x,m in zip(batch["input_ids"],batch["attention_mask"])]
    assert membership_hash(rows,[source_key(x,ns) for x in seqs])==membership_hash(rows,sh["keys"])
    # Separate traversal in native rank order, including differently padded microbatches.
    checks=[]
    for i in range(0,64,8): checks.extend(teacher.scorer.score_ids(seqs[i:i+8]).nll.cpu().tolist())
    error=max(abs(float(v)-u) for v,u in zip(sh["nll"],checks))
    assert error<1e-4
    sums=torch.tensor([sum(checks),sh["nll"].sum(dtype=np.float64),64],device=p.device,dtype=torch.float64)
    dist.all_reduce(sums)
    assert int(sums[2])==512
    b=float(sums[1]/512)
    assert abs(float(sums[0]/512)-b)<1e-5
    return b,seqs,{"sources":512,"anchor":b,"independent_rescore_mean":float(sums[0]/512),"local_max_nll_error":error}


def score_checks(teacher,seqs):
    sc=teacher.scorer
    evidence=[]
    with torch.no_grad():
        for seq in [min(seqs,key=len),max(seqs,key=len)]:
            hard=sc.score_ids([seq])
            ids=torch.tensor([seq],device=sc.device)
            onehot=F.one_hot(ids,32100).float()
            dist_score=sc.score_distributions(onehot,hard.mask)
            err=abs(float(hard.nll-dist_score.nll))
            assert hard.decoder_inputs[0,0]==0 and hard.mask[0,0] and torch.equal(hard.decoder_inputs[:,1:],ids[:,:-1])
            assert hard.logits.shape[-1]==32128 and err<1e-4
            manual=-hard.logits[0].float().log_softmax(-1).gather(-1,ids.T).mean()
            assert abs(float(manual-hard.nll))<1e-5
            evidence.append({"length":len(seq),"score":hard.nll.item(),"hard_distribution_absolute_error":err})
            del hard,ids,onehot,dist_score
        first=max(seqs,key=len)[:16]
        other=first[:8]+[174 if x!=174 else 42 for x in first[8:]]
        pair=sc.score_ids([first,other],pad_to=24)
        causal_error=float((pair.logits[0,:9]-pair.logits[1,:9]).abs().max())
        assert causal_error<1e-4 and pair.mask.sum(1).tolist()==[len(first),len(first)]
    return {"lengths":evidence,"causal_prefix_logit_max_error":causal_error,"attended_pad_start":True,"full_denominator":32128}


def route_checks(p,batch,teacher,b,arm):
    small={k:v[:8] for k,v in batch.items()}
    p.objective.arm=arm
    seed_update(7,p.branch,p.auxiliary)
    _,meta=p.objective(p.encoder,small,p.branch,p.auxiliary,8,b,teacher,True)
    local=p.objective.last_context["candidate"]
    assert local is not None
    c=local["scored"].nll[0]
    logits,y,hard=local["logits"],local["y"],local["hard"]
    check=teacher.scorer.score_ids([hard[0].tolist()])
    error=float((check.nll-c.detach()).abs().item())
    assert error<1e-4
    # The exact target-weight contribution shares logits and Y with the full production score.
    direct=teacher.scorer.reduce(local["scored"].logits.detach(),torch.ones_like(hard,dtype=torch.bool),targets=y).sum()
    g_target=torch.autograd.grad(direct,logits,retain_graph=True)[0]
    g_both=torch.autograd.grad(c,logits,retain_graph=True)[0]
    paths={"target":float(g_target.norm()),"prefix":float((g_both-g_target).norm()),"combined":float(g_both.norm())}
    assert all(x>0 and np.isfinite(x) for x in paths.values())
    del g_target,g_both,check,direct
    params=[p.elf.blocks[0].attn.qkv.weight,p.elf.unembed_kernel,p.elf.final_layer.linear.weight]
    active=fluency_loss(c,optimizer_batch_mean=c.detach()*.5,loss_id="B-L5-BatchRatioHinge")
    grads=torch.autograd.grad(active,params,retain_graph=True,allow_unused=True)
    norms={k:(float(v.float().norm()) if v is not None else 0.) for k,v in zip(("backbone","token","flow"),grads)}
    assert norms["backbone"]>0 and norms["token"]>0
    assert (norms["flow"]>0) if arm=="V2" else (norms["flow"]==0)
    for anchor in (c.detach(),c.detach()+1.):
        off=fluency_loss(c,optimizer_batch_mean=anchor,loss_id="B-L5-BatchRatioHinge")
        coefficient=torch.autograd.grad(off,c,retain_graph=True)[0]
        assert off.item()==0. and coefficient.item()==0.
    result={"gradient_routes":norms,"ST_paths":paths,"hard_ST_error":error,"length":hard.shape[1],
            "equal_and_inactive_hinge_derivative":0.,"trace":meta["record"]}
    p.objective.last_context=None
    return result


def main():
    device=init_distributed()
    preflight(device)
    torch.use_deterministic_algorithms(True)
    t0=time.time()
    p=new_pilot("Control",device,wrap=False)
    seed_update(7,p.branch,p.auxiliary)
    batch=prepare_batch(next(iter(loader(ROOT,p.cfg,rank(),world(),7,8,workers=0))),p.cfg,p.branch)
    smoke={}
    smoke["global_mean"]=distributed_reduction_checks(device)
    smoke["native_parity"]=native_parity(p,{k:v[:4] for k,v in batch.items()})
    teacher=Teacher(p.inputs,device)
    b,seqs,smoke["anchor"]=true_anchor(p,batch,teacher)
    smoke["teacher"]=score_checks(teacher,seqs)
    for arm in ("V1","V2"):
        smoke[arm]=route_checks(p,batch,teacher,b,arm)
        gc.collect()
        torch.cuda.empty_cache()
    traces={}
    for arm in ("Control","V1","V2"):
        p.objective.arm=arm
        seed_update(7,p.branch,p.auxiliary)
        p.elf.zero_grad(set_to_none=True)
        loss,metrics=p.model(p.encoder,batch,p.branch,p.auxiliary,8,b,teacher)
        loss.backward()
        nn=torch.nn.utils.clip_grad_norm_(p.elf.parameters(),1.,error_if_nonfinite=True)
        r=metrics["record"]
        traces[arm]={"native_trace":r["native_trace"],"parent":r["selected"],"gumbel":r.get("gumbel_sha256_sample"),
                     "rng":state_hash({"cpu":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state(device),"branch":p.branch.get_state()}),
                     "native_loss":metrics["native_loss"].item(),"joint_grad_norm":nn.item(),"peak_bytes":torch.cuda.max_memory_allocated()}
        del loss,metrics
    for k in ("native_trace","rng","native_loss"): assert traces["Control"][k]==traces["V1"][k]==traces["V2"][k]
    for k in ("parent","gumbel"): assert traces["V1"][k]==traces["V2"][k] and traces["V1"][k] is not None
    assert not p.optimizer.state and p.update==0
    p.assert_encoder_frozen()
    teacher.verify()
    assert state_hash(p.elf.state_dict())==state_hash(p.ema)==p.inputs["ELF-Base"]["ema_state_hash"]
    smoke.update(traces=traces,input_hash=state_hash({"source":batch["input_ids"]}),rank=rank())
    gathered=[None]*8
    dist.all_gather_object(gathered,smoke)
    if rank()==0:
        assert max(r["teacher"]["lengths"][-1]["length"] for r in gathered)>568
        atomic_json(ROOT/"smoke/passed.json",{"passed":True,"release":os.environ["DIRECT_RELEASE"],
            "plan_sha256":file_hash(ROOT/"plan.json"),"source_update":8,"disposable":True,"world_size":8,
            "start":t0,"end":time.time(),"reset":"Production constructs fresh Base/live/EMA, optimizer, schedule, RNG and loader.","ranks":gathered})
        print("Disposable eight-H100 smoke passed.",flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main()

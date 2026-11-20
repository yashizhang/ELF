"""A fresh native continuation or direct-L5 treatment, with atomic recovery."""
import argparse
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from posttrain import checkpoint
from posttrain.common import append_json, atomic_json, file_hash, rank, read_json, seed_update, state_hash, world
from posttrain.data import loader
from posttrain.runtime import Pilot
from posttrain.train import finite_tree
from t5_adaptation.common import init_distributed
from utils.data_utils import prepare_batch
from utils.train_utils import ema_update
from .anchors import Cache, ids_for, precision
from .objective import Joint, Teacher
from .paths import ACCOUNT, ARMS, ROOT


def lr_at(n):
    if not 1<=n<=2000: raise ValueError(n)
    if n<=100: return 1e-5*n/100
    return 1e-6+(1e-5-1e-6)*.5*(1+math.cos(math.pi*(n-100)/1900))


class Schedule:
    def __init__(self,optimizer):
        self.optimizer,self.completed=optimizer,0
        self.multipliers=[g["lr"]/1e-5 for g in optimizer.param_groups]

    def before(self,n):
        assert n==self.completed+1
        for g,k in zip(self.optimizer.param_groups,self.multipliers): g["lr"]=lr_at(n)*k
        return lr_at(n)

    def state_dict(self):
        return {"completed_updates":self.completed,"peak_lr":1e-5,"min_lr":1e-6,"warmup":100,"end":2000,
                "multipliers":self.multipliers,"last_applied_lr":lr_at(self.completed) if self.completed else None}

    def load_state_dict(self,data):
        self.completed=data["completed_updates"]
        assert self.state_dict()==data
        for g,k in zip(self.optimizer.param_groups,self.multipliers):
            g["lr"]=lr_at(self.completed)*k


def new_pilot(arm,device,wrap=True):
    p=Pilot(ROOT,ROOT/"plan.json","ELF-Continue",device,wrap_ddp=False,initial_lr=1e-5)
    p.arm=arm
    p.schedule=Schedule(p.optimizer)
    p.identity.pop("lambda_pred_ce")
    p.identity.update(arm=arm,lambda_l5=0. if arm=="Control" else .05,training_release=os.environ["DIRECT_RELEASE"],
                      optimizer="native Muon with auxiliary Adam",source_anchor_cache=file_hash(ROOT/"anchors/manifest.json") if arm!="Control" else None)
    p.initial.update(identity=p.identity,schedule=p.schedule.state_dict(),group_settings=[
        {k:v for k,v in g.items() if k!="params"} | {"parameter_tensors":len(g["params"])} for g in p.optimizer.param_groups])
    assert len(p.optimizer.state)==0 and p.update==0 and abs(lr_at(1)-1e-7)<1e-20
    assert p.cfg.label_drop_prob==0 and p.cfg.pad_token=="pad"
    p.objective=Joint(p.elf,p.cfg,arm)
    p.model=DDP(p.objective,device_ids=[device.index],gradient_as_bucket_view=True,broadcast_buffers=False) if wrap else p.objective
    return p


def preflight(device):
    assert os.environ["DIRECT_ACCOUNT"]==ACCOUNT and device.type=="cuda" and world()==torch.cuda.device_count()==8
    assert all("H100" in torch.cuda.get_device_name(i) for i in range(8))
    precision()
    torch.set_num_threads(4)


def run_step(p,batch,teacher,cache):
    n=p.update+1
    rows=ids_for(p.visits,n,rank())
    seed_update(p.update,p.branch,p.auxiliary)
    batch=prepare_batch(batch,p.cfg,p.branch)
    lr=p.schedule.before(n)
    p.optimizer.zero_grad(set_to_none=True)
    scheduled=n%8==0 and teacher is not None
    b=cache.mean(n,rows,batch["input_ids"],batch["attention_mask"]) if scheduled else None
    probe=n in (1,8,500,504,1000,1504,2000)
    loss,meta=p.model(p.encoder,batch,p.branch,p.auxiliary,n,b,teacher,probe and scheduled)
    finite=torch.isfinite(loss).int()
    dist.all_reduce(finite,op=dist.ReduceOp.MIN)
    assert finite.item()
    loss.backward()
    ng=torch.nn.utils.clip_grad_norm_(p.elf.parameters(),1.,error_if_nonfinite=True)
    components={}
    if probe:
        for name,param in (("backbone",p.elf.blocks[0].attn.qkv.weight),("vocabulary",p.elf.unembed_kernel),("flow",p.elf.final_layer.linear.weight)):
            components[name+"_joint_clipped_norm"]=param.grad.detach().float().norm().item()
        ctx=p.objective.last_context
        if ctx and ctx["candidate"]:
            for name in ("latent","logits"):
                grad=ctx["candidate"][name].grad
                components[name+"_local_weighted_aux_grad_norm"]=grad.detach().float().norm().item() if grad is not None else None
    p.optimizer.step()
    p.schedule.completed=n
    ema_update(p.ema,p.elf,.99)
    p.optimizer.zero_grad(set_to_none=True)
    p.objective.last_context=None
    p.update=n
    local=meta["record"]
    index=local["selected"]
    local.update(rank=rank(),selected_original_row=int(rows[index]) if index is not None else None,components=components)
    vals=torch.tensor([meta["native_loss"].item(),meta["l2_loss"].item(),meta["ce_loss"].item(),meta["joint_loss"].item(),
                       batch["attention_mask"].sum().item(),local["c"] or 0.,local["active"],local["length"]],device=p.device,dtype=torch.float64)
    dist.all_reduce(vals)
    native,l2,ce,joint=[float(v/world()) for v in vals[:4]]
    nonpadding,ctotal,active,length=vals[4:].tolist()
    count=meta["global_candidates"]
    p.nonpadding_positions+=int(nonpadding)
    return {"arm":p.arm,"update":n,"native_loss":native,"native_flow_loss":l2,"native_decoder_ce":ce,"joint_loss":joint,
        "source_anchor":b,"mean_candidate_nll":ctotal/count if count else None,"active_candidates":int(active),
        "hinge_active_fraction":active/count if count else None,"aux_loss":meta["global_f"] if scheduled else None,
        "weighted_aux_loss":.4*meta["global_f"],"candidate_count":count,"candidate_content_tokens":int(length),
        "lr":lr,"group_lrs":[g["lr"] for g in p.optimizer.param_groups],"global_grad_norm_before_clip":ng.item(),
        "nonpadding_positions":int(nonpadding),"cumulative_nonpadding_positions":p.nonpadding_positions,
        "example_visits":512*n,"attempt":os.environ["DIRECT_ATTEMPT"]},local


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    device=init_distributed()
    preflight(device)
    gate=read_json(ROOT/"smoke/passed.json")
    assert gate["release"]==os.environ["DIRECT_RELEASE"] and gate["plan_sha256"]==file_hash(ROOT/"plan.json") and gate["passed"]
    directory=ROOT/args.arm
    directory.mkdir(exist_ok=True)
    assert not (directory/"completed.json").exists()
    if args.arm!="Control": assert read_json(ROOT/"Control/completed.json")["updates"]==2000
    p=new_pilot(args.arm,device)
    att=os.environ["DIRECT_ATTEMPT"]
    start=time.time()
    if args.resume:
        checkpoint.restore(p,args.resume)
    elif (directory/"initialization.json").exists():
        assert not list((directory/"checkpoints").glob("checkpoint_*.json")), "Resume from the last committed checkpoint"
        assert read_json(directory/"initialization.json")["identity"]==p.identity
    elif rank()==0: atomic_json(directory/"initialization.json",p.initial)
    p.assert_encoder_frozen()
    teacher,cache=(Teacher(p.inputs,device),Cache()) if args.arm!="Control" else (None,None)
    if rank()==0:
        atomic_json(directory/"attempts"/(att+".json"),{"start":start,"from_update":p.update,"resume":str(args.resume) if args.resume else None,"initial":p.identity})
    dist.barrier()
    iterator=iter(loader(ROOT,p.cfg,rank(),world(),p.update,2000,workers=2))
    torch.cuda.reset_peak_memory_stats()
    for n in range(p.update+1,2001):
        tick=time.perf_counter()
        record,local=run_step(p,next(iterator),teacher,cache)
        torch.cuda.synchronize()
        perf=torch.tensor([time.perf_counter()-tick,torch.cuda.max_memory_allocated()],device=device,dtype=torch.float64)
        dist.all_reduce(perf,op=dist.ReduceOp.MAX)
        record.update(update_seconds=float(perf[0]),peak_allocated_bytes=int(perf[1]))
        append_json(directory/f"{att}-rank{rank()}.jsonl",{"update":n,"attempt":att,**local})
        if rank()==0:
            append_json(directory/(att+"-updates.jsonl"),record)
            if n==1 or n%25==0:
                print(f"{args.arm} {n}/2000 native={record['native_loss']:.5f} seconds={record['update_seconds']:.2f}",flush=True)
                atomic_json(directory/"status.json",record)
        if n%500==0:
            assert finite_tree(p.elf.state_dict()) and finite_tree(p.ema) and finite_tree(p.optimizer.state_dict())
            assert all(v.dtype==torch.float32 for state in p.optimizer.state.values() for v in state.values() if isinstance(v,torch.Tensor) and v.is_floating_point())
            p.assert_encoder_frozen()
            if teacher: teacher.verify()
            checkpoint.save(p,directory/"checkpoints")
    if rank()==0:
        final=directory/"checkpoints/checkpoint_002000.json"
        m=read_json(final)
        atomic_json(directory/"completed.json",{"updates":p.update,"arm":p.arm,"identity":p.identity,"final_checkpoint_manifest":str(final),
            "final_checkpoint_manifest_sha256":file_hash(final),"final_ema_hash":m["ema_hash"],"final_live_hash":m["live_hash"],
            "checkpoint":m["checkpoint"],"example_visits":p.update*512,"nonpadding_positions":p.nonpadding_positions,
            "frozen_encoder":True,"frozen_teacher":bool(teacher),"schedule":p.schedule.state_dict(),"end":time.time(),"last_attempt":att})
    dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main()

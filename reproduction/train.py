"""Run the unmodified upstream trainer with auditable checkpoint/recovery I/O."""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from reproduction.common import ROOT, OUTPUT, SHARED, STEPS, PER_EPOCH, digest, write_json, read_json, tensor_hash, save_torch
sys.path.insert(0,str(ROOT/"src"))
import train as upstream
from configs.config import load_config_from_yaml
from utils.train_utils import unwrap_model

parser=argparse.ArgumentParser()
parser.add_argument("--mode",choices=["smoke","replay","production"],required=True)
args=parser.parse_args()
out=OUTPUT/(args.mode+"-v2" if args.mode!="production" else args.mode)
out.mkdir(parents=True,exist_ok=True)
cfg=load_config_from_yaml(str(ROOT/"reproduction/train.yml"))
cfg.output_dir=str(out)
if args.mode=="replay": cfg.resume=str(OUTPUT/"smoke-v2/checkpoint_4")
rank=int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
assert torch.cuda.device_count()==8
assert all("H100" in torch.cuda.get_device_name(i) for i in range(8))
assert os.environ["REPRO_ACCOUNT"]=="snow.research.er"
deferred_rng=None
initial_encoder_hash=None
last_state=None
last_save=None
started=time.time()
trace=read_json(out/f"trace-rank-{rank}.json") if (out/f"trace-rank-{rank}.json").exists() else []
last_log=started
last_log_step=0
training_signature=read_json(ROOT/"reproduction/manifest.json")["training_signature"]
real_step=upstream.train_step
real_loader=upstream.get_dataloader
real_encoder=upstream.get_encoder

def barrier():
    if dist.is_initialized():dist.barrier()

def latest(output_dir):
    paths=sorted(Path(output_dir).glob("checkpoint_*"),key=lambda p:int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1)
    return next((str(p) for p in reversed(paths) if p.is_file() and (p.parent/"recovery"/p.name/"commit.json").exists()),None)

def save(state, output_dir, step, hf_repo_id=None):
    global last_save
    if last_save==step:return
    torch.cuda.synchronize()
    target=Path(output_dir)/f"checkpoint_{step}"
    recovery=target.parent/"recovery"/target.name
    recovery.mkdir(parents=True,exist_ok=True)
    epoch=step//PER_EPOCH
    shard={"optimizer":state.optimizer.state_dict(),
           "scheduler":state.lr_scheduler.state_dict(),
           "rng":{"cpu":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state(),
                  "dropout":state.dropout_generator.get_state(),"numpy":np.random.get_state(),"python":random.getstate()},
           "step":step,"epoch":epoch,"rank":rank,"world":8,"training_signature":training_signature}
    shard_path=recovery/f"rank-{rank}.pt"
    save_torch(shard_path,shard)
    barrier()
    if rank==0:
        model=unwrap_model(state.model)
        payload={"params":model.state_dict(),"ema_params1":state.ema_params1,
                 "opt_state":state.optimizer.state_dict(),"step":step,"epoch":epoch,
                 "lr_scheduler":state.lr_scheduler.state_dict(),"training_signature":training_signature}
        save_torch(target,payload)
        write_json(recovery/"commit.json",{"step":step,"epoch":epoch,"world":8,
          "training_signature":training_signature,"checkpoint_sha256":digest(target),
          "shards":{f"rank-{i}.pt":digest(recovery/f"rank-{i}.pt") for i in range(8)},"saved_at":time.time()})
        write_json(Path(output_dir)/"latest.json",{"step":step,"epoch":epoch,"checkpoint":str(target),"saved_at":time.time()})
    barrier();last_save=step

def load(path,state):
    global deferred_rng,trace,last_log_step,last_log
    try:
        path=Path(path); meta=read_json(path.parent/"recovery"/path.name/"commit.json")
        assert meta["world"]==8 and meta["training_signature"]==training_signature
        shard_path=path.parent/"recovery"/path.name/f"rank-{rank}.pt"
        assert digest(shard_path)==meta["shards"][shard_path.name]
        assert digest(path)==meta["checkpoint_sha256"]
        payload=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        shard=torch.load(shard_path,map_location="cpu",weights_only=False)
        assert shard["rank"]==rank and shard["step"]==payload["step"]==meta["step"]
        model=unwrap_model(state.model);model.load_state_dict(payload["params"],strict=True)
        device=next(model.parameters()).device
        state.ema_params1={k:v.to(device) for k,v in payload["ema_params1"].items()}
        state.optimizer.load_state_dict(shard["optimizer"]);state.lr_scheduler.load_state_dict(shard["scheduler"])
        def exact(x,y):
            if isinstance(x,torch.Tensor):assert torch.equal(x.detach().cpu(),y.detach().cpu())
            elif isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:exact(x[k],y[k])
            elif isinstance(x,(tuple,list)):
                assert len(x)==len(y)
                for a,b in zip(x,y):exact(a,b)
            else:assert x==y
        exact(model.state_dict(),payload["params"])
        exact(state.ema_params1,payload["ema_params1"])
        exact(state.optimizer.state_dict(),shard["optimizer"])
        exact(state.lr_scheduler.state_dict(),shard["scheduler"])
        write_json(out/f"restored-rank-{rank}.json",{"source":str(path),"step":payload["step"],
            "parameters_exact":True,"ema_exact":True,"optimizer_exact":True,"scheduler_exact":True})
        state.step=payload["step"];state.epoch=payload["epoch"]
        deferred_rng=shard["rng"]
        last_log_step=state.step;last_log=time.time()
        trace=[x for x in trace if x["step"]<=state.step]
        return state,state.step
    except Exception as e:
        raise SystemExit("Refusing a partial or incompatible checkpoint: "+str(e))

def loader(*a,**kw):
    result=real_loader(*a,**kw)
    assert len(result)==PER_EPOCH
    # Worker startup must not consume the training RNG stream.
    result.generator=torch.Generator().manual_seed(123400+rank)
    return result

def encoder(*a,**kw):
    global initial_encoder_hash
    config,model=real_encoder(*a,**kw)
    initial_encoder_hash=tensor_hash(model.state_dict())
    return config,model

class BoundedSmokeComplete(BaseException):pass

def step(state,encoder,batch,config):
    global deferred_rng,last_state,last_log,last_log_step
    if args.mode!="production" and state.step>=8:
        assert (out/f"trace-rank-{rank}.json").exists()
        raise BoundedSmokeComplete()
    if deferred_rng is not None:
        torch.set_rng_state(deferred_rng["cpu"]);torch.cuda.set_rng_state(deferred_rng["cuda"])
        state.dropout_generator.set_state(deferred_rng["dropout"])
        np.random.set_state(deferred_rng["numpy"]);random.setstate(deferred_rng["python"])
        deferred_rng=None
    if state.step==0:
        assert all(not p.requires_grad for p in encoder.parameters())
        write_json(out/f"initial-rank-{rank}.json",{"model":tensor_hash(unwrap_model(state.model).state_dict()),
          "encoder":initial_encoder_hash,"step":0,"parameters":sum(p.numel() for p in state.model.parameters()),
          "training_signature":training_signature})
    batch_hash=None
    if args.mode!="production":
        batch_hash=hashlib.sha256(batch["input_ids"].contiguous().numpy().tobytes()).hexdigest()
    state,metrics=real_step(state,encoder,batch,config)
    assert bool(torch.isfinite(metrics["loss"]).item()),"Non-finite training loss"
    last_state=state
    if args.mode!="production":
        trace.append({"step":state.step,"batch_sha256":batch_hash,**{k:float(v) for k,v in metrics.items()},
                      "cuda_rng":hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(),
                      "dropout_rng":hashlib.sha256(state.dropout_generator.get_state().numpy().tobytes()).hexdigest()})
        write_json(out/f"trace-rank-{rank}.json",trace)
        if state.step in [4,8]:save(state,str(out),state.step)
        if state.step==8:
            assert tensor_hash(encoder.state_dict())==initial_encoder_hash
            write_json(out/f"trace-rank-{rank}.json",trace)
            raise BoundedSmokeComplete()
    elif state.step%100==0:
        now=time.time()
        row={"step":state.step,"total_steps":STEPS,"elapsed_seconds":now-started,
             "window_updates_per_second":(state.step-last_log_step)/(now-last_log),
             "loss_rank0":float(metrics["loss"]),"lr":state.optimizer.param_groups[0]["lr"],
             "rank0_peak_allocated_bytes":torch.cuda.max_memory_allocated(),"time":now}
        if rank==0:
            with (out/"progress.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
            write_json(out/"progress.json",row)
        last_log=now;last_log_step=state.step
    if args.mode=="production" and state.step%2000==0:save(state,str(out),state.step)
    if state.step==STEPS:
        assert tensor_hash(encoder.state_dict())==initial_encoder_hash
        assert all(bool(torch.isfinite(p).all()) for p in unwrap_model(state.model).parameters())
        assert all(bool(torch.isfinite(p).all()) for p in state.ema_params1.values())
        write_json(out/f"final-rank-{rank}.json",{"step":state.step,"encoder_unchanged":True,
                    "encoder_hash":initial_encoder_hash,"model_finite":True,"ema_finite":True})
    return state,metrics

upstream.train_step=step
upstream.get_dataloader=loader
upstream.get_encoder=encoder
upstream.save_checkpoint=save
upstream.load_checkpoint=load
upstream.find_latest_checkpoint=latest
try:
    if args.mode=="production" and (out/"recovery/checkpoint_95085/commit.json").exists():
        for i in range(8):
            assert read_json(out/f"final-rank-{i}.json")["step"]==STEPS
        if rank==0:write_json(out/"completed.json",{"state":"completed","steps":STEPS,"epoch":5,"ended":time.time()})
        raise SystemExit(0)
    upstream.run_training(cfg)
    assert args.mode=="production" and last_state.step==STEPS
    if rank==0:write_json(out/"completed.json",{"state":"completed","steps":STEPS,"epoch":5,"ended":time.time()})
except BoundedSmokeComplete:
    pass
finally:
    if dist.is_initialized():dist.destroy_process_group()

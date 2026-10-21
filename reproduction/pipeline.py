import fcntl, hashlib, json, math, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from reproduction.common import ROOT,OUTPUT,SHARED,STEPS,digest,write_json,read_json
OUTPUT.mkdir(parents=True,exist_ok=True)
lock=open(OUTPUT/"pipeline.lock","w")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert os.environ["REPRO_ACCOUNT"]=="snow.research.er"
assert torch.cuda.device_count()==8
distributed=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=8"]
def stage(name,command,env=None):
    write_json(OUTPUT/"status.json",{"stage":name,"state":"running","time":time.time()})
    start=time.time()
    with (OUTPUT/f"{name}.log").open("a") as f:
        p=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    with (OUTPUT/"stages.jsonl").open("a") as f:f.write(json.dumps({"stage":name,"start":start,"end":time.time(),"returncode":p.returncode})+"\n")
    if p.returncode:raise RuntimeError(f"{name} failed ({p.returncode}); see {name}.log")
def verify_replay():
    for rank in range(8):
        a=read_json(OUTPUT/f"smoke-v2/trace-rank-{rank}.json")[4:]
        b=read_json(OUTPUT/f"replay-v2/trace-rank-{rank}.json")
        assert len(a)==len(b)==4
        for x,y in zip(a,b):
            for k in ["step","batch_sha256","cuda_rng","dropout_rng"]:assert x[k]==y[k],(rank,k)
            for k in ["loss","ce_loss","l2_loss"]:
                assert np.isclose(x[k],y[k],rtol=1e-5,atol=1e-6),(rank,k,x[k],y[k])
    a=torch.load(OUTPUT/"smoke-v2/checkpoint_8",map_location="cpu",mmap=True,weights_only=False)
    b=torch.load(OUTPUT/"replay-v2/checkpoint_8",map_location="cpu",mmap=True,weights_only=False)
    maximum=0.;model_relative={};optimizer_relative=[]
    for kind in ["params","ema_params1"]:
        square_error=reference_norm=0.
        for k,x in a[kind].items():
            y=b[kind][k];torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
            maximum=max(maximum,float((x-y).abs().max()))
            square_error+=float((x.double()-y.double()).square().sum())
            reference_norm+=float(x.double().square().sum())
        model_relative[kind]=math.sqrt(square_error/max(reference_norm,1e-30))
        assert model_relative[kind]<1e-6,(kind,model_relative[kind])
    opt_norms=[]
    def compare(x,y):
        if isinstance(x,torch.Tensor):
            torch.testing.assert_close(x,y,rtol=1e-3,atol=1e-5)
            opt_norms.append((float((x.double()-y.double()).square().sum()),float(x.double().square().sum())))
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:compare(x[k],y[k])
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y)
            for a,b in zip(x,y):compare(a,b)
        else:assert x==y
    for rank in range(8):
        opt_norms.clear()
        x=torch.load(OUTPUT/f"smoke-v2/recovery/checkpoint_8/rank-{rank}.pt",map_location="cpu",weights_only=False)
        y=torch.load(OUTPUT/f"replay-v2/recovery/checkpoint_8/rank-{rank}.pt",map_location="cpu",weights_only=False)
        compare(x["optimizer"],y["optimizer"]);compare(x["scheduler"],y["scheduler"])
        restored=read_json(OUTPUT/f"replay-v2/restored-rank-{rank}.json")
        assert all(restored[k] for k in ["parameters_exact","ema_exact","optimizer_exact","scheduler_exact"])
        relative=math.sqrt(sum(v[0] for v in opt_norms)/max(sum(v[1] for v in opt_norms),1e-30))
        assert relative<1e-3,(rank,relative)
        optimizer_relative.append(relative)
        del x,y
    initials=[read_json(OUTPUT/f"smoke-v2/initial-rank-{i}.json") for i in range(8)]
    assert len({x["model"] for x in initials})==1 and len({x["encoder"] for x in initials})==1
    write_json(OUTPUT/"smoke-passed.json",{"state":"passed","updates":8,"resumed_from":4,
        "all_rank_data_rng_match":True,"all_optimizer_shards_replay_match":True,"loss_rtol":1e-5,"loss_atol":1e-6,"parameter_rtol":1e-5,
        "parameter_atol":1e-6,"optimizer_rtol":1e-3,"optimizer_atol":1e-5,"exact_state_after_load_all_ranks":True,"scope":"Exact restoration and RNG/data streams; bounded numerical replay, not bitwise GPU replay","max_parameter_abs_difference":maximum,"model_relative_l2":model_relative,"optimizer_relative_l2_by_rank":optimizer_relative,"model_relative_l2_limit":1e-6,"optimizer_relative_l2_limit":1e-3,"same_initialization_all_ranks":True})
def prepare_eval():
    release=ROOT/"evaluation-release"
    sys.path.insert(0,str(release));sys.path.insert(0,str(release/"src"))
    from t5_adaptation.common import state_hash
    source=read_json("/home/toolkit/ELF/artifacts/conditional_sigreg/G1/evaluation-inputs.json")
    ckpt=OUTPUT/f"production/checkpoint_{STEPS}"
    payload=torch.load(ckpt,map_location="cpu",mmap=True,weights_only=False)
    assert payload["step"]==STEPS and payload["epoch"]==5
    spec={"checkpoint":str(ckpt),"checkpoint_sha256":digest(ckpt),"config":str(ROOT/"reproduction/train.yml"),
          "encoder":str(SHARED/"t5"),"encoder_hash":source["t5"]["content_hash"],"epoch":5,"step":STEPS,
          "latent_mean":0.,"latent_std":.2,"vocab_size":32100,"ema_state_hash":state_hash(payload["ema_params1"])}
    inputs={k:source[k] for k in ["evaluator","t5","sources"]}
    inputs.update(arms={"R":spec},study_arms=["R"],original_artifacts={},training_manifest=read_json(ROOT/"reproduction/manifest.json"))
    write_json(OUTPUT/"evaluation-inputs.json",inputs)
    plan=read_json(release/"guidance_sweep/plan.json")
    plan["reproduction_scope"]="Fixed SC=3 only; no screening, tuning, or checkpoint selection."
    write_json(OUTPUT/"evaluation-plan.json",plan)
    return release
def report():
    import statistics
    baseline=read_json("/home/toolkit/ELF/conditional_sigreg/local-a-reuse.json")
    result=[];lines=["# ELF-B reproduction: original frozen T5\n","Fresh training from official PyTorch source, one training seed (42), five epochs and 95,085 updates. Fixed final EMA; no guidance sweep or checkpoint selection.\n",
      "| Sampler | Model | GenPPL | Entropy | Repeated 4-grams | Exact duplicates |","|---|---|---:|---:|---:|---:|"]
    for sampler in ["primary","secondary"]:
        rows=[read_json(OUTPUT/f"R/confirmation/{sampler}/sc_3/seed_{seed}/metrics.json") for seed in [20,21,22]]
        agg={"sampler":sampler,"model":"reproduction","metrics":{}}
        for key in ["gen_ppl","entropy","repeated_4gram_fraction","duplicate_text_rate"]:
            vals=[r[key] for r in rows]
            agg["metrics"][key]={"mean":statistics.mean(vals),"sample_sd":statistics.stdev(vals),"values":vals}
        assert all(r["generated_count"]==1000 and r["scoring_failure_count"]==0 for r in rows)
        ref=next(a for a in baseline["aggregates"] if a["sampler"]==sampler)
        for label,metrics in [("Local released A",ref),("Fresh reproduction",agg["metrics"])]:
            lines.append(f'| {sampler} | {label} | {metrics["gen_ppl"]["mean"]:.2f} ± {metrics["gen_ppl"]["sample_sd"]:.2f} | {metrics["entropy"]["mean"]:.3f} ± {metrics["entropy"]["sample_sd"]:.3f} | {100*metrics["repeated_4gram_fraction"]["mean"]:.2f}% | {100*metrics["duplicate_text_rate"]["mean"]:.2f}% |')
        agg["difference_from_local_A"]={k:agg["metrics"][k]["mean"]-ref[k]["mean"] for k in agg["metrics"]}
        result.append(agg)
    lines += ["\nMeans ± sample SD are across inference seeds 20/21/22, not training seeds. Each model/sampler uses 3,000 texts; GPT-2 Large scoring caps each text at 1,024 GPT-2 tokens. Published A (24.08 GenPPL, 5.15 entropy, primary sampler) is distinct from the sampler-matched local released A above.",
              "\nThis is a PyTorch/H100 reproduction of a JAX/TPU reference, not a bitwise replay. The original upstream objective, model and optimizer source are unchanged. See manifest.json for pinned inputs and the operational changes to I/O, logging and evaluation scheduling.",
              "\nLower GenPPL alone is not a successful reproduction. Inspect entropy, repetition, duplicates and the retained fixed seed-20 texts together. One training seed cannot estimate training-seed variability. This run does not fill the continued-T5-pretraining-without-SIGReg B control.",
              "\nAll per-seed metrics and full texts are under R/confirmation. Compute accounting will be added from the final scheduler allocation record."]
    write_json(OUTPUT/"results.json",result)
    (OUTPUT/"REPORT.md").write_text("\n".join(lines)+"\n")
try:
    manifest=read_json(ROOT/"reproduction/manifest.json")
    for path,h in manifest["upstream_source_sha256"].items():assert digest(ROOT/path)==h,path
    write_json(OUTPUT/"runtime.json",{"torch":torch.__version__,"cuda":torch.version.cuda,
      "gpus":[torch.cuda.get_device_name(i) for i in range(8)],"account":os.environ["REPRO_ACCOUNT"],
      "source_commit":os.environ["REPRO_RELEASE"],"started":time.time()})
    if not (OUTPUT/"smoke-passed.json").exists():
        stage("smoke",distributed+["-m","reproduction.train","--mode","smoke"])
        stage("replay",distributed+["-m","reproduction.train","--mode","replay"])
        verify_replay()
    if not (OUTPUT/"production/completed.json").exists():
        stage("production",distributed+["-m","reproduction.train","--mode","production"])
    if not (OUTPUT/"evaluation-completed.json").exists():
        release=prepare_eval();env=dict(os.environ)
        env["PYTHONPATH"]=str(release/"src")+":"+str(release)
        env["GUIDANCE_RELEASE"]=read_json(ROOT/"reproduction/manifest.json")["evaluation_commit"]
        stage("evaluation",distributed+[str(ROOT/"reproduction/evaluate.py"),"--root",str(OUTPUT)],env)
    report()
    write_json(OUTPUT/"completed.json",{"state":"completed","training_updates":STEPS,"evaluation_samples":6000,"ended":time.time(),"report":str(OUTPUT/"REPORT.md")})
    write_json(OUTPUT/"status.json",{"state":"completed","time":time.time()})
except BaseException as e:
    write_json(OUTPUT/"failure.json",{"error":repr(e),"traceback":traceback.format_exc(),"time":time.time()})
    write_json(OUTPUT/"status.json",{"state":"failed","error":repr(e),"time":time.time()})
    raise

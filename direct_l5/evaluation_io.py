"""Verify and export the two fixed cells, preserving original output order and scoring."""
import hashlib
import json
from pathlib import Path
import shutil

import yaml

from t5_adaptation.common import atomic_json, file_hash, object_hash, read_json
from .paths import FEW, FEW_RELEASE, ROOT

CELLS=("SDE-4","SDE-32")
SEEDS=(20,21,22)
EVAL=ROOT/"evaluation"


def json_lines(path):
    with Path(path).open() as f: return [json.loads(line) for line in f]


def seed_dir(arm,cell,seed):
    return (FEW/"ELF-Base" if arm=="Base" else EVAL/arm)/"confirmation"/cell/"sc_3"/f"seed_{seed}"


def verified(arm,cell,seed):
    src=read_json(ROOT/"INPUTS.json")
    d=seed_dir(arm,cell,seed)
    m=read_json(d/"metrics.json")
    g=read_json(d/"generation.json")
    ident=g["identity"]
    expected_name="ELF-Base" if arm=="Base" else arm
    assert m["identity"]==ident and (ident["arm"],ident["cell"],ident["seed"],ident["stage"])==(expected_name,cell,seed,"confirmation")
    assert ident["sc_cfg"]==3 and ident["ordinary_cfg"]==1 and ident["world_size"]==8 and ident["requested_count"]==1000
    assert ident["release"]==FEW_RELEASE.name and ident["contract_sha256"]==object_hash(src["base_generation_contract"])
    assert m["sampler"].lower()=="sde" and m["sde_gamma"]==1.5 and m["updates"]==int(cell[4:])
    assert m["evaluator_hash"]==src["evaluator"]["content_hash"] and g["per_rank_counts"]==[125]*8
    if arm=="Base":
        spec=src["ELF-Base"]
        base=read_json(FEW/"ELF_BASE_REFERENCE.json")
        assert file_hash(d/"metrics.json")==base["metric_bindings"][str(d/"metrics.json")]
        assert ident["inputs_sha256"]==file_hash(FEW/"inputs.json")==base["inputs_sha256"]
    else:
        inputs=EVAL/arm/"inputs.json"
        spec=read_json(inputs)["arms"][arm]
        assert ident["inputs_sha256"]==file_hash(inputs)
    assert (g["checkpoint_sha256"],g["ema_state_hash"])==(spec["checkpoint_sha256"],spec["ema_state_hash"])
    for n,h in m["artifact_hashes"].items(): assert file_hash(d/n)==h
    assert g["samples_sha256"]==m["artifact_hashes"]["samples.jsonl"]
    assert g["common_stream_sha256"]==file_hash(FEW/"common_streams"/f"{cell}-seed{seed}-n1000.json")
    for r in g["rank_records"]:
        assert [t["batch_size"] for t in r["traces"]]==[64,61]
        assert all(t["model_call_counts"]["total_forwards_per_batch"]==m["updates"]+1 for t in r["traces"])
    samples,scores=[json_lines(d/n) for n in ("samples.jsonl","per_sample_scores.jsonl")]
    assert len(samples)==len(scores)==m["generated_count"]==m["requested_count"]==1000
    for i,(s,q) in enumerate(zip(samples,scores)):
        assert s["id"]==q["id"]==i and hashlib.sha256(s["generated"].encode()).hexdigest()==q["text_sha256"]
    return m,samples,scores


def bind_base():
    runs=[]
    for cell in CELLS:
        for seed in SEEDS:
            m,_,_=verified("Base",cell,seed)
            origin=FEW/"common_streams"/f"{cell}-seed{seed}-n1000.json"
            dest=EVAL/"common_streams"/origin.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): shutil.copyfile(origin,dest)
            assert file_hash(origin)==file_hash(dest)
            runs.append({"cell":cell,"seed":seed,"samples":m["samples_file"],"counts":m["generated_count"],"hashes":m["artifact_hashes"]})
    atomic_json(EVAL/"base_reuse.json",{"release":FEW_RELEASE.name,"verified_raw_seeds":runs,"base_reference_sha256":file_hash(FEW/"ELF_BASE_REFERENCE.json")})


def export_arm(arm):
    directory=ROOT/arm
    done=read_json(directory/"completed.json")
    assert done["updates"]==2000 and done["example_visits"]==1024000 and done["frozen_encoder"]
    assert done["schedule"]["last_applied_lr"]==1e-6
    man=read_json(done["final_checkpoint_manifest"])
    assert file_hash(done["final_checkpoint_manifest"])==done["final_checkpoint_manifest_sha256"]
    assert man["sha256"]==file_hash(man["checkpoint"]) and man["ema_hash"]==done["final_ema_hash"]
    for shard in man["optimizer_shards"]:
        assert file_hash(Path(man["checkpoint"]).parent/shard["file"])==shard["sha256"]
    ref=read_json(FEW/"inputs.json")
    base=ref["arms"]["ELF-Base"]
    cfg=EVAL/arm/"evaluation.yml"
    cfg.parent.mkdir(parents=True,exist_ok=True)
    cfg.write_text(yaml.safe_dump(read_json(ROOT/"plan.json")["native_config"],sort_keys=True))
    spec=base | {"checkpoint":man["checkpoint"],"checkpoint_sha256":man["sha256"],"ema_state_hash":man["ema_hash"],
                 "step":2000,"epoch":0,"config":str(cfg),"config_sha256":file_hash(cfg),"source":{"local_final_ema":arm,
                 "release":done["identity"]["training_release"],"original_checkpoint":base["source"]}}
    path=EVAL/arm/"inputs.json"
    val={"arms":{arm:spec},"evaluator":ref["evaluator"],"t5":ref["t5"],"contract":ref["contract"]}
    if path.exists(): assert read_json(path)==val
    else: atomic_json(path,val)
    return path


if __name__=="__main__":
    bind_base()
    print("Verified all six Base settings and 6000 saved sample identities.",flush=True)

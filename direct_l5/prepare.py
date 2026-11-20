"""Identify the released Base, qualified teacher, frozen source visits and MAUVE reference."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
import yaml

from pa_fluency.objective import ordinary_ids
from t5_adaptation.common import atomic_json, read_json, file_hash, state_hash, object_hash
from .paths import ART, ROOT, OLD, FEW, MAUVE, CODE, PROJECT


def main():
    ROOT.mkdir(exist_ok=True)
    old = read_json(OLD / "INPUTS.json")["ELF-Base"]
    base = read_json(FEW / "ELF_BASE_REFERENCE.json")
    inputs = read_json(FEW / "inputs.json")
    checks = ["checkpoint", "checkpoint_sha256", "ema_state_hash", "step", "encoder", "encoder_hash", "latent_mean", "latent_std"]
    assert all(old[k] == base["checkpoint"][k] == inputs["arms"]["ELF-Base"][k] for k in checks)
    assert file_hash(FEW / "inputs.json") == base["inputs_sha256"]
    spec = base["checkpoint"]
    teacher = read_json(CODE / "teacher_qualification/inputs.json")["teacher"]
    assert teacher["source"]["revision"] == "6c6b847840f37e14a9453aa62df422d7bb3601e5"
    source = read_json(OLD / "DATA_PLAN.json")
    dataset = read_json(source["dataset_manifest_path"])
    assert dataset["source"]["revision"] == "0a8443e847ee6206e4737a6b9a93218347eabc08"
    assert file_hash(source["visits_file"]) == source["visits_sha256"]
    visits = np.load(source["visits_file"])
    assert np.array_equal(visits, torch.randperm(dataset["examples"], generator=torch.Generator().manual_seed(42))[:2000*512].numpy())
    frozen_inputs = read_json(MAUVE / "input_manifest.json")
    ref = read_json(MAUVE / "features/manifest.json")["corpora"]["owt"]
    paths = [(Path(source["dataset_path"]) / f, h) for f,h in dataset["files"].items()]
    for desc in (teacher, read_json(CODE / "teacher_qualification/inputs.json")["student"], inputs["evaluator"]):
        paths.extend((Path(desc["path"])/n,h) for n,h in desc["files"].items())
    paths.extend([(Path(spec["checkpoint"]), spec["checkpoint_sha256"]), (Path(spec["config"]), spec["config_sha256"]),
                  (MAUVE/ref["features"],ref["features_sha256"]), (MAUVE/ref["index"],ref["index_sha256"]),
                  (MAUVE/frozen_inputs["corpora"]["owt"]["file"],ref["binding"]["corpus_sha256"])])
    def verify(pair):
        path, expected = pair
        if file_hash(path) != expected:
            raise ValueError(f"Input hash mismatch at {path}")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(verify,paths))
    payload = torch.load(spec["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    assert payload["step"] == spec["step"] == 95085 and state_hash(payload["ema_params1"]) == spec["ema_state_hash"]
    assert spec["source"]["revision"] == "146f84133c1389bfd4ef47f14ec7a955da22faa7"
    native = read_json(OLD/"POSTTRAIN_PLAN.json")["native_config"]
    original = yaml.safe_load(Path(spec["config"]).read_text())
    assert (spec["latent_mean"],spec["latent_std"]) == (original["latent_mean"],original["latent_std"]) == (0.,.2)
    assert native["global_batch_size"] == 512 and native["max_length"] == 1024 and native["optimizer"] == "muon"
    native.update(ema_decay1=.99, lr=1e-5, min_lr=1e-6, warmup_steps=100, output_dir=str(ROOT))
    t,teacher_t = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in (spec["encoder"],teacher["path"])]
    assert t.get_vocab() == teacher_t.get_vocab() and sorted(t.all_special_ids) == sorted(teacher_t.all_special_ids)
    allowed = ordinary_ids(t,32100,"cpu").tolist()
    assert len(allowed) == 31997 and len(t) == 32100 and read_json(Path(teacher["path"])/"config.json")["vocab_size"] == 32128
    assert read_json(PROJECT/"mauve_pilot/protocol.json")["feature_model"] == inputs["evaluator"]["source"]
    audit_inputs = {"ELF-Base": spec, "teacher": teacher, "evaluator":inputs["evaluator"], "t5":inputs["t5"],
        "source_manifests":{str(p):file_hash(p) for p in (OLD/"INPUTS.json",FEW/"inputs.json",FEW/"ELF_BASE_REFERENCE.json",
        OLD/"DATA_PLAN.json", ART/"method_b_five_losses/study.json", CODE/"teacher_qualification/scorer_contract_v2.json",
        MAUVE/"input_manifest.json",MAUVE/"features/manifest.json",MAUVE/"resolved_config.json")},
        "token_coordinates":{"exact_id_map":True,"elf_rows":32100,"teacher_rows":32128,"allowed":31997,"allowlist_hash":object_hash(allowed)},
        "mauve_reference":ref,"base_generation_contract":inputs["contract"]}
    for name, value in (("INPUTS.json", audit_inputs),("DATA_PLAN.json",source)):
        if (ROOT/name).exists(): assert read_json(ROOT/name)==value
        else: atomic_json(ROOT/name,value)
    plan = {"native_config":native,"inputs_sha256":file_hash(ROOT/"INPUTS.json"),"data_plan_sha256":file_hash(ROOT/"DATA_PLAN.json"),
            "updates":2000,"global_batch":512,"world":8,"local_batch":64,"cadence":8,"candidates_per_rank":1,
            "lambda":.05,"scheduled_weight":.4,"gumbel_temperature":1.,"ema_decay":.99,
            "lr":{"first":1e-7,"peak":1e-5,"warmup":100,"last":1e-6,"cosine_end":2000},
            "evaluation":{"cells":["SDE-4","SDE-32"],"sc_cfg":3,"cfg":1,"gamma":1.5,"seeds":[20,21,22],"n":1000,
                          "mauve_config_sha256":file_hash(PROJECT/"mauve_pilot/protocol.json")},
            "protocol_sha256":file_hash(CODE/"direct_l5/PROTOCOL.md"), "seed":42, "checkpoint_every":500}
    atomic_json(ROOT/"plan.json",plan)
    print("Verified Base, T5-small, teacher, vocabulary, 75 OWT shards, 1,024,000 visits and the original MAUVE reference.",flush=True)


if __name__ == "__main__":
    main()

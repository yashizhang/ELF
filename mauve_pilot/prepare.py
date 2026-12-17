"""Resolve the fixed confirmation corpora and decode the seed-42 OWT blocks."""
import hashlib
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

from common import ART, CFG, FEW, OUT, PROTOCOL, checked, digest, load, read_rows, save, save_rows, text_hash


def corpus_file(name, rows):
    path = OUT / "corpora" / f"{name}.jsonl"
    for i, row in enumerate(rows):
        row["ordinal"] = i
        row["text_sha256"] = text_hash(row["text"])
    save_rows(path, rows)
    return {"file": str(path.relative_to(OUT)), "sha256": digest(path), "requested": len(rows)}


def prepare_generated(setting, inputs, base, report, provenance, per_seed, operating):
    arm, steps, scale = setting["model"], setting["steps"], setting["sc_cfg"]
    cell = f"SDE-{steps}"
    point = (arm, cell, scale)
    def matches(row):
        return (row["arm"], row["cell"], row["sc_cfg"]) == point

    seeds = CFG["generation_seeds"]
    size = CFG["samples_per_generation_seed"]
    checkpoint = inputs["arms"][arm]
    selected = sorted(filter(matches, per_seed), key=lambda x: x["seed"])
    if [r["seed"] for r in selected] != seeds:
        raise FileNotFoundError(f"Missing confirmation seed(s) for {point}: found {[r['seed'] for r in selected]}")
    sources, rows = [], []
    for m in selected:
        seed = m["seed"]
        sample = Path(m["samples_file"])
        directory = FEW / arm / "confirmation" / cell / f"sc_{scale}" / f"seed_{seed}"
        assert sample.parent == directory
        metrics = directory / "metrics.json"
        binding = checked(metrics, report["metric_hashes"][str(metrics)])
        assert load(metrics) == m
        if arm == "ELF-Base":
            assert m in base["confirmation"] and binding["sha256"] == base["metric_bindings"][str(metrics)]
        files = {name: checked(directory / name, h) for name, h in m["artifact_hashes"].items()}
        gen = load(directory / "generation.json")
        assert gen["samples_sha256"] == files["samples.jsonl"]["sha256"]
        assert gen["checkpoint_sha256"] == checkpoint["checkpoint_sha256"]
        assert gen["ema_state_hash"] == checkpoint["ema_state_hash"]
        identity = m["identity"]
        assert gen["identity"] == identity and identity["release"] == provenance["generation_commit"]
        assert identity["inputs_sha256"] == base["inputs_sha256"]
        assert identity["contract_sha256"] == base["generation_contract_sha256"]
        assert (m["stage"], m["sampler"], m["updates"], m["sde_gamma"], m["ordinary_cfg"]) == (
            "confirmation", "sde", steps, 1.5, 1.0)
        assert (identity["arm"], identity["cell"], identity["sc_cfg"], identity["seed"], identity["stage"]) == (
            *point, seed, "confirmation")
        samples, scores = read_rows(sample), read_rows(m["scores_file"])
        assert len(samples) == len(scores) == m["generated_count"] == m["requested_count"] == size
        for i, (s, old) in enumerate(zip(samples, scores, strict=True)):
            assert i == s["id"] == old["id"] and text_hash(s["generated"]) == old["text_sha256"]
            rows.append({"inference_seed": seed, "sample_id": i, "text": s["generated"],
                         "saved_gpt2_before": old["gpt2_length_before"], "saved_gpt2_after": old["gpt2_length_after"]})
        sources.append({"identity": identity, "metrics": binding, "files": files})

    op, = filter(matches, operating)
    assert op["seeds"] == seeds and op["requested_count"] == len(rows)
    for field in ("gen_ppl", "entropy", "repeated_4gram_fraction"):
        assert op[field]["values"] == [r[field] for r in selected]
    latency = checked(op["latency_path"], op["latency_sha256"])
    lat = load(latency["path"])
    assert matches(lat["identity"]) and lat["identity"]["inputs_sha256"] == base["inputs_sha256"]
    assert lat["model_forwards_per_batch"] == op["total_forwards_per_batch"] == steps + 1
    return {**corpus_file(setting["id"], rows), "setting": setting, "sources": sources,
            "latency_binding": latency, "operating_point": op}


def prepare_reference(inputs, release):
    # Import the same padding and first-EOS functions used by the frozen ELF release.
    from utils.data_utils import pad_and_truncate
    from utils.generation_utils import mask_after_eos

    ref = CFG["reference"]
    dataset_dir = ART / "shared/owt"
    manifest = checked(ART / "shared/owt_manifest.json", ref["manifest_sha256"])
    ds_spec = load(manifest["path"])
    assert ds_spec["source"] == ref["source"] and ds_spec["status"] == "complete"
    # Verify the released blocks as well as state.json, which defines global row order.
    print("Checking the pinned OWT Arrow shards", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: checked(dataset_dir / item[0], item[1]), ds_spec["files"].items()))
    info = load(dataset_dir / "dataset_info.json")
    assert list(info["splits"]) == [ref["split"]]
    ds = load_from_disk(str(dataset_dir))
    state = load(dataset_dir / "state.json")
    assert str(ds.split) == state["_split"] == ref["split"]
    assert [Path(f["filename"]).name for f in ds.cache_files] == [f["filename"] for f in state["_data_files"]]
    assert len(ds) == ds_spec["examples"] == info["splits"]["train"]["num_examples"]
    row_ids = random.Random(ref["selection_seed"]).sample(range(len(ds)), ref["count"])
    assert len(set(row_ids)) == ref["count"]
    tokenizer_spec = inputs["t5"]
    t5_dir = Path(tokenizer_spec["path"])
    t5 = load(t5_dir / "manifest.json")
    assert t5["source"] == tokenizer_spec["source"] and t5["content_hash"] == tokenizer_spec["content_hash"]
    for name in ("spiece.model", "tokenizer.json", "tokenizer_config.json", "config.json"):
        checked(t5_dir / name, t5["files"][name])
    tok = AutoTokenizer.from_pretrained(t5_dir, local_files_only=True)
    width = inputs["contract"]["latent_length"]
    assert width == ds_spec["max_length"] == 1024
    assert (tok.eos_token_id, tok.pad_token_id) == (1, 0)
    rows = []
    for start in range(0, len(row_ids), 64):
        ids = row_ids[start:start + 64]
        batch = ds[ids]
        blocks = [np.asarray(b, dtype="<i4") for b in batch["input_ids"]]
        padded, lengths = pad_and_truncate(blocks, width, tok.pad_token_id)
        masked = mask_after_eos(torch.from_numpy(padded), tok.eos_token_id, tok.pad_token_id)
        texts = tok.batch_decode(masked.tolist(), skip_special_tokens=True)
        for row_id, block, length, declared, text in zip(ids, blocks, lengths, batch["sequence_length"], texts, strict=True):
            assert len(block) == length == declared
            rows.append({"source_row_id": row_id, "source_t5_length": len(block),
                         "source_ids_sha256_le_int32": hashlib.sha256(block.tobytes()).hexdigest(), "text": text})
    return {**corpus_file(ref["id"], rows), "label": ref["label"], "dataset": ds_spec["source"],
            "dataset_directory": str(dataset_dir), "dataset_manifest": manifest,
            "dataset_content_hash": ds_spec["content_hash"], "stored_fingerprint": state["_fingerprint"],
            "loaded_fingerprint": ds._fingerprint,
            "available_splits": list(info["splits"]), "pool_size": len(ds),
            "selection": ref["ordering"], "source_id": "Zero-based global row in the released pretokenized train blocks",
            "preprocessing": {"chunking": "One stored input_ids block per source row, with its released boundaries",
                              "width": width, "pad_id": tok.pad_token_id, "eos_id": tok.eos_token_id,
                              "mask": "Replace first EOS and everything after it with pad",
                              "tokenizer": tokenizer_spec, "tokenizer_class": type(tok).__name__,
                              "skip_special_tokens": True, "clean_up_tokenization_spaces": tok.clean_up_tokenization_spaces,
                              "source_files": {f: digest(release / f) for f in
                                               ("src/utils/data_utils.py", "src/utils/generation_utils.py", "pivot_eval/runtime.py")}}}


def main():
    pin = checked(FEW / "FINAL_PROVENANCE.json", CFG["few_step_provenance_sha256"])
    provenance = load(pin["path"])
    release = FEW.parent / "evaluation_releases" / provenance["generation_commit"]
    sys.path.insert(0, str(release / "src"))
    from t5_adaptation.common import object_hash
    bindings = {f: checked(FEW / f, provenance["artifacts"][str(FEW / f)]) for f in
                ("FEW_STEP_RESULTS.md", "ELF_BASE_REFERENCE.json", "inputs.json", "plan.json",
                 "report/report_manifest.json", "report/per_seed.json", "report/operating_points.json")}
    inputs = load(FEW / "inputs.json")
    base = load(FEW / "ELF_BASE_REFERENCE.json")
    assert base["checkpoint"] == inputs["arms"]["ELF-Base"]
    assert base["inputs_sha256"] == bindings["inputs.json"]["sha256"]
    assert base["generation_contract"] == inputs["contract"] == load(FEW / "plan.json")
    assert base["generation_contract_sha256"] == object_hash(inputs["contract"])
    assert inputs["evaluator"]["source"] == CFG["feature_model"]
    for name, sha in inputs["evaluator"]["files"].items():
        checked(Path(inputs["evaluator"]["path"]) / name, sha)
    report = load(FEW / "report/report_manifest.json")
    per_seed = load(FEW / "report/per_seed.json")
    operating = load(FEW / "report/operating_points.json")
    corpora = {}
    for setting in CFG["settings"]:
        corpora[setting["id"]] = prepare_generated(setting, inputs, base, report, provenance, per_seed, operating)
        print(f"Verified {setting['id']}", flush=True)
    corpora["owt"] = prepare_reference(inputs, release)
    save(OUT / "input_manifest.json", {
        "protocol_sha256": digest(PROTOCOL), "provenance": pin, "source_manifests": bindings,
        "generation_contract": inputs["contract"], "generation_release": provenance["generation_commit"],
        "checkpoints": {arm: inputs["arms"][arm] for arm in ("Saved-L5", "ELF-Base")},
        "feature_model": inputs["evaluator"], "corpora": corpora})
    print("Frozen input manifest", digest(OUT / "input_manifest.json"), flush=True)


if __name__ == "__main__":
    main()

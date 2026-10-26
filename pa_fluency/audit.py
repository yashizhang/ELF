"""Read-only content audits of retained adaptation, diagnostics, and ELF state."""
from pathlib import Path
import math

import torch
import yaml

from scripts.audit_elf_epoch import equal_tree, finite_tensors
from t5_adaptation.common import ROOT, directory_manifest, file_hash, object_hash, read_json, state_hash
from .objective import serialize_source


ARMS = ("PA-R", "PA-SG", "PA-E2E")
MILESTONES = (3815, 11445, 38147)


def adaptation(path, shared, study, smoke):
    sidecar = read_json(path.with_suffix(".json"))
    assert file_hash(path) == sidecar["sha256"]
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert payload["identity"] == sidecar["identity"] and payload["counters"] == sidecar["counters"]
    identity, counters = payload["identity"], payload["counters"]
    arm, step = identity["arm"], counters["updates"]
    assert arm in ARMS and identity["config"] == study["configs"][arm] and not identity["smoke"]
    assert identity["sources"] == study["sources"] and identity["teacher"] == study["teacher"]
    assert identity["implementation"] == smoke["implementation"]
    assert identity["initial_full_t5_hash"] == smoke["arms"][arm]["initial_full_t5_hash"]
    teacher_manifest = path.parents[2] / "teacher/manifest.json"
    assert file_hash(teacher_manifest) == study["teacher_manifest_hash"]
    assert identity["teacher_hash"] == read_json(teacher_manifest)["content_hash"]
    assert identity["data_hash"] == read_json(shared / "c4/train/manifest.json")["content_hash"]
    assert identity["original_model_hash"] == read_json(shared / "t5/manifest.json")["content_hash"]
    norm = read_json(shared / "c4_normalization.json")
    assert identity["normalization_hash"] == norm["content_hash"]
    assert payload["model"]["mu0"].item() == torch.tensor(norm["mean"], dtype=torch.float32).item()
    assert payload["model"]["s0"].item() == torch.tensor(norm["std"], dtype=torch.float32).item()
    assert step in MILESTONES and bool(payload["final"]) == (step == 38147)
    assert counters["source_examples"] == counters["encoder_sequence_passes"] == counters["native_decoder_sequences"] == step * 512
    assert counters["source_tokens"] == step * 512 * 568
    assert counters["nominal_positions"] == step * 512 * 512
    assert counters["auxiliary_encoder_sequences"] == 0 and counters["noisy_decoder_sequences"] == step * 8
    assert counters["policy_sequences"] == (0 if arm == "PA-R" else (step // 8) * 8)
    assert counters["teacher_evaluations"] == 2 * counters["policy_sequences"]
    assert payload["world_size"] == len(payload["rank_rngs"]) == 8
    assert all({"python", "numpy", "torch", "cuda"} <= r.keys() and r["cuda"] for r in payload["rank_rngs"])
    assert payload["scheduler"]["last_epoch"] == step
    states = payload["optimizer"]["state"]
    parameter_ids = [p for group in payload["optimizer"]["param_groups"] for p in group["params"]]
    assert set(states) == set(parameter_ids) and len(parameter_ids) == len(set(parameter_ids))
    assert all(int(s["step"].item()) == step for s in states.values())
    finite_count = finite_tensors({k: payload[k] for k in ("model", "optimizer", "scheduler")})
    encoder = {k.removeprefix("model."): v for k, v in payload["model"].items()
               if k.startswith("model.encoder.") or k == "model.shared.weight"}
    assert state_hash(encoder) != norm["model_state_hash"]
    model = payload["model"]
    for name in ("model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight", "model.lm_head.weight"):
        assert torch.equal(model["model.shared.weight"], model[name]), name
    if arm == "PA-R":
        assert model["baseline"].item() == 0 and counters["sampled_tokens"] == counters["teacher_tokens"] == 0
    else:
        assert model["baseline"].item() >= 0 and counters["sampled_tokens"] > 0
    return {"status": "passed", "checkpoint": str(path), "sha256": sidecar["sha256"], "arm": arm, "step": step,
        "final": payload["final"], "counters": counters, "model_state_hash": state_hash(model),
        "encoder_state_hash": state_hash(encoder), "initial_full_t5_hash": identity["initial_full_t5_hash"],
        "finite_tensor_count": finite_count, "optimizer_states": len(states), "rank_rngs": 8,
        "tied_weights_equal": True, "baseline": model["baseline"].item()}


def diagnostic(path, reference, validation, arm, tokenizer):
    data = read_json(path)
    assert data["update"] in (0, *MILESTONES)
    assert data["evaluation_mode"] and data["training_sigma"] == 0.1
    expected = {(i, s) for i in range(64) for s in (0., .05, .1, .2)}
    rows = data["examples"]
    assert len(rows) == len(expected) and {(r["id"], r["sigma"]) for r in rows} == expected
    initial = {(r["id"], r["sigma"]): r for r in reference["examples"]}
    specials = set(validation["special_ids"])
    summaries = []
    for row in rows:
        source, complete = row["source_ids"], row["completion_ids"]
        ref = initial[(row["id"], row["sigma"])]
        assert source == ref["source_ids"] and row["source"] == ref["source"]
        assert serialize_source(source, tokenizer) == row["source"]
        assert serialize_source(complete, tokenizer) == row["completion"]
        assert row["target_ids"] == ref["target_ids"] and row["target_to_source"] == ref["target_to_source"]
        assert len(source) == len(complete) == row["source_token_length"] == validation["source_length"]
        assert len(row["sampled_target_ids"]) == len(row["target_ids"]) == len(row["target_to_source"])
        gold, sampled = source.copy(), source.copy()
        positions, recovered = [], 0
        for j, i in enumerate(row["target_to_source"]):
            if i >= 0:
                positions.append(i)
                assert source[i] not in specials and 0 <= row["sampled_target_ids"][j] < 32100
                assert row["sampled_target_ids"][j] not in specials
                gold[i], sampled[i] = row["target_ids"][j], row["sampled_target_ids"][j]
                recovered += row["target_ids"][j] == row["sampled_target_ids"][j]
            else:
                assert row["target_ids"][j] == row["sampled_target_ids"][j]
        assert len(set(positions)) == len(positions) == row["masked_tokens"]
        assert gold == source and sampled == complete and recovered == row["recovered_masked_tokens"]
        grams = [tuple(complete[i:i + 4]) for i in range(len(complete) - 3)]
        assert math.isclose(row["repeated_4gram_fraction"], 1 - len(set(grams)) / len(grams), abs_tol=1e-12)
        adjacent = sum(a == b for a, b in zip(complete, complete[1:])) / (len(complete) - 1)
        assert math.isclose(row["adjacent_repetition_fraction"], adjacent, abs_tol=1e-12)
        assert math.isclose(row["masked_token_recovery"], recovered / len(positions), abs_tol=1e-12)
        assert math.isclose(row["hinge_cost"], max(row["medium_completion_nll"] - row["medium_source_nll"], 0.), abs_tol=1e-6)
        assert row["active_hinge"] == (row["hinge_cost"] > 0)
        for model in ("medium", "large"):
            assert math.isclose(row[f"{model}_source_nll"], ref[f"{model}_source_nll"], rel_tol=1e-6, abs_tol=1e-6)
            assert row[f"{model}_source_tokens"] == ref[f"{model}_source_tokens"]
            assert row[f"{model}_completion_tokens"] > 0 and math.isfinite(row[f"{model}_completion_nll"])
        if row["sigma"] == 0:
            assert row["noise_to_signal"] == 0
    for sigma in data["sigmas"]:
        group = [r for r in rows if r["sigma"] == sigma]
        ce = {r["ce_group"]: r for r in group}
        assert len(ce) == 8 and all(sum(r["ce_group"] == i for r in group) == 8 for i in ce)
        result = {"arm": arm, "updates": data["update"], "sigma": sigma, "source_examples": len(group),
            "source_token_length": validation["source_length"], "masked_token_recovery": sum(r["recovered_masked_tokens"] for r in group) / sum(r["masked_tokens"] for r in group),
            "masked_tokens": sum(r["masked_tokens"] for r in group), "diagnostic_only_sigma": sigma != 0.1}
        for label in ("native", "noisy"):
            for r in group:
                assert r[f"{label}_ce_global_group"] == ce[r["ce_group"]][f"{label}_ce_global_group"]
                assert r[f"{label}_ce_group_tokens"] == ce[r["ce_group"]][f"{label}_ce_group_tokens"]
            count = sum(r[f"{label}_ce_group_tokens"] for r in ce.values())
            result[f"{label}_ce"] = sum(r[f"{label}_ce_global_group"] * r[f"{label}_ce_group_tokens"] for r in ce.values()) / count
        for key in ("hinge_cost", "active_hinge", "medium_source_nll", "medium_completion_nll", "large_source_nll", "large_completion_nll",
                    "repeated_4gram_fraction", "adjacent_repetition_fraction", "raw_state_rms", "raw_state_std", "noise_to_signal"):
            result[key] = math.fsum(r[key] for r in group) / len(group)
        for model in ("medium", "large"):
            result[f"{model}_nll_difference"] = math.fsum(r[f"{model}_completion_nll"] - r[f"{model}_source_nll"] for r in group) / len(group)
        summaries.append(result)
    for length, values in data["intact"].items():
        assert length in ("569", "1024") and values["sampled_states"] == 2048 and values["finite_fraction"] == 1
        assert math.isfinite(values["raw_rms"]) and math.isfinite(values["effective_rank"])
    assert set(data["intact"]) == {"569", "1024"}
    return {"status": "passed", "path": str(path), "sha256": file_hash(path), "arm": arm, "step": data["update"],
        "source_fidelity_insertion_verified": True, "source_scores_fixed": True, "summaries": summaries, "intact": data["intact"],
        "compute": {"wall_seconds": data["wall_seconds"], "gpu_hours_contained": data["allocated_gpu_hours_contained"], "counts": data["counts"]}}


def elf_final(root, shared, adaptation_audit):
    export = read_json(root / "encoder/manifest.json")
    assert not export["provenance"]["diagnostic_only"]
    assert directory_manifest(root / "encoder")["content_hash"] == export["content_hash"]
    assert export["provenance"]["source_checkpoint_sha256"] == adaptation_audit["sha256"]
    assert export["state_hash"] == adaptation_audit["encoder_state_hash"]
    for name in read_json(shared / "t5/manifest.json")["files"]:
        if name.startswith("tokenizer") or name in ("spiece.model", "special_tokens_map.json", "added_tokens.json"):
            assert file_hash(root / "encoder" / name) == file_hash(shared / "t5" / name)
    norm = read_json(root / "owt_normalization.json")
    assert norm["content_hash"] == object_hash({k: v for k, v in norm.items() if k != "content_hash"})
    assert norm["model_state_hash"] == export["state_hash"] and norm["identity"]["encoder_hash"] == export["content_hash"]
    assert norm["identity"]["ids"] == list(range(4096)) and norm["identity"]["length"] == 1024 and norm["identity"]["use_bf16"]
    assert norm["identity"]["data_hash"] == read_json(shared / "owt_manifest.json")["content_hash"]
    assert math.isfinite(norm["mean"]) and math.isfinite(norm["std"]) and norm["std"] > 0
    directory = root / "elf"
    initialized, done = read_json(directory / "initialization.json"), read_json(directory / "completed.json")
    identity = read_json(root / "elf_identity.json")
    assert initialized["identity"] == done["identity"] == identity
    assert initialized["encoder_state_hash"] == export["state_hash"] and initialized["fresh_initialization"]
    assert initialized["seed"] == identity["seed"] == 42
    assert identity["encoder_hash"] == export["content_hash"] and identity["normalization_hash"] == norm["content_hash"]
    assert identity["epochs"] == done["epochs"] == 5 and done["encoder_unchanged"]
    assert identity["data_examples"] == 9737184 and identity["updates_per_epoch"] == 19018 and identity["padding_repeats_per_epoch"] == 32
    assert done["updates"] == 95090 and identity["global_batch_size"] == 512 and identity["grad_accum_steps"] == 1
    config = yaml.safe_load((root / "elf.yml").read_text())
    recipe = yaml.safe_load((ROOT / "src/configs/training_configs/train_owt_ELF-B.yml").read_text())
    operational = {"encoder_model_name", "latent_mean", "latent_std", "data_path", "output_dir", "eval_freq",
        "hf_repo_id", "use_wandb", "wandb_run_name", "resume", "sampling_configs_path"}
    assert all(config[k] == v for k, v in recipe.items() if k not in operational)
    assert config["full_epochs"] and config["save_every_steps"] == 500 and config["training_smoke_sample"]
    assert Path(config["encoder_model_name"]).resolve() == Path(config["tokenizer_name"]).resolve() == (root / "encoder").resolve()
    assert Path(config["data_path"]).resolve() == (shared / "owt").resolve()
    assert config["latent_mean"] == identity["latent_mean"] == norm["mean"]
    assert config["latent_std"] == identity["latent_std"] == norm["std"]
    assert config["model"] == "ELF-B" and config["resume"] is None and config["hf_repo_id"] is None
    final = directory / done["final_checkpoint"]
    payload = torch.load(final, map_location="cpu", weights_only=False, mmap=True)
    assert payload["step"] == 95090 and payload["epoch"] == 5 and payload["experiment_identity"] == identity
    assert not payload["grad_accum_buffers"] and payload["lr_scheduler"]["last_epoch"] == 95090
    assert sum(v.numel() for v in payload["ema_params1"].values()) == initialized["elf_parameters"]
    assert payload["ema_params1"].keys() <= payload["params"].keys()
    for k, v in payload["ema_params1"].items():
        assert v.shape == payload["params"][k].shape
    finite_count = finite_tensors(payload["params"]) + finite_tensors(payload["ema_params1"])
    rngs = payload["rank_rngs"]
    assert len(rngs) == 8 and [r["optimizer_file"] for r in rngs] == payload["rank_optimizer_files"]
    assert len(set(payload["rank_optimizer_files"])) == 8
    shards, state_ids, all_ids, reference_groups = [], set(), set(), None
    for rank, rng in enumerate(rngs):
        assert {"python", "numpy", "torch", "cuda", "dropout_generator"} <= rng.keys() and rng["cuda"]
        name = rng["optimizer_file"]
        assert Path(name).name == name and name.startswith(f"optimizer_95090_rank{rank}_")
        path = directory / name
        assert file_hash(path) == rng["optimizer_sha256"]
        optimizer = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        tensors = finite_tensors(optimizer)
        groups = optimizer["param_groups"]
        if reference_groups is None:
            reference_groups = groups
        else:
            assert equal_tree(groups, reference_groups)
        expected = set()
        for group in groups:
            assert group["weight_decay"] == 0 and math.isclose(group["lr"], 0.002, rel_tol=1e-12)
            all_ids.update(group["params"])
            expected.update(group["params"][rank::8] if group["use_muon"] else group["params"])
        assert set(optimizer["state"]) == expected and all(int(s["step"]) == 95090 for s in optimizer["state"].values())
        state_ids.update(expected)
        if rank == 0:
            assert equal_tree(optimizer, payload["opt_state"])
        shards.append({"path": str(path), "sha256": rng["optimizer_sha256"], "finite_tensors": tensors})
    assert state_ids == all_ids
    model_hash, ema_hash = state_hash(payload["params"]), state_hash(payload["ema_params1"])
    assert model_hash != initialized["initial_elf_state_hash"]
    final_hash = file_hash(final)
    evaluation = read_json(root / "evaluation-inputs.json")["arms"][identity["arm"]]
    assert evaluation["checkpoint_sha256"] == final_hash and evaluation["ema_state_hash"] == ema_hash
    assert evaluation["encoder_hash"] == export["content_hash"]
    assert evaluation["latent_mean"] == norm["mean"] and evaluation["latent_std"] == norm["std"]
    return {"status": "passed", "path": str(final), "sha256": final_hash, "step": 95090, "epoch": 5,
        "initial_state_hash": initialized["initial_elf_state_hash"], "model_hash": model_hash, "ema_hash": ema_hash,
        "finite_model_and_ema_tensors": finite_count, "optimizer_shards": shards,
        "encoder_state_hash": export["state_hash"], "encoder_export_hash": export["content_hash"],
        "owt_normalization_hash": norm["content_hash"], "owt_mean": norm["mean"], "owt_std": norm["std"]}


def shared_inputs(root, shared, study):
    """Rehash the exact preflight inputs without replacing the preflight record."""
    path = root / "shared-audit.json"
    assert file_hash(path) == study["shared_audit_hash"]
    original = read_json(path)
    assert original["status"] == "passed" and original["sources"] == study["sources"]
    for name, digest in original["files"].items():
        assert file_hash(name) == digest, name
    for name, digest in original["manifests"].items():
        assert file_hash(shared / name) == digest, name
    assert file_hash(shared / "original_probe.json") == original["original_probe_sha256"]
    teacher = read_json(root / "teacher/manifest.json")
    assert teacher == original["teacher"] and teacher["source"] == study["teacher"]
    assert directory_manifest(root / "teacher")["content_hash"] == teacher["content_hash"]
    return {"status": "passed", "preflight_sha256": study["shared_audit_hash"],
        "data_and_model_files": len(original["files"]), "teacher_content_hash": teacher["content_hash"],
        "manifests": original["manifests"]}

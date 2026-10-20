"""Audit completed G workflows and retain every measured guidance outcome."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from guidance_sweep.common import METRICS, SAMPLERS, SCALES, summarize
from guidance_sweep.report import aggregate, audit_setting, csv_rows, flat_statistics
from guidance_sweep.submit import LIVE, statuses
from t5_adaptation.common import ROOT, atomic_json, directory_manifest, file_hash, read_json, state_hash

ARMS = ("G1", "G2", "G3")


def write_artifact_inventory(root, destination, artifacts):
    """Refresh the manifest after figures and the interpreted report are written."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    excluded = {root / "report/artifact_inventory.json", root / "report/live-monitor.json",
                destination / "artifacts.json"}

    def retained(path):
        return path.is_file() and path.resolve() not in excluded and not any(
            part in ("inductor", "triton", "__pycache__") for part in path.parts)

    # Large weights and generated texts already have hashes from the full audit.
    # Add compact shared evidence and report outputs without rehashing every
    # retained recovery checkpoint or compiler cache.
    evidence = [p for p in root.iterdir() if retained(p)]
    evidence += [p for p in (root / "report").rglob("*") if retained(p)]
    evidence += [p for p in destination.rglob("*") if retained(p)]
    evidence += [p for p in (ROOT / "conditional_sigreg").iterdir() if retained(p)]
    for path in sorted(set(evidence)):
        artifacts[str(path)] = file_hash(path)
    for path in excluded:
        artifacts.pop(str(path), None)
    atomic_json(destination / "artifacts.json", artifacts)
    inventory = {}
    for path in sorted(root.rglob("*")):
        if retained(path):
            group = path.relative_to(root).parts[0]
            group = group if group in ARMS else "shared"
            inventory.setdefault(group, []).append({"path": str(path), "bytes": path.stat().st_size})
    inventory["report_outputs"] = [
        {"path": str(path), "bytes": path.stat().st_size}
        for path in sorted(destination.rglob("*")) if retained(path)]
    atomic_json(root / "report/artifact_inventory.json", inventory)


def audit_paired_training(root):
    """Check the full recorded data/time/mask streams, separately from weights."""
    for rank in range(8):
        traces = {arm: np.load(root / arm / "adaptation" / f"groups-rank{rank}.npy", mmap_mode="r")
                  for arm in ARMS}
        for key in ("example_start", "eligible_counts", "parent_id", "u"):
            assert all(np.array_equal(traces["G1"][key], traces[arm][key]) for arm in ARMS), (rank, key)
        for key in ("t", "mask_counts"):
            assert np.array_equal(traces["G1"][key], traces["G2"][key]), (rank, key)
        expected_t = np.float32(.05) + np.float32(.9) * traces["G1"]["u"]
        assert np.array_equal(traces["G3"]["t"], expected_t), rank
    rngs = {}
    for arm in ARMS:
        payload = torch.load(root / arm / "adaptation/latest.pt", map_location="cpu", mmap=True, weights_only=False)
        assert payload["counters"]["updates"] == 38147 and payload["final"]
        rngs[arm] = payload["rank_rngs"]
    for arm in ARMS[1:]:
        for left, right in zip(rngs["G1"], rngs[arm]):
            assert left["python"] == right["python"]
            assert all(np.array_equal(x, y) for x, y in zip(left["numpy"], right["numpy"]))
            assert torch.equal(left["torch"], right["torch"])
            assert len(left["cuda"]) == len(right["cuda"])
            assert all(torch.equal(x, y) for x, y in zip(left["cuda"], right["cuda"]))
    return {"updates": 38147, "parent_groups": 38147 * 8,
            "source_eligibility_parent_u_match_all_three": True, "t_and_masks_match_G1_G2": True,
            "G3_t_is_exact_affine_map_of_shared_u": True, "final_rank_rngs_match_all_three": True}


def diagnostic_tables(root):
    conditional, representation = [], []
    for arm in ARMS:
        for update in (0, 3815, 11445, 38147):
            diagnostic = read_json(root / arm / "adaptation" / f"diagnostics-{update:06d}.json")
            common = {"arm": arm, "updates": update, "nominal_positions": update * 512 * 512}
            conditional.extend({**common, "t": float(t), "parents": diagnostic["parent_count"],
                                "views": diagnostic["diagnostic_views"], "directions": diagnostic["directions"],
                                **values} for t, values in sorted(diagnostic["by_t"].items(), key=lambda p: float(p[0])))
            representation.extend({**common, "length": int(length),
                                   **{k: v for k, v in diagnostic[length].items() if k != "covariance_eigenvalues"}}
                                  for length in ("569", "1024"))
    return conditional, representation


def audit_elf_state(payload, directory, keep):
    """Validate the final model, EMA, schedule, and all rank optimizer shards."""
    assert payload["step"] == 95090 and payload["epoch"] == 5
    assert payload["lr_scheduler"]["last_epoch"] == 95090
    assert np.isfinite(payload["lr_scheduler"]["_last_lr"]).all()
    assert not payload["grad_accum_buffers"]
    assert payload["params"] and set(payload["params"]) == set(payload["ema_params1"])
    for key in ("params", "ema_params1"):
        for name, value in payload[key].items():
            assert torch.isfinite(value).all(), (key, name)
    assert len(payload["rank_rngs"]) == 8
    optimizer_names = [record["optimizer_file"] for record in payload["rank_rngs"]]
    assert payload["rank_optimizer_files"] == optimizer_names and len(set(optimizer_names)) == 8
    for rank, record in enumerate(payload["rank_rngs"]):
        name = record["optimizer_file"]
        assert Path(name).name == name and name.startswith(f"optimizer_95090_rank{rank}_")
        path = Path(directory) / name
        keep(path, record["optimizer_sha256"])
        optimizer = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        assert optimizer["state"]
        assert [group["lr"] for group in optimizer["param_groups"]] == payload["lr_scheduler"]["_last_lr"]
        for parameter, values in optimizer["state"].items():
            for key, value in values.items():
                if torch.is_tensor(value):
                    assert torch.isfinite(value).all(), (rank, parameter, key)
                elif isinstance(value, (int, float)):
                    assert np.isfinite(value), (rank, parameter, key)
        del optimizer
    return {"model_state_hash": state_hash(payload["params"]),
            "ema_state_hash": state_hash(payload["ema_params1"]),
            "all_model_ema_and_rank_optimizer_tensors_finite": True,
            "final_schedule_and_eight_optimizer_shards_verified": True}


def audit_training(out):
    latest = read_json(out / "adaptation/latest.json")
    assert latest["final"] and not latest["identity"]["smoke"]
    cfg, counters = latest["identity"]["config"], latest["counters"]
    expected = {"updates": 38147, "source_examples": 19531264, "source_tokens": 11093757952,
                "nominal_positions": 10000007168, "auxiliary_parent_groups": 38147 * 8,
                "auxiliary_encoder_rows": 38147 * 8 * 33,
                "encoder_sequence_passes": 38147 * (512 + 8 * 33),
                "auxiliary_encoder_positions": 38147 * 8 * 33 * 569}
    assert all(counters[k] == v for k, v in expected.items()), counters
    files = {}
    def keep(path, expected=None):
        digest = file_hash(path)
        assert expected is None or digest == expected, str(path)
        files[str(path)] = digest
    for update in (0, 3815, 11445, 38147):
        path = out / "adaptation" / f"milestone-{update:06d}.pt"
        metadata = read_json(path.with_suffix(".json"))
        assert metadata["counters"]["updates"] == update and metadata["identity"] == latest["identity"]
        keep(path, metadata["sha256"])
        diag = read_json(out / "adaptation" / f"diagnostics-{update:06d}.json")
        assert diag["parent_count"] == 64 and diag["diagnostic_views"] == 128 and diag["directions"] == 512
        assert len(diag["groups"]) == 64 * 9 and len(diag["by_t"]) == 9
        assert all(g["finite_fraction"] == 1 for g in diag["groups"])
        keep(out / "adaptation" / f"diagnostics-{update:06d}.json")
    keep(out / "adaptation/latest.pt", latest["sha256"])
    payload = torch.load(out / "adaptation/latest.pt", map_location="cpu", mmap=True, weights_only=False)
    assert payload["counters"] == counters and payload["identity"] == latest["identity"] and payload["final"]
    assert len(payload["rank_rngs"]) == 8 and payload["world_size"] == 8
    assert payload["optimizer"]["state"] and payload["scheduler"]["last_epoch"] == 38147
    assert all(torch.isfinite(value).all() for value in payload["model"].values() if value.is_floating_point())
    del payload
    eligible_total, mask_total = 0, 0
    for rank in range(8):
        path = out / "adaptation" / f"groups-rank{rank}.npy"
        records = np.load(path, mmap_mode="r")
        assert len(records) == 38147
        assert np.array_equal(records["example_start"], np.arange(38147) * 512 + rank * 64)
        offsets = records["parent_id"] - records["example_start"]
        assert ((offsets >= 0) & (offsets < 64)).all()
        parent_eligible = records["eligible_counts"][np.arange(38147), offsets]
        assert (records["mask_counts"] <= parent_eligible[:, None]).all()
        assert ((records["t"] >= cfg["aux_time_eps"]) & (records["t"] <= 1 - cfg["aux_time_eps"])).all()
        assert np.isfinite(records["sigreg"]).all()
        eligible_total += int(records["eligible_counts"].sum())
        mask_total += int(records["mask_counts"].sum())
        keep(path)
    assert eligible_total == counters["eligible_tokens"] and mask_total == counters["auxiliary_masked_tokens"]
    export = read_json(out / "encoder/manifest.json")
    assert directory_manifest(out / "encoder")["content_hash"] == export["content_hash"]
    assert export["provenance"]["raw_outputs"] and export["provenance"]["source_checkpoint_sha256"] == latest["sha256"]
    norm = read_json(out / "owt_normalization.json")
    assert norm["identity"]["encoder_hash"] == export["content_hash"] and norm["identity"]["length"] == 1024
    assert norm["identity"]["ids"] == list(range(4096))
    elf = read_json(out / "elf/completed.json")
    assert elf["epochs"] == 5 and elf["updates"] == 95090 and elf["encoder_unchanged"]
    assert elf["dataset_examples"] == 9737184 and elf["padding_repeats_per_epoch"] == 32
    spec = read_json(out / "evaluation-inputs.json")["arms"][cfg["arm"]]
    assert Path(spec["checkpoint"]) == out / "elf" / elf["final_checkpoint"] and spec["step"] == 95090
    keep(Path(spec["checkpoint"]), spec["checkpoint_sha256"])
    payload = torch.load(spec["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    assert payload["experiment_identity"] == read_json(out / "elf_identity.json")
    elf_state = audit_elf_state(payload, out / "elf", keep)
    assert elf_state["ema_state_hash"] == spec["ema_state_hash"]
    del payload
    probe = read_json(out / "readout.json")
    assert probe["status"] == "completed" and probe["identity"]["encoder_hash"] == export["content_hash"]
    for name in ("runtime.json", "adaptation/runtime.json", "adaptation/initial_encoder.json",
                 "encoder/manifest.json", "owt_normalization.json", "readout.json", "elf/initialization.json",
                 "elf_identity.json", "elf/completed.json", "evaluation-inputs.json", "frozen-selection.json"):
        keep(out / name)
    return {"counters": counters, "normalization": {k: norm[k] for k in ("mean", "std", "content_hash")},
            "readout": probe["metrics"], "elf": elf, "elf_state": elf_state,
            "encoder_hash": export["state_hash"],
            "initial_full_t5_hash": read_json(out / "adaptation/initial_encoder.json")["full_t5_state_hash"],
            "initial_elf_hash": read_json(out / "elf/initialization.json")["initial_elf_state_hash"]}, files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/conditional_sigreg")
    parser.add_argument("--output", default="conditional_sigreg/results")
    parser.add_argument("--inventory-only", action="store_true",
                        help="Refresh artifact inventory after a successful audit and final plotting/reporting")
    args = parser.parse_args()
    root, destination = Path(args.root).resolve(), Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    scheduler = statuses(root, read_json(root / "submission.json"))
    assert all(j["state"] not in LIVE for j in scheduler["jobs"]), "Allocations are still active"
    assert all(not run["provisional"] for job in scheduler["jobs"] for run in job["runs"])
    if args.inventory_only:
        audit = read_json(destination / "audit.json")
        assert audit["status"] == "passed" and audit["all_training_budgets_complete"]
        assert audit["all_generation_counts_and_hashes_verified"]
        assert audit["allocated_gpu_hours"] == scheduler["allocated_gpu_hours"]
        write_artifact_inventory(root, destination, read_json(destination / "artifacts.json"))
        print({"status": "inventory refreshed", "scope": "Prior full audit; no training or evaluation rerun"})
        return
    rows, qualitative, artifacts, training = [], [], {}, {}
    for arm in ARMS:
        out = root / arm
        assert read_json(out / "completed.json")["state"] == "completed"
        training[arm], paths = audit_training(out)
        artifacts.update(paths)
        inputs_path = out / "evaluation-inputs.json"
        inputs, selection = read_json(inputs_path), read_json(out / "frozen-selection.json")
        assert read_json(out / "guidance_audit.json")["ordinary_cfg_inactive"]
        for path in sorted(out.glob("*/*/sc_*/seed_*/metrics.json")):
            row, samples, scores = audit_setting(path, inputs, selection, inputs_path=inputs_path,
                                                plan_path=ROOT / "conditional_sigreg/guidance-plan.json")
            rows.append(row)
            artifacts[str(path)] = row["metrics_sha256"]
            artifacts.update({str(path.parent / name): digest for name, digest in row["artifact_hashes"].items()})
            if row["stage"] == "confirmation" and row["seed"] == 20:
                qualitative.extend({"arm": arm, "sampler": row["sampler"], "sc_cfg": row["sc_cfg"], "seed": 20,
                                    **sample, "scores": score} for sample, score in zip(samples[:3], scores[:3]))
        for sampler in SAMPLERS:
            measured = [r for r in rows if r["arm"] == arm and r["sampler"] == sampler]
            assert sorted(r["sc_cfg"] for r in measured if r["stage"] == "screening") == SCALES
            expected = {(s["sc_cfg"], seed) for s in selection["arms"][arm][sampler]["selection"]["selected"] for seed in (20, 21, 22)}
            assert {(r["sc_cfg"], r["seed"]) for r in measured if r["stage"] == "confirmation"} == expected
            assert len(selection["arms"][arm][sampler]["selection"]["selected"]) <= 3
    assert len({r["initial_full_t5_hash"] for r in training.values()}) == 1
    assert len({r["initial_elf_hash"] for r in training.values()}) == 1
    paired_training = audit_paired_training(root)
    atomic_json(destination / "paired_training.json", paired_training)
    conditional, representation = diagnostic_tables(root)
    csv_rows(destination / "conditional_diagnostics.csv", conditional)
    csv_rows(destination / "representation_diagnostics.csv", representation)
    original_probe_path = ROOT / "artifacts/shared/original_probe.json"
    original_probe = read_json(original_probe_path)
    assert original_probe["status"] == "completed"
    artifacts[str(original_probe_path)] = file_hash(original_probe_path)
    readout_protocol = {k: v for k, v in original_probe["identity"].items() if k != "encoder_hash"}
    for arm in ARMS:
        probe = read_json(root / arm / "readout.json")
        assert {k: v for k, v in probe["identity"].items() if k != "encoder_hash"} == readout_protocol, arm
        assert probe["initial_readout_hash"] == original_probe["initial_readout_hash"], arm
        assert set(probe["metrics"]) == set(original_probe["metrics"]), arm
        for condition, metrics in probe["metrics"].items():
            assert metrics["scored_tokens"] == original_probe["metrics"][condition]["scored_tokens"], (arm, condition)
            assert np.isfinite(metrics["token_ce"]) and 0 <= metrics["token_accuracy"] <= 1, (arm, condition)
    probes = {"Original": original_probe["metrics"], **{arm: training[arm]["readout"] for arm in ARMS}}
    csv_rows(destination / "readout.csv", [{"arm": arm, "condition": condition, **metrics}
             for arm, probe in probes.items() for condition, metrics in probe.items()])
    # Reuse only the measured local A anchors with the unchanged protocols.
    old_inputs = read_json(ROOT / "guidance_sweep/inputs.json")
    old_selection = read_json(ROOT / "guidance_sweep/selection.json")
    anchor_root = Path(old_inputs["artifact_root"]) / "A_measured_local"
    for path in sorted(anchor_root.glob("confirmation/*/sc_3/seed_*/metrics.json")):
        row, samples, scores = audit_setting(path, old_inputs, old_selection,
                                             inputs_path=ROOT / "guidance_sweep/inputs.json", plan_path=ROOT / "guidance_sweep/plan.json")
        assert row["seed"] in (20, 21, 22)
        rows.append(row)
        artifacts[str(path)] = row["metrics_sha256"]
        artifacts.update({str(path.parent / name): digest for name, digest in row["artifact_hashes"].items()})
        if row["seed"] == 20:
            qualitative.extend({"arm": "A_measured_local", "sampler": row["sampler"], "sc_cfg": 3., "seed": 20,
                                **sample, "scores": score} for sample, score in zip(samples[:3], scores[:3]))
    assert len([r for r in rows if r["arm"] == "A_measured_local"]) == 6
    for sampler in SAMPLERS:
        for seed, count in [(10, 250), (20, 1000), (21, 1000), (22, 1000)]:
            name = f"{sampler}-seed{seed}-n{count}.json"
            reference = read_json(root / "G1/randomness" / name)
            for arm in ("G2", "G3"):
                assert read_json(root / arm / "randomness" / name) == reference
            if seed != 10:
                assert read_json(anchor_root / "randomness" / name) == reference
    aggregates = aggregate(rows)
    for name, values in (("per_seed", rows), ("aggregate", aggregates)):
        atomic_json(destination / f"{name}.json", values)
        csv_rows(destination / f"{name}.csv", flat_statistics(values))
    groups = {(a["arm"], a["sampler"], a["sc_cfg"]): [r for r in rows if r["stage"] == "confirmation" and
                (r["arm"], r["sampler"], r["sc_cfg"]) == (a["arm"], a["sampler"], a["sc_cfg"])]
              for a in aggregates if a["stage"] == "confirmation"}
    pairs = []
    for (arm, sampler, scale), group in groups.items():
        if arm not in ARMS:
            continue
        for reference in [("A_measured_local", sampler, 3)] + ([("G1", sampler, scale)] if arm in ("G2", "G3") else []):
            if reference not in groups:
                continue
            base = {r["seed"]: r for r in groups[reference]}
            record = {"arm": arm, "sampler": sampler, "sc_cfg": scale, "reference": reference, "direction": "left minus reference"}
            for metric in METRICS:
                record[metric] = summarize(r[metric] - base[r["seed"]][metric] if r[metric] is not None and
                                            base[r["seed"]][metric] is not None else None for r in sorted(group, key=lambda r: r["seed"]))
            pairs.append(record)
    atomic_json(destination / "paired_differences.json", pairs)
    csv_rows(destination / "paired_differences.csv", flat_statistics(pairs))
    atomic_json(root / "report/qualitative_samples.json", qualitative)
    atomic_json(destination / "training.json", training)
    atomic_json(destination / "scheduler.json", scheduler)
    csv_rows(destination / "compute.csv", [{"arm": job["arm"], "phase": job["phase"], "job_id": job["id"],
              "account": job["account"], "gpus": job["resources"]["gpu"], **run}
              for job in scheduler["jobs"] for run in job["runs"]])
    csv_rows(destination / "stage_times.csv", [{"arm": arm, "accounting": "Contained in allocations; do not add",
              **read_json(path)} for arm in ARMS for path in sorted((root / arm / "stage_attempts").glob("*.json"))])
    atomic_json(destination / "audit.json", {"status": "passed", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "all_training_budgets_complete": True, "all_generation_counts_and_hashes_verified": True,
                "paired_streams_match_local_A": True, "shared_initial_T5_and_ELF_states": True,
                "readout_protocol_initialization_and_token_counts_match_original": True,
                "statistics": "Mean, sample SD and SE of three seed-level metrics. GenPPL uses aggregate-token NLL within each seed.",
                "allocated_gpu_hours": scheduler["allocated_gpu_hours"],
                "stage_times_not_added_to_allocations": True})
    write_artifact_inventory(root, destination, artifacts)
    print({"status": "passed", "settings": len(rows), "requested_texts": sum(r["requested_count"] for r in rows),
           "allocated_gpu_hours": scheduler["allocated_gpu_hours"]})


if __name__ == "__main__":
    main()

"""Audit completed G workflows and retain every measured guidance outcome."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from guidance_sweep.common import METRICS, SAMPLERS, SCALES, summarize
from guidance_sweep.report import aggregate, audit_setting, csv_rows, flat_statistics
from guidance_sweep.submit import LIVE, statuses
from t5_adaptation.common import ROOT, atomic_json, directory_manifest, file_hash, read_json

ARMS = ("G1", "G2", "G3")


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
    assert payload["step"] == 95090 and payload["epoch"] == 5 and len(payload["rank_rngs"]) == 8
    assert payload["experiment_identity"] == read_json(out / "elf_identity.json")
    for record in payload["rank_rngs"]:
        keep(out / "elf" / record["optimizer_file"], record["optimizer_sha256"])
    del payload
    probe = read_json(out / "readout.json")
    assert probe["status"] == "completed" and probe["identity"]["encoder_hash"] == export["content_hash"]
    for name in ("encoder/manifest.json", "owt_normalization.json", "readout.json", "elf/initialization.json",
                 "elf_identity.json", "elf/completed.json", "evaluation-inputs.json", "frozen-selection.json"):
        keep(out / name)
    return {"counters": counters, "normalization": {k: norm[k] for k in ("mean", "std", "content_hash")},
            "readout": probe["metrics"], "elf": elf, "encoder_hash": export["state_hash"],
            "initial_full_t5_hash": read_json(out / "adaptation/initial_encoder.json")["full_t5_state_hash"],
            "initial_elf_hash": read_json(out / "elf/initialization.json")["initial_elf_state_hash"]}, files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/conditional_sigreg")
    parser.add_argument("--output", default="conditional_sigreg/results")
    args = parser.parse_args()
    root, destination = Path(args.root).resolve(), Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    scheduler = statuses(root, read_json(root / "submission.json"))
    assert all(j["state"] not in LIVE for j in scheduler["jobs"]), "Allocations are still active"
    assert all(not run["provisional"] for job in scheduler["jobs"] for run in job["runs"])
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
    atomic_json(destination / "artifacts.json", artifacts)
    inventory = {arm: [{"path": str(p), "bytes": p.stat().st_size} for p in sorted((root / arm).rglob("*"))
                       if p.is_file() and not any(part in ("inductor", "triton", "__pycache__") for part in p.parts)]
                 for arm in ARMS}
    atomic_json(root / "report/artifact_inventory.json", inventory)
    atomic_json(destination / "audit.json", {"status": "passed", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "all_training_budgets_complete": True, "all_generation_counts_and_hashes_verified": True,
                "paired_streams_match_local_A": True, "shared_initial_T5_and_ELF_states": True,
                "statistics": "Mean, sample SD and SE of three seed-level metrics. GenPPL uses aggregate-token NLL within each seed.",
                "allocated_gpu_hours": scheduler["allocated_gpu_hours"],
                "stage_times_not_added_to_allocations": True})
    print({"status": "passed", "settings": len(rows), "requested_texts": sum(r["requested_count"] for r in rows),
           "allocated_gpu_hours": scheduler["allocated_gpu_hours"]})


if __name__ == "__main__":
    main()

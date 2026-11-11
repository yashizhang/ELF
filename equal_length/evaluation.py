"""Resolve final EMA inputs and freeze the retained guidance selection rule."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch

from guidance_sweep.common import SAMPLERS, select_confirmation
from t5_adaptation.common import ROOT, atomic_json, file_hash, read_json, sources, state_hash


def prepare(arm, shared, root):
    out = root / arm
    completed = read_json(out / "elf/completed.json")
    assert completed["epochs"] == 5 and completed["updates"] == 95090 and completed["encoder_unchanged"]
    final = out / "elf" / completed["final_checkpoint"]
    payload = torch.load(final, map_location="cpu", weights_only=False, mmap=True)
    assert payload["step"] == 95090 and payload["epoch"] == 5
    norm = read_json(out / "owt_normalization.json")
    export = read_json(out / "encoder/manifest.json")
    assert norm["identity"]["encoder_hash"] == export["content_hash"]
    original = read_json(ROOT / "guidance_sweep/inputs.json")
    spec = {"checkpoint": str(final), "checkpoint_sha256": file_hash(final), "config": str(out / "elf.yml"),
            "ema_state_hash": state_hash(payload["ema_params1"]), "encoder": str(out / "encoder"),
            "encoder_hash": export["content_hash"], "step": 95090, "epoch": 5, "vocab_size": 32100,
            "latent_mean": norm["mean"], "latent_std": norm["std"], "trained_sc_cfg_interval": [.5, 5.],
            "normalization": str(out / "owt_normalization.json")}
    inputs = {"arms": {arm: spec}, "study_arms": [arm], "artifact_root": str(root), "sources": sources(),
              "t5": original["t5"], "evaluator": original["evaluator"],
              "original_artifacts": {str(shared / rel): file_hash(shared / rel) for rel in
                                      ("t5/manifest.json", "evaluator/manifest.json", "owt_manifest.json",
                                       "c4_normalization.json", "original_probe.json")},
              "reused_local_A": original["arms"]["A_measured_local"]}
    path = out / "evaluation-inputs.json"
    if path.exists():
        assert read_json(path) == inputs, "Final evaluation input identity changed"
    else:
        atomic_json(path, inputs)


def freeze(arm, root, plan=None):
    out = root / arm
    inputs = out / "evaluation-inputs.json"
    completed = read_json(out / "screening_job_completed.json")
    assert completed["state"] == "completed"
    assert read_json(out / "guidance_audit.json")["ordinary_cfg_inactive"]
    candidates = {file_hash(p): read_json(p) for p in out.glob("*/*/sc_*/seed_10/metrics.json")}
    selections = {}
    for sampler in SAMPLERS:
        selected = read_json(out / f"selection-{sampler}.json")
        rows = [candidates[digest] for digest in selected["screening_metrics_sha256"]]
        assert select_confirmation(rows) == selected["selection"]
        for row in rows:
            assert row["sampler"] == sampler and row["arm"] == arm and row["seed"] == 10
            for name, digest in row["artifact_hashes"].items():
                assert file_hash(Path(row["samples_file"]).parent / name) == digest
        selections[sampler] = selected
    output = out / "frozen-selection.json"
    if output.exists():
        existing = read_json(output)
        assert existing["arms"] == {arm: selections} and existing["inputs_sha256"] == file_hash(inputs)
        return
    assert not (out / "confirmation").exists(), "Cannot freeze after seeing confirmation"
    atomic_json(output, {"arms": {arm: selections}, "inputs_sha256": file_hash(inputs),
                         "plan_sha256": file_hash(plan or ROOT / "equal_length/guidance-plan.json"),
                         "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                         "scope": "Both samplers for this model; independent of other model outcomes",
                         "confirmation_started": False})


def freeze_all(root, arms=None, plan=None):
    """Retain the original study's freeze-before-any-confirmation boundary."""
    arms = arms or ("T5-11B-A", "T5-11B-B", "T5-11B-C")
    path = root / "all-frozen-selections.json"
    if path.exists():
        record = read_json(path)
        assert set(record["arms"]) == set(arms)
        for arm in arms:
            assert file_hash(root / arm / "frozen-selection.json") == record["arms"][arm]
        return record
    for arm in arms:
        assert read_json(root / arm / "screening_workflow_completed.json")["state"] == "completed"
        assert not (root / arm / "confirmation").exists(), "Cannot freeze after any confirmation"
    for arm in arms:
        freeze(arm, root, plan)
    record = {"arms": {arm: file_hash(root / arm / "frozen-selection.json") for arm in arms},
              "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": f"All {2 * len(arms)} arm/sampler selections frozen before any confirmation job"}
    atomic_json(path, record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["T5-11B-A", "T5-11B-B", "T5-11B-C"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--shared", required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.arm, Path(args.root).resolve())
    else:
        prepare(args.arm, Path(args.shared).resolve(), Path(args.root).resolve())


if __name__ == "__main__":
    main()

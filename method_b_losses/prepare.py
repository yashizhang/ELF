"""Bind the new study to retained inputs; audit historical B without editing it."""
import argparse
from pathlib import Path
import subprocess

import torch
import yaml

from t5_adaptation.common import (ROOT, atomic_json, directory_manifest, file_hash,
                                   load_config, read_json, state_hash)
from .losses import ARMS, EPSILON, FORMULAS

REFERENCE = Path("/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106")
REFERENCE_SOURCE = Path("/home/toolkit/ELF-equal-length")
BASE_COMMIT = "78c214094b6de84dea3c583bfc6e67fe4bb45144"
HERE = ROOT / "method_b_losses"


def runtime_hashes():
    from equal_length.prepare import runtime_hashes as retained
    paths = [*[HERE / name for name in ("losses.py", "anchors.py", "objective.py", "smoke.py", "score_anchors.py", "prepare_anchors.py")],
             *sorted((HERE / "configs").glob("*.yml")),
             HERE / "study.json", HERE / "guidance-plan.json",
             ROOT / "equal_length/pipeline.py", ROOT / "equal_length/evaluation.py",
             ROOT / "src/t5_adaptation/data.py", ROOT / "src/train.py", ROOT / "src/utils/train_utils.py",
             ROOT / "guidance_sweep/run.py", ROOT / "guidance_sweep/common.py"]
    return retained() | {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def bind(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": file_hash(path)}


def audit_baseline(root):
    old = REFERENCE / "T5-11B-B"
    identity = read_json(old / "adaptation/identity.json")
    final = read_json(old / "adaptation/latest.json")
    assert final["final"] and final["counters"]["updates"] == 38147
    checkpoint = old / "adaptation/milestone-038147.pt"
    assert file_hash(checkpoint) == final["sha256"]
    export = read_json(old / "encoder/manifest.json")
    assert export["provenance"]["source_checkpoint_sha256"] == final["sha256"]
    assert directory_manifest(old / "encoder")["content_hash"] == export["content_hash"]
    elf = read_json(old / "elf/completed.json")
    assert elf["updates"] == 95090 and elf["epochs"] == 5 and elf["encoder_unchanged"]
    evaluation = read_json(old / "evaluation-inputs.json")["arms"]["T5-11B-B"]
    assert file_hash(Path(evaluation["checkpoint"])) == evaluation["checkpoint_sha256"]
    payload = torch.load(evaluation["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
    assert payload["step"] == 95090 and state_hash(payload["ema_params1"]) == evaluation["ema_state_hash"]
    del payload
    assert evaluation["encoder_hash"] == export["content_hash"]
    frozen = read_json(REFERENCE / "all-frozen-selections.json")
    assert file_hash(old / "frozen-selection.json") == frozen["arms"]["T5-11B-B"]
    assert file_hash(HERE / "guidance-plan.json") == file_hash(REFERENCE_SOURCE / "equal_length/guidance-plan.json")
    metrics = sorted(old.glob("*/*/sc_*/seed_*/metrics.json"))
    bindings = []
    for path in metrics:
        metric = read_json(path)
        for name, digest in metric["artifact_hashes"].items():
            assert file_hash(Path(metric["samples_file"]).parent / name) == digest
        bindings.append(bind(path))
    assert len(metrics) == 42  # 24 screen/refinement settings, 18 confirmations.
    candidate = torch.tensor([1., 2., 3.], requires_grad=True)
    old_gradient = torch.autograd.grad((candidate - 2).clamp_min(0).sum(), candidate)[0].tolist()
    new_gradient = torch.autograd.grad((candidate - 2).relu().sum(), candidate)[0].tolist()
    assert old_gradient == [0., 1., 1.] and new_gradient == [0., 0., 1.]
    source = REFERENCE / "releases/cac3fdca0708025f87bf97d08797dc7a3a609244/equal_length/objective.py"
    assert file_hash(source) == identity["implementation"]["equal_length/objective.py"]
    assert "return (value - anchor).clamp_min(0), anchor, value" in source.read_text()
    record = {"status": "rerun_required", "historical_artifacts_verified": True,
        "reason": "Real derivative mismatch at c=a: retained clamp_min(0) uses 1; required ReLU uses 0. Per-parent equality incidence is not retained, so trajectory equivalence cannot be certified.",
        "decision": "Use the GOAL.md mathematical-mismatch exception: run L2 from original T5-small initialization under the same new protocol. Historical B remains separate and unchanged.",
        "loss_values_match": True, "nonboundary_gradients_match": True,
        "boundary_fixture": {"candidate": [1., 2., 3.], "source": 2., "legacy_gradients": old_gradient, "specified_gradients": new_gradient},
        "production_bitwise_replay_established": False, "historical_label": "T5-11B-B (legacy clamp boundary)",
        "legacy_implementation": bind(source), "identity": bind(old / "adaptation/identity.json"),
        "adaptation_checkpoint": bind(checkpoint), "encoder": bind(old / "encoder/manifest.json"),
        "elf_checkpoint": bind(evaluation["checkpoint"]), "ema_state_hash": evaluation["ema_state_hash"],
        "selection": bind(old / "frozen-selection.json"), "guidance_plan": bind(HERE / "guidance-plan.json"),
        "metrics": bindings, "historical_gpu_hours": 403.07050570444443,
        "historical_cost_charged_to_new_study": False}
    atomic_json(root / "baseline-reuse-audit.json", record)
    return record


def prepare(root, shared):
    root.mkdir(parents=True, exist_ok=True)
    reference = read_json(REFERENCE_SOURCE / "equal_length/study.json")
    assert file_hash(ROOT / "GOAL.md") == file_hash("/home/toolkit/ELF/GOAL.md")
    names = ("student_decoder_contract.json", "decoder_contract_verification.json", "teacher_contract.json", "qualification.json")
    for name in names:
        assert file_hash(ROOT / "equal_length" / name) == file_hash(REFERENCE_SOURCE / "equal_length" / name)
    assert read_json(ROOT / "teacher_qualification/decision.json")["status"] == "FAIL"
    assert read_json(ROOT / "equal_length/qualification.json")["status"] == "PASS"
    teacher = (REFERENCE / "teacher").resolve()
    contract = read_json(ROOT / "equal_length/teacher_contract.json")
    assert file_hash(teacher / "pytorch_model.bin") == contract["model_sha256"]
    original = read_json(shared / "t5/manifest.json")
    for name, digest in original["files"].items():
        assert file_hash(shared / "t5" / name) == digest
    norm = read_json(shared / "c4_normalization.json")
    assert norm["mean"] == -0.00089768231586020975 and norm["std"] == 0.17316756927500634
    assert file_hash(shared / "c4_normalization.json") == reference["normalization_sha256"]
    for rel, digest in reference["data_manifests"].items():
        assert file_hash(shared / rel) == digest
    for split in ("train", "validation"):
        manifest = read_json(shared / f"c4/{split}/manifest.json")
        assert file_hash(shared / f"c4/{split}/tokens.u16") == manifest["token_sha256"]
    common = yaml.safe_load((HERE / "configs/common.yml").read_text())
    assert common == reference["common_config"]
    old_cfg = read_json(REFERENCE / "T5-11B-B/adaptation/identity.json")["config"]
    for arm in ARMS:
        cfg = load_config(HERE / f"configs/{arm.lower()}.yml")
        assert {k: v for k, v in cfg.items() if k not in ("arm", "loss_id", "anchor_root")} == {k: v for k, v in old_cfg.items() if k != "arm"}
    baseline = audit_baseline(root)
    record = {"version": 1, "account": "snow.research.er", "base_commit": BASE_COMMIT,
        "artifact_root": str(root), "shared": str(shared), "goal": bind(ROOT / "GOAL.md"),
        "estimator": "B", "arms": list(ARMS), "production_arms": list(ARMS),
        "baseline_decision": baseline["decision"], "baseline_audit": bind(root / "baseline-reuse-audit.json"),
        "teacher": contract["teacher"], "teacher_checkpoint": bind(teacher / "pytorch_model.bin"),
        "student": original["source"], "student_manifest": bind(shared / "t5/manifest.json"),
        "retained_contracts": {name: bind(ROOT / "equal_length" / name) for name in names},
        "historical_qualification": bind(ROOT / "teacher_qualification/decision.json"),
        "guidance_plan": bind(HERE / "guidance-plan.json"), "common_config": common,
        "formulas": FORMULAS, "lambda": .05, "epsilon": EPSILON,
        "updates": 38147, "source_examples": 19531264, "auxiliary_updates": 4768,
        "normalization": bind(shared / "c4_normalization.json"),
        "data_manifests": reference["data_manifests"],
        "corpus_anchor": {"count": 4096, "seed": 314159, "split": "train", "prefix_examples": 19531264},
        "ratio_anchor": {"scope": "512 complete optimizer-minibatch sources", "source_visits": 2441216},
        "production_resources": {"gpus": 8, "gpu_model": "H100", "cpu": 64, "ram_gb": 512},
        "baseline_reused": False, "production_bitwise_replay_established": False}
    for path in (HERE / "study.json", root / "study.json"):
        if path.exists():
            assert read_json(path) == record
        else:
            atomic_json(path, record)
    if not (root / "teacher").exists():
        (root / "teacher").symlink_to(teacher, target_is_directory=True)
    atomic_json(root / "shared-audit.json", {"status": "passed", "study_sha256": file_hash(root / "study.json"),
        "teacher_weights_verified": True, "c4_token_files_verified": True,
        "baseline_status": baseline["status"], "source_hashes": {name: file_hash(ROOT / name) for name in (
            "equal_length/objective.py", "teacher_qualification/scorer.py", "src/t5_adaptation/corruption.py")}})
    print({"status": "passed", "baseline": baseline["status"], "production_arms": ARMS}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/toolkit/ELF/artifacts/method_b_five_losses")
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    args = parser.parse_args()
    prepare(Path(args.root).resolve(), Path(args.shared).resolve())

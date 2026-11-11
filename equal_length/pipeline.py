"""Independent PA workflow, using the retained stage wrapper and implementations."""
import argparse
import os
from pathlib import Path
import sys

import torch

from t5_adaptation.common import ROOT, atomic_json, file_hash, preparation_lock, read_json, runtime_info
from t5_adaptation.pipeline import make_elf_config, require_json, run_stage
from .evaluation import prepare, freeze_all


def confirm(arm, shared, root, distributed, study="equal_length", arms=None):
    out = root / arm
    assert (root / "all-frozen-selections.json").exists()
    plan = ROOT / study / "guidance-plan.json"
    freeze_all(root, arms, plan)  # Verify retained hashes; never select after confirmation.
    evaluation = distributed + ["-m", "guidance_sweep.run", "--arm", arm, "--root", str(root),
        "--inputs", str(out / "evaluation-inputs.json"), "--plan", str(plan),
        "--selection", str(out / "frozen-selection.json"), "--phase", "confirmation"]
    run_stage("confirmation", evaluation, out,
              lambda: require_json(out / "confirmation_job_completed.json", "state", "completed"))
    atomic_json(out / "completed.json", {"arm": arm, "state": "completed", "adaptation_updates": 38147,
        "elf_updates": 95090, "final_t5_sha256": read_json(out / "adaptation/latest.json")["sha256"],
        "selection_sha256": file_hash(out / "frozen-selection.json"),
        "evaluation_inputs_sha256": file_hash(out / "evaluation-inputs.json")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--study", choices=["equal_length", "method_b_losses"], default="equal_length")
    parser.add_argument("--shared", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--phase", choices=["production", "confirmation"], default="production")
    parser.add_argument("--resume-validation")
    args = parser.parse_args()
    if args.study == "method_b_losses":
        from method_b_losses.losses import ARMS
    else:
        from .objective import ARMS
    assert args.arm in ARMS
    shared, root = Path(args.shared).resolve(), Path(args.root).resolve()
    out, arm = root / args.arm, args.arm
    if args.resume_validation:
        from .resume_validation import verify
        assert args.phase == "production"
        assert file_hash(args.resume_validation) == os.environ["GUIDANCE_RESUME_VALIDATION_SHA256"]
        verify(args.resume_validation, ROOT)
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.device_count() == 8 and all("H100" in torch.cuda.get_device_name(i) for i in range(8))
    require_json(root / "shared-audit.json", "status", "passed")
    require_json(shared / "original_probe.json", "status", "completed")
    python = sys.executable
    distributed = [python, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=8"]
    with preparation_lock(out / "pipeline.lock"):
        atomic_json(out / "runtime.json", runtime_info())
        if args.phase == "confirmation":
            confirm(arm, shared, root, distributed, args.study, ARMS)
            return
        adaptation = out / "adaptation"
        run_stage("adaptation", distributed + ["-m", "equal_length.train", "--config",
                  str(ROOT / f"{args.study}/configs/{arm.lower()}.yml"), "--shared", str(shared),
                  "--output", str(adaptation), "--teacher", str(root / "teacher")], out,
                  lambda: require_json(adaptation / "latest.json", "final", True))
        run_stage("export", [python, "-m", "equal_length.export", "--checkpoint", str(adaptation / "latest.pt"),
                  "--shared", str(shared), "--output", str(out / "encoder")], out,
                  lambda: require_json(out / "encoder/manifest.json"))
        run_stage("owt_normalization", [python, "-m", "t5_adaptation.calibrate", "--shared", str(shared),
                  "--kind", "owt", "--encoder", str(out / "encoder"), "--output", str(out / "owt_normalization.json")],
                  out, lambda: require_json(out / "owt_normalization.json"))
        run_stage("readout", [python, "-m", "t5_adaptation.probe", "--shared", str(shared),
                  "--encoder", str(out / "encoder"), "--output", str(out / "readout.json")], out,
                  lambda: require_json(out / "readout.json", "status", "completed"))
        for milestone in (3815, 11445):
            diagnostic = out / "readout_milestones" / str(milestone)
            diagnostic.mkdir(parents=True, exist_ok=True)
            run_stage(f"export_readout_{milestone}", [python, "-m", "equal_length.export", "--diagnostic",
                      "--checkpoint", str(adaptation / f"milestone-{milestone:06d}.pt"),
                      "--shared", str(shared), "--output", str(diagnostic / "encoder")], out,
                      lambda d=diagnostic: require_json(d / "encoder/manifest.json"))
            run_stage(f"readout_{milestone}", [python, "-m", "t5_adaptation.probe", "--shared", str(shared),
                      "--encoder", str(diagnostic / "encoder"), "--output", str(diagnostic / "readout.json")], out,
                      lambda d=diagnostic: require_json(d / "readout.json", "status", "completed"))
        # make_elf_config preserves all existing ELF hyperparameters and derives
        # full-epoch updates/padding from the retained dataset manifest.
        cfg_path, cfg = make_elf_config(arm, shared, out)
        identity = read_json(out / "elf_identity.json")
        assert identity["updates_per_epoch"] * 5 == 95090
        assert cfg["resume"] is None and cfg["output_dir"] == str(out / "elf")
        elf_command = distributed + [str(ROOT / "src/train.py"), "--config", str(cfg_path)]
        if args.resume_validation:
            elf_command += ["--config_override", "fast_resume_data_skip=true"]
        run_stage("elf", elf_command, out,
                  lambda: require_json(out / "elf/completed.json", "updates", 95090))
        prepare(arm, shared, root)
        evaluation = distributed + ["-m", "guidance_sweep.run", "--arm", arm, "--root", str(root),
                                    "--inputs", str(out / "evaluation-inputs.json"), "--plan",
                                    str(ROOT / args.study / "guidance-plan.json"),
                                    "--selection", str(out / "frozen-selection.json")]
        run_stage("screening", evaluation + ["--phase", "screening"], out,
                  lambda: require_json(out / "screening_job_completed.json", "state", "completed"))
        # Release this allocation while other arms finish. Confirmation gets
        # its own allocation only after all six selections have been frozen.
        atomic_json(out / "screening_workflow_completed.json", {"arm": arm, "state": "completed", "adaptation_updates": 38147,
                  "elf_updates": 95090, "final_t5_sha256": read_json(adaptation / "latest.json")["sha256"],
                  "evaluation_inputs_sha256": file_hash(out / "evaluation-inputs.json")})


if __name__ == "__main__":
    main()

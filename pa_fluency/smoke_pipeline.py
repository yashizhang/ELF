"""Pilot and production-runner stop/resume before any full training allocation."""
import argparse
from pathlib import Path
import sys

from t5_adaptation.common import ROOT, atomic_json, read_json
from t5_adaptation.pipeline import require_json, run_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--publish")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    distributed = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=8"]
    run_stage("objective", distributed + ["-m", "pa_fluency.smoke", "--shared", args.shared,
              "--teacher", args.teacher, "--output", str(out / "objective")], out,
              lambda: require_json(out / "objective/report.json", "status", "passed"))
    command = distributed + ["-m", "pa_fluency.train", "--config", str(ROOT / "pa_fluency/configs/pa-e2e.yml"),
        "--shared", args.shared, "--teacher", args.teacher, "--output", str(out / "runner"), "--smoke-updates", "16"]
    run_stage("runner-stop", command + ["--stop-after", "15"], out,
              lambda: require_json(out / "runner/latest.json"))
    run_stage("runner-resume", command, out,
              lambda: require_json(out / "runner/status.json", "state", "smoke_complete"))
    status = read_json(out / "runner/status.json")
    assert status["updates"] == 16 and status["source_examples"] == 8192
    assert status["nominal_positions"] == 4194304 and status["source_tokens"] == 4653056
    assert status["encoder_sequence_passes"] == 8192 and status["auxiliary_encoder_sequences"] == 0
    assert status["noisy_decoder_sequences"] == 128 and status["policy_sequences"] == 16
    assert status["teacher_evaluations"] == 32 and status["teacher_unchanged"]
    report = read_json(out / "objective/report.json")
    report["actual_runner_resume"] = status
    report["artifact_root"] = str(out)
    atomic_json(out / "report.json", report)
    if args.publish:
        atomic_json(args.publish, report)


if __name__ == "__main__":
    main()

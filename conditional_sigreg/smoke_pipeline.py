"""Run the objective pilot and the actual runner's stop/resume path."""
import argparse
from pathlib import Path
import sys

from t5_adaptation.common import ROOT, atomic_json, read_json
from t5_adaptation.pipeline import require_json, run_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--publish", help="Publish the passed report after every check completes")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    distributed = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=8"]
    run_stage("objective", distributed + ["-m", "conditional_sigreg.smoke", "--shared", args.shared,
              "--output", str(out / "objective")], out,
              lambda: require_json(out / "objective/report.json", "status", "passed"))
    command = distributed + ["-m", "t5_adaptation.train", "--config", str(ROOT / "src/configs/t5_adaptation/g2.yml"),
                             "--shared", args.shared, "--output", str(out / "runner"), "--smoke-updates", "3"]
    run_stage("runner-stop", command + ["--stop-after", "1"], out,
              lambda: require_json(out / "runner/latest.json"))
    run_stage("runner-resume", command, out,
              lambda: require_json(out / "runner/status.json", "state", "smoke_complete"))
    status = read_json(out / "runner/status.json")
    assert status["updates"] == 3 and status["source_examples"] == 1536
    assert status["nominal_positions"] == 786432 and status["source_tokens"] == 872448
    assert status["auxiliary_parent_groups"] == 24 and status["auxiliary_encoder_rows"] == 792
    assert status["encoder_sequence_passes"] == 2328
    report = read_json(out / "objective/report.json")
    report["actual_runner_resume"] = status
    report["artifact_root"] = str(out)
    atomic_json(out / "report.json", report)
    if args.publish:
        atomic_json(args.publish, report)


if __name__ == "__main__":
    main()

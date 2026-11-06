"""Submit exactly one qualification allocation, explicitly in snow.research.er."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

import yaml

from guidance_sweep.submit import query
from t5_adaptation.common import atomic_json, file_hash, preparation_lock, read_json

ACCOUNT = "snow.research.er"
REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    cluster = yaml.safe_load((REPO / "cluster/eai.yml").read_text())
    assert cluster["account"] == ACCOUNT
    assert read_json(root / "inputs.json")["status"] == "verified"
    assert read_json(REPO / "teacher_qualification/checks.json")["status"] == "passed"
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip()
    name = "elf_teacher_qualification_11b_20261106"
    with preparation_lock(root / "submission.lock"):
        existing = query(["ls", "--account", ACCOUNT, "--name", name, "--state", "all"])
        if existing:
            print(json.dumps({"existing": [{k: j[k] for k in ("id", "name", "account", "state")} for j in existing],
                              "action": "No second allocation submitted"}))
            return
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        release = root / "releases" / commit
        if not release.exists():
            release.mkdir(parents=True)
            with tarfile.open(fileobj=io.BytesIO(subprocess.check_output(["git", "archive", commit], cwd=REPO))) as stream:
                stream.extractall(release, filter="data")
        attempt = commit[:12]
        command = ["eai", "job", "new", "--account", ACCOUNT, "--restartable", "--name", name,
            "--image", cluster["image"], "--cpu", "64", "--mem", "512", "--gpu", "8", "--gpu-model-filter", "H100",
            "--max-run-time", "0", "--data", cluster["data"], "--workdir", str(release)]
        for key, value in {"QUALIFICATION_ACCOUNT": ACCOUNT, "PYTHONPATH": f"{release}/src:{release}",
                           "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}.items():
            command.extend(["--env", f"{key}={value}"])
        entry = ["bash", "teacher_qualification/launch.sh", str(root), attempt]
        assert command[command.index("--account") + 1] == ACCOUNT
        spec = subprocess.check_output(command + ["--dry-run", "--", *entry], text=True)
        (root / "job.yml").write_text(spec)
        (root / f"job-{commit[:12]}.yml").write_text(spec)
        parsed = yaml.safe_load(spec)
        # EAI's dry-run YAML omits the account selector. Verify its explicit CLI
        # argument above and the returned server-side job account after submission.
        assert parsed["resources"]["gpu"] == 8 and parsed["resources"]["cpu"] == 64 and parsed["resources"]["mem"] == 512
        assert f"QUALIFICATION_ACCOUNT={ACCOUNT}" in parsed["environmentVars"]
        atomic_json(root / "submission_plan.json", {"account": ACCOUNT, "gpus": 8, "cpu": 64, "mem_gb": 512,
            "commit": commit, "release": str(release), "attempt": attempt, "command": command + ["--", *entry],
            "job_spec_sha256": file_hash(root / "job.yml")})
        if args.dry_run:
            print({"dry_run": True, "account": ACCOUNT, "spec": str(root / "job.yml")})
            return
        job = json.loads(subprocess.check_output(command + ["--format", "json", "--", *entry], text=True))
        assert job["account"] == ACCOUNT and job["resources"]["gpu"] == 8
        atomic_json(root / "submission.json", {"job": job, "commit": commit, "release": str(release), "attempt": attempt})
        print({k: job[k] for k in ("id", "state", "account", "name")}, flush=True)


if __name__ == "__main__":
    main()

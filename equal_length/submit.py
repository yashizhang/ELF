"""Idempotent ER-only submission; reuse the tested EAI snapshot/status wrapper."""
import argparse
import json
from pathlib import Path
import subprocess

import yaml

from guidance_sweep.submit import ACCOUNT, LIVE, query, snapshot, statuses
from t5_adaptation.common import ROOT, append_json, atomic_json, file_hash, preparation_lock, read_json


def verify_training_release(release, smoke):
    for relative, digest in smoke["implementation"].items():
        assert file_hash(release / relative) == digest, f"Retest changed runtime: {relative}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["smoke", "production", "confirmation"], default="smoke")
    parser.add_argument("--root", default="artifacts/equal_length")
    parser.add_argument("--shared", default="artifacts/shared")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=["T5-11B-A", "T5-11B-B", "T5-11B-C"])
    parser.add_argument("--resume-validation")
    args = parser.parse_args()
    if args.arms:
        assert len(args.arms) == len(set(args.arms)) and args.phase != "smoke"
    if args.resume_validation:
        assert args.phase == "production" and args.resume and args.arms
    root, shared = Path(args.root).resolve(), Path(args.shared).resolve()
    cluster = yaml.safe_load((ROOT / "cluster/eai.yml").read_text())
    assert cluster["account"] == ACCOUNT == "snow.research.er"
    assert (cluster["gpus_per_arm"], cluster["gpu_model"], cluster["cpu_per_arm"], cluster["mem_gb_per_arm"]) == (8, "H100", 64, 512)
    manifest_path = root / "submission.json"
    with preparation_lock(root / "submission.lock"):
        manifest = read_json(manifest_path) if manifest_path.exists() else {"jobs": []}
        if args.status:
            result = statuses(root, manifest)
            print({"allocated_gpu_hours": result["allocated_gpu_hours"],
                   "jobs": [{k: j[k] for k in ("arm", "phase", "id", "state")} for j in result["jobs"]]})
            return
        assert read_json(root / "shared-audit.json")["status"] == "passed"
        if args.phase == "confirmation":
            result = statuses(root, manifest)
            assert not any(j["phase"] == "production" and j["state"] in LIVE for j in result["jobs"])
            for arm in ("T5-11B-A", "T5-11B-B", "T5-11B-C"):
                assert any(j["arm"] == arm and j["phase"] == "production" and j["state"] == "SUCCEEDED" for j in result["jobs"])
            from .evaluation import freeze_all
            freeze_all(root)
        if args.phase == "production":
            smoke = read_json(root / "smoke/report.json")
            assert smoke["status"] == "passed" and set(smoke["arms"]) == {"T5-11B-A", "T5-11B-B", "T5-11B-C"}
            assert read_json(root / "equal_length_qualification.json")["status"] == "PASS"
            assert len({a["initial_full_t5_hash"] for w in smoke["workers"] for a in w["arms"].values()}) == 1
        for arm in (["smoke"] if args.phase == "smoke" else (args.arms or ["T5-11B-A", "T5-11B-B", "T5-11B-C"])):
            base_name = f"elf_equal_length_{arm.lower().replace('-', '_')}_20261106"
            if args.phase == "confirmation":
                base_name += "_confirmation"
            existing = [j for j in query(["ls", "--account", ACCOUNT, "--name", base_name, "--state", "all"])
                        if j["name"] == base_name or (j["name"].startswith(base_name + "_attempt") and
                                                      j["name"][len(base_name + "_attempt"):].isdigit())]
            live = [j for j in existing if j["state"] in LIVE]
            assert len(live) <= 1, "Duplicate live allocation"
            for job in existing:
                if not any(r["id"] == job["id"] for r in manifest["jobs"]):
                    manifest["jobs"].append({"id": job["id"], "arm": arm, "phase": args.phase, "recovered": True})
            atomic_json(manifest_path, manifest)
            completed = root / arm / ("report.json" if arm == "smoke" else
                "screening_workflow_completed.json" if args.phase == "production" else "completed.json")
            if (live and not (args.dry_run and args.resume_validation)) or (completed.exists() and read_json(completed).get("state", read_json(completed).get("status")) in ("completed", "passed")):
                print(arm, "existing live or completed job; no replacement")
                continue
            if existing and not args.resume:
                raise ValueError("Inspect terminal attempt, then explicitly use --resume")
            prior = [r for r in manifest["jobs"] if r["arm"] == arm and r["phase"] == args.phase and "commit" in r]
            assert not existing or arm == "smoke" or prior, "Cannot resolve the recovered job's original release"
            attempt = max([1 if j["name"] == base_name else int(j["name"].split("_attempt")[-1])
                           for j in existing], default=0) + 1
            name = base_name if attempt == 1 else f"{base_name}_attempt{attempt}"
            # Production recovery retains the original execution release. A
            # failed disposable smoke may test a corrected implementation.
            original_commit = prior[-1]["commit"] if existing and arm != "smoke" else None
            commit, release = snapshot(ROOT, root, None if args.resume_validation else original_commit)
            if args.resume_validation:
                from .resume_validation import verify
                verify(args.resume_validation, release)
            # Installed pinned libraries are reused from the original checkout.
            for dependency in ("transformers", "lejepa"):
                link = release / "third_party" / dependency
                target = Path(cluster["repo"]) / "third_party" / dependency
                if link.is_symlink() and link.resolve() != target.resolve():
                    link.unlink()
                    link.symlink_to(target, target_is_directory=True)
            if args.phase == "production":
                # Check the code that will actually execute. A recovery uses
                # its immutable original release, even after reporting edits.
                verify_training_release(release, smoke)
            command = ["eai", "job", "new", "--account", ACCOUNT, "--restartable", "--name", name,
                       "--image", cluster["image"], "--cpu", "64", "--mem", "512", "--gpu", "8",
                       "--gpu-model-filter", "H100", "--max-run-time", "0", "--data", cluster["data"], "--workdir", str(release)]
            env = {"PYTHONPATH": f"{release}/src:{release}", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
                   "MKL_NUM_THREADS": "4", "CC": cluster["cc"], "CXX": cluster["cxx"], "TOKENIZERS_PARALLELISM": "false",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "NCCL_ALGO": "Ring",
                   "GUIDANCE_RELEASE": commit, "GUIDANCE_ACCOUNT": ACCOUNT,
                   "TORCHINDUCTOR_CACHE_DIR": str(root / arm / "inductor"), "TRITON_CACHE_DIR": str(root / arm / "triton")}
            if args.resume_validation:
                env["GUIDANCE_RESUME_VALIDATION_SHA256"] = file_hash(args.resume_validation)
            for key, value in env.items():
                command.extend(["--env", f"{key}={value}"])
            python = str(Path(cluster["repo"]) / ".venv-gpu/bin/python")
            if arm == "smoke":
                smoke_output = root / "smoke_attempts" / commit
                entry = ["bash", "equal_length/launch_smoke.sh", str(root), commit, str(shared)]
            else:
                entry = [python, "-u", "-m", "equal_length.pipeline", "--arm", arm,
                         "--shared", str(shared), "--root", str(root), "--phase", args.phase]
                if args.resume_validation:
                    entry += ["--resume-validation", str(Path(args.resume_validation).resolve())]
            assert command[command.index("--account") + 1] == "snow.research.er"
            spec = subprocess.check_output(command + ["--dry-run", "--", *entry], text=True)
            attempt_suffix = "" if attempt == 1 else f"-attempt{attempt}"
            spec_path = root / f"{arm}-{args.phase}-{commit[:12]}{attempt_suffix}-job.yml"
            spec_path.write_text(spec)
            parsed = yaml.safe_load(spec)
            assert parsed["resources"]["gpu"] == 8 and parsed["resources"]["cpu"] == 64 and parsed["resources"]["mem"] == 512
            assert "GUIDANCE_ACCOUNT=snow.research.er" in parsed["environmentVars"]
            if args.dry_run:
                print({"arm": arm, "account": ACCOUNT, "gpus": 8, "cpu": 64, "mem": 512, "spec": str(spec_path)})
                continue
            try:
                raw = subprocess.check_output(command + ["--format", "json", "--", *entry], text=True, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as error:
                append_json(root / "submission_errors.jsonl", {"arm": arm, "phase": args.phase, "name": name,
                            "account": ACCOUNT, "exit_code": error.returncode, "error": error.stderr,
                            "spec_sha256": file_hash(spec_path), "allocation_confirmed": False})
                raise RuntimeError(error.stderr) from error
            job = json.loads(raw)
            assert job["account"] == ACCOUNT and job["resources"]["gpu"] == 8
            manifest["jobs"].append({"arm": arm, "phase": args.phase, "id": job["id"], "commit": commit,
                                    "release": str(release), "created": job["created"], "spec_sha256": file_hash(spec_path),
                                    "spec": str(spec_path),
                                    "output": str(smoke_output if arm == "smoke" else root / arm)})
            if args.resume_validation:
                manifest["jobs"][-1]["resume_validation"] = {"path": str(Path(args.resume_validation).resolve()),
                    "sha256": file_hash(args.resume_validation), "previous_release": original_commit}
            atomic_json(manifest_path, manifest)
            print({"arm": arm, "id": job["id"], "state": job["state"], "account": job["account"]}, flush=True)


if __name__ == "__main__":
    main()

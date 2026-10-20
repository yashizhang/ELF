"""Idempotent ER-only submission; reuse the tested EAI snapshot/status wrapper."""
import argparse
import json
from pathlib import Path
import subprocess

import yaml

from guidance_sweep.submit import ACCOUNT, LIVE, query, snapshot, statuses
from t5_adaptation.common import ROOT, append_json, atomic_json, file_hash, preparation_lock, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["smoke", "production"], default="smoke")
    parser.add_argument("--root", default="artifacts/conditional_sigreg")
    parser.add_argument("--shared", default="artifacts/shared")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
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
        if args.phase == "production":
            smoke = read_json(root / "smoke/report.json")
            assert smoke["status"] == "passed" and set(smoke["arms"]) == {"G1", "G2", "G3"}
            assert len({a["initial_full_t5_hash"] for a in smoke["arms"].values()}) == 1
            # Production must execute precisely the tested training path.
            hashes = smoke["runtime"]["project_python_sha256"]
            for name in ("train", "grouped", "grouped_diagnostics", "corruption", "checkpoint"):
                rel = f"src/t5_adaptation/{name}.py"
                assert hashes[rel] == file_hash(ROOT / rel), f"Retest changed runtime: {rel}"
        for arm in (["smoke"] if args.phase == "smoke" else ["G1", "G2", "G3"]):
            base_name = f"elf_conditional_sigreg_{arm.lower()}_20261020"
            existing = [j for j in query(["ls", "--account", ACCOUNT, "--name", base_name, "--state", "all"])
                        if j["name"] == base_name or (j["name"].startswith(base_name + "_attempt") and
                                                      j["name"][len(base_name + "_attempt"):].isdigit())]
            live = [j for j in existing if j["state"] in LIVE]
            assert len(live) <= 1, "Duplicate live allocation"
            for job in existing:
                if not any(r["id"] == job["id"] for r in manifest["jobs"]):
                    manifest["jobs"].append({"id": job["id"], "arm": arm, "phase": args.phase, "recovered": True})
            atomic_json(manifest_path, manifest)
            completed = root / arm / ("report.json" if arm == "smoke" else "completed.json")
            if live or (completed.exists() and read_json(completed).get("state", read_json(completed).get("status")) in ("completed", "passed")):
                print(arm, "existing live or completed job; no replacement")
                continue
            if existing and not args.resume:
                raise ValueError("Inspect terminal attempt, then explicitly use --resume")
            prior = [r for r in manifest["jobs"] if r["arm"] == arm and "commit" in r]
            attempt = max([1 if j["name"] == base_name else int(j["name"].split("_attempt")[-1])
                           for j in existing], default=0) + 1
            name = base_name if attempt == 1 else f"{base_name}_attempt{attempt}"
            # Production recovery retains the original execution release. A
            # failed disposable smoke may test a corrected implementation.
            commit, release = snapshot(ROOT, root, prior[-1]["commit"] if existing and arm != "smoke" else None)
            command = ["eai", "job", "new", "--account", ACCOUNT, "--restartable", "--name", name,
                       "--image", cluster["image"], "--cpu", "64", "--mem", "512", "--gpu", "8",
                       "--gpu-model-filter", "H100", "--max-run-time", "0", "--data", cluster["data"], "--workdir", str(release)]
            env = {"PYTHONPATH": f"{release}/src:{release}", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
                   "MKL_NUM_THREADS": "4", "CC": cluster["cc"], "CXX": cluster["cxx"], "TOKENIZERS_PARALLELISM": "false",
                   "GUIDANCE_RELEASE": commit, "GUIDANCE_ACCOUNT": ACCOUNT,
                   "TORCHINDUCTOR_CACHE_DIR": str(root / arm / "inductor"), "TRITON_CACHE_DIR": str(root / arm / "triton")}
            for key, value in env.items():
                command.extend(["--env", f"{key}={value}"])
            python = str(Path(cluster["repo"]) / ".venv-gpu/bin/python")
            if arm == "smoke":
                smoke_output = root / "smoke_attempts" / commit
                entry = [python, "-u", "-m", "conditional_sigreg.smoke_pipeline", "--shared", str(shared),
                         "--output", str(smoke_output), "--publish", str(root / "smoke/report.json")]
            else:
                entry = [python, "-u", "-m", "conditional_sigreg.pipeline", "--arm", arm,
                         "--shared", str(shared), "--root", str(root)]
            assert command[command.index("--account") + 1] == "snow.research.er"
            spec = subprocess.check_output(command + ["--dry-run", "--", *entry], text=True)
            spec_path = root / f"{arm}-{commit[:12]}-job.yml"
            spec_path.write_text(spec)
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
                                    "output": str(smoke_output if arm == "smoke" else root / arm)})
            atomic_json(manifest_path, manifest)
            print({"arm": arm, "id": job["id"], "state": job["state"], "account": job["account"]}, flush=True)


if __name__ == "__main__":
    main()

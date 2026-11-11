"""Reuse immutable releases and EAI accounting; never duplicate a live job."""
import argparse
import json
from pathlib import Path
import subprocess

import yaml

from guidance_sweep.submit import ACCOUNT, LIVE, query, snapshot, statuses
from t5_adaptation.common import ROOT, atomic_json, file_hash, preparation_lock, read_json
from .anchors import AnchorCache
from .losses import ARMS
from .prepare import runtime_hashes

RESUME_VALIDATION = Path("/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106/report/fast-resume-validation-20261109-v1.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--account", required=True, choices=[ACCOUNT])
    parser.add_argument("--phase", choices=["anchors", "smoke", "production", "confirmation"], default="anchors")
    parser.add_argument("--root", default="/home/toolkit/ELF/artifacts/method_b_five_losses")
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, shared = Path(args.root).resolve(), Path(args.shared).resolve()
    cluster = yaml.safe_load((ROOT / "cluster/eai.yml").read_text())
    assert args.account == cluster["account"] == ACCOUNT == "snow.research.er"
    assert (cluster["gpus_per_arm"], cluster["cpu_per_arm"], cluster["mem_gb_per_arm"]) == (8, 64, 512)
    with preparation_lock(root / "submission.lock"):
        manifest_path = root / "submission.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {"jobs": []}
        if args.status:
            result = statuses(root, manifest)
            print({"gpu_hours": result["allocated_gpu_hours"], "jobs": [
                {k: job[k] for k in ("id", "arm", "phase", "state")} for job in result["jobs"]]})
            return
        assert read_json(root / "shared-audit.json")["status"] == "passed"
        assert read_json(root / "anchors/plan.json")["state"] == "frozen"
        if args.phase == "smoke":
            AnchorCache(root / "anchors")
        if args.phase == "production":
            report = read_json(root / "smoke/report.json")
            assert report["status"] == "passed" and set(report["arms"]) == set(ARMS)
            assert report["implementation"] == runtime_hashes()
            assert read_json(root / "baseline-reuse-audit.json")["status"] == "rerun_required"
        if args.phase == "confirmation":
            from equal_length.evaluation import freeze_all
            freeze_all(root, ARMS, ROOT / "method_b_losses/guidance-plan.json")
        arms = [args.phase] if args.phase in ("anchors", "smoke") else list(args.arms or ARMS)
        assert not args.arms or args.phase in ("production", "confirmation")
        for arm in arms:
            if args.phase == "production":
                AnchorCache(root / "anchors", ratio=arm in ARMS[3:])
                if arm in ARMS[3:]:
                    complete = read_json(root / "anchors/completed.json")
                    assert complete["state"] == "completed"
                    assert complete["batch_means_sha256"] == file_hash(root / "anchors/batch_means.json")
            base = f"elf_method_b_five_{arm.lower().replace('-', '_')}_{args.phase}_20261111"
            existing = [job for job in query(["ls", "--account", ACCOUNT, "--name", base, "--state", "all"])
                if job["name"] == base or (job["name"].startswith(base + "_attempt") and job["name"][len(base + "_attempt"):].isdigit())]
            assert all(job["account"] == ACCOUNT for job in existing)
            live = [job for job in existing if job["state"] in LIVE]
            assert len(live) <= 1
            completed = root / arm / ("report.json" if arm == "smoke" else "completed.json" if
                args.phase in ("anchors", "confirmation") else "screening_workflow_completed.json")
            if live or (completed.exists() and read_json(completed).get("state", read_json(completed).get("status")) in ("completed", "passed")):
                print({"arm": arm, "action": "retain existing live/completed allocation"}, flush=True)
                continue
            if existing and not args.resume:
                raise ValueError("Inspect terminal attempt, then use --resume")
            prior = [r for r in manifest["jobs"] if r["arm"] == arm and r["phase"] == args.phase]
            assert not existing or prior, "Resolve the original release before recovery"
            original = prior[-1]["commit"] if prior and args.phase != "smoke" else None
            commit, release = snapshot(ROOT, root, original)
            for dependency in ("transformers", "lejepa"):
                link = release / "third_party" / dependency
                target = Path(cluster["repo"]) / "third_party" / dependency
                if link.resolve() != target.resolve():
                    link.unlink()
                    link.symlink_to(target, target_is_directory=True)
            if args.phase == "production":
                for name, digest in report["implementation"].items():
                    assert file_hash(release / name) == digest
                from equal_length.resume_validation import verify
                verify(RESUME_VALIDATION, release)
            attempt = max([1 if j["name"] == base else int(j["name"].split("_attempt")[-1]) for j in existing], default=0) + 1
            name = base if attempt == 1 else f"{base}_attempt{attempt}"
            command = ["eai", "job", "new", "--account", ACCOUNT, "--restartable", "--name", name,
                "--image", cluster["image"], "--cpu", "64", "--mem", "512", "--gpu", "8",
                "--gpu-model-filter", "H100", "--max-run-time", "0", "--data", cluster["data"], "--workdir", str(release)]
            env = {"PYTHONPATH": f"{release}/src:{release}", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
                "MKL_NUM_THREADS": "4", "CC": cluster["cc"], "CXX": cluster["cxx"], "TOKENIZERS_PARALLELISM": "false",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "NCCL_ALGO": "Ring", "GUIDANCE_RELEASE": commit,
                "GUIDANCE_ACCOUNT": ACCOUNT, "TORCHINDUCTOR_CACHE_DIR": str(root / arm / "inductor"),
                "TRITON_CACHE_DIR": str(root / arm / "triton")}
            python = str(Path(cluster["repo"]) / ".venv-gpu/bin/python")
            if args.phase == "anchors":
                entry = [python, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
                    "-m", "method_b_losses.score_anchors", "--root", str(root / "anchors"),
                    "--shared", str(shared), "--teacher", str(root / "teacher")]
            elif args.phase == "smoke":
                entry = [python, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
                    "-m", "method_b_losses.smoke", "--root", str(root), "--shared", str(shared),
                    "--output", str(root / "smoke_attempts" / commit)]
            else:
                entry = [python, "-u", "-m", "equal_length.pipeline", "--study", "method_b_losses",
                    "--arm", arm, "--phase", args.phase, "--root", str(root), "--shared", str(shared)]
                if args.phase == "production":
                    entry += ["--resume-validation", str(RESUME_VALIDATION)]
                    env["GUIDANCE_RESUME_VALIDATION_SHA256"] = file_hash(RESUME_VALIDATION)
            for key, value in env.items():
                command.extend(["--env", f"{key}={value}"])
            assert command[command.index("--account") + 1] == ACCOUNT
            spec = subprocess.check_output(command + ["--dry-run", "--", *entry], text=True)
            path = root / f"{arm}-{args.phase}-{commit[:12]}-attempt{attempt}.yml"
            path.write_text(spec)
            parsed = yaml.safe_load(spec)
            assert parsed["resources"]["gpu"] == 8 and parsed["resources"]["cpu"] == 64 and parsed["resources"]["mem"] == 512
            assert "GUIDANCE_ACCOUNT=snow.research.er" in parsed["environmentVars"]
            if args.dry_run:
                print({"arm": arm, "account": ACCOUNT, "gpus": 8, "cpu": 64, "mem": 512, "spec": str(path)})
                continue
            raw = subprocess.check_output(command + ["--format", "json", "--", *entry], text=True)
            job = json.loads(raw)
            assert job["account"] == ACCOUNT and job["resources"]["gpu"] == 8
            manifest["jobs"].append({"id": job["id"], "arm": arm, "phase": args.phase, "commit": commit,
                "release": str(release), "created": job["created"], "spec": str(path), "spec_sha256": file_hash(path),
                "command": command + ["--format", "json", "--", *entry]})
            atomic_json(manifest_path, manifest)
            print({"arm": arm, "id": job["id"], "state": job["state"], "account": ACCOUNT}, flush=True)


if __name__ == "__main__":
    main()

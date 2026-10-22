"""Finalize only the known post-evaluation reporting error, without restarting jobs."""
import fcntl
import hashlib
import json
import math
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from reproduction.common import OUTPUT, ROOT, STEPS, digest, read_json, write_json
from reproduction.report import render_report

BASELINE = Path("/home/toolkit/ELF/conditional_sigreg/local-a-reuse.json")
METRICS = ("gen_ppl", "entropy", "repeated_4gram_fraction", "duplicate_text_rate")


def verify_setting(folder, arm, sampler, seed, spec=None, inputs_hash=None, plan_hash=None):
    m = read_json(folder / "metrics.json")
    g = read_json(folder / "generation.json")
    for key, expected in {"arm": arm, "sampler": sampler, "seed": seed,
                          "stage": "confirmation", "cfg": 1, "sc_cfg": 3,
                          "requested_count": 1000, "generated_count": 1000}.items():
        assert m[key] == expected, (folder, key)
    assert m["scoring_failures"] == [], (folder, "scoring_failures")
    assert all(isinstance(m[k], (int, float)) and math.isfinite(m[k]) for k in METRICS)
    for file in ("samples.jsonl", "per_sample_scores.jsonl", "generation.json"):
        assert digest(folder / file) == m["artifact_hashes"][file], (folder, file)
    assert g["identity"] == m["identity"]
    assert g["samples_sha256"] == m["artifact_hashes"]["samples.jsonl"]
    for key, expected in {"arm": arm, "sampler": sampler, "seed": seed,
                          "phase": "confirmation", "sc_cfg": 3, "cfg": 1,
                          "world_size": 8, "requested_count": 1000,
                          "global_batch_size": 512}.items():
        assert m["identity"][key] == expected, (folder, "identity", key)
    if spec is not None:
        assert g["checkpoint_sha256"] == spec["checkpoint_sha256"]
        assert g["ema_state_hash"] == spec["ema_state_hash"]
        assert m["identity"]["inputs_sha256"] == inputs_hash
        assert m["identity"]["plan_sha256"] == plan_hash
    samples = [json.loads(l) for l in (folder / "samples.jsonl").read_text().splitlines()]
    scores = [json.loads(l) for l in (folder / "per_sample_scores.jsonl").read_text().splitlines()]
    assert [r["id"] for r in samples] == [r["id"] for r in scores] == list(range(1000))
    for sample, score in zip(samples, scores):
        assert hashlib.sha256(sample["generated"].encode()).hexdigest() == score["text_sha256"]
        assert score["scoring_failure"] is None
        if score["nonempty"]:
            assert score["ppl"] is not None and math.isfinite(score["ppl"])
    nonempty = [r for r in scores if r["nonempty"]]
    assert m["nonempty_count"] == len(nonempty)
    assert m["ppl_scored_count"] == sum(r["ppl"] is not None for r in scores)
    assert m["entropy_scored_count"] == sum(r["entropy"] is not None for r in scores)
    weighted = [r for r in scores if r["ppl"] is not None]
    rebuilt = math.exp(math.fsum(math.log(r["ppl"]) * r["ppl_token_weight"] for r in weighted) /
                       sum(r["ppl_token_weight"] for r in weighted))
    assert math.isclose(rebuilt, m["gen_ppl"], rel_tol=1e-9)
    assert abs(statistics.mean(r["entropy"] for r in scores if r["entropy"] is not None) - m["entropy"]) < 2e-6
    assert math.isclose(statistics.mean(r["repeated_4gram_fraction"] for r in scores if r["repeated_4gram_fraction"] is not None),
                        m["repeated_4gram_fraction"], abs_tol=1e-12)
    texts = [s["generated"] for s in samples if s["generated"].strip()]
    assert math.isclose(1-len(set(texts))/len(texts), m["duplicate_text_rate"], abs_tol=1e-12)
    return {"folder": str(folder), "metrics_sha256": digest(folder / "metrics.json"),
            "artifacts": m["artifact_hashes"], "samples": len(samples),
            "nonempty": len(nonempty), "scoring_failures": [], "metrics_recomputed": True}


def scheduler_receipts():
    raw = subprocess.check_output(["eai", "job", "ls", "--account", "snow.research.er",
        "--name", "elf_reproduction_original_t5_20261021", "--state", "all", "--format", "json"],
        text=True, timeout=30)
    jobs = {j["id"]: j for l in raw.splitlines() if l.strip().startswith("{") for j in [json.loads(l)]}
    history = read_json(OUTPUT / "submission-history.json")
    records = []
    for submitted in history:
        j = jobs[submitted["id"]]
        assert j["account"] == submitted["account"] == "snow.research.er"
        assert j["resources"]["gpu"] == submitted["resources"]["gpu"] == 8
        assert j["state"] in {"FAILED", "SUCCEEDED", "COMPLETED"}, (j["id"], j["state"])
        runs = []
        for run in j["runs"]:
            assert run["startedOn"] and run["endedOn"], (j["id"], "unterminated run")
            seconds = (datetime.fromisoformat(run["endedOn"].replace("Z", "+00:00")) -
                       datetime.fromisoformat(run["startedOn"].replace("Z", "+00:00"))).total_seconds()
            assert seconds >= 0
            runs.append({k: run[k] for k in ["id", "startedOn", "endedOn", "state", "exitCode"]} |
                        {"allocated_seconds": seconds, "gpu_hours": seconds*8/3600})
        records.append({"id": j["id"], "name": j["name"], "state": j["state"],
                        "account": j["account"], "gpus": 8, "runs": runs})
    return records


def main():
    with (OUTPUT / "pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUTPUT / "completed.json").exists():
            print(json.dumps({"already_completed": True, "receipt": str(OUTPUT / "completed.json")}))
            return
        scheduler = scheduler_receipts()
        submission = read_json(OUTPUT / "submission.json")
        current = next(j for j in scheduler if j["id"] == submission["id"])
        assert current["state"] == "FAILED"
        failure = read_json(OUTPUT / "failure.json")
        assert failure["error"] == "KeyError('scoring_failure_count')"
        assert "in report" in failure["traceback"] and "scoring_failure_count" in failure["traceback"]
        manifest = read_json(ROOT / "reproduction/manifest.json")
        for relative, expected in manifest["upstream_source_sha256"].items():
            assert digest(Path(submission["release"]) / relative) == expected
        smoke = read_json(OUTPUT / "smoke-passed.json")
        assert smoke["state"] == "passed" and smoke["exact_state_after_load_all_ranks"]
        assert smoke["all_rank_data_rng_match"] and smoke["same_initialization_all_ranks"]
        production = read_json(OUTPUT / "production/completed.json")
        assert production["state"] == "completed" and production["steps"] == STEPS and production["epoch"] == 5
        for rank in range(8):
            final = read_json(OUTPUT / f"production/final-rank-{rank}.json")
            initial = read_json(OUTPUT / f"production/initial-rank-{rank}.json")
            assert final["step"] == STEPS
            assert all(final[k] is True for k in ("encoder_unchanged", "model_finite", "ema_finite"))
            assert final["encoder_hash"] == initial["encoder"]
        evaluation = read_json(OUTPUT / "evaluation-completed.json")
        assert evaluation["state"] == "completed" and evaluation["samples"] == 6000
        stages = [json.loads(l) for l in (OUTPUT / "stages.jsonl").read_text().splitlines()]
        for name in ("production", "evaluation"):
            assert [s for s in stages if s["stage"] == name][-1]["returncode"] == 0
        inputs = read_json(OUTPUT / "evaluation-inputs.json")
        spec = inputs["arms"]["R"]
        assert spec["step"] == STEPS and spec["epoch"] == 5
        assert Path(spec["checkpoint"]) == OUTPUT / f"production/checkpoint_{STEPS}"
        assert digest(spec["checkpoint"]) == spec["checkpoint_sha256"]
        recovery = OUTPUT / f"production/recovery/checkpoint_{STEPS}"
        commit = read_json(recovery / "commit.json")
        assert commit["step"] == STEPS and commit["epoch"] == 5 and commit["world"] == 8
        assert commit["checkpoint_sha256"] == spec["checkpoint_sha256"]
        for rank in range(8):
            name = f"rank-{rank}.pt"
            assert digest(recovery / name) == commit["shards"][name]
        settings = []
        for sampler in ("primary", "secondary"):
            for seed in (20, 21, 22):
                folder = OUTPUT / f"R/confirmation/{sampler}/sc_3/seed_{seed}"
                metrics = read_json(folder / "metrics.json")
                assert metrics["evaluator_hash"] == inputs["evaluator"]["content_hash"]
                assert metrics["identity"]["execution_commit"] == manifest["evaluation_commit"]
                settings.append(verify_setting(folder, "R", sampler, seed, spec,
                    digest(OUTPUT / "evaluation-inputs.json"), digest(OUTPUT / "evaluation-plan.json")))
        gpu_hours = sum(run["gpu_hours"] for job in scheduler for run in job["runs"])
        audit = {"state": "passed", "training_updates": STEPS, "evaluation_samples": 6000,
                 "settings": settings, "scheduler": scheduler, "allocated_gpu_hours": gpu_hours,
                 "accounting_scope": "All submitted attempts and all allocated runs, excluding queue; no nested stage double counting",
                 "original_failure_preserved": failure, "finalizer_sha256": digest(__file__),
                 "renderer_sha256": digest(ROOT / "reproduction/report.py"),
                 "execution_commit": submission["commit"], "time": time.time()}
        render_report(OUTPUT, BASELINE)
        with (OUTPUT / "REPORT.md").open("a") as f:
            f.write(f"\nFinal artifact audit: passed. Training and evaluation completed successfully. "
                    f"The GPU worker subsequently exited with the known report-field KeyError; this CPU finalizer "
                    f"repaired only the report. The scheduler state remains FAILED and is retained in final-audit.json. "
                    f"Allocated compute across all attempts: {gpu_hours:.3f} H100 GPU-hours, excluding queue time.\n")
        write_json(OUTPUT / "final-audit.json", audit)
        write_json(OUTPUT / "reporting-finalization.json", {
            "state": "completed", "scope": "CPU report-field repair after successful training and evaluation",
            "original_scheduler_state": current["state"], "original_failure_retained": str(OUTPUT / "failure.json"),
            "final_audit_sha256": digest(OUTPUT / "final-audit.json"), "time": time.time()})
        write_json(OUTPUT / "status.json", {"state": "completed_with_report_repair",
            "scheduler_state": current["state"], "time": time.time()})
        write_json(OUTPUT / "completed.json", {"state": "completed", "training_updates": STEPS,
            "evaluation_samples": 6000, "ended": time.time(), "report": str(OUTPUT / "REPORT.md"),
            "reporting_repair": True, "scheduler_state": current["state"],
            "allocated_gpu_hours": gpu_hours, "final_audit_sha256": digest(OUTPUT / "final-audit.json")})
        print(json.dumps({"state": "completed", "report": str(OUTPUT / "REPORT.md"),
                          "gpu_hours": gpu_hours, "scheduler_state": current["state"]}))


if __name__ == "__main__":
    main()

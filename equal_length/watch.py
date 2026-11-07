"""Observe existing jobs until a checkpoint is ready or scheduler action is due.

This watcher never submits, restarts, or cancels jobs. It refreshes the existing
progress artifact and exits so the agent can inspect any terminal failure.
"""
import argparse
import json
from pathlib import Path
import time

from guidance_sweep.submit import LIVE, statuses
from t5_adaptation.common import read_json
from .audit import MILESTONES
from .objective import ARMS
from .report import progress


def observe(root):
    scheduler = statuses(root, read_json(root / "submission.json"))
    latest = {job["arm"]: job for job in scheduler["jobs"] if job["phase"] in ("production", "confirmation")}
    assert set(latest) == set(ARMS), "Resolve missing study jobs before monitoring"
    snapshot = progress(root, scheduler)
    ready = []
    for arm in ARMS:
        for step in MILESTONES:
            folder = root / arm / "adaptation"
            audited = root / "report" / f"{arm}-adaptation-{step:06d}.json"
            if ((folder / f"milestone-{step:06d}.pt").exists()
                    and (folder / f"diagnostics-{step:06d}.json").exists()
                    and (not audited.exists() or read_json(audited).get("status") != "passed")):
                ready.append({"arm": arm, "update": step})
    jobs = {arm: {key: job[key] for key in ("id", "phase", "state")} for arm, job in latest.items()}
    for arm, job in latest.items():
        jobs[arm]["runs"] = [
            {key: run[key] for key in ("id", "state", "startedOn", "endedOn", "nodeName")}
            for run in job["runs"]
        ]
    failed = [arm for arm, job in latest.items() if job["state"] not in LIVE | {"SUCCEEDED"}]
    completed = all(job["state"] == "SUCCEEDED" for job in latest.values())
    updates = {arm: read_json(root / arm / "adaptation/status.json")["updates"] for arm in ARMS}
    stages = {arm: [name for name, state in record["stages"].items() if state == "running"]
              for arm, record in snapshot["arms"].items()}
    elf = {}
    for arm, record in snapshot["arms"].items():
        if "elf/completed.json" in record:
            elf[arm] = {"state": "completed", **record["elf/completed.json"]}
        elif "elf/status.json" in record:
            elf[arm] = record["elf/status.json"]
    return {"observed": scheduler["observed_at_utc"], "jobs": jobs, "adaptation_updates": updates,
            "running_stages": stages, "elf_progress": elf,
            "milestones_ready_for_audit": ready, "terminal_jobs_requiring_review": failed,
            "latest_submitted_phases_succeeded": completed}, bool(ready or failed or completed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=60,
                        help="Seconds between read-only scheduler observations")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    while True:
        try:
            record, action_due = observe(Path(args.root).resolve())
            print(json.dumps(record), flush=True)
            if action_due or args.once:
                return
        except Exception as error:
            # Observation failure is not evidence that a scheduler job stopped.
            if args.once:
                raise
            print(json.dumps({"observation_error": repr(error), "action": "Retry the same jobs; no resubmission"}), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

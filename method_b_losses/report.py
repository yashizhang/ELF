"""Reuse retained artifact audits for the five-loss comparison."""
import argparse
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from equal_length.audit import MILESTONES, adaptation, diagnostic
from equal_length.lengths import audit_selected_lengths
from equal_length.report import (auxiliary_examples_html, generation, progress,
                                 readout_rows, training_rows)
from guidance_sweep.common import summarize
from guidance_sweep.report import aggregate
from guidance_sweep.submit import LIVE, statuses
from pa_fluency.audit import elf_final
from pa_fluency.report import paired, tables
from t5_adaptation.common import ROOT, atomic_json, file_hash, read_json
from t5_adaptation.data import PackedC4
from .audit import source_scoring
from .losses import ARMS
from .prepare import runtime_hashes


def smoke_summary(smoke):
    """Use the slowest rank per update, since each update synchronizes ranks."""
    assert smoke["teacher_hash_before"] == smoke["teacher_hash_after"]
    assert smoke["global_source_count"] == 512 and smoke["unequal_count_global_mean"] == 256.5
    rows = []
    for arm in ARMS:
        workers = [w["arms"][arm] for w in smoke["workers"]]
        assert len(workers) == 8 and all(w["exact_next_update_replay"] for w in workers)
        assert all([u["step"] for u in w["updates"]] == list(range(1, 17)) for w in workers)
        elapsed = [max(w["updates"][i]["complete_update_seconds"] for w in workers) for i in range(16)]
        ordinary = [elapsed[i-1] for i in range(2, 17) if i % 8]
        auxiliary = [elapsed[i-1] for i in (8, 16)]
        normal_mean, auxiliary_mean = math.fsum(ordinary)/len(ordinary), math.fsum(auxiliary)/2
        rows.append({"arm": arm, "normal_update_seconds_mean": normal_mean,
            "auxiliary_update_seconds_mean": auxiliary_mean,
            "sparse_schedule_seconds_estimate": (7*normal_mean+auxiliary_mean)/8,
            "peak_allocated_bytes_any_rank": max(w["peak_memory_bytes"] for w in workers),
            "positive_fixture_routes_all_nonzero": all(all(v > 0 for v in w["fixtures"]["positive_fixture_routes"].values()) for w in workers),
            "st_direct_max_error": max(w["fixtures"]["st_direct_max_error"] for w in workers),
            "eight_rank_exact_resume": True,
            "ratio_source_scoring": "online exact 512-source scoring included; production uses shared immutable cache" if arm in ARMS[3:] else "not required",
            "scope": "Disposable 16-update test; max rank per update; first update excluded from ordinary mean; includes forward/backward/optimizer, excludes loading, fixtures and resume replay. Full allocation cost is counted separately."})
    return rows


def training_summary(updates, evidence):
    summaries = []
    for arm in ARMS:
        group = [r for r in updates if r["arm"] == arm]
        if not group:
            continue
        aux = [r for r in group if r["updates"] % 8 == 0]
        for row in aux:
            c, a, cost = row["candidate_nll"], row["source_nll"], row["cost"]
            assert all(math.isfinite(v) for v in (c, a, cost)) and c > 0 and a > 0 and cost >= 0
            assert math.isclose(row["weighted_auxiliary"], .4*cost, abs_tol=2e-6)
            for field in ("above_source", "above_corpus", "above_batch"):
                if field in row:
                    assert 0 <= row[field] <= 1 and (8*row[field]).is_integer()
            if arm == ARMS[0]:
                assert math.isclose(cost, c, abs_tol=2e-6)
            elif arm == ARMS[3]:
                assert math.isclose(cost, c/(row["optimizer_batch_mean"]+1e-8), abs_tol=2e-6)
            else:
                threshold = a if arm == ARMS[1] else row["corpus_mean"] if arm == ARMS[2] else row["optimizer_batch_mean"]
                lower = max(0., c-threshold)/(threshold+1e-8) if arm == ARMS[4] else max(0., c-threshold)
                assert cost + 2e-6 >= lower  # Mean of hinges, not hinge of the rank mean.
                activity = "above_source" if arm == ARMS[1] else "above_corpus" if arm == ARMS[2] else "above_batch"
                assert row["active_hinge"] == row[activity]
        prior, numerator = 0, []
        for row in group:
            numerator.append((row["native_target_tokens"] - prior) * row["native_ce"])
            prior = row["native_target_tokens"]
            assert math.isfinite(row["grad_norm"]) and math.isfinite(row["native_ce"])
        entry = {"arm": arm, "observed_updates": len(group), "last_update": group[-1]["updates"],
            "native_ce_global_token_mean": math.fsum(numerator) / prior,
            "auxiliary_updates": len(aux), "nonfinite_logged_updates": 0,
            "clipped_updates": sum(r["gradient_clipped"] for r in group),
            "gradient_clipped_fraction": sum(r["gradient_clipped"] for r in group) / len(group),
            "largest_preclip_gradient_norm": max(r["grad_norm"] for r in group),
            "full_update_csv": str(evidence / "updates.csv"),
            "scope": "Single-training-seed trajectory diagnostics; scalar losses have different scales and are not ranked as quality metrics"}
        for name in ("cost", "weighted_auxiliary", "candidate_nll", "source_nll", "nll_difference",
                     "above_source", "above_corpus", "above_batch", "corpus_mean", "optimizer_batch_mean", "active_hinge"):
            if aux and all(name in r for r in aux):
                entry[name] = summarize(r[name] for r in aux)
        if aux and "active_hinge" in aux[0]:
            entry["positive_rank_mean_hinge_updates"] = sum(r["active_hinge"] > 0 for r in aux)
        summaries.append(entry)
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/toolkit/ELF/artifacts/method_b_five_losses")
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root, shared = Path(args.root).resolve(), Path(args.shared).resolve()
    destination, evidence = root / "report/tables", root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(exist_ok=True)
    study = read_json(ROOT / "method_b_losses/study.json")
    assert study == read_json(root / "study.json")
    assert file_hash(ROOT / "GOAL.md") == study["goal"]["sha256"]
    assert study["estimator"] == "B" and study["production_arms"] == list(ARMS)
    assert read_json(root / "baseline-reuse-audit.json")["status"] == "rerun_required"
    assert file_hash(root / "baseline-reuse-audit.json") == study["baseline_audit"]["sha256"]
    for record in study["retained_contracts"].values():
        assert file_hash(record["path"]) == record["sha256"]
    assert read_json(study["historical_qualification"]["path"])["status"] == "FAIL"
    assert file_hash(study["historical_qualification"]["path"]) == study["historical_qualification"]["sha256"]
    assert file_hash(ROOT / "method_b_losses/guidance-plan.json") == study["guidance_plan"]["sha256"]
    scheduler = statuses(root, read_json(root / "submission.json"))
    previous = read_json(root / "progress.json") if (root / "progress.json").exists() else {}
    current = progress(root, scheduler, arms=ARMS, branch="method-b-five-losses")
    atomic_json(root / "progress.json", previous | current)
    atomic_json(destination / "status.json", {"state": "incomplete", "observed_utc": scheduler["observed_at_utc"],
        "scope": "All fixed-budget adaptation, ELF, confirmation and final scientific review remain required"})
    compute = [{"arm": j["arm"], "phase": j["phase"], "job_id": j["id"], "job_state": j["state"],
        "account": j["account"], "gpus": j["resources"]["gpu"], **run} for j in scheduler["jobs"] for run in j["runs"]]
    tables(destination, "compute", compute)
    tables(destination, "compute_summary", [{"group": group,
        "allocated_gpu_hours": sum(r["allocated_gpu_hours"] for r in compute if r["arm"] == group),
        "provisional": any(r["provisional"] for r in compute if r["arm"] == group),
        "accounting": "Each realized allocation once, all attempts; queued time excluded; stage times nested"}
        for group in ("anchors", "smoke", *ARMS)])
    tables(destination, "stage_times", [{"arm": arm, "attempt_file": str(p), **read_json(p)}
        for arm in ARMS for p in sorted((root / arm / "stage_attempts").glob("*.json"))])
    source_audit, work = source_scoring(root / "anchors", shared, args.complete)
    atomic_json(evidence / "source-anchor-audit.json", source_audit)
    tables(destination, "source_scoring_work", work)
    updates, components, counts = training_rows(root, args.complete, arms=ARMS)
    tables(evidence, "updates", updates)
    tables(destination, "training_summary", training_summary(updates, evidence))
    tables(destination, "gradient_components", components)
    tables(destination, "scorer_counts", counts)
    smoke_path = root / "smoke/report.json"
    if not smoke_path.exists() or read_json(smoke_path)["status"] != "passed":
        assert not args.complete, "Shared five-loss smoke is not passed"
        print({"state": "incomplete", "stage": "smoke", "jobs": current["jobs"]})
        return
    smoke = read_json(smoke_path)
    assert set(smoke["arms"]) == set(ARMS) and smoke["implementation"] == runtime_hashes()
    tables(destination, "smoke_summary", smoke_summary(smoke))
    lengths, length_summaries, length_audit = audit_selected_lengths(shared, smoke, updates, arms=ARMS)
    tables(evidence, "selected_sources", lengths)
    tables(destination, "source_lengths", length_summaries)
    length_audit["selected_sources_sha256"] = file_hash(evidence / "selected_sources.json")
    atomic_json(evidence / "source-length-audit.json", length_audit)
    if args.complete:
        assert not any(j["state"] in LIVE for j in scheduler["jobs"])
        assert all(not r["provisional"] for r in compute)
        for arm in ARMS:
            assert read_json(root / arm / "completed.json")["state"] == "completed"
            for phase in ("production", "confirmation"):
                assert any(j["arm"] == arm and j["phase"] == phase and j["state"] == "SUCCEEDED" for j in scheduler["jobs"])
        for relative, digest in study["data_manifests"].items():
            assert file_hash(shared / relative) == digest
        assert file_hash(root / "teacher/pytorch_model.bin") == study["teacher_checkpoint"]["sha256"]
        from equal_length.verify_decoder import verify
        assert verify(shared) == read_json(ROOT / "equal_length/decoder_contract_verification.json")
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    packed = PackedC4(shared / "c4/validation", source_length=568, count=16)
    allowed = torch.ones(len(tokenizer), dtype=torch.bool)
    allowed[tokenizer.all_special_ids] = False
    checkpoint_rows, diagnostic_rows, fixed, audits = [], [], [], {}
    for arm in ARMS:
        out = root / arm / "adaptation"
        audits[arm] = {}
        for step in (0, *MILESTONES):
            path = out / f"diagnostics-{step:06d}.json"
            if path.exists():
                checked = diagnostic(path, arm, packed, tokenizer, allowed, study_name="method_b_losses")
                atomic_json(evidence / f"{arm}-diagnostics-{step:06d}.json", checked)
                row = {k: v for k, v in checked.items() if k != "rows"}
                for name in ("cost", "source_nll", "candidate_nll", "active_hinge", "length", "weighted_auxiliary",
                             "above_source", "above_corpus", "above_batch", "corpus_mean", "optimizer_batch_mean"):
                    if name in checked["rows"][0]:
                        row[name] = summarize(r[name] for r in checked["rows"])
                diagnostic_rows.append(row)
                fixed.extend({"arm": arm, **r} for r in checked["rows"][:3])
            else:
                assert not args.complete, f"Missing {path}"
            if not step:
                continue
            path = out / f"milestone-{step:06d}.pt"
            if not path.exists():
                assert not args.complete, f"Missing {path}"
                continue
            audit_path = evidence / f"{arm}-adaptation-{step:06d}.json"
            digest = read_json(path.with_suffix(".json"))["sha256"]
            cached = read_json(audit_path) if audit_path.exists() else None
            checked = cached if not args.complete and cached and cached["sha256"] == digest else adaptation(
                path, shared, study, smoke, study_name="method_b_losses", arms=ARMS)
            atomic_json(audit_path, checked)
            audits[arm][step] = checked
            checkpoint_rows.append({"arm": arm, "updates": step, "checkpoint_sha256": checked["sha256"],
                "encoder_state_hash": checked["encoder_state_hash"], **checked["counters"]})
    tables(destination, "adaptation", checkpoint_rows)
    tables(destination, "heldout_fluency", diagnostic_rows)
    atomic_json(evidence / "fixed_auxiliary_texts.json", fixed)
    auxiliary_examples_html(evidence / "fixed_auxiliary_texts.html", fixed)
    tables(destination, "readout", readout_rows(root, shared, audits, complete=args.complete, arms=ARMS))
    if not args.complete:
        print({"state": "incomplete", "audited_milestones": len(checkpoint_rows), "jobs": current["jobs"]})
        return
    assert len(checkpoint_rows) == 15 and len(diagnostic_rows) == 20
    elf = {}
    for arm in ARMS:
        assert read_json(root / arm / "adaptation/latest.json")["sha256"] == audits[arm][38147]["sha256"]
        assert read_json(root / arm / "adaptation/status.json")["teacher_unchanged"]
        elf[arm] = elf_final(root / arm, shared, audits[arm][38147])
        atomic_json(evidence / f"{arm}-elf-final.json", elf[arm])
    assert {row["initial_state_hash"] for row in elf.values()} == {"7ef18e4d2f653a4ac286726855b0ead1e86002e01ac18747169b04b2cd068357"}
    rows, qualitative = generation(root, arms=ARMS, plan=ROOT / "method_b_losses/guidance-plan.json")
    tables(destination, "per_seed", rows)
    tables(destination, "aggregate", aggregate(rows))
    contrasts = tuple((arm, ARMS[1]) for arm in ARMS if arm != ARMS[1])
    differences = paired(rows, contrasts)
    tables(destination, "paired_differences", differences)
    tables(destination, "matched_sc3", [r for r in differences if r["left_sc_cfg"] == r["right_sc_cfg"] == 3])
    atomic_json(evidence / "qualitative_samples.json", qualitative)
    cards = []
    for row in qualitative:
        title = f"{row['arm']} / {row['sampler']} / SC={row['sc_cfg']} / seed=20 / id={row['id']}"
        cards.append(f"<article><h2>{html.escape(title)}</h2><p>{html.escape(json.dumps(row['scores']))}</p><pre>{html.escape(row['generated']) or '[empty output]'}</pre></article>")
    (evidence / "qualitative_samples.html").write_text("<!doctype html><meta charset='utf-8'><title>Fixed five-loss samples</title>"
        "<style>body{max-width:1000px;margin:40px auto;font:16px/1.5 system-ui}article{border-top:1px solid #ccc;padding:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
        "<h1>Fixed unfiltered outputs</h1><p>Seed 20, IDs 0–2 for every frozen confirmed setting. Complete text.</p>" + "".join(cards))
    atomic_json(destination / "artifact_audit.json", {"status": "verified_artifacts", "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "adaptation_milestones": 15, "heldout_settings": 20, "elf": elf, "generation_settings": len(rows),
        "generated_samples": sum(r["generated_count"] for r in rows), "allocated_gpu_hours": scheduler["allocated_gpu_hours"],
        "historical_B_cost_charged": False,
        "scope": "Artifact integrity only; fixed qualitative review, sampler plots, RESULTS.md, loss_selection.json and requirement-by-requirement completion audit remain necessary"})
    atomic_json(destination / "status.json", {"state": "artifacts_verified", "observed_utc": scheduler["observed_at_utc"],
        "goal_complete": False, "remaining": "Scientific interpretation, qualitative review, plots and final deliverable audit"})
    print({"state": "artifacts_verified", "generated_samples": sum(r["generated_count"] for r in rows)})


if __name__ == "__main__":
    main()

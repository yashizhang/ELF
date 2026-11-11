"""Audit and summarize completed evidence; never infer missing results."""
import argparse
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from guidance_sweep.common import METRICS, SAMPLERS, SCALES, select_confirmation, summarize
from guidance_sweep.report import aggregate, audit_setting
from guidance_sweep.submit import LIVE, statuses
from pa_fluency.audit import elf_final
from pa_fluency.report import tables, paired, verify_aggregates, references, generation as historical_pa_generation
from t5_adaptation.common import ROOT, atomic_json, directory_manifest, file_hash, object_hash, read_json
from t5_adaptation.data import PackedC4
from .audit import adaptation, diagnostic, MILESTONES
from .objective import ARMS


def progress(root, scheduler, *, arms=ARMS, branch="fluency-equal-length-11b"):
    result = {"goal_state": "active", "observed_utc": scheduler["observed_at_utc"], "checkout": str(ROOT),
        "branch": branch, "allocated_gpu_hours": scheduler["allocated_gpu_hours"],
        "jobs": [{k: j[k] for k in ("arm", "phase", "id", "state", "account")} for j in scheduler["jobs"]], "arms": {}}
    for arm in arms:
        out = root / arm
        record = {}
        for relative in ("adaptation/status.json", "adaptation/latest.json", "elf/status.json", "elf/completed.json",
                         "screening_workflow_completed.json", "completed.json"):
            path = out / relative
            if path.exists():
                value = read_json(path)
                source = value.get("counters", value)
                record[relative] = {k: source[k] for k in ("state", "updates", "step", "epochs", "epoch",
                    "nominal_positions", "native_ce", "cost", "active_hinge", "wall_seconds",
                    "steps_per_second", "eta_seconds", "invocation_wall_seconds") if k in source}
                if relative == "elf/status.json" and (out / "stage-elf.json").exists():
                    # Status survives preemption. Until the resumed invocation logs
                    # an update, its retained counters describe the earlier attempt.
                    started = read_json(out / "stage-elf.json").get("started")
                    if started is not None:
                        record[relative]["metrics_from_current_invocation"] = path.stat().st_mtime >= started
                        record[relative]["metric_file_updated_utc"] = datetime.fromtimestamp(
                            path.stat().st_mtime, timezone.utc).isoformat()
        record["stages"] = {p.stem.removeprefix("stage-"): read_json(p)["state"] for p in sorted(out.glob("stage-*.json"))}
        result["arms"][arm] = record
    atomic_json(root / "progress.json", result)
    return result


def training_rows(root, complete, *, arms=ARMS):
    updates, components, counts = [], [], []
    for arm in arms:
        path = root / arm / "adaptation/train.jsonl"
        if not path.exists():
            assert not complete, f"Missing {path}"
            continue
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        retained = {r["updates"]: r for r in raw}
        if complete:
            assert sorted(retained) == list(range(1, 38148))
        invocations, previous_step = [], 0
        for row in raw:
            if not invocations or row["updates"] <= previous_step or row.get("invocation_id") != invocations[-1].get("invocation_id"):
                invocations.append(row)
            else:
                invocations[-1] = row
            previous_step = row["updates"]
        final_counts = {read_json(p)["invocation_id"]: read_json(p) for p in (root / arm / "adaptation").glob("scorer-invocation-*.json")}
        counts.extend({"arm": arm, "observed_invocation": index, "invocation_id": r.get("invocation_id"), "invocation_start_update": r["invocation_start_update"],
            "last_logged_update": r["updates"], "actual_scorer_calls": r["scorer_calls_this_invocation_global"],
            "actual_scorer_tokens": r["scorer_tokens_this_invocation_global"],
            "scope": "Observed calls, including component/held-out scoring and replayed updates. Completed invocation totals include final diagnostics; incomplete invocations stop at the last logged update.",
            **final_counts.get(r.get("invocation_id"), {})}
            for index, r in enumerate(invocations))
        if complete:
            assert invocations[-1]["invocation_id"] in final_counts
        for step, row in sorted(retained.items()):
            assert row["updates"] == step and row["nominal_positions"] == step * 512 * 512
            assert row["invalid_outputs"] == 0
            assert row["auxiliary_coefficient"] == (.4 if step % 8 == 0 else 0)
            if step % 8 == 0:
                assert 0 < row["content_length"] <= 568 and row["cost"] >= 0
                if "active_hinge" in row:
                    assert 0 <= row["active_hinge"] <= 1
                if arm in ("B-L1-NLL", "B-L4-BatchRatio"):
                    assert "active_hinge" not in row
            updates.append({"arm": arm, **{k: v for k, v in row.items() if k != "component_gradient_norms"},
                "weighted_surrogate": .4 * row["auxiliary"] if step % 8 == 0 else 0})
            for component, values in row["component_gradient_norms"].items():
                components.append({"arm": arm, "updates": step, "component": component, **values})
    return updates, components, counts


def readout_rows(root, shared, adaptation_audits, *, complete=False, arms=ARMS):
    rows = []
    original = read_json(shared / "original_probe.json")
    for arm in arms:
        for step, path in ((0, shared / "original_probe.json"), (3815, root / arm / "readout_milestones/3815/readout.json"),
                           (11445, root / arm / "readout_milestones/11445/readout.json"), (38147, root / arm / "readout.json")):
            if not path.exists():
                continue
            record = read_json(path)
            encoder = shared / "t5" if step == 0 else root / arm / (
                "encoder" if step == 38147 else f"readout_milestones/{step}/encoder")
            manifest = read_json(encoder / "manifest.json")
            assert record["identity"]["encoder_hash"] == manifest["content_hash"]
            if step:
                expected = adaptation_audits[arm][step]
                assert manifest["state_hash"] == expected["encoder_state_hash"]
                assert manifest["provenance"]["source_checkpoint_sha256"] == expected["sha256"]
                assert manifest["provenance"]["diagnostic_only"] == (step != 38147)
            if complete:
                assert directory_manifest(encoder)["content_hash"] == manifest["content_hash"]
            assert record["status"] == "completed" and record["initial_readout_hash"] == original["initial_readout_hash"]
            assert {k: v for k, v in record["identity"].items() if k != "encoder_hash"} == {
                    k: v for k, v in original["identity"].items() if k != "encoder_hash"}
            rows.extend({"arm": arm, "updates": step, "condition": name, **metrics, "source": str(path),
                         "source_sha256": file_hash(path), "encoder_export_hash": manifest["content_hash"]}
                        for name, metrics in record["metrics"].items())
    return rows


def auxiliary_examples_html(path, rows):
    """Render the already-fixed examples without selecting by their quality."""
    cards = []
    for row in rows:
        title = f"{row['arm']} / update={row['update']} / id={row['id']} / L={row['length']}"
        scores = {key: row[key] for key in ("source_nll", "candidate_nll", "cost", "active_hinge",
            "weighted_auxiliary", "corpus_mean", "optimizer_batch_mean", "above_source", "above_corpus", "above_batch") if key in row}
        candidates = []
        for index, text in enumerate(row["candidate_texts"]):
            side = ("+epsilon", "-epsilon")[index] if row["arm"].endswith("C") else "sampled"
            label = f"Candidate {side}: {len(row['candidate_ids'][index])} scored T5 content tokens"
            candidates.append(f"<h3>{html.escape(label)}</h3><pre>{html.escape(text) or '[empty output]'}</pre>")
        cards.append(f"<article><h2>{html.escape(title)}</h2><p>{html.escape(json.dumps(scores))}</p>"
            f"<details><summary>Complete source</summary><pre>{html.escape(row['source_text'])}</pre></details>"
            + "".join(candidates) + "</article>")
    path.write_text("<!doctype html><meta charset='utf-8'><title>Fixed auxiliary outputs</title>"
        "<style>body{max-width:1000px;margin:40px auto;font:16px/1.5 system-ui}article{border-top:1px solid #ccc;padding:20px 0}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}p{overflow-wrap:anywhere}</style>"
        "<h1>Fixed auxiliary outputs</h1><p>Held-out IDs 0–2 from every available initialization/milestone diagnostic. "
        "Complete candidates are retained without quality filtering. Student evaluation mode is used for these diagnostics; "
        "training retains dropout.</p><p>Scores use direct T5 IDs. Rendered text is not retokenized for scoring. "
        "For C, candidate NLL, hinge cost and active fraction are averages over the two displayed antithetic branches. "
        "These are auxiliary diagnostics, not the downstream GPT-2 Large evaluation.</p>"
        "<p><a href='fixed_auxiliary_texts.json'>Full records with source/candidate token IDs</a></p>" + "".join(cards))


def generation(root, *, arms=ARMS, plan=None):
    frozen_all = read_json(root / "all-frozen-selections.json")
    frozen_time = datetime.fromisoformat(frozen_all["frozen_at_utc"]).timestamp()
    rows, qualitative = [], []
    plan = plan or ROOT / "equal_length/guidance-plan.json"
    for arm in arms:
        out = root / arm
        assert file_hash(out / "frozen-selection.json") == frozen_all["arms"][arm]
        inputs_path = out / "evaluation-inputs.json"
        inputs, selection = read_json(inputs_path), read_json(out / "frozen-selection.json")
        assert selection["plan_sha256"] == file_hash(plan)
        assert read_json(out / "guidance_audit.json")["ordinary_cfg_inactive"]
        for phase in ("screening", "confirmation"):
            assert read_json(out / f"{phase}_job_completed.json")["state"] == "completed"
            assert read_json(out / f"{phase}_completed.json")["ema_unchanged"]
        local = []
        for path in sorted(out.glob("*/*/sc_*/seed_*/metrics.json")):
            row, samples, scores = audit_setting(path, inputs, selection, inputs_path=inputs_path, plan_path=plan)
            verify_aggregates(row, samples, scores)
            local.append(row)
            if row["stage"] == "confirmation":
                assert row["started"] > frozen_time
                if row["seed"] == 20:
                    assert [s["id"] for s in samples[:3]] == [0, 1, 2]
                    qualitative.extend({"arm": arm, "sampler": row["sampler"], "sc_cfg": row["sc_cfg"],
                        "seed": 20, **sample, "scores": score} for sample, score in zip(samples[:3], scores[:3]))
        for sampler in SAMPLERS:
            group = [r for r in local if r["sampler"] == sampler]
            screened = [r for r in group if r["stage"] != "confirmation"]
            assert sorted(r["sc_cfg"] for r in group if r["stage"] == "screening") == SCALES
            assert select_confirmation(screened) == selection["arms"][arm][sampler]["selection"]
            low = next(r for r in screened if r["sc_cfg"] == .5)
            assert sorted(r["sc_cfg"] for r in group if r["stage"] == "extrapolation") == (
                [0., .25] if low["entropy"] is not None and low["entropy"] < 5.10 else [])
            assert len([r for r in group if r["stage"] == "refinement"]) <= 2
            for stage in ("extrapolation", "refinement"):
                path = out / f"{stage}-{sampler}.json"
                if path.exists():
                    decision = read_json(path)
                    measured = [r for r in group if r["stage"] == stage]
                    assert sorted(r["sc_cfg"] for r in measured) == sorted(decision["values"])
                    assert all(r["started"] >= datetime.fromisoformat(decision["recorded_before_execution"]).timestamp() for r in measured)
            selected = selection["arms"][arm][sampler]["selection"]["selected"]
            assert {(r["sc_cfg"], r["seed"]) for r in group if r["stage"] == "confirmation"} == {
                (s["sc_cfg"], seed) for s in selected for seed in (20, 21, 22)}
        rows.extend(local)
    for sampler in SAMPLERS:
        for seed, count in ((10, 250), (20, 1000), (21, 1000), (22, 1000)):
            name = f"{sampler}-seed{seed}-n{count}.json"
            reference = read_json(root / arms[0] / "randomness" / name)
            assert all(read_json(root / arm / "randomness" / name) == reference for arm in arms[1:])
    return rows, qualitative


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106")
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root, shared = Path(args.root).resolve(), Path(args.shared).resolve()
    destination, evidence = ROOT / "equal_length/results", root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(exist_ok=True)
    study = read_json(ROOT / "equal_length/study.json")
    assert file_hash(ROOT / "GOAL.md") == study["goal_sha256"]
    assert object_hash(read_json(ROOT / "equal_length/student_decoder_contract.json")) == study["decoder_contract_sha256"]
    assert object_hash(read_json(ROOT / "equal_length/teacher_contract.json")) == study["teacher_contract_sha256"]
    decoder_verification = read_json(ROOT / "equal_length/decoder_contract_verification.json")
    assert decoder_verification["status"] == "passed"
    assert decoder_verification["contract_sha256"] == file_hash(ROOT / "equal_length/student_decoder_contract.json")
    assert object_hash(decoder_verification["parameter_alias_groups"]) == decoder_verification["sharing_relation_sha256"]
    assert len(set(decoder_verification["shared_tensor_sha256_by_alias"].values())) == 1
    scheduler = statuses(root, read_json(root / "submission.json"))
    live = progress(root, scheduler)
    atomic_json(destination / "status.json", {"state": "incomplete", "observed_utc": scheduler["observed_at_utc"],
        "scope": "All prescribed adaptation, ELF, generation, artifact audit and scientific interpretation remain necessary."})
    tables(destination, "compute", [{"arm": j["arm"], "phase": j["phase"], "job_id": j["id"],
        "job_state": j["state"], "account": j["account"], "gpus": j["resources"]["gpu"], **run}
        for j in scheduler["jobs"] for run in j["runs"]])
    tables(destination, "stage_times", [{"arm": arm, "attempt_file": str(p), **read_json(p)}
        for arm in ARMS for p in sorted((root / arm / "stage_attempts").glob("*.json"))])
    updates, components, counts = training_rows(root, args.complete)
    # Full per-update tables belong with the raw logs, not in code snapshots.
    tables(evidence, "updates", updates)
    summaries = []
    for arm in ARMS:
        group = [r for r in updates if r["arm"] == arm]
        if not group:
            continue
        auxiliary = [r for r in group if r["updates"] % 8 == 0]
        previous, numerator = 0, []
        for row in group:
            tokens = row["native_target_tokens"] - previous
            numerator.append(tokens * row["native_ce"])
            previous = row["native_target_tokens"]
        summaries.append({"arm": arm, "observed_updates": len(group), "last_update": group[-1]["updates"],
            "native_ce_global_token_mean": math.fsum(numerator) / previous,
            "auxiliary_updates": len(auxiliary),
            "mean_actual_cost": sum(r["cost"] for r in auxiliary) / len(auxiliary) if auxiliary else None,
            "active_hinge_fraction": sum(r["active_hinge"] for r in auxiliary) / len(auxiliary) if auxiliary else None,
            "gradient_clipped_update_fraction": sum(r["gradient_clipped"] for r in group) / len(group),
            "full_update_csv": str(evidence / "updates.csv"), "raw_update_jsonl": str(root / arm / "adaptation/train.jsonl"),
            "scope": "Descriptive retained-trajectory statistics; neither training-seed uncertainty nor primary downstream quality"})
    tables(destination, "training_summary", summaries)
    tables(destination, "gradient_components", components)
    tables(destination, "scorer_counts", counts)
    if not (root / "smoke/report.json").exists():
        assert not args.complete, "Smoke not passed"
        print({"state": "incomplete", "stage": "smoke", "jobs": live["jobs"]})
        return
    smoke = read_json(root / "smoke/report.json")
    assert smoke["status"] == "passed"
    assert file_hash(root / "smoke/report.json") == read_json(root / "equal_length_qualification.json")["smoke_sha256"]
    from .lengths import audit_selected_lengths
    length_rows, length_summaries, length_audit = audit_selected_lengths(shared, smoke, updates)
    tables(evidence, "selected_sources", length_rows)
    tables(destination, "source_lengths", length_summaries)
    length_audit["selected_sources_sha256"] = file_hash(evidence / "selected_sources.json")
    atomic_json(evidence / "source-length-audit.json", length_audit)
    if args.complete:
        from .verify_decoder import verify
        assert verify(shared) == decoder_verification
        assert not any(j["state"] in LIVE for j in scheduler["jobs"])
        assert all(not run["provisional"] for j in scheduler["jobs"] for run in j["runs"])
        for arm in ARMS:
            assert (root / arm / "completed.json").exists()
            for phase in ("production", "confirmation"):
                assert any(j["arm"] == arm and j["phase"] == phase and j["state"] == "SUCCEEDED" for j in scheduler["jobs"])
        decision = read_json(root / "equal_length_qualification.json")
        assert decision["status"] == "PASS" and decision["implementation"] == smoke["implementation"]
        assert decision["smoke_sha256"] == file_hash(root / "smoke/report.json")
        for relative, digest in decision["implementation"].items():
            assert file_hash(ROOT / relative) == digest
        for relative, digest in study["data_manifests"].items():
            assert file_hash(shared / relative) == digest
        from .prepare import QUAL
        for name, digest in study["qualification_evidence"].items():
            assert file_hash(QUAL / name) == digest
        teacher = read_json(ROOT / "equal_length/teacher_contract.json")
        assert file_hash(root / "teacher/pytorch_model.bin") == teacher["model_sha256"]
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
            if not path.exists():
                assert not args.complete, f"Missing {path}"
            else:
                checked = diagnostic(path, arm, packed, tokenizer, allowed)
                atomic_json(evidence / f"{arm}-diagnostics-{step:06d}.json", checked)
                row = {k: v for k, v in checked.items() if k != "rows"}
                for name in ("cost", "source_nll", "candidate_nll", "active_hinge", "length"):
                    row[name] = summarize(r[name] for r in checked["rows"])
                diagnostic_rows.append(row)
                fixed.extend({"arm": arm, **r} for r in checked["rows"][:3])
            if step:
                path = out / f"milestone-{step:06d}.pt"
                if not path.exists():
                    assert not args.complete, f"Missing {path}"
                    continue
                audit_path = evidence / f"{arm}-adaptation-{step:06d}.json"
                digest = read_json(path.with_suffix(".json"))["sha256"]
                cached = read_json(audit_path) if audit_path.exists() else None
                checked = cached if not args.complete and cached and cached["sha256"] == digest else adaptation(path, shared, study, smoke)
                atomic_json(audit_path, checked)
                audits[arm][step] = checked
                checkpoint_rows.append({"arm": arm, "updates": step, "checkpoint_sha256": checked["sha256"],
                    "encoder_state_hash": checked["encoder_state_hash"], **checked["counters"]})
    tables(destination, "adaptation", checkpoint_rows)
    tables(destination, "heldout_fluency", diagnostic_rows)
    atomic_json(evidence / "fixed_auxiliary_texts.json", fixed)
    auxiliary_examples_html(evidence / "fixed_auxiliary_texts.html", fixed)
    tables(destination, "readout", readout_rows(root, shared, audits, complete=args.complete))
    if not args.complete:
        print({"state": "incomplete", "jobs": live["jobs"], "audited_milestones": len(checkpoint_rows)})
        return
    assert len(checkpoint_rows) == 9 and len(diagnostic_rows) == 12
    elf = {}
    for arm in ARMS:
        assert read_json(root / arm / "adaptation/latest.json")["sha256"] == audits[arm][38147]["sha256"]
        assert read_json(root / arm / "adaptation/status.json")["teacher_unchanged"]
        elf[arm] = elf_final(root / arm, shared, audits[arm][38147])
        atomic_json(evidence / f"{arm}-elf-final.json", elf[arm])
    assert len({r["initial_state_hash"] for r in elf.values()}) == 1
    rows, qualitative = generation(root)
    tables(destination, "per_seed", rows)
    tables(destination, "aggregate", aggregate(rows))
    contrasts = tuple((a, b) for i, a in enumerate(ARMS) for b in ARMS[i + 1:])
    tables(destination, "paired_differences", paired(rows, contrasts))
    retained = references(evidence)
    old_root = Path(read_json(ROOT / "pa_fluency/study.json")["artifact_root"])
    past, _ = historical_pa_generation(old_root)
    retained.extend({**r, "comparison_scope": "Historical PA native-infilling method; not a newly trained control or this complete-output objective"} for r in past)
    tables(destination, "reference_per_seed", retained)
    tables(destination, "reference_aggregate", aggregate(retained))
    atomic_json(evidence / "qualitative_samples.json", qualitative)
    cards = []
    for row in qualitative:
        title = f"{row['arm']} / {row['sampler']} / SC={row['sc_cfg']} / seed={row['seed']} / id={row['id']}"
        cards.append(f"<article><h2>{html.escape(title)}</h2><p>{html.escape(json.dumps(row['scores']))}</p><pre>{html.escape(row['generated']) or '[empty output]'}</pre></article>")
    (evidence / "qualitative_samples.html").write_text("<!doctype html><meta charset='utf-8'><title>Fixed equal-length study samples</title>"
        "<style>body{max-width:1000px;margin:40px auto;font:16px/1.5 system-ui}article{border-top:1px solid #ccc;padding:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}p{overflow-wrap:anywhere}</style>"
        "<h1>Fixed unselected outputs</h1><p>Seed 20, IDs 0–2 for every confirmed setting. Complete text, including empty or poor outputs.</p>" + "".join(cards))
    atomic_json(evidence / "scheduler-final.json", scheduler)
    atomic_json(destination / "artifact_audit.json", {"status": "verified_artifacts", "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "adaptation_milestones": 9, "heldout_settings": 12, "elf": elf,
        "generation_settings": len(rows), "generated_samples": sum(r["generated_count"] for r in rows),
        "scoring_failures": sum(len(r["scoring_failures"]) for r in rows), "allocated_gpu_hours": scheduler["allocated_gpu_hours"],
        "scope": "Artifact integrity; final qualitative review, RESULTS.md and method_selection.json are separately required."})
    atomic_json(destination / "status.json", {"state": "artifacts_verified", "observed_utc": scheduler["observed_at_utc"],
        "scope": "Scientific interpretation and fixed qualitative review remain required before goal completion."})
    print({"state": "artifacts_verified", "generated_samples": sum(r["generated_count"] for r in rows)})


if __name__ == "__main__":
    main()



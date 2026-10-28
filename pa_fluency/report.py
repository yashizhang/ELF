"""Audit available evidence; final mode requires every training/evaluation stage."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from guidance_sweep.common import METRICS, SAMPLERS, SCALES, mean_defined, select_confirmation, summarize
from guidance_sweep.report import aggregate, audit_setting, csv_rows, flat_statistics
from guidance_sweep.submit import LIVE, statuses
from t5_adaptation.common import ROOT, atomic_json, directory_manifest, file_hash, read_json
from t5_adaptation.data import PackedC4
from .audit import ARMS, MILESTONES, adaptation, diagnostic, elf_final, shared_inputs
from .fidelity import fixed_examples


def tables(destination, name, rows):
    atomic_json(destination / f"{name}.json", rows)
    csv_rows(destination / f"{name}.csv", flat_statistics(rows))


def diagnostic_counts(record, arm, length):
    rows = record["examples"]
    originals = {r["id"]: r for r in rows}
    return {"arm": arm, "updates": record["update"], "kind": "heldout", "source_token_length": length,
        "new_training_source_exposure": 0, **record["counts"],
        "sampled_tokens": sum(r["masked_tokens"] for r in rows),
        "policy_decoder_steps": sum(len(r["sampled_target_ids"]) for r in rows),
        **{f"{model}_scored_tokens": sum(r[f"{model}_source_tokens"] for r in originals.values()) +
            sum(r[f"{model}_completion_tokens"] for r in rows) for model in ("medium", "large")}}


def gradient_rows(root, checkpoint_rows):
    gradients, counts = [], []
    for arm in ARMS:
        available = [r["updates"] for r in checkpoint_rows if r["arm"] == arm]
        if not available:
            continue
        # Counters describe the retained trajectory; allocation time separately
        # includes failed attempts. Keep the latest log of any replayed update.
        records = {r["updates"]: r for r in (json.loads(line) for line in
            (root / arm / "adaptation/train.jsonl").read_text().splitlines()) if r["updates"] <= max(available)}
        prior = {k: 0 for k in ("sampled_tokens", "policy_decoder_steps", "teacher_tokens", "policy_sequences")}
        for step, row in sorted(records.items()):
            if row["component_gradient_norms"]:
                for loss, groups in row["component_gradient_norms"].items():
                    gradients.append({"arm": arm, "updates": step, "loss": loss, **groups})
                policy = 0 if arm == "PA-R" else 8
                assert row["policy_sequences"] - prior["policy_sequences"] == policy
                counts.append({"arm": arm, "updates": step, "kind": "component_gradient_diagnostic", "source_token_length": 568,
                    "new_training_source_exposure": 0, "corrupt_encoder_sequences": 512, "native_decoder_sequences": 512,
                    "noisy_decoder_sequences": 8, "sampled_sequences": policy, "teacher_evaluations_medium": 2 * policy,
                    **{k: row[k] - prior[k] for k in ("sampled_tokens", "policy_decoder_steps", "teacher_tokens")}})
            prior = row
    return gradients, counts


def progress(root, scheduler):
    result = {"goal_state": "active", "observed_utc": scheduler["observed_at_utc"], "checkout": str(ROOT),
        "branch": "pa-fluency", "jobs": [{k: j[k] for k in ("arm", "phase", "id", "state", "account")} for j in scheduler["jobs"]],
        "allocated_gpu_hours": scheduler["allocated_gpu_hours"], "arms": {}}
    for arm in ARMS:
        out = root / arm
        record = {}
        for relative in ("adaptation/status.json", "adaptation/latest.json", "elf/status.json", "elf/completed.json",
                         "screening_workflow_completed.json", "completed.json"):
            path = out / relative
            if path.exists():
                value = read_json(path)
                source = value.get("counters", value)
                record[relative] = {k: source[k] for k in ("state", "updates", "step", "epochs", "epoch", "nominal_positions",
                    "native_ce", "noisy_ce", "cost", "raw_rms", "noise_to_signal", "wall_seconds") if k in source}
                if "final" in value:
                    record[relative]["final"] = value["final"]
        record["stages"] = {p.stem.removeprefix("stage-"): read_json(p)["state"] for p in sorted(out.glob("stage-*.json"))}
        record["diagnostics"] = [p.name for p in sorted((out / "adaptation").glob("diagnostics-*.json"))]
        result["arms"][arm] = record
    atomic_json(root / "progress.json", result)
    return result


def readout_rows(root, shared, adaptation_audits, *, complete=False):
    rows = []
    original = read_json(shared / "original_probe.json")
    for arm in ARMS:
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


def paired(rows, comparisons=(("PA-SG", "PA-R"), ("PA-E2E", "PA-R"))):
    groups = {}
    for row in rows:
        if row["stage"] == "confirmation":
            groups.setdefault((row["arm"], row["sampler"], row["sc_cfg"]), {})[row["seed"]] = row
    result = []
    # Keep every measured pair for the requested arm contrasts. Entropy and repetition
    # differences accompany PPL; none of these pairs imply exact matching.
    for left, left_seeds in sorted(groups.items()):
        for right, right_seeds in sorted(groups.items()):
            if (left[0], right[0]) not in comparisons or right[1] != left[1]:
                continue
            assert set(left_seeds) == set(right_seeds) == {20, 21, 22}
            row = {"left_arm": left[0], "right_arm": right[0], "sampler": left[1], "left_sc_cfg": left[2],
                "right_sc_cfg": right[2], "direction": "left minus right", "seeds": [20, 21, 22],
                "comparison": "measured operating points; assess entropy/repetition differences jointly"}
            for metric in METRICS:
                values = [left_seeds[s][metric] - right_seeds[s][metric]
                          if left_seeds[s][metric] is not None and right_seeds[s][metric] is not None else None for s in (20, 21, 22)]
                row[metric] = summarize(values)
            result.append(row)
    return result


def verify_aggregates(row, samples, scores):
    texts = [s["generated"] for s in samples if s["generated"].strip()]
    assert math.isclose(row["empty_fraction"], 1 - len(texts) / len(samples), abs_tol=1e-12)
    duplicate = 1 - len(set(texts)) / len(texts) if texts else None
    assert row["duplicate_text_rate"] == duplicate
    for name in ("repeated_4gram_fraction", "adjacent_repetition_fraction", "gpt2_length_before", "gpt2_length_after", "t5_retokenized_length"):
        expected = mean_defined(s[name] for s in scores)
        assert row[name] is None if expected is None else math.isclose(row[name], expected, rel_tol=1e-10, abs_tol=1e-10)
        assert row[name + "_defined_count"] == sum(s[name] is not None for s in scores)


def generation(root):
    frozen_all = read_json(root / "all-frozen-selections.json")
    frozen_time = datetime.fromisoformat(frozen_all["frozen_at_utc"]).timestamp()
    rows, qualitative = [], []
    plan = ROOT / "pa_fluency/guidance-plan.json"
    for arm in ARMS:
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
            reference = read_json(root / ARMS[0] / "randomness" / name)
            assert all(read_json(root / arm / "randomness" / name) == reference for arm in ARMS[1:])
    return rows, qualitative


def references(evidence):
    """Verify retained A/C/D evidence and keep its tables outside the new study."""
    inputs_path, plan_path = ROOT / "guidance_sweep/inputs.json", ROOT / "guidance_sweep/plan.json"
    inputs = read_json(inputs_path)
    selection = read_json(ROOT / "guidance_sweep/selection.json")
    old_root = Path(inputs["artifact_root"])
    rows = []
    for arm in ("C", "D", "A_measured_local"):
        spec = inputs["arms"][arm]
        assert file_hash(spec["checkpoint"]) == spec["checkpoint_sha256"]
        for path in sorted((old_root / arm).glob("*/*/sc_*/seed_*/metrics.json")):
            row, samples, scores = audit_setting(path, inputs, selection, inputs_path=inputs_path, plan_path=plan_path)
            verify_aggregates(row, samples, scores)
            row["comparison_scope"] = "Historical reference; inference seeds are not pooled with PA runs"
            rows.append(row)
    assert len([r for r in rows if r["arm"] == "A_measured_local"]) == 6
    atomic_json(evidence / "reference-reuse.json", {"status": "verified_retained_references", "metrics": len(rows),
        "checkpoint_hashes": {a: inputs["arms"][a]["checkpoint_sha256"] for a in ("C", "D", "A_measured_local")},
        "evaluator": inputs["evaluator"], "scope": "One local A anchor per sampler, not an A frontier; historical C/D kept separate."})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/pa_fluency")
    parser.add_argument("--shared", default="artifacts/shared")
    parser.add_argument("--complete", action="store_true", help="Require and fully re-audit every final artifact")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root, shared = Path(args.root).resolve(), Path(args.shared).resolve()
    destination, evidence = ROOT / "pa_fluency/results", root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(exist_ok=True)
    study = read_json(ROOT / "pa_fluency/study.json")
    smoke = read_json(root / "smoke/report.json")
    assert file_hash(ROOT / "pa_fluency/SPEC.md") == study["spec_sha256"]
    scheduler = statuses(root, read_json(root / "submission.json"))
    atomic_json(destination / "status.json", {"state": "incomplete", "observed_utc": scheduler["observed_at_utc"],
        "scope": "Available audited evidence only; training, evaluation, and scientific interpretation must all finish."})
    live = progress(root, scheduler)
    allocation_rows = [{"arm": j["arm"], "phase": j["phase"], "job_id": j["id"], "job_state": j["state"],
        "account": j["account"], "gpus": j["resources"]["gpu"], **r} for j in scheduler["jobs"] for r in j["runs"]]
    tables(destination, "compute", allocation_rows)
    attempts = [{"arm": arm, "attempt_file": str(p), **read_json(p)} for arm in ("smoke", *ARMS)
                for p in sorted((root / arm / "stage_attempts").glob("*.json"))]
    attempts.extend({"arm": "smoke", "attempt_file": str(p), **read_json(p)} for p in
                    sorted((root / "smoke_attempts").glob("*/stage_attempts/*.json")))
    tables(destination, "stage_times", attempts)
    if args.complete:
        assert all(j["state"] not in LIVE for j in scheduler["jobs"]), "Training/evaluation still live"
        assert all((root / arm / "completed.json").exists() for arm in ARMS), "Required workflows incomplete"
        for arm in ARMS:
            for phase in ("production", "confirmation"):
                assert any(j["arm"] == arm and j["phase"] == phase and j["state"] == "SUCCEEDED" for j in scheduler["jobs"])
        assert all(not run["provisional"] for job in scheduler["jobs"] for run in job["runs"])
        atomic_json(evidence / "shared-inputs-final.json", shared_inputs(root, shared, study))
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    validation = read_json(shared / "c4/validation/manifest.json")
    packed = PackedC4(shared / "c4/validation", count=64)
    reference = read_json(root / "PA-R/adaptation/diagnostics-000000.json")
    for row in reference["examples"]:
        assert row["source_ids"] == packed[row["id"]]["input_ids"].tolist()
    diagnostic_rows, intact_rows, checkpoint_rows, available_audits = [], [], [], {}
    qualitative_infilling, fidelity_spans = [], []
    extra_counts = []
    for arm in ARMS:
        out = root / arm / "adaptation"
        for step in (0, *MILESTONES):
            path = out / f"diagnostics-{step:06d}.json"
            if not path.exists():
                assert not args.complete, f"Missing diagnostics {arm} {step}"
                continue
            audit = diagnostic(path, reference, validation, arm, tokenizer)
            extra_counts.append(diagnostic_counts(read_json(path), arm, validation["source_length"]))
            atomic_json(evidence / f"{arm}-diagnostics-{step:06d}.json", audit)
            diagnostic_rows.extend(audit["summaries"])
            examples, spans = fixed_examples(path, arm, study, tokenizer)
            qualitative_infilling.extend(examples)
            fidelity_spans.extend(spans)
            intact_rows.extend({"arm": arm, "updates": step, "length": length,
                **{k: v for k, v in value.items() if k != "covariance_eigenvalues"}} for length, value in audit["intact"].items())
        available_audits[arm] = {}
        for step in MILESTONES:
            path = out / f"milestone-{step:06d}.pt"
            if not path.exists():
                assert not args.complete, f"Missing milestone {arm} {step}"
                continue
            audit_path = evidence / f"{arm}-adaptation-{step:06d}.json"
            previous = read_json(audit_path) if audit_path.exists() else None
            expected_hash = read_json(path.with_suffix(".json"))["sha256"]
            if previous and previous["sha256"] == expected_hash and not args.complete:
                audit = previous  # Progress only; complete mode always rereads checkpoint contents.
            else:
                audit = adaptation(path, shared, study, smoke)
                atomic_json(audit_path, audit)
            available_audits[arm][step] = audit
            checkpoint_rows.append({"arm": arm, "updates": step, "checkpoint_sha256": audit["sha256"],
                "encoder_state_hash": audit["encoder_state_hash"], "baseline": audit["baseline"], **audit["counters"]})
    native_reference_path = root / "PA-R/native568/diagnostics-000000.json"
    if native_reference_path.exists():
        native_reference = read_json(native_reference_path)
        native_packed = PackedC4(shared / "c4/validation", source_length=568, count=64)
        for row in native_reference["examples"]:
            assert row["source_ids"] == native_packed[row["id"]]["input_ids"].tolist()
        protocol_hash = file_hash(ROOT / "pa_fluency/native-diagnostic-protocol.json")
        assert protocol_hash == study["native_diagnostic_protocol_sha256"]
        for arm in ARMS:
            for step in (0, *MILESTONES):
                path = root / arm / "native568" / f"diagnostics-{step:06d}.json"
                if not path.exists():
                    assert not args.complete, f"Missing native-length infilling diagnostics {arm} {step}"
                    continue
                record = read_json(path)
                if "provenance" not in record:
                    assert not args.complete, f"Native diagnostic identity incomplete: {path}"
                    continue
                assert record["provenance"]["protocol_sha256"] == protocol_hash
                assert record["provenance"]["training_updates_performed"] == 0
                if step:
                    assert record["provenance"]["checkpoint_sha256"] == available_audits[arm][step]["sha256"]
                    assert record["provenance"]["model_state_hash"] == available_audits[arm][step]["model_state_hash"]
                audit = diagnostic(path, native_reference, validation | {"source_length": 568}, arm, tokenizer)
                extra_counts.append(diagnostic_counts(record, arm, 568))
                atomic_json(evidence / f"{arm}-native568-{step:06d}.json", audit)
                diagnostic_rows.extend(audit["summaries"])
                examples, spans = fixed_examples(path, arm, study, tokenizer)
                qualitative_infilling.extend(examples)
                fidelity_spans.extend(spans)
    tables(destination, "adaptation", checkpoint_rows)
    tables(destination, "infilling", diagnostic_rows)
    tables(destination, "intact", intact_rows)
    tables(destination, "fixed_fidelity_spans", fidelity_spans)
    atomic_json(evidence / "qualitative_infilling.json", qualitative_infilling)
    gradients, gradient_counts = gradient_rows(root, checkpoint_rows)
    tables(destination, "gradient_components", gradients)
    tables(destination, "diagnostic_counts", extra_counts + gradient_counts)
    readouts = readout_rows(root, shared, available_audits, complete=args.complete)
    tables(destination, "readout", readouts)
    if not args.complete:
        print({"state": "incomplete", "live_jobs": [j for j in live["jobs"] if j["state"] in LIVE],
               "audited_adaptation_milestones": len(checkpoint_rows), "audited_infilling_settings": len(diagnostic_rows)})
        return
    assert len(checkpoint_rows) == 9 and len(diagnostic_rows) == 96 and len(readouts) == 24
    elf = {}
    for arm in ARMS:
        assert read_json(root / arm / "adaptation/latest.json")["sha256"] == available_audits[arm][38147]["sha256"]
        elf[arm] = elf_final(root / arm, shared, available_audits[arm][38147])
        atomic_json(evidence / f"{arm}-elf-final.json", elf[arm])
    assert len({r["initial_state_hash"] for r in elf.values()}) == 1
    rows, qualitative = generation(root)
    tables(destination, "per_seed", rows)
    tables(destination, "aggregate", aggregate(rows))
    tables(destination, "paired_differences", paired(rows))
    tables(destination, "latent_route_differences", paired(rows, (("PA-E2E", "PA-SG"),)))
    historical = references(evidence)
    tables(destination, "reference_per_seed", historical)
    tables(destination, "reference_aggregate", aggregate(historical))
    local_a = [r for r in historical if r["arm"] == "A_measured_local"]
    tables(destination, "local_A_differences", paired(rows + local_a,
        tuple((arm, "A_measured_local") for arm in ARMS)))
    old_root = Path(read_json(ROOT / "guidance_sweep/inputs.json")["artifact_root"])
    for sampler in SAMPLERS:
        for seed in (20, 21, 22):
            name = f"{sampler}-seed{seed}-n1000.json"
            assert read_json(root / "PA-R/randomness" / name) == read_json(old_root / "A_measured_local/randomness" / name)
    atomic_json(evidence / "qualitative_samples.json", qualitative)
    atomic_json(destination / "artifact_audit.json", {"status": "verified_artifacts", "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "adaptation_milestones": 9, "diagnostic_settings": 96, "elf": elf,
        "generation_settings": len(rows), "generated_samples": sum(r["generated_count"] for r in rows),
        "scoring_failures": sum(len(r["scoring_failures"]) for r in rows), "allocated_gpu_hours": scheduler["allocated_gpu_hours"],
        "scope": "Training and generated-artifact integrity; scientific interpretation and fixed qualitative review remain separate requirements."})
    atomic_json(destination / "status.json", {"state": "artifacts_verified", "observed_utc": scheduler["observed_at_utc"],
        "scope": "All specified model/evaluation artifacts audited; final qualitative review and interpretation are separate."})
    print({"state": "artifacts_verified", "generated_samples": sum(r["generated_count"] for r in rows)})


if __name__ == "__main__":
    main()

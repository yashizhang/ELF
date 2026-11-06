"""Audit complete qualification evidence and write the single routing decision."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np

from guidance_sweep.submit import query
from t5_adaptation.common import atomic_json, file_hash, read_json
from .fixtures import jsonl, write_jsonl
from .scorer import content_ids

HERE = Path(__file__).resolve().parent
VARIANTS = ("replacement10", "replacement30", "replacement60", "permutation")


def wilson(wins, n):
    z = 1.959963984540054
    p = wins / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0., center - half), min(1., center + half)]


def summary(values):
    return {"n": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "quantiles": {str(q): float(np.quantile(values, q)) for q in (0, .05, .25, .5, .75, .95, 1)}}


def paired_summary(gaps):
    wins, ties = sum(x > 0 for x in gaps), sum(x == 0 for x in gaps)
    return summary(gaps) | {"wins": wins, "ties": ties, "win_rate": (wins + .5 * ties) / len(gaps),
        "strict_win_rate": wins / len(gaps), "wilson_95_strict": wilson(wins, len(gaps)),
        "hinge_active_fraction": wins / len(gaps)}


def group_metrics(parents, teacher, reference):
    result, pairs = {}, []
    for domain in ("c4", "owt"):
        for band in (None, 64, 128, 256, 568):
            selected = [p for p in parents if p["domain"] == domain and (band is None or p["band"] == band)]
            key = f"{domain}/{band or 'all'}"
            row = {"parents": len(selected), "teacher": {}, "reference": {}, "ranking_agreement": {}}
            for label, scores in (("teacher", teacher), ("reference", reference)):
                row[label]["original_nll"] = summary([scores[p["id"] + "/original"]["nll"] for p in selected])
                for variant in VARIANTS:
                    gaps = [scores[p["id"] + "/" + variant]["nll"] - scores[p["id"] + "/original"]["nll"] for p in selected]
                    row[label][variant] = paired_summary(gaps)
                    row[label][variant]["nll"] = summary([scores[p["id"] + "/" + variant]["nll"] for p in selected])
                row[label]["severity_increasing_fraction"] = sum(
                    scores[p["id"] + "/replacement10"]["nll"] < scores[p["id"] + "/replacement30"]["nll"] < scores[p["id"] + "/replacement60"]["nll"]
                    for p in selected) / len(selected)
            for variant in VARIANTS:
                row["ranking_agreement"][variant] = sum(
                    np.sign(teacher[p["id"] + "/" + variant]["nll"] - teacher[p["id"] + "/original"]["nll"]) ==
                    np.sign(reference[p["id"] + "/" + variant]["nll"] - reference[p["id"] + "/original"]["nll"])
                    for p in selected) / len(selected)
            result[key] = row
    for p in parents:
        for variant in VARIANTS:
            original, changed = p["id"] + "/original", p["id"] + "/" + variant
            pairs.append({"parent": p["id"], "domain": p["domain"], "band": p["band"], "variant": variant,
                "teacher_gap": teacher[changed]["nll"] - teacher[original]["nll"],
                "canonical_teacher_gap": teacher[changed]["canonical_nll"] - teacher[original]["canonical_nll"],
                "reference_gap": reference[changed]["nll"] - reference[original]["nll"]})
    return result, pairs


def utility_gates(groups, thresholds, label="teacher"):
    gates = {}
    def gate(name, actual, minimum):
        gates[name] = {"actual": actual, "minimum": minimum, "passed": bool(actual >= minimum)}
    c4 = groups["c4/all"][label]
    for variant, key in (("replacement60", "replacement60"), ("permutation", "permutation")):
        gate(f"c4/{variant}/win_rate", c4[variant]["strict_win_rate"], thresholds[f"c4_{key}_win_rate"])
        gate(f"c4/{variant}/wilson_lower", c4[variant]["wilson_95_strict"][0], thresholds[f"c4_{key}_wilson_lower"])
    for domain in ("c4", "owt"):
        for band in (64, 128, 256, 568):
            row = groups[f"{domain}/{band}"][label]
            for variant in ("replacement60", "permutation"):
                gate(f"{domain}/{band}/{variant}", row[variant]["strict_win_rate"], thresholds[f"band_{variant}_win_rate"])
    medians = [c4[v]["median"] for v in VARIANTS[:3]]
    gates["c4/positive_nondecreasing_replacement_medians"] = {"actual": medians,
        "rule": "0 < median10 <= median30 <= median60", "passed": 0 < medians[0] <= medians[1] <= medians[2]}
    return gates


def scheduler_record(submission):
    job = query(["get", submission["job"]["id"], "--account", "snow.research.er"])[0]
    assert job["account"] == "snow.research.er" and job["resources"]["gpu"] == 8
    total = 0.
    for run in job["runs"]:
        if run["startedOn"]:
            start = datetime.fromisoformat(run["startedOn"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(run["endedOn"].replace("Z", "+00:00")) if run["endedOn"] else datetime.now(timezone.utc)
            total += (end - start).total_seconds() * 8 / 3600
    return {"job": job, "allocated_gpu_hours": total, "provisional": any(r["startedOn"] and not r["endedOn"] for r in job["runs"]),
            "accounting": "8 times actual run wall time over all attempts; queued time excluded; worker/stage times are nested, not added"}


def diagnostic_summary(fixtures, parents, teacher, reference, pairs):
    panels = {}
    for domain in ("stress", "elf"):
        for variant in sorted({r["variant"] for r in fixtures if r["domain"] == domain}):
            chosen = [r for r in fixtures if r["domain"] == domain and r["variant"] == variant]
            panels[f"{domain}/{variant}"] = {label: summary([scores[r["id"]]["nll"] for r in chosen if scores[r["id"]]["finite"]])
                for label, scores in (("teacher", teacher), ("reference", reference))}
    whitespace = [r for r in fixtures if r["domain"] == "stress" and r["variant"].startswith("whitespace_")]
    deltas = []
    for i in range(0, len(whitespace), 3):
        clean, leading, trailing = whitespace[i:i + 3]
        for changed in (leading, trailing):
            deltas.append({"original_id": clean["id"], "changed_id": changed["id"], "variant": changed["variant"],
                "teacher_ids_equal": clean["ids"] == changed["ids"],
                "teacher_gap": teacher[changed["id"]]["nll"] - teacher[clean["id"]]["nll"],
                "reference_gap": reference[changed["id"]]["nll"] - reference[clean["id"]]["nll"]})
    topics = {"health": ("health", "patient", "medical", "cancer"),
              "science_technology": ("research", "software", "computer", "science", "technology"),
              "finance_business": ("financial", "market", "bank", "business", "company"),
              "sports": ("football", "baseball", "soccer", "athlete", "basketball"),
              "public_affairs": ("government", "election", "president", "politic")}
    topic_groups = {}
    for p in parents:
        topic = next((name for name, words in topics.items() if any(w in p["text"].lower() for w in words)), "other")
        topic_groups.setdefault(topic, []).append(p)
    topic_stats = {name: {"parents": len(rows), "source_nll": summary([teacher[p["id"] + "/original"]["nll"] for p in rows]),
        "length_band_counts": dict(Counter(p["band"] for p in rows)),
        "replacement60_gaps": paired_summary([teacher[p["id"] + "/replacement60"]["nll"] - teacher[p["id"] + "/original"]["nll"] for p in rows])}
        for name, rows in topic_groups.items()}
    roundtrip = [r for r in fixtures if not r["roundtrip_equal"] and teacher[r["id"]]["finite"]]
    hardest = sorted([p for p in pairs if p["variant"] == "permutation"], key=lambda p: p["teacher_gap"])[:8]
    parent_map = {p["id"]: p for p in parents}
    return {"panels": panels, "whitespace_pairs": deltas,
        "topic_analysis": {"method": "Exploratory deterministic substring tags, first matching category; not labels or acceptance gates", "keywords": topics, "groups": topic_stats},
        "noncanonical_sequences": len(roundtrip),
        "direct_minus_canonical_nll": summary([teacher[r["id"]]["nll"] - teacher[r["id"]]["canonical_nll"] for r in roundtrip]) if roundtrip else None,
        "hardest_permutations": [{**p, "source_excerpt": parent_map[p["parent"]]["text"][:200]} for p in hardest],
        "invalid_sequences": [{"id": i, "text": next(r["text"] for r in fixtures if r["id"] == i), "reason": v.get("invalid_reason")}
                              for i, v in teacher.items() if not v["finite"]]}


def completion_audit(root, out, submission, manifest, parents, fixtures, workers, precision, probe):
    """Verify coverage and provenance before publishing the routing decision."""
    from .qualify import select_precision
    spec = read_json(HERE / "preregistration.json")
    counts = Counter((p["domain"], p["band"]) for p in parents)
    assert counts == Counter({(d, b): 64 if d == "c4" else 16
                             for d in ("c4", "owt") for b in (64, 128, 256, 568)})
    assert len({p["document_id"] for p in parents}) == len(parents)
    assert len({p["text_hash"] for p in parents}) == len(parents)
    assert not set(manifest["debug_ids"]) & {p["document_id"] for p in parents}
    assert len(manifest["debug_ids"]) == 8
    originals = {p["id"]: p for p in parents}
    for r in fixtures:
        assert len(r["ids"]) == r["length"]
        assert content_ids(r["ids"], 0, 1, 32100) == r["ids"]
        assert content_ids(r["canonical_ids"], 0, 1, 32100) == r["canonical_ids"]
        if r["domain"] in ("c4", "owt"):
            parent = originals[r["parent"]]
            assert len(r["ids"]) == parent["band"]
            if r["variant"] == "permutation":
                assert Counter(r["ids"]) == Counter(parent["ids"])
            elif r["variant"].startswith("replacement"):
                assert all(3 <= b < 32000 for a, b in zip(parent["ids"], r["ids"]) if a != b)
    assert sum(r["domain"] == "stress" for r in fixtures) == 43 <= 128
    assert Counter(r["variant"] for r in fixtures if r["domain"] == "elf") == Counter({x: 32 for x in ("A", "C", "D", "PA")})
    records = [{p: read_json(out / f"numerical-{p}-rank{rank}.json") for p in ("bf16", "fp32")} for rank in range(8)]
    assert select_precision(records, spec["numerical"]) == precision
    for p in ("bf16", "fp32"):
        numeric = [r for rank in records for r in rank[p]["rows"]]
        assert len(numeric) == len({r["id"] for r in numeric}) == 128
        assert Counter(r["length"] for r in numeric) == Counter({b: 32 for b in (64, 128, 256, 568)})
        assert all(r["finite"] and r["first_decoder_mask"] for r in numeric)
        assert all(r[p]["encoder_calls"] == [{"ids": [[1]], "mask": [[1]]}] for r in records)
        assert all(r[p]["teacher_parameters"] == 11135332352 and r[p]["teacher_hidden_dim"] == 4096
                   and not r[p]["teacher_tied_lm_head"] and r[p]["model_output_rows"] == 32128 for r in records)
    # The sole post-run scorer change rejects empty decoded text. Keep immutable
    # runtime code/contract and prove all published scoring inputs remain valid.
    runtime = Path(submission["release"]) / "teacher_qualification"
    for name, sha in workers[0]["code"].items():
        assert file_hash(runtime / name) == sha
    assert all(w["code"] == workers[0]["code"] and w["fixture_manifest_sha256"] == file_hash(root / "fixtures_manifest.json") for w in workers)
    def methods(path):
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PrefixFreeScorer")
        return {n.name: ast.dump(n, include_attributes=False) for n in cls.body if isinstance(n, ast.FunctionDef)}
    old, new = methods(runtime / "scorer.py"), methods(HERE / "scorer.py")
    unchanged = ["_forward", "reduce", "score_ids"]
    assert all(old[k] == new[k] for k in unchanged)
    assert probe["unchanged_valid_fixture_count"] == len(fixtures) == 1771
    assert probe["empty_distribution_rejected"] and probe["blank_token_ids"] == [3]
    assert all("invalid" in r for r in probe["empty_input_cases"][:-1])
    assert probe["length_diagnostics"][0]["independent_hf_labels_error"] <= 1e-4
    assert probe["plan"]["scorer_sha256"] == file_hash(HERE / "scorer.py")
    gradient_rows = [r for rank in range(8) for r in read_json(out / f"gradients-rank{rank}.json")["rows"]]
    assert len(gradient_rows) == 17
    assert all(content_ids(r["hard_ids"], 0, 1, 32100) == r["hard_ids"] for r in gradient_rows)
    checks = read_json(HERE / "checks.json")
    assert checks["status"] == "passed" and checks["tests"] == 23
    assert checks["scorer_sha256"] == file_hash(HERE / "scorer.py")
    assert manifest["preregistration_sha256"] == file_hash(HERE / "preregistration.json")
    assert manifest["scorer_contract_sha256"] == file_hash(HERE / "scorer_contract.json")
    start = min(r["startedOn"] for r in submission["job"]["runs"] if r.get("startedOn")) if any(r.get("startedOn") for r in submission["job"]["runs"]) else None
    return {"status": "complete", "fixture_hashes_verified": True,
        "frozen_at_utc": manifest["frozen_at_utc"], "initial_receipt_start": start,
        "unique_parent_documents": 320, "disjoint_debug_documents": 8,
        "parent_counts": {f"{d}/{b}": n for (d, b), n in counts.items()},
        "primary_sequences": 1600, "stress_sequences": 43, "historical_elf_sequences": 128,
        "numerical_examples_per_precision": 128, "cross_gpu_workers": 8,
        "precision_comparison_parents": 32, "precision_comparison_sequences": 96,
        "corruption_lengths_and_ids_valid": True, "permutations_preserve_token_counts": True,
        "all_direct_and_canonical_inputs_remain_valid": True, "unchanged_scoring_methods": unchanged,
        "runtime_commit": submission["commit"], "runtime_scorer_sha256": workers[0]["code"]["scorer.py"],
        "final_scorer_sha256": file_hash(HERE / "scorer.py"),
        "post_run_correction": "Reject wholly whitespace token streams in both interfaces; unchanged valid scoring computation, confirmed on all 1771 direct/canonical fixtures and real-teacher independent forward",
        "tests": checks["tests"], "synthetic_input_gradient_examples": 17,
        "production_training": "not launched; decoder contract unresolved; stop at routing decision"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--attempt")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    submission = read_json(root / "submission.json")
    attempt = args.attempt or submission["attempt"]
    out = root / "attempts" / attempt
    assert read_json(out / "completed.json")["status"] == "complete"
    manifest = read_json(root / "fixtures_manifest.json")
    assert read_json(HERE / "fixtures_manifest.json") == manifest
    for name, sha in manifest["files"].items():
        assert file_hash(root / name) == sha
    parents = jsonl(root / "parents.jsonl")
    fixtures = jsonl(root / "primary.jsonl") + jsonl(root / "diagnostics.jsonl")
    fixture_map = {r["id"]: r for r in fixtures}
    teacher, reference, gradients, workers = {}, {}, [], []
    for rank in range(8):
        worker = read_json(out / f"completed-rank{rank}.json")
        assert worker["status"] == "complete" and worker["rank"] == rank
        workers.append(worker)
        for name, destination in (("teacher", teacher), ("reference", reference)):
            for row in jsonl(out / f"{name}-scores-rank{rank}.jsonl"):
                assert row["id"] not in destination, "Duplicate scoring suggests an unaccounted rerun"
                destination[row["id"]] = row
        gradients.extend(read_json(out / f"gradients-rank{rank}.json")["rows"])
    assert set(teacher) == set(reference) == set(fixture_map)
    assert len(parents) == 320 and len(gradients) == 17
    assert sorted(r["length"] for r in gradients) == [16] * 8 + [64] * 8 + [568]
    primary_ids = {r["id"] for r in fixtures if r["domain"] in ("c4", "owt")}
    assert len(primary_ids) == 1600
    assert all(teacher[i]["finite"] and reference[i]["finite"] for i in primary_ids)
    precision = read_json(out / "precision.json")
    assert precision["status"] == "PASS" and {w["precision"] for w in workers} == {precision["precision"]}
    spec = read_json(HERE / "preregistration.json")
    tolerance = spec["numerical"][precision["precision"] + "_layout_max_error"]
    interface = all(r["hard_forward_error"] <= tolerance and r["finite_gradients"] and
        r["logit_gradient_norm"] > 0 and r["last_position_gradient_norm"] > 0 and r["input_embedding_gradient_norm"] > 0 and
        r["teacher_parameter_gradients_absent"] and r["teacher_parameter_versions_unchanged"] for r in gradients)
    hashes = read_json(out / "gradients-rank0.json")
    assert hashes["before_state_hash"] and hashes["before_state_hash"] == hashes["after_state_hash"]
    vocabulary = read_json(root / "vocabulary.json")
    groups, pairs = group_metrics(parents, teacher, reference)
    diagnostics = diagnostic_summary(fixtures, parents, teacher, reference, pairs)
    gates = utility_gates(groups, spec["utility"])
    reference_gates = utility_gates(groups, spec["utility"], "reference")
    utility = all(g["passed"] for g in gates.values())
    review = read_json(root / "qualitative_review.json")
    assert review["completed"] and review["fixture_manifest_sha256"] == file_hash(root / "fixtures_manifest.json")
    if review.get("reproducible_utility_failure"):
        utility = False
    scheduling = scheduler_record(submission)
    assert not scheduling["provisional"], "Finalize actual allocation cost only after the allocation ends"
    probe = read_json(root / "followup_probe.json")
    audit = completion_audit(root, out, submission, manifest, parents, fixtures, workers, precision, probe)
    starts = [r["startedOn"] for r in scheduling["job"]["runs"] if r["startedOn"]]
    assert datetime.fromisoformat(manifest["frozen_at_utc"]) < min(datetime.fromisoformat(s.replace("Z", "+00:00")) for s in starts)
    audit["fixtures_frozen_before_job_start"] = True
    atomic_json(HERE / "audit.json", audit)
    cpu_probes = [{"file": name, "seconds": read_json(root / name)["seconds"], "threads": 4,
                   "sha256": file_hash(root / name)} for name in ("empty_probe_initial.json", "empty_probe.json", "followup_probe.json")]
    atomic_json(HERE / "compute.json", scheduling | {"workers": workers,
        "summed_worker_gpu_hours": sum(w["gpu_hours"] for w in workers), "gradient_passes": gradients,
        "supplemental_cpu_probes": cpu_probes, "additional_gpu_allocations": 0})
    atomic_json(HERE / "metrics.json", {"groups": groups, "gates": gates, "reference_gates_diagnostic_only": reference_gates,
        "precision": precision, "diagnostics": diagnostics,
        "finite_failures": {label: sum(not r["finite"] for r in values.values()) for label, values in (("teacher", teacher), ("reference", reference))}})
    write_jsonl(root / "paired_gaps.jsonl", pairs)
    write_jsonl(root / "scores.jsonl", [{**r, "teacher": teacher[r["id"]], "reference": reference[r["id"]]} for r in fixtures])
    atomic_json(HERE / "vocabulary.json", vocabulary)
    status = "BLOCKED" if not interface or not vocabulary["compatible"] else "PASS" if utility else "FAIL"
    reasons = [key for key, value in gates.items() if not value["passed"]]
    if review.get("reproducible_utility_failure"):
        reasons.append(review["reproducible_utility_failure"])
    if not interface:
        reasons.append("Input-gradient interface not ready")
    if not vocabulary["compatible"]:
        reasons.append("Student/teacher token coordinates incompatible")
    inputs = read_json(root / "inputs.json")
    evidence = {str(p.relative_to(root)): {"sha256": file_hash(p), "bytes": p.stat().st_size}
        for p in [*sorted(out.glob("*.json")), *sorted(out.glob("*.jsonl")), root / "scores.jsonl",
                  root / "paired_gaps.jsonl", root / "followup_probe.json", root / "followup_probe_plan.json",
                  root / "empty_probe.json", root / "empty_probe_initial.json", root / "qualitative_review.json"]}
    atomic_json(HERE / "evidence.json", {"artifact_root": str(root), "files": evidence})
    decision = {"version": 1, "status": status, "scoring_qualified": utility,
        "vocabulary_compatible": vocabulary["compatible"], "gumbel_interface_ready": interface,
        "next_goal": "GOAL1_True.md" if status == "PASS" else "GOAL1_False.md" if status == "FAIL" else None,
        "production_training_authorized": False, "student_decoder_contract": "unresolved; required before follow-on training",
        "scoring_precision": precision["precision"], "numeric_gates": {"utility": gates, "numerical": precision, "numerical_thresholds": spec["numerical"]},
        "numeric_utility_gates_passed": all(g["passed"] for g in gates.values()),
        "qualitative_utility_failure": review.get("reproducible_utility_failure"),
        "input_gradient_gates": {"fixtures": 17, "max_hard_forward_error": max(r["hard_forward_error"] for r in gradients),
            "tolerance": tolerance, "minimum_logit_gradient_norm": min(r["logit_gradient_norm"] for r in gradients),
            "minimum_last_position_gradient_norm": min(r["last_position_gradient_norm"] for r in gradients),
            "minimum_input_embedding_gradient_norm": min(r["input_embedding_gradient_norm"] for r in gradients),
            "teacher_weight_hash_before": hashes["before_state_hash"], "teacher_weight_hash_after": hashes["after_state_hash"]},
        "reasons": reasons or ["All preregistered numerical and utility gates passed; token coordinates and input-gradient interface verified"],
        "teacher": inputs["teacher"]["source"], "model_sha256": inputs["teacher"]["files"]["pytorch_model.bin"],
        "sources": {key: inputs[key] for key in ("student", "reference", "transformers", "base_commit")},
        "code_commit": submission["commit"], "runtime_code_hashes": workers[0]["code"],
        "scorer_contract_sha256": file_hash(HERE / "scorer_contract.json"), "goal_sha256": file_hash(HERE.parent / "GOAL.md"),
        "final_scorer_contract_sha256": file_hash(HERE / "scorer_contract_v2.json"),
        "final_code_hashes": {p.name: file_hash(p) for p in HERE.glob("*.py")},
        "completion_audit_sha256": file_hash(HERE / "audit.json"),
        "evidence_manifest_sha256": file_hash(HERE / "evidence.json"),
        "fixture_manifest_sha256": file_hash(root / "fixtures_manifest.json"), "preregistration_sha256": file_hash(HERE / "preregistration.json"),
        "artifact_root": str(root), "attempt": attempt, "job_id": submission["job"]["id"],
        "qualitative_review_sha256": file_hash(root / "qualitative_review.json"),
        "tested_convention": "Prefix-free mean content-token NLL with EOS-only constant encoder, teacher decoder start, full vocabulary normalization; direct chosen T5 token sequence likelihood",
        "limitations": ["Empirical relative-NLL suitability, not absolute probability calibration", "No guarantee of semantic fidelity or resistance to all reward exploits", "Input-gradient interface is a biased straight-through surrogate, not student training"],
        "decided_at_utc": datetime.now(timezone.utc).isoformat()}
    lines = ["# 11B teacher qualification", "", f"Decision: **{status}**. Scoring precision: **{precision['precision']}**. Route: `{decision['next_goal']}`; follow-on execution remains separately authorized.", "",
        "Decision reason: " + "; ".join(decision["reasons"]) + ".", "",
        "The qualified convention, if PASS, is mean full-vocabulary content-token NLL under a constant EOS-only encoder context. The teacher never receives the source as a prefix. Targets are right shifted with the configured decoder-start token, which remains attended. EOS, padding and artificial BOS are excluded from the score. Primary corrupted streams retain their actual T5 IDs; canonical retokenization scores are separate diagnostics.", "",
        "Thresholds were preregistered engineering choices, not published calibration guarantees. GPT-2 Medium is a reference scorer, not ground truth. No model, decoder, prompt, temperature or NLL offset was fitted.", "",
        "| Domain / length | Parents | 60% replacement wins | Permutation wins | Median gaps 10 / 30 / 60% |",
        "|---|---:|---:|---:|---|" ]
    for key, group in groups.items():
        t = group["teacher"]
        lines.append(f"| {key} | {group['parents']} | {t['replacement60']['strict_win_rate']:.3f} | {t['permutation']['strict_win_rate']:.3f} | " + " / ".join(f"{t[v]['median']:.3f}" for v in VARIANTS[:3]) + " |")
    c4 = groups["c4/all"]["teacher"]
    lines += ["", f"C4 Wilson 95% intervals: replacement60 {c4['replacement60']['wilson_95_strict']}; permutation {c4['permutation']['wilson_95_strict']}. Descriptive ties receive half credit; conservative gates and Wilson intervals count them as non-wins.", "",
        f"BF16 versus original-weight FP32: median absolute error {precision['comparison']['median_abs_error']:.6f}, maximum {precision['comparison']['max_abs_error']:.6f} nats/token; eligible-gap sign agreement {precision['comparison']['sign_agreement']:.3%}. Both precisions were audited on 128 source texts for manual reduction, repeat/batch layout, first token, causal isolation, one-hot embeddings, and cross-GPU consistency. Precision comparison used 32 parents with original, 10% corruption, and fixed single-token-change variants.", "",
        f"FP32 was selected because BF16 padding/layout changes reached {precision['metrics']['bf16']['padding_error']:.6f}, exceeding the 0.02 criterion. FP32's largest batch/reorder change was {precision['metrics']['fp32']['batch_error']:.8f}, below 1e-4. The separate BF16-versus-FP32 comparison passed; it does not override the failed BF16 layout check.", "",
        f"All 17 synthetic input-gradient cases (eight length 16, eight length 64, one length 568) were retained. Maximum hard-forward NLL difference: {decision['input_gradient_gates']['max_hard_forward_error']:.6g}. Teacher weights were frozen and unchanged. Both prefix embeddings and target weighting participate in the surrogate, including the last token's target-only gradient. These are interface tests, not optimized student models.", "",
        f"Vocabulary mapping and special IDs match: {vocabulary['compatible']}. SentencePiece assets match; saved fast-tokenizer normalizers match: {vocabulary['normalizer_match']}. The student has 512-dimensional states and the teacher 4096; the teacher's own embeddings and untied LM head are used. Model matrices contain 32128 rows, versus 32100 tokenizer IDs. Extra matrix rows remain in the NLL denominator but are excluded from the student vocabulary.", "",
        f"Actual allocation cost: {scheduling['allocated_gpu_hours']:.4f} H100 GPU-hours, one eight-H100 job in `snow.research.er`. Per-worker and scorer/gradient timing and memory measurements are in [compute.json](compute.json).", "",
        "[metrics.json](metrics.json) retains all groups, quantiles, paired win rates, Wilson intervals, severity monotonicity, reference-ranking agreement and numerical gates. Per-example text/IDs, scores, canonical-text diagnostics and paired gaps remain under the pinned artifact root. Retained ELF files supply text rather than original generated token IDs; their provenance is disclosed. The stress and historical-output panels are diagnostic, not threshold-fitting data.", "",
        "This does not establish absolute calibration, semantic correctness, diversity or resistance to every reward exploit. The auxiliary student decoder remains unresolved; no new head, warm-up or reconstruction objective has been introduced, and no follow-on training was launched."]
    lines += ["", "Diagnostic review: " + review["summary"], "",
        f"Noncanonical token sequences: {diagnostics['noncanonical_sequences']}. Their direct-ID and canonical-text score differences are retained rather than corrected. Whitespace comparisons and exploratory topic groups are in metrics.json. These descriptive groups do not change acceptance thresholds.", "",
        "| Diagnostic panel | Examples | Teacher median NLL (own tokens) | GPT-2 median NLL (own tokens) |",
        "|---|---:|---:|---:|"]
    for name, values in diagnostics["panels"].items():
        lines.append(f"| {name} | {values['teacher']['n']} | {values['teacher']['median']:.3f} | {values['reference']['median']:.3f} |")
    lines += ["", "The two NLL columns use different tokenizations and are not numerically comparable across teachers.", "",
        "Post-evaluation fixed-prefix counterexamples (same teacher and scoring convention):", "",
        "| Source | Clean 256-token prefix NLL | Clean 568-token NLL | Shuffled 128-token prefix NLL | Hinge against 568-token source |",
        "|---|---:|---:|---:|---:|"]
    for r in review["counterexamples"]:
        lines.append(f"| {r['id']} | {r['prefix256_nll']:.3f} | {r['full_nll']:.3f} | {r['permuted_prefix128_nll']:.3f} | {r['hinge']:.1f} |")
    lines += ["", "These diagnostic counterexamples were selected by the disclosed follow-up rule after the main evaluation; they are not newly preregistered numeric gates. The original goal's qualitative failure clause applies. Full-vocabulary normalization still includes EOS even though EOS is not a scored target. Removing EOS from the denominator or shortening all scores would change the requested convention and was not done.", "",
        "The supplemental CPU diagnosis and [qualitative_review.json](qualitative_review.json) retain the full reproducible length counterexamples, independent Hugging Face labels-forward check, and empty-input validation. All original GPU scores and the frozen v1 contract are preserved. [scorer_contract_v2.json](scorer_contract_v2.json) adds rejection of whitespace-only content after the GPU evaluation; it changes no valid-input scoring arithmetic. All 1771 direct-ID and canonical fixture inputs remain valid, and the scoring methods are unchanged. The completed focused suite has 23 passing tests. [audit.json](audit.json) records requirement coverage and code provenance. CPU diagnosis used the existing host and no additional GPU allocation."]
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n")
    atomic_json(HERE / "decision.json", decision)
    print({"status": status, "next_goal": decision["next_goal"], "gpu_hours": scheduling["allocated_gpu_hours"]}, flush=True)


if __name__ == "__main__":
    main()

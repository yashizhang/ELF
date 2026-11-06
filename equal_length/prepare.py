"""Pin the approved study and reuse unchanged completed qualification evidence."""
import argparse
from pathlib import Path
import shutil

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
import yaml

from t5_adaptation.common import ROOT, atomic_json, file_hash, object_hash, read_json, state_hash

HERE = ROOT / "equal_length"
QUAL = Path("/home/toolkit/ELF-teacher-qualification/teacher_qualification")
QUAL_ROOT = Path("/home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106")
ARMS = [f"T5-11B-{x}" for x in "ABC"]


def runtime_hashes():
    paths = [*[HERE / name for name in ("objective.py", "train.py", "diagnostics.py", "export.py")], *sorted((HERE / "configs").glob("*.yml")),
        ROOT / "teacher_qualification/scorer.py", ROOT / "src/t5_adaptation/corruption.py",
        ROOT / "src/t5_adaptation/checkpoint.py", ROOT / "src/t5_adaptation/train.py",
        HERE / "student_decoder_contract.json", HERE / "teacher_contract.json", HERE / "study.json"]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def prepare(root, shared):
    root.mkdir(parents=True, exist_ok=True)
    assert file_hash(ROOT / "GOAL.md") == file_hash("/home/toolkit/ELF/GOAL.md")
    decision = read_json(QUAL / "decision.json")
    assert decision["status"] == "FAIL" and decision["numeric_utility_gates_passed"]
    assert decision["vocabulary_compatible"] and decision["gumbel_interface_ready"]
    assert decision["scoring_precision"] == "fp32"
    assert file_hash(ROOT / "teacher_qualification/scorer.py") == decision["final_code_hashes"]["scorer.py"]
    assert file_hash(QUAL / "scorer_contract_v2.json") == decision["final_scorer_contract_sha256"]
    for name in ("decision.json", "audit.json", "checks.json", "metrics.json", "vocabulary.json", "scorer_contract_v2.json", "inputs.json"):
        assert file_hash(ROOT / "teacher_qualification" / name) == file_hash(QUAL / name)
    inputs = read_json(QUAL / "inputs.json")
    teacher = QUAL_ROOT / "teacher"
    tm = read_json(teacher / "manifest.json")
    assert tm["source"]["revision"] == "6c6b847840f37e14a9453aa62df422d7bb3601e5"
    # Revalidate the checkpoint hash, not just the name of a retained directory.
    assert file_hash(teacher / "pytorch_model.bin") == inputs["teacher"]["files"]["pytorch_model.bin"]
    original = read_json(shared / "t5/manifest.json")
    assert original["source"]["revision"] == "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
    for name, digest in original["files"].items():
        assert file_hash(shared / "t5" / name) == digest
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    teacher_tok = AutoTokenizer.from_pretrained(teacher)
    assert tokenizer.get_vocab() == teacher_tok.get_vocab()
    assert tokenizer.all_special_ids == teacher_tok.all_special_ids
    model = T5ForConditionalGeneration.from_pretrained(shared / "t5")
    assert (model.config.d_model, model.config.num_layers, model.config.dropout_rate) == (512, 6, .1)
    assert model.shared.weight is model.lm_head.weight is model.decoder.embed_tokens.weight
    student_hash = state_hash(model.state_dict())
    del model
    allowed = [i for i in range(len(tokenizer)) if i not in tokenizer.all_special_ids]
    decoder = {"version": 1, "owner_approval": "Yes—use the original T5-small autoregressive decoder",
        "approval_context": "2026-11-06 owner-approved updated GOAL; perturbed full-source encoder states, own prefixes, exact-L generation",
        "goal_sha256": file_hash(ROOT / "GOAL.md"), "source": original["source"],
        "source_manifest_sha256": file_hash(shared / "t5/manifest.json"), "source_content_hash": original["content_hash"],
        "initial_full_state_hash": student_hash, "config_sha256": file_hash(shared / "t5/config.json"),
        "architecture": "Original T5-small: 6-layer autoregressive decoder, d_model=512, 8 heads, tied existing input/output embeddings",
        "shared_native_auxiliary_decoder": True, "new_head_or_reconstruction_loss": False,
        "factorization": "autoregressive, own sampled A / straight-through B / greedy C prefixes; attached differentiable caches in A/B",
        "tokenizer_ids": len(tokenizer), "model_rows": 32128,
        "vocabulary_hash": object_hash(tokenizer.get_vocab()), "allowed_ids_hash": object_hash(allowed),
        "allowed_count": len(allowed), "forbidden_ids": sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), 32128))),
        "termination": "Exactly L ordinary content decisions, then deterministic structural EOS; no sampled EOS, source words, span templates or early stop",
        "source_content": "Remove PAD and every packed-document EOS separator for scoring/L only; retain complete clean encoder input and masks, including separators and collator's appended EOS. UNK remains source content if present.",
        "empty_policy": "Reject empty/whitespace-only output as an error; never resample or assign zero cost"}
    teacher_contract = {"version": 1, "teacher": tm["source"], "precision": "original-weight FP32",
        "model_sha256": inputs["teacher"]["files"]["pytorch_model.bin"],
        "qualified_scorer_sha256": file_hash(QUAL / "scorer.py"),
        "qualified_contract_sha256": file_hash(QUAL / "scorer_contract_v2.json"),
        "qualified_contract": read_json(QUAL / "scorer_contract_v2.json"),
        "paired_length": "Equal strictly positive scored T5 content-token counts; no structural/padded positions; assert before scoring",
        "anchor": "Detached FP32 source NLL, cache key=(scorer contract hash, exact content IDs), bounded rank-local cache; deterministic recomputation on resume",
        "hinge": "max(0, candidate_nll - stopgrad(source_nll))", "coefficient": .05,
        "student_mask_does_not_restrict_teacher_normalization": True}
    evidence = {name: file_hash(QUAL / name) for name in ("decision.json", "audit.json", "metrics.json", "checks.json", "vocabulary.json", "scorer_contract_v2.json", "evidence.json")}
    cfg = yaml.safe_load((HERE / "configs/common.yml").read_text())
    norm = read_json(shared / "c4_normalization.json")
    assert norm["identity"]["encoder_hash"] == original["content_hash"]
    c4 = read_json(shared / "c4/train/manifest.json")
    assert c4["status"] == "complete" and (shared / "c4/train/tokens.u16").stat().st_size == 2 * c4["tokens"]
    assert norm["identity"]["data_identity"] == c4["identity"]
    owt = read_json(shared / "owt_manifest.json")
    assert owt["examples"] == 9737184 and (owt["examples"] + 511) // 512 * 5 == 95090
    study = {"version": 1, "account": "snow.research.er", "arms": ARMS,
        "base_commit": "a0cdbd4", "goal_sha256": file_hash(ROOT / "GOAL.md"), "shared": str(shared), "artifact_root": str(root),
        "qualification_evidence": evidence, "qualification_artifact_root": str(QUAL_ROOT),
        "historical_decision_unchanged": "FAIL under previous full-text contract; this study qualifies exact-L separately",
        "common_config": cfg, "updates": 38147, "nominal_positions": 10000007168,
        "decoder_contract_sha256": object_hash(decoder), "teacher_contract_sha256": object_hash(teacher_contract),
        "normalization_sha256": file_hash(shared / "c4_normalization.json"),
        "data_manifests": {rel: file_hash(shared / rel) for rel in ("c4/train/manifest.json", "c4/validation/manifest.json", "owt_manifest.json")},
        "rng": "blake2b-64 of seed:rank:update:stream, modulo 2**63-1; separate parent, gaussian, categorical_gumbel, auxiliary_encoder_dropout, decoder_dropout streams; dropout uses fork_rng and restores native stream. C replays the same decoder stream for +/-; checkpoint stores native per-rank RNG and update counter.",
        "estimators": {"A": "sg(cost)*sum(log masked q); categorical by Gumbel-max, no baseline", "B": "hard Gumbel tau=1; ST through student prefixes, frozen teacher prefixes and targets", "C": "4.75*(cost_plus-cost_minus)*epsilon injected through normalized clean h; coupled dropout, no explicit decoder gradient"},
        "evaluation_plan_sha256": file_hash(HERE / "guidance-plan.json")}
    for name, value in (("student_decoder_contract.json", decoder), ("teacher_contract.json", teacher_contract), ("study.json", study)):
        if (HERE / name).exists():
            assert read_json(HERE / name) == value, f"Frozen specification changed: {name}"
        atomic_json(HERE / name, value)
        atomic_json(root / name, value)
    if not (root / "teacher").exists():
        (root / "teacher").symlink_to(teacher, target_is_directory=True)
    atomic_json(root / "shared-audit.json", {"status": "passed", "qualification_evidence": evidence,
        "decoder_contract_sha256": file_hash(HERE / "student_decoder_contract.json"),
        "teacher_contract_sha256": file_hash(HERE / "teacher_contract.json"), "study_sha256": file_hash(HERE / "study.json"),
        "teacher_model_sha256_verified": teacher_contract["model_sha256"], "student_initial_state_hash": student_hash})
    print({"status": "passed", "arms": ARMS, "teacher_precision": "fp32", "decoder": decoder["source"], "scored_lengths": "source-dependent exact-L"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    args = parser.parse_args()
    prepare(Path(args.root).resolve(), Path(args.shared).resolve())

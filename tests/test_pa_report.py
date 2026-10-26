"""Artifact integrity and immutable-release recovery checks."""
import copy
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from pa_fluency.audit import diagnostic
from pa_fluency.report import paired
import pa_fluency.report as reporting
from pa_fluency.submit import verify_training_release
from t5_adaptation.common import ROOT, atomic_json, read_json


@pytest.fixture(scope="module")
def initialized():
    path = ROOT / "artifacts/pa_fluency/PA-R/adaptation/diagnostics-000000.json"
    reference = read_json(path)
    validation = read_json(ROOT / "artifacts/shared/c4/validation/manifest.json")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "artifacts/shared/t5")
    return path, reference, validation, tokenizer


def test_saved_real_diagnostic_and_tampered_completion(initialized, tmp_path):
    path, reference, validation, tokenizer = initialized
    result = diagnostic(path, reference, validation, "PA-R", tokenizer)
    assert result["status"] == "passed" and len(result["summaries"]) == 4
    tampered = copy.deepcopy(reference)
    first = tampered["examples"][0]
    visible = next(i for i in range(len(first["source_ids"])) if i not in first["target_to_source"])
    first["completion_ids"][visible] = 999
    fake = tmp_path / "tampered.json"
    atomic_json(fake, tampered)
    with pytest.raises(AssertionError):
        diagnostic(fake, reference, validation, "PA-R", tokenizer)


def test_current_reporting_changes_do_not_change_resume_release():
    root = ROOT / "artifacts/pa_fluency"
    smoke = read_json(root / "smoke/report.json")
    production = next(j for j in read_json(root / "submission.json")["jobs"] if j["phase"] == "production")
    verify_training_release(Path(production["release"]), smoke)
    # The optional native-length evaluation path is newer than the production
    # pilot. It must not silently become the code used to resume that run.
    with pytest.raises(AssertionError, match="Retest changed runtime"):
        verify_training_release(ROOT, smoke)


def test_paired_summary_keeps_entropy_and_repetition_and_excludes_history():
    rows = []
    metrics = ("gen_ppl", "entropy", "repeated_4gram_fraction", "adjacent_repetition_fraction",
               "duplicate_text_rate", "empty_fraction", "gpt2_length_before", "gpt2_length_after")
    for arm in ("PA-R", "PA-SG", "PA-E2E", "C", "A_measured_local"):
        for seed in (20, 21, 22):
            rows.append({"arm": arm, "sampler": "primary", "sc_cfg": 3., "seed": seed,
                         "stage": "confirmation", **{k: (1 if arm == "PA-R" else 2) + seed for k in metrics}})
    result = paired(rows)
    assert len(result) == 2 and {r["left_arm"] for r in result} == {"PA-SG", "PA-E2E"}
    assert all(r["right_arm"] == "PA-R" for r in result)
    for r in result:
        for k in metrics:
            assert r[k]["mean"] == 1 and r[k]["sample_sd"] == r[k]["se"] == 0


def test_readout_rejects_a_different_encoder_identity(monkeypatch):
    root, shared = ROOT / "artifacts/pa_fluency", ROOT / "artifacts/shared"
    final_readout = root / "PA-R/readout.json"
    if not final_readout.exists():
        pytest.skip("Requires the first completed adaptation/readout workflow")
    audits = {arm: {step: read_json(path) for step in (3815, 11445, 38147)
        if (path := root / "report" / f"{arm}-adaptation-{step:06d}.json").exists()}
        for arm in ("PA-R", "PA-SG", "PA-E2E")}
    rows = reporting.readout_rows(root, shared, audits, complete=True)
    assert len([r for r in rows if r["arm"] == "PA-R"]) == 8
    def wrong_encoder(path):
        record = read_json(path)
        if path == final_readout:
            record["identity"]["encoder_hash"] = read_json(shared / "t5/manifest.json")["content_hash"]
        return record
    monkeypatch.setattr(reporting, "read_json", wrong_encoder)
    with pytest.raises(AssertionError):
        reporting.readout_rows(root, shared, audits)

"""Version the revised exact-L qualification without changing historical FAIL."""
import argparse
from pathlib import Path

from t5_adaptation.common import ROOT, atomic_json, file_hash, object_hash, read_json
from .prepare import QUAL, runtime_hashes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    smoke = read_json(root / "smoke/report.json")
    tests = read_json(ROOT / "equal_length/checks.json")
    prior = read_json(QUAL / "decision.json")
    study = read_json(ROOT / "equal_length/study.json")
    assert smoke["status"] == "passed" and tests["status"] == "passed"
    assert tests["objective_sha256"] == file_hash(ROOT / "equal_length/objective.py")
    assert tests["test_sha256"] == file_hash(ROOT / "tests/test_equal_length.py")
    assert tests["junit_sha256"] == file_hash(tests["junit_path"])
    assert smoke["implementation"] == runtime_hashes()
    assert object_hash(read_json(ROOT / "equal_length/student_decoder_contract.json")) == study["decoder_contract_sha256"]
    assert object_hash(read_json(ROOT / "equal_length/teacher_contract.json")) == study["teacher_contract_sha256"]
    assert smoke["nccl_algo"] == "Ring" and smoke["deterministic_algorithms"]
    assert sorted(w["rank"] for w in smoke["workers"]) == list(range(8))
    assert all(set(w["arms"]) == set(study["arms"]) for w in smoke["workers"])
    assert prior["status"] == "FAIL" and prior["numeric_utility_gates_passed"]
    assert prior["scoring_precision"] == "fp32" and prior["gumbel_interface_ready"] and prior["vocabulary_compatible"]
    assert smoke["teacher_hash_before"] == smoke["teacher_hash_after"]
    assert smoke["matched_a_b_forward"] and smoke["exact_resume_all_three_arms"]
    for name, sha in study["qualification_evidence"].items():
        assert file_hash(QUAL / name) == sha
    initial_signal = {}
    for arm in study["arms"]:
        observations = [row for worker in smoke["workers"] for row in worker["arms"][arm]["updates"] if row["auxiliary"]]
        initial_signal[arm] = {"parent_decisions": len(observations), "positive_cost_parents": sum(r["cost"] > 0 for r in observations),
            "mean_cost": sum(r["cost"] for r in observations) / len(observations),
            "meaning": "Startup smoke only; inactive hinges correctly supply zero auxiliary gradient, not evidence of downstream quality"}
    mild = [row for worker in smoke["workers"] for row in worker["mild_diagnostics"]]
    decision = {"version": 1, "status": "PASS", "scope": "Owner-approved equal scored T5 content lengths, exact-L original T5-small autoregressive decoder, common frozen FP32 11B teacher",
        "teacher": prior["teacher"], "teacher_precision": "fp32", "historical_decision": "FAIL preserved unchanged under its previous cross-length contract",
        "reused_evidence": study["qualification_evidence"], "reused_utility_gates": prior["numeric_gates"]["utility"],
        "reused_numerical": prior["numeric_gates"]["numerical"], "reused_gumbel_interface": prior["input_gradient_gates"],
        "implementation": runtime_hashes(), "smoke_sha256": file_hash(root / "smoke/report.json"),
        "focused_tests_sha256": file_hash(ROOT / "equal_length/checks.json"),
        "decoder_contract_sha256": file_hash(ROOT / "equal_length/student_decoder_contract.json"),
        "teacher_contract_sha256": file_hash(ROOT / "equal_length/teacher_contract.json"),
        "protocol_sha256": file_hash(ROOT / "equal_length/PROTOCOL.md"),
        "goal_sha256": file_hash(ROOT / "GOAL.md"), "next_stage": "All three prescribed adaptation/ELF/evaluation pipelines",
        "initial_signal": initial_signal,
        "mild_same_length_diagnostics": {str(f): {"cases": sum(r["fraction"] == f for r in mild),
            "higher_candidate_nll": sum(r["fraction"] == f and r["gap"] > 0 for r in mild)} for f in (.01, .05)},
        "limitations": ["EOS preference after approximately 256 positions remains context-dependent", "Equal lengths exclude shortening, without proving calibration or exploit resistance", "One training seed per estimator; C optimizes a different smoothed greedy-output encoder route"]}
    atomic_json(root / "equal_length_qualification.json", decision)
    atomic_json(ROOT / "equal_length/qualification.json", decision)
    print({"status": "PASS", "scope": "exact-L", "old_decision": "preserved FAIL"}, flush=True)


if __name__ == "__main__":
    main()

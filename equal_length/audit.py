"""Read-only integrity checks for this study's retained checkpoints and outputs."""
import math
from pathlib import Path

import torch

from scripts.audit_elf_epoch import finite_tensors
from t5_adaptation.common import ROOT, file_hash, load_config, read_json, state_hash
from t5_adaptation.corruption import SpanCollator
from .objective import ARMS, assert_pair, source_content

MILESTONES = (3815, 11445, 38147)


def adaptation(path, shared, study, smoke, *, allow_recovery_checkpoint=False, study_name="equal_length", arms=ARMS):
    sidecar = read_json(path.with_suffix(".json"))
    assert file_hash(path) == sidecar["sha256"]
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    identity, counters = payload["identity"], payload["counters"]
    assert identity == sidecar["identity"] and counters == sidecar["counters"]
    arm, step = identity["arm"], counters["updates"]
    assert arm in arms and not identity["smoke"]
    assert 0 < step <= 38147 and (step in MILESTONES or allow_recovery_checkpoint)
    assert identity["config"] == load_config(ROOT / f"{study_name}/configs/{arm.lower()}.yml")
    assert identity["implementation"] == smoke["implementation"]
    assert all(identity["initial_full_t5_hash"] == w["arms"][arm]["initial_full_t5_hash"] for w in smoke["workers"])
    for field, name in (("study_sha256", "study.json"), ("decoder_contract_sha256", "student_decoder_contract.json"),
                        ("teacher_contract_sha256", "teacher_contract.json")):
        directory = study_name if field == "study_sha256" else "equal_length"
        assert identity[field] == file_hash(ROOT / directory / name)
    if study_name == "method_b_losses":
        from method_b_losses.anchors import AnchorCache
        from method_b_losses.losses import ARMS as losses
        assert identity["loss_id"] == arm
        cache = AnchorCache(identity["config"]["anchor_root"], ratio=arm in losses[3:])
        assert identity["anchor_hashes"] == cache.identity
    assert identity["data_hash"] == read_json(shared / "c4/train/manifest.json")["content_hash"]
    norm = read_json(shared / "c4_normalization.json")
    expected_normalization = study["normalization"]["sha256"] if study_name == "method_b_losses" else study["normalization_sha256"]
    assert file_hash(shared / "c4_normalization.json") == expected_normalization
    assert identity["normalization_hash"] == norm["content_hash"]
    model = payload["model"]
    assert model["mu0"].item() == torch.tensor(norm["mean"], dtype=torch.float32).item()
    assert model["s0"].item() == torch.tensor(norm["std"], dtype=torch.float32).item()
    assert all(k in ("mu0", "s0") or k.startswith("model.") for k in model)
    assert all(v.dtype == torch.float32 for v in model.values())
    assert payload["final"] == sidecar["final"] == (step == 38147)
    assert counters["source_examples"] == step * 512
    assert counters["source_tokens"] == step * 512 * 568
    assert counters["nominal_positions"] == step * 512 * 512
    assert counters["auxiliary_encoder_sequences"] == (step // 8) * 8
    assert counters["policy_sequences"] == (step // 8) * 8 * (2 if arm.endswith("C") else 1)
    assert counters["gradient_diagnostic_updates"] == step // 1000
    assert 0 < counters["policy_decoder_steps"] <= counters["policy_sequences"] * 568
    assert counters["teacher_evaluations"] >= counters["policy_sequences"]
    assert counters["teacher_tokens"] >= counters["policy_decoder_steps"]
    assert payload["world_size"] == len(payload["rank_rngs"]) == 8
    assert all({"python", "numpy", "torch", "cuda"} <= r.keys() and r["cuda"] for r in payload["rank_rngs"])
    assert payload["scheduler"]["last_epoch"] == step
    states = payload["optimizer"]["state"]
    ids = [p for group in payload["optimizer"]["param_groups"] for p in group["params"]]
    assert set(states) == set(ids) and len(ids) == len(set(ids))
    assert all(int(s["step"].item()) == step for s in states.values())
    finite = finite_tensors({k: payload[k] for k in ("model", "optimizer", "scheduler")})
    for name in ("model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight", "model.lm_head.weight"):
        assert torch.equal(model["model.shared.weight"], model[name])
    encoder = {k.removeprefix("model."): v for k, v in model.items()
               if k.startswith("model.encoder.") or k == "model.shared.weight"}
    assert state_hash(encoder) != norm["model_state_hash"]
    return {"status": "passed", "checkpoint": str(path), "sha256": sidecar["sha256"], "arm": arm, "step": step,
        "final": payload["final"], "counters": counters, "model_state_hash": state_hash(model),
        "encoder_state_hash": state_hash(encoder), "initial_full_t5_hash": identity["initial_full_t5_hash"],
        "finite_tensor_count": finite, "optimizer_states": len(states), "rank_rngs": 8, "tied_weights_equal": True}


def diagnostic(path, arm, packed, tokenizer, allowed, *, study_name="equal_length"):
    record = read_json(path)
    assert record["state"] == "completed" and record["arm"] == arm
    assert record["update"] in (0, *MILESTONES)
    rows = record["rows"]
    assert [r["id"] for r in rows] == list(range(16))
    for row in rows:
        source = torch.as_tensor(packed[row["id"]]["input_ids"].astype("int64"))
        assert row["source_ids"] == source_content(source, torch.ones_like(source))
        assert row["length"] == len(row["source_ids"]) > 0
        assert row["update"] == record["update"] and row["student_mode"] == "normal evaluation"
        assert len(row["candidate_ids"]) == (2 if arm.endswith("C") else 1)
        for ids, text in zip(row["candidate_ids"], row["candidate_texts"]):
            assert_pair(row["source_ids"], ids, allowed)
            assert text == tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            assert text.strip()
        assert all(math.isfinite(row[k]) for k in ("cost", "native_ce", "source_nll", "candidate_nll"))
        assert row["cost"] >= 0
        c, a = row["candidate_nll"], row["source_nll"]
        if study_name == "method_b_losses":
            from method_b_losses.losses import ARMS as losses
            corpus, batch = row["corpus_mean"], row["optimizer_batch_mean"]
            assert row["batch_anchor_scope"] == "fixed held-out 512-source diagnostic minibatch"
            expected = {losses[0]: c, losses[1]: max(0, c-a), losses[2]: max(0, c-corpus),
                losses[3]: c/(batch+1e-8), losses[4]: max(0, (c-batch)/(batch+1e-8))}[arm]
            assert math.isclose(row["cost"], expected, abs_tol=2e-6)
            assert math.isclose(row["weighted_auxiliary"], .4 * row["cost"], abs_tol=2e-6)
            for key, threshold in (("above_source", a), ("above_corpus", corpus), ("above_batch", batch)):
                assert row[key] == float(c > threshold)
            if arm in (losses[0], losses[3]):
                assert "active_hinge" not in row
            else:
                assert row["active_hinge"] == float(expected > 0)
        else:
            assert 0 <= row["active_hinge"] <= 1
            lower = max(0, c-a)
            if arm.endswith("C"):
                assert row["cost"] + 2e-6 >= lower  # Mean of hinges, not hinge of mean.
            else:
                assert math.isclose(row["cost"], lower, abs_tol=2e-6)
    # Native CE uses the trainer's distributed token mean. Each diagnostic
    # iteration contains one source on each of eight ranks, so its identical
    # value is repeated in eight rows; it is not an individual-source CE.
    cfg = load_config(ROOT / f"{study_name}/configs/{arm.lower()}.yml")
    collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 0)
    target_counts = collator([packed[i] for i in range(16)])["labels"].ne(-100).sum(dim=1).tolist()
    native_total = 0.
    for start in (0, 8):
        assert len({r["native_ce"] for r in rows[start:start + 8]}) == 1
        native_total += rows[start]["native_ce"] * sum(target_counts[start:start + 8])
    return {"arm": arm, "updates": record["update"], "examples": len(rows), "source": str(path),
        "source_sha256": file_hash(path), "rows": rows,
        "native_ce_global_token_mean": native_total / sum(target_counts), "native_target_tokens": sum(target_counts),
        "native_ce_reduction": "Two eight-rank valid-target-token means, reweighted by their exact target counts; no per-source CE variance is inferred"}

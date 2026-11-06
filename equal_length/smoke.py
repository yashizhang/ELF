"""Shared eight-H100 real-decoder validation, throughput and exact resume audit."""
import argparse
import gc
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from t5_adaptation import checkpoint
from t5_adaptation.common import (ROOT, append_json, atomic_json, file_hash, init_distributed, load_config,
    rank, read_json, rng_state, seed_all, state_hash, world_size)
from t5_adaptation.corruption import SpanCollator
from t5_adaptation.data import PackedC4
from .objective import ARMS, generator, source_content
from .prepare import runtime_hashes
from .train import build, component_gradients, optimizer_for, schedule_for, training_step, validate
from pa_fluency.smoke import verify_scaling


def mild_candidate(source_ids, allowed, fraction, rng):
    """Construct a mild diagnostic in the decoder's allowed output alphabet.

    Source UNK is scored content but cannot be generated. Any such positions
    are included explicitly in the diagnostic replacement set, never removed.
    This fixture construction is not applied to actual decoded candidates.
    """
    ids = torch.tensor(source_ids, device=allowed.device)
    forced = (~allowed[ids]).nonzero().flatten()
    chosen = torch.randperm(len(ids), generator=rng, device=ids.device)[:max(1, round(len(ids) * fraction))]
    positions = torch.unique(torch.cat([chosen, forced]))
    valid = allowed.nonzero().flatten()
    ids[positions] = valid[torch.randint(len(valid), (len(positions),), generator=rng, device=ids.device)]
    return ids, positions, forced


def metric(result, grad, model):
    return {"loss": result["loss"].item(), "grad_norm": grad.item(), "candidates": result.get("candidate_ids"),
        "native_ce": result["native_ce"].item(), "source_nll": result["source_nll"].item(),
        "candidate_nll": result["candidate_nll"].item(), "cost": result["cost"].item(),
        "parent": result["parent_id"].item() if "parent_id" in result else None,
        "model_hash": state_hash(model.state_dict()), "native_cuda_rng": rng_state()["cuda"][torch.cuda.current_device()].tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shared", required=True)
    args = parser.parse_args()
    root, output, shared = Path(args.root), Path(args.output), Path(args.shared)
    output.mkdir(parents=True, exist_ok=True)
    device = init_distributed()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    scaling = verify_scaling(device)
    scorer, rows, equivalence = None, {}, None
    before_hash = None
    for arm in ARMS:
        cfg = load_config(ROOT / f"equal_length/configs/{arm.lower()}.yml")
        validate(cfg, device)
        seed_all(42)
        obj, tok, data, identity, scorer = build(cfg, shared, root / "teacher", device, True, scorer)
        if before_hash is None and rank() == 0:
            before_hash = state_hash(scorer.scorer.model.state_dict())
        collator = SpanCollator(tok, cfg["corruption_seed"], cfg["sampling_seed"], 0)
        opt = optimizer_for(obj, cfg)
        schedule = schedule_for(opt, cfg)
        seed_all(42 + rank())
        wrapped = DDP(obj, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
        durations, aux_durations, details, routes = [], [], [], {}
        print(f"rank={rank()} smoke {arm} start", flush=True)
        arm_out = output / arm
        arm_out.mkdir(exist_ok=True)
        for step in range(1, 17):
            offset = (step - 1) * 512 + rank() * 64
            batch = {k: v.to(device) for k, v in collator([data[i] for i in range(offset, offset + 64)]).items()}
            if step == 8:
                routes = component_gradients(wrapped, batch, step, scorer)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            began = time.monotonic()
            expected_trace = {} if step == 16 else None
            result, grad = training_step(wrapped, batch, step, scorer, opt, schedule, expected_trace)
            torch.cuda.synchronize()
            seconds = time.monotonic() - began
            record = {"step": step, "seconds": seconds, "loss": result["loss"].item(), "grad_norm": grad.item(),
                "peak_bytes": torch.cuda.max_memory_allocated(), "auxiliary": step % 8 == 0,
                "timing_includes_replay_hashes": step == 16}
            if 1 < step < 16:
                (aux_durations if step % 8 == 0 else durations).append(seconds)
            if step % 8 == 0:
                record.update(source_content_ids=result["source_content_ids"], candidate_ids=result["candidate_ids"],
                    source_nll=result["source_nll"].item(), candidate_nll=result["candidate_nll"].item(), cost=result["cost"].item(),
                    candidate_texts=[tok.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False) for x in result["candidate_ids"]],
                    actual_length=result["content_length"].item(), decoder_training=obj.model.decoder.training)
                assert all(len(x) == record["actual_length"] for x in record["candidate_ids"])
                assert obj.model.training and obj.model.decoder.training
            if step == 8 and arm.endswith("A"):
                equivalence = {k: record[k] for k in ("source_content_ids", "candidate_ids", "source_nll", "candidate_nll")}
            if step == 8 and arm.endswith("B"):
                for key, value in equivalence.items():
                    assert record[key] == value, f"A/B hard forward mismatch: {key}"
            details.append(record)
            append_json(arm_out / f"updates-rank{rank()}.jsonl", record)
            if step == 15:
                checkpoint.save(arm_out / "resume.pt", obj, opt, schedule, identity, {"updates": 15})
            if step == 16:
                expected = metric(result, grad, obj)
                expected_state = {k: v.detach().cpu().clone() for k, v in obj.state_dict().items()}
                del result
                restored = checkpoint.load(arm_out / "resume.pt", obj, opt, schedule, identity)
                assert restored["updates"] == 15
                actual_trace = {}
                result, grad = training_step(wrapped, batch, 16, scorer, opt, schedule, actual_trace)
                actual = metric(result, grad, obj)
                differences = [{"name": k, "max_absolute_error": (v.detach().cpu() - expected_state[k]).abs().max().item()}
                    for k, v in obj.state_dict().items() if not torch.equal(v.detach().cpu(), expected_state[k])]
                replay = {"exact": actual == expected, "differing_fields": [k for k in actual if actual[k] != expected[k]],
                    "expected": expected, "actual": actual, "parameter_differences": differences,
                    "expected_trace": expected_trace, "actual_trace": actual_trace}
                atomic_json(arm_out / f"resume-rank{rank()}.json", replay)
                del expected_state
                # Complete the remaining arm diagnostics even if this check
                # fails; the shared qualification cannot pass until all do.
                print(f"rank={rank()} {arm} exact replay={replay['exact']} differences={replay['differing_fields']}", flush=True)
            del result
        assert routes["native"]["encoder_only"] > 0 and routes["native"]["decoder_only"] > 0
        if arm.endswith("C"):
            assert routes["auxiliary"]["decoder_only"] == 0
        else:
            assert routes["auxiliary"]["encoder_only"] > 0 and routes["auxiliary"]["decoder_only"] > 0
        assert all(p.grad is None and not p.requires_grad for p in scorer.scorer.model.parameters())
        rows[arm] = {"initial_full_t5_hash": identity["initial_full_t5_hash"], "gradient_routes": routes,
            "exact_next_update_replay": replay["exact"], "normal_update_seconds_mean": sum(durations) / len(durations),
            "aux_update_seconds_mean": sum(aux_durations) / len(aux_durations), "peak_memory_bytes": max(r["peak_bytes"] for r in details),
            "estimated_mean_update_seconds": (7 * sum(durations) / len(durations) + sum(aux_durations) / len(aux_durations)) / 8,
            "updates": details}
        print(f"rank={rank()} smoke {arm} measurements complete", flush=True)
        del wrapped, obj, opt, schedule, batch
        gc.collect()
        torch.cuda.empty_cache()
    # Mild same-length degradation diagnostics use fixed held-out parents.
    validation = PackedC4(shared / "c4/validation", source_length=568, count=8)
    source = torch.tensor(validation[rank()]["input_ids"], device=device)
    source_ids = source_content(source, torch.ones_like(source))
    diagnostics = []
    for fraction in (.01, .05):
        rng = generator(device, 10001, f"mild-{fraction}")
        ids, positions, forced = mild_candidate(source_ids, scorer.allowed, fraction, rng)
        cost, anchor, candidate = scorer.pair(source_ids, ids.tolist())
        diagnostics.append({"source_ids": source_ids, "candidate_ids": ids.tolist(), "fraction": fraction,
            "replacement_positions": positions.tolist(), "source_nonordinary_positions": forced.tolist(),
            "actual_changed_positions": ids.ne(torch.tensor(source_ids, device=device)).nonzero().flatten().tolist(),
            "length": len(ids), "anchor": anchor.item(), "candidate": candidate.item(), "cost": cost.item(),
            "gap": candidate.item() - anchor.item(), "fixture": rank()})
    gathered = [None] * world_size()
    dist.all_gather_object(gathered, {"rank": rank(), "arms": rows, "mild_diagnostics": diagnostics})
    if rank() == 0:
        after_hash = state_hash(scorer.scorer.model.state_dict())
        assert before_hash == after_hash
        exact = all(a["exact_next_update_replay"] for w in gathered for a in w["arms"].values())
        report = {"status": "passed" if exact else "failed", "workers": gathered, "arms": list(ARMS), "implementation": runtime_hashes(),
            "teacher_hash_before": before_hash, "teacher_hash_after": after_hash,
            "matched_a_b_forward": True, "student_dropout": .1, "teacher_precision": "fp32",
            "loss_scaling": scaling, "deterministic_algorithms": True, "cublas_workspace_config": ":4096:8", "nccl_algo": "Ring",
            "exact_resume_all_three_arms": exact, "scorer_contract_sha256": file_hash(ROOT / "equal_length/teacher_contract.json"),
            "decoder_contract_sha256": file_hash(ROOT / "equal_length/student_decoder_contract.json")}
        atomic_json(output / "report.json", report)
        atomic_json(root / "smoke/report.json", report)
        assert exact, "Exact checkpoint replay failed; see per-rank diagnostics"
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

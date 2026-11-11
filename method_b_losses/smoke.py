"""One shared eight-H100 validation of all five scalar selectors and resume."""
import argparse
import gc
from pathlib import Path
from types import SimpleNamespace
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from equal_length.objective import FluencyObjective, generator, source_content
from equal_length.smoke import metric
from equal_length.train import (build, component_gradients, gradient_norms, optimizer_for,
                                schedule_for, training_step, validate)
from pa_fluency.smoke import verify_scaling
from t5_adaptation import checkpoint
from t5_adaptation.common import (ROOT, append_json, atomic_json, init_distributed, load_config,
    rank, restore_rng, rng_state, seed_all, state_hash, world_size)
from t5_adaptation.corruption import SpanCollator
from .anchors import distributed_mean
from .losses import ARMS, fluency_loss
from .prepare import runtime_hashes


class Capture:
    def __init__(self, scorer, positive=False):
        self.scorer, self.positive = scorer, positive
        self.value = self.anchor = self.targets = None

    def __getattr__(self, name):
        return getattr(self.scorer, name)

    def pair(self, source, candidate, targets=None):
        cost, anchor, value = self.scorer.pair(source, candidate, targets)
        self.value, self.anchor, self.targets = value, anchor, targets
        if self.positive:
            anchor = value.new_tensor(1e-6)
        return cost, anchor, value


def fixtures(obj, scorer, batch, arm):
    saved, anchors = rng_state(), obj.anchor_cache
    source, mask = batch["clean"][:1], batch["clean_mask"][:1]
    try:
        obj.zero_grad(set_to_none=True)
        capture = Capture(scorer, positive=True)
        obj.anchor_cache = SimpleNamespace(corpus={"mean": 1e-6}, diagnostic={"mean": 1e-6})
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = obj.auxiliary(source, mask, 100008, capture)
        direct = scorer.scorer.score_ids(result["candidate_ids"]).nll[0]
        error = (capture.value.detach() - direct).abs().item()
        assert error <= 1e-4
        result["auxiliary"].backward(retain_graph=True)
        positive = gradient_norms(obj.model)
        assert result["cost"] > 0 and all(v > 0 for v in positive.values())
        assert all(torch.isfinite(p.grad).all() for p in obj.parameters() if p.grad is not None)
        assert not capture.anchor.requires_grad
        below = None
        if arm in (ARMS[1], ARMS[2], ARMS[4]):
            obj.zero_grad(set_to_none=True)
            high = capture.value.detach() + 1
            zero = fluency_loss(capture.value, high, high, high, arm)
            zero.backward()
            below = gradient_norms(obj.model)
            assert zero == 0 and all(v == 0 for v in below.values())
        assert all(p.grad is None and not p.requires_grad for p in scorer.scorer.model.parameters())
        return {"st_direct_max_error": error, "tolerance": 1e-4,
                "positive_fixture_routes": positive, "below_threshold_routes": below,
                "fixture_scope": "disposable artificial detached anchors; no production anchor alteration"}
    finally:
        obj.anchor_cache = anchors
        obj.zero_grad(set_to_none=True)
        restore_rng(saved)


def legacy_equivalence(obj, scorer, batch, output):
    saved = rng_state()
    old = FluencyObjective(obj.model, obj.tokenizer, "T5-11B-B", obj.mu0.item(), obj.s0.item()).to(obj.model.device).train(obj.training)
    assert old.mu0.device == obj.mu0.device and old.s0.device == obj.s0.device
    assert torch.equal(old.mu0, obj.mu0) and torch.equal(old.s0, obj.s0)
    records, gradients = [], []
    for implementation in (old, obj):
        implementation.zero_grad(set_to_none=True)
        with torch.autocast(obj.model.device.type, dtype=torch.bfloat16, enabled=obj.model.device.type == "cuda"):
            result = implementation.auxiliary(batch["clean"][:1], batch["clean_mask"][:1], 100016, scorer)
        result["auxiliary"].backward()
        records.append({"cost": result["cost"].item(), "source": result["source_nll"].item(),
            "candidate": result["candidate_nll"].item(), "ids": result["candidate_ids"],
            "gradient_hash": state_hash({n: p.grad for n, p in implementation.model.named_parameters() if p.grad is not None})})
        gradients.append({n: p.grad.detach().cpu().clone() for n, p in implementation.model.named_parameters() if p.grad is not None})
        del result
    assert gradients[0].keys() == gradients[1].keys()
    differences = [{"parameter": name, "max_absolute_error": (gradients[0][name]-gradients[1][name]).abs().max().item(),
        "reference_norm": gradients[0][name].norm().item(), "new_norm": gradients[1][name].norm().item()}
        for name in gradients[0] if not torch.equal(gradients[0][name], gradients[1][name])]
    forward_match = all(records[0][k] == records[1][k] for k in ("cost", "source", "candidate", "ids"))
    report = {"nonboundary_exact": forward_match and not differences,
        "forward_exact": forward_match, "records": records, "gradient_differences": differences,
        "normalization_buffer_device": str(obj.mu0.device),
        "gradient_tolerance": {"atol": 1e-6, "rtol": 1e-5},
        "boundary_mismatch_retained": "legacy derivative 1 versus specified ReLU 0; L2 production rerun required"}
    atomic_json(output / f"legacy-equivalence-rank{rank()}.json", report)
    assert forward_match and records[0]["candidate"] != records[0]["source"]
    for name in gradients[0]:
        torch.testing.assert_close(gradients[1][name], gradients[0][name], atol=1e-6, rtol=1e-5)
    obj.zero_grad(set_to_none=True)
    restore_rng(saved)
    return report | {"nonboundary_within_tolerance": True}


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
    # Unequal local counts and accumulation chunks, exactly 512 global rows.
    counts = [13, 27, 41, 55, 69, 83, 97, 127]
    begin = sum(counts[:rank()])
    values = torch.arange(begin + 1, begin + counts[rank()] + 1, device=device).float()
    mean, count = distributed_mean([values[:3], values[3:]])
    assert count == 512 and mean.item() == 256.5
    scorer, before, rows, equivalence = None, None, {}, None
    for arm in ARMS:
        cfg = load_config(ROOT / f"method_b_losses/configs/{arm.lower()}.yml")
        validate(cfg, device)
        seed_all(42)
        obj, tok, data, identity, scorer = build(cfg, shared, root / "teacher", device, True, scorer)
        if before is None and rank() == 0:
            before = state_hash(scorer.scorer.model.state_dict())
        collator = SpanCollator(tok, cfg["corruption_seed"], cfg["sampling_seed"], 0)
        source = {k: v.to(device) for k, v in collator([data[i] for i in range(rank() * 64, (rank() + 1) * 64)]).items()}
        fixture = fixtures(obj, scorer, source, arm)
        if arm == ARMS[1]:
            equivalence = legacy_equivalence(obj, scorer, source, output)
        opt, scheduler = optimizer_for(obj, cfg), None
        scheduler = schedule_for(opt, cfg)
        seed_all(42 + rank())
        wrapped = DDP(obj, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
        arm_out = output / arm
        arm_out.mkdir(exist_ok=True)
        details, ordinary, auxiliary = [], [], []
        for step in range(1, 17):
            offset = (step - 1) * 512 + rank() * 64
            batch = {k: v.to(device) for k, v in collator([data[i] for i in range(offset, offset + 64)]).items()}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            began = time.monotonic()
            result, norm = training_step(wrapped, batch, step, scorer, opt, scheduler)
            torch.cuda.synchronize()
            seconds = time.monotonic() - began
            record = {"step": step, "complete_update_seconds": seconds, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                "loss": result["loss"].item(), "grad_norm": norm.item(), "auxiliary_update": step % 8 == 0}
            if step % 8 == 0:
                record.update({key: result[key].item() for key in ("native_ce", "cost", "source_nll", "candidate_nll",
                    "active_hinge", "weighted_auxiliary", "optimizer_batch_mean") if key in result})
                record["source_content_ids"], record["candidate_ids"] = result["source_content_ids"], result["candidate_ids"]
                if arm in ARMS[3:]:
                    record["batch_anchor_audit"] = obj.last_online_anchor_audit
                assert all(len(ids) == len(record["source_content_ids"]) for ids in record["candidate_ids"])
                assert all(obj.allowed[torch.tensor(ids, device=device)].all() for ids in record["candidate_ids"])
                auxiliary.append(seconds)
            elif step > 1:
                ordinary.append(seconds)
            details.append(record)
            append_json(arm_out / f"updates-rank{rank()}.jsonl", record)
            if step == 15:
                checkpoint.save(arm_out / "resume.pt", obj, opt, scheduler, identity, {"updates": 15})
            if step == 16:
                expected = metric(result, norm, obj)
                del result
                restored = checkpoint.load(arm_out / "resume.pt", obj, opt, scheduler, identity)
                assert restored["updates"] == 15
                result, norm = training_step(wrapped, batch, 16, scorer, opt, scheduler)
                actual = metric(result, norm, obj)
                replay = {"exact": expected == actual, "expected": expected, "actual": actual,
                    "anchor_hashes": identity["anchor_hashes"], "loss_id": identity["loss_id"]}
                atomic_json(arm_out / f"resume-rank{rank()}.json", replay)
            del result
        rows[arm] = {"initial_full_t5_hash": identity["initial_full_t5_hash"], "fixtures": fixture,
            "exact_next_update_replay": replay["exact"], "updates": details,
            "normal_update_seconds_mean": sum(ordinary) / len(ordinary),
            "aux_update_seconds_mean": sum(auxiliary) / len(auxiliary),
            "estimated_mean_update_seconds": (7 * sum(ordinary) / len(ordinary) + sum(auxiliary) / len(auxiliary)) / 8,
            "peak_memory_bytes": max(r["peak_memory_bytes"] for r in details)}
        print({"rank": rank(), "arm": arm, "exact_resume": replay["exact"]}, flush=True)
        del wrapped, obj, opt, scheduler, source, batch
        gc.collect()
        torch.cuda.empty_cache()
    gathered = [None] * world_size()
    dist.all_gather_object(gathered, {"rank": rank(), "arms": rows, "l2_legacy_equivalence": equivalence})
    if rank() == 0:
        after = state_hash(scorer.scorer.model.state_dict())
        assert before == after
        exact = all(a["exact_next_update_replay"] for w in gathered for a in w["arms"].values())
        report = {"status": "passed" if exact else "failed", "arms": list(ARMS), "workers": gathered,
            "implementation": runtime_hashes(), "teacher_hash_before": before, "teacher_hash_after": after,
            "loss_scaling": scaling, "unequal_count_global_mean": mean.item(), "global_source_count": count,
            "deterministic_verification": True, "production_bitwise_replay_established": False,
            "smoke_ratio_anchor_scope": "online exact FP64 mean over all 512 sources; qualified FP32 scorer",
            "l2_baseline": "rerun due to specified boundary derivative mismatch"}
        atomic_json(output / "report.json", report)
        atomic_json(root / "smoke/report.json", report)
        assert exact
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

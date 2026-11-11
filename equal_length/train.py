"""Shared fixed-budget A/B/C trainer, retaining existing DDP/checkpoint utilities."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import signal
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration

from teacher_qualification.scorer import PrefixFreeScorer, load_teacher
from t5_adaptation import checkpoint
from t5_adaptation.common import (ROOT, append_json, atomic_json, file_hash, init_distributed, load_config,
    object_hash, rank, read_json, restore_rng, rng_state, runtime_info, seed_all, state_hash, world_size)
from t5_adaptation.corruption import SpanCollator
from t5_adaptation.data import ContiguousRankBatches, PackedC4
from t5_adaptation.train import optimizer_for, schedule_for
from .objective import ARMS, EqualLengthScorer, FluencyObjective
from .prepare import runtime_hashes


def validate(cfg, device):
    assert os.environ.get("GUIDANCE_ACCOUNT") == "snow.research.er"
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert os.environ.get("NCCL_ALGO") == "Ring"
    torch.use_deterministic_algorithms(True)
    assert world_size() == cfg["world_size"] == torch.cuda.device_count() == 8
    assert device.type == "cuda" and all("H100" in torch.cuda.get_device_name(i) for i in range(8))
    required = dict(source_length=568, nominal_length=512, nominal_budget=10_000_000_000,
        global_batch_size=512, local_batch_size=64, grad_accum_steps=1, seed=42, updates=38147,
        noise_density=.15, mean_noise_span_length=3., cadence=8, fluency_lambda=.05,
        parents_per_rank=1, learning_rate=1e-4, min_learning_rate=1e-5, warmup_steps=500,
        betas=[.9, .999], epsilon=1e-8, weight_decay=.01, max_grad_norm=1.)
    for k, value in required.items():
        assert cfg[k] == value, (k, cfg[k], value)
    if "loss_id" in cfg:
        from method_b_losses.losses import ARMS as losses
        assert cfg["arm"] == cfg["loss_id"] and cfg["loss_id"] in losses
    else:
        assert cfg["arm"] in ARMS
    assert not any(k in cfg for k in ("alpha", "baseline_decay", "sigreg_lambda"))


def build(cfg, shared, teacher_path, device, smoke=False, existing_scorer=None):
    dataset = PackedC4(shared / "c4/train")
    assert len(dataset) == cfg["source_examples"]
    norm = read_json(shared / "c4_normalization.json")
    decoder = read_json(ROOT / "equal_length/student_decoder_contract.json")
    assert norm["identity"]["encoder_hash"] == decoder["source_content_hash"]
    assert norm["identity"]["data_identity"] == dataset.manifest["identity"]
    assert hashlib.sha256(dataset.tokens[:4096 * cfg["source_length"]].tobytes()).hexdigest() == norm["identity"]["data_prefix_sha256"]
    model = T5ForConditionalGeneration.from_pretrained(shared / "t5").to(device)
    assert state_hash(model.state_dict()) == decoder["initial_full_state_hash"]
    tok = AutoTokenizer.from_pretrained(shared / "t5")
    if "loss_id" in cfg:
        from method_b_losses.anchors import AnchorCache
        from method_b_losses.losses import ARMS as losses
        from method_b_losses.objective import LossObjective
        anchors = AnchorCache(cfg["anchor_root"], ratio=not smoke and cfg["loss_id"] in losses[3:])
        objective = LossObjective(model, tok, cfg["loss_id"], norm["mean"], norm["std"],
            cfg["cadence"], cfg["fluency_lambda"], anchors, online_anchors=smoke).to(device).train()
    else:
        objective = FluencyObjective(model, tok, cfg["arm"], norm["mean"], norm["std"], cfg["cadence"], cfg["fluency_lambda"]).to(device).train()
    teacher_contract = read_json(ROOT / "equal_length/teacher_contract.json")
    if existing_scorer is None:
        teacher = PrefixFreeScorer(load_teacher(teacher_path, device, torch.float32), len(tok))
        scorer = EqualLengthScorer(teacher, object_hash(teacher_contract), objective.allowed)
        scorer.tokenizer = AutoTokenizer.from_pretrained(teacher_path)
    else:
        scorer = existing_scorer
        assert torch.equal(scorer.allowed, objective.allowed)
    identity = {"arm": cfg["arm"], "config": cfg, "smoke": smoke,
        "data_hash": dataset.manifest["content_hash"], "normalization_hash": norm["content_hash"],
        "initial_full_t5_hash": decoder["initial_full_state_hash"],
        "teacher_contract_sha256": file_hash(ROOT / "equal_length/teacher_contract.json"),
        "decoder_contract_sha256": file_hash(ROOT / "equal_length/student_decoder_contract.json"),
        "study_sha256": file_hash(ROOT / "equal_length/study.json"), "implementation": runtime_hashes()}
    if "loss_id" in cfg:
        from method_b_losses.prepare import runtime_hashes as loss_hashes
        identity.update(loss_id=cfg["loss_id"], anchor_hashes=anchors.identity,
            study_sha256=file_hash(ROOT / "method_b_losses/study.json"), implementation=loss_hashes())
    return objective, tok, dataset, identity, scorer


def gradient_norms(model):
    values = {k: 0. for k in ("encoder_only", "decoder_only", "shared")}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            group = "shared" if name == "shared.weight" else "encoder_only" if name.startswith("encoder.") else "decoder_only"
            values[group] += parameter.grad.float().square().sum().item()
    return {k: v**.5 for k, v in values.items()}


def component_gradients(wrapped, batch, update, scorer):
    saved, result = rng_state(), {}
    try:
        with wrapped.no_sync(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = wrapped(batch, update, scorer)
            for i, (name, scale) in enumerate((("native", 1.), ("auxiliary", .4))):
                wrapped.zero_grad(set_to_none=True)
                (out[name] * scale).backward(retain_graph=i == 0)
                for p in wrapped.module.model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad /= world_size()
                result[name] = gradient_norms(wrapped.module.model)
    finally:
        wrapped.zero_grad(set_to_none=True)
        restore_rng(saved)
    return result


def training_step(wrapped, batch, update, scorer, optimizer, scheduler, trace=None):
    optimizer.zero_grad(set_to_none=True)
    if trace is not None:
        trace["model_before"] = state_hash(wrapped.module.state_dict())
        trace["optimizer_before"] = state_hash({f"{i}/{k}": v for i, p in enumerate(wrapped.module.parameters())
            for k, v in optimizer.state[p].items() if torch.is_tensor(v)})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = wrapped(batch, update, scorer)
    finite = torch.isfinite(result["loss"]).int()
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError(f"Nonfinite update {update}")
    result["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(wrapped.module.parameters(), 1., error_if_nonfinite=True)
    if trace is not None:
        trace["clipped_gradients"] = state_hash({k: p.grad for k, p in wrapped.module.named_parameters() if p.grad is not None})
    optimizer.step()
    scheduler.step()
    if trace is not None:
        trace["optimizer_after"] = state_hash({f"{i}/{k}": v for i, p in enumerate(wrapped.module.parameters())
            for k, v in optimizer.state[p].items() if torch.is_tensor(v)})
    return result, norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--shared", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=0)
    args = parser.parse_args()
    cfg, device = load_config(args.config), init_distributed()
    validate(cfg, device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(42)
    shared, out = Path(args.shared), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    objective, tokenizer, data, identity, scorer = build(cfg, shared, Path(args.teacher), device, bool(args.smoke_updates))
    if not args.smoke_updates:
        if "loss_id" in cfg:
            from method_b_losses.prepare import runtime_hashes as loss_hashes
            decision = read_json(out.parents[1] / "smoke/report.json")
            assert decision["status"] == "passed" and decision["implementation"] == loss_hashes()
        else:
            decision = read_json(out.parents[1] / "equal_length_qualification.json")
            assert decision["status"] == "PASS" and decision["implementation"] == runtime_hashes()
    if (out / "identity.json").exists():
        assert read_json(out / "identity.json") == identity
    if rank() == 0:
        atomic_json(out / "identity.json", identity)
        atomic_json(out / "runtime.json", runtime_info())
    optimizer, counters = optimizer_for(objective, cfg), {k: 0 for k in (
        "updates", "source_examples", "source_tokens", "nominal_positions", "native_target_tokens", "auxiliary_encoder_sequences",
        "policy_sequences", "policy_decoder_steps", "teacher_evaluations", "teacher_tokens", "gradient_diagnostic_updates")}
    counters.update(wall_seconds=0., gpu_hours=0.)
    scheduler = schedule_for(optimizer, cfg)
    seed_all(42 + rank())
    latest = out / "latest.pt"
    if latest.exists():
        counters = checkpoint.load(latest, objective, optimizer, scheduler, identity)
    wrapped = DDP(objective, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
    start = counters["updates"]
    invocation = [f"{start}-{time.time_ns()}" if rank() == 0 else None]
    dist.broadcast_object_list(invocation, src=0)
    invocation_id = invocation[0]
    end = min(cfg["updates"], args.smoke_updates or cfg["updates"], start + args.stop_after if args.stop_after else cfg["updates"])
    milestones = {math.ceil(n / (512 * 512)) for n in cfg["diagnostic_positions"]}
    from .diagnostics import diagnose
    if not args.smoke_updates and start in ({0} | milestones) and not (out / f"diagnostics-{start:06d}.json").exists():
        diagnose(objective, scorer, shared, cfg, device, out, start)
    if start >= end:
        dist.barrier()
        dist.destroy_process_group()
        return
    collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 0)
    loader = DataLoader(data, batch_sampler=ContiguousRankBatches(end, 64, rank(), world_size(), start),
        collate_fn=collator, num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=True,
        generator=torch.Generator().manual_seed(42))
    stopped = [False]
    def stop(signum, frame):
        stopped[0] = True
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, stop)
    began, old_wall, old_gpu = time.monotonic(), counters["wall_seconds"], counters["gpu_hours"]
    versions = {n: p._version for n, p in scorer.scorer.model.named_parameters()}
    for batch in loader:
        begin = time.monotonic()
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        step = counters["updates"] + 1
        components = {}
        if step % cfg["gradient_diagnostic_every"] == 0:
            components = component_gradients(wrapped, batch, step, scorer)
            counters["gradient_diagnostic_updates"] += 1
        result, norm = training_step(wrapped, batch, step, scorer, optimizer, scheduler)
        native_counts = batch["counts"].clone()
        dist.all_reduce(native_counts)
        counters["updates"] = step
        counters["source_examples"] += native_counts[0].item()
        counters["source_tokens"] += native_counts[1].item()
        counters["native_target_tokens"] += native_counts[2].item()
        counters["nominal_positions"] += 512 * native_counts[0].item()
        auxiliary = "auxiliary" in result
        if auxiliary:
            keys = ("teacher_evaluations", "teacher_tokens", "policy_decoder_steps")
            counts = torch.stack([result[k].detach().long() for k in keys])
            dist.all_reduce(counts)
            for k, value in zip(keys, counts.tolist()):
                counters[k] += value
            counters["auxiliary_encoder_sequences"] += world_size()
            counters["policy_sequences"] += world_size() * (2 if cfg["arm"].endswith("C") else 1)
        counters["wall_seconds"] = old_wall + time.monotonic() - began
        counters["gpu_hours"] = old_gpu + (time.monotonic() - began) * 8 / 3600
        # Retain a compact summary of every update, including the seven native
        # updates between auxiliary decisions. Text/IDs stay in fixed diagnostics.
        names = [k for k in ("native_ce", "cost", "active_hinge", "source_nll", "candidate_nll", "nll_difference",
                 "auxiliary", "weighted_auxiliary", "above_source", "above_corpus", "above_batch", "corpus_mean", "optimizer_batch_mean",
                 "content_length", "raw_rms", "normalized_rms", "noise_std", "injected_gradient_norm", "cost_plus", "cost_minus") if k in result]
        values = torch.stack([result[k].detach().float() for k in names])
        dist.all_reduce(values)
        actual_calls = torch.tensor([scorer.calls, scorer.tokens], device=device, dtype=torch.long)
        dist.all_reduce(actual_calls)
        variance = {}
        if auxiliary:
            local = torch.stack([result["cost"].detach().float(), result["auxiliary"].detach().float(),
                (result.get("cost_plus", result["cost"]) - result.get("cost_minus", result["cost"])).detach().float()])
            draws = [torch.empty_like(local) for _ in range(world_size())]
            dist.all_gather(draws, local)
            spread = torch.stack(draws).std(dim=0, unbiased=True).tolist()
            variance = dict(zip(("cost_across_parent_sd", "surrogate_across_parent_sd", "antithetic_cost_difference_sd"), spread))
        entry = {**counters, **dict(zip(names, (values / world_size()).tolist())), "grad_norm": norm.item(),
            "lr_next_update": optimizer.param_groups[0]["lr"], "complete_update_seconds": time.monotonic() - begin,
            "max_memory_bytes": torch.cuda.max_memory_allocated(), "auxiliary_coefficient": .4 if auxiliary else 0,
            "component_gradient_norms": components, "invalid_outputs": 0,
            "scorer_calls_this_invocation_global": actual_calls[0].item(), "scorer_tokens_this_invocation_global": actual_calls[1].item(),
            "invocation_start_update": start, "invocation_id": invocation_id,
            "gradient_clipped": norm.item() > 1., **variance}
        if "active_hinge" in entry:
            entry["hinge_active_update"] = entry["active_hinge"] > 0
        entry["source_anchor_cache_hits_this_invocation_local_rank0"] = scorer.cache_hits
        if rank() == 0:
            append_json(out / "train.jsonl", entry)
            atomic_json(out / "status.json", {"state": "running", **entry})
            print(entry, flush=True)
        if args.smoke_updates:
            append_json(out / f"trace-rank{rank()}.jsonl", {"step": step, "loss": result["loss"].item(),
                "grad_norm": norm.item(), "parent": result["parent_id"].item() if auxiliary else None,
                "candidate_ids": result.get("candidate_ids"), "rng": hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()})
        interrupted = torch.tensor(int(stopped[0]), device=device)
        dist.all_reduce(interrupted, op=dist.ReduceOp.MAX)
        if step % cfg["save_every"] == 0 or step == end or step in milestones or interrupted.item():
            checkpoint.save(latest, objective, optimizer, scheduler, identity, counters, final=step == cfg["updates"] and not args.smoke_updates)
            if rank() == 0 and step in milestones:
                for ext in (".pt", ".json"):
                    path = out / f"milestone-{step:06d}{ext}"
                    if not path.exists():
                        os.link(out / ("latest" + ext), path)
            if interrupted.item():
                raise SystemExit(75)
        if step in milestones and not args.smoke_updates:
            diagnose(objective, scorer, shared, cfg, device, out, step)
        if step == end:
            assert all(p.grad is None and not p.requires_grad and p._version == versions[n] for n, p in scorer.scorer.model.named_parameters())
            final_calls = torch.tensor([scorer.calls, scorer.tokens, scorer.cache_hits], device=device, dtype=torch.long)
            dist.all_reduce(final_calls)
            if rank() == 0:
                atomic_json(out / f"scorer-invocation-{invocation_id}.json", {"invocation_id": invocation_id,
                    "invocation_start_update": start, "last_update": step, "actual_scorer_calls": final_calls[0].item(),
                    "actual_scorer_tokens": final_calls[1].item(), "source_anchor_cache_hits": final_calls[2].item(),
                    "includes_all_completed_diagnostics": True})
                atomic_json(out / "status.json", {"state": "smoke_complete" if args.smoke_updates else "completed" if step == cfg["updates"] else "checkpointed", **counters, "teacher_unchanged": True})
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

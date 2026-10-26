"""Fixed-budget runner reusing C4, AdamW/cosine, DDP and checkpoint utilities."""
import argparse
import hashlib
import math
from pathlib import Path
import signal
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration

from t5_adaptation import checkpoint
from t5_adaptation.common import (ROOT, append_json, atomic_json, file_hash, init_distributed, load_config,
    rank, read_json, restore_rng, rng_state, runtime_info, seed_all, sources, state_hash, world_size)
from t5_adaptation.corruption import SpanCollator
from t5_adaptation.data import ContiguousRankBatches, PackedC4
from t5_adaptation.train import optimizer_for, schedule_for
from .objective import ARMS, FluencyObjective
from .scorer import FrozenScorer


def validate(cfg, device):
    assert world_size() == cfg["world_size"] == torch.cuda.device_count() == 8
    assert device.type == "cuda" and all("H100" in torch.cuda.get_device_name(i) for i in range(8))
    required = dict(source_length=568, nominal_length=512, nominal_budget=10_000_000_000,
        global_batch_size=512, local_batch_size=64, grad_accum_steps=1, seed=42, updates=38147,
        noise_density=0.15, mean_noise_span_length=3., sigma=0.1, alpha=1.0, cadence=8, delta=0.,
        parents_per_rank=1, baseline_decay=0.95, learning_rate=1e-4, min_learning_rate=1e-5,
        warmup_steps=500, betas=[0.9, 0.999], epsilon=1e-8, weight_decay=0.01, max_grad_norm=1.0,
        activation_checkpointing=False)
    for key, value in required.items():
        assert cfg[key] == value, (key, cfg[key], value)
    assert cfg["arm"] in ARMS and cfg["stop_latent"] == (cfg["arm"] == "PA-SG")
    assert cfg["fluency_lambda"] == (0. if cfg["arm"] == "PA-R" else 0.05)
    assert not any(k.startswith("sigreg") for k in cfg)


def build(cfg, shared, teacher_path, device, smoke=False):
    dataset = PackedC4(shared / "c4/train")
    assert len(dataset) == cfg["source_examples"]
    calibration = read_json(shared / "c4_normalization.json")
    original = read_json(shared / "t5/manifest.json")
    assert calibration["identity"]["encoder_hash"] == original["content_hash"]
    assert calibration["identity"]["data_identity"] == dataset.manifest["identity"]
    assert hashlib.sha256(dataset.tokens[:4096 * cfg["source_length"]].tobytes()).hexdigest() == calibration["identity"]["data_prefix_sha256"]
    student = T5ForConditionalGeneration.from_pretrained(shared / "t5").to(device)
    assert (student.config.d_model, student.config.num_layers, student.config.vocab_size, student.config.dropout_rate) == (512, 6, 32128, 0.1)
    encoder_hash = state_hash({n: v for n, v in student.state_dict().items() if n.startswith("encoder.") or n == "shared.weight"})
    assert encoder_hash == calibration["model_state_hash"]
    initial_hash = state_hash(student.state_dict())
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    objective = FluencyObjective(student, tokenizer, cfg["arm"], calibration["mean"], calibration["std"],
        **{k: cfg[k] for k in ("sigma", "alpha", "fluency_lambda", "cadence", "delta")}).to(device).train()
    teacher_manifest = read_json(teacher_path / "manifest.json")
    assert teacher_manifest["source"] == read_json(ROOT / "pa_fluency/teacher.json")
    identity = {"arm": cfg["arm"], "config": cfg, "sources": sources(),
        "data_hash": dataset.manifest["content_hash"], "normalization_hash": calibration["content_hash"],
        "original_model_hash": original["content_hash"], "initial_full_t5_hash": initial_hash,
        "teacher": teacher_manifest["source"], "teacher_hash": teacher_manifest["content_hash"],
        "implementation": {relative: file_hash(ROOT / relative) for relative in (
            "pa_fluency/objective.py", "pa_fluency/scorer.py", "pa_fluency/train.py", "pa_fluency/diagnostics.py",
            "pa_fluency/export.py", "src/t5_adaptation/corruption.py", "src/t5_adaptation/train.py",
            "src/t5_adaptation/checkpoint.py", "src/t5_adaptation/common.py", "src/t5_adaptation/export.py")}, "smoke": smoke}
    scorer = FrozenScorer.load(teacher_path, device) if cfg["arm"] != "PA-R" else None
    return objective, tokenizer, dataset, identity, scorer


def component_gradients(wrapped, batch, update, scorer, cfg):
    saved = rng_state()
    result = {}
    try:
        with wrapped.no_sync(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = wrapped(batch, update, scorer)
            parts = [("native", 1.), ("noisy", cfg["alpha"])]
            if "pg" in out:
                parts.append(("pg", cfg["cadence"] * cfg["fluency_lambda"]))
            for i, (name, scale) in enumerate(parts):
                wrapped.zero_grad(set_to_none=True)
                (out[name] * scale).backward(retain_graph=i + 1 < len(parts))
                sums = {key: torch.zeros((), device=out["loss"].device) for key in ("encoder_only", "shared", "decoder_only")}
                for parameter_name, p in wrapped.module.model.named_parameters():
                    if p.grad is None:
                        continue
                    grad = p.grad.detach().clone()
                    dist.all_reduce(grad)
                    grad /= world_size()
                    group = "shared" if parameter_name == "shared.weight" else "encoder_only" if parameter_name.startswith("encoder.") else "decoder_only"
                    sums[group] += grad.square().sum()
                result[name] = {key: value.sqrt().item() for key, value in sums.items()}
    finally:
        wrapped.zero_grad(set_to_none=True)
        restore_rng(saved)
    return result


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
    seed_all(cfg["seed"])
    shared, out = Path(args.shared), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    objective, tokenizer, dataset, identity, scorer = build(cfg, shared, Path(args.teacher), device, bool(args.smoke_updates))
    if (out / "identity.json").exists():
        assert read_json(out / "identity.json") == identity, "Different run identity"
    if rank() == 0:
        atomic_json(out / "identity.json", identity)
        atomic_json(out / "runtime.json", runtime_info())
    teacher_hash = state_hash(scorer.model.state_dict()) if scorer else None
    optimizer = optimizer_for(objective, cfg)
    scheduler = schedule_for(optimizer, cfg)
    counters = {key: 0 for key in ("updates", "source_examples", "source_tokens", "nominal_positions",
        "native_target_tokens", "noisy_target_tokens", "encoder_sequence_passes", "encoder_nonpadding_positions",
        "native_decoder_sequences", "noisy_decoder_sequences", "auxiliary_encoder_sequences", "policy_sequences",
        "policy_decoder_steps", "sampled_tokens", "teacher_evaluations", "teacher_tokens",
        "gradient_diagnostic_updates", "diagnostic_teacher_evaluations")}
    counters.update(wall_seconds=0., gpu_hours=0.)
    seed_all(cfg["seed"] + rank())
    latest = out / "latest.pt"
    if latest.exists():
        counters = checkpoint.load(latest, objective, optimizer, scheduler, identity)
    wrapped = DDP(objective, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
    start = counters["updates"]
    end = min(cfg["updates"], args.smoke_updates or cfg["updates"])
    if args.stop_after:
        end = min(end, start + args.stop_after)
    milestone_steps = {math.ceil(n / (512 * 512)) for n in cfg["diagnostic_positions"]}
    # A completed update can precede an interrupted diagnostic. Fill it from
    # the exact resumed model before allowing the pipeline to advance.
    if not args.smoke_updates and start in ({0} | milestone_steps) and not (out / f"diagnostics-{start:06d}.json").exists():
        from .diagnostics import diagnose
        diagnose(objective, shared, Path(args.teacher), cfg, device, out, start, scorer)
    if start >= end:
        dist.barrier()
        dist.destroy_process_group()
        return
    collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 0,
                           cfg["noise_density"], cfg["mean_noise_span_length"], retain_span_map=True)
    batches = ContiguousRankBatches(end, cfg["local_batch_size"], rank(), world_size(), start)
    loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collator, num_workers=cfg["num_workers"],
                        pin_memory=True, persistent_workers=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    stop_requested = [False]
    def stop(signum, frame):
        stop_requested[0] = True
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, stop)
    invocation_start, initial_wall = time.monotonic(), counters["wall_seconds"]
    initial_gpu = counters["gpu_hours"]
    for batch in loader:
        begin = time.monotonic()
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        step = counters["updates"] + 1
        gradients = {}
        if step % cfg["gradient_diagnostic_every"] == 0:
            gradients = component_gradients(wrapped, batch, step, scorer, cfg)
            counters["gradient_diagnostic_updates"] += 1
            counters["diagnostic_teacher_evaluations"] += 16 if scorer and step % cfg["cadence"] == 0 else 0
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = wrapped(batch, step, scorer)
        finite = torch.isfinite(output["loss"]).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError(f"Nonfinite loss at update {step}; prior checkpoint retained")
        output["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(objective.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if "cost" in output:
            objective.update_baseline(output["cost"])
        keys = ["noisy_target_tokens", "policy_decoder_steps", "sampled_tokens", "teacher_evaluations", "teacher_tokens"]
        counts = torch.stack([output[k].detach().long() for k in keys] + [batch["corrupt_mask"].sum()])
        dist.all_reduce(counts)
        for key, value in zip(keys + ["encoder_nonpadding_positions"], counts.tolist()):
            counters[key] += value
        native_counts = batch["counts"].clone()
        dist.all_reduce(native_counts)
        examples, source_tokens, targets = native_counts[:3].tolist()
        counters["updates"] = step
        counters["source_examples"] += examples
        counters["source_tokens"] += source_tokens
        counters["nominal_positions"] += examples * 512
        counters["native_target_tokens"] += targets
        counters["encoder_sequence_passes"] += examples
        counters["native_decoder_sequences"] += examples
        counters["noisy_decoder_sequences"] += world_size()
        counters["policy_sequences"] += world_size() if "pg" in output else 0
        if args.smoke_updates:
            append_json(out / f"trace-rank{rank()}.jsonl", {"step": step, "parent": output["parent_id"].item(),
                "loss": output["loss"].item(), "grad_norm": grad_norm.item(), "baseline": objective.baseline.item(),
                "rng": hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()})
        counters["wall_seconds"] = initial_wall + time.monotonic() - invocation_start
        counters["gpu_hours"] = initial_gpu + (time.monotonic() - invocation_start) * 8 / 3600
        if step == start + 1 or step % cfg["log_every"] == 0 or "pg" in output or gradients or args.smoke_updates:
            names = [key for key in ("native_ce", "noisy_ce", "raw_rms", "raw_std", "noise_std", "noise_to_signal",
                     "cost", "active_hinge", "nll_difference", "source_nll", "candidate_nll", "pg", "log_prob_sum", "baseline_used") if key in output]
            values = torch.stack([output[key].detach().float() for key in names])
            dist.all_reduce(values)
            metrics = dict(zip(names, (values / world_size()).tolist()))
            entry = {**counters, **metrics, "grad_norm": grad_norm.item(), "lr_next_update": optimizer.param_groups[0]["lr"],
                "cadence": cfg["cadence"], "fluency_lambda": cfg["fluency_lambda"],
                "applied_pg_coefficient": cfg["cadence"] * cfg["fluency_lambda"] if "pg" in output else 0.,
                "complete_update_seconds": time.monotonic() - begin, "max_memory_bytes": torch.cuda.max_memory_allocated(),
                "component_gradient_norms": gradients}
            if rank() == 0:
                append_json(out / "train.jsonl", entry)
                atomic_json(out / "status.json", {"state": "running", **entry})
                print(entry, flush=True)
        interrupted = torch.tensor(int(stop_requested[0]), device=device)
        dist.all_reduce(interrupted, op=dist.ReduceOp.MAX)
        at_end, milestone = step == end, step in milestone_steps
        if step % cfg["save_every"] == 0 or at_end or milestone or interrupted.item():
            checkpoint.save(latest, objective, optimizer, scheduler, identity, counters,
                            final=step == cfg["updates"] and not args.smoke_updates)
            if rank() == 0 and milestone:
                import os
                for extension in (".pt", ".json"):
                    target = out / f"milestone-{step:06d}{extension}"
                    if not target.exists():
                        os.link(out / ("latest" + extension), target)
            if interrupted.item():
                raise SystemExit(75)
        if milestone and not args.smoke_updates:
            from .diagnostics import diagnose
            diagnose(objective, shared, Path(args.teacher), cfg, device, out, step, scorer)
        if at_end:
            if scorer:
                assert teacher_hash == state_hash(scorer.model.state_dict()), "Frozen teacher weights changed"
                assert not scorer.model.training and all(p.grad is None for p in scorer.model.parameters())
            if rank() == 0:
                atomic_json(out / "status.json", {"state": "smoke_complete" if args.smoke_updates else
                    "completed" if step == cfg["updates"] else "checkpointed", **counters, "teacher_unchanged": True})
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

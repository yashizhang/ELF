"""Disposable eight-H100 checks of full batches, policy graphs and exact resume."""
import argparse
import gc
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from t5_adaptation import checkpoint
from t5_adaptation.common import (ROOT, atomic_json, init_distributed, load_config, rank,
    restore_rng, rng_state, runtime_info, seed_all, state_hash, world_size)
from t5_adaptation.corruption import SpanCollator
from t5_adaptation.export import export_encoder, verify_reload
from t5_adaptation.objectives import global_token_mean
from t5_adaptation.train import optimizer_for, schedule_for
from .objective import ARMS
from .train import build, component_gradients, validate


def verify_scaling(device):
    """Unequal per-rank native/auxiliary counts versus a concatenated oracle."""
    model = torch.nn.Linear(1, 1, bias=False, device=device)
    model.weight.data.fill_(0.37)
    wrapped = DDP(model, device_ids=[device.index])
    x = torch.arange(1, rank() + 3, device=device, dtype=torch.float32)[:, None]
    aux = torch.arange(1, 2 * rank() + 2, device=device, dtype=torch.float32)[:, None]
    prediction = wrapped(torch.cat([x, aux]))
    native_loss = (prediction[:len(x)] - 0.8).square().sum()
    noisy_loss = (prediction[len(x):] + 0.1).square().sum()
    native, _, _ = global_token_mean(native_loss, len(x))
    noisy, _, _ = global_token_mean(noisy_loss, len(aux))
    # One scalar sequence cost per rank is averaged, not token-normalized.
    pg = (rank() + 1.) * prediction[-1].sum()
    (native + noisy + 0.4 * pg).backward()
    actual = model.weight.grad.clone()
    p = torch.tensor(0.37, device=device, requires_grad=True)
    all_x = torch.cat([torch.arange(1, r + 3, device=device) for r in range(world_size())])
    all_aux = torch.cat([torch.arange(1, 2 * r + 2, device=device) for r in range(world_size())])
    reference = (p * all_x - 0.8).square().mean() + (p * all_aux + 0.1).square().mean()
    reference += 0.4 * sum((r + 1.) * p * (2 * r + 1) for r in range(world_size())) / world_size()
    expected = torch.autograd.grad(reference, p)[0]
    torch.testing.assert_close(actual.squeeze(), expected, rtol=1e-6, atol=1e-6)
    return {"ddp_gradient": actual.item(), "concatenated_reference": expected.item(), "ranks": world_size()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = init_distributed()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    shared, out = Path(args.shared), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "purpose": "disposable pilot; no production data-budget credit",
              "runtime": runtime_info(), "loss_scaling": verify_scaling(device), "arms": {}}
    for arm in ARMS:
        cfg = load_config(ROOT / f"pa_fluency/configs/{arm.lower()}.yml")
        validate(cfg, device)
        seed_all(42)
        objective, tokenizer, dataset, identity, scorer = build(cfg, shared, Path(args.teacher), device, True)
        report["implementation"] = identity["implementation"]
        teacher_hash = state_hash(scorer.model.state_dict()) if scorer else None
        optimizer = optimizer_for(objective, cfg)
        scheduler = schedule_for(optimizer, cfg)
        wrapped = DDP(objective, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
        collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 0, retain_span_map=True)
        seed_all(42 + rank())
        torch.cuda.reset_peak_memory_stats()
        def batch_at(update):
            start = (update - 1) * 512 + rank() * 64
            return {k: v.to(device) for k, v in collator([dataset[i] for i in range(start, start + 64)]).items()}
        def update(step, b):
            optimizer.zero_grad(set_to_none=True)
            started = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = wrapped(b, step, scorer)
            assert torch.isfinite(output["loss"])
            output["loss"].backward()
            assert all(p.grad is not None for p in objective.parameters())
            norm = torch.nn.utils.clip_grad_norm_(objective.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if "cost" in output:
                objective.update_baseline(output["cost"])
            torch.cuda.synchronize()
            seconds = torch.tensor(time.monotonic() - started, device=device)
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            result = {k: output[k].item() for k in ("loss", "native_ce", "noisy_ce", "parent_id", "noise_std", "raw_rms")}
            result.update({k: output[k].item() for k in ("cost", "pg", "log_prob_sum", "baseline_used") if k in output})
            result.update(step=step, grad_norm=norm.item(), baseline=objective.baseline.item(), seconds=seconds.item())
            return result
        saved = rng_state()
        gradients = component_gradients(wrapped, batch_at(1), 8, scorer, cfg)
        restore_rng(saved)
        if arm == "PA-SG":
            assert gradients["pg"]["encoder_only"] == 0 and gradients["pg"]["shared"] > 0
        if arm == "PA-E2E":
            assert gradients["pg"]["encoder_only"] > 0 and gradients["pg"]["shared"] > 0
        assert all(gradients[key]["encoder_only"] > 0 for key in ("native", "noisy"))
        steps = []
        for step in range(1, 16):
            begin = time.monotonic()
            measured = update(step, batch_at(step))
            elapsed = torch.tensor(time.monotonic() - begin, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            measured["seconds"] = elapsed.item()
            steps.append(measured)
            if rank() == 0:
                print({"arm": arm, **measured}, flush=True)
        checkpoint.save(out / f"{arm}-resume.pt", objective, optimizer, scheduler, identity, {"updates": 15})
        expected_batch = batch_at(16)
        expected_rng = rng_state()
        expected_result = update(16, expected_batch)
        expected_state = {k: v.detach().cpu().clone() for k, v in objective.state_dict().items()}
        assert checkpoint.load(out / f"{arm}-resume.pt", objective, optimizer, scheduler, identity) == {"updates": 15}
        actual_batch = batch_at(16)
        actual_rng = rng_state()
        for k in expected_batch:
            assert torch.equal(actual_batch[k], expected_batch[k])
        assert torch.equal(actual_rng["torch"], expected_rng["torch"])
        assert all(torch.equal(a, b) for a, b in zip(actual_rng["cuda"], expected_rng["cuda"]))
        actual_result = update(16, actual_batch)
        for k in expected_result:
            if k != "seconds":
                assert actual_result[k] == expected_result[k], (k, actual_result[k], expected_result[k])
        differences = []
        for name, value in objective.state_dict().items():
            actual, expected = value.detach().cpu(), expected_state[name]
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            if not torch.equal(actual, expected):
                differences.append({"name": name, "max_absolute_error": (actual - expected).abs().max().item()})
        atomic_json(out / f"{arm}-resume-rank{rank()}.json", {"batch_rng_losses_grad_norm_baseline_exact": True,
            "parameter_rtol": 1e-6, "parameter_atol": 1e-7, "differences": differences})
        if scorer:
            assert state_hash(scorer.model.state_dict()) == teacher_hash
            assert not scorer.model.training and all(p.grad is None and not p.requires_grad for p in scorer.model.parameters())
        peak = torch.tensor(torch.cuda.max_memory_allocated(), device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank() == 0:
            export_path = out / f"{arm}-encoder"
            export_encoder(objective, tokenizer, export_path)
            reload = verify_reload(objective, export_path, actual_batch["clean"][:2], actual_batch["clean_mask"][:2], device)
            report["arms"][arm] = {"initial_full_t5_hash": identity["initial_full_t5_hash"],
                "steps": steps + [expected_result], "gradient_components": gradients, "teacher_unchanged": True,
                "max_memory_bytes": peak.item(), "resume_verified": True, "export_reload": reload,
                "complete_cadence_mean_seconds": sum(x["seconds"] for x in steps[7:] + [expected_result]) / 9}
            atomic_json(out / "report.json", report)
        dist.barrier()
        if arm == "PA-E2E":
            from .diagnostics import diagnose
            diagnose(objective, shared, Path(args.teacher), cfg | {"diagnostic_examples": 8}, device, out, 16, scorer)
        del actual_batch, expected_batch, expected_state, wrapped, objective, optimizer, scheduler, scorer
        gc.collect()
        torch.cuda.empty_cache()
    report["status"] = "passed"
    if rank() == 0:
        assert len({v["initial_full_t5_hash"] for v in report["arms"].values()}) == 1
        atomic_json(out / "report.json", report)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

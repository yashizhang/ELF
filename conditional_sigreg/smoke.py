"""Disposable exact-path eight-H100 correctness, resume, and throughput check."""
import argparse
import copy
import gc
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, T5ForConditionalGeneration

from t5_adaptation import checkpoint
from t5_adaptation.common import (ROOT, atomic_json, init_distributed, load_config, rank, read_json,
                                  restore_rng, rng_state, runtime_info, seed_all, state_hash)
from t5_adaptation.data import PackedC4
from t5_adaptation.export import export_encoder, verify_reload
from t5_adaptation.grouped import ConditionalCollator, ConditionalObjective
from t5_adaptation.grouped_diagnostics import diagnose_conditional
from t5_adaptation.train import component_grad_norms, optimizer_for, schedule_for, validate_production


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = init_distributed()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    shared, out = Path(args.shared), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data = PackedC4(shared / "c4/train")
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    normalization = read_json(shared / "c4_normalization.json")
    report = {"status": "running", "purpose": "disposable correctness only; zero production exposure",
              "runtime": runtime_info() if rank() == 0 else {}, "arms": {}}
    original_hash = None
    for arm in ("G1", "G2", "G3"):
        cfg = load_config(ROOT / f"src/configs/t5_adaptation/{arm.lower()}.yml")
        validate_production(cfg, device)
        seed_all(42)
        model = T5ForConditionalGeneration.from_pretrained(shared / "t5").to(device)
        model_hash = state_hash(model.state_dict())
        original_hash = original_hash or model_hash
        assert model_hash == original_hash and model.config.dropout_rate == .1
        encoder_hash = state_hash({k: v for k, v in model.state_dict().items() if k.startswith("encoder.") or k == "shared.weight"})
        assert encoder_hash == normalization["model_state_hash"]
        objective = ConditionalObjective(model, cfg, normalization["mean"], normalization["std"]).to(device).train()
        wrapped = DDP(objective, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True)
        optimizer = optimizer_for(objective, cfg)
        scheduler = schedule_for(optimizer, cfg)
        collator = ConditionalCollator(tokenizer, cfg)
        seed_all(42 + rank())
        torch.cuda.reset_peak_memory_stats()
        def batch_at(step):
            start = step * 512 + rank() * 64
            return {k: v.to(device) for k, v in collator([data[i] for i in range(start, start + 64)]).items()}
        def update(batch):
            optimizer.zero_grad(set_to_none=True)
            begin = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = wrapped(batch)
            assert torch.isfinite(output["loss"])
            output["loss"].backward()
            assert all(p.grad is not None and p.requires_grad for p in objective.parameters())
            gradient = torch.nn.utils.clip_grad_norm_(objective.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            seconds = torch.tensor(time.monotonic() - begin, device=device)
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            return {"seconds": seconds.item(), "native_ce": output["task_global"].item(),
                    "sigreg_rank_local": output["sigreg"].item(), "gradient_norm": gradient.item()}
        saved = rng_state()
        components = component_grad_norms(wrapped, batch_at(0))
        restore_rng(saved)
        steps = []
        for step in range(15):
            begin = time.monotonic()
            measured = update(batch_at(step))
            elapsed = torch.tensor(time.monotonic() - begin, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            measured["seconds"] = elapsed.item()  # includes collator and transfer
            steps.append(measured)
        identity = {"config": cfg, "purpose": "disposable smoke", "normalization": normalization["content_hash"]}
        checkpoint.save(out / f"{arm}-resume.pt", objective, optimizer, scheduler, identity, {"updates": 15})
        expected_batch = batch_at(15)
        expected_rng = rng_state()
        expected_result = update(expected_batch)
        expected_state = {k: v.detach().cpu().clone() for k, v in objective.state_dict().items()}
        assert checkpoint.load(out / f"{arm}-resume.pt", objective, optimizer, scheduler, identity) == {"updates": 15}
        actual_batch = batch_at(15)
        for name, value in actual_batch.items():
            torch.testing.assert_close(value, expected_batch[name], rtol=0, atol=0)
        actual_rng = rng_state()
        assert torch.equal(actual_rng["torch"], expected_rng["torch"])
        assert all(torch.equal(a, b) for a, b in zip(actual_rng["cuda"], expected_rng["cuda"]))
        actual_result = update(actual_batch)
        for key in ("native_ce", "sigreg_rank_local", "gradient_norm"):
            assert actual_result[key] == expected_result[key], key
        comparisons = []
        for name, value in objective.state_dict().items():
            value = value.detach().cpu()
            expected = expected_state[name]
            if not torch.equal(value, expected):
                difference = (value - expected).abs()
                comparisons.append({"name": name, "different_coordinates": int(difference.count_nonzero()),
                                    "max_absolute_error": difference.max().item(),
                                    "max_error_over_tolerance": (difference / (1e-7 + 1e-6 * expected.abs())).max().item()})
        comparison = {"arm": arm, "rank": rank(), "rtol": 1e-6, "atol": 1e-7,
                      "rng_and_batch_exact": True, "loss_and_gradient_norm_exact": True,
                      "parameter_differences": comparisons,
                      "within_tolerance": all(v["max_error_over_tolerance"] <= 1 for v in comparisons)}
        atomic_json(out / f"{arm}-resume-comparison-rank{rank()}.json", comparison)
        assert comparison["within_tolerance"], comparison
        del expected_state
        if rank() == 0:
            export_path = out / f"{arm}-test-export"
            export_encoder(objective, tokenizer, export_path)
            reload = verify_reload(objective, export_path, actual_batch["clean"][:2], actual_batch["clean_mask"][:2], device)
            report["arms"][arm] = {"steps": steps, "gradient_components": components, "beta": cfg["beta"],
                                    "reload": reload, "max_allocated_memory_bytes": torch.cuda.max_memory_allocated(),
                                    "steady_update_seconds": sum(s["seconds"] for s in steps[5:]) / 10,
                                    "initial_full_t5_hash": model_hash, "next_update_resume_verified": True,
                                    "next_update_resume_bitwise": not comparisons,
                                    "resume_comparison_rank0": comparison,
                                    "all_parameters_trainable_and_receive_gradients": True}
            atomic_json(out / "report.json", report)
        dist.barrier()
        if arm == "G1":
            # Exercise the full bounded diagnostic, including long CE and all endpoints.
            diagnostics = diagnose_conditional(objective, shared, tokenizer, cfg, device)
            if rank() == 0:
                atomic_json(out / "diagnostic-path.json", diagnostics)
        del expected_batch, actual_batch, wrapped, objective, model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
    report["status"] = "passed"
    if rank() == 0:
        atomic_json(out / "report.json", report)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

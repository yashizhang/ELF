"""Fixed conditional-channel and ordinary held-out diagnostics for G1/G2/G3."""
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .common import rank, restore_rng, rng_state, seed_all, world_size
from .corruption import SpanCollator, example_rng
from .data import PackedC4
from .diagnostics import covariance_spectrum
from .grouped import auxiliary_rows, projected_sigreg, residuals, unit_directions


def gather(value):
    pieces = [None] * world_size()
    if dist.is_initialized():
        dist.all_gather_object(pieces, value)
    else:
        pieces[0] = value
    return pieces


@torch.no_grad()
def diagnose_conditional(objective, shared, tokenizer, cfg, device):
    saved_rng = rng_state()
    modes = [(m, m.training) for m in objective.modules()]
    result = {"beta": objective.beta, "diagnostic_views": cfg["diagnostic_views"],
              "directions": cfg["diagnostic_slices"], "parent_count": cfg["diagnostic_parents"],
              "reference": "one shared stochastic train-mode clean row per parent/time",
              "gaussian_reference": "fresh N(0,I) residual matrices with identical dimensions and directions",
              "training_statistic_comparable": False}
    try:
        # Reuse the prior 2048-token held-out representation protocol and CE.
        objective.eval()
        for length in (568, 1023):
            data = PackedC4(Path(shared) / "c4/validation", source_length=length, count=cfg["global_batch_size"])
            start = rank() * cfg["local_batch_size"]
            collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"],
                                    cfg["sigreg_samples_per_rank"])
            batch = {k: v.to(device) for k, v in collator(
                [data[i] for i in range(start, start + cfg["local_batch_size"])]).items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, ce, count = objective.native_ce(batch)
                hidden = objective.encoder(input_ids=batch["clean"], attention_mask=batch["clean_mask"]).last_hidden_state
            sample = batch["clean_sample"]
            raw = hidden[sample[:, 0], sample[:, 1]].float()
            all_raw = torch.cat(gather(raw.cpu())).double()
            if not torch.isfinite(all_raw).all() or not torch.isfinite(ce):
                raise FloatingPointError("Nonfinite ordinary held-out diagnostic")
            if rank() == 0:
                z = (all_raw - objective.mu0.item()) / objective.s0.item()
                eigen, effective_rank = covariance_spectrum(z)
                result[str(length + 1)] = {
                    "task_name": "span_ce", "task_loss": ce.item(), "valid_target_tokens": count.item(),
                    "sample_count": len(z), "raw_mean": all_raw.mean().item(),
                    "raw_variance": all_raw.var(unbiased=False).item(),
                    "raw_token_norm": all_raw.norm(dim=-1).mean().item(),
                    "normalized_mean": z.mean().item(), "normalized_variance": z.var(unbiased=False).item(),
                    "normalized_token_norm": z.norm(dim=-1).mean().item(),
                    "effective_rank": effective_rank, "covariance_eigenvalues": eigen.tolist(),
                    "finite_fraction": 1.0, "statistics_scope": "four ordinary tokens per held-out sequence"}
            del batch, hidden, raw, all_raw
        # Diagnostic dropout uses a common, disjoint stream, restored on exit.
        objective.train()
        seed_all(872341 + rank())
        data = PackedC4(Path(shared) / "c4/validation", source_length=568, count=cfg["diagnostic_parents"])
        records = []
        for parent_id in range(rank(), len(data), world_size()):
            clean = np.r_[data[parent_id]["input_ids"], tokenizer.eos_token_id]
            for time_index, t in enumerate(cfg["diagnostic_times"]):
                key = parent_id * len(cfg["diagnostic_times"]) + time_index
                batch = {k: v.to(device) for k, v in auxiliary_rows(
                    clean, np.ones_like(clean), tokenizer, np.float32(t),
                    example_rng(872342, key, "diagnostic-masks"), cfg["diagnostic_views"]).items()}
                # No gradients: chunks bound attention memory while computing
                # the reference exactly once, with ordinary independent dropout.
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    states = torch.cat([objective.encoder(input_ids=ids, attention_mask=attention).last_hidden_state
                                        for ids, attention in zip(batch["aux_input"].split(16),
                                                                  batch["aux_attention"].split(16))])
                with torch.autocast(device_type=device.type, enabled=False):
                    r = residuals(states, batch["aux_eligible"], batch["aux_t"], objective.mu0, objective.s0)
                    generator = torch.Generator(device=device).manual_seed(872343 + key)
                    a = unit_directions(r.shape[1], cfg["diagnostic_slices"], generator, device)
                    y = r @ a
                    gaussian = torch.randn(r.shape, generator=generator, device=device, dtype=torch.float32)
                    gaussian_y = gaussian @ a
                    loss, gaussian_loss = projected_sigreg(y), projected_sigreg(gaussian_y)
                    if not all(torch.isfinite(x).all() for x in (states, r, y, gaussian_y, loss, gaussian_loss)):
                        raise FloatingPointError("Nonfinite conditional held-out diagnostic")
                    original = states.float()[:, batch["aux_eligible"]]
                    normalized = (original - objective.mu0) / objective.s0
                masks = batch["aux_masks"][:, batch["aux_eligible"]]
                record = {"parent_id": parent_id, "t": t, "eligible_tokens": int(batch["aux_eligible"].sum()),
                          "dimension": r.shape[1], "sigreg": loss.item(), "weighted_sigreg": objective.beta * loss.item(),
                          "gaussian_sigreg": gaussian_loss.item(), "projected_mean": y.mean().item(),
                          "projected_variance": y.var(unbiased=False).item(),
                          "gaussian_projected_mean": gaussian_y.mean().item(),
                          "gaussian_projected_variance": gaussian_y.var(unbiased=False).item(),
                          "clean_raw_norm": original[0].norm().item(), "clean_normalized_norm": normalized[0].norm().item(),
                          "view_raw_norm": original[1:].flatten(1).norm(dim=1).mean().item(),
                          "view_normalized_norm": normalized[1:].flatten(1).norm(dim=1).mean().item(),
                          "mask_fraction": masks.float().mean().item(),
                          "duplicate_mask_fraction": 1 - len(torch.unique(masks, dim=0)) / len(masks),
                          "all_clean_fraction": (~masks.any(-1)).float().mean().item(),
                          "all_masked_fraction": masks.all(-1).float().mean().item(), "finite_fraction": 1.0}
                records.append(record)
                del states, r, a, y, gaussian, gaussian_y, original, normalized
        records = [row for part in gather(records) for row in part]
        result["groups"] = sorted(records, key=lambda r: (r["t"], r["parent_id"]))
        result["by_t"] = {}
        for t in cfg["diagnostic_times"]:
            rows = [r for r in records if r["t"] == t]
            result["by_t"][str(t)] = {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]
                                      if key not in ("parent_id", "t")}
        result["encoder_sequence_passes"] = (cfg["global_batch_size"] * 4 + cfg["diagnostic_parents"] *
                                               len(cfg["diagnostic_times"]) * (cfg["diagnostic_views"] + 1))
    finally:
        for module, training in modes:
            module.training = training
        restore_rng(saved_rng)
    return result

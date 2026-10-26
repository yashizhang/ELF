"""Fixed held-out infilling and intact-text diagnostics, outside training RNG."""
import time

import torch
import torch.distributed as dist

from t5_adaptation.common import atomic_json, rank, restore_rng, rng_state, seed_all, world_size
from t5_adaptation.corruption import SpanCollator
from t5_adaptation.data import PackedC4
from t5_adaptation.diagnostics import covariance_spectrum
from .objective import fluency_cost, insert_content, perturb, sample_spans, serialize_source
from .scorer import FrozenScorer


def text_metrics(ids):
    values = ids.tolist()
    grams = [tuple(values[i:i + 4]) for i in range(len(values) - 3)]
    return {"t5_length": len(values),
        "repeated_4gram_fraction": 1 - len(set(grams)) / len(grams) if grams else None,
        "adjacent_repetition_fraction": sum(a == b for a, b in zip(values, values[1:])) / (len(values) - 1) if len(values) > 1 else None}


@torch.no_grad()
def diagnose(objective, shared, teacher_path, cfg, device, out, step, scorer=None, *, source_length=None):
    saved, modes = rng_state(), [(m, m.training) for m in objective.modules()]
    start = time.monotonic()
    result = {"update": step, "heldout_ids": list(range(cfg["diagnostic_examples"])),
        "sigmas": [0., 0.05, 0.1, 0.2], "training_sigma": 0.1, "evaluation_mode": True,
        "sampling": "one constrained autoregressive completion per fixed parent and sigma; no quality selection",
        "serialization": "T5 decode without skipping specials or tokenization cleanup; document EOS markers retained",
        "teacher_denominator": "all retokenized content tokens, fixed BOS, stride 512 overlapping context, no truncation",
        "intact": {}, "examples": []}
    try:
        objective.eval()
        seed_all(44000 + rank())
        tokenizer = objective.tokenizer
        # Match the existing intact-text sample: 512 examples, four ordinary
        # states each, at both original held-out lengths.
        for length in (568, 1023):
            data = PackedC4(shared / "c4/validation", source_length=length, count=512)
            collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 256)
            rows = [data[i] for i in range(rank() * 64, (rank() + 1) * 64)]
            b = {k: v.to(device) for k, v in collator(rows).items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden = objective.encoder(input_ids=b["clean"], attention_mask=b["clean_mask"]).last_hidden_state
            positions = b["clean_sample"]
            raw = hidden[positions[:, 0], positions[:, 1]].float()
            gathered = [torch.empty_like(raw) for _ in range(world_size())]
            dist.all_gather(gathered, raw)
            if rank() == 0:
                raw = torch.cat(gathered).double().cpu()
                normalized = (raw - objective.mu0.item()) / objective.s0.item()
                eigen, effective_rank = covariance_spectrum(normalized)
                result["intact"][str(length + 1)] = {"raw_mean": raw.mean().item(), "raw_std": raw.std(unbiased=False).item(),
                    "raw_rms": raw.square().mean().sqrt().item(), "normalized_std": normalized.std(unbiased=False).item(),
                    "effective_rank": effective_rank, "covariance_eigenvalues": eigen.tolist(), "sampled_states": len(raw),
                    "finite_fraction": torch.isfinite(raw).double().mean().item()}
        medium = scorer or FrozenScorer.load(teacher_path, device)
        large = FrozenScorer.load(shared / "evaluator", device)
        data = PackedC4(shared / "c4/validation", source_length=source_length, count=cfg["diagnostic_examples"])
        result["infilling_source_length"] = data.length
        collator = SpanCollator(tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 0, retain_span_map=True)
        # Equal per-rank row counts ensure the global CE reductions line up.
        assert cfg["diagnostic_examples"] % world_size() == 0
        for i in range(rank(), cfg["diagnostic_examples"], world_size()):
            b = {k: v.to(device) for k, v in collator([data[i]]).items()}
            source, mapping = b["source"][0], b["target_to_source"][0]
            source_text = serialize_source(source.tolist(), tokenizer)
            source_medium, medium_count = medium.score([source_text])
            source_large, large_count = large.score([source_text])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden = objective.encoder(input_ids=b["corrupt"], attention_mask=b["corrupt_mask"]).last_hidden_state
                _, native_ce, native_count = objective.span_loss(hidden, b["corrupt_mask"], b["labels"])
            for sigma in result["sigmas"]:
                # Same fixed seed for each row/sigma across arms and milestones.
                seed_all(55000 + i * 100 + round(sigma * 100))
                noisy = perturb(hidden, b["corrupt_mask"], objective.s0.item(), sigma)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, noisy_ce, noisy_count = objective.span_loss(noisy, b["corrupt_mask"], b["labels"])
                    sampled = sample_spans(objective.model, noisy, b["corrupt_mask"], b["labels"][0], mapping, objective.allowed)
                complete = insert_content(source, sampled.tokens, mapping)
                text = serialize_source(complete.tolist(), tokenizer)
                candidate_medium, cm_count = medium.score([text])
                candidate_large, cl_count = large.score([text])
                content = mapping.ge(0)
                recovery = (sampled.tokens[content] == b["labels"][0, content]).sum().item()
                cost = fluency_cost(source_medium[0], candidate_medium[0])
                raw = hidden.float()[b["corrupt_mask"].bool()]
                noise = (noisy - hidden.float())[b["corrupt_mask"].bool()]
                result["examples"].append({"id": i, "sigma": sigma, "source": source_text, "completion": text,
                    "source_ids": source.tolist(), "completion_ids": complete.tolist(), "target_ids": b["labels"][0].tolist(),
                    "sampled_target_ids": sampled.tokens.tolist(), "target_to_source": mapping.tolist(),
                    "source_token_length": len(source), "masked_tokens": content.sum().item(), "recovered_masked_tokens": recovery,
                    "masked_token_recovery": recovery / content.sum().item(), "native_ce_global_group": native_ce.item(),
                    "ce_group": i // world_size(), "native_ce_group_tokens": native_count.item(), "noisy_ce_group_tokens": noisy_count.item(),
                    "noisy_ce_global_group": noisy_ce.item(), "hinge_cost": cost.item(), "active_hinge": cost.item() > 0,
                    "medium_source_nll": source_medium.item(), "medium_completion_nll": candidate_medium.item(),
                    "medium_source_tokens": medium_count[0], "medium_completion_tokens": cm_count[0],
                    "large_source_nll": source_large.item(), "large_completion_nll": candidate_large.item(),
                    "large_source_tokens": large_count[0], "large_completion_tokens": cl_count[0],
                    "raw_state_rms": raw.square().mean().sqrt().item(), "raw_state_std": raw.std(unbiased=False).item(),
                    "noise_to_signal": (noise.square().mean().sqrt() / raw.square().mean().sqrt()).item(),
                    **text_metrics(complete)})
        gathered_rows = [None] * world_size()
        dist.all_gather_object(gathered_rows, result["examples"])
        if rank() == 0:
            result["examples"] = sorted([r for rows in gathered_rows for r in rows], key=lambda r: (r["id"], r["sigma"]))
            result["wall_seconds"] = time.monotonic() - start
            result["allocated_gpu_hours_contained"] = result["wall_seconds"] * world_size() / 3600
            result["counts"] = {"intact_encoder_sequences": 1024, "corrupt_encoder_sequences": cfg["diagnostic_examples"],
                "native_decoder_sequences": cfg["diagnostic_examples"], "noisy_decoder_sequences": 4 * cfg["diagnostic_examples"],
                "sampled_sequences": 4 * cfg["diagnostic_examples"], "teacher_evaluations_each_checkpoint": 5 * cfg["diagnostic_examples"]}
            atomic_json(out / f"diagnostics-{step:06d}.json", result)
    finally:
        for module, training in modes:
            module.training = training
        restore_rng(saved)
    return result

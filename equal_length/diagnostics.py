"""Fixed held-out complete-output diagnostics at initialization and milestones."""
import torch
import torch.distributed as dist

from t5_adaptation.common import atomic_json, rank, restore_rng, rng_state, world_size
from t5_adaptation.corruption import SpanCollator
from t5_adaptation.data import PackedC4


@torch.no_grad()
def diagnose(objective, scorer, shared, cfg, device, out, update):
    saved, training = rng_state(), objective.training
    before_calls, before_tokens = scorer.calls, scorer.tokens
    objective.eval()
    rows = []
    try:
        data = PackedC4(shared / "c4/validation", source_length=568, count=cfg["diagnostic_examples"])
        collator = SpanCollator(objective.tokenizer, cfg["corruption_seed"], cfg["sampling_seed"], 0)
        for index in range(rank(), len(data), world_size()):
            batch = {k: v.to(device) for k, v in collator([data[index]]).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, ce = objective.native(batch)
                values = objective.auxiliary(batch["clean"], batch["clean_mask"], 100000000 + index, scorer)
            source = values["source_content_ids"]
            candidates = values["candidate_ids"]
            texts = [objective.tokenizer.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False) for x in candidates]
            rows.append({"id": index, "update": update, "length": len(source), "source_ids": source,
                "candidate_ids": candidates, "source_text": objective.tokenizer.decode(source, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "candidate_texts": texts, "canonical_ids": [scorer.tokenizer.encode(x, add_special_tokens=False) for x in texts],
                "native_ce": ce.item(), "cost": values["cost"].item(), "source_nll": values["source_nll"].item(),
                "candidate_nll": values["candidate_nll"].item(),
                **{key: values[key].item() for key in ("active_hinge", "weighted_auxiliary", "above_source", "above_corpus", "above_batch", "corpus_mean", "optimizer_batch_mean") if key in values},
                "batch_anchor_scope": "fixed held-out 512-source diagnostic minibatch" if "loss_id" in cfg else None,
                "student_mode": "normal evaluation", "auxiliary_noise": "0.95h+0.10epsilon; fixed example stream across milestones"})
        gathered = [None] * world_size()
        dist.all_gather_object(gathered, rows)
        counts = torch.tensor([scorer.calls - before_calls, scorer.tokens - before_tokens], device=device, dtype=torch.long)
        dist.all_reduce(counts)
        if rank() == 0:
            merged = sorted([r for group in gathered for r in group], key=lambda r: r["id"])
            assert len(merged) == cfg["diagnostic_examples"]
            atomic_json(out / f"diagnostics-{update:06d}.json", {"state": "completed", "arm": cfg["arm"], "update": update, "rows": merged,
                "actual_scorer_calls": counts[0].item(), "actual_scorer_tokens": counts[1].item()})
    finally:
        objective.train(training)
        restore_rng(saved)

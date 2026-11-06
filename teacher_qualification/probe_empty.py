"""Post-evaluation diagnosis, with fixed inputs and no fitted score correction."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from t5_adaptation.common import atomic_json, file_hash
from .fixtures import jsonl
from .scorer import PrefixFreeScorer, content_ids, load_teacher


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    torch.set_num_threads(4)
    begin = time.monotonic()
    model = load_teacher(root / "teacher", "cpu", torch.float32)
    scorer = PrefixFreeScorer(model, 32100)
    tokenizer = AutoTokenizer.from_pretrained(root / "teacher")
    blank = [i for i in range(len(tokenizer)) if not tokenizer.decode([i],
        skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()]
    assert blank == [3]
    fixtures = jsonl(root / "primary.jsonl") + jsonl(root / "diagnostics.jsonl")
    assert all(content_ids(r["ids"], 0, 1, 32100) == r["ids"] for r in fixtures)
    rows = []
    for text in ("", " ", "\n\t", "\u200b", "\ufeff", "</s>", "<pad>", "The weather is nice today."):
        ids = tokenizer.encode(text, add_special_tokens=False)
        row = {"text": text, "ids": ids}
        try:
            row["nll"] = scorer.score_ids([ids]).nll.item()
        except ValueError as e:
            row["invalid"] = str(e)
        rows.append(row)
    rejected_distribution = False
    try:
        scorer.score_distributions(F.one_hot(torch.tensor([[3, 3]]), 32100).float(),
                                   torch.ones(1, 2, dtype=torch.bool))
    except ValueError:
        rejected_distribution = True
    assert rejected_distribution
    parents = jsonl(root / "parents.jsonl")
    selected = [r for r in jsonl(root / "debug.jsonl") if r["band"] == 568]
    selected += [next(r for r in parents if r["band"] == 568 and r["domain"] == d) for d in ("c4", "owt")]
    plan = {"purpose": "Diagnose EOS domination seen after 256 tokens; qualitative criterion in original GOAL, not new fitted numeric gate",
        "selection": "Both disjoint debug 568-token sources, plus first frozen 568-token C4 and OWT parents",
        "source_ids": [r["id"] for r in selected], "permutation_seed": 20261106,
        "precision": "original-weight FP32", "device": "cpu", "threads": 4,
        "code_sha256": file_hash(__file__), "scorer_sha256": file_hash(Path(__file__).with_name("scorer.py"))}
    atomic_json(root / "followup_probe_plan.json", plan)
    diagnostics = []
    for i, source in enumerate(selected):
        ids = source["ids"]
        full = scorer.score_ids([ids])
        logits = full.logits[0].float()
        target = torch.tensor(ids)
        logp = logits.log_softmax(-1)
        losses = -logp.gather(-1, target[:, None]).squeeze(-1)
        blocks = []
        for start in range(0, len(ids), 64):
            end = min(len(ids), start + 64)
            blocks.append({"start": start, "end": end, "mean_token_nll": losses[start:end].mean().item(),
                "mean_eos_probability": logp[start:end, 1].exp().mean().item(),
                "eos_is_argmax_fraction": (logits[start:end].argmax(-1) == 1).float().mean().item()})
        short = scorer.score_ids([ids[:256]])
        perm = np.random.default_rng(20261106 + i).permutation(ids[:128]).tolist()
        perm_text = tokenizer.decode(perm, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        perm_score = scorer.score_ids([perm]).nll.item()
        canonical_ids = tokenizer.encode(perm_text, add_special_tokens=False)
        canonical_score = scorer.score_ids([canonical_ids]).nll.item()
        row = {"id": source["id"], "document_id": source["document_id"], "text_hash": source["text_hash"],
            "text": source["text"], "ids": ids, "full_nll": full.nll.item(), "prefix256_nll": short.nll.item(),
            "prefix_logits_max_difference": (short.logits[0] - logits[:256]).abs().max().item(), "blocks": blocks,
            "permuted_prefix128": {"ids": perm, "text": perm_text, "nll": perm_score,
                "canonical_nll": canonical_score, "canonical_length": len(canonical_ids),
                "gap_against_full_source": perm_score - full.nll.item(),
                "hinge_against_full_source": max(0, perm_score - full.nll.item())}}
        if i == 0:
            # Independent HF path recomputes encoder and shifts labels internally.
            with torch.no_grad():
                direct = model(input_ids=torch.tensor([[1]]), attention_mask=torch.ones(1, 1, dtype=torch.long),
                    labels=target[None], decoder_attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                    use_cache=False, return_dict=True)
            row["independent_hf_labels_nll"] = direct.loss.item()
            row["independent_hf_labels_error"] = abs(direct.loss.item() - full.nll.item())
            row["independent_logits_max_difference"] = (direct.logits[0] - logits).abs().max().item()
            del direct
        diagnostics.append(row)
        print({"source": source["id"], "full_nll": row["full_nll"], "prefix256_nll": row["prefix256_nll"],
            "permuted_prefix128_nll": perm_score}, flush=True)
        del full, short, logits, logp, losses
    atomic_json(root / "followup_probe.json", {"plan": plan, "plan_sha256": file_hash(root / "followup_probe_plan.json"),
        "seconds": time.monotonic() - begin, "model_parameters": sum(p.numel() for p in model.parameters()),
        "blank_token_ids": blank, "unchanged_valid_fixture_count": len(fixtures),
        "empty_input_cases": rows, "empty_distribution_rejected": rejected_distribution, "length_diagnostics": diagnostics})


if __name__ == "__main__":
    main()

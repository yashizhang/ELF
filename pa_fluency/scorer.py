"""Frozen scalar causal-LM NLL: BOS, full coverage, no cross-vocabulary KL."""
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class FrozenScorer:
    def __init__(self, model, tokenizer, stride=512):
        self.model, self.tokenizer = model.eval().requires_grad_(False), tokenizer
        self.context = model.config.max_position_embeddings
        self.stride = min(stride, self.context - 1)
        self.bos = tokenizer.bos_token_id
        if self.bos is None or self.stride < 1:
            raise ValueError("Scorer requires a fixed BOS and usable causal context")

    @classmethod
    def load(cls, directory, device):
        return cls(AutoModelForCausalLM.from_pretrained(directory).to(device),
                   AutoTokenizer.from_pretrained(directory))

    @torch.no_grad()
    def score(self, texts):
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Training teacher must remain frozen in evaluation mode")
        device = next(self.model.parameters()).device
        scores, counts = [], []
        for text in texts:
            content = self.tokenizer.encode(text, add_special_tokens=False)
            if not content:
                raise ValueError("Empty/unscorable serialized source or completion")
            ids = torch.tensor([self.bos, *content], device=device)
            total = torch.zeros((), dtype=torch.float32, device=device)
            count = 0
            for target_start in range(1, len(ids), self.stride):
                end = min(len(ids), target_start + self.stride)
                start = max(0, end - self.context)
                # Every content target is scored once; earlier tokens provide
                # overlapping context. The inserted BOS is never a target.
                inputs = ids[start:end].unsqueeze(0)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = self.model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
                selected = logits[0, target_start - start - 1:end - start - 1].float()
                total += F.cross_entropy(selected, ids[target_start:end], reduction="sum")
                count += end - target_start
            if count != len(content) or not torch.isfinite(total):
                raise FloatingPointError("Teacher failed full-token scoring")
            scores.append(total / count)
            counts.append(count)
        return torch.stack(scores).detach(), counts

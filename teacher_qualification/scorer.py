"""Prefix-free T5 likelihood and its shared-token-coordinate input interface."""
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


def load_teacher(path, device, dtype):
    """Map the original FP32 checkpoint, avoiding eight full CPU allocations.

    Reload from original weights for FP32 audits; never upcast rounded BF16 weights.
    No quantization, architecture patch, output scaling, or optimizer is involved.
    """
    path = Path(path)
    config = T5Config.from_pretrained(path)
    with torch.device("meta"):
        model = T5ForConditionalGeneration(config)
    weights = torch.load(path / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(weights, strict=True, assign=True)
    model.tie_weights()  # Honors the teacher's own tie_word_embeddings=False.
    del weights
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


@dataclass
class Score:
    nll: torch.Tensor
    logits: torch.Tensor
    mask: torch.Tensor
    decoder_inputs: torch.Tensor


def content_ids(sequence, pad, eos, tokenizer_size, empty_token_ids=(3,)):
    """Validate content without retokenizing the chosen T5 token sequence.

    In the pinned SentencePiece vocabulary, ID 3 is the whitespace boundary;
    a sequence consisting entirely of it decodes to empty/whitespace text.
    """
    seq = list(sequence)
    while seq and seq[-1] == pad:
        seq.pop()
    if seq and seq[-1] == eos:
        seq.pop()
    if not seq or any(i in (pad, eos) or i < 0 or i >= tokenizer_size for i in seq):
        raise ValueError("Expected nonempty content; interior PAD/EOS or padded vocabulary row is invalid")
    if all(i in empty_token_ids for i in seq):
        raise ValueError("Whitespace-only content is invalid")
    return seq


class PrefixFreeScorer:
    def __init__(self, model, tokenizer_size, empty_token_ids=(3,)):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer_size = tokenizer_size
        self.device = model.device
        self.pad = model.config.pad_token_id
        self.eos = model.config.eos_token_id
        self.start = model.config.decoder_start_token_id
        self.empty_token_ids = tuple(empty_token_ids)
        if self.start is None or tokenizer_size > model.config.vocab_size:
            raise ValueError("Invalid teacher/tokenizer contract")
        self.encoder_ids = torch.tensor([[self.eos]], device=self.device)
        self.encoder_mask = torch.ones_like(self.encoder_ids)
        with torch.no_grad():
            self.context = self.model.encoder(input_ids=self.encoder_ids,
                attention_mask=self.encoder_mask, return_dict=True).last_hidden_state.detach()

    def pack(self, sequences, pad_to=None):
        cleaned = [content_ids(seq, self.pad, self.eos, self.tokenizer_size, self.empty_token_ids)
                   for seq in sequences]
        if not cleaned:
            raise ValueError("Empty batch")
        length = max(max(map(len, cleaned)), pad_to or 0)
        ids = torch.full((len(cleaned), length), self.pad, device=self.device, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for row, seq in enumerate(cleaned):
            ids[row, :len(seq)] = torch.tensor(seq, device=self.device)
            mask[row, :len(seq)] = True
        return ids, mask

    def _forward(self, decoder_inputs, mask, embeddings=False):
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Teacher must remain frozen and in evaluation mode")
        batch = mask.shape[0]
        kwargs = {"decoder_inputs_embeds" if embeddings else "decoder_input_ids": decoder_inputs}
        # In particular the PAD-valued first decoder input has mask=1.
        return self.model(encoder_outputs=BaseModelOutput(last_hidden_state=self.context.expand(batch, -1, -1)),
            attention_mask=self.encoder_mask.expand(batch, -1), decoder_attention_mask=mask.long(),
            use_cache=False, return_dict=True, **kwargs).logits

    @staticmethod
    def reduce(logits, mask, ids=None, targets=None):
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite teacher logits")
        logp = logits.float().log_softmax(-1)  # Full model vocabulary, including padded output rows.
        if targets is None:
            per_token = -logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        else:
            per_token = -(targets * logp[..., :targets.shape[-1]]).sum(-1)
        nll = (per_token * mask).sum(-1) / mask.sum(-1)
        if not torch.isfinite(nll).all():
            raise FloatingPointError("Nonfinite teacher scores")
        return nll

    @torch.no_grad()
    def score_ids(self, sequences, pad_to=None):
        ids, mask = self.pack(sequences, pad_to)
        shifted = torch.full_like(ids, self.start)
        shifted[:, 1:] = ids[:, :-1]
        logits = self._forward(shifted, mask)
        return Score(self.reduce(logits, mask, ids=ids), logits, mask, shifted)

    def score_distributions(self, targets, mask, retain_input_grad=False):
        """Hard/soft Y in both shifted prefixes and target weighting; no detach."""
        if targets.ndim != 3 or targets.shape[-1] != self.tokenizer_size:
            raise ValueError("Y must use the actual tokenizer vocabulary, excluding padded model rows")
        if targets.shape[:2] != mask.shape or not mask[:, 0].all() or not (mask.sum(-1) > 0).all():
            raise ValueError("Invalid nonempty right-padded mask")
        # Validation only: retain the original Y graph for both scoring paths.
        detached = targets.detach()
        noncontent = sorted({self.pad, self.eos, *self.empty_token_ids})
        content_mass = detached.sum(-1) - detached[..., noncontent].sum(-1)
        if not ((content_mass * mask).sum(-1) > 0).all():
            raise ValueError("Empty or whitespace-only content is invalid")
        embedding = self.model.get_input_embeddings().weight
        content = targets.to(embedding.dtype) @ embedding[:self.tokenizer_size]
        bos = embedding[self.start].reshape(1, 1, -1).expand(len(targets), -1, -1)
        shifted = torch.cat([bos, content[:, :-1]], dim=1)
        if retain_input_grad and shifted.requires_grad:
            shifted.retain_grad()
        logits = self._forward(shifted, mask, embeddings=True)
        return Score(self.reduce(logits, mask, targets=targets), logits, mask, shifted)


def straight_through(logits, gumbels, allowed):
    masked = logits.masked_fill(~allowed.reshape(1, 1, -1), -torch.inf)
    soft = (masked + gumbels).softmax(-1)
    ids = soft.argmax(-1)
    hard = F.one_hot(ids, logits.shape[-1]).to(soft.dtype)
    # Parentheses make the forward exactly hard, avoiding H+S rounding first.
    return hard + (soft - soft.detach()), ids

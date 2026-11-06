"""One full-source decoder and the three prescribed gradient estimators."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

from pa_fluency.objective import ordinary_ids
from teacher_qualification.scorer import content_ids
from t5_adaptation.common import rank
from t5_adaptation.objectives import global_token_mean

ARMS = ("T5-11B-A", "T5-11B-B", "T5-11B-C")


def stream_seed(update, stream, worker=None, seed=42):
    worker = rank() if worker is None else worker
    return int.from_bytes(hashlib.blake2b(f"{seed}:{worker}:{update}:{stream}".encode(), digest_size=8).digest(), "little") % (2**63 - 1)


def generator(device, update, stream):
    return torch.Generator(device=device).manual_seed(stream_seed(update, stream))


@contextmanager
def isolated_dropout(device, seed):
    """Ordinary training dropout, with resumable streams independent of base CE."""
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


def source_content(source, mask, pad=0, eos=1):
    """Packed EOS separators stay in encoder input, but are not scored content."""
    ids = source[mask.bool() & source.ne(pad) & source.ne(eos)].tolist()
    return content_ids(ids, pad, eos, 32100)


def assert_pair(source, candidate, allowed=None, vocab=32100):
    a = content_ids(source, 0, 1, vocab)
    b = content_ids(candidate, 0, 1, vocab)
    # Unlike the general qualification wrapper, the paired boundary may not
    # silently remove supplied termination/padding to repair a mismatch.
    if len(a) != len(source) or len(b) != len(candidate) or len(a) != len(b):
        raise ValueError("Exact scored content length mismatch")
    if allowed is not None and not allowed[torch.tensor(b, device=allowed.device)].all():
        raise ValueError("Candidate contains a forbidden generation ID")
    return a, b


class EqualLengthScorer:
    def __init__(self, scorer, scorer_hash, allowed, cache_size=1024):
        if scorer.model.dtype != torch.float32:
            raise ValueError("The qualified teacher must use original-weight FP32")
        self.scorer, self.scorer_hash, self.allowed = scorer, scorer_hash, allowed
        self.cache, self.cache_size = OrderedDict(), cache_size
        self.calls = self.tokens = self.cache_hits = 0

    def anchor(self, source):
        ids = content_ids(source, 0, 1, self.scorer.tokenizer_size)
        if ids != list(source):
            raise ValueError("Anchor must contain content positions only")
        key = (self.scorer_hash, tuple(ids))
        if key not in self.cache:
            with torch.autocast(self.scorer.device.type, enabled=False):
                value = self.scorer.score_ids([ids]).nll[0].detach().cpu()
            self.calls += 1
            self.tokens += len(ids)
            self.cache[key] = value
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        else:
            self.cache_hits += 1
            self.cache.move_to_end(key)
        return self.cache[key].to(self.scorer.device).detach()

    def pair(self, source, candidate, targets=None):
        a, b = assert_pair(source, candidate, self.allowed, self.scorer.tokenizer_size)
        anchor = self.anchor(a)
        with torch.autocast(self.scorer.device.type, enabled=False):
            if targets is None:
                value = self.scorer.score_ids([b]).nll[0]
            else:
                expected = F.one_hot(torch.tensor([b], device=targets.device), self.scorer.tokenizer_size).float()
                if targets.shape != expected.shape or not torch.equal(targets.detach(), expected):
                    raise ValueError("Straight-through forward must equal the exact chosen IDs")
                mask = torch.ones(1, len(b), dtype=torch.bool, device=targets.device)
                value = self.scorer.score_distributions(targets.float(), mask).nll[0]
        self.calls += 1
        self.tokens += len(b)
        return (value - anchor).clamp_min(0), anchor, value


@dataclass
class Trajectory:
    ids: torch.Tensor
    log_prob_sum: torch.Tensor | None
    targets: torch.Tensor | None


def decode(model, hidden, mask, length, allowed, mode, rng=None, trace=None):
    """Exactly L ordinary decisions from own prefixes; deterministic EOS follows.

    A uses Gumbel-max as an exact categorical sampler, so A/B can share draws.
    Only B uses the soft relaxation in its backward graph. KV caches stay attached.
    """
    if length <= 0 or hidden.shape[0] != 1 or mode not in ("A", "B", "C"):
        raise ValueError("Invalid exact-length decoder request")
    previous = torch.tensor([[model.config.decoder_start_token_id]], device=hidden.device)
    cache, ids, logps, targets = None, [], [], []
    for pos in range(length):
        kwargs = {"decoder_inputs_embeds" if mode == "B" and pos else "decoder_input_ids": previous}
        out = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), attention_mask=mask,
                    past_key_values=cache, use_cache=True, return_dict=True, **kwargs)
        cache = out.past_key_values
        logits = out.logits[0, -1, :len(allowed)].float().masked_fill(~allowed, -torch.inf)
        if mode == "C":
            token = logits.argmax()
        else:
            noise = -torch.empty_like(logits).exponential_(generator=rng).log()
            token = (logits + noise).argmax().detach()
        ids.append(token)
        if mode == "A":
            logps.append(logits.log_softmax(-1)[token])
        if mode == "B":
            soft = (logits + noise).softmax(-1)
            hard = F.one_hot(token, len(allowed)).float()
            y = hard + (soft - soft.detach())
            targets.append(y)
            # Match A's FP32 embedding lookup even inside BF16 student autocast.
            with torch.autocast(hidden.device.type, enabled=False):
                previous = (y.float() @ model.shared.weight[:len(allowed)]).reshape(1, 1, -1)
        else:
            previous = token.reshape(1, 1)
        if trace is not None:
            trace(pos, token.detach(), logits.detach().log_softmax(-1))
    return Trajectory(torch.stack(ids), torch.stack(logps).sum() if logps else None,
                      torch.stack(targets)[None] if targets else None)


def gaussian_surrogate(h, epsilon, cost_plus, cost_minus, mask):
    gradient = 4.75 * (cost_plus - cost_minus).detach() * epsilon * mask.unsqueeze(-1)
    return (gradient.detach() * h).sum(), gradient


class FluencyObjective(torch.nn.Module):
    def __init__(self, model, tokenizer, arm, mu0, s0, cadence=8, fluency_lambda=.05):
        super().__init__()
        if arm not in ARMS or s0 <= 0:
            raise ValueError("Invalid approved study configuration")
        self.model, self.tokenizer, self.arm = model, tokenizer, arm
        self.cadence, self.fluency_lambda = cadence, fluency_lambda
        self.register_buffer("mu0", torch.tensor(mu0, dtype=torch.float32))
        self.register_buffer("s0", torch.tensor(s0, dtype=torch.float32))
        allowed = torch.zeros(len(tokenizer), dtype=torch.bool, device=model.device)
        allowed[ordinary_ids(tokenizer, model.config.vocab_size, model.device)] = True
        self.register_buffer("allowed", allowed, persistent=False)
        model.requires_grad_(True).gradient_checkpointing_disable()
        if not (model.shared.weight is model.lm_head.weight is model.encoder.embed_tokens.weight is model.decoder.embed_tokens.weight):
            raise ValueError("Original pretrained student weight sharing must be retained")

    @property
    def encoder(self):
        return self.model.encoder

    def native(self, batch):
        out = self.model(input_ids=batch["corrupt"], attention_mask=batch["corrupt_mask"], labels=batch["labels"], use_cache=False)
        total = F.cross_entropy(out.logits.float().flatten(0, 1), batch["labels"].flatten(), ignore_index=-100, reduction="sum")
        loss, logged, _ = global_token_mean(total, batch["labels"].ne(-100).sum())
        return loss, logged

    def auxiliary(self, source, mask, update, scorer):
        device = source.device
        content = source_content(source[0], mask[0])
        calls, tokens = scorer.calls, scorer.tokens
        mode = self.arm[-1]
        with isolated_dropout(device, stream_seed(update, "auxiliary_encoder_dropout")):
            raw = self.encoder(input_ids=source, attention_mask=mask).last_hidden_state.float()
        h = (raw - self.mu0) / self.s0
        epsilon = torch.randn(h.shape, device=device, generator=generator(device, update, "gaussian")) * mask.unsqueeze(-1)
        trajectories, costs, values = [], [], []
        for sign in ([1, -1] if mode == "C" else [1]):
            noisy = self.mu0 + self.s0 * (0.95 * h + sign * .10 * epsilon)
            noisy = torch.where(mask.unsqueeze(-1).bool(), noisy, raw)
            with isolated_dropout(device, stream_seed(update, "decoder_dropout")), torch.set_grad_enabled(torch.is_grad_enabled() and mode != "C"):
                trajectory = decode(self.model, noisy, mask, len(content), self.allowed, mode,
                                    generator(device, update, "categorical_gumbel"))
                cost, anchor, value = scorer.pair(content, trajectory.ids.tolist(), trajectory.targets)
            trajectories.append(trajectory)
            costs.append(cost)
            values.append(value)
        if mode == "A":
            surrogate = costs[0].detach() * trajectories[0].log_prob_sum
        elif mode == "B":
            surrogate = costs[0]
        else:
            surrogate, injected = gaussian_surrogate(h, epsilon, costs[0], costs[1], mask)
        cost = torch.stack(costs).mean().detach()
        result = {"auxiliary": surrogate, "cost": cost, "active_hinge": torch.stack(costs).gt(0).float().mean(),
            "source_nll": anchor, "candidate_nll": torch.stack(values).mean().detach(),
            "nll_difference": torch.stack(values).mean().detach() - anchor,
            "source_content_ids": content, "candidate_ids": [t.ids.detach().tolist() for t in trajectories],
            "content_length": torch.tensor(len(content), device=device),
            "teacher_evaluations": torch.tensor(scorer.calls - calls, device=device),
            "teacher_tokens": torch.tensor(scorer.tokens - tokens, device=device),
            "policy_decoder_steps": torch.tensor(len(content) * len(trajectories), device=device),
            "raw_rms": raw.detach()[mask.bool()].square().mean().sqrt(),
            "normalized_rms": h.detach()[mask.bool()].square().mean().sqrt(),
            "noise_std": (.10 * epsilon.detach()[mask.bool()]).std(unbiased=False)}
        if mode == "C":
            result.update(cost_plus=costs[0], cost_minus=costs[1], injected_gradient_norm=injected.norm())
        return result

    def forward(self, batch, update, scorer):
        native, logged = self.native(batch)
        result = {"loss": native, "native": native, "native_ce": logged}
        if update % self.cadence == 0:
            parent = torch.randint(len(batch["clean"]), (), generator=generator(batch["clean"].device, update, "parent"), device=batch["clean"].device).item()
            auxiliary = self.auxiliary(batch["clean"][parent:parent + 1], batch["clean_mask"][parent:parent + 1], update, scorer)
            result.update(auxiliary, parent_id=batch["example_ids"][parent])
            result["loss"] = native + self.cadence * self.fluency_lambda * auxiliary["auxiliary"]
        return result

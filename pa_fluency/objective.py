"""Three explicit objectives; no SIGReg or change to ordinary student dropout."""
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

from t5_adaptation.common import world_size
from t5_adaptation.objectives import global_token_mean


ARMS = ("PA-R", "PA-SG", "PA-E2E")


def perturb(hidden, mask, std, sigma, *, generator=None):
    """Equivalent to normalize/add noise/restore; all scaling stays FP32."""
    if sigma == 0:
        return hidden.float()
    noise = torch.randn(hidden.shape, device=hidden.device, dtype=torch.float32, generator=generator)
    return hidden.float() + noise * (float(std) * sigma) * mask.unsqueeze(-1)


def ordinary_ids(tokenizer, model_vocab_size, device):
    special = set(tokenizer.all_special_ids)
    valid = [i for i in range(len(tokenizer)) if i not in special]
    if not valid or max(valid) >= model_vocab_size:
        raise ValueError("Tokenizer does not match the original model vocabulary")
    return torch.tensor(valid, dtype=torch.long, device=device)


def insert_content(source, target, target_to_source):
    """Only masked source positions can change; structural targets are ignored."""
    result = source.clone()
    content = target_to_source.ge(0)
    positions = target_to_source[content]
    if len(positions) != len(positions.unique()) or (positions >= len(source)).any():
        raise ValueError("Invalid source span map")
    result[positions] = target[content]
    return result


def serialize_source(ids, tokenizer):
    # Retain every document separator as a literal special-token marker, using
    # exactly the same deterministic decoding for the source and completion.
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


@dataclass
class Trajectory:
    tokens: torch.Tensor
    log_prob_sum: torch.Tensor
    log_probs: torch.Tensor
    probabilities: torch.Tensor


def sample_spans(model, hidden, attention_mask, template, target_to_source, allowed, *, trace=None):
    """Single parent's direct on-policy graph, including differentiable KV caches.

    Gold content is never fed to the decoder. Structural tokens have policy
    probability one. All content probabilities use the constrained vocabulary.
    """
    if hidden.shape[0] != 1 or template.ndim != 1:
        raise ValueError("The registered policy samples one parent per rank")
    previous = torch.tensor([[model.config.decoder_start_token_id]], device=hidden.device)
    cache, tokens, log_probs, probabilities = None, [], [], []
    for j in range(len(template)):
        if template[j].item() == -100:
            break
        output = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                       attention_mask=attention_mask, decoder_input_ids=previous,
                       past_key_values=cache, use_cache=True, return_dict=True)
        cache = output.past_key_values  # Intentionally never detach.
        if target_to_source[j] >= 0:
            logp = F.log_softmax(output.logits[0, -1, allowed].float(), dim=-1)
            sampling_probs = logp.exp()
            index = torch.multinomial(sampling_probs.detach(), 1).squeeze(0)
            token = allowed[index].detach()
            log_probs.append(logp[index])
            probabilities.append(sampling_probs[index].detach())
            if trace is not None:
                trace(j, torch.stack(tokens) if tokens else template[:0], allowed, sampling_probs.detach(), token)
        else:
            token = template[j].detach()
        tokens.append(token)
        previous = token.reshape(1, 1)
    if not log_probs:
        raise ValueError("Selected parent has no eligible masked content")
    values = torch.stack(log_probs)
    return Trajectory(torch.stack(tokens), values.sum(), values, torch.stack(probabilities))


def fluency_cost(source_nll, candidate_nll, delta=0.0):
    if not torch.isfinite(source_nll).all() or not torch.isfinite(candidate_nll).all():
        raise FloatingPointError("Unscorable source/completion pair")
    return (candidate_nll - source_nll - delta).clamp_min(0).detach()


def score_function(cost, previous_baseline, log_prob_sum):
    return (cost - previous_baseline).detach() * log_prob_sum


class FluencyObjective(torch.nn.Module):
    def __init__(self, model, tokenizer, arm, mu0, s0, *, sigma=0.1, alpha=1.0,
                 fluency_lambda=0.05, cadence=8, delta=0.0):
        super().__init__()
        if arm not in ARMS or s0 <= 0:
            raise ValueError("Invalid arm/calibration")
        self.model, self.tokenizer, self.arm = model, tokenizer, arm
        self.sigma, self.alpha, self.cadence, self.delta = sigma, alpha, cadence, delta
        self.fluency_lambda = 0.0 if arm == "PA-R" else fluency_lambda
        self.register_buffer("mu0", torch.tensor(mu0, dtype=torch.float32))
        self.register_buffer("s0", torch.tensor(s0, dtype=torch.float32))
        self.register_buffer("baseline", torch.zeros((), dtype=torch.float32))
        self.register_buffer("allowed", ordinary_ids(tokenizer, model.config.vocab_size, model.device), persistent=False)
        self.model.requires_grad_(True)
        self.model.gradient_checkpointing_disable()
        if model.shared.weight is not model.lm_head.weight or model.shared.weight is not model.encoder.embed_tokens.weight:
            raise ValueError("Preserve the original tied input/output embeddings")

    @property
    def encoder(self):
        return self.model.encoder

    def span_loss(self, hidden, mask, labels):
        output = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                            attention_mask=mask, labels=labels, use_cache=False)
        total = F.cross_entropy(output.logits.float().flatten(0, 1), labels.flatten(),
                                ignore_index=-100, reduction="sum")
        return global_token_mean(total, labels.ne(-100).sum())

    def forward(self, batch, update=1, scorer=None):
        hidden = self.encoder(input_ids=batch["corrupt"], attention_mask=batch["corrupt_mask"]).last_hidden_state
        native, native_logged, _ = self.span_loss(hidden, batch["corrupt_mask"], batch["labels"])
        loss = native
        result = {"native": native, "native_ce": native_logged, "loss": loss}
        if self.alpha == 0 and self.fluency_lambda == 0:
            return result
        parent = torch.randint(len(hidden), (), device=hidden.device).item()
        h = hidden[parent:parent + 1]
        mask = batch["corrupt_mask"][parent:parent + 1]
        noisy = perturb(h, mask, self.s0.item(), self.sigma)
        labels = batch["labels"][parent:parent + 1]
        noisy_ce, noisy_logged, _ = self.span_loss(noisy, mask, labels)
        loss = loss + self.alpha * noisy_ce
        raw = h.detach().float()[mask.bool()]
        actual_noise = (noisy.detach() - h.detach().float())[mask.bool()]
        result.update(noisy=noisy_ce, noisy_ce=noisy_logged, parent_id=batch["example_ids"][parent].detach(),
                      raw_rms=raw.square().mean().sqrt(), raw_std=raw.std(unbiased=False),
                      noise_std=actual_noise.std(unbiased=False),
                      noise_to_signal=actual_noise.square().mean().sqrt() / raw.square().mean().sqrt(),
                      noisy_target_tokens=labels.ne(-100).sum(), auxiliary_updates=torch.zeros((), device=h.device),
                      sampled_tokens=torch.zeros((), device=h.device), teacher_evaluations=torch.zeros((), device=h.device),
                      teacher_tokens=torch.zeros((), device=h.device), policy_decoder_steps=torch.zeros((), device=h.device))
        if self.fluency_lambda and update % self.cadence == 0:
            if scorer is None:
                raise ValueError("A frozen training scorer is required on policy updates")
            policy_hidden = noisy.detach() if self.arm == "PA-SG" else noisy
            mapping = batch["target_to_source"][parent]
            trajectory = sample_spans(self.model, policy_hidden, mask, labels[0], mapping, self.allowed)
            length = batch["source_lengths"][parent].item()
            source = batch["source"][parent, :length]
            complete = insert_content(source, trajectory.tokens, mapping[:len(trajectory.tokens)])
            scores, counts = scorer.score([serialize_source(source.tolist(), self.tokenizer),
                                          serialize_source(complete.tolist(), self.tokenizer)])
            cost = fluency_cost(scores[0], scores[1], self.delta)
            baseline = self.baseline.detach().clone()
            pg = score_function(cost, baseline, trajectory.log_prob_sum)
            loss = loss + self.cadence * self.fluency_lambda * pg
            result.update(pg=pg, cost=cost, active_hinge=(cost > 0).float(),
                          nll_difference=scores[1] - scores[0], source_nll=scores[0], candidate_nll=scores[1],
                          baseline_used=baseline, log_prob_sum=trajectory.log_prob_sum.detach(),
                          sampled_tokens=torch.tensor(len(trajectory.log_probs), device=h.device),
                          policy_decoder_steps=torch.tensor(len(trajectory.tokens), device=h.device),
                          teacher_evaluations=torch.tensor(2, device=h.device),
                          teacher_tokens=torch.tensor(sum(counts), device=h.device),
                          auxiliary_updates=torch.ones((), device=h.device))
        result["loss"] = loss
        return result

    @torch.no_grad()
    def update_baseline(self, cost):
        # Called only after the current surrogate has been constructed/backwarded.
        value = cost.detach().clone()
        if dist.is_initialized():
            dist.all_reduce(value)
            value /= world_size()
        self.baseline.mul_(0.95).add_(value, alpha=0.05)

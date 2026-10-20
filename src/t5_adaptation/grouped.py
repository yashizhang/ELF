"""Conditional sequence-level SIGReg, with one complete parent group per rank.

The Epps–Pulley quadrature follows LeJEPA c293d291's
lejepa/univariate/epps_pulley.py. Unlike its distributed implementation, this
estimator never reduces characteristic functions across independent parents.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .corruption import SpanCollator, example_rng
from .objectives import global_token_mean


def projected_sigreg(y):
    """One group's [samples, projections] statistic; no moment fitting."""
    if y.ndim != 2 or y.shape[0] < 2:
        raise ValueError("Expected a complete [views, directions] parent group")
    with torch.autocast(device_type=y.device.type, enabled=False):
        y = y.float()
        q = torch.linspace(0, 3, 17, device=y.device, dtype=torch.float32)
        phi = torch.exp(-q.square() / 2)
        weights = torch.full_like(q, 2 * 3 / 16)
        weights[[0, -1]] = 3 / 16
        weights = weights * phi
        phase = y.unsqueeze(-1) * q
        discrepancy = (phase.cos().mean(0) - phi).square() + phase.sin().mean(0).square()
        return y.shape[0] * (discrepancy @ weights).mean()


def residuals(states, eligible, t, mu0, sigma0, scale=2.0):
    """The single realized clean row remains differentiable and shared."""
    with torch.autocast(device_type=states.device.type, enabled=False):
        t = torch.as_tensor(t, dtype=torch.float32, device=states.device)
        if not 0 < t.item() < 1 or sigma0 <= 0 or not eligible.any():
            raise ValueError("Invalid time, normalization, or empty parent coordinates")
        z = (states.float()[:, eligible] - mu0) / sigma0
        return ((z[1:] - t * z[:1]) / ((1 - t) * scale)).flatten(1)


def unit_directions(dimension, slices, generator, device):
    with torch.autocast(device_type=device.type, enabled=False):
        directions = torch.randn(dimension, slices, generator=generator, device=device, dtype=torch.float32)
        return directions / directions.norm(dim=0, keepdim=True)


def auxiliary_rows(clean, attention, tokenizer, t, rng, views=32):
    """Independent Bernoulli masks, preserving all original coordinates."""
    clean = np.asarray(clean, dtype=np.int64)
    attention = np.asarray(attention, dtype=np.int64)
    eligible = (attention != 0) & ~np.isin(clean, tokenizer.all_special_ids)
    if not eligible.any():
        raise ValueError("Uniformly selected parent has no ordinary tokens; do not resample")
    masks = (rng.uniform(size=(views, len(clean))) < np.float32(1 - t)) & eligible
    rows = np.broadcast_to(clean, (views + 1, len(clean))).copy()
    rows[1:][masks] = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    valid_masks = masks[:, eligible]
    return {"aux_input": torch.from_numpy(rows),
            "aux_attention": torch.from_numpy(np.broadcast_to(attention, rows.shape).copy()),
            "aux_eligible": torch.from_numpy(eligible), "aux_masks": torch.from_numpy(masks),
            "aux_t": torch.tensor(t, dtype=torch.float32),
            "aux_mask_summary": torch.tensor([valid_masks.mean(), 1 - len(np.unique(valid_masks, axis=0)) / views,
                                               (~valid_masks.any(-1)).mean(), valid_masks.all(-1).mean()], dtype=torch.float32)}


@dataclass
class ConditionalCollator:
    """Native span corruption is unchanged; auxiliary RNGs are stateless.

The first reconstruction example ID uniquely keys (update, rank). Separate
named streams isolate parent/time/masks/projections from model/dropout RNG.
The unchanged data cursor and config therefore checkpoint all auxiliary RNGs.
"""
    tokenizer: object
    cfg: dict

    def __call__(self, examples):
        cfg = self.cfg
        batch = SpanCollator(self.tokenizer, cfg["corruption_seed"], cfg["sampling_seed"],
                             cfg["sigreg_samples_per_rank"], cfg["noise_density"],
                             cfg["mean_noise_span_length"])(examples)
        key = int(batch["example_ids"][0])
        parent = int(example_rng(cfg["sampling_seed"], key, "conditional-parent").randint(len(examples)))
        u = np.float32(example_rng(cfg["sampling_seed"], key, "conditional-time").uniform())
        eps = np.float32(cfg["aux_time_eps"])
        t = eps + (np.float32(1) - np.float32(2) * eps) * u
        batch.update(auxiliary_rows(batch["clean"][parent].numpy(), batch["clean_mask"][parent].numpy(),
                                    self.tokenizer, np.float32(t),
                                    example_rng(cfg["corruption_seed"], key, "conditional-masks"),
                                    cfg["aux_views"]))
        batch["aux_parent_id"] = batch["example_ids"][parent].clone()
        batch["aux_parent_index"] = torch.tensor(parent)
        batch["aux_u"] = torch.tensor(u)
        batch["aux_projection_seed"] = torch.tensor(int(example_rng(
            cfg["projection_seed"], key, "conditional-projections").randint(0, 2**32)))
        batch["eligible_per_example"] = torch.tensor([
            np.count_nonzero(~np.isin(e["input_ids"], self.tokenizer.all_special_ids)) for e in examples])
        return batch


class ConditionalObjective(torch.nn.Module):
    def __init__(self, model, cfg, mu0, sigma0):
        super().__init__()
        if cfg["arm"] not in ("G1", "G2", "G3") or sigma0 <= 0:
            raise ValueError("Invalid conditional arm or fixed calibration")
        self.model, self.arm = model, cfg["arm"]
        self.beta, self.slices = cfg["beta"], cfg["sigreg_slices"]
        self.register_buffer("mu0", torch.tensor(mu0, dtype=torch.float32))
        self.register_buffer("s0", torch.tensor(sigma0, dtype=torch.float32))
        if cfg["activation_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        for parameter in model.parameters():
            parameter.requires_grad_(True)

    @property
    def encoder(self):
        return self.model.get_encoder()

    def native_ce(self, batch):
        output = self.model(input_ids=batch["corrupt"], attention_mask=batch["corrupt_mask"],
                            labels=batch["labels"], use_cache=False)
        ce_sum = F.cross_entropy(output.logits.float().flatten(0, 1), batch["labels"].flatten(),
                                 ignore_index=-100, reduction="sum")
        return global_token_mean(ce_sum, batch["labels"].ne(-100).sum())

    def forward(self, batch):
        # Both forwards retain normal T5 train mode and its ordinary dropout.
        task, task_global, count = self.native_ce(batch)
        states = self.encoder(input_ids=batch["aux_input"],
                              attention_mask=batch["aux_attention"]).last_hidden_state
        with torch.autocast(device_type=states.device.type, enabled=False):
            r = residuals(states, batch["aux_eligible"], batch["aux_t"], self.mu0, self.s0)
            generator = torch.Generator(device=states.device).manual_seed(int(batch["aux_projection_seed"]))
            directions = unit_directions(r.shape[1], self.slices, generator, states.device)
            projected = r @ directions
            sigreg = projected_sigreg(projected)
        return {"loss": task + self.beta * sigreg, "task": task, "task_global": task_global,
                "sigreg": sigreg, "valid_task_tokens": count,
                "projected_mean": projected.detach().mean(),
                "projected_variance": projected.detach().var(unbiased=False)}

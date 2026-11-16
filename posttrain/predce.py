"""Differentiable decoding and DDP-global token reduction for the fixed pilot.

Inference continues to use the retained no-grad/argmax helper unchanged.
"""

import torch
import torch.nn.functional as F


def decoding_logits(h_pred, elf, config, sc_scale, *, deterministic=False):
    """Use the full shared ELF in decoding mode, preserving the latent graph."""
    batch_size = h_pred.shape[0]
    t_decode = h_pred.new_ones((batch_size,))
    if config.num_self_cond_cfg_tokens > 0:
        if sc_scale is None:
            raise ValueError("The retained learned SC-CFG scale is required")
        if not isinstance(sc_scale, torch.Tensor):
            sc_scale = h_pred.new_full((batch_size,), float(sc_scale))
        else:
            sc_scale = sc_scale.to(device=h_pred.device, dtype=h_pred.dtype)
            if sc_scale.ndim == 0:
                sc_scale = sc_scale.expand(batch_size)
        if sc_scale.shape != (batch_size,):
            raise ValueError("Expected one learned SC-CFG scale per latent row")
    else:
        sc_scale = None
    z_decode = (torch.cat([h_pred, torch.zeros_like(h_pred)], dim=-1)
                if config.self_cond_prob > 0 else h_pred)
    use_bf16 = bool(getattr(config, "use_bf16", True)) and h_pred.is_cuda
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        _, logits = elf(
            z_decode, t_decode, deterministic=deterministic,
            self_cond_cfg_scale=sc_scale, decoder_step_active=True,
        )
    if logits is None:
        raise RuntimeError("ELF decoding mode did not return vocabulary logits")
    return logits


def select_denoiser_rows(decoder_step_active, generator, max_rows=4):
    """Uniform sampling without replacement using only the auxiliary CPU RNG."""
    if generator is None or generator.device.type != "cpu":
        raise ValueError("An independent, checkpointed CPU auxiliary generator is required")
    eligible = torch.nonzero(decoder_step_active.detach().cpu() == 0).flatten()
    order = torch.randperm(eligible.numel(), generator=generator)
    selected = eligible[order[:max_rows]]
    return selected.to(device=decoder_step_active.device)


def masked_token_nll(logits, input_ids, loss_mask):
    """FP32 stable CE sum; the caller supplies the original native validity mask."""
    if logits.shape[:2] != input_ids.shape or input_ids.shape != loss_mask.shape:
        raise ValueError("Logits, original token IDs and native mask must align")
    log_probs = F.log_softmax(logits.float(), dim=-1)
    per_token = -log_probs.gather(-1, input_ids.long().unsqueeze(-1)).squeeze(-1)
    return (per_token * loss_mask.float()).sum(), loss_mask.float().sum()


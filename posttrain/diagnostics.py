"""Fixed EMA recoverability diagnostics, separate from unconditional generation."""
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from utils.encoder_utils import encode_text
from utils.sampling_utils import add_noise, net_out_to_v_x
from .common import isolated_rng, rank, world, atomic_json, file_hash, state_hash
from .data import diagnostic_batches
from .objective import decoder_logits


def token_totals(logits, targets, mask):
    log_probs = F.log_softmax(logits.float(), -1)
    ce = -log_probs.gather(-1, targets[..., None]).squeeze(-1)
    return torch.stack([(ce * mask).sum().double(),
                        ((logits.argmax(-1) == targets) * mask).sum().double(), mask.sum().double()])


@torch.no_grad()
def measure(pilot, directory):
    cfg, model, device = pilot.cfg, pilot.elf, pilot.device
    path = Path(directory) / f'diagnostics_{pilot.update:06d}.json'
    live = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(pilot.ema, strict=True)
    model.eval()
    times = pilot.plan['diagnostics']['times']
    # Rows: clean decoder, native noisy decoder, then denoiser/predicted decoder per t.
    totals = torch.zeros(2 + 2 * len(times), 3, device=device, dtype=torch.float64)
    seeds, row_ids = [], []
    try:
        for batch_index, (rows, batch) in enumerate(diagnostic_batches(pilot.root, cfg, rank(), world())):
            row_ids.extend(rows)
            ids = batch['input_ids'].to(device).long()
            mask = batch['attention_mask'].to(device).float()
            encoder_mask = batch['encoder_attention_mask'].to(device).float()
            clean = encode_text(ids, encoder_mask, pilot.encoder, 0., .2, use_bf16=True).float()
            scales = torch.ones(len(rows), device=device)
            totals[0] += token_totals(decoder_logits(model, clean, scales, cfg, True), ids, mask)
            seed = 770001 + rank() * 1_000_003 + batch_index * 101
            seeds.append(seed)
            with isolated_rng(seed):
                noise = torch.randn_like(clean) * cfg.decoder_noise_scale
                lambdas = (torch.randn(clean.shape[0] * 1024, device=device) * cfg.decoder_p_std
                           + cfg.decoder_p_mean).sigmoid().view(clean.shape[0], 1024, 1)
                decoder_z = lambdas * clean + (1 - lambdas) * noise
            totals[1] += token_totals(decoder_logits(model, decoder_z, scales, cfg, True), ids, mask)
            for index, value in enumerate(times):
                with isolated_rng(seed + index + 1):
                    t = torch.full((len(rows),), value, device=device)
                    noise = torch.randn_like(clean)
                    z = add_noise(clean, noise, t, cfg)
                    use_sc = (torch.rand(len(rows), 1, 1, device=device) < cfg.self_cond_prob).float()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        preliminary = model(torch.cat([z, torch.zeros_like(z)], -1), t,
                                            deterministic=True, self_cond_cfg_scale=scales)[0]
                        predicted = model(torch.cat([z, preliminary * use_sc], -1), t,
                                          deterministic=True, self_cond_cfg_scale=scales)[0]
                    velocity, _ = net_out_to_v_x(predicted, z, t, cfg.t_eps)
                    target = (clean - z) / (1 - t[:, None, None]).clamp_min(cfg.t_eps)
                    per_token = (velocity - target).square().mean(-1)
                    totals[2 + 2 * index, 0] += (per_token * mask).sum().double()
                    totals[2 + 2 * index, 2] += mask.sum().double()
                    totals[3 + 2 * index] += token_totals(decoder_logits(model, predicted, scales, cfg, True), ids, mask)
        local_means = totals[:, 0] / totals[:, 2].clamp_min(1)
        dist.all_reduce(local_means)
        local_means /= world()
        dist.all_reduce(totals)
        metadata = [None] * world()
        dist.all_gather_object(metadata, {'rank': rank(), 'row_ids': row_ids, 'seeds': seeds})
        def scores(i):
            return {'ce': (totals[i, 0] / totals[i, 2].clamp_min(1)).item(),
                    'accuracy': (totals[i, 1] / totals[i, 2].clamp_min(1)).item(),
                    'valid_tokens': int(totals[i, 2].item()), 'native_rank_mean_loss': local_means[i].item()}
        result = {'identity': pilot.identity, 'update': pilot.update, 'weights': 'EMA',
            'ema_hash': state_hash(pilot.ema) if rank() == 0 else None,
            'diagnostic_rows': 512, 'scope': 'post-training-disjoint forward-corruption recoverability',
            'settings': pilot.plan['diagnostics'], 'native_noisy_decoder': scores(1),
            'clean_latent_decoder': scores(0), 'per_time': [], 'randomness': metadata,
            'data_plan_sha256': file_hash(pilot.root / 'DATA_PLAN.json')}
        for index, value in enumerate(times):
            result['per_time'].append({'t': value,
                'native_denoiser_loss': local_means[2 + 2 * index].item(),
                'predicted_latent_decoder': scores(3 + 2 * index)})
        if rank() == 0:
            atomic_json(path, result)
    finally:
        model.load_state_dict(live, strict=True)
        model.train()
    return path

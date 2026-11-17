"""Instrument the retained sampler without changing its numerical operations."""
import contextlib
import hashlib
import pickle
import random
from unittest.mock import patch

import numpy as np
import torch
from configs.config import SamplingConfig
from guidance_sweep.run import load_model
from guidance_sweep.common import rng_hash
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch, mask_after_eos
from utils.sampling_utils import get_sampling_steps
from .common import CELLS, reset_rng, tensor_hash


def all_rng_hash(generator):
    return rng_hash(generator) | {
        'python': hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
        'numpy': hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
    }


class Recorder:
    def __init__(self, model, scale, audit):
        self.model, self.scale, self.audit = model, scale, audit
        self.original_randn = torch.randn
        self.denoising_calls = self.decoder_calls = 0
        self.flags = []
        self.modes = []

    def __call__(self, x, t, **kwargs):
        decode = kwargs.get('decoder_step_active') is True
        self.denoising_calls += not decode
        self.decoder_calls += decode
        if self.audit:
            sc = kwargs.get('self_cond_cfg_scale')
            assert sc is not None and x.shape[-1] == 1024
            flags = [torch.isfinite(x).all(), torch.isfinite(t).all(), (sc == self.scale).all()]
            if decode:
                flags += [(t == 1).all(), (x[..., 512:] == 0).all()]
            self.flags.extend(flags)
            self.modes.append('decoder' if decode else 'denoiser')
        # Sampling noise is drawn outside the model. Cold Torch compilation may
        # construct fake/example tensors with randn inside this call; recording
        # those as SDE draws creates a false failure and can perturb tracing.
        with patch.object(torch, 'randn', self.original_randn) if self.audit else contextlib.nullcontext():
            result = self.model(x, t, **kwargs)
        if self.audit:
            self.flags.extend(torch.isfinite(v).all() for v in result if v is not None)
        return result


@torch.no_grad()
def sample_batch(model, cfg, tokenizer, cell, scale, generator, batch_size, audit=True):
    n, method, gamma = CELLS[cell]
    recorder = Recorder(model, scale, audit)
    trace = {'batch_size': batch_size, 'rng_before': all_rng_hash(generator)} if audit else {}
    draws = []
    original_randn = torch.randn

    def draw(*args, **kwargs):
        # A draw's complete RNG state + shape/dtype/device identifies the SDE noise
        # without copying all noise tensors to the CPU on every denoising step.
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) else args
        draws.append({'shape': list(shape), 'dtype': str(kwargs.get('dtype', torch.float32)),
                      'device': str(kwargs.get('device', 'cpu')), 'rng': all_rng_hash(generator)})
        return original_randn(*args, **kwargs)

    with patch.object(torch, 'randn', draw) if audit else contextlib.nullcontext():
        times = get_sampling_steps(n, 'logit_normal', cfg.denoiser_p_mean, cfg.denoiser_p_std,
                                   device=torch.device('cuda'), dtype=torch.float32)
        z = torch.randn((batch_size, cfg.max_length, 512), dtype=torch.float32, device='cuda') * cfg.denoiser_noise_scale
        if audit:
            trace.update(time_grid_sha256=tensor_hash(times), initial_latent_sha256=tensor_hash(z))
        latent = _generate_samples_single_batch(recorder, generator, z, times, None, None, cfg,
                     SamplingConfig(sampling_method=method, sde_gamma=gamma), 1., scale)
        ids = _dlm_decode_batch(latent, recorder, 1., cfg, scale)
    ids = mask_after_eos(ids, tokenizer.eos_token_id, tokenizer.pad_token_id)
    assert recorder.denoising_calls == n and recorder.decoder_calls == 1
    counts = {'denoising_forwards_per_batch': recorder.denoising_calls,
              'decoder_forwards_per_batch': recorder.decoder_calls,
              'total_forwards_per_batch': recorder.denoising_calls + recorder.decoder_calls}
    if audit:
        finite = torch.stack(recorder.flags + [torch.isfinite(latent).all()]).all().item()
        schedule = times.cpu().tolist()
        raw_alphas = [1 - gamma * (b - a) for a, b in zip(schedule[:-2], schedule[1:-1])] if method == 'sde' else []
        trace.update(rng_after=all_rng_hash(generator), random_draws=draws,
                     model_call_counts=counts, modes=recorder.modes, finite_and_scale_checks=bool(finite),
                     time_grid=schedule, sde_alpha_clipped_count=sum(v < 0 or v > 1 for v in raw_alphas),
                     sde_noise_draw_count=max(len(draws) - 2, 0))
        assert len(schedule) == n + 1 and schedule[0] == 0 and schedule[-1] == 1
        assert trace['sde_noise_draw_count'] == (n - 1 if method == 'sde' else 0)
    return latent, ids, trace, counts


def stream_only(trace):
    return {k: trace[k] for k in ['batch_size', 'rng_before', 'rng_after', 'random_draws',
                                 'time_grid_sha256', 'initial_latent_sha256', 'time_grid']}


def texts_from_ids(ids, tokenizer):
    return [tokenizer.decode(row, skip_special_tokens=True) for row in ids.cpu().tolist()]

"""Model/compiler-private draws must not be reported as sampler noise."""
from types import SimpleNamespace
from unittest.mock import patch

import torch

from configs.config import SamplingConfig
from pivot_eval.runtime import Recorder
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch
from utils.sampling_utils import get_sampling_steps


class MetaDrawModel:
    def __call__(self, z, t, **kwargs):
        # Fake/example allocation representative of compiler activity. It has no
        # numerical/RNG effect on this deterministic model's returned tensors.
        torch.randn(3, device='meta')
        prediction = z[..., :512] * .1 + z[..., 512:] * .1
        logits = torch.zeros(*z.shape[:2], 8)
        logits[..., 1] = 1
        return prediction, logits if kwargs.get('decoder_step_active') else None


def test_recorder_excludes_model_private_draws_without_changing_samples_or_rng():
    cfg = SimpleNamespace(t_eps=.05, self_cond_prob=.5, num_self_cond_cfg_tokens=4,
                          denoiser_noise_scale=2., use_bf16=False)
    for method in ['ode', 'sde']:
        results = []
        for instrument in [False, True]:
            torch.manual_seed(190401)
            generator = torch.Generator().manual_seed(190402)
            model = MetaDrawModel()
            recorder = Recorder(model, 3., True) if instrument else model
            original = torch.randn
            calls = []
            def draw(*args, **kwargs):
                calls.append(str(kwargs.get('device') or 'cpu'))
                return original(*args, **kwargs)
            with patch.object(torch, 'randn', draw):
                times = get_sampling_steps(4, 'logit_normal', -1.5, .8)
                z = torch.randn(2, 4, 512) * 2
                latent = _generate_samples_single_batch(recorder, generator, z, times, None, None,
                    cfg, SamplingConfig(sampling_method=method, sde_gamma=1.5), 1., 3.)
                ids = _dlm_decode_batch(latent, recorder, 1., cfg, 3.)
            if instrument:
                assert calls == ['cpu'] * (2 + (3 if method == 'sde' else 0))
                assert recorder.denoising_calls == 4 and recorder.decoder_calls == 1
            else:
                assert calls.count('meta') == 5
            results.append((latent, ids, torch.get_rng_state(), generator.get_state()))
        assert all(torch.equal(a, b) for a, b in zip(*results))

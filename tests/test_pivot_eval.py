"""Protect the registered selection and actual retained low-N execution contract."""
from types import SimpleNamespace
import unittest

import torch
from configs.config import SamplingConfig
from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch, mask_after_eos
from utils.sampling_utils import get_sampling_steps
from pivot_eval.common import SCALES, select, reset_rng


class ContractTests(unittest.TestCase):
    def rows(self):
        return [{'sc_cfg': s, 'gen_ppl': 30 + s, 'entropy': 5.3, 'repeated_4gram_fraction': .04} for s in SCALES]

    def test_band_precedes_global_ppl_and_dominance(self):
        rows = self.rows()
        rows[0].update(gen_ppl=20, entropy=5.20, repeated_4gram_fraction=.02)
        rows[1].update(gen_ppl=10, entropy=5.21, repeated_4gram_fraction=.01)
        selected = select(rows)
        self.assertEqual([r['sc_cfg'] for r in selected['selected']], [3, .5])
        self.assertNotIn(.5, selected['nondominated_scales'])

    def test_nearest_boundary_and_tie_break(self):
        rows = self.rows()
        rows[0].update(gen_ppl=20, entropy=5.09)
        rows[1].update(gen_ppl=20, entropy=5.09, repeated_4gram_fraction=.02)
        self.assertEqual(select(rows)['selected'][1]['sc_cfg'], 1.)
        rows[4].update(gen_ppl=10, entropy=5.15)
        self.assertEqual(len(select(rows)['selected']), 1)

    def test_native_low_n_calls_guidance_eos_replay(self):
        cfg = SimpleNamespace(t_eps=.05, self_cond_prob=.5, num_self_cond_cfg_tokens=4,
                              denoiser_noise_scale=2., use_bf16=False)
        class Model:
            def __init__(self):
                self.calls = []
            def __call__(self, z, t, **kwargs):
                self.calls.append((t.clone(), kwargs))
                self.asserted_scale = kwargs['self_cond_cfg_scale']
                x = z[..., :512] * .1 + z[..., 512:] * .1
                logits = torch.zeros(*z.shape[:2], 8)
                logits[..., 1] = 1
                return x, logits if kwargs.get('decoder_step_active') else None
        for n in [4, 8, 16]:
            for method in ['ode', 'sde']:
                histories = []
                for scale in [3., .5, 3.]:
                    generator = reset_rng(916001)
                    times = get_sampling_steps(n, 'logit_normal', -1.5, .8)
                    z = torch.randn(2, 4, 512) * 2
                    model = Model()
                    latent = _generate_samples_single_batch(model, generator, z, times, None, None, cfg,
                                 SamplingConfig(sampling_method=method, sde_gamma=1.5), 1., scale)
                    ids = _dlm_decode_batch(latent, model, 1., cfg, scale)
                    self.assertEqual(len(model.calls), n + 1)
                    self.assertEqual(sum(bool(k.get('decoder_step_active')) for _, k in model.calls), 1)
                    self.assertTrue(all(torch.equal(k['self_cond_cfg_scale'], torch.full((2,), scale)) for _, k in model.calls))
                    self.assertTrue(torch.equal(model.calls[-1][0], torch.ones(2)))
                    self.assertTrue(torch.isfinite(latent).all())
                    self.assertTrue(torch.equal(mask_after_eos(ids, 1, 0), torch.zeros_like(ids)))
                    histories.append(latent)
                self.assertTrue(torch.equal(histories[0], histories[2]))


if __name__ == '__main__':
    unittest.main()

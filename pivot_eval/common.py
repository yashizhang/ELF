"""Fixed protocol and selection, independent of measured outcomes."""
import math
from pathlib import Path

from guidance_sweep.common import summarize, score_texts, tensor_hash, reset_rng
from t5_adaptation.common import atomic_json, file_hash, object_hash, read_json

ARMS = ['ELF-Base', 'Saved-L2', 'Saved-L5', 'ELF-Continue', 'ELF-PredCE']
CELLS = {
    'ODE-4': (4, 'ode', 0.), 'ODE-8': (8, 'ode', 0.), 'ODE-16': (16, 'ode', 0.),
    'SDE-4': (4, 'sde', 1.5), 'SDE-8': (8, 'sde', 1.5), 'SDE-16': (16, 'sde', 1.5),
    'SDE-32': (32, 'sde', 1.5), 'SDE-64': (64, 'sde', 1.),
}
SCALES = [.5, 1., 1.5, 2., 3., 4., 5.]
METRICS = ['gen_ppl', 'entropy', 'repeated_4gram_fraction', 'empty_fraction',
           'duplicate_text_rate', 'gpt2_length_before', 'gpt2_length_after']
CONTRACT = {
    'version': 1, 'account': 'snow.research.er', 'primary_cell': 'ODE-8', 'cells': CELLS,
    'sc_cfg_grid': SCALES, 'ordinary_cfg': 1., 'latent_length': 1024,
    'time_schedule': 'logit_normal', 'P_mean': -1.5, 'P_std': .8, 'noise_scale': 2.,
    'conversion_floor': .05, 'learned_guidance_tokens': 4, 'final_decoder': True,
    'final_argmax': True, 'eos_mask': 'retained mask_after_eos', 'generation_precision': 'BF16 autocast; FP32 latent',
    'float32_matmul_precision': 'high', 'screen_count': 250, 'screen_seed': 10,
    'confirm_count_per_seed': 1000, 'confirm_seeds': [20, 21, 22],
    'rank_seed': 'seed + rank * 1000003', 'world_size': 8,
    'generation_layout': 'contiguous ceil(count/8) IDs per rank; local batches <=64; 250: [32]*7+[26]; 1000: [64,61] per rank',
    'evaluator': 'openai-community/gpt2-large@32b71b12589c2f8d625668d2335a01cac3249519',
    'scoring_precision': 'BF16 weights; FP32 token NLL; FP64 weighted sum',
    'scoring_batch': 64, 'scoring_cap': 1024, 'scorer': 'retained Metrics + guidance_sweep.common.score_texts',
    'selection': 'SC=3 plus min(distance to [5.10,5.20], GenPPL, repetition, SC); deduplicate; no refinement',
    'latency': {'warmup_repetitions': 5, 'timed_repetitions': 20, 'batch1_gpus': 1,
                'throughput_gpus': 8, 'throughput_batch_per_gpu': 8,
                'includes': 'random schedule, noise, denoising, final decoder forward, argmax, EOS mask; synchronized wall time',
                'excludes': 'model loading, compilation, tokenization, GPT2 scoring, encoder (not executed), audit hashing'},
}


def finite(row):
    return row.get('numerical_status', 'finite') == 'finite' and all(
        row.get(k) is not None and math.isfinite(row[k]) for k in ['gen_ppl', 'entropy', 'repeated_4gram_fraction'])


def band_distance(value):
    return max(5.10 - value, value - 5.20, 0.)


def nondominated(rows):
    valid = [r for r in rows if finite(r)]
    def dominates(a, b):
        x = (a['gen_ppl'], -a['entropy'], a['repeated_4gram_fraction'])
        y = (b['gen_ppl'], -b['entropy'], b['repeated_4gram_fraction'])
        return all(i <= j for i, j in zip(x, y)) and any(i < j for i, j in zip(x, y))
    return [r['sc_cfg'] for r in valid if not any(dominates(q, r) for q in valid)]


def select(rows):
    assert sorted(r['sc_cfg'] for r in rows) == SCALES
    chosen = [{'sc_cfg': 3., 'reason': 'Mandatory SC=3, including a recorded numerical failure.'}]
    valid = [r for r in rows if finite(r)]
    if valid:
        best = min(valid, key=lambda r: (band_distance(r['entropy']), r['gen_ppl'], r['repeated_4gram_fraction'], r['sc_cfg']))
        if best['sc_cfg'] != 3.:
            chosen.append({'sc_cfg': best['sc_cfg'], 'reason': 'Lowest GenPPL in band, or closest distance to band; repetition then SC break ties.',
                           'screen_metrics': {k: best.get(k) for k in METRICS}, 'band_distance': band_distance(best['entropy'])})
    return {'selected': chosen, 'nondominated_scales': nondominated(rows), 'screening_metrics': rows,
            'selection_limit': 2, 'confirm_seeds': [20, 21, 22]}


def freeze(root, arms):
    """Freeze an entire track before any arm of that track confirms."""
    root = Path(root)
    path = root / 'frozen-selections.json'
    if path.exists():
        result = read_json(path)
        assert set(result['arms']) == set(arms)
        for p, h in result['screening_hashes'].items():
            assert file_hash(p) == h
        return result
    from datetime import datetime, timezone
    selections, hashes = {}, {}
    for arm in arms:
        assert not (root / arm / 'confirmation').exists(), 'Freeze must precede any confirmation'
        assert read_json(root / arm / 'screening_completed.json')['state'] == 'completed'
        selections[arm] = {}
        for cell in CELLS:
            rows = []
            for scale in SCALES:
                p = root / arm / 'screening' / cell / f'sc_{scale:g}' / 'seed_10/metrics.json'
                row = read_json(p)
                assert row['requested_count'] == 250 and row['seed'] == 10
                hashes[str(p)] = file_hash(p)
                rows.append(row)
            selections[arm][cell] = select(rows)
    result = {'arms': selections, 'screening_hashes': hashes, 'contract_sha256': object_hash(CONTRACT),
              'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'confirmation_started': False}
    atomic_json(path, result)
    return result

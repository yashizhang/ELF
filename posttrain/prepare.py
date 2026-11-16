"""Verify retained inputs and pin the shared pilot before GPU work."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from modules.model import ELF_models
from t5_adaptation.common import directory_manifest
from .common import (ROOT, ARTIFACTS, SHARED, ACCOUNT, CELLS, SCALES, atomic_json,
                     read_json, file_hash, object_hash, state_hash, code_hashes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    assert not (root / 'POSTTRAIN_PLAN.json').exists(), 'The production contract is already frozen'
    retained = read_json('/home/toolkit/ELF/guidance_sweep/inputs.json')
    base = retained['arms']['A_measured_local']
    assert base['step'] == 95085 and base['latent_mean'] == 0 and base['latent_std'] == .2
    assert base['source']['revision'] == '146f84133c1389bfd4ef47f14ec7a955da22faa7'
    assert file_hash(base['checkpoint']) == base['checkpoint_sha256']
    assert file_hash(base['config']) == base['source']['files']['config.yml']
    payload = torch.load(base['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
    assert payload['step'] == 95085 and payload['epoch'] == 5
    assert state_hash(payload['ema_params1']) == base['ema_state_hash']
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in payload['ema_params1'].values())
    encoder_manifest = directory_manifest(base['encoder'])
    assert encoder_manifest['content_hash'] == base['encoder_hash']
    evaluator = retained['evaluator']
    assert directory_manifest(evaluator['path'])['content_hash'] == evaluator['content_hash']
    tokenizer = AutoTokenizer.from_pretrained(base['encoder'], local_files_only=True)
    assert len(tokenizer) == base['vocab_size'] == 32100 and tokenizer.pad_token_id == 0 and tokenizer.eos_token_id == 1
    native = yaml.safe_load(Path(base['config']).read_text())
    native.pop('save_last_freq', None)
    native.update(sampling_configs_path=None, encoder_model_name=base['encoder'],
                  tokenizer_name=base['encoder'], use_wandb=False, hf_repo_id=None, resume=None)
    model = ELF_models['ELF-B'](text_encoder_dim=512, max_length=1024, vocab_size=len(tokenizer),
        bottleneck_dim=128, num_time_tokens=4, num_self_cond_cfg_tokens=4, num_model_mode_tokens=4)
    model.load_state_dict(payload['ema_params1'], strict=True)
    assert state_hash(model.state_dict()) == base['ema_state_hash']
    print('Verified original released EMA, architecture, tokenizer, T5 and GPT-2 inputs', flush=True)
    inputs = {'ELF-Base': base, 'encoder_manifest': encoder_manifest, 'evaluator': evaluator,
              'retained_manifest': {'path': '/home/toolkit/ELF/guidance_sweep/inputs.json',
                                   'sha256': file_hash('/home/toolkit/ELF/guidance_sweep/inputs.json')}}
    oldroot = Path('/home/toolkit/ELF/artifacts/method_b_five_losses')
    for label, arm in [('Saved-L2', 'B-L2-SourceHinge'), ('Saved-L5', 'B-L5-BatchRatioHinge')]:
        audit_path = oldroot / 'report' / f'{arm}-elf-final.json'
        audit = read_json(audit_path)
        assert audit['step'] == 95090 and audit['status'] == 'passed'
        assert Path(audit['path']).is_file()
        spec = read_json(oldroot / arm / 'evaluation-inputs.json')['arms'][arm]
        assert spec['checkpoint_sha256'] == audit['sha256'] and spec['ema_state_hash'] == audit['ema_hash']
        inputs[label] = spec | {'retained_audit_path': str(audit_path), 'retained_audit_sha256': file_hash(audit_path)}
    manifest = read_json(SHARED / 'owt_manifest.json')
    assert manifest['status'] == 'complete' and manifest['examples'] == 9737184 and manifest['max_length'] == 1024
    from datasets import load_from_disk
    dataset = load_from_disk(str(SHARED / 'owt'))
    assert len(dataset) == manifest['examples']
    print('Verifying all retained OWT Arrow files against the original manifest', flush=True)
    for name, expected in manifest['files'].items():
        assert file_hash(SHARED / 'owt' / name) == expected, name
    print('Verified OWT release files', flush=True)
    # Full permutation seed is independent of update corruption/dropout streams.
    permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42)).numpy()
    visits, heldout = permutation[:1024000], permutation[1024000:1024512]
    assert not np.intersect1d(visits, heldout).size and len(np.unique(visits)) == 1024000
    visits_file = root / 'training_visits.npy'
    np.save(visits_file, visits)
    data = {'dataset_path': str(SHARED / 'owt'), 'dataset_manifest_path': str(SHARED / 'owt_manifest.json'),
            'dataset_manifest_sha256': file_hash(SHARED / 'owt_manifest.json'), 'data_content_hash': manifest['content_hash'],
            'source': manifest['source'], 'permutation': 'torch.randperm(9737184, CPU generator seed=42)',
            'permutation_sha256': object_hash(permutation.tolist()), 'visits_file': str(visits_file),
            'visits_sha256': file_hash(visits_file), 'example_visits': 1024000, 'nominal_token_positions': 1048576000,
            'diagnostic_rows': heldout.tolist(), 'diagnostic_label': 'post-training-disjoint',
            'rank_assignment': 'per-update 512-row block; rank r takes block[r::8]',
            'retokenized': False, 'original_pretraining_unseen_claim': False}
    atomic_json(root / 'DATA_PLAN.json', data)
    atomic_json(root / 'INPUTS.json', inputs)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    public = 'd2070e21e866ce6833ea02a8a891e5c3af8cc5a5'
    differences = {}
    for name in ['src/train_step.py', 'src/modules/model.py', 'src/utils/generation_utils.py',
                 'src/utils/sampling_utils.py', 'src/utils/train_utils.py', 'src/utils/muon_utils.py',
                 'src/configs/training_configs/train_owt_ELF-B.yml']:
        old = subprocess.check_output(['git', 'show', f'{public}:{name}'], cwd=ROOT)
        import hashlib
        differences[name] = {'public_sha256': hashlib.sha256(old).hexdigest(), 'local_sha256': file_hash(ROOT / name),
                             'differs': old != (ROOT / name).read_bytes()}
    plan = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'preproduction',
        'scope': 'One matched ordinary-loss control and one predicted-latent CE treatment; no duplicate treatment',
        'artifact_root': str(root), 'source_worktree': str(ROOT), 'source_parent_commit': commit,
        'public_reference': public, 'local_source_differences': differences,
        'inputs_sha256': file_hash(root / 'INPUTS.json'), 'data_plan_sha256': file_hash(root / 'DATA_PLAN.json'),
        'native_config': native,
        'training': {'updates': 2000, 'seed': 42, 'global_batch': 512, 'batch_per_rank': 64,
            'world_size': 8, 'accumulation': 1, 'sequence_length': 1024, 'peak_lr': 1e-4,
            'min_lr': 1e-5, 'warmup_updates': 100, 'schedule': 'one-based update LR: linear to update 100; cosine to update 2000',
            'optimizer': 'unchanged utils.muon_utils.muon_with_aux_adam', 'clip_global_norm': 1.,
            'weights_optimizer_dtype': 'float32', 'forward_dtype': 'bfloat16', 'gradient_checkpointing': True,
            'attn_dropout': 0., 'proj_dropout': 0., 'dropout_source': 'original Config defaults; retained without disabling',
            'ema_decay': .99, 'save_every_updates': 250, 'milestones': [0, 500, 1000, 2000],
            'checkpoint_selection': 'final update-2000 EMA only; final live weights retained',
            'initial_parameters': 'strict loaded released EMA as trainable live weights; cloned EMA; fresh optimizer',
            'original_pretraining_step': 95085, 'additional_update_counter_start': 0,
            'arms': {'ELF-Continue': {'lambda_pred_ce': 0.}, 'ELF-PredCE': {'lambda_pred_ce': .05}},
            'auxiliary_rows_per_rank': 4, 'auxiliary_reduction': 'global valid-token mean; DDP averaging compensated',
            'native_reduction': 'unchanged per-rank valid-token mean followed by DDP rank mean',
            'rng': 'seed 42 + 1000003*rank + 10000019*zero_based_update; auxiliary adds 10^12; auxiliary forwards save/restore base RNG',
            'data_example_visits': 1024000, 'nominal_token_positions': 1048576000},
        'diagnostics': {'rows': 512, 'times': [.1, .3, .5, .7, .9], 'sc_cfg': 1.,
            'self_conditioning': 'preliminary predicted latent only, native 0.5 selection; no true latent SC',
            'decoder_mode': 'time 1, zero self-conditioning half, actual shared decoder',
            'evaluated_weights': 'milestone EMA; no checkpoint selection', 'noise_seed': 770001,
            'label': 'recoverability on post-training-disjoint rows; not unconditional quality'},
        'evaluation': {'primary': 'ODE-8', 'cells': CELLS, 'scales': SCALES, 'cfg': 1.,
            'screen': {'requested': 250, 'seed': 10}, 'confirmation': {'requested': 1000, 'seeds': [20, 21, 22], 'max_points_per_cell': 2},
            'selection': 'SC=3 always plus minimum GenPPL in entropy [5.10,5.20]; if none, closest to band; ties repetition then scale; no fill after deduplication',
            'paired_selection_freeze': 'All Continue and PredCE cells frozen jointly before either confirmation',
            'batch_partition': 'contiguous ceil(requested/8) rank blocks, local chunks <=64; 250 => 7*32+26; 1000 => 8*(64+61)',
            'time_schedule': 'logit_normal', 'p_mean': -1.5, 'p_std': .8, 'noise_scale': 2., 't_eps': .05,
            'precision': 'retained FP32 weights and BF16 forwards; unchanged evaluator',
            'evaluator_batch_size': 64, 'evaluator_token_cap': 1024, 'latency_warmups': 5, 'latency_repetitions': 20,
            'latency_throughput_layout': '8 ranks * batch32; batch1 on rank0',
            'reuse_base': 'one common fingerprint-matched Base evaluation; no duplicate baseline'},
        'resources': {'account': ACCOUNT, 'gpus': 8, 'gpu_model': 'H100', 'cpu': 64, 'mem_gb': 512,
            'max_live_campaign_allocations': 2, 'shared_smoke_updates_per_arm': 20},
        'historical_limitation': 'Method B G08.6 preproduction verification remains historical and unresolved',
        'code_hashes_at_preparation': code_hashes()}
    atomic_json(root / 'POSTTRAIN_PLAN.draft.json', plan)
    print(f'Prepared verified inputs and shared draft contract: {root}', flush=True)


if __name__ == '__main__':
    main()

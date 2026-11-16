"""Resolve actual retained final EMAs, without altering historical artifacts."""
import argparse
import fcntl
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoTokenizer
from configs.config import load_config_from_yaml
from modules.model import ELF_models
from t5_adaptation.common import atomic_json, directory_manifest, file_hash, read_json, state_hash
from .common import CONTRACT

PROJECT = Path('/home/toolkit/ELF')
SOURCE = Path(__file__).resolve().parents[1]
SAVED = PROJECT / 'artifacts/method_b_five_losses'


def bind(path):
    return {'path': str(path), 'sha256': file_hash(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=str(PROJECT / 'artifacts/elf_pivot_20261116/few_step'))
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    old = read_json(PROJECT / 'guidance_sweep/inputs.json')
    provenance = read_json(SAVED / 'report/final-results-provenance.json')
    assert provenance['production_source_commit'] == 'b7c8cd9e069ce2413f192df0ed82040b5f105c1e'
    refs = {r['path']: r['sha256'] for r in provenance['sources']}
    report = SAVED / 'report/RESULTS.md'
    assert file_hash(report) == refs[str(report)]
    arms = {'ELF-Base': old['arms']['A_measured_local'].copy()}
    evidence = [bind(report), bind(SAVED / 'report/final-results-provenance.json'), bind(SOURCE / 'method_b_losses/PROTOCOL.md')]
    for label, original in [('Saved-L2', 'B-L2-SourceHinge'), ('Saved-L5', 'B-L5-BatchRatioHinge')]:
        path = SAVED / original / 'evaluation-inputs.json'
        assert file_hash(path) == refs[str(path)]
        arms[label] = read_json(path)['arms'][original].copy() | {'original_arm': original}
        audit_path = SAVED / f'report/{original}-elf-final.json'
        audit = read_json(audit_path)
        assert audit['status'] == 'passed' and audit['sha256'] == arms[label]['checkpoint_sha256']
        assert audit['ema_hash'] == arms[label]['ema_state_hash']
        evidence += [bind(path), bind(audit_path), bind(SAVED / f'report/{original}-elf-final-handoff-audit.json')]
    for arm, spec in arms.items():
        assert file_hash(spec['checkpoint']) == spec['checkpoint_sha256'], arm
        payload = torch.load(spec['checkpoint'], weights_only=False, mmap=True, map_location='cpu')
        assert (payload['step'], payload['epoch']) == (spec['step'], 5)
        assert state_hash(payload['ema_params1']) == spec['ema_state_hash']
        assert all(torch.isfinite(t).all() for t in payload['ema_params1'].values())
        cfg = load_config_from_yaml(spec['config'])
        assert (cfg.model, cfg.max_length, cfg.bottleneck_dim) == ('ELF-B', 1024, 128)
        assert (cfg.denoiser_p_mean, cfg.denoiser_p_std, cfg.denoiser_noise_scale, cfg.t_eps) == (-1.5, .8, 2., .05)
        assert (cfg.latent_mean, cfg.latent_std) == (spec['latent_mean'], spec['latent_std'])
        tokenizer = AutoTokenizer.from_pretrained(spec['encoder'], local_files_only=True)
        assert (len(tokenizer), tokenizer.eos_token_id, tokenizer.pad_token_id) == (32100, 1, 0)
        encoder_manifest = read_json(Path(spec['encoder']) / 'manifest.json')
        actual = directory_manifest(spec['encoder'])
        assert actual['files'] == encoder_manifest['files'] and actual['content_hash'] == spec['encoder_hash']
        # Constructing the architecture only validates loading; all sampling uses the saved EMA.
        model = ELF_models[cfg.model](text_encoder_dim=512, max_length=1024, attn_drop=cfg.attn_dropout,
             proj_drop=cfg.proj_dropout, num_time_tokens=cfg.num_time_tokens,
             num_self_cond_cfg_tokens=cfg.num_self_cond_cfg_tokens, vocab_size=32100,
             num_model_mode_tokens=cfg.num_model_mode_tokens, bottleneck_dim=128)
        model.load_state_dict(payload['ema_params1'], strict=True)
        spec.update(config_sha256=file_hash(spec['config']), encoder_manifest=bind(Path(spec['encoder']) / 'manifest.json'),
                    tokenizer_files={n: h for n, h in actual['files'].items() if n != 'model.safetensors'},
                    architecture={'model': 'ELF-B', 'text_encoder_dim': 512, 'latent_length': 1024, 'hidden_size': 768,
                                  'depth': 12, 'heads': 12, 'bottleneck_dim': 128, 'vocab_size': 32100},
                    eos_token_id=1, pad_token_id=0, strict_ema_load_verified=True)
        if 'normalization' in spec:
            spec['normalization_sha256'] = file_hash(spec['normalization'])
            norm = read_json(spec['normalization'])
            assert norm['identity']['encoder_hash'] == spec['encoder_hash']
            assert (norm['mean'], norm['std']) == (spec['latent_mean'], spec['latent_std'])
        print(arm, spec['step'], spec['checkpoint_sha256'], spec['ema_state_hash'], flush=True)
        del payload, model
    evaluator = old['evaluator']
    actual = directory_manifest(evaluator['path'])
    assert actual['content_hash'] == evaluator['content_hash']
    assert read_json(Path(evaluator['path']) / 'manifest.json')['files'] == actual['files']
    paths = ['src/train_step.py', 'src/modules/model.py', 'src/utils/generation_utils.py', 'src/utils/sampling_utils.py',
             'src/utils/train_utils.py', 'src/utils/muon_utils.py', 'src/configs/training_configs/train_owt_ELF-B.yml']
    public = {}
    for path in paths:
        raw = subprocess.check_output(['git', 'show', f'd2070e21e866ce6833ea02a8a891e5c3af8cc5a5:{path}'], cwd=SOURCE)
        import hashlib
        public[path] = {'public_sha256': hashlib.sha256(raw).hexdigest(), 'local_sha256': file_hash(SOURCE / path)}
        public[path]['identical'] = public[path]['public_sha256'] == public[path]['local_sha256']
    result = {'arms': arms, 'evaluator': evaluator | {'files': actual['files']}, 't5': old['t5'],
              'contract': CONTRACT, 'evidence': evidence, 'public_integration_comparison': public,
              'historical_G08_6': provenance['remaining_requirement'], 'inference_only': True,
              'source_production_commit': provenance['production_source_commit']}
    path = root / 'inputs.json'
    if path.exists():
        assert read_json(path) == result, 'Frozen inputs cannot change'
    else:
        atomic_json(path, result)
    atomic_json(root / 'plan.json', CONTRACT)
    worker = {'goal': 1, 'state': 'inputs_verified', 'root': str(root), 'inputs': bind(path),
              'plan': bind(root / 'plan.json'), 'source_worktree': str(SOURCE),
              'observed_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(root / 'worker.json', worker)
    master = PROJECT / 'pivot/MASTER_PLAN.json'
    with master.with_suffix('.json.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read_json(master)
        plan['workstreams']['goal1'] = worker
        atomic_json(master, plan)


if __name__ == '__main__':
    main()

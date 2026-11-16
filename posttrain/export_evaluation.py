"""Bind only the final pilot EMA to Goal 1's common evaluation interface."""
import argparse
from pathlib import Path

import torch
import yaml

from .common import ARMS, ARTIFACTS, atomic_json, read_json, file_hash, state_hash
from .submit import CAMPAIGN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--arm', choices=ARMS, required=True)
    args = parser.parse_args()
    directory = args.root / args.arm
    done = read_json(directory / 'completed.json')
    assert done['updates'] == 2000 and done['encoder_unchanged']
    assert done['example_visits'] == 1024000 and done['nominal_token_positions'] == 1048576000
    plan = read_json(args.root / 'POSTTRAIN_PLAN.json')
    assert done['identity']['plan_sha256'] == file_hash(args.root / 'POSTTRAIN_PLAN.json')
    manifest = read_json(done['final_checkpoint_manifest'])
    assert file_hash(done['final_checkpoint_manifest']) == done['final_checkpoint_manifest_sha256']
    assert file_hash(manifest['checkpoint']) == manifest['sha256']
    payload = torch.load(manifest['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
    assert payload['step'] == 2000 and payload['epoch'] == 0 and payload['original_pretraining_updates'] == 95085
    assert payload['schedule']['completed_updates'] == 2000 and payload['schedule']['last_applied_lr'] == 1e-5
    assert payload['sampler_cursor'] == 1024000
    assert state_hash(payload['ema_params1']) == done['final_ema_hash'] == manifest['ema_hash']
    assert state_hash(payload['params']) == done['final_live_hash'] == manifest['live_hash']
    assert all(torch.isfinite(v).all() for v in payload['ema_params1'].values())
    for shard in manifest['optimizer_shards']:
        assert file_hash(Path(manifest['checkpoint']).parent / shard['file']) == shard['sha256']
    reference = read_json(CAMPAIGN / 'few_step/inputs.json')
    base = reference['arms']['ELF-Base']
    config_path = directory / 'evaluation.yml'
    config_path.write_text(yaml.safe_dump(plan['native_config'], sort_keys=True))
    spec = {k: v for k, v in base.items() if k not in ['checkpoint', 'checkpoint_sha256', 'ema_state_hash',
            'step', 'epoch', 'config', 'config_sha256', 'source']}
    spec.update(checkpoint=manifest['checkpoint'], checkpoint_sha256=manifest['sha256'],
        ema_state_hash=manifest['ema_hash'], step=2000, epoch=0, config=str(config_path),
        config_sha256=file_hash(config_path), strict_ema_load=True,
        original_pretraining_step=95085, original_released_ema_hash=base['ema_state_hash'],
        posttraining_plan_sha256=file_hash(args.root / 'POSTTRAIN_PLAN.json'),
        final_checkpoint_only=True, updated_parameters='existing backbone and existing two heads',
        training_arm=args.arm, lambda_pred_ce=ARMS[args.arm])
    inputs = {'arms': {args.arm: spec}, 't5': reference['t5'], 'evaluator': reference['evaluator'],
        'contract': reference['contract'], 'inference_only': True,
        'posttraining_plan': {'path': str(args.root / 'POSTTRAIN_PLAN.json'),
                             'sha256': file_hash(args.root / 'POSTTRAIN_PLAN.json')},
        'shared_base_root': str(CAMPAIGN / 'few_step'),
        'posttraining_evaluation_root': str(CAMPAIGN / 'posttraining_evaluation')}
    path = directory / 'evaluation-inputs.json'
    if path.exists():
        assert read_json(path) == inputs, 'Final evaluation identity is immutable'
    else:
        atomic_json(path, inputs)
    print(f'{path} sha256={file_hash(path)}', flush=True)


if __name__ == '__main__':
    main()

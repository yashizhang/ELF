"""Explicit ER submission, immutable source, and the shared two-allocation cap."""
import argparse
import fcntl
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

import yaml

from .common import ROOT, ARTIFACTS, ACCOUNT, ARMS, atomic_json, read_json, file_hash

CAMPAIGN = Path('/home/toolkit/ELF/artifacts/elf_pivot_20261116')


def jobs_from_output(raw):
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(value, list):
        return value
    if 'id' in value:
        return [value]
    return value.get('jobs', value.get('items', []))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--phase', choices=['smoke', 'train'], required=True)
    parser.add_argument('--arm', choices=ARMS, default='ELF-Continue')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cluster = yaml.safe_load((ROOT / 'cluster/eai.yml').read_text())
    assert cluster['account'] == ACCOUNT
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True).strip()
    release = args.root / 'releases' / commit
    if not (release / 'release.json').exists():
        release.mkdir(parents=True, exist_ok=True)
        archive = subprocess.check_output(['git', 'archive', commit], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(release, filter='data')
        atomic_json(release / 'release.json', {'commit': commit, 'source': str(ROOT),
            'files': {str(p.relative_to(release)): file_hash(p) for p in release.rglob('*.py')}})
    if args.phase == 'train':
        plan = read_json(args.root / 'POSTTRAIN_PLAN.json')
        assert plan['status'] == 'frozen-before-production' and plan['production_source_commit'] == commit
        assert read_json(plan['smoke_gate']['path'])['status'] == 'passed'
        assert file_hash(plan['smoke_gate']['path']) == plan['smoke_gate']['sha256']
        directory = args.root / args.arm
        if args.resume:
            saved = read_json(args.resume.with_suffix('.json'))
            assert saved['identity']['arm'] == args.arm and saved['sha256'] == file_hash(args.resume)
            for shard in saved['optimizer_shards']:
                assert file_hash(args.resume.parent / shard['file']) == shard['sha256']
        else:
            assert not (directory / 'initialization.json').exists(), 'Never restart a pilot from zero'
    registry = CAMPAIGN / 'allocations.json'
    with registry.with_suffix('.json.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = read_json(registry)
        live = jobs_from_output(subprocess.check_output(['eai', 'job', 'ls', '--account', ACCOUNT,
             '--state', 'alive', '--format', 'json'], text=True))
        known = {j['id'] for j in ledger['jobs']}
        active = [j for j in live if j['id'] in known or any(x in j.get('name', '')
                  for x in ['elf_pivot', 'elf_posttrain', 'elf_few_step'])]
        duplicate = [j for j in active if 'elf_posttrain' in j.get('name', '') and
                     (args.phase == 'smoke' or args.arm.lower().replace('-', '_') in j.get('name', ''))]
        assert not duplicate, f'A matching allocation is live: {[j["id"] for j in duplicate]}'
        assert len(active) < 2, f'Two campaign allocations already live: {[j["id"] for j in active]}'
        name = f'elf_posttrain_{args.phase}_{args.arm.lower().replace("-", "_")}_{int(time.time())}'
        output = args.root / 'smoke_attempts' / name if args.phase == 'smoke' else args.root / args.arm
        output.mkdir(parents=True, exist_ok=True)
        entry = ['/home/toolkit/ELF/.venv-gpu/bin/python', '-u', '-m', 'torch.distributed.run',
                 '--standalone', '--nnodes=1', '--nproc-per-node=8', '-m', f'posttrain.{args.phase}', '--root', str(args.root)]
        entry += ['--output', str(output)] if args.phase == 'smoke' else ['--arm', args.arm]
        if args.resume:
            entry += ['--resume', str(args.resume)]
        log = output / f'{name}.log'
        entry = ['/bin/bash', '-c', 'exec ' + shlex.join(entry) + ' > ' + shlex.quote(str(log)) + ' 2>&1']
        command = ['eai', 'job', 'new', '--account', ACCOUNT, '--preemptable', '--name', name,
                   '--image', cluster['image'], '--cpu', '64', '--mem', '512', '--gpu', '8',
                   '--gpu-model-filter', 'H100', '--max-run-time', '0', '--data', cluster['data'],
                   '--workdir', str(release)]
        env = {'PYTHONPATH': f'{release}/src:{release}', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
            'CC': cluster['cc'], 'CXX': cluster['cxx'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
            'NCCL_ALGO': 'Ring', 'POSTTRAIN_ACCOUNT': ACCOUNT, 'POSTTRAIN_RELEASE': commit,
            'POSTTRAIN_ATTEMPT': name,
            'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        for key, value in env.items():
            command += ['--env', f'{key}={value}']
        assert command[command.index('--account') + 1] == ACCOUNT
        spec = subprocess.check_output(command + ['--dry-run', '--', *entry], text=True)
        parsed = yaml.safe_load(spec)
        assert parsed.get('account', ACCOUNT) in [ACCOUNT, cluster['account_id']]
        assert (parsed['resources']['gpu'], parsed['resources']['cpu'], parsed['resources']['mem']) == (8, 64, 512)
        assert 'POSTTRAIN_ACCOUNT=snow.research.er' in parsed['environmentVars']
        spec_path = output / f'{name}.yml'
        spec_path.write_text(spec)
        frozen = {'source_commit': commit, 'release': str(release), 'account': ACCOUNT,
            'phase': args.phase, 'arm': args.arm, 'command': command + ['--', *entry],
            'spec': str(spec_path), 'spec_sha256': file_hash(spec_path), 'log': str(log),
            'release_manifest_sha256': file_hash(release / 'release.json'),
            'prior_live_campaign_jobs': [{'id': j['id'], 'state': j['state']} for j in active],
            'observed_unix': time.time(),
            'plan_sha256': file_hash(args.root / ('POSTTRAIN_PLAN.draft.json' if args.phase == 'smoke' else 'POSTTRAIN_PLAN.json'))}
        frozen_path = output / f'{name}-frozen.json'
        atomic_json(frozen_path, frozen)
        if args.dry_run:
            print(json.dumps(frozen, indent=2))
            return
        job = json.loads(subprocess.check_output(command + ['--format', 'json', '--', *entry], text=True))
        assert job['account'] == ACCOUNT and job['resources']['gpu'] == 8
        ledger['jobs'].append({'id': job['id'], 'name': job['name'], 'goal': 2 if args.phase == 'smoke' or args.arm == 'ELF-Continue' else 3,
            'phase': args.phase, 'arm': args.arm, 'account': ACCOUNT, 'created': job['created'],
            'gpu': 8, 'frozen_manifest': str(frozen_path)})
        atomic_json(registry, ledger)
        atomic_json(output / f'{name}-submission.json', job)
        print(json.dumps({'id': job['id'], 'state': job['state'], 'account': job['account'],
                          'phase': args.phase, 'output': str(output), 'log': str(log)}), flush=True)


if __name__ == '__main__':
    main()

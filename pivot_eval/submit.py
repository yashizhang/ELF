"""One allocation, common registry, explicit ER account, immutable source release."""
import argparse
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import yaml
from t5_adaptation.common import atomic_json, file_hash, read_json

ACCOUNT = 'snow.research.er'
SOURCE = Path(__file__).resolve().parents[1]


class CapacityWait(Exception):
    pass


def submit_once(args):
    root = Path(args.root)
    campaign = root.parent
    cluster = yaml.safe_load((SOURCE / 'cluster/eai.yml').read_text())
    assert cluster['account'] == ACCOUNT
    assert read_json(root / 'inputs.json')['inference_only']
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SOURCE, text=True).strip()
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=SOURCE, text=True).strip()
    release = campaign / 'evaluation_releases' / commit
    release.mkdir(parents=True, exist_ok=True)
    if not (release / 'release.json').exists():
        archive = subprocess.check_output(['git', 'archive', commit], cwd=SOURCE)
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(release, filter='data')
        atomic_json(release / 'release.json', {'commit': commit, 'source': str(SOURCE),
                    'files': {str(p.relative_to(release)): file_hash(p) for p in release.rglob('*.py')}})
    registry = campaign / 'allocations.json'
    with registry.with_suffix('.json.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = read_json(registry)
        raw_live = subprocess.check_output(['eai', 'job', 'ls', '--account', ACCOUNT, '--state', 'alive',
                '--fields', 'id,name,state,account,resources.gpu', '--format', 'json'], text=True)
        try:
            live = json.loads(raw_live)
        except json.JSONDecodeError:
            live = [json.loads(line) for line in raw_live.splitlines() if line.strip()]
        if isinstance(live, dict):
            live = live.get('jobs', live.get('items', []))
        registered = {j['id'] for j in manifest['jobs']}
        active = [j for j in live if j['id'] in registered or any(t in j.get('name', '') for t in ['elf_pivot', 'elf_posttrain', 'elf_few_step'])]
        previous = [j for j in active if j.get('name', '').startswith('elf_pivot_goal1')]
        assert not previous, f'Goal 1 allocation still live: {previous}'
        if len(active) >= 2:
            raise CapacityWait([{'id': j['id'], 'name': j['name'], 'state': j['state']} for j in active])
        name = f'elf_pivot_goal1_{args.phase}_{int(time.time())}'
        command = ['eai', 'job', 'new', '--account', ACCOUNT, '--restartable', '--name', name,
            '--image', cluster['image'], '--cpu', '64', '--mem', '512', '--gpu', '8', '--gpu-model-filter', 'H100',
            '--max-run-time', '0', '--data', cluster['data'], '--workdir', str(release)]
        env = {'PYTHONPATH': f'{release}:{release}/src', 'PYTHONDONTWRITEBYTECODE': '1',
               'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'CC': cluster['cc'], 'CXX': cluster['cxx'],
               'TOKENIZERS_PARALLELISM': 'false', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'NCCL_ALGO': 'Ring',
               'PIVOT_RELEASE': commit, 'PIVOT_ACCOUNT': ACCOUNT, 'TORCHINDUCTOR_CACHE_DIR': str(root / 'inductor'),
               'TRITON_CACHE_DIR': str(root / 'triton')}
        for k, v in env.items():
            command += ['--env', f'{k}={v}']
        entry = ['/home/toolkit/ELF/.venv-gpu/bin/python', '-u', '-m', 'torch.distributed.run',
                 '--standalone', '--nnodes=1', '--nproc-per-node=8', '-m', 'pivot_eval.run',
                 '--arm', args.arm, '--phase', args.phase, '--root', str(root), '--inputs', str(root / 'inputs.json')]
        if args.diagnose_replay:
            assert args.phase == 'preflight', 'Diagnostic replay cannot launch a broad sweep'
            entry += ['--diagnose-replay']
        # Redirect the complete distributed log on shared storage; no background process.
        import shlex
        log = root / f'{name}.log'
        entry = ['/bin/bash', '-c', 'exec ' + shlex.join(entry) + ' > ' + shlex.quote(str(log)) + ' 2>&1']
        assert command[command.index('--account') + 1] == ACCOUNT
        spec = subprocess.check_output(command + ['--dry-run', '--', *entry], text=True)
        spec_path = root / f'{name}.yml'
        spec_path.write_text(spec)
        parsed = yaml.safe_load(spec)
        # EAI's portable dry-run YAML omits the account; the explicit CLI override
        # and account environment are the authoritative pre-submission binding.
        assert parsed.get('account', command[command.index('--account') + 1]) in [ACCOUNT, cluster['account_id']]
        assert (parsed['resources']['gpu'], parsed['resources']['cpu'], parsed['resources']['mem']) == (8, 64, 512)
        assert 'PIVOT_ACCOUNT=snow.research.er' in parsed['environmentVars']
        frozen = {'source_commit': commit, 'release': str(release), 'inputs_sha256': file_hash(root / 'inputs.json'),
                  'plan_sha256': file_hash(root / 'plan.json'), 'release_manifest_sha256': file_hash(release / 'release.json'),
                  'account': ACCOUNT, 'spec': str(spec_path), 'spec_sha256': file_hash(spec_path), 'command': command + ['--', *entry],
                  'prior_live_campaign_jobs': active, 'log': str(log), 'observed_unix': time.time()}
        atomic_json(root / f'{name}-frozen.json', frozen)
        if args.dry_run:
            print(json.dumps(frozen, indent=2))
            return
        master = Path('/home/toolkit/ELF/pivot/MASTER_PLAN.json')
        with master.with_suffix('.json.lock').open('a+') as master_lock:
            fcntl.flock(master_lock, fcntl.LOCK_EX)
            plan = read_json(master)
            plan['evaluation']['source_commit'] = commit
            plan['evaluation']['release'] = str(release)
            plan['evaluation']['inputs_sha256'] = frozen['inputs_sha256']
            plan['evaluation']['plan_sha256'] = frozen['plan_sha256']
            plan['evaluation']['release_manifest_sha256'] = frozen['release_manifest_sha256']
            plan['evaluation']['production_freeze'] = str(root / f'{name}-frozen.json')
            atomic_json(master, plan)
        raw = subprocess.check_output(command + ['--format', 'json', '--', *entry], text=True)
        job = json.loads(raw)
        assert job['account'] == ACCOUNT and job['resources']['gpu'] == 8
        manifest['jobs'].append({'id': job['id'], 'name': job['name'], 'goal': 1, 'phase': args.phase,
                                'account': ACCOUNT, 'created': job['created'], 'gpu': 8, 'frozen_manifest': str(root / f'{name}-frozen.json')})
        atomic_json(registry, manifest)
        atomic_json(root / f'{name}-submission.json', job)
        print(json.dumps({'id': job['id'], 'state': job['state'], 'account': job['account'], 'log': str(log)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/home/toolkit/ELF/artifacts/elf_pivot_20261116/few_step')
    parser.add_argument('--phase', default='workflow')
    parser.add_argument('--arm', default='ELF-Base')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--diagnose-replay', action='store_true')
    parser.add_argument('--wait-for-capacity', action='store_true')
    args = parser.parse_args()
    while True:
        try:
            submit_once(args)
            return
        except CapacityWait as error:
            if not args.wait_for_capacity:
                raise
            print(json.dumps({'state': 'verified_capacity_wait', 'live_jobs': error.args[0], 'observed_unix': time.time()}), flush=True)
            time.sleep(30)


if __name__ == '__main__':
    main()

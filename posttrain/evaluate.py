"""Submit final-EMA evaluation through Goal 1's exact shared evaluator."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time

import yaml

from .common import ROOT, ARTIFACTS, ACCOUNT, ARMS, atomic_json, read_json, file_hash
from .submit import CAMPAIGN, jobs_from_output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--phase', choices=['screening', 'confirm_latency'], required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    inputs_path = args.root / args.arm / 'evaluation-inputs.json'
    inputs = read_json(inputs_path)
    assert set(inputs['arms']) == {args.arm}
    assert read_json(args.root / args.arm / 'completed.json')['updates'] == 2000
    spec = inputs['arms'][args.arm]
    assert spec['step'] == 2000 and spec['epoch'] == 0 and spec['final_checkpoint_only']
    assert file_hash(spec['checkpoint']) == spec['checkpoint_sha256']
    assert file_hash(spec['config']) == spec['config_sha256']
    plan = read_json(args.root / 'POSTTRAIN_PLAN.json')
    assert inputs['contract'] == plan['shared_evaluation_contract']
    master = read_json('/home/toolkit/ELF/pivot/MASTER_PLAN.json')
    output = CAMPAIGN / 'posttraining_evaluation'
    output.mkdir(exist_ok=True)
    pin_path = output / 'evaluation_release.json'
    # Both pilot arms and every phase use the release chosen before their first
    # screen. Later reporting changes in Goal 1 cannot change this runtime.
    if pin_path.exists():
        evaluation = read_json(pin_path)
    else:
        assert args.phase == 'screening', 'A jointly pinned screening release is required'
        evaluation = {k: master['evaluation'][k] for k in
                      ['release', 'source_commit', 'release_manifest_sha256']}
    release = Path(evaluation['release'])
    assert file_hash(release / 'release.json') == evaluation['release_manifest_sha256']
    manifest = read_json(release / 'release.json')
    assert manifest['commit'] == evaluation['source_commit']
    assert all(file_hash(release / name) == digest for name, digest in manifest['files'].items())
    phase_marker = output / args.arm / f'{args.phase}_completed.json'
    assert not phase_marker.exists(), 'Completed measurements are reused rather than repeated'
    if args.phase == 'confirm_latency':
        frozen = read_json(output / 'frozen-selections.json')
        assert set(frozen['arms']) == set(ARMS), 'Both pilot selections must freeze jointly'
        for name, digest in frozen['screening_hashes'].items():
            assert file_hash(name) == digest
    cluster = yaml.safe_load((ROOT / 'cluster/eai.yml').read_text())
    assert cluster['account'] == ACCOUNT
    registry = CAMPAIGN / 'allocations.json'
    with registry.with_suffix('.json.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = read_json(registry)
        live = jobs_from_output(subprocess.check_output(['eai', 'job', 'ls', '--account', ACCOUNT,
                                        '--state', 'alive', '--format', 'json'], text=True))
        known = {j['id'] for j in ledger['jobs']}
        active = [j for j in live if j['id'] in known or any(x in j.get('name', '')
                  for x in ['elf_pivot', 'elf_posttrain', 'elf_few_step'])]
        arm_name = args.arm.lower().replace('-', '_')
        assert not any('elf_posttrain_eval' in j.get('name', '') and arm_name in j['name'] for j in active)
        assert len(active) < 2, f'Two campaign allocations remain live: {[j["id"] for j in active]}'
        if pin_path.exists():
            assert read_json(pin_path) == evaluation, 'Another worker pinned a release; retry using that pin'
        elif not args.dry_run:
            atomic_json(pin_path, evaluation)
        name = f'elf_posttrain_eval_{arm_name}_{args.phase}_{int(time.time())}'
        stages = ['preflight', 'screening'] if args.phase == 'screening' else ['confirm_latency']
        commands = [['/home/toolkit/ELF/.venv-gpu/bin/python', '-u', '-m', 'torch.distributed.run',
            '--standalone', '--nnodes=1', '--nproc-per-node=8', '-m', 'pivot_eval.run', '--arm', args.arm,
            '--phase', stage, '--root', str(output), '--inputs', str(inputs_path)] for stage in stages]
        driver = 'import json,subprocess,sys\nfor command in json.loads(sys.argv[1]):\n subprocess.run(command,check=True)\n'
        entry = ['/home/toolkit/ELF/.venv-gpu/bin/python', '-u', '-c', driver, json.dumps(commands)]
        log = output / f'{name}.log'
        entry = ['/bin/bash', '-c', 'exec ' + shlex.join(entry) + ' > ' + shlex.quote(str(log)) + ' 2>&1']
        command = ['eai', 'job', 'new', '--account', ACCOUNT, '--preemptable', '--name', name,
            '--image', cluster['image'], '--cpu', '64', '--mem', '512', '--gpu', '8',
            '--gpu-model-filter', 'H100', '--max-run-time', '0', '--data', cluster['data'],
            '--workdir', str(release)]
        env = {'PYTHONPATH': f'{release}:{release}/src', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false',
            'CC': cluster['cc'], 'CXX': cluster['cxx'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
            'NCCL_ALGO': 'Ring', 'PIVOT_ACCOUNT': ACCOUNT, 'PIVOT_RELEASE': evaluation['source_commit'],
            'TORCHINDUCTOR_CACHE_DIR': str(output / 'inductor' / args.arm / evaluation['source_commit']),
            'TRITON_CACHE_DIR': str(output / 'triton' / args.arm / evaluation['source_commit'])}
        for key, value in env.items():
            command += ['--env', f'{key}={value}']
        assert command[command.index('--account') + 1] == ACCOUNT
        spec_yaml = subprocess.check_output(command + ['--dry-run', '--', *entry], text=True)
        parsed = yaml.safe_load(spec_yaml)
        assert parsed.get('account', ACCOUNT) in [ACCOUNT, cluster['account_id']]
        assert (parsed['resources']['gpu'], parsed['resources']['cpu'], parsed['resources']['mem']) == (8, 64, 512)
        assert 'PIVOT_ACCOUNT=snow.research.er' in parsed['environmentVars']
        spec_path = output / f'{name}.yml'
        spec_path.write_text(spec_yaml)
        frozen_path = output / f'{name}-frozen.json'
        atomic_json(frozen_path, {'source_commit': evaluation['source_commit'], 'release': str(release),
            'release_manifest_sha256': evaluation['release_manifest_sha256'], 'account': ACCOUNT,
            'arm': args.arm, 'phase': args.phase, 'inputs': str(inputs_path), 'inputs_sha256': file_hash(inputs_path),
            'command': command + ['--', *entry], 'spec': str(spec_path), 'spec_sha256': file_hash(spec_path),
            'log': str(log), 'prior_live_campaign_jobs': [{'id': j['id'], 'state': j['state']} for j in active],
            'observed_unix': time.time()})
        if args.dry_run:
            print(f'Dry-run frozen spec: {frozen_path}', flush=True)
            return
        job = json.loads(subprocess.check_output(command + ['--format', 'json', '--', *entry], text=True))
        assert job['account'] == ACCOUNT and job['resources']['gpu'] == 8
        ledger['jobs'].append({'id': job['id'], 'name': job['name'], 'goal': 2 if args.arm == 'ELF-Continue' else 3,
            'phase': 'evaluation_' + args.phase, 'arm': args.arm, 'account': ACCOUNT,
            'created': job['created'], 'gpu': 8, 'frozen_manifest': str(frozen_path)})
        atomic_json(registry, ledger)
        atomic_json(output / f'{name}-submission.json', job)
        print(json.dumps({'id': job['id'], 'state': job['state'], 'arm': args.arm,
                          'phase': args.phase, 'account': ACCOUNT, 'log': str(log)}), flush=True)


if __name__ == '__main__':
    main()

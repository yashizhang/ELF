"""Freeze one common training/evaluation contract after the shared smoke passes."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess

from .common import ROOT, ARTIFACTS, ACCOUNT, atomic_json, read_json, file_hash, code_hashes
from .submit import jobs_from_output, CAMPAIGN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--smoke', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    args = parser.parse_args()
    path = args.root / 'POSTTRAIN_PLAN.json'
    assert not path.exists(), 'Common production plan is immutable once frozen'
    assert not any((args.root / arm / 'initialization.json').exists() for arm in ['ELF-Continue', 'ELF-PredCE'])
    plan = read_json(args.root / 'POSTTRAIN_PLAN.draft.json')
    smoke = read_json(args.smoke)
    assert smoke['status'] == 'passed' and smoke['updates_per_arm'] == 20
    assert smoke['world_size'] == 8 and smoke['base_data_and_randomness_paired']
    assert smoke['plan_sha256'] == file_hash(args.root / 'POSTTRAIN_PLAN.draft.json')
    jobs = jobs_from_output(subprocess.check_output(['eai', 'job', 'get', '--account', ACCOUNT,
                                                   args.job_id, '--format', 'json'], text=True))
    assert len(jobs) == 1 and jobs[0]['state'] == 'SUCCEEDED' and not jobs[0]['alive']
    assert jobs[0]['account'] == ACCOUNT and jobs[0]['resources']['gpu'] == 8
    assert file_hash(args.root / 'INPUTS.json') == plan['inputs_sha256']
    assert file_hash(args.root / 'DATA_PLAN.json') == plan['data_plan_sha256']
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True).strip()
    release_hashes = smoke['results']['ELF-Continue'][0]['initial']['code_hashes']
    current = code_hashes()
    # Training math must be exactly the version validated on the disposable allocation.
    essential = ['posttrain/native.py', 'posttrain/objective.py', 'posttrain/predce.py',
                 'posttrain/runtime.py', 'posttrain/data.py', 'posttrain/checkpoint.py']
    assert all(current[name] == release_hashes[name] for name in essential), 'Training implementation changed after smoke'
    plan.update(status='frozen-before-production', frozen_utc=datetime.now(timezone.utc).isoformat(),
        production_source_commit=commit, production_code_hashes=current,
        smoke_gate={'path': str(args.smoke), 'sha256': file_hash(args.smoke), 'job_id': args.job_id,
                    'terminal_scheduler_state': jobs[0]['state']},
        shared_evaluation_master='/home/toolkit/ELF/pivot/MASTER_PLAN.json',
        shared_evaluation_contract=read_json(CAMPAIGN / 'few_step/inputs.json')['contract'])
    plan['evaluation']['latency_throughput_layout'] = '8 ranks * batch8; batch1 on rank0'
    plan['evaluation']['latency_layout_source'] = 'Shared Goal 1 contract, fixed across every arm'
    atomic_json(path, plan)
    master = Path('/home/toolkit/ELF/pivot/MASTER_PLAN.json')
    with master.with_suffix('.json.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shared = read_json(master)
        shared['posttraining'] = {'plan': str(path), 'sha256': file_hash(path),
            'root': str(args.root), 'source_worktree': str(ROOT), 'production_source_commit': commit,
            'training_settings_fixed_independently_of_generation_results': True,
            'common_smoke': plan['smoke_gate']}
        shared['workstreams']['goal2'].update(state='shared_smoke_passed_plan_frozen',
            plan={'path': str(path), 'sha256': file_hash(path)})
        atomic_json(master, shared)
    print(f'Frozen shared production plan {path} sha256={file_hash(path)}', flush=True)


if __name__ == '__main__':
    main()

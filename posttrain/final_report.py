"""Publish the bounded pilot only after its measured evidence passes all gates.

Reporting only: this module never trains, samples, chooses guidance, or submits
compute. The scientific decision is authored after inspecting the measurements.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess

from .common import ACCOUNT, ARTIFACTS, CELLS, atomic_json, file_hash, read_json
from .selection_audit import audit_selection
from .submit import CAMPAIGN, jobs_from_output

ARMS = ['ELF-Base', 'ELF-Continue', 'ELF-PredCE']
METRICS = ['gen_ppl', 'entropy', 'repeated_4gram_fraction', 'empty_fraction',
           'duplicate_text_rate', 'gpt2_length_before', 'gpt2_length_after']


def markdown_table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |',
            '|' + '|'.join(['---'] * len(headers)) + '|'] + [
            '| ' + ' | '.join(str(x).replace('|', '\\|') for x in row) + ' |' for row in rows]


def number(value, factor=1., digits=4):
    return 'undefined' if value is None else f'{value * factor:.{digits}f}'


def estimate(value, factor=1., digits=4):
    return f"{number(value['mean'], factor, digits)} ± {number(value['sample_sd'], factor, digits)}"


def source_binding(bindings, path):
    path = Path(path)
    bindings[str(path)] = file_hash(path)
    return read_json(path)


def verify_statistics(value):
    values = value['values']
    assert value['n'] == len(values) == 3
    if any(v is None or not math.isfinite(v) for v in values):
        assert all(value[k] is None for k in ['mean', 'sample_sd', 'se'])
        return
    expected = {'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values),
                'se': statistics.stdev(values) / math.sqrt(3)}
    assert all(math.isclose(value[k], v, abs_tol=1e-12, rel_tol=1e-12) for k, v in expected.items())


def verify_local_links(root, reports, future_audit):
    records = []
    for report in reports:
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', report.read_text()):
            if '://' in target or target.startswith('#'):
                continue
            path = (root / target.split('#')[0]).resolve()
            assert path.exists() or path == future_audit.resolve(), (report, target)
            records.append({'report': report.name, 'target': target, 'exists_or_self_acceptance_audit': True})
    return records


def validate_evidence(root, destination):
    bindings, audits, clipping = {}, {}, []
    plan = source_binding(bindings, root / 'POSTTRAIN_PLAN.json')
    original = source_binding(bindings, root / 'INPUTS.json')['ELF-Base']
    frozen = {}
    for name, directory in [('base', CAMPAIGN / 'few_step'),
                            ('pilots', CAMPAIGN / 'posttraining_evaluation')]:
        frozen[name] = source_binding(bindings, directory / 'frozen-selections.json')
        audit_selection(directory, frozen[name])
    assert set(frozen['pilots']['arms']) == set(ARMS[1:])
    assert frozen['base']['contract_sha256'] == frozen['pilots']['contract_sha256']
    joint_proof = source_binding(bindings, root / 'report/joint_selection_audit.json')
    assert joint_proof['state'] == 'passed' and joint_proof['common_screen_streams_exact']
    assert all(joint_proof['no_confirmation_directories_at_first_freeze'].values())
    assert joint_proof['frozen_sha256'] == file_hash(CAMPAIGN / 'posttraining_evaluation/frozen-selections.json')
    source_binding(bindings, CAMPAIGN / 'posttraining_evaluation/evaluation_counter_scope_amendment.json')
    pilot_pin = source_binding(bindings, CAMPAIGN / 'posttraining_evaluation/evaluation_release.json')
    base_inputs = source_binding(bindings, CAMPAIGN / 'few_step/inputs.json')
    assert base_inputs['arms']['ELF-Base']['ema_state_hash'] == original['ema_state_hash']
    assert base_inputs['arms']['ELF-Base']['checkpoint_sha256'] == original['checkpoint_sha256']
    base_release = read_json(CAMPAIGN / 'few_step/ELF-Base/screening_completed.json')['identity']['release']
    release_paths = [CAMPAIGN / 'evaluation_releases' / base_release, Path(pilot_pin['release'])]
    for release in release_paths:
        manifest = source_binding(bindings, release / 'release.json')
        assert manifest['commit'] == release.name
        assert all(file_hash(release / name) == digest for name, digest in manifest['files'].items())
    unchanged = ['src/train_step.py', 'src/modules/model.py', 'src/utils/sampling_utils.py',
        'src/utils/generation_utils.py', 'src/utils/metrics_utils.py', 'pivot_eval/common.py',
        'pivot_eval/run.py', 'pivot_eval/latency.py']
    assert all(file_hash(release_paths[0] / name) == file_hash(release_paths[1] / name) for name in unchanged)
    checkpoints, diagnostics, update_times = {}, {}, {}
    for arm in ARMS:
        directory = CAMPAIGN / ('few_step' if arm == 'ELF-Base' else 'posttraining_evaluation')
        label = 'base' if arm == 'ELF-Base' else ('control' if arm == 'ELF-Continue' else 'predce')
        audit = source_binding(bindings, root / 'report' / f'{label}_evaluation_audit.json')
        assert audit['state'] == 'passed' and not audit['missing']
        assert audit['arm'] == arm and audit['screen_points'] == 56
        choices = frozen['base' if arm == 'ELF-Base' else 'pilots']['arms'][arm]
        settings = sum(len(p['selected']) for p in choices.values())
        assert 8 <= settings <= 16
        assert audit['confirmation_seed_points'] == settings * 3
        assert len(audit['latency']) == settings
        assert len(list((directory / arm / 'screening').glob('*/sc_*/seed_*/metrics.json'))) == 56
        assert len(list((directory / arm / 'confirmation').glob('*/sc_*/seed_*/metrics.json'))) == settings * 3
        assert len(list((directory / arm / 'latency').glob('*/sc_*/latency.json'))) == settings
        for point in audit['points']:
            assert file_hash(point['metrics']) == point['metrics_sha256']
            assert point['state'] == 'passed', 'A numerical failure needs explicit report support'
            assert point['identity']['release'] == (base_release if arm == 'ELF-Base' else pilot_pin['source_commit'])
            location = Path(point['metrics'])
            identity = point['identity']
            assert identity['arm'] == arm == location.parents[4].name
            assert identity['cell'] == location.parents[2].name
            assert identity['sc_cfg'] == float(location.parents[1].name.removeprefix('sc_'))
            assert identity['seed'] == int(location.parent.name.removeprefix('seed_'))
            assert identity['stage'] == location.parents[3].name
            measured_point = read_json(location)
            assert all(file_hash(location.parent / name) == digest for name, digest in measured_point['artifact_hashes'].items())
            generation = read_json(location.parent / 'generation.json')
            gamma = measured_point['sde_gamma']
            clipped = []
            for part in generation['rank_records']:
                for trace in part['traces']:
                    grid = trace['time_grid']
                    count = sum(not 0 <= 1 - gamma * (b - a) <= 1
                                for a, b in zip(grid[:-2], grid[1:-1])) if identity['cell'].startswith('SDE') else 0
                    assert count == trace['sde_alpha_clipped_count']
                    clipped.append(count)
            clipping.append({'arm': arm, 'cell': identity['cell'], 'stage': identity['stage'],
                'sc_cfg': identity['sc_cfg'], 'seed': identity['seed'], 'per_batch_clipped_alpha_counts': clipped})
        for point in audit['latency']:
            assert point['state'] == 'passed' and file_hash(point['path']) == point['sha256']
            location = Path(point['path'])
            latency = read_json(location)
            identity = latency['identity']
            assert file_hash(location.parent / 'samples.jsonl') == latency['samples_sha256']
            assert identity['arm'] == arm == location.parents[3].name
            assert identity['cell'] == location.parents[1].name
            assert identity['sc_cfg'] == float(location.parent.name.removeprefix('sc_'))
        marker = source_binding(bindings, directory / arm / 'confirm_latency_completed.json')
        assert marker['state'] == 'completed' and marker['ema_unchanged']
        audits[arm] = audit
        if arm == 'ELF-Base':
            continue
        initial = source_binding(bindings, root / arm / 'initialization.json')
        done = source_binding(bindings, root / arm / 'completed.json')
        inputs = source_binding(bindings, root / arm / 'evaluation-inputs.json')
        assert initial['initial_live_hash'] == initial['initial_ema_hash'] == original['ema_state_hash']
        assert done['updates'] == done['schedule']['completed_updates'] == 2000
        assert done['example_visits'] == 1024000 and done['nominal_token_positions'] == 1048576000
        assert done['actual_nonpadding_positions'] == 979659723
        assert done['encoder_unchanged'] and done['schedule']['last_applied_lr'] == 1e-5
        assert done['identity']['plan_sha256'] == file_hash(root / 'POSTTRAIN_PLAN.json')
        spec = inputs['arms'][arm]
        assert inputs['contract'] == base_inputs['contract'] == plan['shared_evaluation_contract']
        assert inputs['t5'] == base_inputs['t5'] and inputs['evaluator'] == base_inputs['evaluator']
        assert spec['encoder_hash'] == original['encoder_hash'] and spec['vocab_size'] == 32100
        assert (spec['latent_mean'], spec['latent_std']) == (0., .2)
        assert spec['step'] == 2000 and spec['epoch'] == 0 and spec['final_checkpoint_only']
        assert spec['ema_state_hash'] == done['final_ema_hash']
        assert file_hash(spec['checkpoint']) == spec['checkpoint_sha256']
        training_path = root / 'report/control_training_audit_final.json' if arm == 'ELF-Continue' else CAMPAIGN / 'goal3_training_audit_through_002000.json'
        training = source_binding(bindings, training_path)
        assert training['status'] == 'passed' and training['through_update'] == 2000
        assert training['production_source_commit'] == plan['production_source_commit']
        rank_logs = []
        for log in training['rank_log_prefixes']:
            assert log['logical_updates_verified'] == log['complete_records_in_scope'] == 2000
            assert not log['duplicate_update_counts']
            assert file_hash(log['path']) == log['verified_prefix_sha256']
            rank_logs.append([json.loads(line) for line in Path(log['path']).read_text().splitlines()])
        diagnostics[arm] = []
        for update in [0, 500, 1000, 2000]:
            value = source_binding(bindings, root / arm / f'diagnostics_{update:06d}.json')
            assert value['update'] == update and value['diagnostic_rows'] == 512
            diagnostics[arm].append(value)
        logs = [json.loads(line) for line in (root / arm / 'updates.jsonl').read_text().splitlines()]
        assert [p['update'] for p in logs] == list(range(1, 2001))
        assert len(rank_logs) == 8
        assert all([p['update'] for p in records] == list(range(1, 2001)) for records in rank_logs)
        times = [max(p['update_seconds'] for p in records) for records in zip(*rank_logs)]
        assert all(t > 0 and math.isfinite(t) for t in times)
        update_times[arm] = {'n': len(times), 'mean': statistics.mean(times),
            'sample_sd': statistics.stdev(times), 'median': statistics.median(times),
            'sum': sum(times), 'process_wall_seconds': done['ended'] - done['started'],
            'peak_allocated_bytes_max_rank': max(p['cuda_peak_allocated_bytes'] for records in rank_logs for p in records),
            'timing_convention': 'Maximum of eight synchronized per-rank full update timers at each update'}
        checkpoints[arm] = {'completed': done, 'inputs': spec, 'training_audit': training}
    assert all(audits[arm]['common_streams'] == audits['ELF-Base']['common_streams'] for arm in ARMS[1:])
    assert len(audits['ELF-Base']['common_streams']) == 32
    for a, b in zip(diagnostics['ELF-Continue'], diagnostics['ELF-PredCE']):
        assert a['randomness'] == b['randomness'] and a['settings'] == b['settings']
        assert a['data_plan_sha256'] == b['data_plan_sha256']
    architecture = source_binding(bindings, root / 'report/final_checkpoint_architecture_optimizer_audit.json')
    assert architecture['state'] == 'passed'
    treatment_architecture = source_binding(bindings, CAMPAIGN / 'goal3_final_architecture_optimizer_audit.json')
    assert treatment_architecture['state'] == 'passed'
    assert treatment_architecture['existing_parameter_keys_only'] == 167
    assert treatment_architecture['parameter_count'] == 104579940
    pairing = source_binding(bindings, CAMPAIGN / 'goal3_data_rng_pairing_final.json')
    assert pairing['status'] == 'passed' and len(pairing['recovery_RNG_pairs']) == 8
    atomic_json(destination / 'evidence_bindings.json', bindings)
    atomic_json(destination / 'retained_sde_clipping_audit.json', {
        'state': 'passed', 'points': clipping,
        'scope': 'Original clipped SDE update retained; recorded counts independently rebuilt from every actual grid'})
    runtime_manifests = {}
    for directory in [CAMPAIGN / 'few_step', CAMPAIGN / 'posttraining_evaluation']:
        for path in sorted(directory.glob('runtime-*.json')):
            runtime_manifests[str(path)] = {'sha256': file_hash(path), 'metadata': read_json(path)}
    atomic_json(destination / 'runtime_manifests.json', runtime_manifests)
    atomic_json(destination / 'training_runtime.json', update_times)
    atomic_json(destination / 'common_random_stream_verification.json', {
        'state': 'passed', 'layouts': 32, 'arms': ARMS,
        'actual_recorded_stream_hashes': audits['ELF-Base']['common_streams'],
        'scope': 'All scales and arms share actual streams within each cell/seed/layout; different N paths are not equated'})
    atomic_json(destination / 'output_accounting.json', [
        {'arm': arm, 'screen_settings': 56, 'screen_requested_and_retained': 14000,
         'confirmation_settings': len(audits[arm]['latency']),
         'confirmation_requested_and_retained': audits[arm]['confirmation_seed_points'] * 1000,
         'benchmark_warmup_outputs_retained': len(audits[arm]['latency']) * 5 * 65,
         'benchmark_timed_outputs_retained': len(audits[arm]['latency']) * 20 * 65,
         'quality_and_benchmark_outputs_have_separate_roles': True} for arm in ARMS])
    return plan, checkpoints, diagnostics, update_times, audits, frozen


def allocation_accounting(destination):
    entries = read_json(CAMPAIGN / 'allocations.json')['jobs']
    rows, jobs, seen, events = [], [], set(), []
    for entry in entries:
        assert entry['id'] not in seen
        seen.add(entry['id'])
        job = jobs_from_output(subprocess.check_output(['eai', 'job', 'get', '--account', ACCOUNT,
                                 entry['id'], '--format', 'json'], text=True))[0]
        assert job['account'] == ACCOUNT and not job['alive'], 'Final costs need terminal allocations'
        assert (job['resources']['gpu'], job['resources']['cpu'], job['resources']['mem']) == (8, 64, 512)
        jobs.append(job)
        for run in job['runs']:
            if not run.get('startedOn'):
                seconds = 0.
            else:
                assert run.get('endedOn')
                start = datetime.fromisoformat(run['startedOn'].replace('Z', '+00:00')).timestamp()
                end = datetime.fromisoformat(run['endedOn'].replace('Z', '+00:00')).timestamp()
                seconds = end - start
                assert seconds >= 0
                events += [(start, 1), (end, -1)]
            rows.append({'job_id': job['id'], 'run_id': run['id'], 'goal': entry['goal'],
                'phase': entry['phase'], 'arm': entry.get('arm'), 'state': run['state'],
                'account': ACCOUNT, 'allocated_seconds': seconds,
                'allocated_gpu_hours': seconds * 8 / 3600,
                'shared_smoke': entry['phase'] == 'smoke',
                'shared_base_saved_l2_l5_workflow': entry['goal'] == 1})
    alive = peak = 0
    for _, change in sorted(events):
        alive += change
        peak = max(peak, alive)
    assert peak <= 2 and alive == 0
    atomic_json(destination / 'allocated_compute.json', rows)
    atomic_json(destination / 'terminal_scheduler.json', jobs)
    atomic_json(destination / 'allocation_cap_audit.json', {'state': 'passed', 'peak_running_allocations': peak,
        'physical_run_ids_unique': len({r['run_id'] for r in rows}) == len(rows),
        'scope': 'Scheduler running intervals; submit-time alive/queued guard is retained in each frozen submission'})
    return rows


def supplementary_tables(root, tables, destination, costs, diagnostics):
    seeds = []
    for arm, directory in [('ELF-Base', CAMPAIGN / 'few_step'),
                            ('ELF-Continue', CAMPAIGN / 'posttraining_evaluation'),
                            ('ELF-PredCE', CAMPAIGN / 'posttraining_evaluation')]:
        for phase in ['screening', 'confirmation']:
            for path in sorted((directory / arm / phase).glob('*/sc_*/seed_*/metrics.json')):
                value = read_json(path)
                seeds.append(value | {'phase': phase, 'metrics_path': str(path), 'sha256': file_hash(path)})
    atomic_json(destination / 'all_per_seed_metrics.json', seeds)
    headers = ['Model', 'Phase', 'Cell', 'SC', 'Seed', 'Requested/generated', 'Nonempty',
        'PPL scored', 'Entropy undefined', '4-gram undefined', 'Empty %', 'Exact dup %', 'Length before/after cap']
    rows = [[r['arm'], r['phase'], r['cell'], r['sc_cfg'], r['seed'],
        f"{r['requested_count']}/{r['generated_count']}", r['nonempty_count'], r['ppl_scored_count'],
        r['generated_count'] - r['entropy_scored_count'], r['generated_count'] - r['repeated_4gram_fraction_defined_count'],
        number(r['empty_fraction'], 100), number(r['duplicate_text_rate'], 100),
        f"{number(r['gpt2_length_before'], digits=2)}/{number(r['gpt2_length_after'], digits=2)}"] for r in seeds]
    (destination / 'all_counts_lengths.md').write_text('\n'.join(['# Every measured output group', '',
        'Exact duplicates use the retained nonempty-output denominator. Undefined counts retain empty/short outputs.', ''] + markdown_table(headers, rows)) + '\n')
    screen_rows = [[r['arm'], r['cell'], r['sc_cfg'], number(r['gen_ppl']), number(r['entropy']),
        number(r['repeated_4gram_fraction'], 100), r['numerical_status']] for r in tables['screening']]
    (destination / 'all_screening.md').write_text('\n'.join(['# All fixed screens', '',
        '250 outputs at seed10 per setting. Screening is separate from three-seed confirmation.', ''] +
        markdown_table(['Model', 'Cell', 'SC', 'GenPPL', 'Entropy', 'Repeated4 %', 'Numerics'], screen_rows)) + '\n')
    atomic_json(destination / 'diagnostics_all_milestones.json', diagnostics)
    near = []
    by_key = {(r['arm'], r['cell'], r['sc_cfg']): r for r in costs}
    for p in tables['paired_differences']:
        if not p['near_matched_entropy_repetition_filter']:
            continue
        a, b = p['left'], p['right']
        left = by_key[a['arm'], a['cell'], a['sc_cfg']]
        right = by_key[b['arm'], b['cell'], b['sc_cfg']]
        near.append(p | {'left_batch1_seconds': left['batch1_seconds'], 'right_batch1_seconds': right['batch1_seconds'],
            'batch1_time_ratio_left_over_right': left['batch1_seconds'] / right['batch1_seconds'],
            'eight_gpu_useful_token_rate_ratio_left_over_right': left['eight_gpu_batch8_useful_tokens_per_second'] / right['eight_gpu_batch8_useful_tokens_per_second']})
    atomic_json(destination / 'all_descriptively_comparable_pairs.json', near)
    return seeds, near


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--decisions', type=Path, required=True)
    args = parser.parse_args()
    root, destination = args.root, args.root / 'report_final'
    destination.mkdir(exist_ok=True)
    decisions = read_json(args.decisions)
    assert all(isinstance(decisions.get(k), str) and len(decisions[k]) > 80 for k in ['control', 'combined'])
    assert decisions['evidence_reviewed'] is True
    plan, checkpoints, diagnostics, runtime, audits, frozen = validate_evidence(root, destination)
    provenance = read_json(root / 'INPUTS.json')
    tables = {name: read_json(args.tables / f'{name}.json') for name in
              ['screening', 'confirmation', 'latency', 'paired_differences', 'sources', 'screening_frontiers']}
    assert len(tables['screening']) == 168
    for point in tables['confirmation']:
        for metric in METRICS:
            verify_statistics(point[metric])
    for pair in tables['paired_differences']:
        for value in pair['deltas_left_minus_right'].values():
            verify_statistics(value)
        verify_statistics(pair['delta_repetition_percentage_points'])
    for path, digest in tables['sources'].items():
        assert file_hash(path) == digest
    costs = read_json(args.tables / 'quality_cost.json')
    allocations = allocation_accounting(destination)
    seeds, near = supplementary_tables(root, tables, destination, costs, diagnostics)
    for combined in [False, True]:
        arms = ARMS if combined else ARMS[:2]
        title = 'ELF post-training: Base, Continue and PredCE' if combined else 'ELF continuation pilot: Base versus Continue'
        filename = 'POSTTRAIN_RESULTS.md' if combined else 'CONTINUATION_RESULTS.md'
        decision = decisions['combined' if combined else 'control']
        lines = ['# ' + title, '', '**Complete fixed pilot.** ' + decision, '',
            'This is an exploratory experiment with one training seed (42). Error bars, sample SD and SE below describe three inference seeds (20/21/22), not training-seed uncertainty.', '',
            '## Registered experiment and provenance', '',
            'The untouched reference is the released ELF-B OWT EMA at original pretraining update 95,085, revision 146f84133c1389bfd4ef47f14ec7a955da22faa7. Both new models strict-loaded that EMA as live weights, cloned a new EMA, and started fresh native Muon/auxiliary Adam, schedule and local counter. No saved L2/L5 or adapted T5 initialized either arm.', '',
            f"Training release `{plan['production_source_commit']}`; [frozen plan](POSTTRAIN_PLAN.json), SHA256 `{file_hash(root / 'POSTTRAIN_PLAN.json')}`. The original source reference is yashizhang/ELF@d2070e21e866ce6833ea02a8a891e5c3af8cc5a5; all named native integration paths retain its mathematics.", '',
            f"Original released EMA hash `{provenance['ELF-Base']['ema_state_hash']}`; original checkpoint file SHA256 `{provenance['ELF-Base']['checkpoint_sha256']}`. Original T5/tokenizer directory content hash `{provenance['encoder_manifest']['content_hash']}`; frozen encoder tensor-state hash `{checkpoints['ELF-Continue']['completed']['encoder_state_hash']}`; GPT2-large evaluator content hash `{provenance['evaluator']['content_hash']}`. [Input manifests and exact retained paths](INPUTS.json) preserve the 32,100-token vocabulary and complete component file hashes.", '',
            'Each pilot ran exactly 2,000 updates, global batch 512 (64/rank on 8 H100), length 1024, accumulation 1, LR peak 1e-4, 100-update warm-up then cosine to 1e-5, global clipping 1, FP32 weights/optimizer and BF16 forwards. EMA decay 0.99 is shared. The original frozen/eval T5-small, tokenizer, scalar mean 0/std 0.2 and native dropout configuration remain unchanged. Final update 2,000 EMA is the sole evaluated checkpoint; live weights are retained only for provenance.', '',
            'Continue retains the native 0.2 decoder/0.8 denoiser branch, reductions, learned guidance and stop-gradients and has coefficient 0 with no auxiliary optimization forward. PredCE differs only by coefficient 0.05 and its predicted-latent decoder CE computation. Native losses remain present; there is one joint backward/optimizer step. Native base draws/data order are paired, and auxiliary forwards preserve the base RNG stream.', '',
            'Both pilots visited the same 1,024,000 unique source rows in the pinned OWT permutation: 1,048,576,000 nominal positions and 979,659,723 actual valid positions each. PredCE additionally supervised 64,000 existing batch rows / 61,200,356 valid selected positions; those are not new source visits. The 512 diagnostic rows are disjoint from these pilot updates, without a claim that original pretraining never saw them.', '',
            'The disposable shared eight-H100 smoke passed 20 updates per arm plus replay: exact native loss/gradient parity on all ranks, auxiliary gradient routes, globally weighted empty/uneven-rank cases, T5 immutability, paired draws and exact deterministic-backend recovery. This does not claim bitwise production reproducibility. Every 250-update recovery, optimizer shard, cursor, RNG and final schedule state passed independent inspection.', '',
            '## Confirmed generation quality', '',
            'ODE-8 is primary. N counts denoiser forwards; every sample also uses one final decoder forward (N+1 total). ODE 4/8/16 and SDE 4/8/16/32 use the retained sampler; SDE gamma is 1.5 except SDE 64 gamma 1.0. The SDE rows are therefore not a pure step-count-only sweep. Ordinary CFG is 1, learned SC-CFG reaches the final decoder, latent length 1024, noise scale 2, logit-normal times (-1.5,0.8), conversion floor 0.05, argmax and original EOS masking are fixed. Every measured state/scale check was finite; [original SDE alpha clipping](report_final/retained_sde_clipping_audit.json) is retained and independently checked.', '',
            f"Every model screened all 56 registered settings at 250 outputs/seed 10. Continue and PredCE choices were frozen together at `{frozen['pilots']['frozen_at_utc']}` before either confirmation. Per cell: mandatory SC 3 plus the minimum-GenPPL point in entropy [5.10,5.20], otherwise closest to that band, then repetition/scale tie breaks; deduplicate without filling. No setting was refined or added after confirmation.", '',
            'Generation uses BF16 forwards with FP32 latents. GenPPL uses the retained GPT2-large evaluator (BF16 weights, FP32 token NLL, FP64 weighted aggregation): exp(total weighted evaluator NLL / total scored-token weight), including the repository first-EOS padding weight. Empty text stays in generated counts and follows scorer exclusion rules; it is never assigned zero NLL. Entropy is the mean per-output natural-log unigram entropy on GPT2 tokens after the 1024-token cap. Repetition is mean 1 − unique_4grams/total_4grams, undefined below four tokens. Lower GenPPL must be read with entropy, repetition, lengths and empty counts. Values below are seed means ± sample SD; every per-seed value, SE and paired delta remains in the linked tables.', '']
        rows = [[p['arm'], p['cell'], p['sc_cfg'], estimate(p['gen_ppl'], digits=3),
                 estimate(p['entropy']), estimate(p['repeated_4gram_fraction'], 100)]
                for p in tables['confirmation'] if p['arm'] in arms]
        lines += markdown_table(['Model', 'Cell', 'SC', 'GenPPL mean ± SD', 'Entropy mean ± SD', 'Repeated4 % mean ± SD'], rows)
        lines += ['', f"[All 168 screening points](report_final/all_screening.md); [all confirmation means/SD/SE]({args.tables.relative_to(root)}/confirmation.csv); [every per-seed metric](report_final/all_per_seed_metrics.json); [counts, empties, duplicates, undefined values and cap lengths](report_final/all_counts_lengths.md). All bad observed points remain included. [Output accounting](report_final/output_accounting.json) separates screening/confirmation from the required warm-up/timed benchmark outputs.", '',
            'The following quality-output totals retain empty and undefined cases; they do not include the separate latency streams.', '']
        count_rows = []
        for arm in arms:
            for phase in ['screening', 'confirmation']:
                selected_rows = [p for p in seeds if p['arm'] == arm and p['phase'] == phase]
                total = lambda name: sum(p[name] for p in selected_rows)
                count_rows.append([arm, phase, total('requested_count'), total('generated_count'), total('nonempty_count'),
                    total('ppl_scored_count'), total('generated_count') - total('entropy_scored_count'),
                    total('generated_count') - total('repeated_4gram_fraction_defined_count')])
        lines += markdown_table(['Model', 'Phase', 'Requested', 'Generated', 'Nonempty', 'PPL scored',
            'Entropy undefined', 'Repeated4 undefined'], count_rows)
        lines += ['',
            '## Paired inference-seed contrasts', '',
            'The scientific auxiliary-loss contrast is PredCE minus Continue. Improvement over Base alone does not isolate the new token loss. Pairing uses the same inference-seed labels; actual initial/noise/time-grid streams match exactly across arms within each cell/layout, including 32 screen/confirmation layouts. Different N have different paths. The following same-cell SC 3 contrasts give mean ± sample SD, with SE in parentheses.', '']
        rows = []
        for p in tables['paired_differences']:
            if not p['matched_sc3'] or any(p[k]['arm'] not in arms for k in ['left', 'right']):
                continue
            d = p['deltas_left_minus_right']
            vals = [f"{estimate(d[k], factor)} (SE {number(d[k]['se'], factor)})"
                    for k, factor in [('gen_ppl', 1), ('entropy', 1), ('repeated_4gram_fraction', 100)]]
            rows.append([p['left']['cell'], p['left']['arm'] + ' − ' + p['right']['arm'], *vals])
        lines += markdown_table(['Cell', 'Contrast', 'Δ GenPPL', 'Δ entropy', 'Δ repetition pp'], rows)
        comparable = [p for p in near if all(p[k]['arm'] in arms for k in ['left', 'right'])]
        lower = [p for p in comparable if int(p['left']['cell'].split('-')[1]) < int(p['right']['cell'].split('-')[1])]
        lines += ['', f"There are {len(comparable)} measured cross-model same-sampler pairs passing the descriptive |Δentropy|≤0.02 and |Δrepetition|≤1 percentage-point filter; {len(lower)} have fewer denoiser updates on the left. This is not a significance test or proof of equal quality. [Every comparable pair with all metric deltas, uncertainty and measured cost ratios](report_final/all_descriptively_comparable_pairs.json) is retained. No interpolated equality or complete-frontier claim is made.", '',
            f"Per-cell measured empirical nondominated screen sets are in [{args.tables.relative_to(root)}/screening_frontiers.json]({args.tables.relative_to(root)}/screening_frontiers.json); all observed points are also plotted by cell/sampler. [Fixed seed 20 IDs 0–2 for every confirmed setting]({args.tables.relative_to(root)}/fixed_qualitative.html) retain unselected text, including any empties.", '',
            '## Measured inference cost', '',
            'Every setting has 5 warm-up and 20 timed repetitions for batch 1 on one H100 and for 8 outputs/rank across 8 H100 (64 outputs/repetition). Synchronized generation includes random schedule/noise, denoising, final decoder, argmax and EOS masking; it excludes loading, compilation, tokenization, GPT2 scoring and audit hashing. T5 encoding is not executed for unconditional generation. Tokens/s count nonempty GPT2 tokens after the cap and are reported with lengths/empty rates. Step counts alone do not establish a speedup.', '']
        rows = [[p['arm'], p['cell'], p['sc_cfg'], f"{p['denoising_calls']}+{p['final_decoding_calls']}",
                 number(p['batch1_seconds']), number(p['eight_gpu_batch8_seconds']),
                 number(p['eight_gpu_batch8_useful_tokens_per_second'], digits=1),
                 number(p['eight_gpu_batch8_mean_gpt2_tokens'], digits=1), number(p['eight_gpu_batch8_empty_fraction'], 100)]
                for p in costs if p['arm'] in arms]
        lines += markdown_table(['Model', 'Cell', 'SC', 'Denoise+decode calls', 'Batch1 s', '8GPU batch64 s', 'Useful tokens/s', 'Benchmark length', 'Empty %'], rows)
        lines += ['', f"[Full cost table]({args.tables.relative_to(root)}/quality_cost.csv) and raw latency artifacts retain every repetition, output and summary SD/SE. [Control/Base cost and quality figures](report/figures.json) and [three-model per-cell figures]({args.tables.relative_to(root)}) plot actual measured operating points.", '',
            '## Every measured sampling cell', '',
            'Screen points and all frozen confirmation points remain visible. Confirmation error bars are inference-seed sample SD.', '']
        image_prefix = args.tables.relative_to(root).as_posix() if combined else 'report'
        def plot_name(cell, extension):
            return f'{image_prefix}/{cell if combined else "tradeoff-" + cell}.{extension}'
        lines += markdown_table(['Cell', 'PNG', 'PDF', 'SVG'], [[cell] + [
            f'[{extension.upper()}]({plot_name(cell, extension)})' for extension in ['png', 'pdf', 'svg']] for cell in CELLS])
        lines += ['', f"![Primary ODE-8 measured points]({plot_name('ODE-8', 'png')})", '',
            f"![High-budget SDE-32 measured points]({plot_name('SDE-32', 'png')})", '',
            '## Recoverability diagnostics and training cost', '',
            'All four fixed EMA milestones (0/500/1000/2000) use identical 512 rows, masks, input IDs, fixed noise, SC-CFG 1 and t = 0.1/0.3/0.5/0.7/0.9. The actual shared ELF decoder receives predicted normalized latents at time 1. True-clean-latent accuracy and native corrupted decoder CE provide context. These are known-corruption recoverability measurements and do not measure unconditional generation quality. No milestone selected the final checkpoint.', '',
            'Native decoder CE retains the original per-rank token mean followed by the rank mean (`native_rank_mean_loss`). Its separately logged global-token-mean CE is context only. [Every diagnostic milestone/time and both reductions](report_final/diagnostics_all_milestones.json); [trajectory plot](report/diagnostic_trajectories.png); [CSV](report/shared_diagnostic_trajectories.csv).', '']
        diagnostic_rows = []
        for arm in arms[1:]:
            for d in diagnostics[arm]:
                for p in d['per_time']:
                    diagnostic_rows.append([arm, d['update'], p['t'], number(p['native_denoiser_loss']),
                        number(d['native_noisy_decoder']['native_rank_mean_loss']),
                        number(p['predicted_latent_decoder']['ce']),
                        number(p['predicted_latent_decoder']['accuracy'], 100),
                        number(d['clean_latent_decoder']['accuracy'], 100)])
        lines += markdown_table(['Model', 'Update', 't', 'Native denoiser loss', 'Native decoder CE',
            'Predicted-latent CE', 'Token accuracy %', 'True-clean accuracy %'], diagnostic_rows)
        lines += ['']
        rows = []
        for arm in arms[1:]:
            r = runtime[arm]
            rows.append([arm, number(r['mean']), number(r['sample_sd']), number(r['median']),
                         number(r['process_wall_seconds'], digits=2), number(r['peak_allocated_bytes_max_rank'] / 2**30, digits=2)])
        lines += markdown_table(['Model', 'Full update mean s', 'Update SD s', 'Median s', 'Process wall s', 'Peak allocated GiB/GPU'], rows)
        overhead = runtime['ELF-PredCE']['mean'] / runtime['ELF-Continue']['mean'] - 1
        lines += ['', f"PredCE's mean complete-update time is {overhead * 100:.2f}% greater than Continue in these allocations. Full update timing includes data, frozen encoder, native/auxiliary forwards, backward, optimizer and communication; process wall time additionally includes setup/diagnostics/checkpoints. Concurrent hardware/allocation effects remain possible. Stage times are descriptive and are never added to physical allocation GPU-hours.", '']
        relevant = allocations if combined else [a for a in allocations if a['goal'] == 2]
        rows = [[r['job_id'], r['goal'], r['phase'], r['state'], number(r['allocated_seconds'], digits=1),
                 number(r['allocated_gpu_hours'])] for r in relevant]
        lines += markdown_table(['Physical job', 'Goal', 'Phase', 'Terminal state', 'Allocated s', 'GPU-hours'], rows)
        lines += ['', f"Physical GPU-hours shown: **{sum(r['allocated_gpu_hours'] for r in relevant):.4f}**. Every job/run is charged once, including failed attempts and the shared smoke once. Queue time is excluded. {'Goal 1 allocations jointly cover the single Base evaluation and saved L2/L5; no arbitrary per-model split is claimed.' if combined else 'These are Goal 2 costs, including shared smoke once; the reused Base evaluation belongs to the shared Goal 1 allocations listed in the combined report.'} [Complete physical ledger](report_final/allocated_compute.json); [terminal scheduler evidence](report_final/terminal_scheduler.json). All requests used account snow.research.er, 8 H100/64 CPU/512 GB; scheduler running intervals never exceed two campaign allocations.", '',
            '## Final weights and execution limits', '']
        for arm in arms[1:]:
            done, spec = checkpoints[arm]['completed'], checkpoints[arm]['inputs']
            lines += [f"**{arm}** final EMA `{done['final_ema_hash']}`; final live `{done['final_live_hash']}`; checkpoint file SHA256 `{spec['checkpoint_sha256']}`. [Evaluation binding]({arm}/evaluation-inputs.json). The local counter is 2,000/epoch 0 and last applied LR 1e-5; original 95,085/epoch 5 metadata remains separate.", '']
        lines += ['The strict-loaded control has the original 104,579,940 parameters /167 state keys; backbone and both existing heads moved. Native Muon momentum 0.95 and auxiliary Adam betas (0.9,0.999), epsilon 1e-8, weight decay 0 and FP32 states were verified across every optimizer shard. No new module or encoder adaptation was used.', '',
            'Historical generated text did not exactly replay in the current tested environment; the retained review preserves that drift and both 64-example comparisons. New Base results were measured once, under the same current sampler/scorer/input/precision contract as the pilots, and current retained-runner latent/token replay passed. Historical text was not substituted as a new baseline. [Replay review](../elf_pivot_20261116/few_step/REPLAY_REVIEW.json).', '',
            'One control preflight failed before any screen output because the draw observer included compiler-private random allocations. Its cost/logs are retained. The tested observer-scope correction changed no model, sampler, scorer, warm-up, selection or precision mathematics; both pilots were pinned to 58ad4e2 before their first measurements. [Amendment proof](../elf_pivot_20261116/posttraining_evaluation/evaluation_counter_scope_amendment.json).', '',
            'The earlier Method B G08.6 preproduction-verification limitation remains historical and unresolved. GenPPL/entropy/repetition do not exhaust semantic quality. One training seed cannot establish training variance or broad superiority. No extension, extra seed, LR/lambda/gamma sweep, T5 adaptation or follow-up training was launched. Any larger experiment is a recommendation requiring a separate task.', '',
            f"Evidence/source hashes and complete acceptance checks: [final audit](report_final/completion_audit.json); [retained runtime/environment manifests](report_final/runtime_manifests.json). Report generated {datetime.now(timezone.utc).isoformat()}.", '']
        (root / filename).write_text('\n'.join(lines))
    local_links = verify_local_links(root, [root / name for name in
        ['CONTINUATION_RESULTS.md', 'POSTTRAIN_RESULTS.md']], destination / 'completion_audit.json')
    atomic_json(destination / 'report_links_audit.json', {'state': 'passed', 'links': local_links})
    atomic_json(destination / 'comparison_artifact_hashes.json', {
        str(path.relative_to(root)): file_hash(path) for path in sorted(args.tables.iterdir()) if path.is_file()})
    source_dir = destination / 'report_sources'
    source_dir.mkdir(exist_ok=True)
    sources = [Path(__file__), Path(__file__).with_name('report.py'), Path(__file__).with_name('audit_evaluation.py'),
               Path(__file__).with_name('selection_audit.py'), Path(__file__).with_name('evaluate.py'),
               CAMPAIGN / 'goal3_analysis.py', args.decisions]
    for path in sources:
        shutil.copyfile(path, source_dir / path.name)
    atomic_json(destination / 'completion_audit.json', {
        'goal2_complete': True, 'three_way_evidence_complete': True,
        'requirements': ['original released EMA/T5/tokenizer/normalization provenance',
            'shared smoke native parity, routes, reductions, RNG and recovery',
            'fixed2000 updates, final EMA only, all recovery/optimizer/schedule/data audits',
            'all four512-row diagnostic milestones and actual native losses',
            '56 screens/14000 outputs per model and one reused Base',
            'joint two-pilot frozen bounded selections before confirmation',
            'all1000-output seeds20/21/22 for each frozen setting',
            'all outputs/counts/caps/duplicates/entropy/repetition/NLL/calls retokenized and audited',
            'both latency layouts,5 warmups/20 timed repetitions with every output',
            'all32 actual stream layouts identical across models within cells',
            'mean/sampleSD/SE, paired contrasts, all plots and fixed qualitative samples',
            'actual physical allocation accounting once including failures',
            'authored Base/Continue and three-way scientific decisions; one-training-seed limits'],
        'reports': {n: file_hash(root / n) for n in ['CONTINUATION_RESULTS.md', 'POSTTRAIN_RESULTS.md']},
        'reporting_sources': {str(p.relative_to(destination)): file_hash(p) for p in source_dir.iterdir()},
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'no_further_compute_launched': True})
    progress_audit = read_json(root / 'report/requirement_audit.json')
    for gate in progress_audit['requirements']:
        gate['state'] = 'verified'
    progress_audit.update({'goal_complete': True, 'scope': 'Complete fixed pilot; all final evidence independently audited',
        'final_acceptance_evidence': str(destination / 'completion_audit.json')})
    atomic_json(root / 'report/requirement_audit.json', progress_audit)
    print(json.dumps({'state': 'complete', 'reports': [str(root / n) for n in
          ['CONTINUATION_RESULTS.md', 'POSTTRAIN_RESULTS.md']], 'confirmed_settings': len(costs)}))


if __name__ == '__main__':
    main()

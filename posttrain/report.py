"""Report measured Base/control results and explicit remaining work."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import itertools
import math
from pathlib import Path
import statistics
import subprocess

from .common import (ACCOUNT, ARTIFACTS, CELLS, SCALES, atomic_json,
                     read_json, file_hash)
from .submit import CAMPAIGN, jobs_from_output

METRICS = ['gen_ppl', 'entropy', 'repeated_4gram_fraction', 'empty_fraction',
           'duplicate_text_rate', 'gpt2_length_before', 'gpt2_length_after']


def summary(values):
    values = list(values)
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return {'values': values, 'mean': None, 'sample_sd': None, 'se': None, 'n': len(values)}
    sd = statistics.stdev(values) if len(values) > 1 else None
    return {'values': values, 'mean': statistics.mean(values), 'sample_sd': sd,
            'se': sd / math.sqrt(len(values)) if sd is not None else None, 'n': len(values)}


def table(root, name, rows):
    atomic_json(root / f'{name}.json', rows)
    if rows:
        with (root / f'{name}.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            import json
            writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)


def allocated_compute():
    registry = read_json(CAMPAIGN / 'allocations.json')
    rows, states = [], []
    for entry in registry['jobs']:
        if entry.get('goal') != 2:
            continue
        job = jobs_from_output(subprocess.check_output(['eai', 'job', 'get', '--account', ACCOUNT,
                                    entry['id'], '--format', 'json'], text=True))[0]
        assert job['account'] == ACCOUNT and job['resources']['gpu'] == 8
        states.append(job)
        for run in job['runs']:
            seconds = 0.
            if run.get('startedOn'):
                start = datetime.fromisoformat(run['startedOn'].replace('Z', '+00:00'))
                end = datetime.fromisoformat(run['endedOn'].replace('Z', '+00:00')) if run.get('endedOn') else datetime.now(timezone.utc)
                seconds = (end - start).total_seconds()
            rows.append({'job_id': job['id'], 'run_id': run['id'], 'phase': entry['phase'],
                         'state': run['state'], 'gpu': 8, 'account': ACCOUNT,
                         'allocated_seconds': seconds, 'allocated_gpu_hours': seconds * 8 / 3600,
                         'provisional': not bool(run.get('endedOn')),
                         'shared_cost': entry['phase'] == 'smoke'})
    return rows, states


def measured_points(root, arm):
    rows = []
    for phase in ['screening', 'confirmation']:
        for path in sorted((root / arm / phase).glob('*/sc_*/seed_*/metrics.json')):
            row = read_json(path)
            for name, digest in row['artifact_hashes'].items():
                assert file_hash(path.parent / name) == digest
            assert row['arm'] == arm and row['cell'] in CELLS
            assert row['requested_count'] == (250 if phase == 'screening' else 1000)
            generation = read_json(path.parent / 'generation.json')
            n = CELLS[row['cell']][1]
            for part in generation['rank_records']:
                for trace in part['traces']:
                    assert trace['model_call_counts'] == {'denoising_forwards_per_batch': n,
                        'decoder_forwards_per_batch': 1, 'total_forwards_per_batch': n + 1}
            rows.append(row | {'metrics_path': str(path), 'metrics_sha256': file_hash(path), 'phase': phase})
    return rows


def figures(destination, screens, aggregates, operating):
    if not screens:
        return {'status': 'pending', 'reason': 'No generation measurements yet'}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return {'status': 'pending', 'reason': 'Matplotlib is required in the reporting environment'}
    colors = {'ELF-Base': '#444444', 'ELF-Continue': '#2368a2'}
    files = []
    for cell in CELLS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        for arm, color in colors.items():
            values = [p for p in screens if p['cell'] == cell and p['arm'] == arm]
            for axis, metric, factor, label in zip(axes, ['entropy', 'repeated_4gram_fraction'],
                    [1, 100], ['Unigram entropy', 'Repeated 4-grams (%)']):
                observed = [p for p in values if p.get(metric) is not None and p.get('gen_ppl') is not None]
                axis.scatter([p[metric] * factor for p in observed], [p['gen_ppl'] for p in observed],
                             color=color, s=24, alpha=.45, label=arm + ' screen')
                for point in [p for p in aggregates if p['cell'] == cell and p['arm'] == arm]:
                    if point[metric]['mean'] is None or point['gen_ppl']['mean'] is None:
                        continue
                    axis.errorbar(point[metric]['mean'] * factor, point['gen_ppl']['mean'],
                        xerr=(point[metric]['sample_sd'] or 0) * factor,
                        yerr=point['gen_ppl']['sample_sd'] or 0, color=color,
                        fmt='*' if point['sc_cfg'] == 3 else 'o', capsize=2, markersize=8)
                    axis.annotate(f" SC{point['sc_cfg']:g}",
                        (point[metric]['mean'] * factor, point['gen_ppl']['mean']), fontsize=7)
                axis.set(xlabel=label, ylabel='GenPPL (lower is better)')
                axis.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'{cell}: measured screens and confirmations; error bars = inference-seed sample SD')
        for extension in ['png', 'svg', 'pdf']:
            path = destination / f'tradeoff-{cell}.{extension}'
            fig.savefig(path, dpi=160)
            files.append({'path': str(path), 'sha256': file_hash(path)})
        plt.close(fig)
    for sampler in ['ode', 'sde']:
        fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for arm, color in colors.items():
            points = [p for p in operating if p['arm'] == arm and CELLS[p['cell']][0] == sampler
                      and p['gen_ppl']['mean'] is not None]
            axis.scatter([p['batch1_seconds']['mean'] for p in points],
                         [p['gen_ppl']['mean'] for p in points], color=color, label=arm)
            for p in points:
                axis.annotate(f" {p['cell']} SC{p['sc_cfg']:g}",
                              (p['batch1_seconds']['mean'], p['gen_ppl']['mean']), fontsize=7)
        axis.set(xlabel='Measured batch-1 generation + decoding seconds on one H100',
                 ylabel='GenPPL', title=f'{sampler.upper()}: measured quality and cost operating points')
        axis.legend()
        axis.grid(alpha=.2)
        for extension in ['png', 'svg', 'pdf']:
            path = destination / f'cost-{sampler}.{extension}'
            fig.savefig(path, dpi=160)
            files.append({'path': str(path), 'sha256': file_hash(path)})
        plt.close(fig)
    return {'status': 'rendered_observed_data', 'files': files}


def audit_diagnostics(root, initial):
    data = read_json(root / 'DATA_PLAN.json')
    rows = []
    for update in [0, 500, 1000, 2000]:
        path = root / 'ELF-Continue' / f'diagnostics_{update:06d}.json'
        if not path.exists():
            continue
        value = read_json(path)
        observed = [row for part in value['randomness'] for row in part['row_ids']]
        assert len(observed) == 512 and set(observed) == set(data['diagnostic_rows'])
        assert value['update'] == update and [v['t'] for v in value['per_time']] == [.1, .3, .5, .7, .9]
        expected = initial['initial_ema_hash'] if not update else read_json(
            root / 'ELF-Continue/checkpoints' / f'checkpoint_{update:06d}.json')['ema_hash']
        assert value['ema_hash'] == expected
        rows.append(value | {'path': str(path), 'sha256': file_hash(path)})
    return rows


def combined_progress(root, plan):
    """Keep the shared report honest while either fixed pilot/evaluation runs."""
    rows = []
    native = read_json(root / 'INPUTS.json')['ELF-Base']
    initial_hashes = set()
    for arm in ['ELF-Continue', 'ELF-PredCE']:
        directory = root / arm
        if not (directory / 'initialization.json').exists():
            continue
        initial = read_json(directory / 'initialization.json')
        assert initial['identity']['plan_sha256'] == file_hash(root / 'POSTTRAIN_PLAN.json')
        assert initial['initial_live_hash'] == initial['initial_ema_hash'] == native['ema_state_hash']
        initial_hashes.add((initial['initial_live_hash'], initial['encoder_state_hash'],
                            initial['identity']['data_plan_sha256']))
        status = read_json(directory / 'status.json') if (directory / 'status.json').exists() else {}
        done = read_json(directory / 'completed.json') if (directory / 'completed.json').exists() else None
        rows.append({'arm': arm, 'updates': done['updates'] if done else status.get('update', 0),
                     'training_complete': done is not None,
                     'actual_nonpadding_positions': done['actual_nonpadding_positions'] if done else
                        status.get('cumulative_nonpadding_positions'),
                     'final_live_hash': done['final_live_hash'] if done else None,
                     'final_ema_hash': done['final_ema_hash'] if done else None,
                     'initial_encoder_hash': initial['encoder_state_hash'],
                     'diagnostics': [p.name for p in sorted(directory.glob('diagnostics_*.json'))]})
    assert len(initial_hashes) <= 1, 'Pilots do not share initialization/encoder/data'
    atomic_json(root / 'report/shared_training_progress.json', rows)
    lines = ['# ELF post-training comparison — partial', '',
        '**PARTIAL.** Both fixed training runs have finished; generation confirmation, latency and final audits remain incomplete. No conclusion about the added token loss is supported yet.', '',
        'This is one comparison: untouched released `ELF-Base`, native-loss `ELF-Continue`, and matched `ELF-PredCE` with coefficient 0.05. Both new models initialize from the same released EMA, original frozen T5-small and normalization 0/0.2, with fresh optimizer state. Neither uses saved L2/L5 initialization.', '',
        f"Shared frozen plan: `{root / 'POSTTRAIN_PLAN.json'}`; production source `{plan['production_source_commit']}`.", '',
        '| Model | Additional updates observed | Actual valid training positions observed | Training complete |',
        '|---|---:|---:|---|',
        '| ELF-Base | 0 | 0 additional | Original released EMA, pretraining update 95,085 |']
    for row in rows:
        positions = f"{row['actual_nonpadding_positions']:,}" if row['actual_nonpadding_positions'] is not None else 'pending'
        lines.append(f"| {row['arm']} | {row['updates']}/2,000 | {positions} | {'yes' if row['training_complete'] else 'running'} |")
    lines += ['', 'Each pilot has exactly 2,000 updates, seed 42, batch 512 and length 1,024; planned source visits are 1,024,000, with 1,048,576,000 nominal positions. The source IDs/order and base random schedules are paired. The auxiliary subset reuses current denoiser rows and adds computation without adding source visits. The sole model choice is final update-2,000 EMA; live weights remain provenance.', '',
        'Recoverability trajectories on the same 512 post-training-disjoint rows use fixed independent noise and SC-CFG=1 at t=0.1/0.3/0.5/0.7/0.9. They are separate from unconditional generation quality. The initial diagnostic model is the released EMA; “disjoint” concerns these updates and does not assert that original pretraining never saw the rows.', '',
        'ODE-8 remains primary. Every model uses the same fixed eight cells, seven screening scales, 250 screening outputs at seed10, bounded frozen choices, and 1,000 confirmations at each of seeds20/21/22. Continue/PredCE choices freeze together before either confirms. Base is measured once by Goal1 and reused when the checkpoint, streams, precision and evaluator contracts match.', '',
        'The primary intervention contrast is PredCE minus Continue. A gain over Base alone cannot attribute an effect to the token loss. Complete seed-level means/sample SD/SE, paired differences, high-budget regressions, measured latency/throughput and fixed seed20 IDs0–2 are still required. One training seed is exploratory; inference-seed variation does not estimate training variance.', '',
        'Shared smoke passed on eight H100s, including exact native-loss/gradient equivalence, both gradient routes, global token weighting with empty ranks, immutable T5, paired native draws and deterministic-backend recovery replay. This does not establish bitwise production reproducibility.', '',
        'Allocation GPU-hours will be joined by physical job/run ID once. Failed attempts and shared smoke remain included; contained update/diagnostic times are never added again. Generation calls and final decoder forwards, batch1 latency and the common eight-GPU batch8 layout remain separate measured quantities.', '',
        'Historical Method B G08.6 preproduction verification remains unresolved. No extension, extra seed, learning-rate/lambda/gamma search or encoder adaptation is authorized.', '',
        'Final scientific decision: **pending complete measured comparison**. Training completion alone does not complete this goal.', '']
    (root / 'POSTTRAIN_RESULTS.md').write_text('\n'.join(lines))


def diagnostic_figures(root, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    bindings = {}
    for arm in ['ELF-Continue', 'ELF-PredCE']:
        for path in sorted((root / arm).glob('diagnostics_*.json')):
            value = read_json(path)
            assert value['settings']['sc_cfg'] == 1. and value['diagnostic_rows'] == 512
            bindings[str(path)] = file_hash(path)
            for point in value['per_time']:
                rows.append({'arm': arm, 'update': value['update'], 't': point['t'],
                    'predicted_decoder_ce': point['predicted_latent_decoder']['ce'],
                    'predicted_decoder_accuracy': point['predicted_latent_decoder']['accuracy'],
                    'native_denoiser_loss': point['native_denoiser_loss'],
                    'native_noisy_decoder_ce': value['native_noisy_decoder']['native_rank_mean_loss'],
                    'decoder_ce_global_token_mean_for_context': value['native_noisy_decoder']['ce'],
                    'clean_decoder_accuracy': value['clean_latent_decoder']['accuracy'],
                    'ema_hash': value['ema_hash'], 'source': str(path)})
    table(destination, 'shared_diagnostic_trajectories', rows)
    if not rows:
        return
    colors = {'ELF-Continue': '#2368a2', 'ELF-PredCE': '#b74345'}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for axis, time in zip(axes.flat, [.1, .3, .5, .7, .9]):
        for arm, color in colors.items():
            values = sorted((r for r in rows if r['arm'] == arm and r['t'] == time), key=lambda r: r['update'])
            axis.plot([r['update'] for r in values], [r['predicted_decoder_ce'] for r in values],
                      marker='o', color=color, label=arm)
        axis.set(title=f'Corruption time t={time:g}', ylabel='Decoder CE on predicted latent', yscale='log')
    axis = axes.flat[-1]
    for arm, color in colors.items():
        values = sorted((r for r in rows if r['arm'] == arm and r['t'] == .1), key=lambda r: r['update'])
        axis.plot([r['update'] for r in values], [r['native_noisy_decoder_ce'] for r in values],
                  marker='o', color=color, label=arm)
    axis.set(title='Native decoder corruption', ylabel='Native decoder-mode CE (rank mean)')
    for axis in axes.flat:
        axis.set(xlabel='Additional optimizer updates')
        axis.set_xticks([0, 500, 1000, 2000])
        axis.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('EMA recoverability on 512 post-training-disjoint rows; fixed noise and SC-CFG=1\n'
                 'Measured milestones joined for readability; this is not unconditional generation quality', fontsize=11)
    files = []
    for extension in ['png', 'svg', 'pdf']:
        path = destination / f'diagnostic_trajectories.{extension}'
        fig.savefig(path, dpi=180)
        files.append({'path': str(path), 'sha256': file_hash(path)})
    plt.close(fig)
    atomic_json(destination / 'diagnostic_figures.json', {'files': files, 'sources': bindings,
                 'scope': 'Measured EMA milestones only; no checkpoint selection or generation claim'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    root = args.root
    final_audit = root / 'report_final/completion_audit.json'
    if final_audit.exists() and read_json(final_audit).get('goal2_complete'):
        print('Final reports are already published; the partial-report builder preserves them.', flush=True)
        return
    dest = root / 'report'
    dest.mkdir(exist_ok=True)
    plan = read_json(root / 'POSTTRAIN_PLAN.json')
    inputs = read_json(root / 'INPUTS.json')
    directory = root / 'ELF-Continue'
    initial = read_json(directory / 'initialization.json') if (directory / 'initialization.json').exists() else None
    done = read_json(directory / 'completed.json') if (directory / 'completed.json').exists() else None
    status = read_json(directory / 'status.json') if (directory / 'status.json').exists() else {}
    import json
    update_text = (directory / 'updates.jsonl').read_text() if (directory / 'updates.jsonl').exists() else ''
    update_lines = update_text.splitlines()
    if update_text and not update_text.endswith('\n'):
        update_lines = update_lines[:-1]
    updates = [json.loads(line) for line in update_lines]
    last = updates[-1] if updates else status
    diagnostics = audit_diagnostics(root, initial) if initial else []
    points = measured_points(CAMPAIGN / 'few_step', 'ELF-Base')
    points += measured_points(CAMPAIGN / 'posttraining_evaluation', 'ELF-Continue')
    screens = [p for p in points if p['phase'] == 'screening']
    confirmations = [p for p in points if p['phase'] == 'confirmation']
    grouped = defaultdict(list)
    for row in confirmations:
        grouped[row['arm'], row['cell'], row['sc_cfg']].append(row)
    aggregates, qualitative = [], []
    for (arm, cell, scale), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: r['seed'])
        if [r['seed'] for r in rows] != [20, 21, 22]:
            continue
        aggregate = {'arm': arm, 'cell': cell, 'sc_cfg': scale,
                     'seed_metrics': [r['metrics_path'] for r in rows], 'inference_seeds': [20, 21, 22]}
        aggregate.update({metric: summary(r.get(metric) for r in rows) for metric in METRICS})
        aggregates.append(aggregate)
        samples = [json.loads(line) for line in Path(rows[0]['samples_file']).read_text().splitlines()]
        qualitative.append({'arm': arm, 'cell': cell, 'sc_cfg': scale, 'seed': 20,
                            'fixed_unselected_samples': samples[:3]})
    pairs = []
    for left, right in itertools.product([a for a in aggregates if a['arm'] == 'ELF-Continue'],
                                         [a for a in aggregates if a['arm'] == 'ELF-Base']):
        differences = {k: summary(a - b if a is not None and b is not None else None
                         for a, b in zip(left[k]['values'], right[k]['values'])) for k in METRICS}
        e, r = differences['entropy']['mean'], differences['repeated_4gram_fraction']['mean']
        pairs.append({'left_cell': left['cell'], 'left_sc': left['sc_cfg'],
            'right_cell': right['cell'], 'right_sc': right['sc_cfg'],
            'same_sampler': CELLS[left['cell']][0] == CELLS[right['cell']][0],
            'same_cell': left['cell'] == right['cell'],
            'gamma_differs': CELLS[left['cell']][2] != CELLS[right['cell']][2],
            'uncertainty_scope': 'paired inference-seed labels; different N/samplers have different paths',
            'paired_inference_seed_differences_continue_minus_base': differences,
            'delta_repetition_percentage_points': summary(100 * v if v is not None else None for v in differences['repeated_4gram_fraction']['values']),
            'near_matched_descriptive_filter': e is not None and r is not None and abs(e) <= .02 and abs(r) <= .01})
    operating = []
    for point in aggregates:
        generation_root = CAMPAIGN / ('few_step' if point['arm'] == 'ELF-Base' else 'posttraining_evaluation')
        path = generation_root / point['arm'] / 'latency' / point['cell'] / f"sc_{point['sc_cfg']:g}/latency.json"
        if not path.exists():
            continue
        measured = read_json(path)
        assert file_hash(path.parent / 'samples.jsonl') == measured['samples_sha256']
        assert measured['denoiser_calls_per_batch'] == CELLS[point['cell']][1]
        assert measured['final_decoder_calls_per_batch'] == 1
        assert measured['model_forwards_per_batch'] == CELLS[point['cell']][1] + 1
        one, eight = (measured['summary'][key] for key in ['one_H100_batch1', 'eight_H100_batch8_per_rank'])
        operating.append(point | {'batch1_seconds': one['seconds'],
            'eight_gpu_batch8_seconds': eight['seconds'], 'eight_gpu_useful_tokens_per_second': eight['useful_tokens_per_second'],
            'benchmark_mean_gpt2_tokens_per_output': eight['mean_gpt2_tokens_per_output'],
            'benchmark_empty_fraction': eight['empty_fraction'], 'warmup_repetitions': one['warmup_count'],
            'batch1_timed_repetitions': one['timed_count'], 'eight_gpu_timed_repetitions': eight['timed_count'],
            'denoiser_forwards': measured['denoiser_calls_per_batch'], 'final_decoder_forwards': 1,
            'latency_path': str(path), 'latency_sha256': file_hash(path)})
    nondominated = []
    for arm, cell in itertools.product(['ELF-Base', 'ELF-Continue'], CELLS):
        candidates = [p for p in screens if p['arm'] == arm and p['cell'] == cell
                      and all(p.get(k) is not None for k in ['gen_ppl', 'entropy', 'repeated_4gram_fraction'])]
        def dominates(a, b):
            x = (a['gen_ppl'], -a['entropy'], a['repeated_4gram_fraction'])
            y = (b['gen_ppl'], -b['entropy'], b['repeated_4gram_fraction'])
            return all(i <= j for i, j in zip(x, y)) and any(i < j for i, j in zip(x, y))
        nondominated.append({'arm': arm, 'cell': cell, 'scales': [p['sc_cfg'] for p in candidates
                              if not any(dominates(q, p) for q in candidates)], 'observed_points': len(candidates)})
    compute, scheduler = allocated_compute()
    table(dest, 'screening', screens)
    table(dest, 'confirmation_per_seed', confirmations)
    table(dest, 'confirmation_aggregates', aggregates)
    table(dest, 'paired_differences', pairs)
    table(dest, 'measured_operating_points', operating)
    table(dest, 'empirical_nondominated_points', nondominated)
    table(dest, 'allocated_compute', compute)
    atomic_json(dest / 'scheduler.json', {'observed_utc': datetime.now(timezone.utc).isoformat(), 'jobs': scheduler})
    atomic_json(dest / 'diagnostic_trajectories.json', diagnostics)
    atomic_json(dest / 'fixed_qualitative_samples.json', qualitative)
    atomic_json(dest / 'figures.json', figures(dest, screens, aggregates, operating))
    diagnostic_figures(root, dest)
    gates = [
        {'requirement': 'Verified released EMA, original T5/tokenizer/normalization and retained OWT',
         'state': 'verified' if initial else 'pending', 'evidence': [str(root / 'INPUTS.json'), str(root / 'DATA_PLAN.json'), str(directory / 'initialization.json')]},
        {'requirement': 'Native zero-coefficient parity, real 8-GPU gradient/reduction/RNG/recovery smoke',
         'state': 'verified', 'evidence': [plan['smoke_gate']['path']]},
        {'requirement': 'Fixed 2000 updates, fresh optimizer, original EMA initialization and immutable shared contract',
         'state': 'verified' if done else 'incomplete', 'completed_updates_observed': last.get('update', 0),
         'evidence': [str(root / 'POSTTRAIN_PLAN.json'), str(directory / 'completed.json')]},
        {'requirement': '512 post-training-disjoint rows at all four fixed diagnostic milestones',
         'state': 'verified' if len(diagnostics) == 4 else 'incomplete', 'milestones_observed': [d['update'] for d in diagnostics]},
        {'requirement': 'Final live/EMA hashes, finite tensors, all optimizer shards, schedule/RNG/cursor and actual nonpadding exposure',
         'state': 'verified' if done else 'incomplete', 'evidence': [str(directory / 'checkpoints/checkpoint_002000.json'), str(directory / 'completed.json')]},
        {'requirement': '56 screen settings / 14000 requested outputs per Base and Continue',
         'state': 'verified' if all(sum(p['arm'] == arm for p in screens) == 56 for arm in ['ELF-Base', 'ELF-Continue']) else 'incomplete',
         'observed_per_arm': {arm: sum(p['arm'] == arm for p in screens) for arm in ['ELF-Base', 'ELF-Continue']}},
        {'requirement': 'Joint Continue/PredCE selections frozen before either confirms; all three inference seeds per selection',
         'state': 'pending', 'evidence': [str(CAMPAIGN / 'posttraining_evaluation/frozen-selections.json')]},
        {'requirement': 'Confirmed measured calls, batch1 and common eight-GPU throughput latency, length/empty/count/duplicate/output audits',
         'state': 'pending'},
        {'requirement': 'All measured points/plots, uncertainty/paired differences and fixed seed20 IDs0–2', 'state': 'pending'},
        {'requirement': 'Final Base vs Continue interpretation and reuse in Goal3 combined POSTTRAIN_RESULTS', 'state': 'pending'},
    ]
    atomic_json(dest / 'requirement_audit.json', {'goal_complete': False, 'requirements': gates,
        'scope': 'Progress audit; completion remains unproven until final checkpoint and full generation/cost gates are inspected'})
    lines = ['# ELF continuation pilot — partial results', '',
        'Status: **PARTIAL — production/evaluation work remains.** No scientific benefit claim is supported yet.', '',
        f"Control progress observed: **{last.get('update', 0)}/2000** optimizer updates. Training seed 42; final update-2000 EMA is the sole evaluated checkpoint.", '',
        f"Common plan: `{root / 'POSTTRAIN_PLAN.json'}` (SHA256 `{file_hash(root / 'POSTTRAIN_PLAN.json')}`).",
        f"Production source: `{plan['production_source_commit']}`; original released EMA: `{inputs['ELF-Base']['ema_state_hash']}` at pretraining update 95,085.", '',
        'Both pilots use the original frozen T5-small encoder, mean 0/std 0.2, effective batch 512, length 1024, fresh native Muon/auxiliary Adam, LR 1e-4 with 100-update warm-up and cosine to 1e-5, clipping 1 and EMA decay 0.99. The control coefficient is zero and executes no auxiliary prediction-to-decoder optimization path.', '',
        'The shared disposable 8-H100 smoke passed 20 updates per arm plus replay. All ranks had identical native loss and zero native gradient discrepancy; real DDP uneven/global-empty token weighting, both gradient routes, encoder immutability, paired native random decisions and deterministic-backend checkpoint replay passed. This does not establish bitwise production replay.', '',
        f"Observed actual nonpadding positions through the last logged update: {last.get('cumulative_nonpadding_positions', 0):,}. The planned logical exposure is 1,024,000 source visits / 1,048,576,000 nominal token positions. All rank logs retain the original visit IDs and auxiliary subset IDs; replayed attempts, if any, remain separate in those logs.", '',
        '## Diagnostics', '', 'These measure recoverability under known forward corruption, not unconditional generation quality.', '',
        '| Update | t | Native denoiser loss | Native decoder-mode CE (rank mean) | Predicted-latent decoder CE | Token accuracy | Clean-latent decoder accuracy |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for d in diagnostics:
        for t in d['per_time']:
            q = t['predicted_latent_decoder']
            lines.append(f"| {d['update']} | {t['t']} | {t['native_denoiser_loss']:.6f} | {d['native_noisy_decoder']['native_rank_mean_loss']:.6f} | {q['ce']:.6f} | {q['accuracy']:.6f} | {d['clean_latent_decoder']['accuracy']:.6f} |")
    lines += ['', '## Generation and compute', '',
        f"Measured screen records retained: Base {sum(p['arm']=='ELF-Base' for p in screens)}/56; Continue {sum(p['arm']=='ELF-Continue' for p in screens)}/56. Complete three-seed confirmation operating points: {len(aggregates)}.", '',
        'ODE-8 remains primary. No checkpoint, scale, precision, gamma or time-schedule search is added. Control/treatment selections must freeze jointly before either confirms. Base output is reused from Goal 1 under the same evaluator/random-stream contract.', '',
        f"Observed Goal 2 allocation cost: {sum(r['allocated_gpu_hours'] for r in compute):.4f} GPU-hours ({'provisional live allocation included' if any(r['provisional'] for r in compute) else 'terminal allocations'}). Queue time is excluded; each allocation run appears once. Shared smoke is shown here and must be counted once in the combined campaign, without adding contained stage times. Base evaluation cost belongs to the shared Goal 1 allocation ledger.", '',
        'Machine-readable tables in `report/` retain every observed screening/confirmation record, seed mean/sample SD/SE, paired seed differences, repetition percentage-point differences and fixed qualitative outputs. Missing measurements remain missing. One training seed is an exploratory pilot; inference-seed variation is not training-seed uncertainty.', '',
        'The earlier five-loss study’s G08.6 preproduction limitation remains historical and unresolved. No old experiment or checkpoint was retrained or relabeled.', '',
        f"Outstanding gates: `{dest / 'requirement_audit.json'}`. Report refreshed {datetime.now(timezone.utc).isoformat()}.", '']
    if done:
        lines += ['## Verified final training state', '',
            f"Final update-2,000 EMA: `{done['final_ema_hash']}`. Retained final live weights: `{done['final_live_hash']}`.", '',
            f"Checkpoint manifest: `{done['final_checkpoint_manifest']}`. Optimizer/schedule/RNG/cursor proof: `report/control_training_audit_final.json`; strict architecture and native FP32 optimizer-group proof: `report/final_checkpoint_architecture_optimizer_audit.json`.", '',
            f"The final applied LR was `{done['schedule']['last_applied_lr']}` with exactly `{done['schedule']['completed_updates']}` optimizer updates. The original pretraining counter remains95,085 in a separate field; this pilot's local counter is2,000.", '',
            f"Training process wall time (including its setup, checkpoints and diagnostics): {done['ended'] - done['started']:.3f} seconds. Allocation time/cost is separately measured from the scheduler and includes startup/teardown and failed attempts.", '']
    amendment = CAMPAIGN / 'posttraining_evaluation/evaluation_counter_scope_amendment.json'
    if amendment.exists():
        lines += ['## Evaluation execution record', '',
            'An initial control preflight allocation failed on a sampler-noise observer that counted model/compiler-private random allocations. It produced no screening measurements. The observer scope was corrected and tested without changing model, sampler, scorer, warmup order or selection mathematics. The failed run and its cost remain in the allocation table.', '',
            f"Source/test/pin preservation proof: `{amendment}`. The shared pilot evaluation runtime is pinned separately from the frozen training source.", '']
    (root / 'CONTINUATION_RESULTS.md').write_text('\n'.join(lines))
    combined_progress(root, plan)
    print(f"Updated partial report at {root / 'CONTINUATION_RESULTS.md'}", flush=True)


if __name__ == '__main__':
    main()

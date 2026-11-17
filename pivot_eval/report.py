"""Measured tables, complete-output audits and sampler-specific static figures."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
import html
import json
import math
from pathlib import Path
import subprocess

from transformers import AutoTokenizer
from t5_adaptation.common import atomic_json, file_hash, read_json
from guidance_sweep.common import ppl_weights, token_diagnostics
from .common import CELLS, SCALES, METRICS, CONTRACT, freeze, nondominated, summarize

MODELS = ['ELF-Base', 'Saved-L2', 'Saved-L5']


def table(destination, name, rows):
    atomic_json(destination / f'{name}.json', rows)
    if rows:
        with (destination / f'{name}.csv').open('w') as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)


def compare(left, right):
    differences = {k: summarize(a - b if a is not None and b is not None else None
                    for a, b in zip(left[k]['values'], right[k]['values'])) for k in METRICS}
    e, r = differences['entropy']['mean'], differences['repeated_4gram_fraction']['mean']
    return {'left': {k: left[k] for k in ['arm', 'cell', 'sc_cfg']},
            'right': {k: right[k] for k in ['arm', 'cell', 'sc_cfg']},
            'paired_seed_deltas_left_minus_right': differences,
            'delta_repetition_percentage_points': summarize(100 * v if v is not None else None
                                          for v in differences['repeated_4gram_fraction']['values']),
            'near_matched_descriptive_filter': e is not None and r is not None and abs(e) <= .02 and abs(r) <= .01,
            'left_total_model_forwards': CELLS[left['cell']][0] + 1,
            'right_total_model_forwards': CELLS[right['cell']][0] + 1,
            'left_uses_fewer_forwards': CELLS[left['cell']][0] < CELLS[right['cell']][0],
            'different_sampler': CELLS[left['cell']][1] != CELLS[right['cell']][1],
            'gamma_differs': CELLS[left['cell']][2] != CELLS[right['cell']][2]}


def compute(root):
    registry = read_json(root.parent / 'allocations.json')
    rows, snapshots = [], []
    for entry in registry['jobs']:
        if entry.get('goal') != 1:
            continue
        job = json.loads(subprocess.check_output(['eai', 'job', 'get', entry['id'], '--format', 'json'], text=True))
        snapshots.append(job)
        assert job['account'] == 'snow.research.er' and job['resources']['gpu'] == 8
        for run in job['runs']:
            seconds = 0.
            if run.get('startedOn'):
                start = datetime.fromisoformat(run['startedOn'].replace('Z', '+00:00'))
                end = datetime.fromisoformat(run['endedOn'].replace('Z', '+00:00')) if run.get('endedOn') else datetime.now(timezone.utc)
                seconds = (end - start).total_seconds()
            rows.append({'job_id': job['id'], 'run_id': run['id'], 'state': run['state'],
                         'account': job['account'], 'gpu': 8, 'started_utc': run.get('startedOn'),
                         'ended_utc': run.get('endedOn'), 'seconds': seconds, 'allocated_gpu_hours': seconds * 8 / 3600,
                         'provisional': not bool(run.get('endedOn'))})
    atomic_json(root / 'scheduler-audit.json', {'jobs': snapshots, 'utc': datetime.now(timezone.utc).isoformat()})
    return rows


def audit_point(row, tokenizer):
    directory = Path(row['samples_file']).parent
    for name, h in row['artifact_hashes'].items():
        assert file_hash(directory / name) == h
    samples = [json.loads(s) for s in (directory / 'samples.jsonl').read_text().splitlines()]
    scores = [json.loads(s) for s in (directory / 'per_sample_scores.jsonl').read_text().splitlines()]
    assert [s['id'] for s in samples] == list(range(row['requested_count']))
    assert len(samples) == len(scores) == row['generated_count']
    gen = read_json(directory / 'generation.json')
    assert gen['samples_sha256'] == file_hash(directory / 'samples.jsonl')
    root = directory.parents[4]
    inputs = read_json(root / 'inputs.json')
    assert row['identity']['inputs_sha256'] == file_hash(root / 'inputs.json')
    assert gen['checkpoint_sha256'] == inputs['arms'][row['arm']]['checkpoint_sha256']
    assert gen['ema_state_hash'] == inputs['arms'][row['arm']]['ema_state_hash']
    assert gen['per_rank_counts'] == ([32] * 7 + [26] if row['stage'] == 'screening' else [125] * 8)
    reference = root / 'common_streams' / f"{row['cell']}-seed{row['seed']}-n{row['requested_count']}.json"
    stream_keys = ['batch_size', 'rng_before', 'rng_after', 'random_draws', 'time_grid_sha256', 'initial_latent_sha256', 'time_grid']
    streams = [{'rank': p['rank'], 'traces': [{k: t[k] for k in stream_keys} for t in p['traces']]} for p in gen['rank_records']]
    assert streams == read_json(reference) and file_hash(reference) == gen['common_stream_sha256']
    n = CELLS[row['cell']][0]
    for rank in gen['rank_records']:
        for trace in rank['traces']:
            assert trace['model_call_counts'] == {'denoising_forwards_per_batch': n,
                       'decoder_forwards_per_batch': 1, 'total_forwards_per_batch': n + 1}
            assert trace['modes'] == ['denoiser'] * n + ['decoder']
    if gen['numerical_status'] != 'finite':
        return {'state': 'recorded_numerical_failure', 'generated_count': len(samples), 'scores_checked': 0}
    assert all(t['finite_and_scale_checks'] for r in gen['rank_records'] for t in r['traces'])
    texts = [s['generated'] for s in samples]
    ids = tokenizer(texts, add_special_tokens=False)['input_ids']
    width = max((min(len(v), 1024) for t, v in zip(texts, ids) if t.strip()), default=0)
    entropy_error = 0.
    for text, tokens, score in zip(texts, ids, scores):
        assert score['gpt2_length_before'] == len(tokens) and score['gpt2_length_after'] == min(len(tokens), 1024)
        assert score['nonempty'] == bool(text.strip())
        if not text.strip():
            assert score['ppl'] is None and score['ppl_token_weight'] == 0
            continue
        diag = token_diagnostics(tokens[:1024])
        entropy_error = max(entropy_error, abs(diag['entropy'] - score['entropy']))
        assert abs(diag['entropy'] - score['entropy']) <= 2e-6
        assert diag['repeated_4gram_fraction'] == score['repeated_4gram_fraction']
        assert score['ppl_token_weight'] == ppl_weights(tokens[:1024], width, tokenizer.eos_token_id)
    assert row['nonempty_count'] == sum(bool(t.strip()) for t in texts)
    nonempty = [t for t in texts if t.strip()]
    assert row['duplicate_text_rate'] == (1 - len(set(nonempty)) / len(nonempty) if nonempty else None)
    repetitions = [s['repeated_4gram_fraction'] for s in scores if s['repeated_4gram_fraction'] is not None]
    assert len(repetitions) == row['repeated_4gram_fraction_defined_count']
    if repetitions:
        assert abs(sum(repetitions) / len(repetitions) - row['repeated_4gram_fraction']) < 1e-12
    if row['gen_ppl'] is not None:
        assert math.isclose(math.exp(row['total_weighted_evaluator_nll'] / row['total_scored_token_weight']), row['gen_ppl'], rel_tol=1e-12)
        total_weight = sum(s['ppl_token_weight'] for s in scores)
        assert total_weight == row['total_scored_token_weight']
        if not row['scoring_failures']:
            rebuilt = math.exp(math.fsum(math.log(s['ppl']) * s['ppl_token_weight'] for s in scores if s['ppl'] is not None) / total_weight)
            assert math.isclose(rebuilt, row['gen_ppl'], rel_tol=1e-9)
    return {'state': 'passed', 'generated_count': len(samples), 'scores_checked': len(scores),
            'max_per_output_entropy_reconstruction_error': entropy_error,
            'scope': 'All text retokenized; counts, cap, entropy, repetition, token weights, exact aggregate NLL/weight identity. GPT2 NLL is not independently rerun.'}


def figures(dest, screens, aggregates, operating):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'ELF-Base': '#333333', 'Saved-L2': '#2166ac', 'Saved-L5': '#b2182b'}
    for cell in CELLS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
        for arm in MODELS:
            points = [r for r in screens if r['cell'] == cell and r['arm'] == arm and r['gen_ppl'] is not None]
            for axis, metric, label in zip(axes, ['entropy', 'repeated_4gram_fraction'], ['Mean unigram entropy', 'Repeated 4-grams (%)']):
                factor = 100 if metric == 'repeated_4gram_fraction' else 1
                axis.scatter([r[metric] * factor for r in points], [r['gen_ppl'] for r in points],
                             color=colors[arm], alpha=.35, s=22, label=arm + ' screen')
                for r in [p for p in aggregates if p['cell'] == cell and p['arm'] == arm]:
                    if r['gen_ppl']['mean'] is None or r[metric]['mean'] is None:
                        continue
                    axis.errorbar(r[metric]['mean'] * factor, r['gen_ppl']['mean'],
                         xerr=(r[metric]['sample_sd'] or 0) * factor, yerr=r['gen_ppl']['sample_sd'] or 0,
                         fmt='*' if r['sc_cfg'] == 3 else 'o', color=colors[arm], capsize=2, markersize=9)
                    axis.annotate(f" {r['sc_cfg']:g}", (r[metric]['mean'] * factor, r['gen_ppl']['mean']), fontsize=7)
                axis.set_xlabel(label)
                axis.set_ylabel('GenPPL (lower is better)')
                axis.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        fig.suptitle(f'{cell}: all fixed screens and frozen confirmations (mean ± sample SD)')
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(dest / f'tradeoff-{cell}.{ext}', dpi=160)
        plt.close(fig)
    for sampler in ['ode', 'sde']:
        from matplotlib.lines import Line2D
        fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
        shapes = {4: 'o', 8: 's', 16: 'D', 32: '^', 64: 'p'}
        for arm in MODELS:
            points = [r for r in operating if r['arm'] == arm and CELLS[r['cell']][1] == sampler and r['gen_ppl']['mean'] is not None]
            if not points:
                continue
            for r in points:
                axis.scatter(r['batch1_seconds_mean'], r['gen_ppl']['mean'],
                    edgecolors=colors[arm], facecolors=colors[arm] if r['sc_cfg'] == 3 else 'none',
                    marker=shapes[CELLS[r['cell']][0]], linewidths=1.5,
                    s=20 + 100 * max(0, r['entropy']['mean'] - 4))
        axis.set(xlabel='Measured warm batch-1 generation + final decoder seconds (one H100)', ylabel='GenPPL',
                 title=f'{sampler.upper()}: measured quality versus cost; marker size indicates entropy')
        handles = [Line2D([], [], marker='o', linestyle='', color=colors[arm], label=arm) for arm in MODELS]
        handles += [Line2D([], [], marker=shapes[n], linestyle='', color='#555555', markerfacecolor='none',
                          label=f'{n} denoising updates') for n in shapes if any(CELLS[r['cell']][0] == n and CELLS[r['cell']][1] == sampler for r in operating)]
        handles += [Line2D([], [], marker='o', linestyle='', color='#555555', label='Filled: SC=3'),
                    Line2D([], [], marker='o', linestyle='', color='#555555', markerfacecolor='none', label='Open: other frozen SC')]
        axis.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5), fontsize=7)
        axis.grid(alpha=.2)
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(dest / f'cost-{sampler}.{ext}', dpi=160)
        plt.close(fig)


def fmt(stat, multiplier=1):
    if stat['mean'] is None:
        return 'undefined'
    return f"{stat['mean'] * multiplier:.4f} ± {(stat['sample_sd'] or 0) * multiplier:.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/home/toolkit/ELF/artifacts/elf_pivot_20261116/few_step')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    root = Path(args.root)
    dest = root / 'report'
    dest.mkdir(exist_ok=True)
    inputs = read_json(root / 'inputs.json')
    screens, confirmations, hashes, point_audits = [], [], {}, []
    tokenizer = AutoTokenizer.from_pretrained(inputs['evaluator']['path'], local_files_only=True) if args.audit else None
    for path in sorted(root.glob('*/*/*/sc_*/seed_*/metrics.json')):
        row = read_json(path)
        assert row['arm'] in MODELS and row['cell'] in CELLS
        assert row['requested_count'] == (250 if row['stage'] == 'screening' else 1000)
        hashes[str(path)] = file_hash(path)
        (screens if row['stage'] == 'screening' else confirmations).append(row)
        if args.audit:
            point_audits.append({'metrics': str(path), 'metrics_sha256': hashes[str(path)], **audit_point(row, tokenizer)})
    if not args.partial:
        assert len(screens) == 168
    selections = read_json(root / 'frozen-selections.json') if (root / 'frozen-selections.json').exists() else None
    expected = []
    if selections:
        for arm in MODELS:
            for cell in CELLS:
                for choice in selections['arms'][arm][cell]['selected']:
                    expected.extend((arm, cell, choice['sc_cfg'], s) for s in [20, 21, 22])
        actual = {(r['arm'], r['cell'], r['sc_cfg'], r['seed']) for r in confirmations}
        assert len(actual) == len(confirmations) and actual <= set(expected)
        if not args.partial:
            assert actual == set(expected)
    table(dest, 'screening', screens)
    table(dest, 'per_seed', confirmations)
    count_rows = []
    for row in screens + confirmations:
        count_row = {k: row[k] for k in ['arm', 'cell', 'sc_cfg', 'seed', 'stage', 'requested_count', 'generated_count', 'numerical_status']}
        if row['numerical_status'] == 'finite':
            scores = [json.loads(s) for s in Path(row['scores_file']).read_text().splitlines()]
            count_row.update(nonempty_count=row['nonempty_count'], empty_count=row['generated_count'] - row['nonempty_count'],
                ppl_scored_count=row['ppl_scored_count'], entropy_scored_count=row['entropy_scored_count'],
                repeated_4gram_defined_count=row['repeated_4gram_fraction_defined_count'],
                repeated_4gram_undefined_count=row['generated_count'] - row['repeated_4gram_fraction_defined_count'],
                nonempty_outputs_below_four_gpt2_tokens=sum(s['nonempty'] and s['gpt2_length_after'] < 4 for s in scores),
                scoring_failure_count=len(row['scoring_failures']), duplicate_nonempty_text_rate=row['duplicate_text_rate'],
                mean_gpt2_length_before_cap=row['gpt2_length_before'], mean_gpt2_length_after_cap=row['gpt2_length_after'])
        else:
            count_row['failure'] = row.get('failure')
        count_rows.append(count_row)
    table(dest, 'counts_and_lengths', count_rows)
    groups = defaultdict(list)
    for row in confirmations:
        groups[(row['arm'], row['cell'], row['sc_cfg'])].append(row)
    aggregates = []
    for (arm, cell, scale), values in groups.items():
        values.sort(key=lambda r: r['seed'])
        if not args.partial:
            assert [r['seed'] for r in values] == [20, 21, 22]
        aggregate = {'arm': arm, 'cell': cell, 'sc_cfg': scale, 'seeds': [r['seed'] for r in values],
            'requested_count': sum(r['requested_count'] for r in values), 'generated_count': sum(r['generated_count'] for r in values),
            'numerical_status': [r['numerical_status'] for r in values]}
        aggregate.update({k: summarize(r.get(k) for r in values) for k in METRICS})
        for field in ['nonempty_count', 'ppl_scored_count', 'entropy_scored_count', 'repeated_4gram_fraction_defined_count']:
            aggregate[field] = sum(r.get(field) or 0 for r in values)
        aggregates.append(aggregate)
    table(dest, 'aggregate', aggregates)
    frontiers = []
    for arm in MODELS:
        for cell in CELLS:
            rows = [r for r in screens if r['arm'] == arm and r['cell'] == cell]
            frontiers.append({'arm': arm, 'cell': cell, 'sc_cfg_values': nondominated(rows), 'definition': 'GenPPL lower, entropy higher, repetition lower; all points retained'})
    table(dest, 'screening_frontiers', frontiers)
    pairs = [compare(l, r) for l in aggregates if l['arm'] != 'ELF-Base' for r in aggregates if r['arm'] == 'ELF-Base'
             and l['seeds'] == r['seeds'] == [20, 21, 22]]
    table(dest, 'all_confirmed_pairs', pairs)
    table(dest, 'same_step_same_sc', [p for p in pairs if p['left']['cell'] == p['right']['cell'] and p['left']['sc_cfg'] == p['right']['sc_cfg']])
    near = [p for p in pairs if p['near_matched_descriptive_filter']]
    table(dest, 'near_matched_pairs', near)
    cross = [p for p in pairs if CELLS[p['left']['cell']][0] in [4, 8, 16]]
    table(dest, 'cross_budget_pairs', cross)
    table(dest, 'fewer_call_cross_budget_pairs', [p for p in cross if p['left_uses_fewer_forwards']])
    same_screen = []
    for left in screens:
        if left['arm'] == 'ELF-Base':
            continue
        right = next((r for r in screens if r['arm'] == 'ELF-Base' and r['cell'] == left['cell'] and r['sc_cfg'] == left['sc_cfg']), None)
        if right:
            same_screen.append({'arm': left['arm'], 'cell': left['cell'], 'sc_cfg': left['sc_cfg'], 'seed': 10,
                 'deltas_left_minus_base': {k: left.get(k) - right.get(k) if left.get(k) is not None and right.get(k) is not None else None for k in METRICS},
                 'scope': 'screen only; not a confirmation result'})
    table(dest, 'same_step_screen_deltas', same_screen)
    operating = []
    for row in aggregates:
        path = root / row['arm'] / 'latency' / row['cell'] / f"sc_{row['sc_cfg']:g}/latency.json"
        if not path.exists():
            if not args.partial:
                raise FileNotFoundError(path)
            continue
        latency = read_json(path)
        assert file_hash(path.parent / 'samples.jsonl') == latency['samples_sha256']
        for layout in latency['summary'].values():
            assert layout['warmup_count'] == 5 and layout['timed_count'] == 20
        op = row | {'denoising_calls': CELLS[row['cell']][0], 'final_decoder_calls': 1,
                    'total_forwards_per_batch': latency['model_forwards_per_batch'],
                    'batch1_seconds_mean': latency['summary']['one_H100_batch1']['seconds']['mean'],
                    'batch1_seconds_sd': latency['summary']['one_H100_batch1']['seconds']['sample_sd'],
                    'eight_gpu_batch_layout': '8 ranks × 8 sequences = 64 outputs',
                    'eight_gpu_seconds_mean': latency['summary']['eight_H100_batch8_per_rank']['seconds']['mean'],
                    'eight_gpu_useful_tokens_per_second': latency['summary']['eight_H100_batch8_per_rank']['useful_tokens_per_second'],
                    'latency_mean_gpt2_tokens_per_output': latency['summary']['eight_H100_batch8_per_rank']['mean_gpt2_tokens_per_output'],
                    'latency_empty_fraction': latency['summary']['eight_H100_batch8_per_rank']['empty_fraction'],
                    'latency_path': str(path), 'latency_sha256': file_hash(path)}
        operating.append(op)
    table(dest, 'operating_points', operating)
    table(dest, 'call_counts', [{k: r[k] for k in ['arm', 'cell', 'sc_cfg', 'denoising_calls',
          'final_decoder_calls', 'total_forwards_per_batch', 'eight_gpu_batch_layout', 'latency_path']} for r in operating])
    by_key = {(r['arm'], r['cell'], r['sc_cfg']): r for r in operating}
    cost_pairs = []
    for p in near:
        l, r = p['left'], p['right']
        a, b = by_key.get((l['arm'], l['cell'], l['sc_cfg'])), by_key.get((r['arm'], r['cell'], r['sc_cfg']))
        if a and b:
            cost_pairs.append(p | {'batch1_seconds_left': a['batch1_seconds_mean'], 'batch1_seconds_right': b['batch1_seconds_mean'],
                'batch1_speed_ratio_right_over_left': b['batch1_seconds_mean'] / a['batch1_seconds_mean'],
                'useful_token_throughput_ratio_left_over_right': a['eight_gpu_useful_tokens_per_second']['mean'] / b['eight_gpu_useful_tokens_per_second']['mean']})
    table(dest, 'near_matched_quality_cost', cost_pairs)
    qualitative = []
    for row in confirmations:
        if row['seed'] == 20:
            samples = [json.loads(s) for s in Path(row['samples_file']).read_text().splitlines()][:3]
            qualitative.extend({'arm': row['arm'], 'cell': row['cell'], 'sc_cfg': row['sc_cfg'], 'seed': 20, **s} for s in samples)
    table(dest, 'fixed_qualitative', qualitative)
    (dest / 'fixed_qualitative.html').write_text('<!doctype html><meta charset="utf-8"><title>Fixed seed-20 IDs 0–2</title>' +
        ''.join(f"<h2>{html.escape(str({k:r[k] for k in ['arm','cell','sc_cfg','seed','id']}))}</h2><p>{html.escape(r['generated'])}</p>" for r in qualitative))
    ledger = compute(root)
    table(dest, 'allocation_compute', ledger)
    if args.audit:
        atomic_json(dest / 'complete_output_audit.json', {'points': point_audits, 'metrics_hashes': hashes,
            'all_points_audited': len(point_audits) == len(screens) + len(confirmations), 'utc': datetime.now(timezone.utc).isoformat()})
    if not args.partial:
        assert selections is not None and len(operating) == len(groups)
        assert all(not row['provisional'] for row in ledger)
        assert all(read_json(root / arm / 'confirm_latency_completed.json')['ema_unchanged'] for arm in MODELS)
    figures(dest, screens, aggregates, operating)
    total = sum(r['allocated_gpu_hours'] for r in ledger)
    published_path = Path('/home/toolkit/ELF/evidence/published-A.json')
    atomic_json(dest / 'published_external_reference.json', {'retained_manifest_sha256': file_hash(published_path),
                'source_manifest': str(published_path), 'reference': read_json(published_path),
                'reuse_as_new_local_measurement': False})
    fewer_near = [p for p in cost_pairs if CELLS[p['left']['cell']][0] in [4, 8, 16]
                  and p['left_total_model_forwards'] < p['right_total_model_forwards']]
    promising = [p for p in fewer_near if p['paired_seed_deltas_left_minus_right']['gen_ppl']['mean'] <= 0 and p['batch1_speed_ratio_right_over_left'] > 1]
    readout = {'state': 'partial' if args.partial else 'measured', 'primary_cell': 'ODE-8',
               'scope': 'Adapted 4/8/16 steps versus all measured base budgets. Descriptive means and the registered diversity/repetition filter, without a significance test or semantic-quality claim.', 'arms': {}}
    for arm in MODELS[1:]:
        near_arm = [p for p in fewer_near if p['left']['arm'] == arm]
        candidates = [p for p in near_arm if p['paired_seed_deltas_left_minus_right']['gen_ppl']['mean'] <= 0]
        faster = [p for p in candidates if p['batch1_speed_ratio_right_over_left'] > 1]
        points = sorted({(p['left']['cell'], p['left']['sc_cfg']) for p in candidates})
        readout['arms'][arm] = {
            'near_matched_fewer_call_pair_count': len(near_arm),
            'nonpositive_mean_genppl_delta_pair_count': len(candidates),
            'also_lower_batch1_latency_pair_count': len(faster),
            'primary_ODE8_candidate_pair_count': sum(p['left']['cell'] == 'ODE-8' for p in candidates),
            'adapted_candidate_points': [{'cell': c, 'sc_cfg': s} for c, s in points],
            'adapted_candidate_samplers': sorted({CELLS[c][1] for c, _ in points}),
            'single_adapted_point_only': len(points) == 1,
            'shorter_outputs_pair_count': sum(p['paired_seed_deltas_left_minus_right']['gpt2_length_after']['mean'] < 0 for p in candidates),
            'lower_entropy_pair_count': sum(p['paired_seed_deltas_left_minus_right']['entropy']['mean'] < 0 for p in candidates),
            'higher_repetition_pair_count': sum(p['paired_seed_deltas_left_minus_right']['repeated_4gram_fraction']['mean'] > 0 for p in candidates),
            'lower_useful_token_throughput_pair_count': sum(p['useful_token_throughput_ratio_left_over_right'] < 1 for p in candidates),
            'candidate_pairs': candidates}
    atomic_json(dest / 'scientific_readout.json', readout)
    report = [f"# Few-step saved-model evaluation — {'PARTIAL / IN PROGRESS' if args.partial else 'measured results'}", '',
        f"Primary comparison: **ODE-8**. {len(screens)}/168 fixed screening settings and {len(confirmations)}/{len(expected)} frozen seed/setting confirmations are retained. "
        f"Screening requested {sum(r['requested_count'] for r in screens):,} outputs; confirmation requested {sum(r['requested_count'] for r in confirmations):,}. "
        f"There are {len(operating)} measured latency points.", '',
        f"The descriptive entropy/repetition filter finds {len(near)} confirmed pairs, of which {len(fewer_near)} use adapted 4/8/16 steps and fewer actual model forwards. "
        f"{len(promising)} of those also have nonpositive paired mean GenPPL difference and lower measured batch-1 latency. "
        "This is a descriptive count, not a statistical significance test or a claim of a complete frontier.", '',
        '## Primary ODE-8 confirmation', '',
        'Mean ± sample SD over inference seeds 20/21/22, 1,000 requested outputs each. SE and every paired seed difference are in the linked tables; these are not training-seed uncertainties.', '',
        '| Model | SC-CFG | GenPPL | Entropy | Repeated 4-grams (%) |', '|---|---:|---:|---:|---:|']
    for row in aggregates:
        if row['cell'] == 'ODE-8':
            report.append(f"| {row['arm']} | {row['sc_cfg']:g} | {fmt(row['gen_ppl'])} | {fmt(row['entropy'])} | {fmt(row['repeated_4gram_fraction'], 100)} |")
    report += ['', '## Scope of the descriptive few-step candidates', '',
        'Candidates below pass the registered entropy/repetition filter and have nonpositive paired mean GenPPL difference with fewer measured forwards. '
        'The table exposes residual trade-offs within that filter. [Every candidate and all paired deltas](report/scientific_readout.json) remain available; '
        'counts do not establish significance or semantic quality. No 32/64-step adapted result is counted as a 4/8/16-step benefit.', '',
        '| Model | Near-matched fewer-call pairs | Pairs with mean ΔGenPPL≤0 | Distinct adapted points at ΔGenPPL≤0 | Samplers at ΔGenPPL≤0 | ODE-8 pairs at ΔGenPPL≤0 | Shorter outputs | Lower entropy | Higher repetition | Lower useful-token throughput |',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for arm, value in readout['arms'].items():
        report.append(f"| {arm} | {value['near_matched_fewer_call_pair_count']} | {value['nonpositive_mean_genppl_delta_pair_count']} | {len(value['adapted_candidate_points'])} | {', '.join(value['adapted_candidate_samplers']) or 'none'} | {value['primary_ODE8_candidate_pair_count']} | {value['shorter_outputs_pair_count']} | {value['lower_entropy_pair_count']} | {value['higher_repetition_pair_count']} | {value['lower_useful_token_throughput_pair_count']} |")
    if args.partial:
        report += ['', 'The campaign is incomplete. Candidate counts above do not support a final benefit/no-benefit conclusion.', '']
    elif not fewer_near:
        report += ['', 'No measured adapted 4/8/16-step point with fewer forwards passes the registered diversity/repetition comparison filter. No comparable point is identified under that convention.', '']
    elif not any(v['nonpositive_mean_genppl_delta_pair_count'] for v in readout['arms'].values()):
        report += ['', 'All fewer-call pairs passing the diversity/repetition filter have a positive paired mean GenPPL difference. '
            'Their measured cost savings and GenPPL penalties remain visible; a positive mean alone is not a significance test or a universal rejection of a quality–cost trade-off.', '']
    report += ['', '## Measured quality and cost', '',
        '[All frozen operating points](report/operating_points.csv) retain actual calls, final decoder forwards, one-H100 batch-1 latency and eight-H100 throughput at a fixed 8×8 layout. '
        'Each point uses 5 warm-ups and 20 timed repetitions per layout. Timing includes random schedule/noise generation, all updates, the decoder-mode forward, argmax and EOS masking, and uses CUDA synchronization. '
        'Loading, compilation, tokenization and GPT-2 scoring are excluded. No T5 encoder forward is executed. Useful tokens/second uses nonempty post-cap GPT-2 lengths from the benchmark outputs, all of which are retained.', '',
        '[Same-step/same-SC confirmed pairs](report/same_step_same_sc.json), [all screen deltas](report/same_step_screen_deltas.json), '
        '[near-matched quality/cost pairs](report/near_matched_quality_cost.json), and [all adapted 4/8/16 versus measured base budgets](report/cross_budget_pairs.json) expose every metric delta. '
        'The descriptive filter is |Δentropy|≤0.02 and |Δrepeated-four-gram fraction|≤0.01 (one percentage point). '
        'Cross-sampler and gamma differences are explicit. SDE-64 gamma 1.0 differs from SDE-4/8/16/32 gamma 1.5; the full row is not a pure step-count sweep.', '',
        'Within each cell, models and scales use common initial latents, time grids and SDE noise streams. Across different cells, paired deltas align inference seed labels; '
        'they do not imply identical trajectories or common noise draws across different N or ODE/SDE.', '',
        '## Observations retained in full', '',
        '[Every screening point](report/screening.csv), [every confirmation seed](report/per_seed.csv), [means/SD/SE](report/aggregate.json), '
        '[requested/generated/nonempty/scored/undefined counts and lengths](report/counts_and_lengths.csv), '
        '[three-metric empirical nondominated points](report/screening_frontiers.json), [frozen selections](frozen-selections.json), '
        'and [fixed seed-20 IDs 0–2](report/fixed_qualitative.html) include unfavorable outputs without selection. '
        'No historical seeds are pooled into new results. The published paper point and old local-A references remain separate; only the small exact-contract replay uses the old local-A data for validation.', '']
    report += ['The external published 32-step SDE, gamma=1.5, SC=3 reference is GenPPL **24.08 ± 0.16 SE** and entropy **5.15 ± 0.002 SE**, '
        'from six evaluation seeds 0–5. It is retained in [its own record](report/published_external_reference.json), separate from the new local ELF-Base measurements. '
        'Source: [ELF paper, Appendix E.4 Table 9](https://arxiv.org/html/2605.10938v2#A5.T9).', '']
    for cell in CELLS:
        report += [f'![{cell} measured trade-offs](report/tradeoff-{cell}.png)', '']
    report += ['![ODE measured quality/cost](report/cost-ode.png)', '', '![SDE measured quality/cost](report/cost-sde.png)', '',
        '## Provenance and limits', '',
        '[Frozen inputs](inputs.json) bind the released 95,085-update ELF-Base EMA and the new five-loss epoch-5/95,090-update Saved-L2 and Saved-L5 EMAs to their own encoder, tokenizer and original normalization. '
        'All native integration paths are hash-identical to the pinned public reference. No weights or normalization were updated. '
        'This is an inference-only comparison; no few-step distillation or novelty claim follows. The earlier G08.6 preproduction-verification limitation remains historical and unresolved.', '',
        '[Replay review](REPLAY_REVIEW.json) preserves the initial failed exact-text gates and the successful diagnostic. '
        'Historical initial latents, time grids and CPU/CUDA/explicit-generator noise states match exactly, and rescoring historical text reproduces its saved GPT-2 scores. '
        'The instrumented current sampler must exactly match the retained direct runner in latents and tokens before the screen. '
        'Historical generated strings differ on the current runtime; their exact reproduction and the origin of those trajectory differences are not established. '
        'Both 64-example reference/current metrics and every replay text are retained in ELF-Base/replay-scored-* files. '
        'The warm-up-order hypothesis was tested and did not explain the difference. No historical generation is reused as a new local measurement.', '',
        'GenPPL is exp(total weighted GPT-2 Large evaluator NLL / total scored-token weight), computed separately per seed with the retained BF16/batch-64/1,024-token scoring contract. '
        'Entropy and repeated 4-grams use the retained post-cap GPT-2 tokens. Empty outputs remain in generation counts and follow the existing exclusion rules; repeated 4-grams are undefined below four tokens. '
        'Per-example scores retain undefined values, lengths, exact duplicates and scored weights. [Output audit](report/complete_output_audit.json) states its scope; it does not independently rerun all GPT-2 NLLs.', '',
        f"[Allocation ledger](report/allocation_compute.json) charges **{total:.6f} GPU-hours** across all Goal 1 allocation runs, including failed attempts, with no nested-stage double counting. "
        + ('This total is provisional while the job is live.' if any(r['provisional'] for r in ledger) else 'All charged runs are terminal.'), '']
    (root / 'FEW_STEP_RESULTS.md').write_text('\n'.join(report))
    atomic_json(dest / 'report_manifest.json', {'state': 'partial' if args.partial else 'measurements_reported',
        'screen_settings': len(screens), 'confirmation_seed_settings': len(confirmations), 'expected_confirmation_seed_settings': len(expected),
        'latency_points': len(operating), 'allocated_gpu_hours': total, 'report_sha256': file_hash(root / 'FEW_STEP_RESULTS.md'),
        'inputs_sha256': file_hash(root / 'inputs.json'), 'output_audit_requested': args.audit,
        'metric_hashes': hashes, 'utc': datetime.now(timezone.utc).isoformat()})
    print({'screens': len(screens), 'confirmations': len(confirmations), 'latency_points': len(operating), 'near_pairs': len(near),
           'fewer_call_near_pairs': len(fewer_near), 'promising_descriptive_pairs': len(promising), 'allocated_gpu_hours': total})


if __name__ == '__main__':
    main()

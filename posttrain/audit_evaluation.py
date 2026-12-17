"""Inspect every retained generation, score, random stream and timed output."""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import math
from pathlib import Path
import statistics

from transformers import AutoTokenizer

from guidance_sweep.common import ppl_weights, token_diagnostics
from .common import CELLS, SCALES, atomic_json, file_hash, object_hash, read_json

STREAM_FIELDS = ['batch_size', 'rng_before', 'rng_after', 'random_draws',
                 'time_grid_sha256', 'initial_latent_sha256', 'time_grid']


def jsonl(path):
    import json
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def close(a, b, tolerance=1e-9):
    assert math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (a, b)


def audit_point(path, inputs, input_hash, tokenizer):
    row = read_json(path)
    directory = path.parent
    identity = row['identity']
    arm, cell, scale, seed = (row[k] for k in ['arm', 'cell', 'sc_cfg', 'seed'])
    contract = inputs['contract']
    assert identity['inputs_sha256'] == input_hash
    assert identity['contract_sha256'] == object_hash(contract)
    assert identity['world_size'] == 8 and identity['ordinary_cfg'] == 1.
    assert (identity['arm'], identity['cell'], identity['sc_cfg'], identity['seed']) == (arm, cell, scale, seed)
    count = 250 if row['stage'] == 'screening' else 1000
    assert identity['stage'] == row['stage'] and row['requested_count'] == identity['requested_count'] == count
    assert scale in SCALES and seed in ([10] if row['stage'] == 'screening' else [20, 21, 22])
    for name, digest in row['artifact_hashes'].items():
        assert file_hash(directory / name) == digest, directory / name
    samples, scores = jsonl(directory / 'samples.jsonl'), jsonl(directory / 'per_sample_scores.jsonl')
    assert [r['id'] for r in samples] == [r['id'] for r in scores] == list(range(count))
    assert len(samples) == len(scores) == row['generated_count'] == count
    gen = read_json(directory / 'generation.json')
    assert gen['identity'] == identity and gen['requested_count'] == gen['generated_count'] == count
    assert gen['samples_sha256'] == file_hash(directory / 'samples.jsonl')
    assert gen['checkpoint_sha256'] == inputs['arms'][arm]['checkpoint_sha256']
    assert gen['ema_state_hash'] == inputs['arms'][arm]['ema_state_hash']
    assert row['evaluator_hash'] == inputs['evaluator']['content_hash']
    assert gen['per_rank_counts'] == ([32] * 7 + [26] if count == 250 else [125] * 8)
    assert [p['rank'] for p in gen['rank_records']] == list(range(8))
    method, n, gamma = CELLS[cell]
    assert (row['sampler'], row['updates'], row['sde_gamma'], row['ordinary_cfg']) == (method, n, gamma, 1.)
    stream = []
    finite = True
    for part in gen['rank_records']:
        traces = part['traces']
        assert [t['batch_size'] for t in traces] == ([gen['per_rank_counts'][part['rank']]] if count == 250 else [64, 61])
        for trace in traces:
            assert trace['model_call_counts'] == {'denoising_forwards_per_batch': n,
                'decoder_forwards_per_batch': 1, 'total_forwards_per_batch': n + 1}
            assert trace['modes'] == ['denoiser'] * n + ['decoder']
            grid = trace['time_grid']
            assert len(grid) == n + 1 and grid[0] == 0. and grid[-1] == 1.
            assert all(a <= b for a, b in zip(grid, grid[1:]))
            assert trace['sde_noise_draw_count'] == (n - 1 if method == 'sde' else 0)
            finite &= trace['finite_and_scale_checks']
        stream.append({'rank': part['rank'], 'traces': [{k: t[k] for k in STREAM_FIELDS} for t in traces]})
    stream_path = directory.parents[4] / 'common_streams' / f'{cell}-seed{seed}-n{count}.json'
    assert read_json(stream_path) == stream and file_hash(stream_path) == gen['common_stream_sha256']
    if not finite:
        assert gen['numerical_status'] == row['numerical_status'] == 'FAILED_NONFINITE'
        assert all(row.get(k) is None for k in ['gen_ppl', 'entropy', 'repeated_4gram_fraction'])
        return {'state': 'recorded_numerical_failure', 'metrics': str(path), 'outputs_retained': count,
                'stream': stream, 'identity': identity}
    assert gen['numerical_status'] == row['numerical_status'] == 'finite'
    texts = [r['generated'] for r in samples]
    token_lists = tokenizer(texts, add_special_tokens=False)['input_ids']
    width = max((min(len(ids), 1024) for text, ids in zip(texts, token_lists) if text.strip()), default=0)
    valid_ppl, entropy, repetition, lengths_before, lengths_after = [], [], [], [], []
    for text, tokens, score in zip(texts, token_lists, scores):
        assert score['nonempty'] == bool(text.strip())
        assert score['text_sha256'] == hashlib.sha256(text.encode()).hexdigest()
        assert score['gpt2_length_before'] == len(tokens)
        assert score['gpt2_length_after'] == min(len(tokens), 1024)
        lengths_before.append(len(tokens))
        lengths_after.append(min(len(tokens), 1024))
        if not text.strip():
            assert score['ppl'] is None and score['ppl_token_weight'] == 0
            assert score['entropy'] is None and score['repeated_4gram_fraction'] is None
            continue
        ids = tokens[:1024]
        diag = token_diagnostics(ids)
        close(score['entropy'], diag['entropy'], 2e-6)
        assert score['repeated_4gram_fraction'] == diag['repeated_4gram_fraction']
        assert score['ppl_token_weight'] == ppl_weights(ids, width, tokenizer.eos_token_id)
        entropy.append(score['entropy'])
        if score['repeated_4gram_fraction'] is not None:
            repetition.append(score['repeated_4gram_fraction'])
        if score['ppl'] is not None:
            valid_ppl.append(score)
    nonempty = [t for t in texts if t.strip()]
    assert row['nonempty_count'] == len(nonempty)
    assert row['ppl_scored_count'] == len(valid_ppl) and row['entropy_scored_count'] == len(entropy)
    assert row['repeated_4gram_fraction_defined_count'] == len(repetition)
    close(row['empty_fraction'], 1 - len(nonempty) / count)
    assert row['duplicate_text_rate'] == (1 - len(set(nonempty)) / len(nonempty) if nonempty else None)
    for values, field in [(entropy, 'entropy'), (repetition, 'repeated_4gram_fraction'),
                          (lengths_before, 'gpt2_length_before'), (lengths_after, 'gpt2_length_after')]:
        if values:
            close(row[field], statistics.mean(values), 2e-6 if field == 'entropy' else 1e-9)
        else:
            assert row[field] is None
    if row['gen_ppl'] is not None:
        close(row['gen_ppl'], math.exp(row['total_weighted_evaluator_nll'] / row['total_scored_token_weight']))
        if not row['scoring_failures']:
            weight = sum(r['ppl_token_weight'] for r in valid_ppl)
            assert weight == row['total_scored_token_weight']
            close(row['gen_ppl'], math.exp(math.fsum(math.log(r['ppl']) * r['ppl_token_weight']
                                                    for r in valid_ppl) / weight))
    return {'state': 'passed', 'metrics': str(path), 'metrics_sha256': file_hash(path),
        'outputs_retained': count, 'scored': len(valid_ppl), 'empty': count - len(nonempty),
        'undefined_repetition': count - len(repetition), 'stream': stream, 'identity': identity,
        'scope': 'All outputs retokenized; counts, cap, duplicate/entropy/repetition, weights and weighted NLL identity checked; no new GPT2 forward'}


def audit_latency(path, contract, input_hash, tokenizer, n):
    measured = read_json(path)
    assert measured['identity']['inputs_sha256'] == input_hash
    assert measured['identity']['contract_sha256'] == object_hash(contract)
    assert measured['identity']['protocol'] == contract['latency']
    assert measured['denoiser_calls_per_batch'] == n and measured['final_decoder_calls_per_batch'] == 1
    assert measured['model_forwards_per_batch'] == n + 1
    assert file_hash(path.parent / 'samples.jsonl') == measured['samples_sha256']
    outputs = defaultdict(list)
    for row in jsonl(path.parent / 'samples.jsonl'):
        outputs[row['layout'], row['repetition']].append(row)
    timings = measured['repetitions']
    assert len(timings) == 50 and len(outputs) == 50
    for layout in ['one_H100_batch1', 'eight_H100_batch8_per_rank']:
        ranks, batch = (1, 1) if layout == 'one_H100_batch1' else (8, 8)
        values = [r for r in timings if r['layout'] == layout]
        assert [r['repetition'] for r in values] == list(range(25))
        for row in values:
            rep = row['repetition']
            samples = outputs[layout, rep]
            assert len(samples) == row['generated_count'] == ranks * batch
            assert sorted((s['rank'], s['local_id']) for s in samples) == list(
                (rank, i) for rank in range(ranks) for i in range(batch))
            assert row['warmup'] == (rep < 5)
            assert row['seconds'] > 0 and math.isfinite(row['seconds'])
            assert len(row['rank_seconds']) == ranks and row['seconds'] == max(row['rank_seconds'])
            assert row['calls_per_batch_per_rank'] == n + 1 and row['final_decoder_forwards'] == 1
            assert row['all_ranks_total_forwards'] == (n + 1) * ranks
            texts = [s['generated'] for s in samples]
            ids = tokenizer(texts, add_special_tokens=False)['input_ids']
            tokens = sum(min(len(v), 1024) if text.strip() else 0 for text, v in zip(texts, ids))
            assert row['nonempty_count'] == sum(bool(t.strip()) for t in texts)
            assert row['useful_gpt2_tokens_after_cap'] == tokens
            close(row['useful_tokens_per_second'], tokens / row['seconds'])
            close(row['sequences_per_second'], ranks * batch / row['seconds'])
        summary = measured['summary'][layout]
        timed = values[5:]
        assert summary['warmup_count'] == 5 and summary['timed_count'] == 20
        for field in ['seconds', 'useful_tokens_per_second', 'sequences_per_second']:
            values_for_field = [r[field] for r in timed]
            close(summary[field]['mean'], statistics.mean(values_for_field))
            close(summary[field]['sample_sd'], statistics.stdev(values_for_field))
            close(summary[field]['se'], statistics.stdev(values_for_field) / math.sqrt(20))
        total_outputs = sum(r['generated_count'] for r in timed)
        close(summary['mean_gpt2_tokens_per_output'], sum(r['useful_gpt2_tokens_after_cap'] for r in timed) / total_outputs)
        close(summary['empty_fraction'], 1 - sum(r['nonempty_count'] for r in timed) / total_outputs)
    return {'state': 'passed', 'path': str(path), 'sha256': file_hash(path),
            'warmups_per_layout': 5, 'timed_per_layout': 20, 'all_timed_outputs_retained_and_retokenized': True}


def audit(root, inputs_path, arm, output, partial=False):
    root = Path(root).resolve()
    inputs = read_json(inputs_path)
    input_hash = file_hash(inputs_path)
    tokenizer = AutoTokenizer.from_pretrained(inputs['evaluator']['path'], local_files_only=True)
    records, missing, streams = [], [], {}
    for cell in CELLS:
        for scale in SCALES:
            path = root / arm / 'screening' / cell / f'sc_{scale:g}/seed_10/metrics.json'
            if not path.exists():
                missing.append(str(path))
                continue
            point = audit_point(path, inputs, input_hash, tokenizer)
            key = cell, 10, 250
            if key in streams:
                assert streams[key] == point['stream']
            streams[key] = point.pop('stream')
            records.append(point)
    frozen_path = root / 'frozen-selections.json'
    latencies, confirmation_count = [], 0
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        assert arm in frozen['arms'] and frozen['contract_sha256'] == object_hash(inputs['contract'])
        if arm != 'ELF-Base':
            assert set(frozen['arms']) == {'ELF-Continue', 'ELF-PredCE'}
        for name, digest in frozen['screening_hashes'].items():
            assert file_hash(name) == digest
        from .selection_audit import audit_selection
        audit_selection(root, frozen)
        frozen_time = datetime.fromisoformat(frozen['frozen_at_utc']).timestamp()
        for cell, choice in frozen['arms'][arm].items():
            for selected in choice['selected']:
                scale = selected['sc_cfg']
                for seed in [20, 21, 22]:
                    path = root / arm / 'confirmation' / cell / f'sc_{scale:g}/seed_{seed}/metrics.json'
                    if not path.exists():
                        missing.append(str(path))
                        continue
                    point = audit_point(path, inputs, input_hash, tokenizer)
                    assert read_json(path)['started'] >= frozen_time
                    key = cell, seed, 1000
                    if key in streams:
                        assert streams[key] == point['stream']
                    streams[key] = point.pop('stream')
                    records.append(point)
                    confirmation_count += 1
                path = root / arm / 'latency' / cell / f'sc_{scale:g}/latency.json'
                if path.exists():
                    latencies.append(audit_latency(path, inputs['contract'], input_hash, tokenizer, CELLS[cell][1]))
                else:
                    missing.append(str(path))
    else:
        missing.append(str(frozen_path))
    if not partial:
        assert not missing, f'Missing {len(missing)} required evaluation artifacts'
    result = {'state': 'passed' if not missing else 'partial', 'arm': arm, 'missing': missing,
        'screen_points': len(records) - confirmation_count, 'confirmation_seed_points': confirmation_count,
        'points': records, 'latency': latencies,
        'common_streams': {f'{cell}-seed{seed}-n{count}': object_hash(value) for (cell, seed, count), value in streams.items()},
        'inputs_sha256': input_hash, 'contract_sha256': object_hash(inputs['contract']),
        'source_sha256': file_hash(__file__)}
    atomic_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--arm', choices=['ELF-Base', 'ELF-Continue', 'ELF-PredCE'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    result = audit(args.root, args.inputs, args.arm, args.output, args.partial)
    print({k: result[k] for k in ['state', 'arm', 'screen_points', 'confirmation_seed_points']})


if __name__ == '__main__':
    main()

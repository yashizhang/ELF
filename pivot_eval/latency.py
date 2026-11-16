"""Warm synchronized wall-clock cost, with disjoint benchmark streams."""
import json
import statistics
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from guidance_sweep.run import broadcast, write_rows
from t5_adaptation.common import atomic_json, file_hash
from .common import CELLS, CONTRACT, reset_rng, summarize
from .runtime import sample_batch, texts_from_ids


def measure(worker, arm, cell, scale, model, cfg, tokenizer):
    path = worker.root / arm / 'latency' / cell / f'sc_{scale:g}'
    identity = worker.identity | {'arm': arm, 'cell': cell, 'sc_cfg': scale, 'protocol': CONTRACT['latency']}
    done = None
    if worker.rank == 0 and (path / 'latency.json').exists():
        from t5_adaptation.common import read_json
        done = read_json(path / 'latency.json')
        assert done['identity'] == identity
        assert file_hash(path / 'samples.jsonl') == done['samples_sha256']
    if broadcast(done):
        return
    rank = worker.rank
    local = []
    n = CELLS[cell][0]
    for layout, batch in [('one_H100_batch1', 1), ('eight_H100_batch8_per_rank', 8)]:
        for repetition in range(25):
            generator = reset_rng(950000 + repetition + (100 if batch == 8 else 0), rank)
            dist.barrier()
            if batch == 8 or rank == 0:
                torch.cuda.synchronize()
                started = time.perf_counter()
                _, ids, _, calls = sample_batch(model, cfg, tokenizer, cell, scale, generator, batch, audit=False)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                texts = texts_from_ids(ids, tokenizer)
                assert calls['total_forwards_per_batch'] == n + 1
                local.append({'layout': layout, 'repetition': repetition, 'warmup': repetition < 5,
                              'rank': rank, 'seconds': elapsed, 'texts': texts, 'calls': calls})
            dist.barrier()
    gathered = [None] * 8
    dist.all_gather_object(gathered, local)
    if rank == 0:
        path.mkdir(parents=True, exist_ok=True)
        gpt2 = AutoTokenizer.from_pretrained(worker.inputs['evaluator']['path'], local_files_only=True)
        rows, timings = [], []
        parts = [r for group in gathered for r in group]
        for layout, batch in [('one_H100_batch1', 1), ('eight_H100_batch8_per_rank', 8)]:
            for repetition in range(25):
                current = [r for r in parts if r['layout'] == layout and r['repetition'] == repetition]
                assert len(current) == (1 if batch == 1 else 8)
                seconds = max(r['seconds'] for r in current)
                texts = [t for r in current for t in r['texts']]
                lengths = [min(1024, len(ids)) if t.strip() else 0 for t, ids in
                           zip(texts, gpt2(texts, add_special_tokens=False)['input_ids'])]
                item = {'layout': layout, 'repetition': repetition, 'warmup': repetition < 5,
                        'seconds': seconds, 'rank_seconds': [r['seconds'] for r in current],
                        'generated_count': len(texts), 'nonempty_count': sum(bool(t.strip()) for t in texts),
                        'useful_gpt2_tokens_after_cap': sum(lengths), 'useful_tokens_per_second': sum(lengths) / seconds,
                        'sequences_per_second': len(texts) / seconds,
                        'calls_per_batch_per_rank': n + 1, 'final_decoder_forwards': 1,
                        'all_ranks_total_forwards': (n + 1) * len(current)}
                timings.append(item)
                for r in current:
                    rows.extend({'layout': layout, 'repetition': repetition, 'warmup': repetition < 5,
                                 'rank': r['rank'], 'local_id': i, 'generated': t} for i, t in enumerate(r['texts']))
        write_rows(path / 'samples.jsonl', rows)
        summary = {}
        for layout in ['one_H100_batch1', 'eight_H100_batch8_per_rank']:
            selected = [r for r in timings if r['layout'] == layout and not r['warmup']]
            summary[layout] = {'warmup_count': 5, 'timed_count': len(selected),
                'seconds': summarize(r['seconds'] for r in selected),
                'useful_tokens_per_second': summarize(r['useful_tokens_per_second'] for r in selected),
                'sequences_per_second': summarize(r['sequences_per_second'] for r in selected),
                'mean_gpt2_tokens_per_output': sum(r['useful_gpt2_tokens_after_cap'] for r in selected) /
                    sum(r['generated_count'] for r in selected),
                'empty_fraction': 1 - sum(r['nonempty_count'] for r in selected) / sum(r['generated_count'] for r in selected)}
        atomic_json(path / 'latency.json', {'identity': identity, 'summary': summary, 'repetitions': timings,
                    'samples_sha256': file_hash(path / 'samples.jsonl'), 'benchmark_seeds': [950000, 950124],
                    'updates': n, 'denoiser_calls_per_batch': n, 'final_decoder_calls_per_batch': 1,
                    'model_forwards_per_batch': n + 1, 'all_samples_retained': True})
        print(json.dumps({'arm': arm, 'cell': cell, 'sc_cfg': scale, 'stage': 'latency',
              'batch1_seconds': summary['one_H100_batch1']['seconds']['mean'],
              'eight_gpu_seconds': summary['eight_H100_batch8_per_rank']['seconds']['mean']}), flush=True)
    dist.barrier()

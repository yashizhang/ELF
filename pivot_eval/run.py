"""Explicit-arm worker for the common five-model evaluation contract."""
import argparse
from datetime import datetime, timedelta, timezone
import gc
import json
import os
from pathlib import Path
import time
import traceback

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from configs.config import load_config_from_yaml
from guidance_sweep.run import broadcast, load_model, write_rows
from utils.metrics_utils import Metrics
from t5_adaptation.common import atomic_json, file_hash, object_hash, read_json, state_hash
from .common import ARMS, CELLS, SCALES, CONTRACT, freeze, reset_rng, score_texts, tensor_hash
from .runtime import sample_batch, stream_only, texts_from_ids


def now():
    return datetime.now(timezone.utc).isoformat()


class Worker:
    def __init__(self, args):
        self.args, self.rank = args, dist.get_rank()
        self.root = Path(args.root).resolve()
        self.inputs = read_json(args.inputs)
        canonical_contract = json.loads(json.dumps(CONTRACT))
        assert self.inputs.get('contract', canonical_contract) == canonical_contract
        self.identity = {'inputs_sha256': file_hash(args.inputs), 'contract_sha256': object_hash(CONTRACT),
                         'release': os.environ['PIVOT_RELEASE'], 'world_size': 8}
        self.scorer = None
        self.t5 = AutoTokenizer.from_pretrained(self.inputs['t5']['path'], local_files_only=True) if self.rank == 0 else None

    def get_scorer(self):
        if self.scorer is None:
            self.scorer = Metrics(self.inputs['evaluator']['path'], eval_ppl_batch_size=64, eval_context_size=1024)
        return self.scorer

    def release_scorer(self):
        self.scorer = None
        gc.collect()
        torch.cuda.empty_cache()

    def load(self, arm):
        spec = self.inputs['arms'][arm]
        assert file_hash(spec['config']) == spec['config_sha256']
        # Preserve the retained confirmation compilation order. Starting with a
        # singleton then dynamic batches changes Inductor's numerical kernels.
        # Extra audit/latency shapes compile before their timed repetitions.
        return load_model(spec, (64, 61))

    def finish_model(self, base, arm):
        h = state_hash(base.state_dict())
        assert h == self.inputs['arms'][arm]['ema_state_hash']
        assert all(not p.requires_grad and p.grad is None for p in base.parameters())
        return h

    def setting(self, arm, cell, scale, seed, count, stage, model, cfg, tokenizer):
        directory = self.root / arm / stage / cell / f'sc_{scale:g}' / f'seed_{seed}'
        identity = self.identity | {'arm': arm, 'cell': cell, 'sc_cfg': scale, 'ordinary_cfg': 1.,
                                    'seed': seed, 'requested_count': count, 'stage': stage}
        finished = None
        if self.rank == 0 and (directory / 'metrics.json').exists():
            finished = read_json(directory / 'metrics.json')
            assert finished['identity'] == identity
            for name, h in finished['artifact_hashes'].items():
                assert file_hash(directory / name) == h
        finished = broadcast(finished)
        if finished:
            return finished
        generation = None
        if self.rank == 0:
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(self.root / arm / 'status.json', identity | {'state': 'running', 'utc': now()})
            if (directory / 'generation.json').exists():
                generation = read_json(directory / 'generation.json')
                assert generation['identity'] == identity
                assert file_hash(directory / 'samples.jsonl') == generation['samples_sha256']
        generation = broadcast(generation)
        started = time.time()
        if generation is None:
            generator = reset_rng(seed, self.rank)
            block = (count + 7) // 8
            local_count = min(block, max(0, count - self.rank * block))
            texts, traces, token_hashes = [], [], []
            for offset in range(0, local_count, 64):
                _, ids, trace, counts = sample_batch(model, cfg, tokenizer, cell, scale, generator,
                                                    min(64, local_count - offset))
                texts.extend(texts_from_ids(ids, tokenizer))
                token_hashes.append(tensor_hash(ids))
                traces.append(trace)
            gathered = [None] * 8
            dist.all_gather_object(gathered, {'rank': self.rank, 'texts': texts, 'traces': traces, 'token_hashes': token_hashes})
            if self.rank == 0:
                rows = [{'id': i, 'generated': text} for i, text in enumerate(t for part in gathered for t in part['texts'])]
                assert len(rows) == count
                write_rows(directory / 'samples.jsonl', rows)
                stream = [{'rank': p['rank'], 'traces': [stream_only(t) for t in p['traces']]} for p in gathered]
                reference = self.root / 'common_streams' / f'{cell}-seed{seed}-n{count}.json'
                if reference.exists():
                    assert read_json(reference) == stream, 'Scale/model execution changed paired random draws'
                else:
                    atomic_json(reference, stream)
                finite = all(t['finite_and_scale_checks'] for p in gathered for t in p['traces'])
                generation = {'identity': identity, 'samples_sha256': file_hash(directory / 'samples.jsonl'),
                    'checkpoint_sha256': self.inputs['arms'][arm]['checkpoint_sha256'],
                    'ema_state_hash': self.inputs['arms'][arm]['ema_state_hash'],
                    'numerical_status': 'finite' if finite else 'FAILED_NONFINITE',
                    'requested_count': count, 'generated_count': count,
                    'per_rank_counts': [len(p['texts']) for p in gathered],
                    'rank_records': [{k: v for k, v in p.items() if k != 'texts'} for p in gathered],
                    'common_stream_sha256': file_hash(reference), 'ended_utc': now()}
                atomic_json(directory / 'generation.json', generation)
            generation = broadcast(generation)
        if self.rank == 0:
            rows = [json.loads(s) for s in (directory / 'samples.jsonl').read_text().splitlines()]
            if generation['numerical_status'] == 'finite':
                scorer = self.get_scorer()
                summary, per_sample = score_texts(rows, scorer, self.t5)
                # Retain exact aggregate NLL and denominator from the executed scorer.
                summary.update(total_weighted_evaluator_nll=float(scorer.gen_ppl.mean_value),
                               total_scored_token_weight=float(scorer.gen_ppl.weight))
            else:
                summary = {'requested_count': count, 'generated_count': count, 'nonempty_count': None,
                           'gen_ppl': None, 'entropy': None, 'repeated_4gram_fraction': None,
                           'failure': 'Nonfinite sampler state/logits; argmax text retained but not scored as valid generation.'}
                per_sample = [{'id': r['id'], 'failure': summary['failure']} for r in rows]
            write_rows(directory / 'per_sample_scores.jsonl', per_sample)
            finished = summary | {'identity': identity, 'arm': arm, 'cell': cell, 'sc_cfg': scale, 'seed': seed,
                'stage': stage, 'numerical_status': generation['numerical_status'], 'sampler': CELLS[cell][1],
                'updates': CELLS[cell][0], 'sde_gamma': CELLS[cell][2], 'ordinary_cfg': 1.,
                'samples_file': str(directory / 'samples.jsonl'), 'scores_file': str(directory / 'per_sample_scores.jsonl'),
                'artifact_hashes': {n: file_hash(directory / n) for n in ['samples.jsonl', 'generation.json', 'per_sample_scores.jsonl']},
                'started': started, 'ended': time.time(), 'evaluator_hash': self.inputs['evaluator']['content_hash']}
            atomic_json(directory / 'metrics.json', finished)
            print(json.dumps({k: finished[k] for k in ['arm', 'stage', 'cell', 'sc_cfg', 'seed', 'gen_ppl', 'entropy', 'numerical_status']}), flush=True)
        return broadcast(finished)

    def preflight(self, arm, model, cfg, tokenizer):
        result = None
        if self.rank == 0:
            observations = {}
            for cell in CELLS:
                latent, ids, trace, counts = sample_batch(model, cfg, tokenizer, cell, 3., reset_rng(900101), 1)
                observations[cell] = {'trace': trace, 'counts': counts, 'tokens_sha256': tensor_hash(ids)}
            a = sample_batch(model, cfg, tokenizer, 'ODE-8', 3., reset_rng(900102), 32)
            sample_batch(model, cfg, tokenizer, 'ODE-8', .5, reset_rng(900102), 32)
            again = sample_batch(model, cfg, tokenizer, 'ODE-8', 3., reset_rng(900102), 32)
            assert torch.equal(a[0], again[0]) and torch.equal(a[1], again[1]) and a[2] == again[2]
            result = {'arm': arm, 'cells': observations, 'A_B_A': {'seed': 900102, 'batch': 32, 'cell': 'ODE-8',
                      'sc_order': [3., .5, 3.], 'latent_tokens_rng_exact': True}, 'identity': self.identity, 'utc': now()}
            if arm == 'ELF-Base':
                replays = {}
                for cell, old_cell in [('SDE-32', 'primary'), ('SDE-64', 'secondary')]:
                    historical = Path('/home/toolkit/ELF/artifacts/guidance_sweep_20261015/A_measured_local/confirmation') / old_cell / 'sc_3/seed_20'
                    replay_latent, ids, trace, counts = sample_batch(model, cfg, tokenizer, cell, 3., reset_rng(20), 64)
                    texts = texts_from_ids(ids, tokenizer)
                    old_rows = [json.loads(s) for s in (historical / 'samples.jsonl').read_text().splitlines()][:64]
                    exact = texts == [r['generated'] for r in old_rows]
                    old_gen = read_json(historical / 'generation.json')
                    old_trace = old_gen['rank_records'][0]['randomness'][0]
                    initial_equal = trace['initial_latent_sha256'] == old_trace['initial_latent_sha256']
                    schedule_equal = trace['time_grid_sha256'] == old_trace['time_grid_sha256']
                    from guidance_sweep.run import sample_batch as retained_sample_batch
                    from utils.generation_utils import mask_after_eos
                    direct_latent, direct_ids, direct_trace = retained_sample_batch(model, cfg, old_cell, 3., reset_rng(20), 64)
                    direct_ids = mask_after_eos(direct_ids, tokenizer.eos_token_id, tokenizer.pad_token_id)
                    direct_texts = texts_from_ids(direct_ids, tokenizer)
                    direct_equal = texts == direct_texts
                    direct_latent_equal = torch.equal(replay_latent, direct_latent)
                    diagnostic = {'cell': cell, 'stored_text_equal': exact, 'stored_initial_equal': initial_equal,
                        'stored_schedule_equal': schedule_equal, 'identical_text_count': sum(t == r['generated'] for t, r in zip(texts, old_rows)),
                        'retained_runner_text_equal': direct_equal, 'retained_runner_latent_equal': direct_latent_equal,
                        'retained_runner_trace': direct_trace,
                        'new_trace': trace, 'old_trace': old_trace,
                        'new_texts': texts, 'old_texts': [r['generated'] for r in old_rows]}
                    atomic_json(self.root / arm / f'replay-diagnostic-{cell}-{time.time_ns()}.json', diagnostic)
                    assert direct_equal and direct_latent_equal, 'Instrumentation differs from retained direct runner'
                    assert initial_equal and schedule_equal, 'Historical input stream drift'
                    assert all(trace['rng_after'][k] == old_trace['rng_after'][k] for k in old_trace['rng_after']), 'Historical noise stream drift'
                    assert trace['finite_and_scale_checks'], 'Base replay contains nonfinite states or incorrect scale'
                    scorer = self.get_scorer()
                    current_summary, current_scores = score_texts([{'id': i, 'generated': t} for i, t in enumerate(texts)], scorer, self.t5)
                    summary, scored = score_texts([{'id': i, 'generated': r['generated']} for i, r in enumerate(old_rows)], scorer, self.t5)
                    diagnostic.update(current_summary=current_summary, old_text_subset_rescored_summary=summary,
                                      metric_deltas_current_minus_historical_subset={k: current_summary[k] - summary[k]
                                          for k in ['gen_ppl', 'entropy', 'repeated_4gram_fraction']},
                                      replay_scope='Exact current retained-runner latent/token parity, historical input/noise streams, and scorer replay. Historical generated strings may differ; no historical result is reused as a new measurement.')
                    atomic_json(self.root / arm / f'replay-scored-{cell}-{time.time_ns()}.json', diagnostic)
                    write_rows(self.root / arm / f'replay-scored-{cell}-examples.jsonl', [
                        {'id': i, 'current': texts[i], 'historical': old_rows[i]['generated'],
                         'current_score': current_scores[i], 'historical_rescored': scored[i]} for i in range(64)])
                    old_scores = [json.loads(s) for s in (historical / 'per_sample_scores.jsonl').read_text().splitlines()][:64]
                    relative_errors = [abs(x['ppl'] - y['ppl']) / y['ppl'] for x, y in zip(scored, old_scores) if x['ppl'] and y['ppl']]
                    # Same evaluator batch-64 and cap; exact generated strings/streams are mandatory.
                    assert max(relative_errors, default=0.) <= 1e-5, 'Scorer replay drift'
                    replays[cell] = {'count': 64, 'seed': 20, 'sample_IDs': [0, 63], 'all_text_exact': exact,
                                     'initial_latent_exact': initial_equal, 'schedule_exact': schedule_equal,
                                     'current_retained_runner_latents_tokens_exact': direct_equal and direct_latent_equal,
                                     'noise_rng_states_exact': True, 'finite_and_scale_checks': trace['finite_and_scale_checks'],
                                     'current_subset_metrics': current_summary, 'historical_subset_metrics': summary,
                                     'max_sentence_ppl_relative_error': max(relative_errors, default=0.),
                                     'old_metrics': str(historical / 'metrics.json'), 'old_metrics_sha256': file_hash(historical / 'metrics.json')}
                result['retained_local_A_replay'] = replays
            atomic_json(self.root / arm / ('preflight_diagnostic.json' if self.args.diagnose_replay else 'preflight.json'), result)
        broadcast(result)

    def phase(self, arm, phase):
        base, model, cfg, tokenizer = self.load(arm)
        if phase == 'preflight':
            self.preflight(arm, model, cfg, tokenizer)
        elif phase == 'screening':
            assert (self.root / arm / 'preflight.json').exists()
            for cell in CELLS:
                for scale in SCALES:
                    self.setting(arm, cell, scale, 10, 250, 'screening', model, cfg, tokenizer)
        elif phase in ['confirmation', 'confirm_latency', 'latency']:
            selection = read_json(self.args.selection or self.root / 'frozen-selections.json')
            assert arm in selection['arms'] and selection['contract_sha256'] == object_hash(CONTRACT)
            for cell in CELLS:
                for choice in selection['arms'][arm][cell]['selected']:
                    scale = choice['sc_cfg']
                    if phase != 'latency':
                        for seed in [20, 21, 22]:
                            self.setting(arm, cell, scale, seed, 1000, 'confirmation', model, cfg, tokenizer)
                    if phase in ['latency', 'confirm_latency']:
                        self.release_scorer()
                        from .latency import measure
                        measure(self, arm, cell, scale, model, cfg, tokenizer)
        final_hash = self.finish_model(base, arm)
        if self.rank == 0:
            atomic_json(self.root / arm / f'{phase}_completed.json', {'state': 'completed', 'arm': arm, 'phase': phase,
                         'ema_unchanged': True, 'ema_state_hash': final_hash, 'identity': self.identity, 'utc': now()})
        self.release_scorer()
        del base, model, cfg, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--phase', choices=['workflow', 'preflight', 'screening', 'confirmation', 'latency', 'confirm_latency'], required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--selection')
    parser.add_argument('--diagnose-replay', action='store_true')
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    assert torch.cuda.device_count() == 8 and all('H100' in torch.cuda.get_device_name(i) for i in range(8))
    dist.init_process_group('gloo', timeout=timedelta(hours=4))
    assert dist.get_world_size() == 8 and os.environ['PIVOT_ACCOUNT'] == 'snow.research.er'
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    worker = Worker(args)
    try:
        if worker.rank == 0:
            for name, h in worker.inputs['evaluator']['files'].items():
                assert file_hash(Path(worker.inputs['evaluator']['path']) / name) == h
            from t5_adaptation.common import runtime_info
            atomic_json(worker.root / f'runtime-{args.arm}-{args.phase}-{time.time_ns()}.json', runtime_info() | worker.identity)
        dist.barrier()
        if args.phase == 'workflow':
            arms = ['ELF-Base', 'Saved-L2', 'Saved-L5']
            for phase in ['preflight', 'screening']:
                for arm in arms:
                    worker.phase(arm, phase)
            if worker.rank == 0:
                freeze(worker.root, arms)
            dist.barrier()
            for arm in arms:
                worker.phase(arm, 'confirm_latency')
        else:
            worker.phase(args.arm, args.phase)
        if worker.rank == 0:
            atomic_json(worker.root / f'{args.arm}-{args.phase}-completed.json', {'state': 'completed', 'utc': now(), 'identity': worker.identity})
    except BaseException as error:
        if worker.rank == 0:
            atomic_json(worker.root / f'failure-{time.time_ns()}.json', {'error': repr(error), 'traceback': traceback.format_exc(),
                         'arm': args.arm, 'phase': args.phase, 'utc': now(), 'identity': worker.identity})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

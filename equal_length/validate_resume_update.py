"""Disposable eight-rank next-update check from an existing ELF checkpoint.

The reference supplies the canonical batch suffix and cheap placeholders for
the pure discarded prefix. CPU tests separately verify that eliding those
fetches preserves worker RNGs, input arrays, and the following epoch.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler

import train as training
from configs.config import load_config_from_yaml
from t5_adaptation.common import atomic_json, file_hash, rng_state
from utils.train_utils import unwrap_model


def digest(value):
    h = hashlib.sha256()
    def add(x):
        h.update(type(x).__name__.encode())
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            if t.is_floating_point():
                assert torch.isfinite(t).all()
            h.update(str((str(t.dtype), tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            h.update(str((str(x.dtype), x.shape)).encode())
            h.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                add(k)
                add(x[k])
        elif isinstance(x, (list, tuple)):
            for item in x:
                add(item)
        elif x is None or isinstance(x, (str, int, float, bool, np.generic)):
            h.update(repr(x).encode())
        else:
            raise TypeError(type(x))
    add(value)
    return h.hexdigest()


class CanonicalSuffix(Sampler):
    def __init__(self, source, skip):
        self.size, self.batch_size = source.size, source.batch_size
        self.rank, self.world_size = source.rank, source.world_size
        self.seed, self.total_size = source.seed, source.total_size
        self.skip, self.epoch = skip, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total_size // self.world_size - self.skip * self.batch_size

    def __iter__(self):
        values = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        values.extend(values[:self.total_size - self.size])
        shard = values[self.rank::self.world_size]
        return iter(shard[self.skip * self.batch_size:])


class ReferenceLoader:
    def __init__(self, loader, skip):
        self.sampler = CanonicalSuffix(loader.sampler, skip)
        assert skip % loader.num_workers == 0, "Reference checkpoint must align with a worker cycle"
        self.skip = skip
        self.loader = DataLoader(loader.dataset, batch_size=loader.batch_size,
            sampler=self.sampler, num_workers=loader.num_workers, collate_fn=loader.collate_fn,
            drop_last=loader.drop_last, persistent_workers=loader.persistent_workers,
            pin_memory=loader.pin_memory, generator=loader.generator)

    def __iter__(self):
        iterator = iter(self.loader)
        for _ in range(self.skip):
            yield None
        yield from iterator


class ProbeComplete(Exception):
    pass


def state_record(state):
    return {'params': digest(unwrap_model(state.model).state_dict()),
            'ema': digest(state.ema_params1), 'optimizer': digest(state.optimizer.state_dict()),
            'scheduler': digest(state.lr_scheduler.state_dict()),
            'rng': digest(rng_state()), 'dropout_rng': digest(state.dropout_generator.get_state()),
            'identity': digest(state.experiment_identity), 'step': int(state.step), 'epoch': float(state.epoch)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--variant', choices=['reference', 'fast'])
    parser.add_argument('--deterministic-probe', action='store_true',
                        help='Diagnostic only: require deterministic kernels without changing production settings')
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    assert os.environ.get('GUIDANCE_ACCOUNT') == 'snow.research.er'
    assert int(os.environ['WORLD_SIZE']) == 8
    if args.deterministic_probe:
        torch.use_deterministic_algorithms(True)
    rank = int(os.environ['RANK'])
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / f'rank-{rank}.json').exists()
    original_loader, original_step = training.get_dataloader, training.train_step
    # Delivery scheduling is not part of this math check; CPU equivalence tests
    # exercise the actual background prefetcher and its complete next epoch.
    training.prefetch_to_device = lambda iterator, size: iterator
    records = {}
    for variant in ([args.variant] if args.variant else ['reference', 'fast']):
        config = load_config_from_yaml(str(root / 'T5-11B-B/elf.yml'))
        config.resume = args.checkpoint
        config.output_dir = str(output / variant)
        config.fast_resume_data_skip = variant == 'fast'
        assert config.global_batch_size == 512 and config.num_workers == 8
        assert not config.use_wandb and config.hf_repo_id is None
        loaders, steps, record = [], [0], {}
        def make_loader(*a, **kw):
            loader = original_loader(*a, **kw)
            if variant == 'reference':
                result = ReferenceLoader(loader, 17000)
                loaders.append(result.loader)
                return result
            loaders.append(loader)
            return loader
        def step(state, **kw):
            if steps[0] == 0:
                record['before'] = state_record(state)
                record['first_prepared_batch'] = digest(kw['batch'])
                result = original_step(state, **kw)
                record['metrics'] = digest(result[1])
                steps[0] += 1
                return result
            record['after'] = state_record(state)
            record['second_prepared_batch'] = digest(kw['batch'])
            raise ProbeComplete
        training.get_dataloader, training.train_step = make_loader, step
        try:
            training.run_training(config)
        except ProbeComplete:
            pass
        finally:
            for loader in loaders:
                if loader._iterator is not None:
                    loader._iterator._shutdown_workers()
        assert steps[0] == 1 and record['before']['step'] == 17000 and record['after']['step'] == 17001
        records[variant] = record
        dist.barrier()
        gc.collect()
        torch.cuda.empty_cache()
    same = len(records) == 1 or records['reference'] == records['fast']
    status = 'recorded' if len(records) == 1 else ('passed' if same else 'failed')
    atomic_json(output / f'rank-{rank}.json', {'rank': rank, 'status': status,
        'deterministic_probe': args.deterministic_probe,
        'records': records, 'checkpoint': args.checkpoint,
        'scope': 'One real eight-rank ELF update, optimizer/EMA/scheduler state, two prepared OWT batches and all saved model RNG streams. Reference inputs are the independently constructed canonical suffix; data-fetch equivalence is separately tested.'})
    passed = [None] * 8
    dist.all_gather_object(passed, same)
    if rank == 0:
        atomic_json(output / 'result.json', {'status': 'recorded' if args.variant else ('passed' if all(passed) else 'failed'),
            'deterministic_probe': args.deterministic_probe,
            'ranks': passed, 'checkpoint': args.checkpoint, 'checkpoint_sha256': file_hash(args.checkpoint),
            'implementation': {p: file_hash(p) for p in ['src/train.py', 'src/utils/data_utils.py',
                'src/configs/config.py', 'equal_length/validate_resume_update.py']}})
    dist.barrier()
    dist.destroy_process_group()
    assert all(passed), 'Next-update equivalence failed; do not deploy'


if __name__ == '__main__':
    main()

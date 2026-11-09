"""Trajectory checks for skipping pure data work before a saved ELF update."""
from copy import deepcopy
import hashlib
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import get_worker_info

from utils.data_utils import FullEpochSampler, get_dataloader, position_full_epoch_resume, prepare_batch
from utils.train_utils import prefetch_to_device


class PureRows:
    def __len__(self):
        return 8 * 4 * 20 - 3

    def __getitem__(self, index):
        worker = get_worker_info()
        worker_state = None
        if worker is not None:
            worker_state = hashlib.sha256(pickle.dumps((random.getstate(),
                np.random.get_state(), torch.get_rng_state().numpy()))).hexdigest()
        return {"input_ids": np.arange(8, dtype=np.int64) + index % 17,
                "index": index, "input": (None if worker is None else worker.id, worker_state)}


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def trajectory(workers, consumed, fast):
    torch.set_num_threads(1)
    random.seed(174)
    np.random.seed(175)
    torch.manual_seed(176)
    model = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.Dropout(.1), torch.nn.Linear(12, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    # A nonempty optimizer checkpoint and noninitial global RNG state.
    model(torch.ones(4, 8)).square().mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    saved_model, saved_opt, saved_rng = deepcopy(model.state_dict()), deepcopy(opt.state_dict()), rng()
    model.load_state_dict(saved_model)
    opt.load_state_dict(saved_opt)
    restore_rng(saved_rng)
    loader = get_dataloader(PureRows(), batch_size=4, num_workers=workers,
                            max_seq_length=8, distributed=False, full_epochs=True, seed=42)
    generator = torch.Generator().manual_seed(177)
    outputs = []
    try:
        for epoch in (1, 2):
            loader.sampler.set_epoch(epoch)
            skip = consumed if epoch == 1 else 0
            start = position_full_epoch_resume(loader, skip) if fast and skip else 0
            iterator = iter(loader)
            for batch_index, batch in enumerate(prefetch_to_device(iterator, size=4), start=start):
                if batch_index < skip:
                    continue
                batch = prepare_batch(batch, SimpleNamespace(label_drop_prob=.2), generator)
                output = model(batch['input_ids'].float() / 32)
                output.square().mean().backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                outputs.append((epoch, batch_index, batch['index'], batch['input'],
                                batch['input_ids'].clone(), batch['encoder_attention_mask'].clone(),
                                batch['label_drop_mask'].clone(), output.detach().clone()))
        return {'outputs': outputs, 'params': deepcopy(model.state_dict()),
                'optimizer': deepcopy(opt.state_dict()), 'global_rng': rng(),
                'dropout_generator': generator.get_state(),
                'loader_generator': loader.generator.get_state()}
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


@pytest.mark.parametrize('workers,consumed', [(0, 0), (0, 7), (0, 19), (2, 1), (2, 9), (8, 14), (8, 16)])
def test_same_batches_worker_rng_model_updates_and_next_epoch(workers, consumed):
    control = trajectory(workers, consumed, False)
    sought = trajectory(workers, consumed, True)
    assert equal_tree(control, sought)


@pytest.mark.parametrize('rank', range(8))
def test_sampler_prefix_and_epoch_reset(rank):
    rows = PureRows()
    sampler = FullEpochSampler(rows, 4, rank, 8, seed=42)
    sampler.set_epoch(1)
    original = list(sampler)
    for offset in (0, 1, 7, 8, 14, 16, 19, 20):
        sampler.set_start_batch(offset)
        assert list(sampler) == original[offset * 4:]
        assert len(sampler) == len(original) - offset * 4
    sampler.set_epoch(1)
    assert list(sampler) == original
    sampler.set_epoch(2)
    assert len(sampler) == len(original) and list(sampler) != original


def test_reject_invalid_seek():
    loader = get_dataloader(PureRows(), batch_size=4, num_workers=8,
                            max_seq_length=8, distributed=False, full_epochs=True, seed=42)
    for invalid in (-1, .5, 161):
        with pytest.raises(ValueError):
            position_full_epoch_resume(loader, invalid)

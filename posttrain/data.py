"""Use the retained token IDs and native collation, with an explicit visit cursor."""
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk

from utils.data_utils import get_dataloader, prepare_batch
from .common import read_json, file_hash


def load_visits(root):
    spec = read_json(Path(root) / 'DATA_PLAN.json')
    path = Path(spec['visits_file'])
    assert file_hash(path) == spec['visits_sha256']
    return np.load(path, mmap_mode='r'), spec


class VisitSampler(torch.utils.data.Sampler):
    def __init__(self, visits, rank, world_size, start_update=0, batch_size=64, stop_update=2000):
        self.visits, self.rank, self.world_size = visits, rank, world_size
        self.start_update, self.stop_update, self.batch_size = start_update, stop_update, batch_size

    def __iter__(self):
        global_batch = self.world_size * self.batch_size
        # Interleaved rank assignment matches the retained FullEpochSampler convention.
        return iter(int(x) for x in self.visits[
            self.start_update * global_batch + self.rank:self.stop_update * global_batch:self.world_size])

    def __len__(self):
        return (self.stop_update - self.start_update) * self.batch_size


def loader(root, cfg, rank, world_size, start_update=0, stop_update=2000, workers=4):
    visits, spec = load_visits(root)
    ds = load_from_disk(spec['dataset_path'])
    ds.set_format(type='numpy', columns=['input_ids'])
    # Reuse native collate_fn rather than inventing padding/EOS/attention behavior.
    template = get_dataloader(ds, 64, distributed=False, num_workers=0,
                              max_seq_length=1024, pad_token_id=0, drop_last=True)
    sampler = VisitSampler(visits, rank, world_size, start_update, 64, stop_update)
    return torch.utils.data.DataLoader(ds, sampler=sampler, batch_size=64,
        collate_fn=template.collate_fn, num_workers=workers, persistent_workers=workers > 0,
        pin_memory=True, generator=torch.Generator().manual_seed(882001 + rank))


def diagnostic_batches(root, cfg, rank, world_size, batch_size=4):
    _, spec = load_visits(root)
    ids = spec['diagnostic_rows'][rank::world_size]
    ds = load_from_disk(spec['dataset_path'])
    ds.set_format(type='numpy', columns=['input_ids'])
    template = get_dataloader(ds, batch_size, distributed=False, num_workers=0,
                              max_seq_length=1024, pad_token_id=0, drop_last=False)
    for offset in range(0, len(ids), batch_size):
        rows = ids[offset:offset + batch_size]
        items = [ds[int(i)] for i in rows]
        batch = prepare_batch(template.collate_fn(items), cfg, torch.Generator().manual_seed(0))
        yield rows, batch

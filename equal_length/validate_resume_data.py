"""Validate the optimized resume suffix against the actual retained OWT recipe."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from t5_adaptation.common import atomic_json, file_hash
from utils.data_utils import (FullEpochSampler, get_dataloader, load_dataset_split,
                             position_full_epoch_resume)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    assert not output.exists()
    torch.set_num_threads(4)
    root = Path(args.root)
    dataset = load_dataset_split('/home/toolkit/ELF/artifacts/shared/owt')
    assert len(dataset) == 9737184
    assert dataset.format['type'] == 'numpy' and not dataset.format['format_kwargs']
    assert dataset.column_names == ['input_ids', 'sequence_length']
    recipe = get_dataloader(dataset, batch_size=64, num_workers=0, max_seq_length=1024,
                            distributed=False, full_epochs=True, seed=42)
    records = {}
    for arm, epoch, consumed in [('T5-11B-B', 0, 17000), ('T5-11B-C', 1, 13982)]:
        started = time.monotonic()
        permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42 + epoch))
        permutation = torch.cat((permutation, permutation[:32]))
        ranks = []
        for rank in range(8):
            sampler = FullEpochSampler(dataset, 64, rank, 8, seed=42)
            sampler.set_epoch(epoch)
            loader = type('LoaderShape', (), {'sampler': sampler, 'batch_size': 64, 'num_workers': 8})()
            start = position_full_epoch_resume(loader, consumed)
            actual = np.asarray(list(sampler), dtype=np.int64)[(consumed - start) * 64:]
            expected = permutation[rank::8][consumed * 64:].numpy()
            assert np.array_equal(actual, expected)
            assert (consumed - start) % 8 == consumed % 8
            ranks.append({'rank': rank, 'sampler_start_batch': start,
                          'remaining_discarded_batches': consumed - start,
                          'remaining_ids': len(actual),
                          'remaining_ids_sha256': hashlib.sha256(actual.tobytes()).hexdigest(),
                          'first_batch_ids_sha256': hashlib.sha256(actual[:64].tobytes()).hexdigest()})
        # Independently collate the canonical next 64 dataset rows and compare
        # every array with the optimized real DataLoader output.
        expected_ids = permutation[0::8][consumed * 64:(consumed + 1) * 64].tolist()
        control = recipe.collate_fn([dataset[i] for i in expected_ids])
        sampler = FullEpochSampler(dataset, 64, 0, 8, seed=42)
        sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_size=64, sampler=sampler, num_workers=0,
                            collate_fn=recipe.collate_fn, generator=torch.Generator().manual_seed(42))
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        position_full_epoch_resume(loader, consumed)
        actual = next(iter(loader))
        after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        assert before[0] == after[0]
        assert before[1][0] == after[1][0] and np.array_equal(before[1][1], after[1][1]) and before[1][2:] == after[1][2:]
        assert torch.equal(before[2], after[2])
        assert actual.keys() == control.keys()
        arrays = {}
        for name in actual:
            assert np.array_equal(actual[name], control[name]) and actual[name].dtype == control[name].dtype
            arrays[name] = {'shape': list(actual[name].shape), 'dtype': str(actual[name].dtype),
                            'sha256': hashlib.sha256(actual[name].tobytes()).hexdigest()}
        records[arm] = {'epoch': epoch, 'consumed_batches': consumed, 'ranks': ranks,
                        'first_real_batch_matches_canonical_collation': arrays,
                        'global_rng_unchanged': True, 'validation_seconds': time.monotonic() - started}
        del actual, control, permutation
    files = ['src/train.py', 'src/utils/data_utils.py', 'src/configs/config.py',
             'tests/test_elf_resume_seek.py', 'equal_length/validate_resume_data.py']
    record = {'status': 'passed', 'torch': torch.__version__, 'dataset_rows': len(dataset),
              'study_root': str(root),
              'data_manifest_sha256': file_hash('/home/toolkit/ELF/artifacts/shared/owt_manifest.json'),
              'dataset_format': dataset.format, 'arms': records,
              'implementation': {p: file_hash(p) for p in files},
              'scope': 'All retained suffix sample IDs on eight ranks at both actual recovery positions; actual first OWT batch arrays and main-process RNG invariance. Separate worker/model-state tests cover worker-cycle alignment and the next epoch.'}
    atomic_json(output, record)
    print(json.dumps({'saved': str(output), 'status': record['status'],
                     'remaining_ids_checked': sum(r['remaining_ids'] for a in records.values() for r in a['ranks'])}))


if __name__ == '__main__':
    main()

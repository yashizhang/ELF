"""Atomic pilot-only recovery with every Muon shard, RNG and visit cursor."""
import os
from pathlib import Path
import uuid

import torch
import torch.distributed as dist

from .common import (rank, world, barrier, atomic_json, file_hash, read_json,
                     rng_state, restore_rng, state_hash)


def atomic_torch(path, value):
    temporary = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def save(pilot, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'checkpoint_{pilot.update:06d}'
    path = directory / (stem + '.pt')
    assert not path.exists(), 'Never overwrite a committed recovery checkpoint'
    shard = directory / f'{stem}_rank{rank()}_{uuid.uuid4().hex}.pt'
    atomic_torch(shard, pilot.optimizer.state_dict())
    local = rng_state() | {'branch': pilot.branch.get_state(), 'auxiliary': pilot.auxiliary.get_state(),
        'optimizer_file': shard.name, 'optimizer_sha256': file_hash(shard)}
    states = [None] * world()
    dist.all_gather_object(states, local)
    if rank() == 0:
        atomic_torch(path, {'params': pilot.elf.state_dict(), 'ema_params1': pilot.ema,
            'step': pilot.update, 'additional_updates': pilot.update, 'epoch': 0,
            'original_pretraining_updates': 95085, 'identity': pilot.identity,
            'schedule': pilot.schedule.state_dict(), 'rank_rngs': states,
            'sampler_cursor': pilot.update * 512, 'nonpadding_positions': pilot.nonpadding_positions,
            'encoder_state_hash': pilot.encoder_hash})
        atomic_json(path.with_suffix('.json'), {'checkpoint': str(path), 'sha256': file_hash(path),
            'identity': pilot.identity, 'update': pilot.update, 'live_hash': state_hash(pilot.elf.state_dict()),
            'ema_hash': state_hash(pilot.ema), 'schedule': pilot.schedule.state_dict(),
            'optimizer_shards': [{'file': s['optimizer_file'], 'sha256': s['optimizer_sha256']} for s in states],
            'sampler_cursor': pilot.update * 512, 'nonpadding_positions': pilot.nonpadding_positions})
    barrier()
    return path


def restore(pilot, path):
    path = Path(path)
    manifest = read_json(path.with_suffix('.json'))
    assert manifest['identity'] == pilot.identity and manifest['sha256'] == file_hash(path)
    payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    assert payload['identity'] == pilot.identity and payload['encoder_state_hash'] == pilot.encoder_hash
    assert len(payload['rank_rngs']) == world()
    assert payload['sampler_cursor'] == payload['step'] * 512
    assert payload['additional_updates'] == payload['step'] <= 2000
    pilot.elf.load_state_dict(payload['params'], strict=True)
    pilot.ema = {k: v.to(pilot.device).clone() for k, v in payload['ema_params1'].items()}
    saved = payload['rank_rngs'][rank()]
    shard = path.parent / saved['optimizer_file']
    assert file_hash(shard) == saved['optimizer_sha256']
    pilot.optimizer.load_state_dict(torch.load(shard, map_location=pilot.device, weights_only=False))
    pilot.schedule.load_state_dict(payload['schedule'])
    pilot.update = payload['step']
    pilot.nonpadding_positions = payload['nonpadding_positions']
    restore_rng(saved)
    pilot.branch.set_state(saved['branch'])
    pilot.auxiliary.set_state(saved['auxiliary'])
    assert state_hash(pilot.elf.state_dict()) == manifest['live_hash']
    assert state_hash(pilot.ema) == manifest['ema_hash']
    barrier()
    return manifest

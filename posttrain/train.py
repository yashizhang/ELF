"""The fixed 2,000-update ordinary-loss control (shared explicit arm switch)."""
import argparse
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from t5_adaptation.common import init_distributed
from utils.data_utils import prepare_batch
from .common import (ACCOUNT, ARMS, ARTIFACTS, atomic_json, append_json, read_json,
                     file_hash, state_hash, rank, world, barrier, code_hashes)
from .runtime import Pilot
from .data import loader
from . import checkpoint, diagnostics
from .gradient_checks import component_gradient_probe


def finite_tree(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_tree(v) for v in value)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    assert os.environ['POSTTRAIN_ACCOUNT'] == ACCOUNT
    device = init_distributed()
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    plan_path = args.root / 'POSTTRAIN_PLAN.json'
    plan = read_json(plan_path)
    assert plan['status'] == 'frozen-before-production'
    smoke = read_json(plan['smoke_gate']['path'])
    assert smoke['status'] == 'passed' and file_hash(plan['smoke_gate']['path']) == plan['smoke_gate']['sha256']
    actual = code_hashes()
    assert all(actual.get(name) == digest for name, digest in plan['production_code_hashes'].items())
    directory = args.root / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    assert not (directory / 'completed.json').exists()
    if args.resume is None:
        assert not (directory / 'initialization.json').exists(), 'Explicit verified recovery is required'
    start = time.time()
    attempt = os.environ['POSTTRAIN_ATTEMPT']
    pilot = Pilot(args.root, plan_path, args.arm, device)
    if args.resume:
        checkpoint.restore(pilot, args.resume)
    elif rank() == 0:
        atomic_json(directory / 'initialization.json', pilot.initial | {'started': start})
    if rank() == 0:
        atomic_json(directory / 'attempts' / f'{attempt}-started.json',
                    {'identity': pilot.identity, 'attempt': attempt, 'started': start,
                     'resumed_from': str(args.resume) if args.resume else None,
                     'starting_update': pilot.update})
    barrier()
    if pilot.update == 0:
        diagnostics.measure(pilot, directory)
    iterator = iter(loader(args.root, pilot.cfg, rank(), world(), pilot.update, 2000))
    while pilot.update < 2000:
        update_start = time.perf_counter()
        batch = next(iterator)
        batch = prepare_batch(batch, pilot.cfg, pilot.branch)
        # Include input preparation, encoding, native loss, backward, optimizer and communication.
        capture = args.arm == 'ELF-PredCE' and pilot.update in [0, 499, 999, 1999]
        record = pilot.step(batch, capture)
        torch.cuda.synchronize()
        record['update_seconds'] = time.perf_counter() - update_start
        record['attempt'] = attempt
        record['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        pilot.objective.last_context = None
        append_json(directory / f'rank{rank()}-updates.jsonl', record)
        if rank() == 0:
            append_json(directory / 'updates.jsonl', record)
            if pilot.update == 1 or pilot.update % 10 == 0:
                print(f"{args.arm} update {pilot.update}/2000 native={record['native_loss']:.6f} "
                      f"predCE={record['pred_ce']:.6f} lr={record['lr']:.9g} "
                      f"seconds={record['update_seconds']:.3f}", flush=True)
                atomic_json(directory / 'status.json', record | {'state': 'training', 'time': time.time()})
        if capture:
            probe = component_gradient_probe(pilot, batch)
            probes = [None] * world()
            dist.all_gather_object(probes, probe)
            if rank() == 0:
                atomic_json(directory / f'component_gradients_{pilot.update:06d}.json',
                            {'identity': pilot.identity, 'update': pilot.update,
                             'separate_bounded_diagnostic': True, 'per_rank': probes})
        if pilot.update % 250 == 0:
            finite = torch.tensor(int(finite_tree(pilot.elf.state_dict()) and finite_tree(pilot.ema)
                                      and finite_tree(pilot.optimizer.state_dict())), device=device)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            assert finite.item(), 'Nonfinite model/EMA/optimizer before recovery commit'
            checkpoint.save(pilot, directory / 'checkpoints')
            pilot.assert_encoder_frozen()
        if pilot.update in [500, 1000, 2000]:
            diagnostics.measure(pilot, directory)
    assert pilot.update == 2000 and pilot.schedule.completed == 2000
    pilot.assert_encoder_frozen()
    if rank() == 0:
        final = directory / 'checkpoints/checkpoint_002000.json'
        atomic_json(directory / 'completed.json', {'identity': pilot.identity, 'updates': 2000,
            'example_visits': 1024000, 'nominal_token_positions': 1048576000,
            'actual_nonpadding_positions': pilot.nonpadding_positions, 'encoder_unchanged': True,
            'encoder_state_hash': pilot.encoder_hash, 'final_checkpoint_manifest': str(final),
            'final_checkpoint_manifest_sha256': file_hash(final),
            'final_live_hash': state_hash(pilot.elf.state_dict()), 'final_ema_hash': state_hash(pilot.ema),
            'schedule': pilot.schedule.state_dict(), 'started': start, 'ended': time.time(),
            'scientific_evaluation_complete': False})
        atomic_json(directory / 'attempts' / f'{attempt}-completed.json',
                    {'identity': pilot.identity, 'attempt': attempt, 'started': start,
                     'ended': time.time(), 'final_update': pilot.update})
    barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

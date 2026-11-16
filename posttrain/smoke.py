"""One disposable eight-H100 validation allocation for both arm code paths."""
import argparse
import copy
import gc
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from t5_adaptation.common import init_distributed
from train_step import train_step
from utils.train_utils import TrainState
from utils.data_utils import prepare_batch
from utils.generation_utils import _dlm_decode_batch
from .common import (ARTIFACTS, ACCOUNT, ARMS, atomic_json, append_json, file_hash, object_hash,
                     state_hash, rank, world, barrier, rng_state, restore_rng, seed_update, isolated_rng)
from .runtime import Pilot
from .gradient_checks import run_gradient_checks, distributed_reduction_checks, joint_ddp_checks
from .test_objective import CaptureOptimizer
from .data import loader
from .gradient_checks import joint_ddp_checks
from . import checkpoint


def tree_hash(value):
    if isinstance(value, torch.Tensor):
        return {'tensor': state_hash({'value': value})}
    if isinstance(value, dict):
        return {str(k): tree_hash(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tree_hash(v) for v in value]
    return value


def fingerprint(pilot):
    context = pilot.objective.last_context
    values = {k: context[k] for k in ['branch', 't', 'sc_scale', 'self_cond_mask']}
    if pilot.update in [1, 2, 11, 20]:
        values['noise'] = context['noise']
    return state_hash({k: v for k, v in values.items() if v is not None})


def replay_state(pilot):
    rngs = rng_state()
    return {'live': state_hash(pilot.elf.state_dict()), 'ema': state_hash(pilot.ema),
        'optimizer': object_hash(tree_hash(pilot.optimizer.state_dict())),
        'rng': state_hash({'cpu': rngs['torch'], 'cuda': rngs['cuda'][rank()],
                           'branch': pilot.branch.get_state(), 'auxiliary': pilot.auxiliary.get_state()}),
        'cursor': pilot.update * 512, 'schedule': pilot.schedule.state_dict()}


def native_parity(pilot, batch):
    reference = DDP(copy.deepcopy(pilot.elf), device_ids=[pilot.device.index],
                    broadcast_buffers=False, gradient_as_bucket_view=True)
    optimizer = CaptureOptimizer(reference.module)
    state = TrainState(model=reference, optimizer=optimizer,
        ema_params1={k: v.detach().clone() for k, v in reference.module.named_parameters()},
        dropout_generator=torch.Generator().manual_seed(302001 + rank()))
    with isolated_rng(302002 + rank()):
        before = rng_state()
        _, expected = train_step(state, pilot.encoder, batch, pilot.cfg)
        after = rng_state()
        pilot.model = DDP(pilot.objective, device_ids=[pilot.device.index],
                          broadcast_buffers=False, gradient_as_bucket_view=True)
        restore_rng(before)
        loss, _ = pilot.model(pilot.encoder, batch, torch.Generator().manual_seed(302001 + rank()),
                              torch.Generator().manual_seed(402001 + rank()))
        assert torch.equal(expected['loss'], loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pilot.elf.parameters(), 1., error_if_nonfinite=True)
        errors = []
        for name, parameter in pilot.elf.named_parameters():
            actual, target = parameter.grad, optimizer.grads[name]
            torch.testing.assert_close(actual, target, atol=1e-6, rtol=1e-5)
            errors.append((actual - target).abs().max().item())
        assert torch.equal(after['torch'], torch.get_rng_state())
        assert torch.equal(after['cuda'][rank()], torch.cuda.get_rng_state())
    result = {'unchanged_train_step_loss': expected['loss'].item(), 'harness_loss': loss.item(),
        'loss_equal': True, 'gradients_allclose': True, 'maximum_absolute_gradient_error': max(errors),
        'atol': 1e-6, 'rtol': 1e-5, 'real_eight_gpu_ddp': True, 'base_rng_equal': True}
    pilot.elf.zero_grad(set_to_none=True)
    del reference, optimizer, state, loss, actual, target
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ARTIFACTS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ['POSTTRAIN_ACCOUNT'] == ACCOUNT
    device = init_distributed()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert world() == 8
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    reduction = distributed_reduction_checks(device)
    traces, results = {}, {}
    first_hash = None
    for arm in ARMS:
        print(f'Rank {rank()}: initialize disposable {arm}', flush=True)
        pilot = Pilot(args.root, args.root / 'POSTTRAIN_PLAN.draft.json', arm, device, wrap_ddp=False)
        assert first_hash is None or first_hash == pilot.initial['initial_live_hash']
        first_hash = pilot.initial['initial_live_hash']
        iterator = iter(loader(args.root, pilot.cfg, rank(), world(), 0, 20, workers=2))
        batch = prepare_batch(next(iterator), pilot.cfg, pilot.branch)
        checks = {}
        if arm == 'ELF-Continue':
            print(f'Rank {rank()}: actual joint ELF DDP with empty auxiliary ranks', flush=True)
            checks['joint_empty_rank_backward'] = joint_ddp_checks(
                pilot.elf, pilot.encoder, batch, pilot.cfg)
            print(f'Rank {rank()}: real auxiliary gradient routes', flush=True)
            checks['gradient_routes'] = run_gradient_checks(pilot.elf, pilot.encoder, batch, pilot.cfg)
            checks['joint_empty_rank_ddp'] = joint_ddp_checks(pilot.elf, pilot.encoder, batch, pilot.cfg)
            print(f'Rank {rank()}: unchanged native DDP loss/gradient parity', flush=True)
            checks['native_parity'] = native_parity(pilot, batch)
        else:
            pilot.model = DDP(pilot.objective, device_ids=[device.index],
                              broadcast_buffers=False, gradient_as_bucket_view=True)
        torch.cuda.reset_peak_memory_stats()
        records, decisions, replay = [], [], None
        while pilot.update < 20:
            update_start = time.perf_counter()
            if pilot.update:
                batch = prepare_batch(next(iterator), pilot.cfg, pilot.branch)
            record = pilot.step(batch, capture=True)
            torch.cuda.synchronize()
            record['full_update_seconds'] = time.perf_counter() - update_start
            decisions.append(fingerprint(pilot))
            record['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
            records.append(record)
            print(f'Rank {rank()}: {arm} {pilot.update}/20 native={record["native_loss"]:.6f} '
                  f'aux={record["pred_ce"]:.6f} seconds={record["full_update_seconds"]:.3f}', flush=True)
            if pilot.update == 10:
                checkpoint_path = checkpoint.save(pilot, args.output / arm)
            if pilot.update == 11:
                expected = replay_state(pilot)
                checkpoint.restore(pilot, checkpoint_path)
                repeated = pilot.step(batch, capture=True)
                actual = replay_state(pilot)
                assert actual == expected, 'Deterministic checkpoint replay mismatch'
                replay = {'exact_model_ema_optimizer_rng_schedule_cursor_replay': True,
                          'resumed_from_update': 10, 'replayed_update': 11, 'fingerprints': actual,
                          'production_bitwise_reproducibility_claimed': False}
            if rank() == 0:
                append_json(args.output / f'{arm}-updates.jsonl', record)
            pilot.objective.last_context = None
        pilot.assert_encoder_frozen()
        assert state_hash(pilot.elf.state_dict()) != first_hash and state_hash(pilot.ema) != first_hash
        traces[arm] = decisions
        gathered = [None] * world()
        dist.all_gather_object(gathered, {'rank': rank(), 'checks': checks, 'records': records,
            'native_random_decisions': decisions, 'replay': replay, 'initial': pilot.initial,
            'final_live_hash': state_hash(pilot.elf.state_dict()), 'final_ema_hash': state_hash(pilot.ema)})
        results[arm] = gathered
        barrier()
        del pilot, iterator, batch
        gc.collect()
        torch.cuda.empty_cache()
    assert traces['ELF-Continue'] == traces['ELF-PredCE'], 'Native stochastic decisions must stay paired'
    if rank() == 0:
        atomic_json(args.output / 'smoke.json', {'status': 'passed', 'account': ACCOUNT,
            'world_size': 8, 'updates_per_arm': 20, 'reduction': reduction,
            'initial_ema_hash': first_hash, 'base_data_and_randomness_paired': True,
            'plan_sha256': file_hash(args.root / 'POSTTRAIN_PLAN.draft.json'),
            'results': results, 'started': started, 'ended': time.time(),
            'smoke_weights_usable_for_production': False,
            'deterministic_backend_replay_only': True})
    barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

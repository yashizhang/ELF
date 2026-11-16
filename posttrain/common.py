from __future__ import annotations

import contextlib
from pathlib import Path
import random

import numpy as np

import torch
import torch.distributed as dist

from configs.config import Config
from t5_adaptation.common import (atomic_json, append_json, file_hash, object_hash,
                                 read_json, state_hash, rng_state, restore_rng)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path('/home/toolkit/ELF/artifacts/posttrain_pilot_20261116')
SHARED = Path('/home/toolkit/ELF/artifacts/shared')
ACCOUNT = 'snow.research.er'
CELLS = {'ODE-4': ('ode', 4, 0.), 'ODE-8': ('ode', 8, 0.), 'ODE-16': ('ode', 16, 0.),
         'SDE-4': ('sde', 4, 1.5), 'SDE-8': ('sde', 8, 1.5), 'SDE-16': ('sde', 16, 1.5),
         'SDE-32': ('sde', 32, 1.5), 'SDE-64': ('sde', 64, 1.)}
SCALES = [.5, 1., 1.5, 2., 3., 4., 5.]
ARMS = {'ELF-Continue': 0., 'ELF-PredCE': .05}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def barrier():
    if dist.is_initialized():
        dist.barrier()


def broadcast(value):
    if dist.is_initialized():
        values = [value]
        dist.broadcast_object_list(values, src=0)
        return values[0]
    return value


def config_from_plan(plan, arm):
    cfg = Config()
    for key, value in plan['native_config'].items():
        setattr(cfg, key, value)
    cfg.lambda_pred_ce = ARMS[arm]
    cfg.ema_decay1 = .99
    cfg.grad_accum_steps = 1
    cfg.use_bf16 = True
    cfg.gradient_checkpointing = True
    cfg.experiment_manifest = True  # Native finite-loss guard; no adaptation is loaded.
    cfg.sampling_configs_path = None
    return cfg


def update_seed(update, local_rank, auxiliary=False):
    # Arm-independent seeds; batch rows and each native random draw remain paired.
    return 42 + 1_000_003 * local_rank + 10_000_019 * update + (10**12 if auxiliary else 0)


def seed_update(update, branch_generator, auxiliary_generator):
    value = update_seed(update, rank())
    seed_all(value)
    branch_generator.manual_seed(value)
    auxiliary_generator.manual_seed(update_seed(update, rank(), True))


@contextlib.contextmanager
def isolated_rng(seed=None):
    saved = rng_state()
    try:
        if seed is not None:
            seed_all(seed)
        yield
    finally:
        restore_rng(saved)


def code_hashes():
    paths = list((ROOT / 'posttrain').glob('*.py'))
    paths += list((ROOT / 'src').rglob('*.py'))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)}

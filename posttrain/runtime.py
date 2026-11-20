"""Shared initialization and update logic; no original pretraining resume."""
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from modules.model import ELF_models
from modules.t5_encoder import get_encoder
from utils.train_utils import get_optimizer, ema_update
from .common import (ARMS, config_from_plan, read_json, file_hash, state_hash,
                     seed_all, seed_update, rank, world, broadcast, code_hashes)
from .objective import JointObjective
from .data import load_visits


def lr_at_update(update):
    assert 1 <= update <= 2000
    if update <= 100:
        return 1e-4 * update / 100
    progress = (update - 100) / 1900
    return 1e-5 + (1e-4 - 1e-5) * .5 * (1 + math.cos(math.pi * progress))


class PilotSchedule:
    def __init__(self, optimizer):
        self.optimizer, self.completed = optimizer, 0

    def before_update(self, update):
        assert update == self.completed + 1
        value = lr_at_update(update)
        for group in self.optimizer.param_groups:
            group['lr'] = value
        return value

    def step(self):
        self.completed += 1

    def state_dict(self):
        return {'completed_updates': self.completed, 'warmup': 100, 'final_update': 2000,
                'peak_lr': 1e-4, 'min_lr': 1e-5,
                'last_applied_lr': lr_at_update(self.completed) if self.completed else None}

    def load_state_dict(self, saved):
        assert saved['warmup'] == 100 and saved['final_update'] == 2000
        assert saved['peak_lr'] == 1e-4 and saved['min_lr'] == 1e-5
        self.completed = saved['completed_updates']
        for group in self.optimizer.param_groups:
            group['lr'] = saved['last_applied_lr'] or 0.


class Pilot:
    def __init__(self, root, plan_path, arm, device, wrap_ddp=True, initial_lr=1e-4):
        self.root, self.arm, self.device = Path(root), arm, device
        self.plan_path = Path(plan_path)
        self.plan = read_json(plan_path)
        assert arm in ARMS
        assert world() == 8 and device.type == 'cuda', 'Every campaign GPU run uses eight H100s'
        assert torch.cuda.device_count() == 8
        assert all('H100' in torch.cuda.get_device_name(i) for i in range(8))
        assert file_hash(self.root / 'INPUTS.json') == self.plan['inputs_sha256']
        assert file_hash(self.root / 'DATA_PLAN.json') == self.plan['data_plan_sha256']
        self.inputs = read_json(self.root / 'INPUTS.json')
        self.visits, _ = load_visits(self.root)
        self.cfg = config_from_plan(self.plan, arm)
        self.identity = {'arm': arm, 'plan_sha256': file_hash(plan_path),
                         'initial_ema_hash': self.inputs['ELF-Base']['ema_state_hash'],
                         'data_plan_sha256': self.plan['data_plan_sha256'], 'world_size': world(),
                         'lambda_pred_ce': ARMS[arm]}
        seed_all(42)
        spec = self.inputs['ELF-Base']
        verified = file_hash(spec['checkpoint']) == spec['checkpoint_sha256'] if rank() == 0 else None
        assert broadcast(verified), 'Released checkpoint hash mismatch'
        payload = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
        assert payload['step'] == 95085 and payload['epoch'] == 5
        self.elf = ELF_models['ELF-B'](text_encoder_dim=512, max_length=1024, vocab_size=32100,
            bottleneck_dim=128, num_time_tokens=4, num_self_cond_cfg_tokens=4, num_model_mode_tokens=4,
            attn_drop=self.cfg.attn_dropout, proj_drop=self.cfg.proj_dropout, gradient_checkpointing=True)
        self.elf.load_state_dict(payload['ema_params1'], strict=True)
        assert state_hash(self.elf.state_dict()) == spec['ema_state_hash']
        self.elf.to(device=device, dtype=torch.float32).train()
        del payload
        _, self.encoder = get_encoder(spec['encoder'], torch.float32)
        self.encoder.to(device).requires_grad_(False).eval()
        self.encoder_hash = state_hash(self.encoder.state_dict())
        self.ema = {k: v.detach().clone() for k, v in self.elf.state_dict().items()}
        assert state_hash(self.ema) == spec['ema_state_hash']
        self.optimizer = get_optimizer(self.elf, self.cfg, lr=initial_lr)
        assert not self.optimizer.state, 'Fresh pilot must start without original optimizer/momentum'
        self.schedule = PilotSchedule(self.optimizer)
        self.branch = torch.Generator(device='cpu')
        self.auxiliary = torch.Generator(device='cpu')
        self.update = 0
        self.nonpadding_positions = 0
        self.objective = JointObjective(self.elf, self.cfg)
        self.model = DistributedDataParallel(self.objective, device_ids=[device.index],
            find_unused_parameters=False, gradient_as_bucket_view=True,
            broadcast_buffers=False) if wrap_ddp else self.objective
        self.initial = {'identity': self.identity, 'initial_live_hash': spec['ema_state_hash'],
            'initial_ema_hash': spec['ema_state_hash'], 'encoder_state_hash': self.encoder_hash,
            'encoder_content_hash': spec['encoder_hash'], 'normalization': [0., .2],
            'optimizer_initial_states': 0, 'additional_updates': 0, 'original_pretraining_updates': 95085,
            'parameters': sum(p.numel() for p in self.elf.parameters()),
            'native_loss_reduction': 'per-rank valid-token mean; DDP rank mean unchanged',
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'code_hashes': code_hashes(),
            'dropout': {'attention': self.cfg.attn_dropout, 'projection': self.cfg.proj_dropout}}

    def step(self, batch, capture=False):
        seed_update(self.update, self.branch, self.auxiliary)
        self.encoder.eval()
        assert not self.encoder.training and all(not p.requires_grad for p in self.encoder.parameters())
        lr = self.schedule.before_update(self.update + 1)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.model(self.encoder, batch, self.branch, self.auxiliary, capture)
        finite = torch.isfinite(loss).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError('Joint loss is nonfinite before optimizer mutation')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.elf.parameters(), 1., error_if_nonfinite=True)
        selected_h = self.objective.last_context.get('selected_h_pred') if capture else None
        selected_gradient = selected_h.grad.norm().item() if selected_h is not None else None
        self.optimizer.step()
        self.schedule.step()
        ema_update(self.ema, self.elf, .99)
        self.optimizer.zero_grad(set_to_none=True)
        self.update += 1
        nonpadding = batch['attention_mask'].sum().to(self.device, dtype=torch.int64)
        dist.all_reduce(nonpadding)
        self.nonpadding_positions += nonpadding.item()
        names = ['native_loss', 'l2_loss', 'ce_loss', 'pred_ce', 'weighted_pred_ce', 'joint_loss']
        values = torch.stack([metrics[n].double() for n in names])
        dist.all_reduce(values)
        values /= world()
        record = dict(zip(names, values.tolist()))
        record.update(update=self.update, lr=lr, unclipped_gradient_norm=grad_norm.item(),
            loss_finite=True, gradients_finite=True, selected_h_auxiliary_gradient_norm=selected_gradient,
            auxiliary_global_tokens=metrics['auxiliary_global_tokens'].item(),
            selected_local_rows=metrics['selected_local_rows'].tolist(),
            nonpadding_positions_this_update=nonpadding.item(),
            cumulative_nonpadding_positions=self.nonpadding_positions,
            example_visits=self.update * 512, nominal_token_positions=self.update * 512 * 1024)
        local_rows = self.visits[(self.update - 1) * 512 + rank():self.update * 512:world()].tolist()
        record['rank'] = rank()
        record['original_data_rows'] = local_rows
        record['auxiliary_trace'] = self.objective.last_trace
        record['selected_original_data_rows'] = [local_rows[i] for i in record['selected_local_rows']]
        return record

    def assert_encoder_frozen(self):
        assert all(not p.requires_grad and p.grad is None for p in self.encoder.parameters())
        assert state_hash(self.encoder.state_dict()) == self.encoder_hash


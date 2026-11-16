"""Focused scientific checks, using small real ELF modules on CPU."""
import copy
from types import SimpleNamespace

import torch

from configs.config import Config
from modules.model import ELF
from train_step import train_step
from utils.train_utils import TrainState
from utils.generation_utils import _dlm_decode_batch
from .common import isolated_rng, rng_state, restore_rng, state_hash
from .objective import JointObjective, decoder_logits, global_token_mean


class FrozenEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(19, 8)
        self.requires_grad_(False).eval()

    def forward(self, input_ids, attention_mask, deterministic=True):
        return self.embedding(input_ids)


class CaptureOptimizer:
    def __init__(self, model):
        self.model = model
        self.grads = None

    def step(self):
        self.grads = {k: p.grad.detach().clone() if p.grad is not None else None
                      for k, p in self.model.named_parameters()}

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)


def fixture(dropout=.1):
    torch.manual_seed(412)
    cfg = Config()
    cfg.use_bf16 = False
    cfg.latent_mean, cfg.latent_std = 0., .2
    cfg.decoder_prob = .2
    cfg.num_self_cond_cfg_tokens = 2
    cfg.lambda_pred_ce = 0.
    model = ELF(text_encoder_dim=8, max_length=8, hidden_size=32, depth=4, num_heads=4,
                bottleneck_dim=4, num_time_tokens=2, num_self_cond_cfg_tokens=2,
                num_model_mode_tokens=2, vocab_size=19, attn_drop=dropout, proj_drop=dropout,
                gradient_checkpointing=True)
    encoder = FrozenEncoder()
    mask = torch.ones(16, 8)
    mask[0, 4:] = 0
    ids = torch.randint(0, 19, (16, 8))
    ids[0, 3] = 1  # Native EOS remains a valid target.
    batch = {'input_ids': ids, 'encoder_attention_mask': mask[:, None, :].expand(-1, 8, -1).clone(),
             'attention_mask': mask, 'cond_seq_mask': torch.zeros_like(mask)}
    return model, encoder, batch, cfg


def test_zero_coefficient_native_loss_and_gradients():
    model, encoder, batch, cfg = fixture()
    optimizer = CaptureOptimizer(model)
    state = TrainState(model=model, optimizer=optimizer, ema_params1=TrainState.init_ema(model),
                       dropout_generator=torch.Generator().manual_seed(224))
    torch.manual_seed(225)
    before = rng_state()
    _, reference = train_step(state, encoder, batch, cfg)
    after = rng_state()
    model.zero_grad(set_to_none=True)
    branch = torch.Generator().manual_seed(224)
    aux = torch.Generator().manual_seed(999)
    aux_before = aux.get_state().clone()
    restore_rng(before)
    joint = JointObjective(model, cfg)
    loss, metrics = joint(encoder, batch, branch, aux)
    assert torch.equal(reference['loss'], loss.detach())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    for name, p in model.named_parameters():
        assert torch.equal(p.grad, optimizer.grads[name]), name
    assert torch.equal(after['torch'], torch.get_rng_state())
    assert torch.equal(aux_before, aux.get_state())


def test_auxiliary_gradient_routes_and_rng_isolation():
    model, encoder, batch, cfg = fixture()
    original = state_hash(encoder.state_dict())
    joint = JointObjective(model, cfg)
    torch.manual_seed(225)
    initial = rng_state()
    native, _ = joint(encoder, batch, torch.Generator().manual_seed(224), torch.Generator().manual_seed(100))
    base_after = rng_state()
    del native
    cfg.lambda_pred_ce = .05
    restore_rng(initial)
    loss, metrics = joint(encoder, batch, torch.Generator().manual_seed(224), torch.Generator().manual_seed(100), True)
    assert torch.equal(base_after['torch'], torch.get_rng_state())
    context = joint.last_context
    assert len(context['selected']) == 4 and (context['branch'][context['selected']] == 0).all()
    aux = context['auxiliary_loss']
    params = [context['selected_h_pred'], model.final_layer.linear.weight,
              model.blocks[0].attn.qkv.weight, model.unembed_kernel]
    grads = torch.autograd.grad(aux, params, retain_graph=True)
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)
    predicted = context['selected_h_pred'].detach().requires_grad_(True)
    rows = context['selected']
    with isolated_rng(999):
        logits = decoder_logits(model, predicted, context['sc_scale'][rows], cfg)
        detached_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch['input_ids'][rows].flatten())
    indirect, explicit = torch.autograd.grad(detached_loss,
        [model.final_layer.linear.weight, model.unembed_kernel], allow_unused=True)
    assert indirect is None and explicit.norm() > 0
    assert all(p.grad is None for p in encoder.parameters()) and state_hash(encoder.state_dict()) == original


def test_logits_helper_and_native_final_decoder():
    model, _, _, cfg = fixture()
    model.eval()
    z = torch.randn(3, 8, 8)
    with torch.no_grad():
        actual = decoder_logits(model, z, torch.full((3,), 1.5), cfg, deterministic=True).argmax(-1)
        reference = _dlm_decode_batch(z, model, 1., cfg, 1.5)
    assert torch.equal(actual, reference)


def test_global_mean_single_rank_empty_and_uneven_masks():
    value = torch.tensor(12., requires_grad=True)
    loss, logged, count = global_token_mean(value, torch.tensor(3.))
    assert loss.item() == logged.item() == 4. and count.item() == 3
    loss.backward()
    torch.testing.assert_close(value.grad, torch.tensor(1 / 3))
    zero = torch.tensor(0., requires_grad=True)
    empty, _, count = global_token_mean(zero, torch.tensor(0.))
    assert count == 0 and torch.isfinite(empty)
    empty.backward()

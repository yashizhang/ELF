"""Offline mathematical tests; real eight-H100 evidence is a separate gate."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import Config
from modules.model import ELF
from posttrain.objective import JointObjective
from posttrain.predce import (decoding_logits, masked_token_nll,
                             select_denoiser_rows)
from train_step import train_step
from utils.generation_utils import _dlm_decode_batch
from utils.train_utils import TrainState


class FrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(31, 8)
        self.requires_grad_(False)
        self.eval()

    def forward(self, input_ids, attention_mask, deterministic=True):
        return self.embedding(input_ids)


@pytest.fixture
def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(812)
    config = Config()
    for name, value in dict(
        use_bf16=False, latent_mean=0.0, latent_std=0.2, max_length=6,
        decoder_prob=0.2, denoiser_p_mean=-1.5, denoiser_p_std=0.8,
        denoiser_noise_scale=2.0, decoder_noise_scale=5.0,
        self_cond_prob=0.5, num_self_cond_cfg_tokens=4, ema_decay1=0.99,
        grad_accum_steps=1, experiment_manifest=None,
    ).items():
        setattr(config, name, value)
    elf = ELF(text_encoder_dim=8, max_length=6, hidden_size=32, depth=4,
              num_heads=4, bottleneck_dim=4, num_model_mode_tokens=4,
              vocab_size=31, attn_drop=0.1, proj_drop=0.1)
    # A learned output projection is needed to test the indirect route.
    with torch.no_grad():
        elf.final_layer.linear.weight.normal_(std=0.03)
    encoder = FrozenEncoder()
    ids = torch.randint(2, 31, (8, 6))
    ids[:, -2:] = torch.tensor([1, 0])  # EOS is valid, PAD is not.
    mask = (ids != 0).float()
    batch = {"input_ids": ids, "attention_mask": mask,
             "cond_seq_mask": torch.zeros_like(mask),
             "encoder_attention_mask": mask[:, None, :].expand(-1, 6, -1).clone()}
    return elf, encoder, config, batch


def ELFPosttrainingObjective(elf, config, lambda_pred_ce=0.0):
    config = copy.copy(config)
    config.lambda_pred_ce = lambda_pred_ce
    return JointObjective(elf, config)


def generators():
    return torch.Generator().manual_seed(42), torch.Generator().manual_seed(1729)


class RetainGradOptimizer:
    """Let the actual native train_step run without changing weights or gradients."""
    def step(self):
        pass

    def zero_grad(self, **kwargs):
        pass


def test_disabled_loss_and_gradients_match_actual_native_step(fixture):
    elf, encoder, config, batch = fixture
    native, wrapped = copy.deepcopy(elf), copy.deepcopy(elf)
    branch, aux = generators()
    state = TrainState(model=native, optimizer=RetainGradOptimizer(),
                       dropout_generator=branch)
    torch.manual_seed(983)
    _, native_metrics = train_step(state, encoder, batch, config)
    native_rng, branch_state = torch.random.get_rng_state(), branch.get_state()
    branch2, _ = generators()
    objective = ELFPosttrainingObjective(wrapped, config, lambda_pred_ce=0)
    torch.manual_seed(983)
    loss, metrics = objective(encoder, batch, branch2, aux)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
    assert torch.equal(loss.detach(), native_metrics["loss"])
    for key in ("ce_loss", "l2_loss"):
        assert torch.equal(metrics[key], native_metrics[key])
    for (name, p), (other_name, q) in zip(native.named_parameters(), wrapped.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0, msg=name)
    assert torch.equal(torch.random.get_rng_state(), native_rng)
    assert torch.equal(branch2.get_state(), branch_state)


@pytest.mark.parametrize("self_cond", [0.0, 0.5])
@pytest.mark.parametrize("scale", [0.5, 3.0, 5.0])
def test_logits_argmax_matches_retained_inference_helper(fixture, self_cond, scale):
    elf, _, config, _ = fixture
    config.self_cond_prob = self_cond
    elf.eval()
    h = torch.randn(3, 6, 8, requires_grad=True)
    logits = decoding_logits(h, elf, config, scale, deterministic=True)
    expected = _dlm_decode_batch(h, elf, 1.0, config, scale)
    assert torch.equal(logits.argmax(-1), expected)
    assert logits.requires_grad


def test_gradients_reach_both_modes_and_stop_at_encoder(fixture):
    elf, encoder, config, batch = fixture
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    objective = ELFPosttrainingObjective(elf, config, lambda_pred_ce=0.05)
    branch, aux = generators()
    _, _ = objective(encoder, batch, branch, aux, capture=True)
    capture = objective.last_context
    h = capture["selected_h_pred"]
    params = [h, elf.final_layer.linear.weight, elf.blocks[0].attn.qkv.weight,
              elf.unembed_kernel]
    grads = torch.autograd.grad(capture["auxiliary_loss"], params, retain_graph=True)
    for g in grads:
        assert torch.isfinite(g).all() and g.norm() > 0
    rows = capture["selected"]
    detached_logits = decoding_logits(h.detach(), elf, config,
        capture["sc_scale"][rows], deterministic=True)
    detached_sum, detached_count = masked_token_nll(detached_logits,
        capture["targets"][rows], capture["valid_mask"][rows])
    direct = detached_sum / detached_count
    direct_grads = torch.autograd.grad(direct, params, allow_unused=True)
    assert direct_grads[0] is None and direct_grads[1] is None
    for g in direct_grads[2:]:
        assert torch.isfinite(g).all() and g.norm() > 0
    assert all(p.grad is None for p in encoder.parameters())
    assert all(torch.equal(before[k], v) for k, v in encoder.state_dict().items())
    assert (capture["branch"][rows] == 0).all()


def test_treatment_preserves_native_rng_and_decisions(fixture):
    elf, encoder, config, batch = fixture
    initial_rng = torch.random.get_rng_state()
    records = []
    for weight in (0.0, 0.05):
        torch.random.set_rng_state(initial_rng)
        objective = ELFPosttrainingObjective(copy.deepcopy(elf), config, weight)
        branch, aux = generators()
        _, metrics = objective(encoder, batch, branch, aux, capture=True)
        records.append((metrics, objective.last_context, torch.random.get_rng_state(),
                        branch.get_state()))
    for key in ("native_loss", "ce_loss", "l2_loss"):
        assert torch.equal(records[0][0][key], records[1][0][key])
    for key in ("h_pred", "branch", "t", "sc_scale"):
        assert torch.equal(records[0][1][key], records[1][1][key])
    assert torch.equal(records[0][2], records[1][2])
    assert torch.equal(records[0][3], records[1][3])


def test_target_mask_includes_eos_and_excludes_only_native_invalid_positions():
    logits = torch.tensor([[[1000., -1000., 0.], [0., 1000., -1000.],
                            [1000., -1000., 0.]]], requires_grad=True)
    ids = torch.tensor([[2, 1, 2]])
    nll, count = masked_token_nll(logits, ids, torch.tensor([[1., 1., 0.]]))
    expected = F.cross_entropy(logits[0, :2], ids[0, :2], reduction="sum")
    torch.testing.assert_close(nll, expected)
    assert count == 2 and torch.isfinite(nll)
    nll.backward()
    assert logits.grad[0, 2].abs().sum() == 0


def test_selection_never_resamples_decoder_rows():
    flags = torch.tensor([1., 0., 1., 0., 1., 0., 0., 0.])
    rows = select_denoiser_rows(flags, torch.Generator().manual_seed(27))
    assert rows.numel() == 4 and rows.unique().numel() == 4
    assert (flags[rows] == 0).all()
    assert select_denoiser_rows(torch.ones(8), torch.Generator()).numel() == 0
    assert select_denoiser_rows(flags[:2], torch.Generator()).tolist() == [1]


def test_globally_empty_auxiliary_is_graph_compatible(fixture):
    elf, encoder, config, batch = fixture
    config.decoder_prob = 1.0  # Offline empty-subset fixture only.
    objective = ELFPosttrainingObjective(elf, config, 0.05)
    branch, aux = generators()
    loss, metrics = objective(encoder, batch, branch, aux)
    loss.backward()
    assert metrics["pred_ce"] == metrics["auxiliary_global_tokens"] == 0
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in elf.parameters())


def test_checkpointing_preserves_auxiliary_dropout_gradients(fixture):
    elf, encoder, config, batch = fixture
    initial_rng = torch.random.get_rng_state()
    results = []
    for checkpointed in (False, True):
        model = copy.deepcopy(elf)
        model.gradient_checkpointing = checkpointed
        objective = ELFPosttrainingObjective(model, config, 0.05)
        torch.random.set_rng_state(initial_rng)
        branch, aux = generators()
        loss, _ = objective(encoder, batch, branch, aux)
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in model.parameters()],
                        torch.random.get_rng_state()))
    assert torch.equal(results[0][0], results[1][0])
    for left, right in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.equal(results[0][2], results[1][2])


def test_eligible_rows_with_no_valid_tokens_skip_only_auxiliary(fixture):
    elf, encoder, config, batch = fixture
    batch['attention_mask'].zero_()
    objective = ELFPosttrainingObjective(elf, config, 0.05)
    branch, aux = generators()
    loss, metrics = objective(encoder, batch, branch, aux)
    assert len(metrics['selected_local_rows']) > 0
    assert metrics['auxiliary_global_tokens'] == 0 and metrics['pred_ce'] == 0
    assert objective.last_trace['auxiliary_globally_skipped'] is True
    loss.backward()
    assert loss == 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() == 0
               for p in elf.parameters())

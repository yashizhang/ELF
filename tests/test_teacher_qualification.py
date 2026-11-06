"""Independent checks of shifting, causal isolation and input-gradient semantics."""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration

from teacher_qualification.fixtures import corruptions
from teacher_qualification.scorer import PrefixFreeScorer, load_teacher, straight_through


def tiny():
    torch.manual_seed(187)
    return T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=24, d_kv=8,
        d_ff=40, num_layers=1, num_decoder_layers=2, num_heads=3, dropout_rate=0.4,
        feed_forward_proj="gated-gelu", tie_word_embeddings=False,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))


def test_score_matches_independent_shifted_teacher_forward_and_excludes_termination():
    model = tiny()
    scorer = PrefixFreeScorer(model, 22)
    ids = torch.tensor([[3, 4, 5, 7]])
    direct = model(input_ids=torch.tensor([[1]]), attention_mask=torch.ones(1, 1),
        decoder_input_ids=torch.tensor([[0, 3, 4, 5]]), decoder_attention_mask=torch.ones(1, 4))
    expected = F.cross_entropy(direct.logits[0], ids[0], reduction="none")
    actual = scorer.score_ids([[3, 4, 5, 7, 1, 0, 0], [8]])
    torch.testing.assert_close(actual.nll[0], expected.mean(), atol=1e-6, rtol=0)
    assert actual.decoder_inputs[0, 0] == 0 and actual.mask[0, 0]
    assert actual.mask.sum(-1).tolist() == [4, 1]
    single = scorer.score_ids([[8]])
    torch.testing.assert_close(single.nll[0], actual.nll[1], atol=1e-4, rtol=0)
    # Full teacher vocabulary must remain in the log-softmax denominator.
    restricted = F.cross_entropy(direct.logits[0, :, :22], ids[0])
    assert not torch.isclose(restricted, actual.nll[0])


@pytest.mark.parametrize("ids", [[], [1], [0], [1, 0], [3], [3, 3], [3, 1, 0], [3, 1, 4], [3, 0, 4], [22], [31], [-1]])
def test_invalid_content_and_padded_model_rows_rejected(ids):
    with pytest.raises(ValueError):
        PrefixFreeScorer(tiny(), 22).score_ids([ids])


def test_distribution_path_rejects_empty_visible_content_but_keeps_boundary_tokens():
    scorer = PrefixFreeScorer(tiny(), 22)
    mask = torch.tensor([[True, True, False]])
    for ids in ([3, 3, 9], [0, 0, 9], [1, 1, 9]):
        with pytest.raises(ValueError, match="content is invalid"):
            scorer.score_distributions(F.one_hot(torch.tensor([ids]), 22).float(), mask)
    ids = torch.tensor([[3, 9, 0]])
    result = scorer.score_distributions(F.one_hot(ids, 22).float(), mask)
    hard = scorer.score_ids([[3, 9]], pad_to=3)
    torch.testing.assert_close(result.nll, hard.nll, atol=1e-6, rtol=0)


def test_constant_encoder_context_and_causality_repeat_layout_rng():
    model = tiny()
    calls = []
    hook = model.encoder.register_forward_pre_hook(lambda m, a, kw: calls.append(kw["input_ids"].clone()), with_kwargs=True)
    scorer = PrefixFreeScorer(model, 22)
    a = scorer.score_ids([[3, 4, 5, 6]])
    torch.manual_seed(400)
    b = scorer.score_ids([[3, 4, 9, 6]])
    torch.testing.assert_close(a.logits[:, :3], b.logits[:, :3], rtol=0, atol=0)
    assert not torch.equal(a.logits[:, 3], b.logits[:, 3])
    reordered = scorer.score_ids([[7], [3, 4, 5, 6]], pad_to=8)
    torch.testing.assert_close(a.nll[0], reordered.nll[1], rtol=0, atol=1e-6)
    assert len(calls) == 1 and calls[0].tolist() == [[1]]
    hook.remove()
    assert not model.training and all(not p.requires_grad for p in model.parameters())


def test_hard_embeddings_forward_and_st_target_path_teacher_frozen():
    model = tiny()
    before = {n: p.clone() for n, p in model.state_dict().items()}
    scorer = PrefixFreeScorer(model, 22)
    logits = torch.randn(1, 4, 22, requires_grad=True)
    gumbels = -(-torch.rand_like(logits).log()).log()
    allowed = torch.arange(22) >= 2
    y, ids = straight_through(logits, gumbels, allowed)
    assert torch.equal(y.detach(), F.one_hot(ids, 22).float())
    result = scorer.score_distributions(y, torch.ones(1, 4, dtype=torch.bool), retain_input_grad=True)
    hard = scorer.score_ids(ids.tolist())
    torch.testing.assert_close(result.nll, hard.nll, rtol=0, atol=1e-6)
    result.nll.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.norm() > 0
    assert logits.grad[0, -1].norm() > 0  # Last target cannot affect any shifted decoder prefix.
    assert result.decoder_inputs.grad.norm() > 0
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[n], p) for n, p in model.state_dict().items())


def test_fully_soft_gradient_agrees_with_finite_difference():
    scorer = PrefixFreeScorer(tiny(), 22)
    torch.manual_seed(83)
    logits = torch.randn(1, 3, 22, requires_grad=True)
    mask = torch.ones(1, 3, dtype=torch.bool)
    loss = scorer.score_distributions(logits.softmax(-1), mask).nll.sum()
    grad = torch.autograd.grad(loss, logits)[0]
    direction = torch.randn_like(logits)
    direction /= direction.norm()
    epsilon = 0.01
    with torch.no_grad():
        plus = scorer.score_distributions((logits + epsilon * direction).softmax(-1), mask).nll.sum()
        minus = scorer.score_distributions((logits - epsilon * direction).softmax(-1), mask).nll.sum()
    torch.testing.assert_close((grad * direction).sum(), (plus - minus) / (2 * epsilon), atol=1e-4, rtol=0.02)


def test_mapped_checkpoint_loader_uses_original_weights_and_teacher_config(tmp_path):
    model = tiny()
    model.save_pretrained(tmp_path, safe_serialization=False)
    loaded = load_teacher(tmp_path, "cpu", torch.float32)
    assert loaded.config.tie_word_embeddings is False and loaded.config.d_model == 24
    for n, p in model.state_dict().items():
        assert torch.equal(p, loaded.state_dict()[n])


def test_corruptions_keep_length_special_ids_and_permutation_counts():
    ids = [0, 1, *range(3, 20), 31]
    variants = corruptions(ids, np.arange(3, 22), np.random.default_rng(9))
    for variant in variants.values():
        assert len(variant) == len(ids) and variant[0:2] == [0, 1] and variant[-1] == 31
    assert sorted(variants["permutation"]) == sorted(ids)

"""Independent estimator, masking, own-prefix and resume-stream checks."""
import itertools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration

from equal_length.objective import (EqualLengthScorer, FluencyObjective, assert_pair, decode,
    gaussian_surrogate, generator, isolated_dropout, source_content, stream_seed, Trajectory)
from teacher_qualification.scorer import PrefixFreeScorer


class Tokens:
    all_special_ids = [0, 1, 2, 20, 21]
    def __len__(self):
        return 22


def model(tied=True):
    torch.manual_seed(401)
    return T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=24, d_kv=8, d_ff=40,
        num_layers=1, num_decoder_layers=1, num_heads=3, dropout_rate=.1,
        tie_word_embeddings=tied, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))


def allowed():
    result = torch.ones(22, dtype=torch.bool)
    result[Tokens.all_special_ids] = False
    return result


@pytest.mark.parametrize("candidate", [[4], [4, 5, 1], [4, 0], [4, 1], [3, 3], [4, 22], [4, 20], []])
def test_pair_boundary_rejects_length_repairs_empty_and_forbidden_ids(candidate):
    with pytest.raises(ValueError):
        assert_pair([4, 5], candidate, allowed(), 22)


def test_source_boundaries_are_not_counted_as_content():
    ids = torch.tensor([4, 1, 5, 2, 1, 0])
    assert source_content(ids, torch.tensor([1, 1, 1, 1, 1, 0])) == [4, 5, 2]
    assert ids.tolist() == [4, 1, 5, 2, 1, 0]


def test_mild_fixture_keeps_source_unk_in_anchor_and_replaces_it_in_candidate():
    from equal_length.smoke import mild_candidate
    source = [4, 5, 2, 6, 7, 8, 9, 10]
    candidate, positions, forced = mild_candidate(source, allowed(), .01, torch.Generator().manual_seed(17))
    assert source[2] == 2 and forced.tolist() == [2] and 2 in positions.tolist()
    assert len(candidate) == len(source) and allowed()[candidate].all()
    assert_pair(source, candidate.tolist(), allowed(), 22)


def test_exact_categorical_sequence_expectation_matches_score_function_sign_and_sum():
    logits = torch.tensor([[.1, -.3], [.4, .2]], dtype=torch.float64, requires_grad=True)
    logq = logits.log_softmax(-1)
    exact, surrogate = 0., 0.
    for a, b in itertools.product(range(2), repeat=2):
        sequence_logp = logq[0, a] + logq[1, b]
        probability = sequence_logp.exp()
        cost = torch.tensor(float(a != b) + .5 * a, dtype=torch.float64)
        exact = exact + probability * cost
        surrogate = surrogate + probability.detach() * cost * sequence_logp
    wanted = torch.autograd.grad(exact, logits, retain_graph=True)[0]
    actual = torch.autograd.grad(surrogate, logits)[0]
    torch.testing.assert_close(actual, wanted, atol=1e-12, rtol=0)
    # Descent moves probability away from a positive-cost sampled action.
    x = torch.tensor([0., 0.], requires_grad=True)
    grad = torch.autograd.grad(2 * x.log_softmax(-1)[0], x)[0]
    assert (-.01 * grad).softmax(-1)[0] < .5


def test_antithetic_quadratic_matches_analytic_smoothed_gradient_without_dimension_divisor():
    h = torch.tensor([[[.3, -.7, .2], [.1, .5, .9]]], requires_grad=True)
    mask = torch.tensor([[1, 0]])
    # Equal-weight +/- sqrt(d) coordinate noise integrates quadratic moments exactly.
    gradients = []
    for axis in range(3):
        eps = torch.zeros_like(h)
        eps[0, 0, axis] = 3**.5
        plus = ((.95 * h + .10 * eps) * mask[..., None]).square().sum()
        minus = ((.95 * h - .10 * eps) * mask[..., None]).square().sum()
        loss, _ = gaussian_surrogate(h, eps, plus, minus, mask)
        gradients.append(torch.autograd.grad(loss, h)[0])
    torch.testing.assert_close(torch.stack(gradients).mean(0), 2 * .95**2 * h * mask[..., None], atol=2e-6, rtol=0)
    zero, _ = gaussian_surrogate(h, torch.ones_like(h), torch.tensor(2.), torch.tensor(2.), mask)
    assert torch.count_nonzero(torch.autograd.grad(zero, h)[0]) == 0


def test_c_nonzero_cost_difference_reaches_encoder_without_explicit_decoder_gradient():
    student = model().train()
    objective = FluencyObjective(student, Tokens(), "T5-11B-C", .3, 1.2)
    class FixedCosts:
        calls = tokens = 0
        def pair(self, source, candidate, targets):
            self.calls += 1
            self.tokens += len(source) + len(candidate)
            cost = torch.tensor(2. if self.calls == 1 else .25)
            return cost, torch.tensor(1.), 1. + cost
    source = torch.tensor([[4, 5, 6, 7]])
    out = objective.auxiliary(source, torch.ones_like(source), 8, FixedCosts())
    out["auxiliary"].backward()
    assert out["injected_gradient_norm"] > 0
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for n, p in student.named_parameters() if n.startswith("encoder."))
    assert student.shared.weight.grad is not None and torch.count_nonzero(student.shared.weight.grad)
    assert all(p.grad is None for n, p in student.named_parameters() if n.startswith("decoder."))


def test_dropout_and_counter_streams_replay_without_touching_native_rng():
    state = torch.get_rng_state().clone()
    with isolated_dropout(torch.device("cpu"), stream_seed(8, "decoder_dropout", worker=0)):
        a = F.dropout(torch.ones(100), .1, training=True)
    assert torch.equal(state, torch.get_rng_state())
    with isolated_dropout(torch.device("cpu"), stream_seed(8, "decoder_dropout", worker=0)):
        b = F.dropout(torch.ones(100), .1, training=True)
    assert torch.equal(a, b) and (a == 0).any()
    assert stream_seed(8, "parent", 0) != stream_seed(8, "gaussian", 0) != stream_seed(8, "gaussian", 1)


def test_a_b_own_prefixes_hard_forward_and_student_routes_match():
    student = model().train()
    source = torch.tensor([[4, 5, 6, 7]])
    mask = torch.ones_like(source)
    hidden = student.encoder(input_ids=source, attention_mask=mask).last_hidden_state
    seen = []
    hook = student.register_forward_pre_hook(lambda m, a, kw: seen.append({k: v.detach().clone() for k, v in kw.items()
        if k in ("decoder_input_ids", "decoder_inputs_embeds")}), with_kwargs=True)
    trajectories = []
    for mode in "AB":
        with isolated_dropout(torch.device("cpu"), 17):
            trajectories.append(decode(student, hidden, mask, 6, allowed(), mode, generator("cpu", 8, "categorical_gumbel")))
    hook.remove()
    a, b = trajectories
    assert len(a.ids) == 6 and torch.equal(a.ids, b.ids) and allowed()[b.ids].all()
    assert torch.equal(b.targets.detach(), F.one_hot(b.ids, 22).float()[None])
    assert seen[0]["decoder_input_ids"].item() == 0
    for j in range(1, 6):
        assert seen[j]["decoder_input_ids"].item() == a.ids[j - 1]
        torch.testing.assert_close(seen[6 + j]["decoder_inputs_embeds"].flatten(), student.shared.weight[b.ids[j - 1]])
    teacher = PrefixFreeScorer(model(tied=False), 22)
    scorer = EqualLengthScorer(teacher, "test-pinned", allowed())
    _, anchor, hard = scorer.pair([4, 5, 6, 7, 8, 9], b.ids.tolist())
    _, anchor2, soft = scorer.pair([4, 5, 6, 7, 8, 9], b.ids.tolist(), b.targets)
    assert scorer.cache_hits == 1 and not anchor.requires_grad and torch.equal(anchor, anchor2)
    torch.testing.assert_close(hard, soft, atol=1e-6, rtol=0)
    ga = torch.autograd.grad(a.log_prob_sum, [student.encoder.block[0].layer[0].SelfAttention.q.weight,
        student.decoder.block[0].layer[0].SelfAttention.q.weight], retain_graph=True)
    gb = torch.autograd.grad(soft, [student.encoder.block[0].layer[0].SelfAttention.q.weight,
        student.decoder.block[0].layer[0].SelfAttention.q.weight])
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in (*ga, *gb))
    assert all(p.grad is None and not p.requires_grad for p in teacher.model.parameters())


def test_forbidden_high_logits_cannot_terminate_or_shorten_any_policy():
    class Forced(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Embedding(32, 4)
            self.config = SimpleNamespace(decoder_start_token_id=0)
        def forward(self, **kwargs):
            logits = torch.full((1, 1, 32), -100.)
            logits[..., [0, 1, 2, 20, 21, 22, 31]] = 1e6
            logits[..., 7] = 10.
            return SimpleNamespace(logits=logits, past_key_values=None)
    for mode in "ABC":
        t = decode(Forced(), torch.zeros(1, 3, 4), torch.ones(1, 3), 8, allowed(), mode, generator("cpu", 8, "categorical_gumbel"))
        assert t.ids.tolist() == [7] * 8


def test_base_loss_is_unchanged_native_t5_without_noisy_reconstruction():
    student = model().eval()
    obj = FluencyObjective(student, Tokens(), "T5-11B-C", 0., 1.).eval()
    batch = {"corrupt": torch.tensor([[4, 5, 20, 1]]), "corrupt_mask": torch.ones(1, 4),
             "labels": torch.tensor([[20, 7, 8, 1]])}
    expected = student(input_ids=batch["corrupt"], attention_mask=batch["corrupt_mask"], labels=batch["labels"]).loss
    actual = obj(batch, 1, None)
    torch.testing.assert_close(actual["loss"], expected)
    assert set(actual) == {"loss", "native", "native_ce"}


def test_complete_clean_encoder_and_raw_decoder_noise_coordinates(monkeypatch):
    import equal_length.objective as implementation
    student = model().eval()
    obj = FluencyObjective(student, Tokens(), "T5-11B-A", .7, 2.).eval()
    source = torch.tensor([[4, 1, 5, 0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    raw = student.encoder(input_ids=source, attention_mask=mask).last_hidden_state
    eps = torch.randn(raw.shape, generator=generator("cpu", 8, "gaussian"))
    seen = []
    def observe(model, hidden, attention, length, allowed, mode, rng):
        seen.append((hidden, attention, length))
        return Trajectory(torch.tensor([7, 7]), hidden.sum(), None)
    class Scorer:
        calls = tokens = 0
        def pair(self, original, candidate, targets):
            assert original == [4, 5] and candidate == [7, 7]
            return torch.tensor(1.), torch.tensor(2.), torch.tensor(3.)
    monkeypatch.setattr(implementation, "decode", observe)
    obj.auxiliary(source, mask, 8, Scorer())
    actual, actual_mask, length = seen[0]
    expected = .95 * raw + .05 * .7 + .2 * eps
    expected = torch.where(mask[..., None].bool(), expected, raw)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    assert length == 2 and torch.equal(actual_mask, mask)

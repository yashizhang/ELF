"""Behavioral checks for source fidelity, teacher scoring, and gradient routes."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from pa_fluency.objective import (ARMS, FluencyObjective, fluency_cost, insert_content,
                                  ordinary_ids, perturb, sample_spans, score_function)
from pa_fluency.scorer import FrozenScorer
from t5_adaptation.common import ROOT, restore_rng, rng_state, state_hash
from t5_adaptation.corruption import SpanCollator


class Tokenizer:
    eos_token_id, pad_token_id, bos_token_id = 1, 0, 1
    all_special_ids = [0, 1, 2, *range(100, 200)]

    def __len__(self):
        return 200

    def convert_tokens_to_ids(self, token):
        return 199 - int(token.removeprefix("<extra_id_").removesuffix(">"))

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def model():
    return T5ForConditionalGeneration(T5Config(vocab_size=208, d_model=16, d_kv=4, d_ff=32,
        num_layers=1, num_decoder_layers=1, num_heads=4, dropout_rate=0.1,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))


def examples():
    return [{"id": 12, "input_ids": np.tile([3, 4, 5, 6, 7, 8, 1], 10)},
            {"id": 13, "input_ids": [*range(3, 91), 0, 2, 150, *range(3, 30)]}]


def batch():
    return SpanCollator(Tokenizer(), samples_per_rank=0, retain_span_map=True)(examples())


def test_metadata_does_not_change_collation_and_gold_insertion_is_exact():
    old = SpanCollator(Tokenizer(), samples_per_rank=0)(examples())
    new = batch()
    for key in old:
        assert torch.equal(new[key], old[key]), key
    for row, example in enumerate(examples()):
        source = new["source"][row, :new["source_lengths"][row]]
        mapping = new["target_to_source"][row]
        assert torch.equal(source, torch.tensor(example["input_ids"]))
        assert torch.equal(insert_content(source, new["labels"][row], mapping), source)
        filled = insert_content(source, torch.full_like(new["labels"][row], 99), mapping)
        visible = torch.ones_like(source, dtype=torch.bool)
        visible[mapping[mapping >= 0]] = False
        assert torch.equal(filled[visible], source[visible])
        assert all(x.item() not in Tokenizer.all_special_ids for x in source[~visible])


def test_zero_auxiliary_matches_original_native_forward_including_dropout():
    torch.manual_seed(6)
    student = model().train()
    objective = FluencyObjective(student, Tokenizer(), "PA-R", -0.2, 0.4, alpha=0)
    b = batch()
    saved = rng_state()
    expected = student(input_ids=b["corrupt"], attention_mask=b["corrupt_mask"], labels=b["labels"], use_cache=False)
    expected_loss = F.cross_entropy(expected.logits.float().flatten(0, 1), b["labels"].flatten())
    restore_rng(saved)
    actual = objective(b)
    torch.testing.assert_close(actual["loss"], expected_loss, rtol=0, atol=0)
    assert all(m.training and m.p == 0.1 for m in student.modules() if isinstance(m, torch.nn.Dropout))


def test_perturbation_identity_scale_sentinels_and_padding():
    h = torch.randn(64, 64, 32)
    mask = torch.ones(64, 64, dtype=torch.long)
    mask[:, -5:] = 0
    assert torch.equal(perturb(h, mask, 0.23, 0), h)
    changed = perturb(h, mask, 0.23, 0.1)
    assert torch.equal(changed[~mask.bool()], h[~mask.bool()])
    assert ((changed - h)[mask.bool()].std().item()) == pytest.approx(0.023, rel=0.01)
    # Sentinels are valid encoder positions and have no noise exemption.
    b = batch()
    hidden = torch.zeros(*b["corrupt"].shape, 8)
    delta = perturb(hidden, b["corrupt_mask"], 0.23, 0.1)
    assert delta[b["corrupt"] >= 100].abs().sum() > 0


def test_same_initial_parameters_and_calibration_all_arms():
    original = model()
    objs = [FluencyObjective(copy.deepcopy(original), Tokenizer(), arm, -0.03, 0.2) for arm in ARMS]
    assert len({state_hash(o.model.state_dict()) for o in objs}) == 1
    assert all(o.mu0.item() == objs[0].mu0.item() and o.s0.item() == objs[0].s0.item() for o in objs)
    assert all(o.baseline.item() == 0 for o in objs)


def test_hinge_is_one_sided_and_unbounded_for_bad_text():
    costs = fluency_cost(torch.tensor([3., 3., 3., 3.]), torch.tensor([1., 3., 4., 103.], requires_grad=True))
    assert costs.tolist() == [0, 0, 1, 100]
    assert not costs.requires_grad
    with pytest.raises(FloatingPointError):
        fluency_cost(torch.tensor(3.), torch.tensor(float("nan")))


def test_enumerated_score_function_gradient_and_past_baseline():
    logits = torch.tensor([0.2, -0.8, 1.1], requires_grad=True)
    costs = torch.tensor([0., 2., 7.])
    probabilities = logits.softmax(-1)
    expected = torch.autograd.grad((probabilities * costs).sum(), logits, retain_graph=True)[0]
    for baseline in (0., 1.25, 12.):
        surrogate = (probabilities.detach() * score_function(costs, torch.tensor(baseline), logits.log_softmax(-1))).sum()
        actual = torch.autograd.grad(surrogate, logits, retain_graph=True)[0]
        torch.testing.assert_close(actual, expected)
    selected_loss = score_function(torch.tensor(5.), torch.tensor(1.), logits.log_softmax(-1)[2])
    gradient = torch.autograd.grad(selected_loss, logits)[0]
    assert (logits.detach() - 0.01 * gradient).softmax(-1)[2] < probabilities[2]


class CausalTokenizer:
    bos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [int(x) for x in text.split()]


class CausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(49, dtype=torch.float32).reshape(7, 7).sin())
        self.config = SimpleNamespace(max_position_embeddings=5)
        self.calls = []

    def forward(self, input_ids, attention_mask, use_cache):
        self.calls.append(input_ids.detach().clone())
        assert input_ids.shape[1] <= 5 and attention_mask.all() and not use_cache
        return SimpleNamespace(logits=self.table[input_ids])


def test_teacher_shift_full_coverage_denominators_and_freeze():
    teacher = CausalModel()
    before = state_hash(teacher.state_dict())
    scorer = FrozenScorer(teacher, CausalTokenizer(), stride=3)
    texts = ["1 2 3", "2 2 4 1 6 5 4 3 2 1 4"]
    scores, counts = scorer.score(texts)
    assert counts == [3, 11]
    for text, score in zip(texts, scores):
        ids = torch.tensor([0, *map(int, text.split())])
        oracle = F.cross_entropy(teacher.table[ids[:-1]], ids[1:])
        torch.testing.assert_close(score, oracle)
    assert len(teacher.calls) == 5  # One short window and four overlapping windows.
    assert before == state_hash(teacher.state_dict())
    assert not teacher.training and all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert not scores.requires_grad
    with pytest.raises(ValueError, match="Empty"):
        scorer.score([""])


class CostScorer:
    def score(self, texts):
        # Deliberately nonconstant detached cost, dependent on sampled content.
        extra = sum(int(x) for x in texts[1].split()) % 7 / 7
        return torch.tensor([2., 3. + extra]), [len(x.split()) for x in texts]


@pytest.mark.parametrize("arm", ARMS)
def test_auxiliary_gradient_route_and_base_gradients(arm):
    torch.manual_seed(42)
    objective = FluencyObjective(model().train(), Tokenizer(), arm, 0.03, 0.2)
    b = batch()
    if arm != "PA-R":
        result = objective(b, update=8, scorer=CostScorer())
        assert result["baseline_used"] == 0 and objective.baseline == 0
        result["pg"].backward()
        only_encoder = [p for n, p in objective.model.named_parameters() if n.startswith("encoder.")]
        norm = sum(p.grad.square().sum().item() for p in only_encoder if p.grad is not None)
        assert (norm == 0) if arm == "PA-SG" else (norm > 0)
        assert objective.model.shared.weight.grad.norm() > 0
        objective.update_baseline(result["cost"])
        assert objective.baseline == pytest.approx(0.05 * result["cost"].item())
        objective.zero_grad(set_to_none=True)
    result = objective(b, update=1)
    (result["native"] + result["noisy"]).backward()
    assert sum(p.grad.square().sum().item() for n, p in objective.model.named_parameters()
               if n.startswith("encoder.") and p.grad is not None) > 0
    assert objective.model.shared.weight.grad.norm() > 0


def test_real_t5_on_policy_probabilities_no_gold_leakage_and_tied_gradients():
    shared = ROOT / "artifacts/shared/t5"
    tokenizer = AutoTokenizer.from_pretrained(shared)
    student = T5ForConditionalGeneration.from_pretrained(shared).train()
    ids = tokenizer("Alice did not pay 23 dollars. Bob stayed home.", return_tensors="pt")
    hidden = student.encoder(**ids).last_hidden_state
    sentinel = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    template = torch.tensor([sentinel, 10, 20, 30, tokenizer.eos_token_id])
    mapping = torch.tensor([-1, 2, 3, 4, -1])
    allowed = ordinary_ids(tokenizer, student.config.vocab_size, "cpu")
    assert max(allowed) < len(tokenizer) < student.config.vocab_size
    assert not set(allowed.tolist()) & set(tokenizer.all_special_ids)
    recorded, logits = [], []
    hook = student.register_forward_hook(lambda module, inputs, output: logits.append(output.logits.detach().clone()))
    def trace(j, prefix, valid, probabilities, token):
        torch.testing.assert_close(probabilities.sum(), torch.tensor(1.))
        expected = logits[-1][0, -1, valid].float().softmax(-1)
        torch.testing.assert_close(probabilities, expected)
        recorded.append((j, prefix.clone(), token.item()))
    saved = rng_state()
    trajectory = sample_spans(student, hidden, ids["attention_mask"], template, mapping, allowed, trace=trace)
    hook.remove()
    torch.testing.assert_close(trajectory.log_probs.exp(), trajectory.probabilities)
    torch.testing.assert_close(trajectory.log_prob_sum, trajectory.log_probs.sum())
    assert len(trajectory.log_probs) == 3 and trajectory.tokens[0] == sentinel and trajectory.tokens[-1] == 1
    for j, prefix, token in recorded:
        assert torch.equal(prefix, trajectory.tokens[:j]) and token == trajectory.tokens[j]
    different_gold = template.clone()
    different_gold[1:4] = torch.tensor([1000, 2000, 3000])
    restore_rng(saved)
    replay = sample_spans(student, hidden, ids["attention_mask"], different_gold, mapping, allowed)
    assert torch.equal(replay.tokens, trajectory.tokens)
    torch.testing.assert_close(replay.log_prob_sum, trajectory.log_prob_sum, rtol=0, atol=0)
    trajectory.log_prob_sum.backward()
    assert student.encoder.block[0].layer[0].SelfAttention.q.weight.grad.norm() > 0
    assert student.shared.weight.grad.norm() > 0 and student.shared.weight is student.lm_head.weight

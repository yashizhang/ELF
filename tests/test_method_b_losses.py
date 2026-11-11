"""Analytic scalar checks and independent source-membership fixtures."""
import numpy as np
import pytest
import torch

from method_b_losses.anchors import (distributed_mean, membership_hash, scheduled_rows,
                                     serialize, source_key)
from method_b_losses.losses import ARMS, EPSILON, fluency_loss


@pytest.mark.parametrize("arm", ARMS)
def test_scalar_values_derivatives_and_detached_anchors(arm):
    c = torch.tensor([1., 2., 3.], dtype=torch.float64, requires_grad=True)
    anchors = [torch.tensor(2., dtype=torch.float64, requires_grad=True) for _ in range(3)]
    value = fluency_loss(c, *anchors, arm)
    denominator = 2. + EPSILON
    expected = {
        ARMS[0]: ([1., 2., 3.], [1., 1., 1.]),
        ARMS[1]: ([0., 0., 1.], [0., 0., 1.]),
        ARMS[2]: ([0., 0., 1.], [0., 0., 1.]),
        ARMS[3]: ([1/denominator, 2/denominator, 3/denominator], [1/denominator]*3),
        ARMS[4]: ([0., 0., 1/denominator], [0., 0., 1/denominator]),
    }
    value.sum().backward()
    torch.testing.assert_close(value, c.new_tensor(expected[arm][0]), atol=1e-14, rtol=0)
    torch.testing.assert_close(c.grad, c.new_tensor(expected[arm][1]), atol=1e-14, rtol=0)
    assert all(a.grad is None for a in anchors)


def test_ratio_hinge_exact_threshold_and_unbounded_ratio_below_one():
    c = torch.tensor(2. + EPSILON/2, dtype=torch.float64, requires_grad=True)
    value = fluency_loss(c, optimizer_batch_mean=2., loss_id=ARMS[4])
    assert value > 0 and torch.relu(c / (2. + EPSILON) - 1) == 0
    torch.testing.assert_close(torch.autograd.grad(value, c)[0], c.new_tensor(1 / (2. + EPSILON)))
    c = torch.tensor(.5, requires_grad=True)
    assert torch.autograd.grad(fluency_loss(c, optimizer_batch_mean=2., loss_id=ARMS[3]), c)[0] > 0


def test_legacy_source_hinge_equivalence_away_from_boundary_and_mismatch_at_boundary():
    c = torch.tensor([1., 3., 2.], requires_grad=True)
    source = torch.tensor(2.)
    legacy = (c - source).clamp_min(0)
    specified = fluency_loss(c, source, loss_id=ARMS[1])
    assert torch.equal(legacy, specified)
    old_grad = torch.autograd.grad(legacy.sum(), c)[0]
    new_grad = torch.autograd.grad(specified.sum(), c)[0]
    assert torch.equal(old_grad[:2], new_grad[:2])
    assert old_grad[-1] == 1 and new_grad[-1] == 0


@pytest.mark.parametrize("bad", [0., -1., float("inf"), float("nan"), None])
@pytest.mark.parametrize("arm", ARMS[1:])
def test_missing_nonpositive_nonfinite_anchor_is_error(bad, arm):
    with pytest.raises(ValueError):
        fluency_loss(torch.tensor(1.), bad, bad, bad, arm)


def test_update_membership_and_serialization_hashes():
    assert scheduled_rows(8).tolist() == list(range(3584, 4096))
    assert scheduled_rows(38144)[-1] == 38144 * 512 - 1
    for update in (0, 1, 7, 9, 38148):
        with pytest.raises(ValueError):
            scheduled_rows(update)
    assert serialize([0, 4, 1, 2, 6, 1]) == [4, 2, 6]
    namespace = "ab" * 32
    keys = [source_key(ids, namespace) for ids in ([4, 2, 6], [4, 2, 7])]
    assert keys[0] != keys[1] and source_key([4, 2, 6], "cd" * 32) != keys[0]
    assert membership_hash([1, 2], keys) != membership_hash([2, 1], keys)
    assert membership_hash([1, 2], keys) != membership_hash([1, 2], keys[::-1])


def test_sequence_mean_over_all_512_differs_from_selected_parents():
    values = torch.arange(1, 513, dtype=torch.float64, requires_grad=True)
    mean, count = distributed_mean([values[:3], values[3:200], values[200:]])
    assert count == 512 and mean == values.detach().mean() and not mean.requires_grad
    assert mean != values[::64].mean()


def test_distributed_unequal_counts_reduce_sums_not_rank_means(monkeypatch):
    import method_b_losses.anchors as module
    values = torch.arange(1, 513, dtype=torch.float64)
    local = values[:13]
    remaining = values[13:]
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    def all_reduce(pair):
        pair.add_(torch.tensor([remaining.sum(), len(remaining)], dtype=torch.float64))
    monkeypatch.setattr(module.dist, "all_reduce", all_reduce)
    mean, count = distributed_mean([local[:5], local[5:]])
    assert count == 512 and mean == values.mean()


@pytest.mark.parametrize("arm", ARMS)
def test_selector_preserves_real_b_graph_and_native_zero_lambda(arm):
    from types import SimpleNamespace
    from test_equal_length import model, Tokens, allowed
    from equal_length.objective import EqualLengthScorer
    from method_b_losses.objective import LossObjective
    from teacher_qualification.scorer import PrefixFreeScorer
    student = model().train()
    teacher = PrefixFreeScorer(model(tied=False), 22)
    base = EqualLengthScorer(teacher, "pinned-test", allowed())
    anchors = SimpleNamespace(corpus={"mean": .001}, diagnostic={"mean": .001}, batch_mean=lambda *args: .001)
    obj = LossObjective(student, Tokens(), arm, .3, 1.2, anchor_cache=anchors)
    class LowAnchor:
        def __getattr__(self, name):
            return getattr(base, name)
        def pair(self, *args):
            cost, anchor, value = base.pair(*args)
            return cost, value.new_tensor(.001), value
    ids = torch.tensor([[4, 5, 6, 7]])
    out = obj.auxiliary(ids, torch.ones_like(ids), 8, LowAnchor())
    out["auxiliary"].backward()
    for group in ("encoder.", "decoder."):
        assert any(p.grad is not None and p.grad.norm() > 0 for name, p in student.named_parameters() if name.startswith(group))
    assert all(p.grad is None for p in teacher.model.parameters())
    assert out["candidate_nll"] > 0
    assert ("active_hinge" in out) == (arm in (ARMS[1], ARMS[2], ARMS[4]))
    # Lambda-zero native path with matched ordinary dropout RNG.
    batch = {"corrupt": ids, "corrupt_mask": torch.ones_like(ids), "labels": torch.tensor([[4, 5, 6, 1]]),
             "clean": ids, "clean_mask": torch.ones_like(ids), "example_ids": torch.tensor([0])}
    obj.fluency_lambda = 0
    saved = torch.get_rng_state()
    expected, _ = obj.native(batch)
    expected_gradient = torch.autograd.grad(expected, student.parameters())
    torch.set_rng_state(saved)
    actual = obj(batch, 8, base)["loss"]
    actual_gradient = torch.autograd.grad(actual, student.parameters())
    assert torch.equal(expected, actual)
    assert all(torch.equal(a, b) for a, b in zip(expected_gradient, actual_gradient))


def test_cached_membership_rejects_changed_content_and_order(tmp_path):
    from method_b_losses.anchors import AnchorCache
    namespace = "ab" * 32
    cache = AnchorCache.__new__(AnchorCache)
    cache.namespace = namespace
    ids = torch.tensor(scheduled_rows(8)[:64])
    clean = torch.tensor([[4, 5, 2, 1]] * 64)
    mask = torch.ones_like(clean)
    keys = [source_key([4, 5, 2], namespace)] * 64
    cache.batches = {"means": [2.], "rank_membership": np.array([[membership_hash(ids, keys)] * 8])}
    assert cache.batch_mean(8, ids, clean, mask, 0) == 2.
    with pytest.raises(ValueError, match="source IDs"):
        cache.batch_mean(8, ids.flip(0), clean, mask, 0)
    changed = clean.clone()
    changed[0, 0] = 6
    with pytest.raises(ValueError, match="serialization"):
        cache.batch_mean(8, ids, changed, mask, 0)


def test_corpus_finalization_reproduces_fp64_mean_and_keeps_diagnostic_separate(tmp_path):
    from method_b_losses.score_anchors import finalize
    from t5_adaptation.common import atomic_json, file_hash, read_json
    root = tmp_path
    (root / "shards").mkdir()
    plan = {"common_unique": 5, "unique_sources": 5}
    atomic_json(root / "plan.json", plan)
    atomic_json(root / "corpus_subset.json", {"split": "train", "ids": [4, 2, 7]})
    scores = np.array([1.3, 2.1, 5.4, 4., 5.], dtype=np.float32)
    np.savez(root / "visits.npz", corpus=[0, 1, 2], diagnostic=[3, 4])
    shard = root / "shards/00000000-00000005.npz"
    np.savez(shard, indices=np.arange(5), scores=scores)
    atomic_json(shard.with_suffix(".json"), {"plan_sha256": file_hash(root / "plan.json"), "sha256": file_hash(shard)})
    finalize(root, plan, common=True)
    corpus = read_json(root / "corpus.json")
    assert corpus["mean"] == np.mean(scores[:3], dtype=np.float64)
    assert corpus["mean"] == np.mean(corpus["scores"], dtype=np.float64)
    assert corpus["count"] == 3 and corpus["scope"] == "training subset"
    assert read_json(root / "diagnostic.json")["mean"] == 4.5


def test_legacy_full_path_equivalence_retains_numeric_evidence_and_native_rng(tmp_path):
    from test_equal_length import model, Tokens, allowed
    from equal_length.objective import EqualLengthScorer
    from method_b_losses.objective import LossObjective
    from method_b_losses.smoke import legacy_equivalence
    from teacher_qualification.scorer import PrefixFreeScorer
    from t5_adaptation.common import read_json
    teacher = PrefixFreeScorer(model(tied=False), 22)
    base = EqualLengthScorer(teacher, "pinned-test", allowed())
    class PositiveSourceCost:
        def __getattr__(self, name):
            return getattr(base, name)
        def pair(self, *args):
            _, _, value = base.pair(*args)
            anchor = value.new_tensor(.1)
            return (value-anchor).clamp_min(0), anchor, value
    obj = LossObjective(model().train(), Tokens(), ARMS[1], .3, 1.2)
    ids = torch.tensor([[4, 5, 6, 7]])
    saved = torch.get_rng_state()
    report = legacy_equivalence(obj, PositiveSourceCost(), {"clean": ids, "clean_mask": torch.ones_like(ids)}, tmp_path)
    assert torch.equal(saved, torch.get_rng_state())
    assert report["nonboundary_within_tolerance"] and report["forward_exact"]
    assert report["records"][0]["cost"] > 0
    assert read_json(tmp_path / "legacy-equivalence-rank0.json")["gradient_differences"] == []

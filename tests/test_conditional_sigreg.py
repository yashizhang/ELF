"""Small checks of the registered conditional channel, not a Gaussianity gate."""
import copy

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from lejepa.univariate import EppsPulley

from t5_adaptation import checkpoint
from t5_adaptation.common import ROOT, load_config, restore_rng, rng_state
from t5_adaptation.export import export_encoder, verify_reload
from t5_adaptation.grouped import (ConditionalCollator, ConditionalObjective, auxiliary_rows,
                                   projected_sigreg, residuals, unit_directions)
from t5_adaptation.train import component_grad_norms, optimizer_for, schedule_for
from test_adaptation import ToyTokenizer, tiny_model, fixture_examples


def config(arm="G1"):
    return load_config(ROOT / f"src/configs/t5_adaptation/{arm.lower()}.yml")


def fixture(arm="G1", dropout=0.1):
    cfg = config(arm) | {"sigreg_samples_per_rank": 16, "sigreg_slices": 16}
    return ConditionalObjective(tiny_model("C", dropout=dropout), cfg, 0.03, 0.8), cfg


def test_channel_preserves_positions_and_samples_bernoulli_without_rejection():
    tok = ToyTokenizer()
    clean = np.array([3, 4, 1, 0, 2, 100, 5, 199, 1])
    rng = np.random.RandomState(19)
    actual = auxiliary_rows(clean, np.ones_like(clean), tok, np.float32(.5), rng)
    expected = (np.random.RandomState(19).uniform(size=(32, len(clean))) < .5)
    eligible = ~np.isin(clean, tok.all_special_ids)
    expected &= eligible
    np.testing.assert_array_equal(actual["aux_masks"], expected)
    assert actual["aux_input"].shape == (33, len(clean))
    assert torch.equal(actual["aux_input"][0], torch.tensor(clean))
    assert torch.equal(actual["aux_eligible"], torch.tensor(eligible))
    assert (actual["aux_input"][:, ~eligible] == torch.tensor(clean[~eligible])).all()
    assert (actual["aux_input"][1:][actual["aux_masks"]] == 199).all()
    assert actual["aux_attention"].all()
    # Tiny coordinate space deliberately includes collisions and endpoints.
    assert len(torch.unique(actual["aux_masks"], dim=0)) < 32
    assert (~actual["aux_masks"].any(-1)).any()
    assert actual["aux_masks"][:, eligible].all(-1).any()
    many = auxiliary_rows(np.full(568, 3), np.ones(568), tok, np.float32(.25),
                          np.random.RandomState(5), views=1000)["aux_masks"].float()
    assert abs(many.mean().item() - .75) < .003
    assert abs((many[::2] * many[1::2]).mean().item() - .75**2) < .003


def test_aux_rng_pairing_independence_and_native_branch_unchanged():
    torch.set_num_threads(1)
    examples = fixture_examples()
    batches = []
    for arm in ("G1", "G2", "G3"):
        _, cfg = fixture(arm)
        batches.append(ConditionalCollator(ToyTokenizer(), cfg)(examples))
        torch.randn(999)
        np.random.uniform(size=999)
    for key in batches[0]:
        torch.testing.assert_close(batches[0][key], batches[1][key], rtol=0, atol=0)
    for key in ("clean", "corrupt", "corrupt_mask", "labels", "aux_parent_id", "aux_u", "aux_projection_seed"):
        torch.testing.assert_close(batches[0][key], batches[2][key], rtol=0, atol=0)
    torch.testing.assert_close(batches[2]["aux_t"], .05 + .9 * batches[0]["aux_u"])
    for arm, batch in zip(("G1", "G2", "G3"), batches):
        cfg = config(arm)
        assert cfg["aux_time_eps"] <= batch["aux_t"] <= 1 - cfg["aux_time_eps"]
        assert batch["aux_masks"].shape[0] == 32


def test_statistic_matches_pinned_single_process_and_sample_multiplier():
    torch.manual_seed(45)
    for n in (32, 128):
        y = (torch.randn(n, 256) * 1.3 + .4).requires_grad_()
        actual = projected_sigreg(y)
        upstream = EppsPulley(t_max=3., n_points=17, integration="trapezoid")(y).mean()
        torch.testing.assert_close(actual, upstream, rtol=2e-6, atol=2e-6)
        actual_grad, = torch.autograd.grad(actual, y, retain_graph=True)
        expected_grad, = torch.autograd.grad(upstream, y)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(projected_sigreg(y.repeat(2, 1)), actual * 2)
    # No empirical recentering/rescaling: these fixed coordinate changes matter.
    assert not torch.isclose(projected_sigreg(y), projected_sigreg((y - y.mean(0)) / y.std(0)))


def test_residual_coordinates_reference_gradients_and_fp32():
    torch.manual_seed(51)
    states = torch.randn(33, 9, 5, requires_grad=True)
    eligible = torch.tensor([1, 1, 0, 0, 1, 0, 1, 0, 0], dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r = residuals(states, eligible, .75, .03, .8)
        a = unit_directions(20, 256, torch.Generator().manual_seed(9), torch.device("cpu"))
        with torch.autocast("cpu", enabled=False):
            y = r @ a
        loss = projected_sigreg(y)
    expected = (((states.float() - .03) / .8)[1:, eligible] -
                .75 * ((states.float() - .03) / .8)[:1, eligible]) / .5
    assert r.shape == (32, 20) and loss.dtype == r.dtype == a.dtype == torch.float32
    torch.testing.assert_close(r, expected.flatten(1))
    torch.testing.assert_close(a.norm(dim=0), torch.ones(256))
    loss.backward()
    assert torch.isfinite(states.grad).all()
    assert (states.grad[:, eligible].abs().flatten(1).sum(-1) > 0).all()
    assert states.grad[:, ~eligible].count_nonzero() == 0


@pytest.mark.parametrize("arm", ["G1", "G2", "G3"])
def test_train_dropout_beta_and_saved_rng_replay(arm, monkeypatch):
    import t5_adaptation.objectives as legacy
    def forbidden(*args, **kwargs):
        raise AssertionError("Conditional forward entered legacy dropout_disabled or pooled SIGReg")
    monkeypatch.setattr(legacy, "dropout_disabled", forbidden)
    monkeypatch.setattr(legacy, "make_sigreg", forbidden)
    torch.set_num_threads(1)
    torch.manual_seed(13)
    objective, cfg = fixture(arm)
    batch = ConditionalCollator(ToyTokenizer(), cfg)(fixture_examples())
    modes = []
    handles = [module.register_forward_pre_hook(lambda module, args: modes.append((module.training, module.p)))
               for module in objective.modules() if isinstance(module, torch.nn.Dropout)]
    rng = rng_state()
    first = objective(batch)
    second = objective(batch)
    assert not torch.equal(first["loss"], second["loss"])
    restore_rng(rng)
    replay = objective(batch)
    assert torch.equal(first["loss"], replay["loss"])
    assert modes and all(training and p == .1 for training, p in modes)
    torch.testing.assert_close(first["loss"], first["task"] + cfg["beta"] * first["sigreg"])
    first["sigreg"].backward(retain_graph=True)
    assert objective.model.shared.weight.grad.abs().sum() > 0
    assert all(p.grad is None for name, p in objective.model.decoder.named_parameters() if name != "embed_tokens.weight")
    objective.zero_grad(set_to_none=True)
    first["loss"].backward()
    assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in objective.parameters())
    for handle in handles:
        handle.remove()


def rank_examples(rank):
    return [{"id": rank * 2 + i, "input_ids": [3 + ((j + rank) % 30) if j % 11 else 1
                                              for j in range(25 + rank * 3 + i * 2)]} for i in range(2)]


def _ddp_worker(rank, init_path, expected_path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank, world_size=8)
    try:
        torch.manual_seed(129)
        model, cfg = fixture("G2", dropout=0)
        wrapped = DDP(model, broadcast_buffers=False)
        batch = ConditionalCollator(ToyTokenizer(), cfg)(rank_examples(rank))
        output = wrapped(batch)
        output["loss"].backward()
        expected = torch.load(expected_path, weights_only=False)
        torch.testing.assert_close(output["task_global"], expected["task"], rtol=3e-5, atol=3e-6)
        value = output["sigreg"].detach().clone()
        dist.all_reduce(value)
        torch.testing.assert_close(value / 8, expected["sigreg"], rtol=3e-5, atol=3e-6)
        for name, p in model.named_parameters():
            torch.testing.assert_close(p.grad, expected["grads"][name], rtol=5e-4, atol=1e-5, msg=name)
        # Component diagnostics must scale G2 by .01. Same RNG is restored.
        result = component_grad_norms(wrapped, batch)
        assert result["sigreg_encoder_grad_norm"] == pytest.approx(expected["aux_norm"], rel=5e-4)
    finally:
        dist.destroy_process_group()


def test_eight_rank_group_gradients_and_global_ce_against_single_process(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(129)
    model, cfg = fixture("G2", dropout=0)
    batches = [ConditionalCollator(ToyTokenizer(), cfg)(rank_examples(rank)) for rank in range(8)]
    counts = [batch["labels"].ne(-100).sum() for batch in batches]
    outputs = [model(batch) for batch in batches]
    task = sum(o["task"] * n for o, n in zip(outputs, counts)) / sum(counts)
    sigreg = torch.stack([o["sigreg"] for o in outputs]).mean()
    (task + .01 * sigreg).backward(retain_graph=True)
    grads = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    (.01 * sigreg).backward()
    aux_norm = sum(p.grad.square().sum() for p in model.encoder.parameters() if p.grad is not None).sqrt().item()
    path = tmp_path / "reference.pt"
    torch.save({"task": task.detach(), "sigreg": sigreg.detach(), "grads": grads, "aux_norm": aux_norm}, path)
    mp.start_processes(_ddp_worker, args=(str(tmp_path / "pg"), str(path)), nprocs=8, join=True, start_method="fork")
    # Wrong reduction cancels opposite parent offsets before discrepancy.
    y = torch.randn(8, 32, 16) + torch.arange(8)[:, None, None] - 3.5
    correct = torch.stack([projected_sigreg(group) for group in y]).mean()
    wrong = projected_sigreg(y.flatten(0, 1)) / 8  # retain 32, but pool CFs
    assert abs(correct - wrong).item() > .5


def test_resume_next_update_and_export(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(6)
    objective, cfg = fixture("G2")
    optimizer = optimizer_for(objective, cfg)
    scheduler = schedule_for(optimizer, cfg)
    collator = ConditionalCollator(ToyTokenizer(), cfg)
    identity = {"arm": "G2", "config": cfg}
    def update(examples):
        optimizer.zero_grad(set_to_none=True)
        batch = collator(examples)
        result = objective(batch)
        result["loss"].backward()
        optimizer.step()
        scheduler.step()
        return result["loss"].detach(), batch, copy.deepcopy(objective.state_dict())
    update(rank_examples(0))
    checkpoint.save(tmp_path / "resume.pt", objective, optimizer, scheduler, identity, {"updates": 1})
    expected_loss, expected_batch, expected_state = update(rank_examples(1))
    assert checkpoint.load(tmp_path / "resume.pt", objective, optimizer, scheduler, identity) == {"updates": 1}
    actual_loss, actual_batch, actual_state = update(rank_examples(1))
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    for name, value in actual_batch.items():
        torch.testing.assert_close(value, expected_batch[name], rtol=0, atol=0)
    for name, value in actual_state.items():
        torch.testing.assert_close(value, expected_state[name], rtol=0, atol=0)
    class SaveTokenizer:
        def save_pretrained(self, path):
            pass
    export_encoder(objective, SaveTokenizer(), tmp_path / "encoder")
    result = verify_reload(objective, tmp_path / "encoder", actual_batch["clean"],
                           actual_batch["clean_mask"], torch.device("cpu"))
    assert result["max_absolute_error"] == 0


def test_full_budgets_and_three_configs():
    for arm in ("G1", "G2", "G3"):
        cfg = config(arm)
        assert cfg["updates"] == 38147 and cfg["source_examples"] == 19531264
        assert cfg["source_examples"] * 512 == 10000007168
        assert cfg["source_examples"] * 568 == 11093757952
        assert cfg["aux_views"] == 32 and cfg["seed"] == 42


def test_diagnostic_modes_and_rng_are_restored(monkeypatch):
    import t5_adaptation.grouped_diagnostics as diagnostics
    torch.set_num_threads(1)
    objective, cfg = fixture()
    cfg = cfg | {"global_batch_size": 4, "local_batch_size": 4, "sigreg_samples_per_rank": 16,
                 "diagnostic_parents": 2, "diagnostic_views": 128, "diagnostic_slices": 512}
    class HeldOut:
        def __init__(self, path, source_length=None, count=None):
            self.count = count
        def __len__(self):
            return self.count
        def __getitem__(self, index):
            return {"id": index, "input_ids": np.array([3, 4, 5, 1, 7, 8, 9, 10] * 4)}
    monkeypatch.setattr(diagnostics, "PackedC4", HeldOut)
    saved = rng_state()
    result = diagnostics.diagnose_conditional(objective, "/unused", ToyTokenizer(), cfg, torch.device("cpu"))
    assert torch.equal(rng_state()["torch"], saved["torch"])
    assert all(module.training for module in objective.modules())
    assert len(result["groups"]) == 18 and len(result["by_t"]) == 9
    assert result["569"]["task_name"] == result["1024"]["task_name"] == "span_ce"
    assert all(row["finite_fraction"] == 1 and row["gaussian_sigreg"] > 0 for row in result["groups"])


def test_reused_guidance_rule_and_sampler_code_are_preserved():
    import json
    previous = json.loads((ROOT / "guidance_sweep/plan.json").read_text())
    current = json.loads((ROOT / "conditional_sigreg/guidance-plan.json").read_text())
    for key in ("confirmation", "entropy_neighborhood", "extrapolation", "refinement", "fixed", "samplers", "rng",
                "ordinary_cfg", "screening_samples", "screening_sc_cfg", "screening_seed", "diagnostics"):
        assert current[key] == previous[key]


def test_final_elf_audit_rejects_nonfinite_states_and_incomplete_recovery(tmp_path):
    from conditional_sigreg.report import audit_elf_state
    from t5_adaptation.common import file_hash

    optimizer = {"state": {0: {"momentum_buffer": torch.ones(2), "step": 95090}},
                 "param_groups": [{"lr": 0.001}]}
    records = []
    for rank in range(8):
        path = tmp_path / f"optimizer_95090_rank{rank}_test.pt"
        torch.save(optimizer, path)
        records.append({"optimizer_file": path.name, "optimizer_sha256": file_hash(path)})
    payload = {"step": 95090, "epoch": 5, "lr_scheduler": {"last_epoch": 95090, "_last_lr": [0.001]},
               "grad_accum_buffers": {}, "params": {"weight": torch.ones(2)},
               "ema_params1": {"weight": torch.full((2,), 0.9)}, "rank_rngs": records,
               "rank_optimizer_files": [r["optimizer_file"] for r in records]}

    def keep(path, digest):
        assert file_hash(path) == digest

    result = audit_elf_state(payload, tmp_path, keep)
    assert result["all_model_ema_and_rank_optimizer_tensors_finite"]
    assert result["model_state_hash"] != result["ema_state_hash"]
    for key in ("params", "ema_params1"):
        broken = copy.deepcopy(payload)
        broken[key]["weight"][0] = float("nan")
        with pytest.raises(AssertionError):
            audit_elf_state(broken, tmp_path, keep)
    for key, value in (("step", 95089), ("epoch", 4.9), ("rank_rngs", records[:-1])):
        with pytest.raises(AssertionError):
            audit_elf_state(payload | {key: value}, tmp_path, keep)
    broken = copy.deepcopy(payload)
    broken["lr_scheduler"]["last_epoch"] -= 1
    with pytest.raises(AssertionError):
        audit_elf_state(broken, tmp_path, keep)

    # A matching file hash alone cannot certify finite optimizer contents.
    optimizer["state"][0]["momentum_buffer"][0] = float("inf")
    path = tmp_path / records[-1]["optimizer_file"]
    torch.save(optimizer, path)
    records[-1]["optimizer_sha256"] = file_hash(path)
    with pytest.raises(AssertionError, match="momentum_buffer"):
        audit_elf_state(payload, tmp_path, keep)

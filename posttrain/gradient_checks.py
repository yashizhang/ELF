"""Bounded preproduction evidence on the real loaded ELF and actual DDP.

Call all ranks together from the shared smoke allocation. This module never
updates weights or creates a training arm. ``--reduction-only`` also supports a
local CPU/Gloo check, which does not replace the required eight-H100 smoke.
"""

import argparse
import copy
import gc
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .common import isolated_rng, rank, state_hash, world
from .objective import JointObjective, decoder_logits, global_token_mean


def component_gradient_probe(pilot, batch):
    """Bounded post-update auxiliary-only probe, with no DDP reducer interaction.

    Invoke on ALL ranks at completed updates 1/500/1000/2000, after Pilot.step.
    A disposable copy of current live ELF uses the first four current batch rows;
    fixed fresh probe noise/selection streams are isolated from the next update.
    No optimizer, EMA, sampler cursor or live-model gradient is changed. This
    auxiliary-only diagnostic is separate from the actual joint training update.
    """
    assert pilot.arm == 'ELF-PredCE' and pilot.update in (1, 500, 1000, 2000)
    device = next(pilot.elf.parameters()).device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    source_hash = state_hash(pilot.elf.state_dict())
    # Completed backward has freed its saved activations. Avoid retaining its
    # large noise/context tensors while constructing the bounded diagnostic.
    pilot.objective.last_context = None
    disposable = copy.deepcopy(pilot.elf)
    assert all(left.data_ptr() != right.data_ptr()
               for left, right in zip(pilot.elf.parameters(), disposable.parameters()))
    try:
        with isolated_rng():
            result = run_gradient_checks(disposable, pilot.encoder, batch, pilot.cfg)
        assert result['loaded_model_state_hash'] == source_hash
        assert state_hash(pilot.elf.state_dict()) == source_hash
        assert all(p.grad is None for p in pilot.elf.parameters())
        result.update(
            completed_update=pilot.update, evaluated_weights='current live after optimizer/EMA update',
            diagnostic_only=True, optimizer_steps=0, sampler_cursor_changed=False,
            base_rng_advanced=False, source_rows='first four current native-batch rows',
            probe_noise_seed=7123 + rank(), probe_branch_seed=42 + rank(),
            probe_auxiliary_seed=271828 + rank(),
            gradient_norm_scope='per-rank auxiliary contribution, world/global-token weighting before DDP averaging',
        )
    finally:
        del disposable
        gc.collect()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    result['probe_max_rank_seconds'] = float(elapsed)
    return result


def _norm(value):
    if value is None:
        return None
    if not torch.isfinite(value).all():
        raise AssertionError("Non-finite auxiliary component gradient")
    return float(value.detach().float().norm().item())


def _small_batch(batch, count=4):
    size = batch["input_ids"].shape[0]
    return {k: (v[:min(size, count)] if isinstance(v, torch.Tensor) and
                v.ndim and v.shape[0] == size else v) for k, v in batch.items()}


def run_gradient_checks(elf, encoder, batch, config):
    """Show indirect and explicit routes, frozen T5, and unchanged helper values."""
    cfg = copy.copy(config)
    cfg.lambda_pred_ce = 0.05
    batch = _small_batch(batch)
    initial_encoder = state_hash(encoder.state_dict())
    initial_model = state_hash(elf.state_dict())
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    objective = JointObjective(elf, cfg)
    with isolated_rng(7123 + rank()):
        branch = torch.Generator().manual_seed(42 + rank())
        aux = torch.Generator().manual_seed(271828 + rank())
        _, metrics = objective(encoder, batch, branch, aux, capture=True)
        context = objective.last_context
        assert len(context["selected"]) > 0, "Use a nonempty offline gradient fixture"
        predicted = context["selected_h_pred"]
        rows = context["selected"]
        assert (context["branch"][rows] == 0).all()
        params = [predicted, elf.final_layer.linear.weight,
                  elf.blocks[0].attn.qkv.weight, elf.unembed_kernel]
        gradients = torch.autograd.grad(context["auxiliary_loss"], params, retain_graph=True)
        norms = dict(zip(("selected_h_hat", "denoiser_output_projection",
                          "shared_backbone_qkv", "vocabulary_head"), map(_norm, gradients)))
        assert all(v is not None and v > 0 for v in norms.values()), norms
        assert predicted.grad is not None and _norm(predicted.grad) > 0

        # This offline-only detach removes precisely the indirect denoiser path.
        scales = context["sc_scale"][rows] if context["sc_scale"] is not None else None
        detached_logits = decoder_logits(elf, predicted.detach(), scales, cfg, deterministic=True)
        log_probs = F.log_softmax(detached_logits.float(), -1)
        token_ce = -log_probs.gather(-1, context["targets"][rows, :, None]).squeeze(-1)
        valid_mask = context["valid_mask"][rows].float()
        detached_loss = (token_ce * valid_mask).sum() / valid_mask.sum().clamp_min(1)
        explicit = torch.autograd.grad(detached_loss, params, allow_unused=True)
        assert explicit[0] is None and explicit[1] is None
        assert all(_norm(g) > 0 for g in explicit[2:])

        from utils.generation_utils import _dlm_decode_batch
        # The retained final-decoding API takes a scalar scale; exercise a fixed
        # declared SC=3, with exactly the same predicted normalized latents.
        with torch.no_grad():
            new_ids = decoder_logits(elf, predicted.detach(),
                                    predicted.new_full((len(rows),), 3.), cfg,
                                    deterministic=True).argmax(-1)
            old_ids = _dlm_decode_batch(predicted.detach(), elf, 1., cfg, 3.)
        assert torch.equal(new_ids, old_ids)
        result = {
            "status": "passed", "rank": rank(), "world_size": world(),
            "loaded_model_state_hash": initial_model,
            "encoder_state_hash": initial_encoder,
            "auxiliary_component_gradient_norms": norms,
            "detach_fixture_indirect_gradients": "absent",
            "detach_fixture_explicit_backbone_norm": _norm(explicit[2]),
            "detach_fixture_explicit_vocab_norm": _norm(explicit[3]),
            "final_helper_argmax_exact": True,
            "selected_rows": rows.detach().cpu().tolist(),
            "selected_valid_tokens": valid_mask.sum(dim=1).cpu().tolist(),
            "selected_valid_eos_tokens": int(((context["targets"][rows] == 1) * valid_mask).sum().item()),
            "global_auxiliary_token_count": float(metrics["auxiliary_global_tokens"].item()),
            "no_encoder_gradients": all(p.grad is None for p in encoder.parameters()),
            "scope": "Known forward corruption; no sampling-trajectory gradients",
        }
    assert result["no_encoder_gradients"]
    assert state_hash(encoder.state_dict()) == initial_encoder
    assert state_hash(elf.state_dict()) == initial_model
    objective.last_context = None
    elf.zero_grad(set_to_none=True)
    return result


class _TokenReductionFixture(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.linspace(-0.7, 0.9, 35, device=device).reshape(5, 7))

    def forward(self, all_empty=False):
        count = 0 if all_empty or rank() == 0 else 1 + rank() % 5
        positions = torch.arange(count, device=self.logits.device) % 5
        targets = (positions + rank()) % 7
        local_sum = (F.cross_entropy(self.logits[positions], targets, reduction="sum")
                     if count else self.logits.sum() * 0.)
        loss, logged, global_count = global_token_mean(local_sum, self.logits.new_tensor(count))
        return loss, logged.detach(), global_count.detach()


def distributed_reduction_checks(device=None):
    """Uneven counts, rank-zero empty, and all ranks empty, against pooled CE."""
    device = torch.device(device or (f"cuda:{os.environ.get('LOCAL_RANK', '0')}"
                                     if torch.cuda.is_available() else "cpu"))
    if not dist.is_initialized() or world() < 2:
        raise ValueError("A real multi-rank process group is required")
    model = _TokenReductionFixture(device)
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
              broadcast_buffers=False)
    evidence = []
    for all_empty in (False, True):
        ddp.zero_grad(set_to_none=True)
        loss, logged, actual_count = ddp(all_empty)
        loss.backward()
        reference = model.logits.detach().clone().requires_grad_(True)
        total, count = reference.sum() * 0., 0
        for r in range(world()):
            n = 0 if all_empty or r == 0 else 1 + r % 5
            if n:
                positions = torch.arange(n, device=device) % 5
                total = total + F.cross_entropy(reference[positions], (positions + r) % 7,
                                               reduction="sum")
                count += n
        expected = total / max(1, count)
        expected.backward()
        torch.testing.assert_close(model.logits.grad, reference.grad, atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(logged.float(), expected.detach().float(), atol=2e-7, rtol=2e-6)
        assert actual_count == count
        evidence.append({"all_empty": all_empty, "global_token_count": count,
                         "max_gradient_absolute_error": float((model.logits.grad - reference.grad).abs().max()),
                         "logged_global_ce": float(logged)})
    return {"status": "passed", "world_size": world(), "backend": dist.get_backend(),
            "device": str(device), "cases": evidence}


def joint_ddp_checks(elf, encoder, batch, config):
    """Backward through both ELF calls in one DDP forward, including empty ranks."""
    if not dist.is_initialized() or world() < 2:
        raise ValueError("A real multi-rank process group is required")
    device = next(elf.parameters()).device
    cfg = copy.copy(config)
    cfg.lambda_pred_ce = 0.05
    # These branch probabilities are ONLY offline empty-rank fixtures.
    cfg.decoder_prob = 1.0 if rank() == 0 else 0.0
    model = copy.deepcopy(elf)
    objective = JointObjective(model, cfg)
    ddp = DDP(objective, device_ids=[device.index] if device.type == "cuda" else None,
              broadcast_buffers=False, find_unused_parameters=False)
    batch = _small_batch(batch, count=2)
    records = []
    for all_empty in (False, True):
        if all_empty:
            cfg.decoder_prob = 1.0
        ddp.zero_grad(set_to_none=True)
        with isolated_rng(9234 + rank()):
            loss, metrics = ddp(encoder, batch, torch.Generator().manual_seed(123),
                                torch.Generator().manual_seed(456))
            loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        minimum, maximum = norm.detach().clone(), norm.detach().clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        torch.testing.assert_close(minimum, maximum, atol=1e-5, rtol=1e-6)
        tokens = float(metrics["auxiliary_global_tokens"].item())
        assert (tokens == 0) if all_empty else (tokens > 0)
        if rank() == 0:
            assert len(metrics["selected_local_rows"]) == 0
        records.append({"all_empty": all_empty, "global_auxiliary_tokens": tokens,
                        "synchronized_gradient_norm": float(norm), "finite_loss": bool(torch.isfinite(loss))})
    return {"status": "passed", "world_size": world(), "device": str(device), "cases": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reduction-only", action="store_true", required=True)
    args = parser.parse_args()
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    result = distributed_reduction_checks()
    if rank() == 0:
        print(json.dumps(result, sort_keys=True))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

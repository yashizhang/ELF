"""One DDP-wrapped joint forward and one backward, using the existing ELF."""
import torch
import torch.distributed as dist

from .common import isolated_rng, world
from .native import forward_native
from .predce import decoding_logits, select_denoiser_rows, masked_token_nll


def decoder_logits(model, predicted, scales, config, deterministic=False):
    """Gradient-enabled equivalent of the inference helper's decoder inputs."""
    return decoding_logits(predicted, model, config, scales, deterministic=deterministic)


def global_token_mean(local_sum, local_count):
    """DDP will average gradients: multiply local numerator by world size."""
    counts = local_count.detach().to(dtype=torch.float64)
    total = local_sum.detach().to(dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(counts)
        dist.all_reduce(total)
    denominator = counts.clamp_min(1).to(local_sum.dtype)
    return local_sum * world() / denominator, total / counts.clamp_min(1), counts


class JointObjective(torch.nn.Module):
    def __init__(self, elf, config):
        super().__init__()
        self.elf = elf
        self.config = config
        self.last_context = None
        self.last_trace = None

    def forward(self, encoder, batch, branch_generator, auxiliary_generator, capture=False):
        cfg = self.config
        native, metrics, context = forward_native(self.elf, encoder, batch, cfg, branch_generator)
        # The control does not select rows or execute a decoder-on-prediction forward.
        auxiliary = native.new_zeros(())
        raw = native.detach().new_zeros(())
        count = native.detach().new_zeros(())
        selected = torch.empty(0, dtype=torch.long, device=native.device)
        selected_token_counts = []
        aux_seed = None
        if cfg.lambda_pred_ce:
            selected = select_denoiser_rows(context['branch'], auxiliary_generator)
            if len(selected):
                predicted = context['h_pred'][selected]
                if capture:
                    predicted.retain_grad()
                    context['selected_h_pred'] = predicted
                # Extra dropout draws cannot move the native/base random streams.
                aux_seed = torch.randint(0, 2**62, (), generator=auxiliary_generator).item()
                with isolated_rng(aux_seed):
                    scales = context['sc_scale'][selected] if context['sc_scale'] is not None else None
                    logits = decoder_logits(self.elf, predicted, scales, cfg)
                mask = context['valid_mask'][selected]
                local_sum, local_count = masked_token_nll(logits, context['targets'][selected], mask)
                selected_token_counts = mask.detach().sum(dim=1).cpu().tolist()
            else:
                # Native graph still uses both heads; every rank participates in reductions.
                local_sum, local_count = context['h_pred'].sum() * 0, native.new_zeros(())
            auxiliary, raw, count = global_token_mean(local_sum, local_count)
        metrics.update(native_loss=native.detach(), pred_ce=raw.detach(),
                       weighted_pred_ce=raw.detach() * cfg.lambda_pred_ce,
                       auxiliary_global_tokens=count.detach(),
                       selected_local_rows=selected.detach())
        loss = native + cfg.lambda_pred_ce * auxiliary
        metrics['joint_loss'] = loss.detach()
        self.last_trace = {
            'selected_rows': selected.detach().cpu().tolist(),
            'selected_valid_token_counts': selected_token_counts,
            'auxiliary_dropout_seed': aux_seed,
            'auxiliary_globally_skipped': bool(count == 0) if cfg.lambda_pred_ce else False,
        }
        if capture:
            context['native_loss'] = native
            context['auxiliary_loss'] = auxiliary
            context['selected'] = selected
            self.last_context = context
        else:
            self.last_context = None
        return loss, metrics

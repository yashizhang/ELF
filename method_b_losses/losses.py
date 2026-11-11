"""The five specified scalar losses; anchors never receive gradients."""
import torch

EPSILON = 1e-8
ARMS = ("B-L1-NLL", "B-L2-SourceHinge", "B-L3-CorpusHinge",
        "B-L4-BatchRatio", "B-L5-BatchRatioHinge")
FORMULAS = dict(zip(ARMS, ("c", "relu(c-a)", "relu(c-m_D)",
                          "c/(m_B+1e-8)", "relu((c-m_B)/(m_B+1e-8))")))


def constant(value, candidate):
    if value is None:
        raise ValueError("Required source anchor is missing")
    anchor = torch.as_tensor(value, device=candidate.device, dtype=candidate.dtype).detach()
    if not torch.isfinite(anchor).all() or not (anchor > 0).all():
        raise ValueError("Source anchors must be finite and positive")
    return anchor


def fluency_loss(candidate_nll, source_nll=None, corpus_mean=None,
                 optimizer_batch_mean=None, loss_id="B-L2-SourceHinge"):
    c = candidate_nll
    if loss_id not in ARMS or not torch.isfinite(c).all():
        raise ValueError("Unknown loss or nonfinite candidate NLL")
    if loss_id == "B-L1-NLL":
        return c
    if loss_id == "B-L2-SourceHinge":
        return torch.relu(c - constant(source_nll, c))
    if loss_id == "B-L3-CorpusHinge":
        return torch.relu(c - constant(corpus_mean, c))
    mean = constant(optimizer_batch_mean, c)
    if loss_id == "B-L4-BatchRatio":
        return c / (mean + EPSILON)
    return torch.relu((c - mean) / (mean + EPSILON))

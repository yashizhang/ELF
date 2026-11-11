"""Select the scalar at the retained Method-B scorer boundary."""
import torch
import torch.distributed as dist

from equal_length.objective import FluencyObjective, source_content
from t5_adaptation.common import rank, world_size
from .anchors import distributed_mean, scheduled_rows
from .losses import ARMS, fluency_loss


class SelectedScorer:
    def __init__(self, scorer, loss_id, corpus_mean, batch_mean):
        self.scorer, self.loss_id = scorer, loss_id
        self.corpus_mean, self.batch_mean = corpus_mean, batch_mean

    def __getattr__(self, name):
        return getattr(self.scorer, name)

    def pair(self, source, candidate, targets=None):
        _, anchor, value = self.scorer.pair(source, candidate, targets)
        return fluency_loss(value, anchor, self.corpus_mean, self.batch_mean, self.loss_id), anchor, value


class LossObjective(FluencyObjective):
    def __init__(self, model, tokenizer, loss_id, mu0, s0, cadence=8, fluency_lambda=.05,
                 anchor_cache=None, online_anchors=False):
        if loss_id not in ARMS:
            raise ValueError("Unknown Method-B loss")
        super().__init__(model, tokenizer, "T5-11B-B", mu0, s0, cadence, fluency_lambda)
        self.loss_id, self.anchor_cache = loss_id, anchor_cache
        self.online_anchors = online_anchors
        self._training_context = False
        self._batch_mean = None

    def auxiliary(self, source, mask, update, scorer):
        corpus = self.anchor_cache.corpus["mean"] if self.anchor_cache else None
        batch_mean = self._batch_mean if self._training_context else (
            self.anchor_cache.diagnostic["mean"] if self.anchor_cache else None)
        selected = SelectedScorer(scorer, self.loss_id, corpus, batch_mean)
        result = super().auxiliary(source, mask, update, selected)
        candidate, source_nll = result["candidate_nll"], result["source_nll"]
        result["above_source"] = candidate.gt(source_nll).float()
        if corpus is not None:
            result["corpus_mean"] = candidate.new_tensor(corpus)
            result["above_corpus"] = candidate.gt(corpus).float()
        if batch_mean is not None:
            result["optimizer_batch_mean"] = candidate.new_tensor(batch_mean)
            result["above_batch"] = candidate.gt(batch_mean).float()
        if self.loss_id in (ARMS[0], ARMS[3]):
            del result["active_hinge"]
        result["weighted_auxiliary"] = self.cadence * self.fluency_lambda * result["cost"]
        return result

    def forward(self, batch, update, scorer):
        self._training_context, self._batch_mean = True, None
        try:
            if update % self.cadence == 0 and self.loss_id in ARMS[3:]:
                if self.online_anchors:
                    # Disposable smoke only; exact union of all rank sources.
                    ids = [source_content(x, m) for x, m in zip(batch["clean"], batch["clean_mask"])]
                    chunks = []
                    with torch.autocast(batch["clean"].device.type, enabled=False):
                        for start in range(0, len(ids), 8):
                            sequences = ids[start:start + 8]
                            chunks.append(scorer.scorer.score_ids(sequences).nll.detach())
                            scorer.calls += len(sequences)
                            scorer.tokens += sum(map(len, sequences))
                    mean, count = distributed_mean(chunks)
                    assert count == 512
                    local = {"ids": batch["example_ids"].cpu().tolist(),
                             "scores": torch.cat(chunks).cpu().tolist()}
                    gathered = [None] * world_size()
                    dist.all_gather_object(gathered, local)
                    row_ids = [i for group in gathered for i in group["ids"]]
                    scores = [s for group in gathered for s in group["scores"]]
                    assert row_ids == scheduled_rows(update).tolist()
                    expected = torch.tensor(scores, dtype=torch.float64).mean().item()
                    assert mean.item() == expected
                    self.last_online_anchor_audit = {"update": update, "source_ids": row_ids,
                        "per_sequence_nlls": scores, "single_process_mean": expected,
                        "distributed_mean": mean.item(), "source_count": count}
                    self._batch_mean = mean.item()
                else:
                    self._batch_mean = self.anchor_cache.batch_mean(update, batch["example_ids"],
                        batch["clean"], batch["clean_mask"], rank())
            return super().forward(batch, update, scorer)
        finally:
            self._training_context, self._batch_mean = False, None

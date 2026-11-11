"""Exact serialized-ID cache keys, batch membership and detached means."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from equal_length.objective import source_content
from t5_adaptation.common import file_hash, object_hash, read_json

UPDATES = 38147
CADENCE = 8
GLOBAL_BATCH = 512
PREFIX = UPDATES * GLOBAL_BATCH
CORPUS_COUNT = 4096
CORPUS_SEED = 314159


def scheduled_rows(update):
    if not 1 <= update <= UPDATES or update % CADENCE:
        raise ValueError("Anchor requested outside the auxiliary schedule")
    return np.arange((update - 1) * GLOBAL_BATCH, update * GLOBAL_BATCH, dtype=np.int64)


def serialize(row):
    ids = np.asarray(row, dtype=np.int64)
    return source_content(torch.from_numpy(ids), torch.ones(len(ids), dtype=torch.bool))


def source_key(ids, namespace):
    data = np.asarray(ids, dtype="<u2").tobytes()
    return hashlib.sha256(bytes.fromhex(namespace) + len(ids).to_bytes(4, "little") + data).digest()


def membership_hash(row_ids, keys):
    if len(row_ids) != len(keys):
        raise ValueError("Membership IDs and serialization keys differ in length")
    digest = hashlib.sha256()
    for index, key in zip(row_ids, keys):
        digest.update(int(index).to_bytes(8, "little"))
        digest.update(bytes(key))
    return digest.hexdigest()


def distributed_mean(score_chunks):
    """Reduce sums/counts, including unequal rank counts or accumulation chunks."""
    chunks = [x.detach().double().reshape(-1) for x in score_chunks]
    if not chunks:
        raise ValueError("Provide a device-bearing empty tensor for an empty rank")
    scores = torch.cat(chunks)
    if not torch.isfinite(scores).all() or not (scores > 0).all():
        raise ValueError("Invalid source score")
    pair = torch.stack((scores.sum(), scores.new_tensor(scores.numel())))
    if dist.is_initialized():
        dist.all_reduce(pair)
    if pair[1] <= 0:
        raise ValueError("Empty global source batch")
    return (pair[0] / pair[1]).detach(), int(pair[1].item())


class AnchorCache:
    def __init__(self, root, ratio=False):
        self.root = Path(root)
        self.plan = read_json(self.root / "plan.json")
        self.namespace = self.plan["namespace"]
        self.corpus = read_json(self.root / "corpus.json")
        self.diagnostic = read_json(self.root / "diagnostic.json")
        for record in (self.corpus, self.diagnostic):
            assert record["plan_sha256"] == file_hash(self.root / "plan.json")
            assert record["mean"] > 0 and np.isfinite(record["mean"])
        self.identity = {name: file_hash(self.root / name) for name in
                         ("plan.json", "corpus.json", "diagnostic.json")}
        self.batches = None
        if ratio:
            manifest = read_json(self.root / "batch_means.json")
            assert manifest["plan_sha256"] == self.identity["plan.json"]
            assert manifest["updates"] == UPDATES // CADENCE and manifest["source_visits"] == 4768 * 512
            assert file_hash(self.root / "batch_means.npz") == manifest["arrays_sha256"]
            self.identity.update({name: file_hash(self.root / name) for name in ("batch_means.json", "batch_means.npz")})
            self.batches = np.load(self.root / "batch_means.npz", allow_pickle=False)

    def batch_mean(self, update, example_ids, clean, mask, rank):
        if self.batches is None:
            raise ValueError("Ratio anchor cache is incomplete")
        wanted = scheduled_rows(update)[rank * 64:(rank + 1) * 64]
        if not np.array_equal(example_ids.detach().cpu().numpy(), wanted):
            raise ValueError("Optimizer batch source IDs do not match the frozen schedule")
        keys = [source_key(source_content(x, m), self.namespace) for x, m in zip(clean, mask)]
        index = update // CADENCE - 1
        if membership_hash(wanted, keys) != self.batches["rank_membership"][index, rank]:
            raise ValueError("Optimizer batch source serialization differs from the cache")
        mean = float(self.batches["means"][index])
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError("Invalid optimizer batch anchor")
        return mean

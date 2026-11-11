"""One shared, resumable FP32 teacher pass; no student RNG or candidate scoring."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from teacher_qualification.scorer import PrefixFreeScorer, load_teacher
from t5_adaptation.common import (ROOT, append_json, atomic_json, file_hash, init_distributed,
    preparation_lock, rank, read_json, runtime_info, state_hash, world_size)
from t5_adaptation.data import PackedC4
from .anchors import serialize, source_key

SHARD_SIZE = 1024
TOLERANCE = 1e-4


def shard_ranges(plan, common):
    start, end = (0, plan["common_unique"]) if common else (plan["common_unique"], plan["unique_sources"])
    return [(i, min(i + SHARD_SIZE, end)) for i in range(start, end, SHARD_SIZE)]


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("Nonfinite or nonpositive source anchor")
    return {"count": len(values), "mean": float(values.mean(dtype=np.float64)),
            "sample_sd": float(values.std(ddof=1)), "se": float(values.std(ddof=1) / len(values)**.5),
            "quantiles": dict(zip(("0", ".01", ".25", ".5", ".75", ".99", "1"),
                                  np.quantile(values, [0, .01, .25, .5, .75, .99, 1]).tolist()))}


def read_shard(root, start, end, plan_hash):
    path = root / "shards" / f"{start:08d}-{end:08d}.npz"
    meta = read_json(path.with_suffix(".json"))
    assert meta["plan_sha256"] == plan_hash and meta["sha256"] == file_hash(path)
    payload = np.load(path, allow_pickle=False)
    assert np.array_equal(payload["indices"], np.arange(start, end))
    scores = payload["scores"]
    assert len(scores) == end - start and np.isfinite(scores).all() and (scores > 0).all()
    return scores


def finalize(root, plan, common):
    plan_hash = file_hash(root / "plan.json")
    end = plan["common_unique"] if common else plan["unique_sources"]
    scores = np.empty(end, dtype=np.float64)
    ranges = shard_ranges(plan, True) + ([] if common else shard_ranges(plan, False))
    for start, stop in ranges:
        scores[start:stop] = read_shard(root, start, stop, plan_hash)
    visits = np.load(root / "visits.npz", allow_pickle=False)
    if common:
        for name in ("corpus", "diagnostic"):
            values = scores[visits[name]]
            record = {"plan_sha256": plan_hash, "subset_sha256": file_hash(root / "corpus_subset.json") if name == "corpus" else None,
                "unique_indices": visits[name].tolist(), "scores": values.tolist(), **summarize(values),
                "arithmetic": "FP64 arithmetic mean of per-sequence FP32 NLLs",
                "scope": "training subset" if name == "corpus" else "fixed held-out 512-source diagnostic minibatch",
                "frozen_before_production": True}
            path = root / f"{name}.json"
            if path.exists():
                assert read_json(path) == record
            else:
                atomic_json(path, record)
    else:
        batch_scores = scores[visits["batches"]]
        means = batch_scores.mean(axis=1, dtype=np.float64)
        assert batch_scores.shape == (4768, 512) and (means > 0).all()
        np.savez(root / "batch_means.npz", means=means, rank_membership=visits["rank_membership"],
                 global_membership=visits["global_membership"])
        atomic_json(root / "batch_means.json", {"plan_sha256": plan_hash, "state": "completed",
            "updates": 4768, "source_visits": int(batch_scores.size), "unique_sources": plan["unique_sources"],
            "scope": "all 512 clean sources at each scheduled optimizer update; no candidate scores",
            "arrays_sha256": file_hash(root / "batch_means.npz"), "mean_summary": summarize(means),
            "shards": {f"{a:08d}-{b:08d}": file_hash(root / "shards" / f"{a:08d}-{b:08d}.json") for a, b in ranges}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--shared", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    root, shared = Path(args.root), Path(args.shared)
    assert os.environ.get("GUIDANCE_ACCOUNT") == "snow.research.er"
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    device = init_distributed()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert world_size() == torch.cuda.device_count() == 8
    assert all("H100" in torch.cuda.get_device_name(i) for i in range(8))
    plan = read_json(root / "plan.json")
    plan_hash = file_hash(root / "plan.json")
    for name, digest in plan["files"].items():
        assert file_hash(root / name) == digest
    for name, digest in plan["contracts"].items():
        assert file_hash(ROOT / name) == digest
    for split, digest in plan["data_manifests"].items():
        assert file_hash(shared / f"c4/{split}/manifest.json") == digest
    data = {0: PackedC4(shared / "c4/train", source_length=568),
            1: PackedC4(shared / "c4/validation", source_length=568)}
    sources = np.load(root / "sources.npz", allow_pickle=False)
    rows, splits, keys = sources["rows"], sources["splits"], sources["keys"]
    def source(index):
        ids = serialize(data[int(splits[index])][int(rows[index])]["input_ids"])
        assert source_key(ids, plan["namespace"]) == bytes(keys[index])
        return ids
    scorer = PrefixFreeScorer(load_teacher(Path(args.teacher), device, torch.float32), 32100)
    before = state_hash(scorer.model.state_dict()) if rank() == 0 else None
    versions = {n: p._version for n, p in scorer.model.named_parameters()}
    # Validate the actual production scoring batch and ragged padding against
    # direct one-example FP32 scoring, using the retained qualification tolerance.
    fixture = [source(rank() * args.batch_size + j) for j in range(args.batch_size)]
    singles = torch.stack([scorer.score_ids([s]).nll[0] for s in fixture])
    batched = scorer.score_ids(fixture).nll
    padded = scorer.score_ids(fixture, pad_to=576).nll
    batch_error = (singles - batched).abs().max().item()
    padding_error = (singles - padded).abs().max().item()
    atomic_json(root / f"batch-qualification-rank{rank()}.json", {"batch_size": args.batch_size,
        "batch_error": batch_error, "padding_error": padding_error, "tolerance": TOLERANCE,
        "plan_sha256": plan_hash, "passed": max(batch_error, padding_error) <= TOLERANCE})
    assert max(batch_error, padding_error) <= TOLERANCE
    (root / "shards").mkdir(exist_ok=True)
    invocation = f"{time.time_ns()}-rank{rank()}"
    atomic_json(root / f"runtime-{invocation}.json", runtime_info())
    append_json(root / f"compute-rank{rank()}.jsonl", {"invocation": invocation, "stage": "batch_qualification",
        "teacher_tokens": 3 * sum(map(len, fixture)), "scored_sequences": 3 * len(fixture),
        "scorer_forward_calls": len(fixture) + 2, "shared_cost": True})
    began = time.monotonic()
    for common in (True, False):
        for ordinal, (start, end) in enumerate(shard_ranges(plan, common)):
            if ordinal % world_size() != rank():
                continue
            path = root / "shards" / f"{start:08d}-{end:08d}.npz"
            with preparation_lock(path.with_suffix(".lock")):
                if path.with_suffix(".json").exists():
                    read_shard(root, start, end, plan_hash)
                    continue
                shard_start, values, tokens = time.monotonic(), [], 0
                for offset in range(start, end, args.batch_size):
                    sequences = [source(i) for i in range(offset, min(offset + args.batch_size, end))]
                    values.extend(scorer.score_ids(sequences).nll.cpu().tolist())
                    tokens += sum(map(len, sequences))
                    atomic_json(root / f"inflight-{invocation}.json", {"invocation": invocation,
                        "shard": path.name, "completed_sequences": len(values), "teacher_tokens": tokens,
                        "wall_seconds": time.monotonic() - shard_start, "state": "scoring"})
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, indices=np.arange(start, end), scores=np.array(values, dtype=np.float32))
                os.replace(tmp, path)
                elapsed = time.monotonic() - shard_start
                atomic_json(path.with_suffix(".json"), {"plan_sha256": plan_hash, "sha256": file_hash(path),
                    "start": start, "end": end, "teacher_tokens": tokens, "cache_misses": end - start,
                    "scoring_batch_size": args.batch_size, "wall_seconds": elapsed, "rank": rank(),
                    "invocation": invocation, "completed_utc": datetime.now(timezone.utc).isoformat()})
                append_json(root / f"compute-rank{rank()}.jsonl", {"invocation": invocation, "shard": path.name,
                    "teacher_tokens": tokens, "cache_misses": end - start, "wall_seconds": elapsed,
                    "nested_active_gpu_hours": elapsed / 3600, "peak_bytes": torch.cuda.max_memory_allocated()})
                print({"rank": rank(), "end": end, "total": plan["unique_sources"], "seconds": elapsed}, flush=True)
        dist.barrier()
        if rank() == 0:
            finalize(root, plan, common)
        dist.barrier()
    assert all(p.grad is None and not p.requires_grad and p._version == versions[n] for n, p in scorer.model.named_parameters())
    if rank() == 0:
        after = state_hash(scorer.model.state_dict())
        assert before == after
        atomic_json(root / "completed.json", {"state": "completed", "plan_sha256": plan_hash,
            "teacher_state_hash_before": before, "teacher_state_hash_after": after,
            "invocation_wall_seconds": time.monotonic() - began,
            "batch_means_sha256": file_hash(root / "batch_means.json")})
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Read-only checks for shared anchors and their observed scoring work."""
import json
from pathlib import Path
import random

import numpy as np

from t5_adaptation.common import file_hash, read_json
from t5_adaptation.data import PackedC4
from .anchors import (CORPUS_COUNT, CORPUS_SEED, PREFIX, membership_hash,
                      scheduled_rows, serialize, source_key)
from .score_anchors import read_shard, shard_ranges, summarize


def source_scoring(root, shared, complete=False):
    root = Path(root)
    plan = read_json(root / "plan.json")
    plan_hash = file_hash(root / "plan.json")
    for name, digest in plan["files"].items():
        assert file_hash(root / name) == digest
    subset = read_json(root / "corpus_subset.json")
    assert subset["split"] == "train" and subset["prefix_examples"] == PREFIX
    assert subset["seed"] == CORPUS_SEED and subset["count"] == CORPUS_COUNT
    assert subset["ids"] == random.Random(CORPUS_SEED).sample(range(PREFIX), CORPUS_COUNT)
    assert len(set(subset["ids"])) == CORPUS_COUNT
    sources = np.load(root / "sources.npz", allow_pickle=False)
    visits = np.load(root / "visits.npz", allow_pickle=False)
    source_keys, source_lengths = sources["keys"], sources["lengths"]
    data = PackedC4(shared / "c4/train", source_length=568)
    assert file_hash(shared / "c4/train/manifest.json") == subset["data_manifest_sha256"]
    for row, unique in zip(subset["ids"], visits["corpus"]):
        assert source_key(serialize(data[row]["input_ids"]), plan["namespace"]) == bytes(source_keys[unique])
    result = {"plan_sha256": plan_hash, "subset_frozen": True, "training_only_corpus": True,
        "source_visits": plan["source_visits"], "unique_sources": plan["unique_sources"],
        "ratio_source_visits": plan["ratio_source_visits"], "ratio_cache_shared_by_two_arms": True}
    scores = np.full(plan["unique_sources"], np.nan, dtype=np.float64)
    records = []
    for start, stop in shard_ranges(plan, True) + shard_ranges(plan, False):
        path = root / "shards" / f"{start:08d}-{stop:08d}.json"
        if not path.exists():
            assert not complete, f"Missing source-score shard {path}"
            continue
        meta = read_json(path)
        assert meta["cache_misses"] == stop-start
        assert meta["teacher_tokens"] == int(source_lengths[start:stop].sum())
        scores[start:stop] = read_shard(root, start, stop, plan_hash)
        records.append(meta)
    result.update(completed_shards=len(records), completed_unique_sources=int(np.isfinite(scores).sum()),
                  unique_scored_content_tokens=sum(r["teacher_tokens"] for r in records))
    for name in ("corpus", "diagnostic"):
        path = root / f"{name}.json"
        if not path.exists():
            assert not complete
            continue
        stored = read_json(path)
        expected = scores[visits[name]]
        assert stored["plan_sha256"] == plan_hash and np.array_equal(expected, stored["scores"])
        for key, value in summarize(expected).items():
            assert stored[key] == value
        result[name] = {"path": str(path), "sha256": file_hash(path), **summarize(expected)}
    qualifications = [read_json(p) for p in sorted(root.glob("batch-qualification-rank*.json"))]
    assert all(q["passed"] and max(q["batch_error"], q["padding_error"]) <= 1e-4 for q in qualifications)
    result["batch_qualifications"] = qualifications
    if (root / "completed.json").exists():
        done = read_json(root / "completed.json")
        assert done["state"] == "completed" and done["plan_sha256"] == plan_hash
        assert done["teacher_state_hash_before"] == done["teacher_state_hash_after"]
        assert done["batch_means_sha256"] == file_hash(root / "batch_means.json")
        assert len(qualifications) == 8 and np.isfinite(scores).all()
        batches = visits["batches"]
        assert batches.shape == (4768, 512) and batches.size == 2441216
        cached = np.load(root / "batch_means.npz", allow_pickle=False)
        meta = read_json(root / "batch_means.json")
        assert file_hash(root / "batch_means.npz") == meta["arrays_sha256"]
        rebuilt = scores[batches].mean(axis=1, dtype=np.float64)
        assert np.array_equal(rebuilt, cached["means"])
        for i, indices in enumerate(batches):
            row_ids = scheduled_rows(8 * (i+1))
            keys = source_keys[indices]
            assert membership_hash(row_ids, keys) == cached["global_membership"][i]
            for worker in range(8):
                sl = slice(worker*64, (worker+1)*64)
                assert membership_hash(row_ids[sl], keys[sl]) == cached["rank_membership"][i, worker]
        result.update(state="completed", all_batch_means_reconstructed=True,
                      batch_mean_summary=summarize(rebuilt), teacher_unchanged=True)
    else:
        assert not complete, "Source-score cache is unfinished"
        result["state"] = "incomplete"
    # Use one event per committed shard/invocation. Preserve observed partial
    # work from interrupted invocations separately from reusable cache entries.
    events = {}
    qualification_events = []
    for path in root.glob("compute-rank*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "shard" in row:
                events[row["invocation"], row["shard"]] = row
            else:
                qualification_events.append(row)
    for meta in records:
        key = (meta["invocation"], f"{meta['start']:08d}-{meta['end']:08d}.npz")
        events.setdefault(key, {"invocation": key[0], "shard": key[1],
            "teacher_tokens": meta["teacher_tokens"], "cache_misses": meta["cache_misses"],
            "wall_seconds": meta["wall_seconds"], "recovered_from_committed_shard": True})
    partial = []
    for path in root.glob("inflight-*.json"):
        row = read_json(path)
        if (row["invocation"], row["shard"]) not in events:
            partial.append(row)
    work = [*qualification_events, *events.values(), *partial]
    result["observed_teacher_tokens_including_qualification_and_partial_work"] = sum(r["teacher_tokens"] for r in work)
    result["observed_scored_sequences_including_repeated_work"] = sum(
        r.get("scored_sequences", r.get("cache_misses", r.get("completed_sequences", 0))) for r in work)
    result["partial_shards"] = partial
    result["token_accounting_scope"] = "Recorded completed forwards; a preemption between forward completion and the next atomic progress write can leave up to one batch unrecorded per interrupted rank. Allocation GPU-hours remain fully counted."
    return result, work

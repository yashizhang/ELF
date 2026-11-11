"""Freeze training IDs, then index exactly the required source visits."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import time

import numpy as np

from t5_adaptation.common import ROOT, atomic_json, file_hash, object_hash, preparation_lock, read_json
from t5_adaptation.data import PackedC4
from .anchors import (CADENCE, CORPUS_COUNT, CORPUS_SEED, GLOBAL_BATCH, PREFIX, UPDATES,
                      membership_hash, scheduled_rows, serialize, source_key)


def prepare(root, shared):
    root.mkdir(parents=True, exist_ok=True)
    with preparation_lock(root / "prepare.lock"):
        if (root / "plan.json").exists():
            plan = read_json(root / "plan.json")
            for name, digest in plan["files"].items():
                assert file_hash(root / name) == digest
            return plan
        contracts = {name: file_hash(ROOT / name) for name in (
            "equal_length/teacher_contract.json", "teacher_qualification/scorer.py",
            "equal_length/objective.py", "method_b_losses/anchors.py")}
        namespace = object_hash({"contracts": contracts, "serialization": "source_content; little-endian uint16; exact IDs",
            "teacher_precision": "original FP32", "context": [1], "softmax_rows": 32128})
        sources = {split: PackedC4(shared / f"c4/{split}", source_length=568) for split in ("train", "validation")}
        assert len(sources["train"]) == PREFIX
        subset = {"seed": CORPUS_SEED, "count": CORPUS_COUNT, "split": "train", "prefix_examples": PREFIX,
            "sampling": "Python Random(314159).sample(range(19531264),4096); uniform without replacement",
            "ids": random.Random(CORPUS_SEED).sample(range(PREFIX), CORPUS_COUNT),
            "data_manifest_sha256": file_hash(shared / "c4/train/manifest.json")}
        subset_path = root / "corpus_subset.json"
        if subset_path.exists():
            assert read_json(subset_path) == subset
        else:
            atomic_json(subset_path, subset)  # Must exist before any source scoring.
        maximum = CORPUS_COUNT + 512 + (UPDATES // CADENCE) * GLOBAL_BATCH
        first_rows = np.empty(maximum, dtype=np.int64)
        splits = np.empty(maximum, dtype=np.uint8)
        lengths = np.empty(maximum, dtype=np.uint16)
        keys = np.empty((maximum, 32), dtype=np.uint8)
        seen = {}

        def index(split, row_id):
            ids = serialize(sources[split][int(row_id)]["input_ids"])
            key = source_key(ids, namespace)
            found = seen.get(key)
            if found is not None:
                previous_split = "validation" if splits[found] else "train"
                previous = serialize(sources[previous_split][int(first_rows[found])]["input_ids"])
                assert ids == previous, "Hash collision; exact IDs must agree for cache reuse"
                return found, key
            found = len(seen)
            seen[key] = found
            first_rows[found], splits[found], lengths[found] = row_id, split == "validation", len(ids)
            keys[found] = np.frombuffer(key, dtype=np.uint8)
            return found, key

        corpus = np.array([index("train", i)[0] for i in subset["ids"]], dtype=np.int32)
        diagnostic = np.array([index("validation", i)[0] for i in range(512)], dtype=np.int32)
        common_unique = len(seen)
        visits = np.empty((UPDATES // CADENCE, GLOBAL_BATCH), dtype=np.int32)
        membership = np.empty((UPDATES // CADENCE, 8), dtype="U64")
        global_membership = np.empty(UPDATES // CADENCE, dtype="U64")
        began = time.monotonic()
        for i, update in enumerate(range(CADENCE, UPDATES + 1, CADENCE)):
            rows = scheduled_rows(update)
            records = [index("train", row) for row in rows]
            visits[i] = [r[0] for r in records]
            row_keys = [r[1] for r in records]
            global_membership[i] = membership_hash(rows, row_keys)
            for rank in range(8):
                sl = slice(rank * 64, (rank + 1) * 64)
                membership[i, rank] = membership_hash(rows[sl], row_keys[sl])
            if i % 128 == 0:
                atomic_json(root / "index_status.json", {"state": "indexing", "batches": i + 1,
                    "total_batches": len(visits), "unique_sources": len(seen), "wall_seconds": time.monotonic() - began})
                print({"indexed_batches": i + 1, "unique_sources": len(seen)}, flush=True)
        unique = len(seen)
        np.savez(root / "sources.npz", rows=first_rows[:unique], splits=splits[:unique],
                 keys=keys[:unique], lengths=lengths[:unique])
        np.savez(root / "visits.npz", corpus=corpus, diagnostic=diagnostic, batches=visits,
                 rank_membership=membership, global_membership=global_membership)
        plan = {"version": 1, "state": "frozen", "namespace": namespace, "contracts": contracts,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "common_unique": common_unique,
            "unique_sources": unique, "source_visits": maximum, "ratio_source_visits": int(visits.size),
            "ratio_updates": len(visits), "corpus_count": CORPUS_COUNT, "diagnostic_count": 512,
            "diagnostic_scope": "fixed validation rows 0..511, containing retained parents 0..15; never corpus calibration",
            "updates": UPDATES, "cadence": CADENCE, "global_batch": GLOBAL_BATCH,
            "update_index": "one-based u; rows [(u-1)*512,u*512); u%8==0",
            "files": {name: file_hash(root / name) for name in ("sources.npz", "visits.npz", "corpus_subset.json")},
            "data_manifests": {split: file_hash(shared / f"c4/{split}/manifest.json") for split in sources},
            "preparation_wall_seconds": time.monotonic() - began}
        atomic_json(root / "plan.json", plan)
        print({"state": "frozen", "unique_sources": unique, "source_visits": maximum}, flush=True)
        return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    args = parser.parse_args()
    prepare(Path(args.root).resolve(), Path(args.shared).resolve())

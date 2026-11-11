"""Replay selected source lengths without rerunning a model or allocating GPUs.

The training parent draw uses a fresh CUDA generator for one scalar randint(64).
The installed ATen CUDA DistributionTemplates.h initializes Philox with thread
index 0 and offset 0, takes curand4(...).x, then applies uint32 % 64. The integer
rounds below match ATen's PhiloxRNGEngine.h and are verified against the complete
source IDs in the hash-pinned, actual CUDA smoke before auditing production.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from t5_adaptation.common import ROOT, file_hash
from t5_adaptation.data import PackedC4
from .objective import ARMS, source_content, stream_seed


def parent_index(update, worker):
    seed = stream_seed(update, "parent", worker=worker)
    mask = 2**32 - 1
    key0, key1 = seed & mask, seed >> 32
    x, y, z, w = 0, 0, 0, 0
    for _ in range(10):
        product0, product1 = 0xD2511F53 * x, 0xCD9E8D57 * z
        x, y, z, w = (product1 >> 32) ^ y ^ key0, product1 & mask, (product0 >> 32) ^ w ^ key1, product0 & mask
        key0, key1 = (key0 + 0x9E3779B9) & mask, (key1 + 0xBB67AE85) & mask
    return x % 64


def selected_source(data, update, worker):
    parent = parent_index(update, worker)
    example_id = (update - 1) * 512 + worker * 64 + parent
    raw = data[example_id]["input_ids"]
    assert len(raw) == 568
    clean = torch.tensor([*raw.tolist(), 1], dtype=torch.long)
    ids = source_content(clean, torch.ones_like(clean))
    row = {"update": update, "rank": worker, "parent_in_rank_batch": parent,
        "source_example_id": example_id, "source_token_offset": example_id * 568,
        "source_window_positions": 568, "encoder_positions": 569, "scored_content_length": len(ids),
        "packed_eos_positions": np.flatnonzero(raw == 1).tolist(),
        "packed_pad_positions": np.flatnonzero(raw == 0).tolist(),
        "unk_positions_retained_as_content": np.flatnonzero(raw == 2).tolist(),
        "sentinel_positions_retained_by_qualified_source_mask": np.flatnonzero(raw >= 32000).tolist(),
        "appended_encoder_eos_position": 568,
        "source_window_u16le_sha256": hashlib.sha256(raw.astype("<u2").tobytes()).hexdigest(),
        "source_content_u16le_sha256": hashlib.sha256(np.asarray(ids, dtype="<u2").tobytes()).hexdigest()}
    return row, ids


def audit_selected_lengths(shared, smoke, updates, *, arms=ARMS):
    data = PackedC4(shared / "c4/train")
    checked, cache = 0, {}
    # This report embeds the original per-rank source and generated IDs. Its
    # SHA is pinned by the separate qualification decision; no new GPU test.
    for worker in smoke["workers"]:
        for arm in arms:
            for draw in worker["arms"][arm]["updates"]:
                if not draw.get("auxiliary_update", draw.get("auxiliary", False)):
                    continue
                row, ids = selected_source(data, draw["step"], worker["rank"])
                assert ids == draw["source_content_ids"]
                assert len(ids) == draw.get("actual_length", len(draw["source_content_ids"]))
                assert all(len(candidate) == len(ids) for candidate in draw["candidate_ids"])
                cache[draw["step"], worker["rank"]] = row
                checked += 1
    assert checked == len(arms) * 8 * 2
    rows, summaries = [], []
    for arm in arms:
        group = sorted((r for r in updates if r["arm"] == arm), key=lambda r: r["updates"])
        assert [r["updates"] for r in group] == list(range(1, len(group) + 1))
        decisions, selected = 0, []
        copies = 2 if arm.endswith("C") else 1
        for update in group:
            step = update["updates"]
            if step % 8 == 0:
                parents = []
                for worker in range(8):
                    if (step, worker) not in cache:
                        cache[step, worker] = selected_source(data, step, worker)[0]
                    row = cache[step, worker]
                    parents.append(row)
                    selected.append(row["scored_content_length"])
                    rows.append({"arm": arm, **row,
                        "candidate_lengths_enforced_by_runtime": [row["scored_content_length"]] * copies})
                lengths = sum(row["scored_content_length"] for row in parents)
                assert lengths / 8 == update["content_length"], (arm, step)
                decisions += lengths * copies
            assert decisions == update["policy_decoder_steps"], (arm, step)
            assert len(selected) == update["auxiliary_encoder_sequences"]
            assert len(selected) * copies == update["policy_sequences"]
        summaries.append({"arm": arm, "checked_updates": len(group), "selected_training_parents": len(selected),
            "candidate_sequences": len(selected) * copies, "matched_policy_decisions": decisions,
            "minimum_content_length": min(selected) if selected else None,
            "maximum_content_length": max(selected) if selected else None,
            "mean_content_length": sum(selected) / len(selected) if selected else None})
    installed = Path("/home/toolkit/ELF/.venv-gpu/lib/python3.11/site-packages/torch")
    paths = [ROOT / "equal_length/lengths.py", ROOT / "equal_length/objective.py",
        ROOT / "src/t5_adaptation/data.py", ROOT / "src/t5_adaptation/corruption.py",
        ROOT / "teacher_qualification/scorer.py", installed / "version.py",
        *(installed / "include/ATen" / name for name in
          ("native/cuda/DistributionTemplates.h", "core/TransformationHelper.h", "core/PhiloxRNGEngine.h"))]
    audit = {"status": "passed", "saved_smoke_source_and_candidate_cases": checked, "unique_smoke_parent_draws": 16,
        "source_manifest_sha256": file_hash(shared / "c4/train/manifest.json"),
        "source_data_content_hash": data.manifest["content_hash"],
        "implementation_and_installed_generator_sources": {str(p): file_hash(p) for p in paths},
        "arms": summaries,
        "scope": "Source lengths reconstructed from immutable data and exact parent streams for retained completed training updates. Aggregate runtime lengths, decoder decisions and sequence counters must agree. Full generated token identities are retained for smoke/held-out diagnostics only; this table does not reconstruct production token identities.",
        "candidate_length_evidence": "The executed decoder makes exactly L content decisions and assert_pair checks equality at every teacher scoring boundary. The recorded candidate lengths are enforced by that runtime contract and checked here against aggregate logs.",
        "boundaries": "All 569 encoder positions are attended, including packed specials and appended EOS. Only PAD/EOS are removed by the qualified source content mask. Candidate generation excludes every tokenizer special and unusable vocabulary row. Deterministic termination is unscored.",
        "repeated_views": "Component-gradient diagnostics replay the same parents at every 1000th update. Those extra views and retry calls are accounted separately in scorer_counts, not as additional distinct parents here."}
    return rows, summaries, audit

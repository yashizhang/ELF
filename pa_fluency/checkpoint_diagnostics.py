"""Native-length held-out diagnostics from the exact retained milestone weights."""
import argparse
import gc
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, T5ForConditionalGeneration

from t5_adaptation.common import (ROOT, atomic_json, file_hash, init_distributed, load_config, rank,
    read_json, seed_all, state_hash, world_size)
from .diagnostics import diagnose
from .objective import ARMS, FluencyObjective
from .scorer import FrozenScorer


MILESTONES = (3815, 11445, 38147)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--shared", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    shared, root = Path(args.shared), Path(args.root)
    device = init_distributed()
    assert world_size() == torch.cuda.device_count() == 8
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    out = root / args.arm / "native568"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / f"pa_fluency/configs/{args.arm.lower()}.yml")
    norm = read_json(shared / "c4_normalization.json")
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    medium = FrozenScorer.load(root / "teacher", device)
    protocol_hash = file_hash(ROOT / "pa_fluency/native-diagnostic-protocol.json")
    protocol = read_json(ROOT / "pa_fluency/native-diagnostic-protocol.json")
    assert file_hash(shared / "c4/validation/manifest.json") == protocol["source_manifest_sha256"]
    assert protocol["updates"] == [0, *MILESTONES] and protocol["source_length"] == 568
    assert read_json(root / "teacher/manifest.json")["source"] == protocol["teacher"]
    assert read_json(shared / "evaluator/manifest.json")["source"] == protocol["evaluation_checkpoint"]
    for step in (0, *MILESTONES):
        path = root / args.arm / "adaptation" / f"milestone-{step:06d}.pt"
        provenance = {"arm": args.arm, "update": step, "original_t5": read_json(shared / "t5/manifest.json")["content_hash"],
            "checkpoint_sha256": read_json(path.with_suffix(".json"))["sha256"] if step else None,
            "protocol_sha256": protocol_hash, "source_length": 568, "training_updates_performed": 0}
        destination = out / f"diagnostics-{step:06d}.json"
        if destination.exists():
            stored = read_json(destination)
            if "provenance" in stored:
                assert {k: stored["provenance"][k] for k in provenance} == provenance
                continue
            # A process may have stopped between writing the diagnostic and
            # attaching its verified model identity. Recompute that view.
        seed_all(42)
        model = T5ForConditionalGeneration.from_pretrained(shared / "t5")
        objective = FluencyObjective(model, tokenizer, args.arm, norm["mean"], norm["std"],
            **{k: cfg[k] for k in ("sigma", "alpha", "fluency_lambda", "cadence", "delta")})
        if step:
            payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            assert payload["identity"]["config"] == cfg and payload["counters"]["updates"] == step
            objective.load_state_dict(payload["model"], strict=True)
            del payload
        before = state_hash(objective.state_dict())
        objective.to(device).eval().requires_grad_(False)
        result = diagnose(objective, shared, root / "teacher", cfg, device, out, step, medium, source_length=568)
        assert state_hash(objective.state_dict()) == before and all(p.grad is None for p in objective.parameters())
        if rank() == 0:
            result["provenance"] = provenance | {"model_state_hash": before}
            atomic_json(destination, result)
        dist.barrier()
        del objective, model, result
        gc.collect()
        torch.cuda.empty_cache()
    if rank() == 0:
        atomic_json(out / "completed.json", {"state": "completed", "arm": args.arm, "updates": [0, *MILESTONES],
            "source_length": 568, "protocol_sha256": protocol_hash, "training_updates_performed": 0,
            "files": {str(step): file_hash(out / f"diagnostics-{step:06d}.json") for step in (0, *MILESTONES)}})
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

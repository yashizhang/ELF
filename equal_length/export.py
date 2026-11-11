"""Reuse the original encoder exporter; final budget is mandatory for ELF."""
import argparse
import os
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from t5_adaptation.common import atomic_json, directory_manifest, file_hash, read_json, state_hash
from t5_adaptation.data import PackedC4
from t5_adaptation.export import export_encoder, verify_reload
from .objective import FluencyObjective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--shared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--diagnostic", action="store_true", help="Intermediate readout only; never an ELF input")
    args = parser.parse_args()
    out, shared = Path(args.output), Path(args.shared)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    identity, counters = payload["identity"], payload["counters"]
    assert not identity["smoke"]
    if not args.diagnostic:
        assert payload["final"] and counters["updates"] == 38147 and counters["nominal_positions"] == 10_000_007_168
    provenance = {"source_checkpoint_sha256": file_hash(args.checkpoint), "identity": identity,
        "counters": counters, "raw_outputs": True, "diagnostic_only": args.diagnostic}
    if (out / "manifest.json").exists():
        manifest = read_json(out / "manifest.json")
        assert manifest["provenance"] == provenance and directory_manifest(out)["content_hash"] == manifest["content_hash"]
        return
    model = T5ForConditionalGeneration.from_pretrained(shared / "t5")
    tokenizer = AutoTokenizer.from_pretrained(shared / "t5")
    norm, cfg = read_json(shared / "c4_normalization.json"), identity["config"]
    objective = FluencyObjective(model, tokenizer, "T5-11B-B" if "loss_id" in cfg else cfg["arm"], norm["mean"], norm["std"],
        **{k: cfg[k] for k in ("fluency_lambda", "cadence")})
    objective.load_state_dict(payload["model"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    objective.to(device).eval()
    del payload
    temp = out.with_name(out.name + ".incomplete")
    temp.mkdir(parents=True, exist_ok=True)
    exported = export_encoder(objective, tokenizer, temp)
    # Preserve tokenizer assets byte-for-byte, including metadata serialized by
    # the pinned upstream revision rather than locally rewritten load paths.
    for name in read_json(shared / "t5/manifest.json")["files"]:
        if name.startswith("tokenizer") or name in ("spiece.model", "special_tokens_map.json", "added_tokens.json"):
            shutil.copyfile(shared / "t5" / name, temp / name)
    data = PackedC4(shared / "c4/train", count=2)
    ids = torch.tensor([list(data[i]["input_ids"]) + [tokenizer.eos_token_id] for i in range(2)], device=device)
    reload = verify_reload(objective, temp, ids, torch.ones_like(ids), device)
    digest = state_hash(exported.state_dict())
    assert digest != norm["model_state_hash"]
    manifest = directory_manifest(temp) | {"provenance": provenance, "reload_check": reload,
        "state_hash": digest, "original_state_hash": norm["model_state_hash"]}
    assert all(file_hash(temp / f) == file_hash(shared / "t5" / f) for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model") if (temp / f).exists() and (shared / "t5" / f).exists())
    atomic_json(temp / "manifest.json", manifest)
    os.rename(temp, out)


if __name__ == "__main__":
    main()

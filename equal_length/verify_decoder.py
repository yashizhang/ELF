"""Verify the frozen decoder contract, including explicit alias/value hashes."""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from t5_adaptation.common import ROOT, atomic_json, file_hash, object_hash, read_json, state_hash


def verify(shared):
    contract_path = ROOT / "equal_length/student_decoder_contract.json"
    contract = read_json(contract_path)
    source = shared / "t5"
    manifest = read_json(source / "manifest.json")
    assert manifest["source"] == contract["source"] == {
        "id": "google-t5/t5-small", "revision": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"}
    assert file_hash(source / "manifest.json") == contract["source_manifest_sha256"]
    assert manifest["content_hash"] == contract["source_content_hash"]
    for name, digest in manifest["files"].items():
        assert file_hash(source / name) == digest, name
    assert file_hash(source / "config.json") == contract["config_sha256"]
    tokenizer = AutoTokenizer.from_pretrained(source)
    assert object_hash(tokenizer.get_vocab()) == contract["vocabulary_hash"]
    allowed = [i for i in range(len(tokenizer)) if i not in tokenizer.all_special_ids]
    assert object_hash(allowed) == contract["allowed_ids_hash"]
    model = T5ForConditionalGeneration.from_pretrained(source)
    assert state_hash(model.state_dict()) == contract["initial_full_state_hash"]
    assert all(p.dtype == torch.float32 for p in model.parameters())
    aliases = {"shared.weight": model.shared.weight, "encoder.embed_tokens.weight": model.encoder.embed_tokens.weight,
        "decoder.embed_tokens.weight": model.decoder.embed_tokens.weight, "lm_head.weight": model.lm_head.weight}
    assert all(weight is model.shared.weight for weight in aliases.values())
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    relation = [sorted(aliases)]
    hashes = {name: state_hash({"weight": weight}) for name, weight in aliases.items()}
    assert len(set(hashes.values())) == 1
    architecture = {name: getattr(model.config, name) for name in (
        "d_model", "d_kv", "d_ff", "num_layers", "num_decoder_layers", "num_heads", "dropout_rate",
        "feed_forward_proj", "tie_word_embeddings", "vocab_size", "decoder_start_token_id", "pad_token_id", "eos_token_id")}
    assert architecture["d_model"] == 512 and architecture["num_heads"] == 8
    assert len(model.decoder.block) == architecture["num_decoder_layers"] == 6
    assert architecture["tie_word_embeddings"] and architecture["dropout_rate"] == .1
    assert len(tokenizer) == contract["tokenizer_ids"] == 32100
    assert architecture["vocab_size"] == contract["model_rows"] == 32128
    return {"version": 1, "status": "passed", "contract_sha256": file_hash(contract_path),
        "scope": "Supplementary verification of the already frozen contract; no changed model or execution identity",
        "source": manifest["source"], "source_files_sha256_verified": manifest["files"],
        "initial_full_state_hash": contract["initial_full_state_hash"], "architecture": architecture,
        "architecture_sha256": object_hash(architecture), "vocabulary_sha256": contract["vocabulary_hash"],
        "allowed_ids_sha256": contract["allowed_ids_hash"], "parameter_alias_groups": relation,
        "sharing_relation_sha256": object_hash(relation), "shared_tensor_sha256_by_alias": hashes,
        "shared_tensor_shape": list(model.shared.weight.shape), "actual_parameter_object_identity_verified": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    parser.add_argument("--root", default="/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = verify(Path(args.shared))
    atomic_json(ROOT / "equal_length/decoder_contract_verification.json", result)
    atomic_json(Path(args.root) / "decoder_contract_verification.json", result)
    print({k: result[k] for k in ("status", "contract_sha256", "sharing_relation_sha256")})


if __name__ == "__main__":
    main()

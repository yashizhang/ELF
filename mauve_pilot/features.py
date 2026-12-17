"""Extract official MAUVE terminal GPT-2 features into reusable, indexed arrays."""
import importlib.metadata as metadata
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
from mauve.utils import featurize_tokens_from_model, get_model, get_tokenizer

from common import CFG, OUT, PROTOCOL, checked, digest, load, read_rows, save, save_rows


def tokenize(rows, tokenizer):
    opts = CFG["compute_mauve"]
    cap = opts["max_text_length"]
    tokens, index = [], []
    for row in rows:
        text = row["text"]
        rec = {k: row[k] for k in ("ordinal", "text_sha256", "source_row_id", "inference_seed", "sample_id") if k in row}
        rec.update(nonempty=len(text) > 0, before=None, after=None, feature_row=None, exclusion=None)
        index.append(rec)
        try:
            full = tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False)
            ids = tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=cap, return_tensors="pt")
        except (ValueError, OverflowError) as exc:
            rec["exclusion"] = f"tokenization: {type(exc).__name__}: {exc}"
            continue
        assert ids[0].tolist() == full[:cap]
        rec.update(before=len(full), after=ids.shape[1])
        if "saved_gpt2_before" in row:
            assert (len(full), ids.shape[1]) == (row["saved_gpt2_before"], row["saved_gpt2_after"])
        if not rec["nonempty"]:
            rec["exclusion"] = "empty string"
        elif not ids.numel():
            rec["exclusion"] = "nonempty string encoded to zero tokens"
        else:
            tokens.append((rec, ids))
    return tokens, index


def extract(name, src, model, tokenizer, feature_dir, environment):
    sources = {"corpus_sha256": src["sha256"], "protocol_sha256": digest(PROTOCOL),
               "extractor_sha256": digest(__file__), "environment_sha256": environment}
    data_path = feature_dir / f"{name}.npy"
    index_path = feature_dir / f"{name}.jsonl"
    meta_path = feature_dir / f"{name}.json"
    corpus = OUT / src["file"]
    checked(corpus, src["sha256"])
    if meta_path.exists():
        previous = load(meta_path)
        if previous["binding"] != sources:
            raise ValueError(f"Existing {name} cache has a different provenance")
        checked(data_path, previous["features_sha256"])
        checked(index_path, previous["index_sha256"])
        print(f"Reusing verified {name} cache", flush=True)
        return previous

    rows = read_rows(corpus)
    assert [r["ordinal"] for r in rows] == list(range(src["requested"]))
    tokens, index = tokenize(rows, tokenizer)
    feats = []
    batch = CFG["compute_mauve"]["batch_size"]
    # Each package call spans full batches except the last. Chunking bounds the
    # host result size and provides progress without changing token or batch order.
    for start in range(0, len(tokens), 16 * batch):
        chunk = tokens[start:start + 16 * batch]
        enc = featurize_tokens_from_model(model, [ids for _, ids in chunk], batch, name).numpy()
        assert enc.shape == (len(chunk), model.config.n_embd) and enc.dtype == np.float32
        for (record, _), vec in zip(chunk, enc, strict=True):
            if np.isfinite(vec).all():
                record["feature_row"] = len(feats)
                feats.append(vec)
            else:
                record["exclusion"] = "nonfinite GPT-2 terminal state"
        print(f"{name}: {start + len(chunk)}/{len(tokens)}", flush=True)
    if not feats:
        raise RuntimeError(f"No finite {name} features")
    tmp = data_path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, np.stack(feats), allow_pickle=False)
    tmp.replace(data_path)
    save_rows(index_path, index)
    summary = {"binding": sources, "features": str(data_path.relative_to(OUT)),
               "features_sha256": digest(data_path), "index": str(index_path.relative_to(OUT)),
               "index_sha256": digest(index_path), "dtype": "float32",
               "shape": [len(feats), model.config.n_embd], "requested": len(rows),
               "nonempty": sum(r["nonempty"] for r in index), "featurized": len(feats),
               "exclusions": [r for r in index if r["exclusion"]]}
    save(meta_path, summary)
    return summary


def main():
    assert metadata.version("mauve-text") == CFG["mauve_text_version"]
    manifest = load(OUT / "input_manifest.json")
    assert manifest["protocol_sha256"] == digest(PROTOCOL)
    spec = manifest["feature_model"]
    assert spec["source"] == CFG["feature_model"]
    target = Path(spec["path"])
    for filename, expected in spec["files"].items():
        checked(target / filename, expected)
    # MAUVE 0.4.0 chooses its loader by the substring "gpt2" in the local path.
    alias = OUT / ("gpt2-large-" + spec["source"]["revision"])
    if not alias.exists():
        alias.symlink_to(target, target_is_directory=True)
    assert alias.resolve() == target.resolve()
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision(CFG["featurization"]["matmul_precision"])
    tokenizer = get_tokenizer(str(alias))
    model = get_model(str(alias), tokenizer, device_id=0)
    assert not model.training and next(model.parameters()).is_cuda
    assert next(model.parameters()).dtype == torch.float32 and model.config.n_embd == 1280
    assert tokenizer.truncation_side == "right" and tokenizer.num_special_tokens_to_add(pair=False) == 0
    assert model.config.n_positions == CFG["compute_mauve"]["max_text_length"]
    feature_dir = OUT / "features"
    feature_dir.mkdir(exist_ok=True)
    env = {"python": platform.python_version(), "packages": dict(sorted(
        (d.metadata["Name"], d.version) for d in metadata.distributions() if d.metadata["Name"])),
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
        "gpu_count": torch.cuda.device_count(),
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                          text=True).strip(),
        "matmul_precision": torch.get_float32_matmul_precision(), "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "model_class": type(model).__name__, "training": model.training, "model_dtype": str(model.dtype),
        "model_config": model.config.to_dict(), "attention_implementation": model.config._attn_implementation,
        "feature_model": spec, "tokenizer_class": type(tokenizer).__name__, "tokenizer_adds_special_tokens": 0,
        "special_tokens": tokenizer.special_tokens_map, "padding": "package right-pads with 0, masked from attention",
        "tokenizer_truncation_side": tokenizer.truncation_side,
        "torch_autocast": torch.is_autocast_enabled(), "input_manifest_sha256": digest(OUT / "input_manifest.json"),
        "protocol_sha256": digest(PROTOCOL)}
    save(feature_dir / "environment.json", env)
    env_sha = digest(feature_dir / "environment.json")
    caches = {}
    for name in ["owt", *(s["id"] for s in CFG["settings"])]:
        caches[name] = extract(name, manifest["corpora"][name], model, tokenizer, feature_dir, env_sha)
    save(feature_dir / "manifest.json", {"environment_sha256": env_sha, "corpora": caches})


if __name__ == "__main__":
    main()

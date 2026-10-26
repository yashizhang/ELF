"""Validate retained inputs and fetch only the separately pinned training teacher."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import subprocess

from datasets import load_from_disk

from t5_adaptation.common import ROOT, atomic_json, file_hash, load_config, object_hash, read_json, sources


def prepare_teacher(root):
    from huggingface_hub import snapshot_download
    from t5_adaptation.common import directory_manifest, preparation_lock
    pin = read_json(ROOT / "pa_fluency/teacher.json")
    directory = root / "teacher"
    with preparation_lock(root / "teacher.lock"):
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            snapshot_download(pin["id"], revision=pin["revision"], local_dir=str(directory),
                              allow_patterns=["config.json", "model.safetensors", "tokenizer*", "merges.txt", "vocab.json", "generation_config.json"], max_workers=4)
            atomic_json(manifest_path, directory_manifest(directory) | {"source": pin, "status": "complete"})
        manifest = read_json(manifest_path)
        assert manifest["source"] == pin and manifest["status"] == "complete"
        assert directory_manifest(directory)["content_hash"] == manifest["content_hash"]
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/pa_fluency")
    parser.add_argument("--shared", default="artifacts/shared")
    args = parser.parse_args()
    shared, root = Path(args.shared).resolve(), Path(args.root).resolve()
    pins = sources()
    teacher = prepare_teacher(root)
    report = {"status": "running", "checked_at_utc": datetime.now(timezone.utc).isoformat(), "sources": pins,
              "shared": str(shared), "files": {}, "manifests": {}}
    for name in ("transformers", "lejepa"):
        directory = ROOT / "third_party" / name
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()
        assert commit == pins[name]["commit"]
        assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=directory, text=True).strip()
    for name, relative in (("t5", "t5/manifest.json"), ("evaluator", "evaluator/manifest.json"),
                           ("owt", "owt_manifest.json")):
        manifest = read_json(shared / relative)
        assert manifest["status"] == "complete" and manifest["source"] == pins[name]
        for filename, digest in manifest["files"].items():
            path = shared / name / filename
            assert file_hash(path) == digest, str(path)
        report["manifests"][relative] = file_hash(shared / relative)
        report["files"].update({str(shared / name / f): d for f, d in manifest["files"].items()})
        print(f"Validated {name}: {len(manifest['files'])} files", flush=True)
    for split in ("train", "validation"):
        path = shared / "c4" / split
        manifest = read_json(path / "manifest.json")
        assert manifest["status"] == "complete" and manifest["identity"]["source"] == pins["c4"]
        assert (path / "tokens.u16").stat().st_size == 2 * manifest["tokens"]
        assert file_hash(path / "tokens.u16") == manifest["token_sha256"]
        report["files"][str(path / "tokens.u16")] = manifest["token_sha256"]
        report["manifests"][str(path / "manifest.json")] = file_hash(path / "manifest.json")
        print(f"Validated C4 {split}: {manifest['tokens']} packed positions", flush=True)
    norm = read_json(shared / "c4_normalization.json")
    assert norm["content_hash"] == object_hash({k: v for k, v in norm.items() if k != "content_hash"})
    assert norm["identity"]["encoder_hash"] == read_json(shared / "t5/manifest.json")["content_hash"]
    assert norm["identity"]["data_identity"] == read_json(shared / "c4/train/manifest.json")["identity"]
    assert norm["identity"]["ids"] == list(range(4096)) and norm["identity"]["length"] == 569
    assert math.isfinite(norm["mean"]) and math.isfinite(norm["std"]) and norm["std"] > 0
    report["manifests"]["c4_normalization.json"] = file_hash(shared / "c4_normalization.json")
    data = load_from_disk(str(shared / "owt"))
    assert len(data) == read_json(shared / "owt_manifest.json")["examples"] == 9737184
    report["owt"] = {"examples": len(data), "updates_per_epoch": math.ceil(len(data) / 512),
                     "updates": 5 * math.ceil(len(data) / 512), "padding_repeats_per_epoch": math.ceil(len(data) / 512) * 512 - len(data)}
    assert report["owt"]["updates"] == 95090
    report["resolved_configs"] = {arm: load_config(ROOT / f"pa_fluency/configs/{arm.lower()}.yml")
                                   for arm in ("PA-R", "PA-SG", "PA-E2E")}
    report["original_probe_sha256"] = file_hash(shared / "original_probe.json")
    probe = read_json(shared / "original_probe.json")
    assert probe["status"] == "completed" and probe["identity"]["normalization"] == norm["content_hash"]
    report["teacher"] = teacher
    report["status"] = "passed"
    atomic_json(root / "shared-audit.json", report)
    print({"status": report["status"], "owt": report["owt"]}, flush=True)


if __name__ == "__main__":
    main()

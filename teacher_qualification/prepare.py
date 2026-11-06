"""Pin and verify input artifacts; reuse local models without altering them."""
import argparse
from pathlib import Path
import subprocess
import zipfile

import transformers
from huggingface_hub import snapshot_download, HfApi

from t5_adaptation.common import atomic_json, directory_manifest, file_hash, read_json

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    contract = read_json(HERE / "scorer_contract.json")
    teacher = root / "teacher"
    pin = contract["teacher"]
    if not (teacher / "manifest.json").exists():
        snapshot_download(pin["id"], revision=pin["revision"], local_dir=str(teacher),
            allow_patterns=["config.json", "generation_config.json", "tokenizer*", "spiece.model",
                            "special_tokens_map.json", "pytorch_model.bin", "README.md"], max_workers=2)
        manifest = directory_manifest(teacher)
        info = HfApi().model_info(pin["id"], revision=pin["revision"], files_metadata=True)
        for file in info.siblings:
            if file.lfs and file.rfilename in manifest["files"]:
                assert manifest["files"][file.rfilename] == file.lfs["sha256"]
        atomic_json(teacher / "manifest.json", manifest | {"source": pin, "status": "complete", "hub_lfs_verified": True})
    manifest = read_json(teacher / "manifest.json")
    assert manifest["source"] == pin and manifest["hub_lfs_verified"]
    assert zipfile.is_zipfile(teacher / "pytorch_model.bin"), "Mapped checkpoint loading requires the standard torch ZIP format"
    inputs = {"teacher": {"path": str(teacher), "manifest_sha256": file_hash(teacher / "manifest.json"), **manifest}}
    for key, directory in (("student", root.parent / "shared/t5"), ("reference", root.parent / "pa_fluency/teacher")):
        m = read_json(directory / "manifest.json")
        assert m["source"] == contract[key] and m["status"] == "complete"
        for file, sha in m["files"].items():
            assert file_hash(directory / file) == sha, str(directory / file)
        inputs[key] = {"path": str(directory), "manifest_sha256": file_hash(directory / "manifest.json"), **m}
    library = Path(transformers.__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=library, text=True).strip()
    assert transformers.__version__ == "4.44.2" and commit == "174890280b340b89c5bfa092f6b4fb0e2dc2d7fc"
    inputs["transformers"] = {"version": transformers.__version__, "commit": commit, "path": str(library)}
    inputs["base_commit"] = subprocess.check_output(["git", "rev-parse", "c56ff69"], cwd=HERE, text=True).strip()
    inputs["goal_sha256"] = file_hash(HERE.parent / "GOAL.md")
    inputs["status"] = "verified"
    atomic_json(root / "inputs.json", inputs)
    atomic_json(HERE / "inputs.json", inputs)
    print({"status": "verified", "teacher": pin, "model_sha256": manifest["files"]["pytorch_model.bin"]}, flush=True)


if __name__ == "__main__":
    main()

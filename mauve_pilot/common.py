"""Paths and integrity checks shared by the saved-output MAUVE pilot."""
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ART = PROJECT / "artifacts"
FEW = ART / "elf_pivot_20261116/few_step"
OUT = ART / "mauve_saved_outputs"
PROTOCOL = HERE / "protocol.json"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def effective_packages():
    names = sorted({d.metadata["Name"] for d in metadata.distributions() if d.metadata["Name"]})
    return {name: metadata.version(name) for name in names}


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
    return {"path": str(path), "sha256": actual}


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_text(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(contents, encoding="utf-8")
    tmp.replace(path)


def save(path, data):
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save_rows(path, rows):
    atomic_text(path, "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in rows))


CFG = load(PROTOCOL)


if __name__ == "__main__":
    # Resolve the active distribution on sys.path even when the ELF venv and the pilot overlay contain the same name.
    save(OUT / "features/effective_packages.json", effective_packages())

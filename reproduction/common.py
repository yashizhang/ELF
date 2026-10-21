import hashlib, json, os, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("/home/toolkit/ELF-reproduction-20261021/artifacts/reproduction")
SHARED = Path("/home/toolkit/ELF/artifacts/shared")
UPSTREAM = "b29d8833609e9ab7f67cd9da39435ac5cea04837"
STEPS = 95085
PER_EPOCH = 19017
def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda:f.read(8*1024*1024), b""): h.update(b)
    return h.hexdigest()
def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)
def read_json(path):
    return json.loads(Path(path).read_text())
def tensor_hash(items):
    h = hashlib.sha256()
    for k, t in sorted(items.items()):
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()
def save_torch(path, obj):
    import torch
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+".tmp"); torch.save(obj, tmp); os.replace(tmp,path)

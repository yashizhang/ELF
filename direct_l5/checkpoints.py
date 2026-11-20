"""Verify every committed recovery payload and every native optimizer shard."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from t5_adaptation.common import atomic_json, file_hash, read_json
from .paths import ARMS,ROOT


def main():
    start=time.time()
    files={}
    rows=[]
    for arm in ARMS:
        done=read_json(ROOT/arm/"completed.json")
        for n in (500,1000,1500,2000):
            directory=ROOT/arm/"checkpoints"
            path=directory/f"checkpoint_{n:06d}.json"
            manifest=read_json(path)
            shards=manifest["optimizer_shards"]
            assert manifest["update"]==n and manifest["sampler_cursor"]==512*n and manifest["identity"]==done["identity"] and len(shards)==8
            files[Path(manifest["checkpoint"])]=manifest["sha256"]
            for i,s in enumerate(shards):
                assert f"_rank{i}_" in s["file"]
                files[directory/s["file"]]=s["sha256"]
            rows.append({"arm":arm,"update":n,"manifest":str(path),"sha256":file_hash(path),"EMA":manifest["ema_hash"],
                         "live":manifest["live_hash"],"sampler_cursor":manifest["sampler_cursor"],"optimizer_shards":len(shards)})
    assert len(files)==108
    def verify(pair):
        path,sha=pair
        assert file_hash(path)==sha,path
        return path.stat().st_size
    with ThreadPoolExecutor(max_workers=4) as pool:
        size=sum(pool.map(verify,files.items()))
    atomic_json(ROOT/"CHECKPOINT_AUDIT.json",{"passed":True,"verified_files":len(files),"verified_bytes":size,"milestones":rows,
        "start":start,"end":time.time(),"scope":"All 12 weight payloads and 96 optimizer shards against original committed SHA-256."})
    print(f"Verified {len(files)} checkpoint files, {size:,} bytes.",flush=True)


if __name__=="__main__":
    main()

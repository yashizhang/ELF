"""Cluster the pooled seed outputs against the same 3000 OWT feature rows."""
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import time

import numpy as np

from .quality import ARMS, OUT, historical, name, required_caches
from .paths import MAUVE, ROOT
import score as original


def task(job):
    original.OUT=OUT
    setting,seed,n,p,q,options=job
    path=OUT/"clusters"/f"{setting['id']}_seed{seed}.json"
    if path.exists():
        v=historical.load(path)
        assert (v["setting"],v["clustering_seed"],v["scored_per_distribution"],v["p_features_sha256"],v["q_features_sha256"])==(setting["id"],seed,n,p["features_sha256"],q["features_sha256"])
        return v
    return original.score_pair(job)


def main():
    t0=time.time()
    cfg=historical.CFG
    caches=required_caches()
    n=min(m["featurized"] for m in caches.values())
    counts={}
    for key,m in caches.items():
        index=historical.read_rows(m["index"])
        src=historical.read_rows(m["corpus"])
        assert len(index)==len(src)==m["requested"]==3000
        arr=np.load(m["features"],mmap_mode="r")
        assert arr.shape==(m["featurized"],1280) and arr.dtype==np.float32 and np.isfinite(arr).all()
        assert [r["text_sha256"] for r in src]==[r["text_sha256"] for r in index]
        ok=[r for r in index if r["feature_row"] is not None]
        assert [r["feature_row"] for r in ok]==list(range(m["featurized"]))
        counts[key]={"requested":3000,"nonempty":m["nonempty"],"failed_nonempty":m["nonempty"]-m["featurized"],
                     "featurized":m["featurized"],"balanced_out":len(ok)-n,"scored":n,"excluded_ordinals":[r["ordinal"] for r in index if r["feature_row"] is None]+[r["ordinal"] for r in ok[n:]]}
    historical.save(OUT/"sample_counts.json",counts)
    historical.save(OUT/"features/manifest.json",{"original_config_sha256":historical.digest(MAUVE/"resolved_config.json"),"corpora":caches})
    old=historical.load(MAUVE/"resolved_config.json")
    options=dict(cfg["compute_mauve"],featurize_model_name=str(MAUVE/("gpt2-large-"+cfg["feature_model"]["revision"])))
    assert all(old["compute_mauve_arguments"][k]==v for k,v in options.items())
    jobs=[({"id":name(arm,s)},seed,n,caches["owt"],caches[name(arm,s)],options) for arm in ARMS for s in (4,32) for seed in (0,1,2)]
    with ProcessPoolExecutor(max_workers=min(6,len(os.sched_getaffinity(0)))) as pool: results=list(pool.map(task,jobs))
    rows,curves=[],[]
    for arm in ARMS:
        for steps in (4,32):
            key=name(arm,steps)
            for r in results:
                if r["setting"]!=key: continue
                header={"arm":arm,"steps":steps,"clustering_seed":r["clustering_seed"],"count":n}
                s=r["clustering_seed"]
                baseline={a:next(t["mauve"] for t in results if t["setting"]==name(a,steps) and t["clustering_seed"]==s) for a in ("Control","Base")}
                rows.append(header|{"mauve":r["mauve"],"minus_control":r["mauve"]-baseline["Control"],"minus_base":r["mauve"]-baseline["Base"]})
                for i,(x,y) in enumerate(r["divergence_curve"]): curves.append(header|{"index":i,"x":x,"y":y})
    original.write_csv(ROOT/"mauve.csv",rows)
    original.write_csv(OUT/"divergence_curves.csv",curves)
    historical.save(OUT/"scoring.json",{"original_resolved_config":str(MAUVE/"resolved_config.json"),"options":options,"mauve_text":cfg["mauve_text_version"],
        "balance":"first N successful rows of each of nine corpora, in frozen order","count":n,"clustering_seeds":[0,1,2],"source_code":str(Path(original.__file__).resolve()),
        "code_sha256":historical.digest(original.__file__),"started":t0,"ended":time.time()})


if __name__=="__main__":
    main()

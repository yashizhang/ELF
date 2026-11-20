"""Bind the exact historical reference and pooled generated corpora for MAUVE."""
import sys
from pathlib import Path

from .paths import MAUVE, PROJECT, ROOT
from .evaluation_io import SEEDS, verified

sys.path.insert(0,str(PROJECT/"mauve_pilot"))
import common as historical

OUT=ROOT/"mauve"
ARMS=("Base","Control","V1","V2")


def name(arm,steps): return f"{arm.lower()}_sde{steps}_sc3"


def existing(old_name):
    inputs=historical.load(MAUVE/"input_manifest.json")
    historical.checked(historical.PROTOCOL,inputs["protocol_sha256"])
    meta=historical.load(MAUVE/"features/manifest.json")["corpora"][old_name].copy()
    source=inputs["corpora"][old_name]
    assert meta["binding"]["corpus_sha256"]==source["sha256"] and meta["binding"]["protocol_sha256"]==inputs["protocol_sha256"]
    for field in ("features","index"):
        path=MAUVE/meta[field]
        historical.checked(path,meta[field+"_sha256"])
        meta[field]=str(path)
    path=MAUVE/source["file"]
    historical.checked(path,source["sha256"])
    meta.update(corpus=str(path),reused_from=str(MAUVE/"features/manifest.json"))
    return meta


def corpus(arm,steps):
    key=name(arm,steps)
    rows,sources=[],[]
    for seed in SEEDS:
        metrics,samples,scores=verified(arm,f"SDE-{steps}",seed)
        for s,q in zip(samples,scores):
            text=s["generated"]
            rows.append({"inference_seed":seed,"sample_id":s["id"],"text":text,
                         "saved_gpt2_before":q["gpt2_length_before"],"saved_gpt2_after":q["gpt2_length_after"],
                         "ordinal":len(rows),"text_sha256":historical.text_hash(text)})
        sources.append({"samples":metrics["samples_file"],"scores":metrics["scores_file"],
                        "raw_sha256":metrics["artifact_hashes"],"identity":metrics["identity"]})
    path=OUT/"corpora"/(key+".jsonl")
    historical.save_rows(path,rows)
    return {"file":str(path.relative_to(OUT)),"sha256":historical.digest(path),"requested":len(rows),"sources":sources,
            "arm":arm,"steps":steps}


def required_caches():
    caches={"owt":existing("owt")}
    for arm in ARMS:
        for steps in (4,32):
            key=name(arm,steps)
            m=historical.load(OUT/"features"/(key+".bound.json"))
            for field in ("features","index"): historical.checked(Path(m[field]),m[field+"_sha256"])
            historical.checked(Path(m["corpus"]),m["binding"]["corpus_sha256"])
            caches[key]=m
    return caches

"""Use the previous MAUVE feature extractor without changing its preprocessing."""
import argparse
from importlib import metadata
import os
from pathlib import Path

import torch

from .paths import ACCOUNT, MAUVE
from .quality import ARMS, OUT, corpus, existing, historical, name
import features as original
from mauve.utils import get_model, get_tokenizer


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    args=cli.parse_args()
    assert os.environ["DIRECT_ACCOUNT"]==ACCOUNT and torch.cuda.device_count()==1 and "H100" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    cfg=historical.CFG
    old=historical.load(MAUVE/"features/environment.json")
    inputs=historical.load(MAUVE/"input_manifest.json")
    packages=historical.load(MAUVE/"features/effective_packages.json")
    versions={k:metadata.version(k) for k in ("torch","mauve-text","tokenizers","transformers","numpy","scikit-learn","faiss-cpu")}
    assert all(versions[k]==packages[k] for k in versions)
    spec=inputs["feature_model"]
    assert spec["source"]==cfg["feature_model"]
    for filename,h in spec["files"].items(): historical.checked(Path(spec["path"])/filename,h)
    alias=MAUVE/("gpt2-large-"+spec["source"]["revision"])
    assert alias.resolve()==Path(spec["path"]).resolve()
    original.OUT=OUT
    ref=existing("owt")
    assert historical.digest(original.__file__)==ref["binding"]["extractor_sha256"]
    torch.set_float32_matmul_precision(cfg["featurization"]["matmul_precision"])
    tok=get_tokenizer(str(alias))
    model=get_model(str(alias),tok,device_id=0)
    assert not model.training and model.dtype==torch.float32 and model.config.n_positions==1024
    env={"gpu":torch.cuda.get_device_name(0),"model_class":type(model).__name__,"tokenizer_class":type(tok).__name__,
         "attention_implementation":model.config._attn_implementation,"matmul_precision":torch.get_float32_matmul_precision(),
         "torch_version":torch.__version__,"cuda_runtime":torch.version.cuda,"tf32_matmul":torch.backends.cuda.matmul.allow_tf32,
         "tokenizer_truncation_side":tok.truncation_side,"torch_autocast":torch.is_autocast_enabled()}
    assert all(old[k]==v for k,v in env.items())
    fdir=OUT/"features"
    fdir.mkdir(parents=True,exist_ok=True)
    env.update(versions=versions,original_environment_sha256=historical.digest(MAUVE/"features/environment.json"),
               model_revision=spec["source"],extractor_sha256=ref["binding"]["extractor_sha256"])
    historical.save(fdir/"environment.json",env)
    env_sha=historical.digest(fdir/"environment.json")
    for arm in args.arms:
        for steps in (4,32):
            key=name(arm,steps)
            src=corpus(arm,steps)
            historical.save(OUT/"corpora"/(key+".json"),src)
            if (arm,steps)==("Base",4):
                m=existing("base_sde4_sc3")
                assert src["sha256"]==m["binding"]["corpus_sha256"]
            else:
                m=original.extract(key,src,model,tok,fdir,env_sha).copy()
                m.update(features=str(OUT/m["features"]),index=str(OUT/m["index"]),corpus=str(OUT/src["file"]))
            historical.save(fdir/(key+".bound.json"),m)
            print(f"{arm} SDE-{steps}: {m['featurized']}/{m['requested']} features",flush=True)


if __name__=="__main__":
    main()

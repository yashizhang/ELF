"""Check the actual shortest nonempty OWT source after every cache shard is available."""
import time

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

from method_b_losses.anchors import serialize
from pa_fluency.objective import ordinary_ids
from teacher_qualification.scorer import PrefixFreeScorer, load_teacher, straight_through
from t5_adaptation.common import atomic_json, file_hash, read_json
from .paths import ROOT


def main():
    start=time.time()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    inputs=read_json(ROOT/"INPUTS.json")
    manifest=read_json(ROOT/"anchors/manifest.json")
    path=ROOT/"anchors/batch_scores.npz"
    assert file_hash(path)==manifest["arrays_sha256"]
    ds=load_from_disk(read_json(ROOT/"DATA_PLAN.json")["dataset_path"]).with_format("numpy",columns=["input_ids"])
    with np.load(path,allow_pickle=False) as data:
        lengths,rows,nll=(data[k] for k in ("lengths","rows","nll"))
    shortest=sorted(set(lengths.flatten()))[:2]
    assert shortest[0]==1
    scorer=PrefixFreeScorer(load_teacher(inputs["teacher"]["path"],torch.device("cpu"),torch.float32),32100)
    tok=AutoTokenizer.from_pretrained(inputs["ELF-Base"]["encoder"],local_files_only=True)
    allowed=torch.zeros(32100,dtype=torch.bool)
    allowed[ordinary_ids(tok,32100,"cpu")]=True
    results=[]
    for L in shortest:
        i,j=tuple(np.argwhere(lengths==L)[0])
        row=int(rows[i,j])
        ids=serialize(ds[row]["input_ids"][:1024])
        assert len(ids)==L
        source=scorer.score_ids([ids]).nll.item()
        cache_error=abs(source-float(nll[i,j]))
        assert cache_error<1e-4
        rl=torch.Generator().manual_seed(4201)
        logits=torch.randn(1,int(L),32100,generator=rl,requires_grad=True)
        g=-torch.empty_like(logits).exponential_(generator=torch.Generator().manual_seed(4202)).log()
        y,hard=straight_through(logits,g,allowed)
        mask=torch.ones_like(hard,dtype=torch.bool)
        value=scorer.score_distributions(y,mask)
        hard_score=scorer.score_ids([hard[0].tolist()]).nll.item()
        error=abs(hard_score-value.nll.item())
        target=scorer.reduce(value.logits.detach(),mask,targets=y)
        gt=torch.autograd.grad(target.sum(),logits,retain_graph=True)[0]
        both=torch.autograd.grad(value.nll.sum(),logits)[0]
        prefix=(both-gt).norm().item()
        assert error<1e-4 and gt.norm()>0 and (prefix==0 if L==1 else prefix>0)
        results.append({"length":int(L),"source_row":row,"update":8*(int(i)+1),"source_nll":source,"cache_error":cache_error,
                        "hard_ST_error":error,"target_gradient_norm":gt.norm().item(),"prefix_gradient_norm":prefix})
    assert all(not p.requires_grad and p.grad is None for p in scorer.model.parameters())
    atomic_json(ROOT/"smoke/shortest_sources.json",{"passed":True,"device":"CPU FP32","start":start,"end":time.time(),
        "scope":"Supplement after complete-cache discovery; actual two shortest distinct OWT content lengths; no optimizer or student model",
        "bound_cache_sha256":manifest["arrays_sha256"],"records":results})
    print(results,flush=True)


if __name__=="__main__":
    main()

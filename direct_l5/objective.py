"""Direct ELF L5. Only the auxiliary latent differs between treatments."""
from functools import wraps

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from equal_length.objective import generator, isolated_dropout, source_content, stream_seed
from method_b_losses.losses import fluency_loss
from pa_fluency.objective import ordinary_ids
from posttrain.common import state_hash
from posttrain.native import forward_native
from posttrain.objective import global_token_mean
from posttrain.predce import decoding_logits, select_denoiser_rows
from teacher_qualification.scorer import PrefixFreeScorer, load_teacher, straight_through


def checkpoint_eval_block(forward):
    @wraps(forward)
    def call(*args,**kwargs):
        if torch.is_grad_enabled():
            return checkpoint(forward,*args,use_reentrant=False,**kwargs)
        return forward(*args,**kwargs)
    return call


class Teacher:
    def __init__(self,inputs,device):
        model=load_teacher(inputs["teacher"]["path"],device,torch.float32)
        self.scorer=PrefixFreeScorer(model,32100)
        # The only encoder result used by any source/candidate is already cached.
        # Keep the shared embedding on device when moving the unused encoder blocks.
        model.encoder.block.to("cpu")
        for block in model.decoder.block:
            block.forward=checkpoint_eval_block(block.forward)
        tokenizer=AutoTokenizer.from_pretrained(inputs["ELF-Base"]["encoder"],local_files_only=True)
        allowed=ordinary_ids(tokenizer,32100,device)
        self.allowed=torch.zeros(32100,dtype=torch.bool,device=device)
        self.allowed[allowed]=True
        assert self.allowed.sum().item()==31997 and model.config.vocab_size==32128
        self.versions=[p._version for p in model.parameters()]
        self.verify()
        torch.cuda.empty_cache()

    def verify(self):
        m=self.scorer.model
        assert all(not layer.training for layer in m.modules())
        assert all(p.dtype==torch.float32 and not p.requires_grad and p.grad is None and p._version==v for p,v in zip(m.parameters(),self.versions))


def compute_candidate(elf, cfg, context, selected, teacher, update, arm, capture=False):
    dev=selected.device
    valid=context["valid_mask"][selected].bool()
    if arm=="V1":
        h=context["h_data"][selected]
        noise=torch.randn(h.shape,dtype=h.dtype,device=dev,generator=generator(dev,update,"V1 Gaussian"))
        latent=torch.where(valid.unsqueeze(-1),.95*h+.10*noise,h)
    elif arm=="V2":
        latent=context["h_pred"][selected]
        assert latent.requires_grad
    else:
        raise ValueError(arm)
    with isolated_dropout(dev,stream_seed(update,"auxiliary decoder dropout")):
        logits=decoding_logits(latent,elf,cfg,context["sc_scale"][selected],deterministic=False)
    ids=context["targets"][selected]
    content=valid & ids.ne(0) & ids.ne(1)
    length=len(source_content(ids[0],valid[0]))
    logits=logits[content].unsqueeze(0).float()
    assert logits.shape==(1,length,32100)
    gumbels=-torch.empty_like(logits).exponential_(generator=generator(dev,update,"paired Gumbels")).log()
    y,hard=straight_through(logits,gumbels,teacher.allowed)
    mask=torch.ones_like(hard,dtype=torch.bool)
    assert teacher.allowed[hard].all()
    scored=teacher.scorer.score_distributions(y,mask)
    c=scored.nll[0]
    record={"length":length,"gumbel_sha256_sample":state_hash({"first_last":torch.cat((gumbels[0,0,:64],gumbels[0,-1,-64:]))}),
            "gumbel_seed":stream_seed(update,"paired Gumbels"),"dropout_seed":stream_seed(update,"auxiliary decoder dropout")}
    if capture:
        logits.retain_grad()
        if latent.requires_grad: latent.retain_grad()
    return c,record,{"logits":logits,"latent":latent,"hard":hard,"y":y,"scored":scored} if capture else None


class Joint(torch.nn.Module):
    def __init__(self,elf,cfg,arm):
        super().__init__()
        self.elf,self.cfg,self.arm=elf,cfg,arm
        self.last_context=None

    def forward(self,encoder,batch,branch,auxiliary_generator,update=1,anchor=None,teacher=None,capture=False):
        native,metrics,ctx=forward_native(self.elf,encoder,batch,self.cfg,branch)
        # Per-update paired draw signature includes the whole mode/time/SC vector and sampled noise coordinates.
        digest=state_hash({k:ctx[k] for k in ("branch","t","sc_scale","self_cond_mask") if ctx[k] is not None} |
                          {"noise_sample":ctx["noise"][:,::128,::128]})
        record={"native_trace":digest,"selected":None,"c":None,"active":0,"length":0}
        local_f=native.new_zeros(())
        aux=local_f
        count=0
        global_f=0.
        extra=None
        if self.arm!="Control" and update%8==0:
            assert anchor is not None and teacher is not None
            selected=select_denoiser_rows(ctx["branch"],generator("cpu",update,"parent selection"),max_rows=1)
            if len(selected):
                c,details,extra=compute_candidate(self.elf,self.cfg,ctx,selected,teacher,update,self.arm,capture)
                local_f=fluency_loss(c,optimizer_batch_mean=anchor,loss_id="B-L5-BatchRatioHinge")
                record.update(details,selected=int(selected.item()),c=c.detach().item(),active=int(local_f.detach().item()>0.))
            aux,logged,count_t=global_token_mean(local_f,native.new_tensor(len(selected)))
            global_f,count=logged.item(),int(count_t.item())
        loss=native+.4*aux
        metrics.update(native_loss=native.detach(),joint_loss=loss.detach(),global_candidates=count,
                       global_f=global_f,record=record)
        self.last_context=({"native":native,"local_f":local_f,"aux":aux,"candidate":extra,"native_context":ctx} if capture else None)
        return loss,metrics

"""Audit the single training trajectory per arm and publish the measured comparisons."""
import csv
from datetime import datetime, timezone
import html
import json
import math
import re
from pathlib import Path
from statistics import mean

import numpy as np

from .compute import audit, write_csv
from .evaluation_io import EVAL,CELLS,SEEDS,verified,json_lines
from .paths import ARMS, FEW, FEW_RELEASE, MAUVE, PROJECT, ROOT
from .quality import historical
from t5_adaptation.common import atomic_json, file_hash, read_json

ALL=("Base",*ARMS)


def accepted(arm,suffix):
    d=ROOT/arm
    rows={}
    records=sorted((read_json(p) | {"attempt":p.stem} for p in (d/"attempts").glob("*.json")),key=lambda v:v["start"])
    for record in records:
        start=record["from_update"]
        rows={k:v for k,v in rows.items() if k<=start}
        path=d/f"{record['attempt']}-{suffix}.jsonl"
        if path.exists():
            for v in json_lines(path):
                assert v["update"]>start and v["update"] not in rows
                rows[v["update"]]=v
    assert sorted(rows)==list(range(1,2001))
    return [rows[n] for n in range(1,2001)]


def training():
    traces={}
    records={}
    summary={}
    for arm in ARMS:
        rows=accepted(arm,"updates")
        records[arm]=rows
        traces[arm]=[accepted(arm,"rank"+str(r)) for r in range(8)]
        scheduled=[q for q in rows if q["update"]%8==0]
        assert len(scheduled)==250
        assert rows[0]["lr"]==1e-5/100 and rows[99]["lr"]==1e-5 and rows[-1]["lr"]==1e-6
        assert rows[-1]["example_visits"]==1024000 and all(q["group_lrs"]==[q["lr"]]*2 for q in rows)
        for n,v in enumerate(rows,1):
            assert abs(v["joint_loss"]-v["native_loss"]-v["weighted_aux_loss"])<1e-5
            if arm=="Control" or n%8: assert v["candidate_count"]==0 and v["weighted_aux_loss"]==0
        count=sum(q["candidate_count"] for q in rows)
        active=sum(q["active_candidates"] for q in rows)
        cand=[r for stream in traces[arm] for r in stream if r["selected"] is not None]
        assert len(cand)==count and sum(r["active"] for r in cand)==active
        summary[arm]={"updates":len(rows),"example_visits":rows[-1]["example_visits"],"nonpadding_positions":rows[-1]["cumulative_nonpadding_positions"],
            "candidate_count":count,"active_candidates":active,"hinge_active_fraction":active/count if count else None,
            "scheduled_updates_clipped":sum(q["global_grad_norm_before_clip"]>1 for q in scheduled),
            "other_updates_clipped":sum(q["global_grad_norm_before_clip"]>1 for q in rows if q["update"]%8),
            "candidate_content_tokens":sum(v["candidate_content_tokens"] for v in rows),
            "candidate_lengths":[min(v["length"] for v in cand),max(v["length"] for v in cand)] if count else None,
            "mean_anchor":mean(v["source_anchor"] for v in scheduled) if count else None,"mean_nll":mean(v["c"] for v in cand) if count else None,
            "mean_scheduled_L5":mean(v["aux_loss"] for v in scheduled) if arm!="Control" else None,
            "first100_native":mean(v["native_loss"] for v in rows[:100]),"last100_native":mean(v["native_loss"] for v in rows[-100:]),
            "mean_update_seconds":mean(v["update_seconds"] for v in rows),"peak_GiB":max(v["peak_allocated_bytes"] for v in rows)/2**30}
        if arm!="Control":
            for name,portion in (("first_50_scheduled",scheduled[:50]),("last_50_scheduled",scheduled[-50:])):
                total=sum(v["candidate_count"] for v in portion)
                summary[arm][name]={"candidates":total,"active_fraction":sum(v["active_candidates"] for v in portion)/total if total else None,
                    "mean_candidate_nll":sum((v["mean_candidate_nll"] or 0.)*v["candidate_count"] for v in portion)/total if total else None}
    with np.load(ROOT/"anchors/batch_scores.npz") as d: anchor=d["means"]
    for rank in range(8):
        for i,(co,a,b) in enumerate(zip(*(traces[x][rank] for x in ARMS)),1):
            assert co["native_trace"]==a["native_trace"]==b["native_trace"] and co["selected"] is None
            for k in ("selected","selected_original_row","length","gumbel_seed","gumbel_sha256_sample"): assert a.get(k)==b.get(k)
            if i%8==0:
                assert records["V1"][i-1]["source_anchor"]==records["V2"][i-1]["source_anchor"]==anchor[i//8-1]
    assert len({v["nonpadding_positions"] for v in summary.values()})==1
    early=[{"update":i+1,**{a:records[a][i]["native_loss"] for a in ARMS}} for i in range(8)]
    initial_gap=max(abs(v[a]-v["Control"]) for v in early for a in ("V1","V2"))
    atomic_json(ROOT/"paired_training.json",{"all_native_rank_update_signatures_match":True,"rank_update_count":8*2000,
        "all_scheduled_parent_and_Gumbel_signatures_match":True,"native_loss_before_first_auxiliary_update":early,
        "maximum_native_loss_difference_from_control_before_first_auxiliary_step":initial_gap,
        "unclipped_first_step_gradient_norms":{a:records[a][0]["global_grad_norm_before_clip"] for a in ARMS}})
    write_csv(ROOT/"training.csv",[r for arm in ARMS for r in records[arm]])
    probes=[{"arm":arm,"rank":rank,"update":r["update"],**r["components"]} for arm in ARMS for rank,stream in enumerate(traces[arm]) for r in stream if r["components"]]
    write_csv(ROOT/"training_component_norms.csv",probes)
    atomic_json(ROOT/"training_summary.json",summary)
    return summary


def measures():
    pooled={}
    all_seeds=[]
    previews=[]
    qualitative=["# Fixed generation examples","","Each section gives the complete seed-20 text for sample IDs 0, 1 and 2, in generation order.",""]
    cols=("gen_ppl","entropy","repeated_4gram_fraction","gpt2_length_before","gpt2_length_after","t5_retokenized_length","empty_fraction",
        "nonempty_count","entropy_scored_count","repeated_4gram_fraction_defined_count","ppl_scored_count","total_scored_token_weight","total_weighted_evaluator_nll",
        "requested_count","generated_count","scoring_failures","numerical_status")
    for arm in ALL:
        for cell in CELLS:
            steps=int(cell[4:])
            docs=[]
            for seed in SEEDS:
                m,texts,_=verified(arm,cell,seed)
                docs.append(m)
                assert math.isclose(math.exp(m["total_weighted_evaluator_nll"]/m["total_scored_token_weight"]),m["gen_ppl"],rel_tol=1e-10)
                all_seeds.append({"arm":arm,"steps":steps,"seed":seed,"SC_CFG":3,"CFG":1,"gamma":1.5,"calls":steps+1,
                    **{k:m.get(k) for k in cols},"samples_file":m["samples_file"],"per_sample_file":m["scores_file"]})
                if seed==20:
                    qualitative.extend([f"## {arm}, SDE-{steps}",""])
                    starts=[]
                    for row in texts[:3]:
                        body=row["generated"]
                        fence="~"*max(4,1+max((len(m) for m in re.findall(r"(?m)^~+",body)),default=0))
                        qualitative.extend([f"### Seed 20, sample {row['id']}","",fence+"text",body,fence,""])
                        words=body.split()
                        opening=" ".join(words[:14])+(" …" if len(words)>14 else "")
                        starts.append(html.escape(opening or "(empty)").replace("|","&#124;"))
                    previews.append([arm,steps,*starts])
            def aggregate(metric,weight):
                terms=[(d[metric],d[weight]) for d in docs if d.get(metric) is not None and d.get(weight)]
                return sum(x*w for x,w in terms)/sum(w for _,w in terms)
            n=sum(d["generated_count"] for d in docs)
            v={"arm":arm,"steps":steps,"ppl":mean(d["gen_ppl"] for d in docs),"entropy":mean(d["entropy"] for d in docs),
                "rep4":mean(d["repeated_4gram_fraction"] for d in docs),"length":mean(d["gpt2_length_before"] for d in docs),
                "length_after":mean(d["gpt2_length_after"] for d in docs),
                "pooled_token_weighted_genppl":math.exp(sum(d["total_weighted_evaluator_nll"] for d in docs)/sum(d["total_scored_token_weight"] for d in docs)),
                "pooled_output_entropy":aggregate("entropy","entropy_scored_count"),"pooled_output_rep4":aggregate("repeated_4gram_fraction","repeated_4gram_fraction_defined_count"),
                "pooled_output_length":aggregate("gpt2_length_before","gpt2_length_before_defined_count"),
                "empty":n-sum(d["nonempty_count"] for d in docs),"requested":sum(d["requested_count"] for d in docs),"generated":n}
            pooled[arm,steps]=v
    write_csv(ROOT/"evaluation_per_seed.csv",all_seeds)
    write_csv(ROOT/"evaluation_pooled.csv",list(pooled.values()))
    (ROOT/"QUALITATIVE.md").write_text("\n".join(qualitative))
    return pooled,previews


def table(lines,header,rows):
    lines.extend(["","| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|"])
    for row in rows: lines.append("| "+" | ".join(str(x) for x in row)+" |")
    lines.append("")


def fmt(x,places=4):
    return "—" if x is None else f"{x:.{places}f}"


def from_root(path): return str(Path(path).relative_to(ROOT))


def main():
    from . import provenance
    provenance.write()
    train=training()
    stats,previews=measures()
    from .curves import plot
    plot()
    compute=audit()
    with (ROOT/"mauve.csv").open() as f: values=list(csv.DictReader(f))
    mauve={(a,s):[float(v["mauve"]) for v in sorted(values,key=lambda r:int(r["clustering_seed"])) if (v["arm"],int(v["steps"]))==(a,s)] for a in ALL for s in (4,32)}
    assert all(len(v)==3 for v in mauve.values())
    avg={k:mean(v) for k,v in mauve.items()}
    def delta(a,s,ref): return avg[a,s]-avg[ref,s]
    def order(a,s,ref):
        d=delta(a,s,ref)
        return "above" if d>0 else "below" if d<0 else "equal to"
    def sd(a,s,b):
        return f"{delta(a,s,b):+.6f}"
    best={s:max(("V1","V2"),key=lambda a:avg[a,s]) for s in (4,32)}
    scored_per_distribution=read_json(ROOT/"mauve/scoring.json")["count"]
    counts=read_json(ROOT/"mauve/sample_counts.json")
    assert all(v["scored"]==scored_per_distribution for v in counts.values())
    assert all(int(v["count"])==scored_per_distribution for v in values)
    smoke=read_json(ROOT/"smoke/passed.json")
    complete={a:read_json(ROOT/a/"completed.json") for a in ARMS}
    plan=read_json(ROOT/"plan.json")
    inp=read_json(ROOT/"INPUTS.json")
    initial={a:read_json(ROOT/a/"initialization.json") for a in ARMS}
    assert len({v["encoder_state_hash"] for v in initial.values()})==1
    for a,v in initial.items():
        assert v["initial_live_hash"]==v["initial_ema_hash"]==inp["ELF-Base"]["ema_state_hash"]
        assert v["optimizer_initial_states"]==v["additional_updates"]==0
        assert v["identity"]==complete[a]["identity"] and v["identity"]["training_release"]==smoke["release"]
        assert v["identity"]["plan_sha256"]==file_hash(ROOT/"plan.json") and v["normalization"]==[0.,.2]
        for milestone in (500,1000,1500,2000):
            m=read_json(ROOT/a/"checkpoints"/f"checkpoint_{milestone:06d}.json")
            assert m["update"]==m["schedule"]["completed_updates"]==milestone and m["sampler_cursor"]==512*milestone and len(m["optimizer_shards"])==8
    lines=["# Direct ELF fine-tuning with L5",""]
    for a,label in (("V1","Perturbed data latents"),("V2","Attached clean predictions")):
        lines.append(f"**{a} · {label}.** At four steps, mean MAUVE was {order(a,4,'Control')} matched Control ({sd(a,4,'Control')}) and {order(a,4,'Base')} released Base ({sd(a,4,'Base')}). At 32 steps it was {order(a,32,'Control')} Control ({sd(a,32,'Control')}) and {order(a,32,'Base')} Base ({sd(a,32,'Base')}).")
        lines.append("")
    if best[4]==best[32]:
        lines.append(f"{best[4]} had the higher treatment MAUVE at both sampling budgets. Its lead was {abs(delta('V1',4,'V2')):.6f} at four steps and {abs(delta('V1',32,'V2')):.6f} at 32.")
    else:
        lines.append(f"The treatment ordering reversed. {best[4]} led at four steps by {abs(delta('V1',4,'V2')):.6f}, and {best[32]} led at 32 steps by {abs(delta('V1',32,'V2')):.6f}.")
    lines.extend(["","## Final generation results","","MAUVE pools 1,000 outputs from each of inference seeds 20, 21 and 22. Supporting metrics follow the original arithmetic mean of the three inference-seed results. Higher MAUVE means closer agreement with the common OWT training-pool reference. The three scores and their range measure clustering variability. Each trained model used one training seed, 42.",""])
    rows=[]
    for s in (4,32):
        for a in ALL:
            v=stats[a,s]; m=mauve[a,s]
            rows.append([s,a," / ".join(fmt(x,6) for x in m),fmt(avg[a,s],6),f"{min(m):.6f}–{max(m):.6f}",sd(a,s,"Control"),sd(a,s,"Base"),
                        fmt(v["ppl"],2),fmt(v["entropy"],3),fmt(v["rep4"],4),fmt(v["length"],1),f"{v['empty']}/{v['generated']}"])
    table(lines,["SDE steps","Arm","MAUVE seeds 0 / 1 / 2","Mean","Range","Δ Control","Δ Base","GenPPL ↓","Unigram entropy","Repeated 4-grams ↓","Mean GPT-2 length","Empty"],rows)
    old=[read_json(MAUVE/"clusters"/f"base_sde4_sc3_seed{i}.json") for i in (0,1,2)]
    if all(v["scored_per_distribution"]==scored_per_distribution for v in old):
        difference=max(abs(mauve["Base",4][i]-v["mauve"]) for i,v in enumerate(old))
        lines.extend([f"Recomputing Base SDE-4 against the historical reference reproduced its three prior MAUVE scores with a maximum absolute difference of {difference:.3g}.",""])
    for s in (4,32):
        comparisons=[]
        for a in ("V1","V2"):
            details=[]
            for b in ("Control","Base"):
                above=sum(x>y for x,y in zip(mauve[a,s],mauve[b,s]))
                details.append(f"{above}/3 above {b}")
            comparisons.append(a+" ("+", ".join(details)+")")
        lines.extend([f"With matched clustering seeds, SDE-{s} gave "+", ".join(comparisons)+".",""])
        a=best[s]; b="V1" if a=="V2" else "V2"
        x,y=stats[a,s],stats[b,s]
        p="lower" if x["ppl"]<y["ppl"] else "higher"
        r="less" if x["rep4"]<y["rep4"] else "more"
        e="higher" if x["entropy"]>y["entropy"] else "lower"
        lines.extend([f"At {s} steps, {a} had {p} GenPPL, {r} four-gram repetition and {e} unigram entropy than {b}. "
                      f"Relative to matched Control, V1 changed GenPPL by {stats['V1',s]['ppl']-stats['Control',s]['ppl']:+.2f} and repetition by {stats['V1',s]['rep4']-stats['Control',s]['rep4']:+.5f}. "
                      f"The corresponding V2 changes were {stats['V2',s]['ppl']-stats['Control',s]['ppl']:+.2f} and {stats['V2',s]['rep4']-stats['Control',s]['rep4']:+.5f}.",""])
    openings=next(row[2:] for row in previews if row[:2]==["V2",4])
    if all(",," in text for text in openings):
        lines.extend([f"All three fixed V2 four-step openings contain runs of consecutive commas. Across the 3,000 outputs, mean pre-cap GPT-2 length fell from {stats['Control',4]['length']:,.0f} tokens for Control to {stats['V2',4]['length']:,.0f} for V2. Its smaller repeated-four-gram fraction coexisted with lower unigram entropy and higher GenPPL. At 32 steps the corresponding mean lengths were {stats['Control',32]['length']:,.0f} and {stats['V2',32]['length']:,.0f}. [Fixed texts](QUALITATIVE.md)",""])
    lines.extend([f"Official mauve-text 0.4.0 used {scored_per_distribution:,} GPT-2 Large terminal features per distribution, right truncation at 1,024 tokens, 300 buckets, scaling factor 5 and clustering seeds 0/1/2. The seed-42 reference contains 3,000 real blocks from the pinned OWT training pool. Across the nine corpora, {sum(v['requested']-v['nonempty'] for v in counts.values())} strings were empty, {sum(v['failed_nonempty'] for v in counts.values())} nonempty texts failed featurization and {sum(v['balanced_out'] for v in counts.values())} additional rows were excluded to equalize counts. Each corpus used its first eligible rows in recorded order. [Sample counts and exclusions](mauve/sample_counts.json) · [Curve plot](mauve/divergence_curves.png) · [Curve coordinates](mauve/divergence_curves.csv) · [Feature caches](mauve/features/manifest.json) · [Official MAUVE documentation](https://krishnap25.github.io/mauve/)","",
       "Within each seed, GenPPL is the exponential of the frozen evaluator’s token-weighted NLL. The supporting table also gives the GenPPL obtained by pooling token weights across all three seeds. Entropy is the mean per-output GPT-2 unigram entropy. Repetition is one minus the distinct-to-total four-gram ratio, averaged over outputs with at least four tokens. Length is measured before the 1,024-token scoring cap. [Per-seed metrics and all raw text paths](evaluation_per_seed.csv) · [Pooled metrics](evaluation_pooled.csv) · [All 24 fixed qualitative examples, seed 20 IDs 0–2](QUALITATIVE.md)","",
       "## Training and verification","",
       "Each trained arm strict-loaded the same released update-95,085 ELF-B EMA into live and EMA weights. Muon and auxiliary Adam started fresh. All arms used 2,000 updates, 8 × 64 examples per update, sequence length 1,024, native BF16 forwards, FP32 parameters and optimizer states, gradient clipping at 1, and EMA decay 0.99. The resolved learning rate started at 1e-7, reached 1e-5 at update 100 and reached 1e-6 at update 2,000. Per-update logs include both group rates. The original native optimizer partition, mode probabilities, losses, dropout and learned guidance were retained. [Original ELF implementation](https://github.com/yashizhang/ELF/tree/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5)","",
       "ELF normalized the frozen T5-small output with the pretrained mean of 0 and standard deviation of 0.2. V1 decoded 0.95 times the normalized data latent plus 0.10 times independent Gaussian noise on valid positions. V2 decoded the attached main clean prediction from the same native denoiser call. Both used the full shared decoder at time 1, a zero self-conditioning half and the selected row’s native guidance. Control ran the native objective alone.","",
       "The frozen original FP32 T5-XXL teacher scored each candidate using an EOS encoder context, attended PAD decoder start, causal shifting, and the complete 32,128-logit denominator. The 31,997-ID candidate allowlist and temperature-one straight-through Gumbel estimator applied to ELF’s 32,100 logits. Prefix embeddings and target weights used the same straight-through distribution. The source anchor was the detached arithmetic mean of 512 per-sequence NLLs. Every eighth update selected one eligible denoiser row per rank. The scheduled coefficient was 0.4, giving effective lambda 0.05. Each candidate contributed its positive NLL gap divided by (anchor + 1e-8), averaged globally over the actual candidate count. Each update used one backward, clip, optimizer and EMA step.",""])
    rows=[]
    for a in ARMS:
        v=train[a]
        rows.append([a,v["candidate_count"],v["active_candidates"],fmt(v["hinge_active_fraction"],3),fmt(v["mean_anchor"]),fmt(v["mean_nll"]),fmt(v["mean_scheduled_L5"]),
                     fmt(v["first100_native"]),fmt(v["last100_native"]),fmt(v["mean_update_seconds"],2),fmt(v["peak_GiB"],1)])
    table(lines,["Arm","Candidates","Active","Active fraction","Mean source anchor","Mean candidate NLL","Mean scheduled L5","Native first 100","Native last 100","s/update","Peak allocated GiB/rank"],rows)
    for a in ("V1","V2"):
        first,last=(train[a][key] for key in ("first_50_scheduled","last_50_scheduled"))
        if first["candidates"] and last["candidates"]:
            lines.extend([f"{a} had an active hinge for {first['active_fraction']:.1%} of candidates in its first 50 scheduled batches and {last['active_fraction']:.1%} in its last 50. Mean candidate NLL changed from {first['mean_candidate_nll']:.3f} to {last['mean_candidate_nll']:.3f}.",""])
    clipped=", ".join(f"{a} {train[a]['scheduled_updates_clipped']}/250" for a in ARMS)
    other=", ".join(f"{a} {train[a]['other_updates_clipped']}/1,750" for a in ARMS)
    lines.extend([f"The global gradient norm exceeded 1 on these cadence updates ({clipped}). On the other updates, counts were {other}. [Training diagnostics](training_summary.json)",""])
    source=read_json(ROOT/"anchors/manifest.json")
    lines.extend([f"Each arm visited 1,024,000 examples and {train['Control']['nonpadding_positions']:,} valid positions. The cache covers all {source['sources']:,} source visits across 250 scheduled batches, with content lengths {source['min_length']}–{source['max_length']}. Selected candidate lengths ranged from {train['V1']['candidate_lengths'][0]} to {train['V1']['candidate_lengths'][1]:,} tokens in both treatments. All 16,000 rank/update native fingerprints matched across arms. Selected parent IDs, sampled Gumbel fingerprints, lengths and full-batch anchors matched across the treatments. [Training table](training.csv) · [Component gradient norms](training_component_norms.csv) · [Source cache](anchors/manifest.json)",""])
    err=max(q["native_parity"]["maximum_absolute_gradient_error"] for q in smoke["ranks"])
    serr=max(q[a]["hard_ST_error"] for q in smoke["ranks"] for a in ("V1","V2"))
    early_gap=read_json(ROOT/"paired_training.json")["maximum_native_loss_difference_from_control_before_first_auxiliary_step"]
    lines.extend([f"Across the separate production allocations, the first native loss was identical. Through the forward pass at update 8, before the first auxiliary optimizer step, the largest absolute native-loss difference from Control was {early_gap:.3g}. [Paired training audit](paired_training.json)",""])
    lines.extend([f"Before production, an eight-H100 disposable run matched the original native loss and clipped gradients (largest absolute gradient difference {err:.3g}). Independently rescoring all 512 sources checked the anchor. The largest absolute difference between hard-token and straight-through candidate NLLs was {serr:.3g} in the attachment tests. Prefix-only and target-only gradients were nonzero. On active fixtures V1 reached the backbone and vocabulary head, and V2 also reached the flow head. Inactive and equal hinges had zero derivative. Unequal-count and globally empty DDP reductions passed. Production restarted at the verified Base EMA with fresh states. [Per-rank verification](smoke/passed.json)","",
       "## Checkpoints, reproduction and compute","",
       f"Base came from revision `{inp['ELF-Base']['source']['revision']}`. The original teacher revision was `{inp['teacher']['source']['revision']}`. Training used release `{smoke['release']}` with config SHA-256 `{file_hash(ROOT/'plan.json')}`. The evaluation reused the original SDE implementation at `{FEW_RELEASE.name}`, with SC-CFG 3, ordinary CFG 1, gamma 1.5, logit-normal times, noise scale 2, velocity-conversion floor 0.05 and final argmax/EOS handling. SDE-4 used 5 calls and SDE-32 used 33. The 6,000 Base texts and supporting scores passed checkpoint/configuration, RNG-stream, per-file and per-sample identity checks. [Inputs](INPUTS.json) · [Training config](plan.json) · [Frozen training release](TRAINING_RELEASE.json) · [Saved Base verification](evaluation/base_reuse.json)",""])
    for a in ARMS:
        v=complete[a]
        lines.append(f"- {a} final EMA is `ema_params1` in [update 2,000]({from_root(v['checkpoint'])}), SHA-256 `{v['final_ema_hash']}`. [Recovery manifest]({from_root(v['final_checkpoint_manifest'])})")
    checkpoint_audit=read_json(ROOT/"CHECKPOINT_AUDIT.json")
    assert checkpoint_audit["passed"] and checkpoint_audit["verified_files"]==108
    lines.extend(["","All 12 recovery weight payloads and all 96 optimizer shards passed independent SHA-256 verification. [Checkpoint audit](CHECKPOINT_AUDIT.json)"])
    lines.extend(["",f"The study used {compute['scheduler_gpu_hours']:.3f} newly allocated H100-hours, including {compute['unsuccessful_gpu_hours']:.3f} hours on unsuccessful allocations. V1 and V2 each requested eight H100s and were submitted {compute['initial_treatment_submission_gap_seconds']:.3f} seconds apart. Their scheduler allocation intervals overlapped for {compute['treatment_overlap_seconds']/60:.2f} minutes. Shared preparation and evaluation each appear once in the ledger. [Per-allocation compute](compute.csv) · [Totals and overlap intervals](compute_summary.json) · [Reproduction and recovery](REPRODUCE.md) · [Reporting code](REPORTING_RELEASE.json) · [MAUVE table](mauve.csv)",""])
    if compute["observed_in_training_window_overlap_seconds"] is not None:
        observed=compute["observed_in_training_window_overlap_seconds"]/60
        lines.extend([f"Live counters placed both treatments between their first and final updates for at least {observed:.2f} overlapping minutes, including checkpoint intervals. [Timestamped update counters](treatment_progress.jsonl)",""])
    edge=ROOT/"smoke/shortest_sources.json"
    if edge.exists():
        short=read_json(edge)
        assert short["passed"]
        lengths=[v["length"] for v in short["records"]]
        lines.extend([f"After the complete cache identified the shortest sources, a supplemental FP32 CPU check tested real OWT lengths {lengths[0]} and {lengths[1]}. A one-token sequence had zero prefix gradient and a nonzero target gradient, as expected for a single decision from the fixed decoder start. [Scorer endpoint checks](smoke/shortest_sources.json)",""])
    lines.extend(["<details><summary>Fixed sample openings for every arm and setting</summary>","",
                  "The first 14 whitespace-separated words identify each seed-20 example. [Read all 24 complete texts](QUALITATIVE.md)"])
    table(lines,["Arm","SDE steps","ID 0","ID 1","ID 2"],previews)
    lines.extend(["</details>",""])
    lines.extend(["A single training seed supports an exploratory comparison. The three clustering seeds measure sensitivity to the MAUVE fit on the same generated text.",""])
    report="\n".join(lines)
    report=re.sub(r"\]\((?!/|https?://)([^)]+)\)",lambda m:"]("+str(ROOT/m.group(1))+")",report)
    (ROOT/"L5_ELF_FINETUNE_RESULTS.md").write_text(report)
    target=PROJECT/"L5_ELF_FINETUNE_RESULTS.md"
    if target.is_symlink(): assert target.resolve()==ROOT/"L5_ELF_FINETUNE_RESULTS.md"
    elif not target.exists(): target.symlink_to(ROOT/"L5_ELF_FINETUNE_RESULTS.md")
    else: raise FileExistsError(target)
    atomic_json(ROOT/"COMPLETED.json",{"release":smoke["release"],"reports":{k:file_hash(ROOT/k) for k in ("L5_ELF_FINETUNE_RESULTS.md","training.csv",
        "evaluation_per_seed.csv","mauve.csv","compute.csv","QUALITATIVE.md","REPRODUCE.md")},"verified_checkpoints":{a:complete[a]["final_ema_hash"] for a in ARMS},
        "verified_seed_settings":24,"clusterings":24,"written_utc":datetime.now(timezone.utc).isoformat()})
    print("Verified all 6000 updates, 24000 sample identities, 24 clusterings and the once-only scheduler ledger.",flush=True)


if __name__=="__main__":
    main()

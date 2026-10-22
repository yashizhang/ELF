"""CPU-only rendering; no training or inference side effects."""
from reproduction.common import read_json,write_json

def render_report(output, baseline_path):
    import statistics
    baseline=read_json(baseline_path)
    result=[];lines=["# ELF-B reproduction: original frozen T5\n","Fresh training from official PyTorch source, one training seed (42), five epochs and 95,085 updates. Fixed final EMA; no guidance sweep or checkpoint selection.\n",
      "| Sampler | Model | GenPPL | Entropy | Repeated 4-grams | Exact duplicates |","|---|---|---:|---:|---:|---:|"]
    for sampler in ["primary","secondary"]:
        rows=[read_json(output/f"R/confirmation/{sampler}/sc_3/seed_{seed}/metrics.json") for seed in [20,21,22]]
        agg={"sampler":sampler,"model":"reproduction","metrics":{}}
        for key in ["gen_ppl","entropy","repeated_4gram_fraction","duplicate_text_rate"]:
            vals=[r[key] for r in rows]
            agg["metrics"][key]={"mean":statistics.mean(vals),"sample_sd":statistics.stdev(vals),"values":vals}
        assert all(r["generated_count"]==1000 and r["scoring_failures"]==[] for r in rows)
        ref=next(a for a in baseline["aggregates"] if a["sampler"]==sampler)
        for label,metrics in [("Local released A",ref),("Fresh reproduction",agg["metrics"])]:
            lines.append(f'| {sampler} | {label} | {metrics["gen_ppl"]["mean"]:.2f} ± {metrics["gen_ppl"]["sample_sd"]:.2f} | {metrics["entropy"]["mean"]:.3f} ± {metrics["entropy"]["sample_sd"]:.3f} | {100*metrics["repeated_4gram_fraction"]["mean"]:.2f}% | {100*metrics["duplicate_text_rate"]["mean"]:.2f}% |')
        agg["difference_from_local_A"]={k:agg["metrics"][k]["mean"]-ref[k]["mean"] for k in agg["metrics"]}
        result.append(agg)
    lines += ["\nMeans ± sample SD are across inference seeds 20/21/22, not training seeds. Each model/sampler uses 3,000 texts; GPT-2 Large scoring caps each text at 1,024 GPT-2 tokens. Published A (24.08 GenPPL, 5.15 entropy, primary sampler) is distinct from the sampler-matched local released A above.",
              "\nThis is a PyTorch/H100 reproduction of a JAX/TPU reference, not a bitwise replay. The original upstream objective, model and optimizer source are unchanged. See manifest.json for pinned inputs and the operational changes to I/O, logging and evaluation scheduling.",
              "\nLower GenPPL alone is not a successful reproduction. Inspect entropy, repetition, duplicates and the retained fixed seed-20 texts together. One training seed cannot estimate training-seed variability. This run does not fill the continued-T5-pretraining-without-SIGReg B control.",
              "\nAll per-seed metrics and full texts are under R/confirmation. Compute accounting will be added from the final scheduler allocation record."]
    write_json(output/"results.json",result)
    (output/"REPORT.md").write_text("\n".join(lines)+"\n")

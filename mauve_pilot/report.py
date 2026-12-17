"""Render the exploratory report and the twelve saved divergence curves."""
import csv
import statistics
import sys
from importlib import metadata
from pathlib import Path

from common import ART, CFG, OUT, PROJECT, atomic_text, load, save

# Use the plotting dependencies retained with FEW_STEP_RESULTS.md.
sys.path.append(str(ART / "elf_pivot_20261116/report_deps"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(headers), line(["---", *(["---:"] * (len(headers) - 1))]), *(line(r) for r in rows)])


def label(s):
    return f"{s['model']} SDE-{s['steps']} / SC {s['sc_cfg']}"


def ranking(deltas):
    wins = sum(d > 0 for d in deltas)
    losses = sum(d < 0 for d in deltas)
    if wins == len(deltas):
        return "L5 higher in all three"
    if losses == len(deltas):
        return "Base higher in all three"
    if not wins and not losses:
        return "Tied in all three"
    return f"Mixed ({wins}/{len(deltas)} favor L5)"


def decision(deltas, base):
    if all(d > 0 for d in deltas):
        return f"L5 scored higher than {base} at every clustering seed."
    if all(d < 0 for d in deltas):
        return f"L5 scored below {base} at every clustering seed."
    if all(d == 0 for d in deltas):
        return f"L5 and {base} tied at every clustering seed."
    return f"The ordering of L5 and {base} varied with the clustering seed."


def plot_curves(settings, seeds):
    with (OUT / "divergence_curves.csv").open() as f:
        coordinates = list(csv.DictReader(f))
    colors = ["#005b91", "#be530e", "#167442", "#765096"]
    styles = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(1, len(seeds), figsize=(11, 4.0), sharex=True, sharey=True)
    for ax, seed in zip(axes, seeds):
        detail = ax.inset_axes([.43, .44, .50, .50])
        for s, color, style in zip(settings, colors, styles):
            points = [r for r in coordinates if r["corpus"] == s["id"] and int(r["clustering_seed"]) == seed]
            x = [float(p["exp_minus5_kl_generated_to_mix"]) for p in points]
            y = [float(p["exp_minus5_kl_real_to_mix"]) for p in points]
            ax.plot(x, y, color=color, linestyle=style, linewidth=2, label=label(s))
            detail.plot(x, y, color=color, linestyle=style, linewidth=1.5)
        detail.set(xlim=(0, .12), ylim=(0, .12), aspect="equal")
        detail.set_title("Detail near origin", fontsize=8, pad=3)
        detail.set_xticks([0, .06, .12], ["0", ".06", ".12"])
        detail.set_yticks([0, .06, .12], ["0", ".06", ".12"])
        detail.tick_params(labelsize=7, length=2)
        for spine in detail.spines.values():
            spine.set_color("#999999")
        ax.add_patch(Rectangle((0, 0), .12, .12, fill=False, edgecolor="#999999", linewidth=.7))
        ax.set(aspect="equal", xlim=(-0.012, 1.012), ylim=(-0.012, 1.012), title=f"Clustering seed {seed}")
        ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.grid(alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$\exp[-5\,D_{\rm KL}(\mathrm{OWT}\,\Vert\,\mathrm{mixture})]$")
    fig.supxlabel(r"$\exp[-5\,D_{\rm KL}(\mathrm{generated}\,\Vert\,\mathrm{mixture})]$", y=.175, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, .035))
    fig.subplots_adjust(left=.066, right=.985, top=.89, bottom=.31, wspace=.14)
    fig.savefig(OUT / "divergence_curves.png", dpi=180, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main():
    inputs = load(OUT / "input_manifest.json")
    summary = load(OUT / "sample_summary.json")
    settings, seeds = CFG["settings"], CFG["clustering_seeds"]
    with (PROJECT / "mauve_results.csv").open() as f:
        scores = list(csv.DictReader(f))
    values = {(r["corpus"], int(r["clustering_seed"])): float(r["mauve"]) for r in scores}
    assert len(values) == len(scores) == len(settings) * len(seeds)
    l5 = settings[0]["id"]
    result_rows, delta_rows, deltas = [], [], {}
    for s in settings:
        key = s["id"]
        vals = [values[key, i] for i in seeds]
        result_rows.append([label(s), s["steps"] + 1, *(f"{v:.6f}" for v in vals),
                            f"{statistics.mean(vals):.6f}", f"{min(vals):.6f}–{max(vals):.6f}"])
        if key != l5:
            d = [values[l5, i] - values[key, i] for i in seeds]
            deltas[key] = d
            delta_rows.append([label(s), *(f"{x:+.6f}" for x in d), f"{statistics.mean(d):+.6f}", ranking(d)])
    selected = inputs["corpora"]
    count_rows, context_rows = [], []
    for name, title in [("owt", "OWT reference"), *((s["id"], label(s)) for s in settings)]:
        stats = summary[name]
        lengths = stats["scored_gpt2_lengths"]
        def span(when):
            v = lengths[when]
            return f"{v['mean']:,.1f} [{v['min']:,}–{v['max']:,}]"
        count_rows.append([title, *(f"{stats[k]:,}" for k in ("requested", "nonempty", "featurized", "scored")),
                           span("before"), span("after"), f"{lengths['truncated']:,}", stats["duplicate_rows_beyond_first"]])
        if name == "owt":
            continue
        p = selected[name]["operating_point"]
        def mean_sd(field, scale, decimals):
            v = p[field]
            return f"{v['mean'] * scale:.{decimals}f} ± {v['sample_sd'] * scale:.{decimals}f}"
        context_rows.append([title, mean_sd("gen_ppl", 1, 2), mean_sd("entropy", 1, 3),
                             mean_sd("repeated_4gram_fraction", 100, 3),
                             f"{1000 * p['batch1_seconds_mean']:.2f} ± {1000 * p['batch1_seconds_sd']:.2f}"])

    ref = selected["owt"]
    art = OUT.relative_to(PROJECT).as_posix()
    few = Path(inputs["provenance"]["path"]).parent.relative_to(PROJECT).as_posix()
    exclusions = sum(len(st["excluded"]) for st in summary.values())
    count_note = ("All inputs yielded finite features. Every requested row entered every applicable comparison."
                  if not exclusions else
                  f"There were {exclusions} exclusions including count balancing. The sample summary identifies every excluded row and reason.")
    corpus_note = "Duplicate counts are exact decoded strings beyond the first occurrence within each corpus."
    equal = deltas["base_sde4_sc3"]
    equal_wins = [str(seed) for seed, d in zip(seeds, equal) if d > 0]
    equal_verdict = (f"L5 led only at clustering seed {equal_wins[0]}." if len(equal_wins) == 1
                     else decision(equal, "four-step Base"))
    cross_verdict = (decision(deltas["base_sde8_sc3"], "eight-step Base at SC-CFG 3") + " " +
                     decision(deltas["base_sde8_sc5"], "eight-step Base at SC-CFG 5"))
    if max(deltas["base_sde8_sc3"] + deltas["base_sde8_sc5"]) < 0:
        cross_verdict = ("Eight-step Base scored higher than four-step L5 at all three clustering seeds, "
                         "at both SC-CFG 3 and SC-CFG 5. L5 used five model forwards to Base’s nine.")
    documents = [
        "# MAUVE on saved L5 and ELF-Base generations",
        f"**Equal cost.** At four SDE steps and SC-CFG 3, mean MAUVE was "
        f"{statistics.mean(values[l5, i] for i in seeds):.6f} for L5 and "
        f"{statistics.mean(values['base_sde4_sc3', i] for i in seeds):.6f} for Base. {equal_verdict}",
        f"**Fewer steps.** {cross_verdict}",
        "Higher MAUVE indicates a closer match to the shared OWT reference under this protocol. "
        "Each score pools the same 1,000 saved texts from each of inference seeds 20, 21 and 22. Only the clustering seed varies across columns.",
        table(["Saved setting", "Forwards", "Seed 0", "Seed 1", "Seed 2", "Mean", "Min–max"], result_rows),
        "### L5 SDE-4 / SC 3 minus Base",
        table(["Base comparator", "Δ seed 0", "Δ seed 1", "Δ seed 2", "Mean Δ", "Ordering"], delta_rows),
        "The ranges describe clustering variability for these fixed texts. This exploratory pilot uses 3,000 examples per distribution. "
        "The MAUVE authors used 5,000 in their experiments. FAISS issued its sample-size advisory on the 6,000 joint vectors per fit "
        "(11,700 suggested for 300 centroids). Sample uncertainty, training-seed robustness and general semantic quality remain unmeasured. "
        "[MAUVE documentation](https://krishnap25.github.io/mauve/#best-practices-for-mauve)",
        f"[Full-precision scores and deltas](mauve_results.csv) · [Divergence curves]({art}/divergence_curves.png) · "
        f"[Curve coordinates]({art}/divergence_curves.csv)",
        "## Reference, counts and lengths",
        f"**{ref['label']}.** The pinned ELF OWT release contains only the training split. Python 3.11 "
        f"`random.Random(42).sample` selected 3,000 distinct global row IDs without replacement from {ref['pool_size']:,} "
        "pretokenized blocks, in draw order. Each stored T5 block retained its original boundary. ELF right-padded or truncated to "
        "1,024 positions, masked from the first EOS (1) with pad (0), then decoded with the pinned T5-small tokenizer and "
        f"`skip_special_tokens=True`. All comparisons use this one draw. It measures similarity to the training distribution. Held-out generalization remains untested. "
        f"[Dataset revision {ref['dataset']['revision'][:12]}](https://huggingface.co/datasets/{ref['dataset']['id']}/tree/{ref['dataset']['revision']}) · "
        f"[Reference rows, token-block hashes and text hashes]({art}/{ref['file']})",
        "Lengths below are GPT-2 tokens per scored text, shown as the mean [minimum–maximum]. The cap applies on the right. "
        "The truncated column counts texts longer than 1,024 tokens before clipping.",
        table(["Corpus", "Requested", "Nonempty", "Featurized", "Scored", "Before cap", "After cap", "Truncated", "Duplicates"], count_rows),
        f"{count_note} {corpus_note} Two distinct OWT rows decoded to the same string and both were scored. "
        f"The reference also retained {summary['owt']['scored_under_four_tokens']} texts under four GPT-2 tokens. "
        f"The 1,024-token cap shortened {summary[l5]['scored_gpt2_lengths']['truncated']:,} L5 texts "
        f"and {summary['owt']['scored_gpt2_lengths']['truncated']:,} OWT texts. MAUVE reflects the text visible within that window. "
        f"[Length and exclusion summaries]({art}/sample_summary.json) · [Per-input lengths and feature row indices]({art}/features/manifest.json)",
        "## Context from the same few-step evaluation",
        table(["Setting", "GenPPL", "Token entropy (nats)", "Repeated 4-grams (%)", "Batch-1 latency (ms)"], context_rows),
        "Quality entries are the original mean ± sample SD across the three inference seeds. Each seed’s GenPPL exponentiates its token-weighted mean NLL. "
        "Entropy averages the per-text Shannon entropy of GPT-2 token counts. Repetition averages the per-text repeated four-gram fraction for texts with at least four tokens. "
        "Both use post-cap tokens. Latency is the original synchronized one-H100 benchmark at the identical checkpoint and setting, "
        f"reported as mean ± sample SD over 20 timed repetitions after five warm-ups. These timing runs used separate benchmark outputs. "
        f"[Original operating points]({few}/report/operating_points.json)",
        "## Method and reproduction",
        "The raw confirmation JSONLs are bound to the final few-step report and verified per-text hashes. Saved-L5 used its step-95,090 EMA and "
        "ELF-Base its released step-95,085 EMA. All four settings used SDE gamma 1.5, ordinary CFG 1, the original logit-normal schedule, "
        "1,024 latent positions, the final decoder forward, argmax and first-EOS mask. Four and eight denoising steps took five and nine model forwards respectively. "
        f"[Few-step report]({few}/FEW_STEP_RESULTS.md) · [Checkpoint and input manifest]({art}/input_manifest.json) · [Base export]({few}/ELF_BASE_REFERENCE.json)",
        f"Official `mauve-text {CFG['mauve_text_version']}` extracted GPT-2 Large’s final-layer state at the last unpadded token once per text. "
        f"Model and tokenizer share revision `{CFG['feature_model']['revision']}`. The H100 used evaluation mode, float32 and batches of 16. "
        "Both sides used identical GPT-2 encoding with zero added BOS/EOS tokens. For each setting and seed, MAUVE L2-normalized the cached vectors "
        "and fit unwhitened PCA to the two distributions together, retaining 90% variance. CPU FAISS K-means used 300 buckets, five restarts and 500 maximum iterations. "
        "The reported unsmoothed MAUVE uses scale 5 and 25 mixture weights plus the package endpoints. "
        f"[Pinned protocol](mauve_pilot/protocol.json) · [Resolved configuration and versions]({art}/resolved_config.json) · "
        f"[GPU environment]({art}/features/environment.json) · [Active GPU-job dependencies]({art}/features/effective_packages.json) · "
        f"[Feature arrays and SHA-256 hashes]({art}/features/manifest.json)",
        "From the ELF project root, the command below verifies the source inputs, reuses matching cached features and recomputes all twelve scores and the plot.",
        "```bash\nbash mauve_pilot/reproduce.sh\n```",
    ]
    plot_curves(settings, seeds)
    resolved = load(OUT / "resolved_config.json")
    resolved["plot_packages"] = {k: metadata.version(k) for k in
                                 ("matplotlib", "numpy", "contourpy", "cycler", "fonttools", "kiwisolver",
                                  "packaging", "pillow", "pyparsing", "python-dateutil")}
    save(OUT / "resolved_config.json", resolved)
    atomic_text(PROJECT / "MAUVE_RESULTS.md", "\n\n".join(documents) + "\n")


if __name__ == "__main__":
    main()

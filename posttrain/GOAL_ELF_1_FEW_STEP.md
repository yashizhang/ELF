# GOAL ELF-1 — Few-step evaluation of saved models

## Objective and boundary

Determine whether the already-trained Method-B L2/L5 representations offer **few-step sampling benefits** that were not visible in the previous 32/64-step evaluations. This is **inference only**. Use three saved final generators:

| Label | Exact identity |
|---|---|
| `ELF-Base` | Released original pretrained ELF-B OWT; previously verified local-A EMA |
| `Saved-L2` | New five-loss study `B-L2-SourceHinge`, final epoch-5 / 95,090-update EMA |
| `Saved-L5` | New five-loss study `B-L5-BatchRatioHinge`, final epoch-5 / 95,090-update EMA |

Do not conflate these with original SIGReg C/D, native-infilling PA arms, or historical `T5-11B-B`. Do not tune/retrain an encoder, change normalization, update any generator weights, or select another training checkpoint. The scientific question is narrower than general superiority: **can a saved adapted model deliver comparable generation quality/diversity/repetition with fewer actual calls or less latency?**

The output is also the shared `ELF-Base` reference used by Goals 2/3. Those training goals do not need another separately measured base when exact evaluation identity permits reuse.

## Sources, checkpoint identity, and preservation

Work from the existing `yashizhang/ELF` project and its tested PyTorch environment. First read the **actual local sources and retained manifests**, not just these notes. Preserve all existing experiments, checkouts, user changes, checkpoints, and results. Create a separate branch/worktree and a new artifact root for this study. Do not push or upload large/private artifacts automatically.

The supplied report **“Method B: final five-loss comparison”** is the authority for saved L2/L5 results and provenance. It identifies the study checkout `/home/toolkit/ELF-method-b-five-losses`, protocol `method_b_losses/PROTOCOL.md`, production revision `b7c8cd9e069ce2413f192df0ed82040b5f105c1e`, and retained artifact/final-provenance audits. Resolve exact checkpoint paths and hashes from those manifests. Do not assume that this local production revision is available on a public GitHub branch. In particular, use the **new five-loss study's L2**, not historical `T5-11B-B`, which the report explicitly distinguishes because of a hinge-boundary mismatch.

Name the original reference **`ELF-Base`** to avoid confusion with historical gradient-estimator Arm A. Use the released original ELF-B OWT checkpoint and the **same EMA weights previously used for local A evaluation**, not a freshly initialized model and not an adapted encoder. The retained local-A checkpoint provenance names `embedded-language-flows/ELF-B-owt-torch`, revision `146f84133c1389bfd4ef47f14ec7a955da22faa7`, with original scalar normalization mean 0 / std 0.2. Verify the actual retained manifest, architecture, tokenizer, checkpoint/EMA hashes and metadata rather than trusting a filename. Its recorded original update count is 95,085; the later five-loss models reached 95,090. Do not alter either to make metadata look identical.

The inspected public integration reference is `yashizhang/ELF@d2070e21e866ce6833ea02a8a891e5c3af8cc5a5`. Important paths are `src/train_step.py`, `src/modules/model.py`, `src/utils/generation_utils.py`, `src/utils/sampling_utils.py`, `src/utils/train_utils.py`, `src/utils/muon_utils.py`, and `src/configs/training_configs/train_owt_ELF-B.yml`. Local improvements may be newer; record any differences, reuse validated infrastructure, and preserve model mathematics. The public `main` branch is not a substitute for the local study manifests.

If an indispensable checkpoint is unavailable, report the exact missing input and stop that dependent track. Do not retrain an old encoder or generator merely to replace a missing file. The previous report's G08.6 preproduction-verification limitation remains historical; this study must neither erase it nor claim to resolve it retrospectively.
## Coordination and resource policy

These three goals are coordinated workstreams, not three unrelated new training methods:

- `GOAL_ELF_1_FEW_STEP.md`: inference-only evaluation of saved `ELF-Base`, `Saved-L2`, and `Saved-L5`.
- `GOAL_ELF_2_CONTINUATION.md`: the ordinary-loss pretrained-ELF continuation control, `ELF-Continue`.
- `GOAL_ELF_3_PREDICTED_TOKEN_CE.md`: the otherwise identical intervention, `ELF-PredCE`.

Goals 2 and 3 together implement the requested small training comparison and the “make the denoiser answer to its own decoder” idea. **Do not create an additional duplicate treatment under a different name.** Reuse one `ELF-Base` evaluation, one control, and one intervention.

Each GPU job requests **8 H100s**, one training seed **42** for each new training arm. Use the actual approved cluster configuration; previous runs used account `snow.research.er`, 64 CPUs, and 512 GB RAM. Allow at most **two active eight-H100 allocations** for this campaign at once; queue other work rather than oversubscribing a node or shrinking an arm to four GPUs. Goals 2/3 may train concurrently after a common setup/smoke check. Goal 1 need not finish scientifically before training starts, and its results must not change the registered pilot hyperparameters.

Reuse downloaded models, immutable datasets, and the tested environment read-only. Use separate output roots, rendezvous/ports and job IDs. Preserve unrelated jobs. Resume only terminal failed/preempted allocations from verified checkpoints; never submit replacements for a live job. Charge each allocation once, include failed attempts, and do not add nested stage GPU-hours twice.

Implement a small shared post-training/evaluation module with an explicit arm switch, not a new experiment-management framework. A single new master plan records input/config/code hashes before production. Each standalone worker returns its results to that plan; workers must not overwrite each other's manifests. If an input or numerical issue blocks a track, report BLOCKED/PARTIAL rather than manufacturing a scientific result. Creating scripts or submitting jobs alone is not completion.
## Common generation evaluation — fixed across all tracks

Use this protocol unchanged for `ELF-Base`, `Saved-L2`, `Saved-L5`, `ELF-Continue` and `ELF-PredCE`. Checkpoint provenance differs by model; evaluation mathematics does not.

### Sampling cells

| Cell | Denoising updates N | Sampler | SDE gamma |
|---|---:|---|---:|
| ODE-4 | 4 | Existing Euler ODE | 0 / unused |
| ODE-8 | 8 | Existing Euler ODE | 0 / unused |
| ODE-16 | 16 | Existing Euler ODE | 0 / unused |
| SDE-4 | 4 | Existing SDE-inspired implementation | 1.5 |
| SDE-8 | 8 | Existing SDE-inspired implementation | 1.5 |
| SDE-16 | 16 | Existing SDE-inspired implementation | 1.5 |
| SDE-32 | 32 | Retained primary reference | 1.5 |
| SDE-64 | 64 | Retained secondary reference | 1.0 |

The **primary pilot comparison is ODE-8**. ODE-4/16 and the SDE cells are supporting comparisons; SDE-32/64 also check for high-budget regression. Do not silently redefine the primary result after seeing scores. The change of gamma at 64 reproduces the historical reference; do not call the full SDE row a pure step-count-only sweep. Do not add a gamma, time-schedule, checkpoint, precision, or temperature search.

Keep latent length 1024, logit-normal sampling times (`P_mean=-1.5`, `P_std=0.8`), noise scale 2, conversion denominator floor 0.05, learned self-conditioning, final decoder-mode call, final argmax, and original EOS masking. Ordinary CFG is fixed to 1. It was verified inactive for unconditional generation in the retained implementation; SC-CFG is the active learned scale and must also reach the final decoder. Do not interpret SC-CFG=0 as disabling self-conditioning. Do not repair/reparameterize the SDE update as part of this study. Audit finite low-N states and retain existing clipping semantics.

**N counts denoising updates, not all inference work.** Instrument actual model calls and report the final decoder forward separately. With the retained learned single-pass guidance implementation, expect approximately N+1 model forwards; verify rather than infer this from a label. Report any deviation.

### Bounded guidance search and confirmation

For every model/cell, screen the same SC-CFG grid:

`[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]`

Use **250 requested sequences**, screening seed **10**, per point. This is a deliberately smaller fixed grid for this pilot, applied identically to all models. No adaptive refinement or out-of-range extrapolation is authorized.

Retain at most **two** points per model/cell for confirmation:

1. SC-CFG=3, always.
2. Among screened points with mean entropy in `[5.10,5.20]`, choose the lowest GenPPL; break ties by lower repetition, then lower SC-CFG. If no point is in the band, choose the point closest to the band, then lower GenPPL, lower repetition, lower SC-CFG. Distance to the band is zero inside and the nearest-boundary distance outside. If this duplicates SC=3, keep only that one point; do not fill an extra slot just to exhaust a budget.

Publish the empirical nondominated points in (GenPPL lower, entropy higher, repetition lower) but do not discard dominated points. The entropy-band selection is an operating-point convention, not a semantic-quality guarantee. Freeze all choices for a track before its confirmation begins; never substitute a new point after confirmation. Goals 2/3 freeze their selections jointly, independent of confirmation results.

Confirm every selected point with **1,000 requested outputs for each of seeds 20, 21, 22**. A reused result is valid only when its entire checkpoint, sampler, scale, random-stream/batch partition, precision and evaluator contract matches; otherwise generate a new measurement. Screening is not a final result. Do not pool historical and new seeds, or conflate the published A reference with a new local measurement.

Use common random numbers across model/scale comparisons with the same cell: initial latents, logit-normal grids and SDE noise. Reset all relevant Python/NumPy/Torch CPU/CUDA and explicit-generator states. Keep sample-ID/rank/batch assignments fixed (the retained 250/1000-output layouts are suitable). Verify execution-order independence with a small A–B–A replay. Common streams do not imply identical paths across different N or ODE/SDE. Warm-up/compilation and latency tests use disjoint streams.

### Metrics and latency

Reuse the evaluation-only GPT-2 Large checkpoint, revision `32b71b12589c2f8d625668d2335a01cac3249519`, and the retained scoring implementation, precision, preprocessing, masking, batch size and 1024-token cap. Do not use the old 11B training teacher.

- **GenPPL**: exponential of the retained total weighted evaluator NLL divided by its total scored-token weight, computed separately per inference seed; not mean sentence perplexity and not ELF held-out likelihood.
- **Entropy**: mean per-output unigram entropy on the retained post-cap GPT-2 tokens.
- **Repeated 4-grams**: mean per-output `1 - unique_4grams/total_4grams` on the same tokens, undefined below four tokens. Report fractions/percentages and percentage-point differences unambiguously.
- Retain requested/generated/nonempty/scored/undefined counts, exact duplicate rates, before/after-cap lengths, and every output. Empty outputs remain in the generation count and follow the previous scorer's exclusion rules; never assign them zero NLL or drop their existence.

Report confirmation mean, sample SD and SE over the three seed-level metrics, and paired seed differences. These are inference-seed variations, not training-seed uncertainty. Preserve screening and confirmation separately. Show all observed points, including bad or repetitive ones, and fixed qualitative samples (seed 20, IDs 0–2) without selection.

For each confirmed point, measure warm synchronized **generation-plus-final-decoding latency**, excluding model loading, compilation and GPT-2 scoring. Report both batch-1 latency on one H100 and generation throughput at a fixed documented batch layout on the eight-GPU allocation, using the same layout across arms. Use at least 5 warm-up and 20 timed repetitions, or report the actual smaller completed count and its limitation. Do not include T5 encoding in unconditional generation latency if it is not executed. No speedup claims from steps alone; report actual calls, latency and useful generated tokens/second alongside lengths and empty rates.

Use separate plots by sampler/cell and a table of measured quality-versus-cost operating points. A lower-step model “matches” a higher-step model only based on actually measured comparable entropy/repetition and GenPPL; no interpolated equality or complete-frontier claim. As a transparent descriptive filter, flag pairs with `|delta entropy| <= 0.02` and `|delta repetition| <= 1 percentage point`, then show all metric deltas and inference uncertainty rather than converting that filter into a statistical significance test. If no comparable points exist, state that.

## Execution and diagnostic checks

1. Resolve and freeze an `inputs.json` manifest binding all three final EMA checkpoints to their own original encoder/tokenizer/normalization metadata. Hash-match the new L2 to the actual five-loss report. No normalization refit is allowed. Unconditional generation may not need an encoder forward; still preserve the matching artifact identities.
2. Reuse the tested evaluator and source environment. Run a small replay of the retained 32/64-step SC=3 local-A reference before the broad sweep. Explain tolerable numerical changes versus actual configuration drift; fix a real loading/scoring error before generating the study.
3. Verify each 4/8/16-step sampler has the requested number of updates, the final decoder-mode forward, correct scale propagation, finite latents/logits and unchanged EOS behavior. Keep the existing random logit-normal schedule; do not replace it with a uniform grid just because N is small.
4. Run the fixed screen, freeze choices, run fresh-seed confirmation and latency measurement, then release resources. Across three models and eight cells, the screen is **168 settings / 42,000 requested outputs**. Confirmation is at most **48 settings * 3,000 = 144,000 outputs**; duplicates in the selection reduce that. These are maxima, not a requirement to fill redundant slots.
5. Keep all outputs and explicit failures. If a saved model fails numerically at a low N, record that outcome; do not silently alter its noise schedule or discard it.

## Required results

Produce `FEW_STEP_RESULTS.md`, per-seed/per-example data, aggregate tables, frozen selections, latency/call-count tables and separate measured trade-off plots. Include:

- Same-step/same-sampler/same-SC comparisons against `ELF-Base`.
- Measured near-matched diversity/repetition comparisons using each model's own screened guidance.
- Cross-budget comparisons: adapted 4/8/16 versus base 4/8/16/32/64, restricted to actually measured cells and accompanied by all deltas.
- Whether any benefit is confined to ODE/SDE, a single guidance point, shorter outputs, higher repetition or lower entropy.
- The full newly measured `ELF-Base` guidance points, not only the old SC=3 anchors. Keep the published paper point separate.

No claim of few-step distillation or novelty is warranted from this inference-only comparison. If neither saved model improves a useful quality–cost operating point, say so and stop; do not start another encoder adaptation. Deliver verified artifact paths and total allocation GPU-hours. Goal 1 is complete only when the measurements and report exist, or with a clearly marked partial report for genuinely unavailable inputs.

## Source references

- Supplied report: `Pasted text(2).txt`, “Method B: final five-loss comparison”; especially checkpoint identity, retained paths, metric definitions and the distinction between new L2 and historical Method B.
- Supplied retained report: “C/D inference-only guidance study”; local-A released checkpoint identity, sampling/evaluator contract and ordinary-CFG inactivity.
- ELF paper: `https://arxiv.org/html/2605.10938v2` (shared denoising/decoding and native reconstruction; this goal does not claim that intermediate token supervision is a new general concept).
- Native training path: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/train_step.py`
- Final decoding and sampling: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/utils/generation_utils.py`
- Native defaults: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/configs/training_configs/train_owt_ELF-B.yml`
- Optimizer/EMA: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/utils/train_utils.py` and `src/utils/muon_utils.py` at the same revision.

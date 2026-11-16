# GOAL ELF-2 — Matched ordinary-loss post-training control

## Objective and relation to Goal 3

Run a **small post-training pilot from original pretrained ELF**, without modifying its training objective. This supplies the control needed to determine whether Goal 3's added predicted-latent token CE helps beyond simply continuing training.

The three-way scientific comparison is:

| Label | Model treatment |
|---|---|
| `ELF-Base` | Original released checkpoint, no updates; shared with Goal 1 |
| `ELF-Continue` | Same starting weights + 2,000 updates of existing ELF losses; this goal |
| `ELF-PredCE` | Same starting weights + same 2,000 updates + added predicted-latent decoder CE; Goal 3 |

The earlier “small directly relevant comparison” and “make the denoiser answer to its own decoder” are the control/treatment sides of the **same** experiment. Goal 2 owns common setup and the control; Goal 3 owns the intervention. Do not launch the intervention twice. Do not train T5 again or initialize from L2/L5.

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
## Matched post-training contract for Goals 2 and 3

The following are **proposed bounded-pilot settings**, not claims that they are optimal or identical to original pretraining. Freeze them before either arm trains. The only treatment-specific change is `lambda_pred_ce` (0 versus 0.05) and the extra computation required for that term.

| Setting | Both new training arms |
|---|---|
| Initial ELF parameters | Exactly the `ELF-Base` released EMA weights used by Goal 1, installed as live trainable weights |
| Encoder | Original pretrained T5-small, frozen and eval throughout; matching original tokenizer |
| Latent normalization | Original mean 0 / std 0.2; do not refit |
| Updated parameters | Existing ELF backbone and both existing heads; no new module |
| Additional optimizer updates | **2,000**, one seed **42** |
| Data | Existing authors' OWT release, same pinned examples/order in both arms |
| Effective batch | **512**; 64 per rank on 8 H100s; accumulation 1 where feasible |
| Sequence length | **1024** |
| Optimizer | Existing Muon + auxiliary Adam implementation/parameter grouping; weight decay and other group defaults unchanged |
| Learning rate | Explicit absolute peak **1e-4**, 100-update linear warm-up, cosine decay to **1e-5** at update 2,000; no `blr` auto-rescaling |
| Gradient clipping | Global norm 1.0 |
| Precision/dropout | Retained FP32 weights/optimizer and BF16 forwards; original ELF dropout configuration unchanged |
| EMA for this short pilot | Initialize from the same loaded weights; **decay 0.99** for both arms |
| Recovery saves | Every 250 updates |
| Diagnostic milestones | Updates 0, 500, 1,000, 2,000 |
| Primary evaluated checkpoint | **Final update-2,000 EMA**, not the best intermediate checkpoint |

The faster common EMA is explicit: the original 0.9999 decay would retain about 82% initial-shadow weight after only 2,000 updates. The pilot uses 0.99 to avoid predominantly evaluating the starting shadow. This is shared across control/treatment, not a tuned advantage for either arm. Retain final live weights for provenance; do not search live versus EMA for the best result.

This is **weight-initialized post-training**, not an exact resume of original pretraining. Start new optimizer/momentum state, new schedule and a local post-training counter at zero in both arms. Keep the original checkpoint's provenance in a separate field. Do not let original `epoch=5` make the trainer immediately exit; do not auto-resume from an unrelated output directory. Restarts of these new runs must restore their own optimizer, EMA, sampler cursor and RNG state.

Preserve the existing base objective, including per-example 0.2 decoder / 0.8 denoiser choice, decoder-mode corruption, denoiser time distribution, self-conditioning setup and stop-gradients, training-time learned guidance, velocity-conversion floor, masks, loss reductions and optimizer grouping. Do not remove native decoder CE when adding predicted-latent CE. The new term is not a change to the branch probability or an upweighting of existing decoder CE. Preserve the base distributed reduction as executed; do not silently “clean up” legacy loss mathematics in only one arm.

Use the same deterministic OWT permutation and first 1,024,000 example visits for both arms (2,000 * 512), giving 1,048,576,000 nominal token positions; log actual nonpadding positions separately. Choose the same 512 diagnostic rows from a disjoint part of this permutation and exclude them from this pilot's update batches. Label them **post-training-disjoint**, not guaranteed unseen during original pretraining. Reuse the old data release; do not introduce a new dataset/filter or retokenize OWT.

Keep base random decisions paired by update/example across arms, and use an independent stream for auxiliary row selection. Added forwards and diagnostics must not advance the next update's base corruption/branch/noise streams. Preserve the original dropout settings; RNG isolation is not dropout disabling. A single joint loss/backward/optimizer step is required; do not perform an extra optimizer step for the new term.

Primary scope is the complete fixed 2,000-update pilot. Do not silently extend to five epochs, add an alpha/LR/time-range sweep, adapt T5, introduce AR rewards, Gumbel/REINFORCE, extra decoder copies, adapters, distillation, or truncated-rollout training. Numerical/infrastructure failure must be documented and may be resumed after a verified implementation fix; a bad metric is not permission to change the objective mid-run.

## Control implementation

Set `lambda_pred_ce=0`. Use the existing native ELF train step and all native losses unchanged. The control must not call the new decoder-on-prediction path during optimization merely to emulate the treatment's wall time. Matched updates/data are the intended control; report the treatment's extra compute separately.

The common harness may expose tensors needed by Goal 3, but when the new coefficient is zero it must preserve the base forward loss and gradients for a fixed batch/RNG state. Write a focused comparison against the unchanged training step before production. Do not leak ground-truth tokens into self-conditioning or reuse a T5 decoder from adaptation.

Resolve the pretrained loading correctly: strict-load the verified original EMA tensor dictionary as the live model, clone it into the new short-pilot EMA, initialize fresh Muon/aux-Adam state and schedule, and start the additional-update counter at zero. Assert that `ELF-Continue` and `ELF-PredCE` start with identical model/EMA hashes, encoder hash, normalization, data permutation, and base random schedules. Old pretraining optimizer state is not an input to either pilot.

Save a single common `POSTTRAIN_PLAN.json` with the fixed budget, initialization, data/evaluation contracts and explicit settings shared with Goal 3. If the paired intervention is delayed, the control can finish independently; do not hold idle GPU resources. Complete the control regardless of whether its own early scores look better or worse.

## Shared held-out diagnostics and training validation

Before production, use one disposable shared eight-H100 smoke allocation, approximately 20–50 updates per code path, not two full setup campaigns. Both arms must use the same approved training contract and load the identical initial parameter hash. Verify finite losses, memory, optimizer/EMA movement, T5 immutability, data/RNG pairing, correct distributed reductions, and a checkpoint-resume check. Smoke weights must not become a production initialization.

At 0/500/1,000/2,000 updates, use the fixed post-training-disjoint rows and fresh, fixed diagnostic noise at `t=[0.1,0.3,0.5,0.7,0.9]`. Measure:

- Existing native denoiser loss and native decoder-mode CE under the original conventions.
- Token CE/accuracy after passing a denoiser-predicted normalized latent through the actual ELF decoding mode at time 1.
- The analogous decoder accuracy on true clean latents, for context; do not mix it into the training objective.
- Loss/gradient finiteness and, for the intervention, raw/weighted auxiliary CE, its encoder-free gradient route and component gradient norms on a bounded subset of updates.

Use identical masks, actual input IDs, noise and decoder/sc-guidance settings for all checkpoint diagnostics; a clear fixed SC-CFG=1 diagnostic is acceptable when declared. No ground-truth clean latent or token is supplied as self-conditioning. These diagnostics establish recoverability under known forward-corrupted examples, **not unconditional generation quality**. Maintain a separate final generation evaluation. Do not select checkpoints using these diagnostics.

Retain each measured result and enough source/model/RNG metadata to reproduce the test. Do not claim bitwise production reproducibility if only deterministic-backend smoke replay passes. Budget measurements include the full update (data, encoder, native losses, auxiliary branch when present, backward, optimizer and communication). Report equal update/data budgets and unequal compute honestly.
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

## Required result and coordination

Evaluate the final 2,000-update EMA with the common screen/confirmation protocol. One model gives **56 screen settings / 14,000 outputs**, and at most **16 confirmation settings / 48,000 outputs**. Goals 2/3 freeze their confirmation choices together before either confirmation runs. Do not use Goal 3 confirmation outcomes to choose a more favorable control scale.

Publish `CONTINUATION_RESULTS.md` with all base/control results, diagnostic trajectories, actual data exposure, final live/EMA checkpoint hashes, optimizer/schedule state, runtime and allocated GPU-hours. The original comparison point is the untouched loaded `ELF-Base` weight set, not the pretraining live weights when those differ from the released EMA.

When Goal 3 completes, reuse these outputs in one combined `POSTTRAIN_RESULTS.md` comparing **Base vs Continue vs PredCE**. Do not rerun this control just to put results in another directory. A treatment gain relative to Base but not Continue is not evidence for the added token loss. One seed is an exploratory pilot, not a training-variance study.

Stop after the fixed pilot and report. No extension, LR sweep, new seed, or original-T5 adaptation is authorized. The final decision can recommend a larger follow-up, but must not launch it automatically.

## Source references

- Supplied report: `Pasted text(2).txt`, “Method B: final five-loss comparison”; especially checkpoint identity, retained paths, metric definitions and the distinction between new L2 and historical Method B.
- Supplied retained report: “C/D inference-only guidance study”; local-A released checkpoint identity, sampling/evaluator contract and ordinary-CFG inactivity.
- ELF paper: `https://arxiv.org/html/2605.10938v2` (shared denoising/decoding and native reconstruction; this goal does not claim that intermediate token supervision is a new general concept).
- Native training path: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/train_step.py`
- Final decoding and sampling: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/utils/generation_utils.py`
- Native defaults: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/configs/training_configs/train_owt_ELF-B.yml`
- Optimizer/EMA: `https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/utils/train_utils.py` and `src/utils/muon_utils.py` at the same revision.

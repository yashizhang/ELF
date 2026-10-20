# GOAL — Conditional corruption SIGReg for T5 → ELF

## Objective and scope

Implement and run three matched experiments in `yashizhang/ELF`. Continue pretraining the **original pretrained T5-small encoder–decoder** on the existing C4 stream with its native span-corruption loss, adding a conditional SIGReg loss over independently masked views of the same source block. Then freeze each final encoder, train a fresh ELF-B on the existing OpenWebText dataset, and evaluate generation with the existing guidance-study infrastructure.

The hypothesis is that discrete corruption should induce a noise-dependent Gaussian neighborhood in latent space. This is **not** the previous pooled clean-token SIGReg objective and **not** the previous cross-view consistency objective.

Keep the implementation simple: ordinary PyTorch operations, the existing model and training recipe, and one new grouped loss. Leave ordinary T5 dropout unchanged on every adaptation forward, including the clean reference. No special training/evaluation-mode switches inside the new objective.

Run exactly these three configurations, with one training seed each:

| ID | Name | Additive SIGReg coefficient `beta` | Auxiliary time distribution | Corrupted views per parent | Training seed | Allocation |
|---|---|---:|---|---:|---:|---|
| G1 | Reference | 0.05 | Uniform(0.01, 0.99) | 32 | 42 | 8 H100s |
| G2 | Weaker regularization | 0.01 | Uniform(0.01, 0.99) | 32 | 42 | 8 H100s |
| G3 | Endpoint sensitivity | 0.05 | Uniform(0.05, 0.95) | 32 | 42 | 8 H100s |

Each configuration receives **10B nominal adaptation positions**, followed by its own five-epoch ELF-B run. The final fixed-budget encoder is used downstream; intermediate diagnostics are not a checkpoint-selection or promotion competition. This replaces the earlier four-configuration/two-promotion proposal.

Do not add uniform-replacement variants, additional training seeds, Arm B, from-scratch T5, dropout ablations, an EMA teacher, a learned projector, pairwise consistency, or a fourth hyperparameter setting. A failed objective or negative generation result is an informative result, not authorization to expand the sweep.

## 1. Start from the completed study, not a new implementation

Repository: `https://github.com/yashizhang/ELF`.

The inspected completed-study base is `guidance-sweep-cd` at:

```text
d2070e21e866ce6833ea02a8a891e5c3af8cc5a5
```

Create a new experiment branch, for example `conditional-sigreg`, from that base. First inspect the actual working tree and any newer user changes; preserve them rather than resetting or force-checking out over them. Record the actual base and execution commit. Leave `main`, the completed C/D branch, old results, old checkpoints, and the completed guidance study intact. Archive the previous root GOAL before installing this one; do not rewrite historical reports to describe the new experiment.

Reuse the existing pinned T5/Transformers and LeJEPA source checkouts, C4/OWT data, original T5 checkpoint, normalization artifact, environment locks, compiler setup, encoder export, ELF integration, scheduler wrapper, and scoring utilities. Do not create another T5 implementation or another ELF port.

Relevant existing files include:

```text
src/configs/t5_adaptation/common.yml
src/configs/t5_adaptation/sources.json
src/t5_adaptation/train.py
src/t5_adaptation/objectives.py
src/t5_adaptation/corruption.py
src/t5_adaptation/elf_integration.py
guidance_sweep/
```

Prefer a small new project-owned grouped-objective module and explicit configuration support in the existing runner. Preserve legacy C/D behavior. Do not refactor unrelated upstream code or replace the existing data/scheduler infrastructure with a new framework.

**Legacy traps to avoid:** the old objective disables dropout for clean states, hardcodes `0.05`, pools token samples across ranks, and chooses the encoder-only model for non-C arms. Its production validator and component-gradient diagnostics also contain old fixed settings. All G1/G2/G3 runs must instead instantiate the full `T5ForConditionalGeneration`, use their actual `beta`, retain dropout everywhere during adaptation, and use the grouped estimator below. Do not call the old pooled `make_sigreg()` helper unchanged or globally monkey-patch it in a way that changes old experiments.

## 2. Preserve the data and ordinary T5 training branch

Start every run from the same pinned original `google-t5/t5-small` weights and tokenizer, never from C, D, FLAN, T5-v1.1, or an ELF checkpoint. Train the full T5 encoder–decoder, including its shared embeddings and normal trainable scales.

Use the existing immutable C4 training prefix and existing C4 validation split. Preserve source order, packing, document-boundary handling, tokenizer, and native span-corruption implementation.

- Source blocks contain **568 packed positions** before the final appended EOS.
- Clean and length-preserving auxiliary inputs contain **569 positions**, including that EOS.
- In the boundary-free canonical native T5 case, span corruption maps 568 source positions to 512 encoder positions and 114 decoder-target positions.
- The existing boundary-aware native collator can have different actual lengths; retain its behavior and do not truncate labels or change packing to force the canonical lengths.
- Internal EOS and other originally excluded special positions remain in the inputs. They are not eligible for auxiliary corruption or the grouped residual coordinates. Record each block's actual eligible count; do not claim it is always exactly 568.

The ordinary reconstruction branch remains unchanged: native T5 span corruption at noise density 0.15 and mean span length 3; unique span sentinels and span compression; existing targets and valid-target CE reduction. Its corruption rate does **not** become `1-t`. The sampled `t` belongs only to the new auxiliary branch.

No additional C4 download or new data preparation is needed when the existing pinned artifacts validate. Shared artifacts are read-only inputs to the three runs.

## 3. The new grouped objective

### 3.1 Parent selection and view construction

Retain a global reconstruction batch of 512 examples: 64 on each of eight ranks, with one optimizer update per batch.

For the auxiliary loss, uniformly select **one parent block from each rank's reconstruction batch**. This gives eight independent parent groups per update. Subsampling parents controls compute; it does not pool their distributions. Use the same parent-selection and corruption random streams across configurations, keyed independently of dropout/model RNG consumption.

For each selected parent `x`:

1. Sample one `u ~ Uniform(0,1)` and set `t = eps + (1 - 2*eps)*u`, using that run's `eps`.
2. Generate **32 independently masked views**. At each originally eligible token position, independently replace the token with the tokenizer's existing `<extra_id_0>` with probability `1-t`.
3. Keep all positions: no deletion, span compression, reordering, new vocabulary entry, or varying source length. Repeated sentinels are intentional.
4. Preserve original EOS, padding, and other excluded special-token positions. Newly masked positions remain valid attention positions and remain included in the auxiliary residual; do not exclude them because their replacement is a sentinel.
5. Do not force an exact mask count, reject all-clean/all-masked views, deduplicate masks, or resample collisions. Those operations would change the specified corruption channel.
6. Form one auxiliary encoder batch consisting of the **one clean row plus its 32 corrupted rows**. Every row uses ordinary train-mode T5 behavior and dropout 0.1.

One GPU therefore processes 33 auxiliary encoder rows, not 33 extra encoder–decoder rows. The decoder is needed only for the ordinary reconstruction branch. Do not run 32 auxiliary views for every reconstruction example.

### 3.2 Shared stochastic clean reference

Compute the clean embedding once in that auxiliary batch and reuse its realized value for all 32 residuals. The clean row is uncorrupted text, **not a dropout-free or deterministic reference**.

Let `mu0` and `sigma0` be the existing fixed scalar C4 normalization measured using the original encoder. Validate and reuse that artifact for all three runs; do not recalibrate it during adaptation. Define normalized states:

```text
H0 = (Enc_theta(x; ordinary dropout).float() - mu0) / sigma0
Hk = (Enc_theta(masked_view[k]; ordinary dropout).float() - mu0) / sigma0
```

Let `J(x)` be the original ordinary-token positions eligible for corruption. Keep all encoder feature coordinates at those positions. With `s = 2.0`, construct:

```text
R[k] = flatten((Hk[J(x)] - t * H0[J(x)]) / ((1 - t) * s))
```

The shape is `[32, D_x]`, where `D_x = len(J(x)) * 512`. The flattening order is identical for all views and the reference. This specifies a **sequence-level random-projection test** over the selected valid coordinates, not a pool of token samples. Do not average tokens into a sentence vector or substitute per-token marginal Gaussian tests for this objective.

The intended approximate target, in normalized coordinates, is a Gaussian cloud with center `t*H0` and covariance `(1-t)^2*s^2*I`. Since H0 is stochastic and shared, interpret it as the center realized for this parent group. This is an empirical loss on the group, not a guarantee of exact conditional Gaussianity or independent joint sequence coordinates.

Gradients flow through **both** H0 and every Hk. No detach, stop-gradient target, teacher, stochasticity schedule, reference averaging, or special mode switching. No separately sampled Gaussian target batch is needed.

Sample directly from the truncated uniform distribution rather than clamping samples from Uniform(0,1). Form t, normalization, residuals, projections, and SIGReg in FP32 with autocast disabled for those operations. The encoder forward retains the existing BF16 autocast. The specified ranges already keep the denominator positive; do not add active residual clipping, endpoint loss reweighting, or a denominator floor that changes the stated path.

### 3.3 SIGReg definition and reduction

Use the pinned LeJEPA sliced Epps–Pulley statistic with these fixed numerical choices:

| Quantity | Value |
|---|---:|
| Corruption samples per conditional distribution | 32 |
| Random unit projection directions | 256 |
| Quadrature points | 17, uniformly spaced on [0,3] |
| Integration | Upstream symmetric trapezoid convention |
| Projection reduction | Mean |
| Parent-group reduction | Mean |

For one parent, project its residual matrix onto fresh unit Gaussian directions `A` of shape `[D_x,256]`. Each column is normalized in that parent's valid coordinate space. The result is `Y = R @ A`, shape `[32,256]`.

For quadrature nodes `q_j`, define:

```text
c[p,j] = mean_k cos(q_j * Y[k,p])
b[p,j] = mean_k sin(q_j * Y[k,p])
phi[j] = exp(-q_j**2 / 2)
```

With `delta = 3/16`, use weights `w_j = 2*delta*phi[j]` internally and `w_j = delta*phi[j]` at the two endpoints, matching the pinned implementation. The group statistic is:

```text
S_parent = 32 * mean_p sum_j w_j * ((c[p,j] - phi[j])**2 + b[p,j]**2)
```

Preserve the **32-sample multiplier**. It is not 256 pooled token samples, 33 rows including the reference, or `32 * world_size`. Do not divide by sequence length a second time or normalize each group by its empirical moments. The fixed center and scale are part of the hypothesis.

A short project-owned implementation of this calculation is appropriate. Retain source attribution and test it against the pinned upstream implementation in single-process mode with identical projected samples. No elaborate regularizer framework is needed.

**Distributed grouping is essential.** Each rank owns a complete, different parent group. Do not all-reduce characteristic functions across ranks before computing their discrepancies. Compute the local parent statistic first. With one parent per rank and standard DDP gradient averaging, backpropagating the local group statistic gives the required mean over eight parents. All-reduce detached scalar values only for logging. Keep the ordinary CE's existing global valid-target-token weighting. Test this distinction explicitly.

The full objective is exactly:

```text
loss = native_span_ce + beta * grouped_sigreg
```

`beta` is additive, not a convex-mixture coefficient. There is no clean-token SIGReg, pairwise MSE, or additional reconstruction branch for the auxiliary masked views.

## 4. Fixed optimization, exposure, and reproducibility

Reuse the inspected continuation settings:

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Peak learning rate | 1e-4 |
| Minimum learning rate | 1e-5 |
| Warmup | 500 optimizer updates |
| Schedule | Existing warmup followed by cosine decay |
| Betas / epsilon | (0.9, 0.999) / 1e-8 |
| Weight decay | 0.01, retaining existing bias/norm exclusions |
| Gradient clipping | Existing global norm cap 1.0 |
| Global / local reconstruction batch | 512 / 64 |
| Gradient accumulation | 1 |
| Parameters / optimizer state | FP32 |
| Model forward | Existing BF16 autocast |
| Training seed | 42, with existing rank-dependent stochastic streams |
| Dropout | Original 0.1 on every adaptation forward |

Preserve the existing data, corruption, and projection seed conventions where applicable. Use explicit reproducible auxiliary RNGs for parent choice, t, masks, and directions. G1/G2 use identical draws. G3 maps the same base uniform draws into its different time interval; masks consequently need not be identical. Do not reseed dropout before every view or reuse a dropout mask deliberately.

A nominal position is the existing accounting unit: 512 per reconstruction source example, counted once. Auxiliary views and the additional clean pass increase compute, not distinct-source exposure.

At global batch 512, each full adaptation run has:

```text
38,147 optimizer updates
19,531,264 source-example visits
10,000,007,168 nominal positions
11,093,757,952 packed source positions before the appended EOS
```

Actual ordinary tokens, decoder targets, auxiliary source groups, mask counts, encoder rows, and total encoder positions must be logged separately. Preserve raw-versus-nominal accounting rather than rounding away the final-update overshoot.

Retain checkpoints at initialization, update **3,815** (first reaching 1B), update **11,445** (first reaching 3B), and update **38,147** (10B). Keep the existing rolling recovery checkpoint cadence. All schedules are parameterized for the full 38,147 updates from the start; these are not successive short runs with reset schedules.

All three runs start from identical original T5 weights. Checkpoint optimizer/scheduler state, data cursor, counters, and all relevant RNG states for faithful resume. Diagnostics and compile/smoke checks use saved/restored or disjoint RNG streams, so their scheduling does not alter training.

## 5. Diagnostics: small, shared, and not another training scheme

Run common diagnostics at initialization and the 1B/3B/10B milestones. Do not gate successful runs on arbitrary auxiliary-loss thresholds or select checkpoints using generation results.

Use a fixed held-out C4 parent set and the same diagnostic grid for all three:

```text
t = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
```

For a concrete bounded diagnostic, use 64 held-out parent blocks, 128 fresh corrupted views per parent/t, and 512 fresh projection directions. Process groups sequentially or in small chunks without gradients. The grouped diagnostic retains ordinary dropout on all rows, including the one reference; it estimates the training objective's stochastic channel. This requires no special clean-reference handling. Save and restore diagnostic RNGs and training state. Standard held-out CE, frozen-encoder diagnostics, export, and downstream inference use their usual evaluation behavior.

Report per t:

- Grouped SIGReg under the fixed evaluation sample count, alongside genuine Gaussian reference groups of the same size/dimension/projections. Do not equate a raw 128-view statistic with the raw 32-view training statistic or expect the finite-sample Gaussian statistic to be zero.
- Projected residual mean/variance, clean/raw latent norms, finite-value checks, actual masking fractions, and duplicate-mask/all-clean/all-masked fractions.
- Unweighted and weighted auxiliary-loss contributions. Retain occasional native-CE versus beta-scaled auxiliary encoder-gradient norms using the existing diagnostic machinery with the correct run-specific beta.

Measure native span CE and clean representation spectra/norms using the existing held-out protocol, including the existing 569- and 1024-position diagnostics where applicable. Reuse the matched frozen-encoder token-readout diagnostic for original/G1/G2/G3 at the final milestone; do not treat it as a new adaptation arm or as a generation metric. Preserve contextual/representation diagnostics already available without building a new benchmark suite.

Keep logging compact: ordinary progress, native CE, group loss, weighted group loss, t-binned summaries, throughput, memory, and checkpoints. Do not add per-token W&B tables or a new logging framework.

## 6. Downstream ELF-B for every completed setting

For each final 10B encoder:

1. Export the raw adapted encoder and unchanged tokenizer using the existing export/reload checks. Do not bake the fixed C4 normalization into the exported model.
2. Compute its separate scalar OWT normalization on the same existing training-only calibration rows, at length 1024 with the same validity convention. These new per-encoder constants are used only downstream and are not retroactively applied to adaptation.
3. Load the export through the validated `encoder_model_name` path, freeze it, and place it in evaluation mode for ELF. Keep the existing identity/frozen-weight checks. Do not rely on the unused legacy `encoder_checkpoint` field.
4. Train a **fresh ELF-B**, seed 42, for the existing five OWT epochs with effective batch 512 and the unchanged learning rate, optimizer, architecture, decoder objective, noise scale, time distribution, EMA, and data loader.
5. Use a new output root per setting. Verify identical initial ELF states across G1/G2/G3 and prevent accidental auto-resume from A/C/D or another G run.

For the inspected OWT artifact/loader this is **95,090 ELF updates**. Derive and validate the count from the retained dataset and sampler rather than substituting the rounded paper count. Preserve the existing documented last-batch padding repeats; do not silently change the sampler in this study.

Do not update the T5 encoder during ELF training. No grouped SIGReg is run during ELF training or generation. Use the final epoch-5 ELF EMA state for evaluation. Disable expensive intermediate generation as in the previous full runs; do not conduct a checkpoint sweep.

## 7. Generation evaluation and limited guidance search

Reuse the completed guidance study rather than introduce a new sampler or evaluator. Evaluate every completed G setting with:

```text
Primary:   32 SDE steps, gamma = 1.5
Secondary: 64 SDE steps, gamma = 1.0
Both: latent length 1024, original logit-normal schedule,
      denoiser noise scale 2, ordinary CFG = 1,
      original final argmax/EOS handling and pinned GPT-2 Large scoring
```

The old study numerically established that ordinary CFG is inactive for these unconditional inputs. Keep it at 1; SC-CFG remains the active search dimension. Preserve SC-CFG's effect on both denoising and final decoding. Do not label SC-CFG 0 as disabling self-conditioning.

Use the existing bounded screening/confirmation design, with no training feedback:

- Screen SC-CFG `[0.5,0.75,1,1.25,1.5,2,2.5,3,4,5]`, 250 texts per setting, seed 10, for both samplers and each model.
- Reuse the existing predeclared trigger for the additional scales 0 and 0.25; label them out-of-training-range. No new SDE-gamma, time-grid, decoding-temperature, or checkpoint search.
- Reuse the completed study's selection rule: preserve the SC-CFG 3 anchor, a highest-entropy nondominated point, and the best point in the predeclared A entropy neighborhood or its specified fallback. Deduplicate to at most three scales per model/sampler. Freeze the selections before confirmation and do not revise them after seeing confirmation results.
- Confirm with 1,000 requested samples per scale for each of inference seeds 20, 21, and 22. These are inference seeds, not additional training seeds.

Copy and retain the exact existing search rule and target interval in the new study manifest, rather than rewriting them implicitly. Keep published A and measured local A separate; use the sampler-matched local A anchor for comparisons. Reuse prior A evaluations when checkpoint, sampling, scoring, and seed protocols match. The two anchors are not a complete A frontier. If a comparable A replay is necessary after a justified implementation change, run only that inference check and label it separately; do not retrain A or B.

Retain all screened and confirmed outcomes, including dominated ones. Report GenPPL, mean per-sample unigram entropy, repeated 4-gram fraction, adjacent repetition, exact-text duplicate fraction, lengths before/after the scoring cap, empty-output counts, and fixed qualitative samples. Preserve the original metric definitions and GPT-2 evaluator revision.

Use aggregate-token NLL to compute each seed's GenPPL, not mean per-text PPL. Report mean, sample SD, and SE across the three seed-level metrics. Count every requested/generated text, retain empties in counts, and report any exclusions or scoring failures. Do not silently discard bad or repetitive outputs.

Use the same recorded stochastic streams across comparable configurations, as in the completed sweep. Fixed qualitative examples are seed 20, IDs 0/1/2 for every confirmed setting, without quality selection. Report both matched-entropy comparisons when supported and repetition/coherence evidence; lower GenPPL alone is not success.

## 8. Execution and resource discipline

Submit three independent workflows, each explicitly requesting **8 H100 GPUs** using the existing EAI launcher and account **`snow.research.er`**. Retain the known working CPU/RAM/container/compiler settings after checking current availability. Let the scheduler run them concurrently or queue them; simultaneous execution requires 24 H100s. Do not oversubscribe one eight-GPU allocation with three eight-rank jobs.

Each setting's adaptation, export/calibration, ELF training, and inference may run sequentially within its allocation or as dependent stages through the existing launcher. Do not keep idle GPUs allocated while waiting for another setting. Reuse shared CPU-prepared data, not three concurrent data writers.

Before production, run focused CPU checks and a short disposable GPU smoke/throughput check of the exact grouped path. This is a correctness check, not a fourth configuration or an adaptation-budget contribution. Start each production model and its RNG/schedule fresh from the original checkpoint afterward, or use a verified exact resume of that same production run.

Default to the existing local batch and activation-checkpointing setting. If actual memory prevents execution, first use ordinary memory management/recomputation while preserving the loss, group, dropout behavior, and effective batch. Document a common implementation adjustment across the three runs. Do not silently reduce view count, split one conditional statistic into independent smaller groups, detach the reference, disable dropout, or change beta to fit memory. Report a genuine blocker instead of substituting a different experiment.

Use idempotent submission and resume. Never submit a replacement for a live job. Resume terminal interrupted runs from their verified checkpoint rather than restarting their exposure or resetting the optimizer. Fail explicitly on identity/data/normalization mismatches or nonfinite model/loss states; do not conceal divergence with sample filtering, dynamic reweighting, or parameter changes.

Measure complete-update throughput after warmup rather than reuse previous runtime guesses. Account for every allocation/attempt exactly once, including smoke checks and failures; report allocated GPU-hours separately from contained stage timings and exclude queue time. Do not add stage subtotals to their parent allocations a second time.

This is an execution goal, not merely a request for scaffolding: complete the specified stages when the execution environment permits. Report incomplete stages and blockers honestly rather than treating script creation or job submission as completed experiments.

## 9. Focused acceptance checks

Keep tests readable and reuse existing fixtures. Before the long runs, establish:

1. **Corruption and grouping:** fixed input positions; original specials unchanged; 32 views plus one center; one shared t; independent Bernoulli masks; newly masked sites included in residuals; no collision resampling.
2. **Loss math:** synthetic projected data agrees with the pinned single-process Epps–Pulley estimator; correct 32 multiplier and beta; clean reference excluded from samples; no empirical recentering/rescaling; scalar loss finite with finite gradients through both reference and corrupted states.
3. **Dropout:** every adaptation forward, including clean, retains ordinary train-mode dropout 0.1; legacy `dropout_disabled` is not entered; no per-view reseeding. Repeating identical inputs can differ, and replaying the saved RNG reproduces the stochastic computation.
4. **DDP:** the mean of eight independent parent-group losses/gradients agrees with a single-process reference over those same groups. An intentionally wrong pooled-characteristic-function implementation does not pass this test. Reconstruction CE retains its existing global token-count normalization.
5. **Runtime and resume:** all ranks participate; no unused-head/DDP failure; initialization matches the original T5; save/resume preserves the next data/t/mask/projection/dropout stream and update within the documented numeric tolerance. Component-gradient logging uses 0.01 for G2, not a legacy hardcoded 0.05.
6. **ELF integration:** exports reload correctly, per-encoder normalization is applied once, encoder weights stay frozen, ELF initialization is fresh and matched, expected budgets complete, and inference uses the final EMA state and requested scale.

A short loop, small ordinary tensors, and clear assertions are preferable to a generalized experiment-validation framework. Do not require Gaussianity or positive generation results as acceptance criteria.

## 10. Deliverables and interpretation

Keep new artifacts in a separate root such as:

```text
/home/toolkit/ELF/artifacts/conditional_sigreg/
  G1/   # adaptation, export, normalization, ELF, evaluation
  G2/
  G3/
  report/
```

Use a small study directory in Git for the resolved three configs, this specification, real run/resume commands, compact results tables, and an artifact manifest. Leave large checkpoints, raw outputs, and logs outside Git and do not upload them to Hugging Face. Do not rewrite the historical C/D or guidance-study tables.

Deliver the adapted encoder exports, final T5 and ELF checkpoints, recovery checkpoints, complete generated texts/per-seed scores, source and weight identities, training counters, diagnostics, allocation records, and a concise final report. Summarize authored/modified files and why they changed. Keep any new README to setup and run/evaluation instructions, not a long tutorial.

The final comparison must answer:

- Does weaker beta preserve language learning or downstream generation better than G1?
- Does restricting the time range improve stability or generation, and what happens on the common held-out endpoint grid?
- Does any new encoder produce a better observed GenPPL–entropy/repetition operating point after guidance evaluation?

G3 changes both endpoints; do not attribute its difference solely to high-t instability. A lower grouped statistic does not prove full conditional Gaussianity. Ordinary dropout contributes to the learned auxiliary distribution, and the clean center is stochastic. Report these as properties of the tested method, not implementation failures to be silently repaired.

Arm B remains omitted: comparisons with original A do not isolate the regularizer from continued pretraining or other implementation differences. One training seed cannot establish training-seed robustness. A local A anchor is not a complete original-model frontier. Negative or mixed outcomes satisfy the experimental goal when reported accurately.

## Source basis

The experiment matrix, unchanged-dropout decision, shared stochastic reference, and full-budget protocol above come from the agreed study design. The exact reduction and bounded implementation defaults make that design executable; they are not claimed to be proven optimal hyperparameters.

Inspected source anchors:

- Existing study base: https://github.com/yashizhang/ELF/tree/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5
- Continuation defaults: https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/configs/t5_adaptation/common.yml
- Existing training runner: https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/t5_adaptation/train.py
- Legacy C/D objective (do not copy its dropout/reduction behavior): https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/t5_adaptation/objectives.py
- Encoder/ELF integration: https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/t5_adaptation/elf_integration.py
- Pinned SIGReg statistic: https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/lejepa/univariate/epps_pulley.py
- Guidance-study protocol and outputs: the retained `guidance_sweep/` directory and the user's completed C/D inference-only guidance-study report.
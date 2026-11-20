# GOAL — Direct ELF fine-tuning with L5: Versions 1 and 2 in parallel

## Objective

Test whether L5 improves generation when applied directly to a pretrained ELF-B. Run two treatments: V1 regularizes decoding of slightly perturbed data latents; V2 regularizes decoding of ELF's own predicted clean latents. Compare both with untouched Base and one shared native-loss continuation control.

Use the existing ELF project and retained L5 teacher/scoring implementation. Keep the architecture and native objectives intact. This task includes implementation, bounded verification, training, final evaluation, and reporting.

## 1. Arms, initialization, and execution

| Arm | Initialization | Training |
| --- | --- | --- |
| Base | Original pretrained ELF-B OWT | Untouched reference |
| Control | Same original pretrained ELF-B | Native ELF objective |
| V1 | Same original pretrained ELF-B | Native objective + L5 on perturbed data latents |
| V2 | Same original pretrained ELF-B | Native objective + L5 on attached denoiser predictions |

Resolve the original Base export through the existing INPUTS.json / ELF_BASE_REFERENCE.json records. The prior release was revision 146f84133c1389bfd4ef47f14ec7a955da22faa7, original update 95,085. Strict-load that EMA as each trainable model's initial live weights, initialize its EMA from the same weights, and start fresh native optimizer/schedule state.

Use the original frozen/eval T5-small, tokenizer, and pretrained ELF normalization (mean 0, standard deviation 0.2, verified against the checkpoint). Do not initialize from Saved-L5, adapted T5, PredCE, or the old continuation checkpoint. Do not recalibrate normalization.

Create isolated output directories and freeze one implementation/configuration before production. Run shared preparation and the fresh Control first, then submit V1 and V2 as independent **8-H100 jobs in parallel**: 16 GPUs total for concurrent treatments. If only eight GPUs are allocated, allow the scheduler to queue the other job and report actual overlap; do not silently halve either job's GPU count.

The old Control used a different learning rate and is historical context, not this experiment's matched control.

## 2. Shared training settings

| Setting | Value |
| --- | --- |
| Training seed | 42 |
| Updates per trained arm | 2,000 |
| Global optimizer batch | 512 source examples |
| Sequence length | 1,024 positions |
| Default layout | 8 GPUs; 64 examples/rank; accumulation 1 |
| Data | Same pinned OWT training pool, permutation, and batch memberships |
| Optimizer | Existing native Muon + auxiliary Adam, with original parameter partitioning and hyperparameters |
| Learning rate | 100-update linear warm-up to 1e-5; cosine decay to 1e-6 by update 2,000 |
| Gradient clipping | Global norm 1 |
| EMA decay | 0.99 |
| Precision | FP32 trainable parameters/optimizer states; native BF16 ELF forwards |
| Dropout | Existing ELF training configuration unchanged |
| Auxiliary weight | Effective lambda = 0.05 |
| Gumbel temperature | 1 |
| Scientific checkpoint | Final update-2,000 EMA |

Set the stated learning rate after any global-batch scaling; preserve native relative parameter-group scaling and log the resolved schedules. The lower learning rate and EMA 0.99 are explicit shared fine-tuning settings.

Retain native decoder/denoiser branch probabilities, flow and token losses, reductions, self-conditioning, learned guidance, masks, and existing stop-gradients. The Control executes no auxiliary optimization forwards.

Pair source batches and native random draws across all trained arms. Use separate auxiliary RNG streams so Gumbel/noise/selection draws do not perturb native training randomness. Save resumable checkpoints every 500 updates; evaluate the final EMA without checkpoint selection.

## 3. The only treatment difference: the decoded latent

Let h = (E0(x) - mu_ELF) / s_ELF, where E0 is frozen. Let F_theta be ELF's native main clean-latent prediction and D_theta its complete decoder-mode forward returning token logits. These are modes of the existing shared ELF network.

Both auxiliary inputs remain in **ELF-normalized coordinates**. Do not restore raw T5 coordinates or import the earlier T5-adaptation calibration constants.

### V1 — Slightly perturbed data latents

For a selected source example:

    h_prime = 0.95 * h + 0.10 * epsilon
    epsilon ~ Normal(0, I)
    logits = D_theta(h_prime)

Noise applies to valid latent positions; preserve masks. Use an independent auxiliary noise stream. V1 does not pass through a denoiser prediction before decoding.

Its auxiliary loss updates the shared backbone and token head. It has no direct gradient through the separate flow-output head; the native objective continues training that head normally.

### V2 — Attached predicted clean latents

Reuse the selected example's native corruption and MAIN denoiser prediction:

    z_t = t * h + (1 - t) * 2 * epsilon
    h_hat = F_theta(z_t, t, native_conditioning)
    logits = D_theta(h_hat)

Use the existing native training distribution of t. Keep h_hat attached so L5 differentiates through both decoder and denoiser. Do not use the detached preliminary self-conditioning estimate. Use the direct clean-latent output, not a reconstruction from the clipped velocity conversion.

Decode h_hat directly: do not add V1's extra Gaussian perturbation. Reuse the previous PredCE attachment machinery, replacing its AUXILIARY source-reconstruction CE with L5. Native decoder CE remains unchanged.

### Decoder contract shared by V1 and V2

Invoke the full existing ELF Transformer in decoder mode at t_decode = 1, with the zero self-conditioning half and the selected native learned-guidance value, following the existing PredCE/final-decoder contract. Keep logits and input gradients.

Do not call an inference helper that disables gradients and returns argmax. ELF emits all token logits in parallel; do not introduce the original autoregressive T5-small decoder or a new decoder architecture.

## 4. Unchanged L5 teacher objective and gradient estimator

Reuse frozen FP32/eval google/t5-xxl-lm-adapt (11B), pinned to the existing qualified revision. Its encoder context is constant [EOS]; its decoder-start PAD is attended. Score causal, per-sequence length-normalized content NLL.

For every scheduled optimizer batch B:

    b = stop_gradient(mean(teacher_NLL(source_content(x)) for x in B))

The anchor includes **all 512 source examples**, not just auxiliary parents. It is an arithmetic mean of per-sequence NLLs, not perplexity or a token-pooled mean. Frozen source scores may be microbatched, cached, and shared between V1 and V2.

Use the established source serializer: remove packing EOS/PAD while retaining the existing source-UNK treatment. At the corresponding valid content positions, generate exactly the source content length; termination/EOS is unscored. Do not silently truncate the new OWT examples to the old approximately 568-token adaptation length.

Use the previous 31,997-ID candidate allowlist; suppress excluded special tokens for both hard and soft choices. Verify the common T5 token-ID mapping: ELF has 32,100 output rows and the teacher 32,128. Map candidate mass into teacher coordinates with zero mass on unavailable rows; keep the teacher's full 32,128-row softmax denominator.

For each content position j:

    S_j = softmax((masked_logits_j + gumbel_j) / 1.0)
    Q_j = one_hot(argmax(masked_logits_j + gumbel_j))
    Y_j = Q_j + S_j - stop_gradient(S_j)

Score the candidate with Y in BOTH teacher-prefix embeddings and target weighting. The forward score equals the corresponding hard-token NLL; the backward pass uses the existing biased straight-through estimator. Teacher parameters remain frozen, while candidate-input gradients remain enabled. Do not convert candidates to strings and retokenize inside this gradient path.

For selected candidate i:

    c_i = differentiable_teacher_NLL(Y_i)
    F_i = relu(c_i - b) / (b + 1e-8)

Use ReLU derivative zero at equality. Do not replace the batch anchor with a source-specific anchor or add an upper loss cap.

### Fixed auxiliary cadence

Apply the auxiliary branch on updates 8, 16, ..., 2,000. Select the same one eligible native-denoiser example per rank in both treatments, with matching Gumbel draws. Keep V1 noise, parent selection, and Gumbels in separate auxiliary RNG streams. Ordinarily this gives eight candidates on each of 250 scheduled updates: 2,000 candidates per treatment.

    loss = native_ELF_loss + 0.4 * global_mean(F_i)  # scheduled update
    loss = native_ELF_loss                         # otherwise

Here 0.4 = 8 * 0.05 compensates for cadence. Average per-candidate losses globally, with correct distributed scaling. If a rank has no eligible row, contribute zero and normalize by the actual global candidate count; a globally empty auxiliary set contributes zero. Do not change native mode/time draws to manufacture eligible rows.

Use one clipping, optimizer, and EMA update per native update. No additional entropy, KL, SIGReg, PredCE, or rollout reward terms are part of this pilot.

## 5. Bounded verification and memory handling

Before production, run a disposable smoke check covering:

1. Native-loss/gradient parity when lambda is zero, paired native data/randomness, and frozen encoder/teacher parameters.
2. Teacher hard/ST forward-score agreement at the actual OWT length range, correct causal shifting/masks/normalization, and correct full-batch anchor. Check candidate prefix and target gradient paths.
3. On an active-hinge fixture, V1 auxiliary gradients reach backbone/token head but not flow-output head; V2 reaches all three through attached h_hat. Check inactive-hinge gradients and distributed averaging.

Keep this verification small; reuse existing meaningful tests. Reset weights, optimizer state, RNG, and data cursor before production.

Use source-score microbatching/caching, teacher activation checkpointing, or frozen-teacher sharding as needed. If necessary, accumulate mathematically equivalent native and auxiliary gradients before one optimizer step. V2 recomputation must preserve the selected main prediction's inputs, training mode, dropout realization, and recorded self-conditioning input with its native stop-gradient semantics; verify prediction and auxiliary-gradient parity. If parity cannot be demonstrated, retain/checkpoint the original graph or reduce teacher memory instead. Preserve teacher precision, global batch, masks, parent count policy, and loss normalization. Memory fixes must not detach V2 or change the method.

Record native loss, source anchor, candidate NLL, hinge-active fraction, auxiliary loss, occasional component gradient norms, update time, and peak memory. Log actual exposure and candidate counts. A low active fraction is a result; do not modify the threshold or increase lambda mid-run.

## 6. Fixed generation evaluation

Evaluate Base, Control, V1, and V2 at these two predeclared points:

| Role | Sampler | Steps | SC-CFG | CFG | Gamma |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary | SDE | 4 | 3 | 1 | 1.5 |
| Secondary | SDE | 32 | 3 | 1 | 1.5 |

Preserve the earlier sampler, logit-normal time schedule, noise scale 2, velocity-conversion floor 0.05, 1,024 latent positions, final argmax, and EOS handling. These use 5 and 33 model calls respectively, including final decoding.

Use inference seeds 20, 21, 22 with 1,000 requested outputs per seed/configuration. Reuse saved Base texts only when checkpoint, sampler, generation/scoring configuration, seed, and sample identities match. Otherwise regenerate Base under the common evaluation configuration. Do not substitute published aggregate scores.

Evaluate final EMAs only. Run no guidance, checkpoint, lambda, learning-rate, or extra sampling-budget sweep.

### Primary quality metric: MAUVE

Use the completed MAUVE experiment's exact shared 3,000-text OWT reference, preprocessing, and pinned featurizer configuration. Locate its manifest; keep the reference's training-pool/held-out designation accurate.

Use official mauve-text with GPT-2 Large terminal features, max_text_length 1024, num_buckets 300, scaling factor 5, and clustering seeds 0/1/2. Pin all remaining settings identically. Compute each operating point on its pooled 3,000 outputs; cache features.

If the old reference cannot be recovered, create one deterministic common 3,000-example OWT reference using seed 42, score every arm against it, and clearly distinguish these new scores from the historical reference.

Report each clustering score, mean/range, and treatment-minus-Control/Base differences. Label the spread clustering variability, not inference- or training-seed uncertainty. Preserve empty/failure counts; any exclusions must use a fixed score-independent policy and equal compared sample counts.

### Supporting measurements

Use the existing frozen GPT-2 Large GenPPL pipeline and unchanged aggregation. Report mean per-output unigram entropy, repeated four-grams, lengths, empty fractions, and per-seed values. Repeated four-grams means 1 - distinct_4grams / total_4grams; it is undefined below four tokens.

Save all generated texts. Show fixed qualitative examples: seed 20, IDs 0-2, for every arm and setting, without selection. The teacher's training NLL is a diagnostic, not the independent quality result.

## 7. Reporting and completion

Produce one comparison report answering:

- Does V1 improve MAUVE over matched Control and untouched Base?
- Does V2 improve MAUVE over matched Control and untouched Base?
- Which attachment works better, and do supporting metrics agree?
- Do four-step findings persist or reverse at 32 steps?

The intervention contrasts are V1-Control and V2-Control; Base comparisons show practical improvement from the released model. Report all outcomes, including regressions, inactive hinges, and disagreements between metrics. One training seed remains an exploratory result.

Deliver:

- L5_ELF_FINETUNE_RESULTS.md with a unified table and concise interpretation.
- Machine-readable training, per-seed evaluation, MAUVE, and compute tables.
- Reproduction/resume commands, pinned configs, checkpoint/input identities, and final EMA paths.
- Retained final checkpoints, teacher-score cache, generated texts, features, and MAUVE curves.

Charge shared preparation, Control, V1, V2, evaluation, and failed attempts once each; do not add nested stage times again. Preserve previous experiments. Complete the fixed budget and report the result without automatically expanding the study.

## References and existing implementation

- Original ELF implementation: https://github.com/yashizhang/ELF/tree/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5
- Existing project records: POSTTRAIN_RESULTS.md, PREDCE_RESULTS.md, CONTINUATION_RESULTS.md, the executed Method-B five-loss report, and the completed MAUVE report/manifests.
- MAUVE documentation: https://krishnap25.github.io/mauve/
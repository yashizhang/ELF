# GOAL1_True — Compare A/B/C with the 11B teacher at equal lengths

## Preconditions and scope

This is the owner's 2026-11-06 equal-length amendment to the supplied GOAL1_True specification. The owner requested trying equal lengths, modifying this goal, and running A/B/C through the Codex agent in tmux `elf`. The owner subsequently explicitly approved the original pretrained T5-small autoregressive decoder, conditioned on noisy full-source latents and generating exactly L content tokens from its own prefixes. These amendments replace the former variable-length termination policy and resolve the decoder identity; the other scientific and downstream requirements remain in force.

Execute production **only after a separately versioned equal-length qualification records PASS** for the exact pinned `google/t5-xxl-lm-adapt` scorer contract, original-weight FP32 precision, token mapping, straight-through interface, and approved exact-L decoder. Verify all evidence and contract hashes. Reuse the completed qualification's passing numerical, vocabulary, same-length ranking, and input-gradient evidence when the corresponding hashes match; add the focused exact-L decoder/estimator checks and shared smoke test specified below. Do not repeat the completed qualification workload merely to start this stage or reuse evidence for a different context, tokenizer, precision, or checkpoint.

Preserve the original qualification FAIL and its evidence unchanged. It included clean 568-token anchors versus shuffled 128-token candidates; that shortening counterexample is excluded from this revised objective. Equal scored lengths remove that comparison but do not mathematically guarantee calibration or absence of other reward exploits; context-dependent EOS preference remains a disclosed limitation. Record the equal-length decision separately. Do not relabel the old FAIL, use it alone to block this amended study, switch teachers, or route to GOAL1_False.

Retained qualification: `/home/toolkit/ELF-teacher-qualification/teacher_qualification/`; artifacts: `/home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106/`. The original qualification goal is archived at `goals/history/GOAL1_qualification_11b_20261106.md`; the supplied follow-on text is retained at `goals/history/GOAL1_True_owner_supplied_20261106.md`. Use a separate study branch/worktree and output root; preserve historical experiments and active jobs.

Run three independent pipelines, one seed each, each requesting eight H100s:

| New arm | Teacher | Token decoding | Auxiliary gradient |
|---|---|---|---|
| `T5-11B-A` | Same qualified 11B model | Categorical, temperature 1 | Score function; encoder + decoder routes |
| `T5-11B-B` | Same qualified 11B model | Hard Gumbel categorical, tau=1 relaxation | Straight-through; encoder + decoder routes |
| `T5-11B-C` | Same qualified 11B model | Greedy argmax, antithetic latent noise | Gaussian smoothing; encoder route |

These names are **new gradient-estimator arms**. They are not the old published baseline “Arm A” or old SIGReg “Arm C.” Only one source-anchored hinge is tested now. No five-loss sweep, teacher-size sweep, new dropout experiment or added reconstruction objective.

## Fixed teacher/scorer

Use exactly the qualified constant-context score:

\[
\ell_T(y)=-\frac1T\sum_i\log p_T(y_i\mid y_{<i},c_0),\qquad c_0=[\mathrm{EOS}].
\]

Use direct shared-vocabulary T5 IDs for **all three** arms, with the same content-position/EOS exclusions, decoder start token, attention masks, precision and full teacher-vocabulary normalization as GOAL1. No input-dependent prompt, encoder prefix from x/y, or candidate retokenization in A/C that B cannot reproduce. Teacher-generated tokens and teacher weight updates are never needed. Cache source anchors keyed by exact IDs and scorer hash. Empty content is an error, not a good score.

Use teacher revision `6c6b847840f37e14a9453aa62df422d7bb3601e5`. Use original-weight FP32 teacher forwards and FP32 full-vocabulary log-softmax/reductions for anchors and candidates, as selected by the completed audit; BF16 failed its layout/padding tolerance. Student generation masks never alter the teacher's full 32,128-row normalization, which still includes EOS. Verify the final scorer contract and frozen evidence hashes.

The teacher remains frozen/eval. Its constant encoder context can be cached. A/C use no-gradient scalar scoring; B retains gradients through the frozen decoder's input embeddings and target weights. No teacher weights are optimized, and no gradient reaches cached source anchors. Do not replace the teacher with 3B or GPT-2 within this branch.

## Scientific contract — identical in all arms of this branch

Keep native T5 span-corruption pretraining intact. The auxiliary computation uses the **complete uncorrupted source block x**, not its span-corrupted counterpart:

\[
H=E_\theta(x),\quad h=(H-\mu_0)/s_0,\quad
h'=0.95h+0.10\epsilon,\quad \epsilon\sim\mathcal N(0,I).
\]

Use the fixed original C4 scalar normalization already calibrated for this study. Do not refit it online or per batch. If the auxiliary decoder expects raw encoder states, pass `H' = mu0 + s0*h'`; do not accidentally feed normalized latents to a raw-state decoder or normalize twice. Noise applies to valid latent positions; retain the source attention mask. Do not infer an irreducible sampler noise floor from ELF's velocity conversion clamp.

Decode a **complete output y of exactly L scored content tokens** from h'. It need not reproduce x. For every pair in every arm require `len(source_content_ids) == len(candidate_content_ids) == L > 0`, using the qualified direct T5-ID content mask. Retain 568-position adaptation source windows; record the actual scored L and special-token/boundary handling per source, and generate exactly that many content tokens. Equality is in scored T5 tokens, not characters, words, padded tensor widths, or retokenized text. Assert equality at the scoring boundary; mismatches and empty/whitespace-only outputs are implementation failures, never repaired by padding-as-content, silently truncating a source/candidate, resampling away poor outputs, or assigning zero cost. Downstream ELF retains its separate 1,024-position recipe.

Score it with the one fixed teacher selected in this branch and use only:

\[
a(x)=\operatorname{stopgrad}(\ell_T(x)),\qquad
C(x,y)=[\ell_T(y)-a(x)]_+,\qquad
\mathcal L=\mathcal L_{\mathrm{T5}}+0.05\,\mathbb E[C].
\]

The expectation is over the recipe's latent noise, student dropout, and token sampling where present. For hard choices the implemented auxiliary tensor is a **gradient surrogate**, not necessarily a positive loss equal to C. Log the actual cost separately. Fixed source anchors use the same scorer/precision/serialization as candidates and can be cached. The source anchor is not a learned baseline or the score of a moving clean reconstruction.

**Do not add** native-infilling reinsertion, a noisy-reconstruction loss, new reconstruction supervision for y, SIGReg, token KL, semantic fidelity losses, reward normalization, PPO, a critic, LoRA, custom dropout schedules, or an extra hyperparameter sweep. Do not silently change the auxiliary frequency, decoder, noise scale, teacher, or vocabulary. Only the ordinary T5 objective reconstructs its prescribed missing spans; the new auxiliary output is not constrained to equal them or x.

### Mandatory decoder contract (before production)

Create and verify `student_decoder_contract.json` for the **same student auxiliary decoder in every arm** using the explicit owner approval: **the original pretrained `google-t5/t5-small` autoregressive decoder**, conditioned on perturbed full-source encoder states and generating exactly L content tokens from its own prefixes. The owner's exact reply was "Yes—use the original T5-small autoregressive decoder" to a question specifying those latents, own prefixes, and exact-L generation.

Use the native pretrained student decoder and its existing pretrained output projection in both ordinary T5 and auxiliary branches, retaining original weight sharing. Do not add an independent copy, fresh parallel head, decoder warm-up, or new reconstruction objective. Pin and verify original student revision `df1b051c49625cf57a3d0d8d3863ed4d13564fe4` and source/init hashes from the retained qualification; never substitute adapted PA/C/D weights. This identity comes from the owner response, not inference from the teacher family or prior infilling code.

Record actual architecture/config hash, source/init hash, output vocabulary and token mapping, autoregressive factorization, weight sharing, owner approval, and exact-L length/EOS handling. Generate full outputs using only the decoder's own generated prefixes, never gold x or a span template. The identity is resolved: materialize and validate this contract without asking the owner again. Stop before production if the approved implementation or required pinned artifacts cannot be verified, and report the specific unresolved issue.

The approved common termination policy is **exactly L generated content tokens, followed by deterministic termination**. At each of those L decisions, mask EOS, PAD, sentinels, other nontext special tokens, and unusable vocabulary rows; permit the remaining ordinary vocabulary identically in A/B/C. A maximum cap permitting early EOS is insufficient. If a terminal EOS is serialized afterward, it is structural, excluded from scored content and stochastic policy decisions. Preserve the teacher's original full-vocabulary normalization, including EOS.

No source-based lexical constraints, top-k/top-p, or beam search. No span templates or source words may be forced. The source determines generation length L and the retained encoder attention mask, not token identities. Use the same allowed-token mask and exact-L policy in every arm; sampled versus greedy behavior differs by recipe. Length masks and deterministic termination are hard constants in B's surrogate; disclose that convention. Record invalid/empty outputs rather than discarding low-quality samples. Empty or whitespace-only outputs must never receive zero teacher NLL; fail the implementation check if one occurs.

### Shared training and resource settings

- Fresh original `google-t5/t5-small` initialization, seed **42** for every arm. Do not initialize from PA/C/D/group-SIGReg adapted weights.
- Existing English C4 stream and packing: 568-position sources, with native 15% span corruption/mean span length 3 for the **base loss only**. The clean auxiliary branch has no span corruption. Reuse special-token boundaries and tokenizer unchanged.
- Each arm: **10B nominal positions**, effective batch 512, nominal length 512, **38,147 optimizer updates** (10,000,007,168 nominal positions), checkpoints/diagnostics at 1B/3B/10B. Repeated auxiliary views are extra computation, not additional distinct data exposure.
- Reuse the existing continuation optimizer: AdamW lr 1e-4, min lr 1e-5, 500-update warmup, cosine decay, betas (0.9,0.999), epsilon 1e-8, weight decay 0.01 with existing exclusions, global grad clip 1.0. FP32 parameters/state, tested BF16 student forwards where supported.
- Leave **ordinary T5 dropout 0.1 unchanged** on student training forwards. No clean-reference/dropout mode switching for this objective. Teacher is always frozen/eval.
- Proposed shared auxiliary compute policy, explicitly fixed for this comparison: one uniformly selected parent per rank **every eighth optimizer update**, with auxiliary surrogate multiplied by `8*0.05`. This retains the existing project's sparse auxiliary cadence; it is not the unthinned per-update optimizer trajectory. Use the same parent schedule/cadence in every arm and report them. Native CE is computed every update. Do not add an auxiliary warm-up or reward baseline.
- A/B use one latent-noise draw and one hard categorical sequence per selected parent; C uses one antithetic latent-noise pair. Equal data/update budgets are not equal scorer calls or GPU cost. Report those differences rather than hiding them.
- **One separate eight-H100 allocation per arm**, scheduler-managed concurrency (do not oversubscribe a node or split an eight-GPU arm into four GPUs). Use `--account snow.research.er` explicitly on every submission/node request, including smoke tests, retries, and replacements, with 64 CPUs and 512 GB RAM for each eight-H100 allocation. Verify effective launcher/account settings before submission. Never submit to or cancel/restart/modify jobs under `snow.research.afm`; existing storage mounts with that name may remain. Reuse the verified environment; no destructive reinstall. Record immutable code release and checkpoint identity for each job.

These are carried-forward experiment settings plus an explicitly specified common auxiliary compute policy. Do not present them as Google's exact original T5 pretraining recipe.

## Choice A — Hard categorical outputs with a score-function gradient

Let q denote the approved student's actual output policy given h', including its dropout realization and allowed-token mask. Sample complete y at categorical temperature 1. This can be parallel when q factorizes by position; an autoregressive decoder must use its own sampled prefixes.

\[
\nabla\mathbb E_y[C(x,y)]
=\mathbb E_y[C(x,y)\nabla\log q(y\mid h')],\qquad
L_A^{\rm surr}=\operatorname{sg}(C)\sum_j\log q(y_j\mid y_{<j},h').
\]

The positive sign is for minimizing a cost. Sum log-probabilities across all L generated content decisions under the actual common masked categorical policy; **do not average them over output length**—the teacher cost is already length normalized. There is no sampled EOS decision in this fixed-L policy; deterministic termination afterward contributes no score-function term. A and B must use the same allowed-token mask.

No added EMA/value/leave-one-out baseline in this initial comparison; a zero hinge cost contributes zero auxiliary score-function gradient. Teacher scoring may use `no_grad`, but the student's selected log-probabilities must remain connected to encoder and decoder. Preserve the same dropout realization used to sample the policy. Do not use a no-gradient `generate()` call followed by recomputation under fresh dropout as though it were the exact same policy. Use a small explicit sampling loop with retained selected log-probabilities/caches, or a verified exact-RNG replay. No gradient through teacher text tokenization is required.

## Choice B — Hard Gumbel tokens, straight-through input/target gradients

Use the **same 11B teacher** and actual vocabulary mapping qualified in GOAL1. Fix relaxation temperature tau=1; do not sweep it. For each student vocabulary-logit vector a, draw iid standard Gumbels g and define:

\[
S=\operatorname{softmax}((a+g)/\tau),\quad
H=\operatorname{onehot}(\arg\max(a+g)),\quad
Y=H+S-\operatorname{sg}(S).
\]

The forward tokens H have the same categorical distribution as Choice A at temperature 1. Use common random streams for a small A/B forward-equivalence audit. The relaxation temperature changes the surrogate backward path, not this hard argmax draw.

Construct the frozen teacher's shifted decoder embeddings from Y and the **teacher input embedding matrix**, preserving the qualified constant encoder context. Compute:

\[
\widetilde\ell_T(Y)
=-\frac1T\sum_{i,v}Y_{iv}\log p_T(v\mid Y_{<i},c_0),\qquad
L_B=[\widetilde\ell_T(Y)-a(x)]_+.
\]

Use Y in both teacher prefix embeddings and target weighting, and the same hard active-position masks as direct-ID scoring. Forward NLL must equal the teacher score on H. B's backward gradient is deliberately biased; do not claim it is the score-function gradient or finite-difference derivative of argmax.

Teacher parameters are frozen but **do not use `no_grad` around its decoder**: input gradients must propagate to Y, student logits, h' and the encoder. The teacher encoder's fixed c0 may be cached without gradients. No string decode/retokenization is allowed inside this differentiable path. Do not compare vocabularies merely by tensor width or assume teacher input/output embeddings are tied.

For an autoregressive student, feed its own preceding straight-through token embeddings to its next decoding step, preserving the graph/caches. Do not teacher-force x, detach sampled prefixes as an unreported estimator change, or use `generate()`'s no-gradient path. A parallel student supplies all logits together. Keep whichever student factorization was approved identical across A/B/C; the scorer choice does not choose it.

## Choice C — Hard greedy outputs with an antithetic Gaussian latent estimator

Hold the student decoder's explicit parameter route fixed for this auxiliary gradient; the native T5 loss still trains its usual parameters. For one selected parent draw epsilon ~ N(0,I) and decode:

\[
z^+=0.95h+0.10\epsilon,\quad z^-=0.95h-0.10\epsilon,\quad
C^\pm=[\ell_T(\operatorname{greedydecode}(z^\pm))-a(x)]_+.
\]

Use the **same student-decoder dropout random stream** for the two sides. Ordinary dropout remains enabled; coupling the streams avoids adding unrelated within-pair variation. Decoder/teacher forwards used for these costs can be `no_grad`. This does not turn off dropout. Preserve the native-training RNG stream around this paired diagnostic path.

The Gaussian score-function identity gives the auxiliary encoder-route estimator

\[
g_h=\frac{0.95}{2(0.10)}(C^+-C^-)\epsilon
=4.75(C^+-C^-)\epsilon,
\qquad L_C^{\rm surr}=\langle\operatorname{sg}(g_h),h\rangle.
\]

Sum the inner product over all active latent coordinates, then average over parents. Do **not** divide g_h by latent dimension, normalize epsilon to unit norm, use a straight-through derivative through argmax, or add an extra factor 0.95/0.10 elsewhere. Zero invalid/padded coordinates consistently. For K independent antithetic pairs the sum would be divided by K; **fix K=1** here.

Backpropagate through the clean h and its fixed normalization. This estimates the Gaussian-smoothed **greedy-output objective's encoder route**, not the direct decoder route and not A's sampled-output objective. Shared encoder/decoder weights may still change through the encoder route; record this rather than claiming strict decoder isolation. Its variance may be high; log gradient norms and variance diagnostics, but do not silently alter its scaling or drop the arm because its reward looks worse. Paired cost equality should produce exactly zero auxiliary gradient.

## Implementation, smoke test, and execution

Prefer a small shared module: one fixed scorer interface, one student-decoder adapter, and an `estimator={A,B,C}` switch (only applicable arms enabled). Reuse existing train/export/ELF/evaluation infrastructure. Do not fork three independent training implementations or reintroduce old `alpha*noisy_span_CE`/SIGReg losses. Replace inherited hard-coded arm validation/0.05 weights only where needed; do not mutate historical experiments.

Before the full allocations, run a **shared disposable eight-H100 smoke test**, then record and freeze a protocol/config hash. Check:

- Correct clean-input source and h' noise in normalized coordinates; source token identities used only by the base loss, clean encoder and scalar anchor, with source content length L determining auxiliary length. Auxiliary output is fully decoder-produced, without reinsertion or gold-prefix leakage. Verify exact scored-length equality in A/B/C, attempted early EOS/PAD/sentinel cases, and empty/whitespace validation. Retain actual fixed-length decoder outputs and mild same-length corruption diagnostics alongside existing same-length ranking evidence.
- Exact teacher NLL masking, first-token/BOS handling and finite source/candidate costs; teacher weights never change. Conditional costs are zero below the anchor as specified.
- Scalar loss reductions average examples/ranks correctly; the base CE remains a global valid-target-token mean. Gradient-surrogate scaling is verified with toy distributions/quadratic costs before real training. A score-function toy expectation agrees with exact enumeration; C's 4.75 antithetic estimate agrees with an analytic smooth quadratic gradient. Do not compare C to a derivative through hard token IDs.
- Gradient routes: A reaches the encoder and approved decoder; B (when present) reaches the student through frozen teacher inputs/targets without teacher weight gradients; C reaches the encoder through its injected latent gradient but not the explicit auxiliary decoder route.
- Standard student dropout remains on. All parent-selection, categorical, Gumbel, Gaussian, teacher/reference, and diagnostic RNG streams are recorded and restored on resume. A small exact checkpoint-resume check must reproduce the next forward/update with the same RNGs.
- Peak memory and full-update throughput, including auxiliary calls and scorer/input-gradient cost. Preserve precision/math; first reduce auxiliary microbatch/chunking or use tested activation checkpointing if needed. Do not replace the teacher, output policy, or estimator to fit memory. If not feasible, report BLOCKED before production.

The source-anchored hinge is the only auxiliary penalty for this stage. Record actual C, weighted estimator contribution, native T5 CE, occasional encoder/decoder gradient norms, decoded lengths, clipping/hinge-active fraction, output invalid counts, actual scorer tokens/calls, and wall/GPU-hours. Negative score-function/smoothing surrogate values are not negative actual costs. Do not automatically rescale losses to make arms look comparable.

Proceed with every specified arm to the fixed 10B budget unless numerical or infrastructure failure makes continuation impossible. Do not promote only the lowest teacher-score arm; the downstream question is not answered by optimizing the training scorer. Final fixed-budget checkpoint is the encoder selected for ELF; intermediate checkpoints are diagnostic/recovery points only. Resume terminal failed allocations from verified checkpoints; never submit duplicate live jobs. Do not modify previous outputs or upload private artifacts to public services automatically.

## Downstream test and choice of recipe

For every completed adaptation arm, export **only its final encoder and unchanged tokenizer**. Verify hashes, then freeze it in normal evaluation mode. Refit only the usual per-encoder scalar OWT latent normalization using the same retained 4,096-example training prefix. Train a **fresh ELF-B** with the unchanged five-epoch OWT recipe, seed 42, effective batch 512, length 1024, same fresh initialization and expected 95,090 updates after verifying the actual sampler. Do not transfer the temporary auxiliary decoder or teacher into ELF, initialize ELF from an older trained checkpoint, or add the auxiliary loss to ELF training. Keep separate output roots to avoid auto-resume from a different arm.

This downstream phase is included in this goal; submitting an adaptation job alone is not completion. Each arm may keep its eight-H100 allocation for its sequential stages, or use explicit scheduler dependencies without holding idle GPUs. Scheduler concurrency is allowed but not promised.

Evaluate final EMA checkpoints with the retained frozen **GPT-2 Large evaluation-only** implementation, never with the training scorer as the primary evaluation. Use ordinary CFG=1 and both existing sampler budgets: 32 SDE steps/gamma=1.5; 64 steps/gamma=1.0; logit-normal timing and all other sampling choices unchanged.

Reuse the established guidance protocol instead of judging only at one inherited scale:

- Screen SC-CFG `{0.5,0.75,1,1.25,1.5,2,2.5,3,4,5}`, seed 10, 250 outputs per setting. Keep the grid identical across current arms. No new checkpoint or sampling-noise sweep. Extrapolations/refinements, if enabled by the retained protocol, must be preregistered identically; otherwise omit them.
- Per arm/sampler retain at most three settings: SC=3, the best GenPPL in entropy band [5.10,5.20] (or closest nondominated point if none), and the highest-entropy nondominated point. Deduplicate and fill from distinct empirical nondominated points. Freeze selection before confirmation.
- Confirm with inference seeds 20/21/22, 1,000 requested sequences each. Report all screening points and confirmation seed-level mean, sample SD and SE separately; one training seed does not measure training variance.
- Primary metrics: GenPPL = exp(total evaluator NLL / scored-token count), not mean per-sentence perplexity; entropy = mean per-output unigram entropy on the retained post-cap GPT-2 tokens; repeated 4-grams = mean of `1 - distinct_4grams/total_4grams`, undefined for fewer than four scored tokens. Keep undefined counts, empties, duplicates, lengths before/after cap, and fixed unselected qualitative samples. Do not discard unattractive outputs.
- Use paired inference random streams across arms where applicable. Keep measured original-A and previous PA/C/D results explicitly labeled references; do not pretend they are new training controls or results of this corrected complete-output method.

Compare the new recipes on their measured GenPPL/entropy/repetition operating points, not training teacher loss or minimum GenPPL alone. Prefer clear dominance at similar diversity; use the preregistered entropy band and show repetition differences. If no recipe consistently dominates, produce a provisional recommendation with the conflicting comparisons, not a fabricated decisive winner. Report compute alongside quality because A/B/C have different cost and gradient routes. Do not interpolate a complete frontier from a few measured points or claim training-seed significance.

## Deliverables and stop condition

Keep `PROTOCOL.md` (short method/config description), the approved decoder contract, teacher/anchor contracts, exact launch/resume commands, model/data/code hashes, final checkpoints/encoders, per-update summaries, per-example evaluation scores/texts, per-seed metric CSV, final `RESULTS.md`, and total allocation GPU-hours with nested stage times not double-counted. Build on existing artifact formats rather than creating a documentation framework.

Write `method_selection.json` containing selected teacher/revision, recommended estimator (or unresolved), evidence and runner-up tradeoffs, fixed decoder identity, noise/scoring conventions, and the locations of all saved results. **Stop here. Do not sweep the five losses, fit a new corpus anchor, introduce a ratio loss, or schedule another training seed.** Return the results so the user can decide the subsequent loss-function study.

## References

- Scorer/interface evidence: archived `goals/history/GOAL1_qualification_11b_20261106.md`, unchanged `/home/toolkit/ELF-teacher-qualification/teacher_qualification/decision.json`, its final `scorer_contract_v2.json`, and this study's separately versioned equal-length decision and approved decoder contract.
- Native T5 and decoder-input embeddings: https://huggingface.co/docs/transformers/v4.44.2/en/model_doc/t5
- Score-function interface: https://docs.pytorch.org/docs/stable/distributions.html
- Hard straight-through Gumbel construction: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gumbel_softmax.html
- Gaussian-smoothing identity: https://arxiv.org/abs/1703.03864
- Carried-forward continuation settings: https://github.com/yashizhang/ELF/blob/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5/src/configs/t5_adaptation/common.yml

The existing persistent equal-length A/B/C execution goal covers this full specification. Continue through implementation, smoke validation, all three adaptation pipelines, downstream ELF training/evaluation, and final reporting; handing off or submitting an adaptation job is not completion. Give an evidence-based stage/ETA after measuring full-update throughput, distinguishing queue uncertainty from runtime.

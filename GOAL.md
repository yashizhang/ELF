# GOAL2 — Five fluency losses with Method B fixed

## 1. Objective and scope

Compare the five agreed sentence-level fluency losses while holding **Method B (hard Gumbel samples with straight-through gradients), the 11B teacher, and the executed equal-length decoder protocol fixed**.

Method B is the owner's selected research direction. Do not rerun the A/B/C estimator selection or automatically substitute C because the preceding report provisionally recommended it. This experiment changes the scalar fluency loss and its required source-score anchor, not the student architecture, token-generation policy, gradient estimator, teacher, noise, or downstream model.

The reference is the completed **“Equal-length T5-11B A/B/C study — final results.”** Use its retained contracts, manifests, tested implementation and artifacts, not the earlier unamended GOAL1_True assumptions. In particular, the student decoder is now resolved, candidates have exactly the source content length, and the teacher uses the separately passed equal-length qualification.

There are **five scientific loss arms**, each with training seed **42**. The source-hinge arm is exactly the completed `T5-11B-B` experiment and should be reused after the checks below. Consequently, the default execution is **four new independent eight-H100 pipelines plus the verified completed B baseline**, not five unnecessary new trainings. Each new pipeline includes T5 adaptation, final encoder export, fresh ELF-B training, and downstream guidance evaluation.

Do not add an auxiliary noisy-reconstruction loss, reinsertion, SIGReg, fidelity objective, token KL, reward baseline, new student head, teacher adaptation, temperature sweep, lambda sweep, new training seed, or another estimator comparison.

## 2. Read and preserve the executed reference

Work in the existing `yashizhang/ELF` project. Locate the completed study through its manifests, starting with:

- Artifact root: `/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106`.
- `PROTOCOL.md`, `study.json`, `student_decoder_contract.json`, `decoder_contract_verification.json`, `teacher_contract.json`, `qualification.json`, `guidance-plan.json`, and `method_selection.json` in the retained study source/artifact tree.
- Final encoder, adaptation checkpoint, ELF EMA checkpoint, screening and confirmation files for `T5-11B-B`.
- Adaptation release `cac3fdca0708025f87bf97d08797dc7a3a609244`; tested B resume infrastructure `84738c25e6f5c84a5df94385baf217d2b55e109a`; confirmation release `5e597c2684b5223c338d694854fdf27bbab70713`, as recorded in the report.

Resolve exact paths and teacher revision from these manifests; do not guess missing checkpoint locations or revisions. Preserve previous outputs and the original teacher qualification FAIL. The later equal-length qualification does not retroactively turn that earlier FAIL into a PASS. Reuse the actual equal-length scoring contract without reopening scorer selection or changing its normalization.

Create a separate experiment branch/worktree and an output root such as `artifacts/method_b_five_losses/`. The old study is read-only. Record immutable source/data/model/config hashes, but reuse existing artifact formats and launch tools rather than building a new framework.

### Reuse the completed source-hinge arm

Before labeling the existing `T5-11B-B` run as `B-L2-SourceHinge`, verify:

1. Original student initialization, trainable/tied parameters, data order, optimizer, seed, fixed normalization, auxiliary parent schedule, dropout, candidate policy, teacher, scoring and loss match this specification.
2. Adaptation completed 38,147 updates and the encoder handoff binds to the final checkpoint.
3. Fresh downstream ELF completed 95,090 updates and the generation files bind to its final EMA.
4. The existing guidance plan and selection rule are the same rule being reused for the new arms. Existing B outputs and selections remain unchanged; label them as verified reuse, not newly generated results.
5. At identical weights, inputs and saved random draws, the new loss selector's L2 forward loss and gradients agree with the existing B implementation within the tested numerical tolerance. This is a disposable equivalence check, not a new production training arm.

The report states that production bitwise replay was not established. Do not promise byte-identical new training trajectories or erase that limitation. Reuse is based on verified method/input identity and the retained completed artifacts, not on a fabricated exact reproduction.

If an indispensable baseline artifact is unavailable or a real mathematical mismatch prevents reuse, document the discrepancy and run L2 from the same original initialization under the common new protocol. Do not silently combine a mismatched historical baseline with the four new arms. This is the only reason to add a fifth production training run.

## 3. The five losses — exact definitions

Let `ell_T(y)` be the retained frozen teacher's length-normalized content NLL. For selected auxiliary parent i, define:

\[
c_i=\widetilde\ell_T(Y_i),\qquad
 a_i=\operatorname{sg}(\ell_T(x_i)),
\]

where Y_i is Method B's straight-through token sequence. The forward value c_i equals the ordinary hard-token score of that complete generated sequence. Its backward pass is the retained straight-through surrogate.

Let

\[
m_{\mathcal D}=\frac1N\sum_{x\in\mathcal S}\ell_T(x),
\qquad
m_{\mathcal B_u}=\frac1{512}\sum_{j\in\mathcal B_u}\ell_T(x_j),
\qquad \delta=10^{-8}.
\]

Here S is a fixed training-corpus calibration subset and B_u is the **full global optimizer minibatch of 512 source examples** at update u. Both anchors are detached constants with respect to student parameters. These are averages of per-sequence length-normalized NLLs, not token-pooled cross-entropies, averages of perplexities, or candidate scores.

| Arm ID | Name | Per-parent auxiliary loss F_i |
|---|---|---|
| `B-L1-NLL` | Unbounded NLL | `c_i` |
| `B-L2-SourceHinge` | Source-anchored hinge; reuse completed B | `relu(c_i - a_i)` |
| `B-L3-CorpusHinge` | Fixed corpus-anchored hinge | `relu(c_i - m_D)` |
| `B-L4-BatchRatio` | Batch-normalized NLL | `c_i / (m_B + 1e-8)` |
| `B-L5-BatchRatioHinge` | Batch-normalized hinge | `relu((c_i - m_B) / (m_B + 1e-8))` |

Use standard ReLU with derivative zero at its boundary. For L5, division after the ReLU is equivalent because the denominator is positive. Do not replace L5 by `relu(c_i/(m_B+1e-8) - 1)`: its threshold differs by epsilon. Do not implement L4 with a hidden subtraction, hinge or detached candidate cost.

Keep **lambda = 0.05 in all five arms**. The loss magnitudes are deliberately not matched: L4/L5 rescale gradients by the source minibatch score. This is a comparison of the specified practical losses at fixed lambda, not a claim to isolate thresholding from every gradient-scale effect. Do not compensate by changing lambda, removing the sample mean, or adaptively normalizing gradients.

L1 and L4 keep encouraging lower teacher NLL below source levels. L2/L3/L5 have a no-further-incentive region. L4 is a batchwise scaling of NLL, not a selective small-miss penalty. Preserve these distinctions in the implementation and report.

### Objective and sparse schedule

Native T5 span-corruption CE is computed every optimizer update as the existing global valid-target-token mean. On each scheduled auxiliary update, choose one parent per rank, eight parents globally, using the identical retained selection schedule. Then:

\[
L_u=L_{\mathrm{T5},u}
 + I_u\,(8\times0.05)\,
   \frac1{8}\sum_{i\in A_u} F_i,
\]

where I_u is one every eighth optimizer update under the existing indexing convention, and A_u is the selected-parent set. There are 4,768 auxiliary updates and 38,144 auxiliary parents over the fixed adaptation budget.

DDP gradient averaging already supplies the mean across equally weighted ranks. Match the existing reduction exactly; do not divide by world size twice. If the scorer is microbatched, preserve the same scalar objective and global source anchor.

The factor `8*0.05` retains the executed sparse schedule. Do not replace it with dense updates, add a warm-up, or change the cadence when a loss is inactive. Log actual NLL, auxiliary loss and weighted contribution separately. The five arms use the same random source, Gumbel, noise, dropout and parent-selection schedules where applicable; source-anchor preparation must not consume the student's training RNG stream.

## 4. Anchor construction without changing the proposed losses

### L2: source-specific anchors

Use the existing scorer cache when its exact token IDs, source serialization, teacher revision, context, precision and scoring hash match. Compute missing values without gradients. Never use a moving clean reconstruction as the anchor.

### L3: fixed corpus anchor

Use a **fixed subset of 4,096 original C4 training source blocks**, drawn uniformly without replacement from the retained 19,531,264-example adaptation prefix using an independent seed **314159**. This subset size and seed are new operational choices for this loss sweep, not settings inferred from the earlier report.

Freeze the source IDs before scoring. Use the exact equal-length source-content serialization and qualified teacher. Compute m_D as the arithmetic mean of those 4,096 sequence NLLs in FP64, retaining the underlying scores and their hashes. Record sample count, mean, sample SD, SE and quantiles for audit; these do not authorize tuning the anchor. Transfer the frozen scalar using the experiment's normal loss arithmetic.

No validation/test examples, candidate generations, successful-run outputs, or score-based data filtering may enter S. No online EMA, quantile replacement, percentile target, learned baseline, or refitting after inspecting training. This is explicitly a subset-estimated corpus mean, not the exact whole-C4 mean.

### L4/L5: actual optimizer-minibatch mean

For each auxiliary update u, compute m_B from **all 512 underlying clean source examples in that update**, with the exact source serialization used by the teacher. It is not:

- the mean over only the eight auxiliary parents;
- a rank-local mean used independently per GPU;
- a microbatch mean, moving average or running corpus estimate;
- the mean of candidate NLLs.

If accumulation is needed solely for memory, B_u remains the union of all examples in that effective optimizer update. Correctly sum source NLLs/counts across ranks and accumulation microbatches before applying the one detached global denominator. Each sequence contributes one unit of weight regardless of its content length.

**Plan this source scoring explicitly.** The retained schedule contains 4,768 auxiliary minibatches, so these denominators require scores for up to `4768*512 = 2,441,216` source-row visits, not merely 38,144 selected parents. The data stream and scheduled batches are known in advance, and the teacher is fixed. Prefer one shared preprocessing/cache job that scores exactly the needed source rows, deduplicates by exact serialized IDs, and records the 4,768 minibatch means. Reuse this immutable cache for both ratio arms. Do not score every unscheduled minibatch unnecessarily.

The cache may be built in resumable shards. Other loss arms need not wait for ratio-anchor preparation. A ratio run must verify its update's source-ID hash against the cached batch membership before using that mean. Online exact scoring is also allowed with the same computation and detached mean. Never silently use eight parents as a cheaper approximation.

Use no-gradient FP32 teacher scoring with valid padding masks. Vary scoring batch size only within the qualification's validated numerical tolerances, and preserve the exact scorer. Cache keys include scorer and serialization hashes. Record the source-scoring GPU cost separately from adaptation and share it once in total study compute.

Use exactly `1e-8` in the denominator. Require finite positive anchors; invalid anchors are data/scorer errors, not permission to add a larger floor, clip scores or skip the batch.

## 5. Freeze the actual student, teacher and noisy-latent interface

These settings come from the completed equal-length study and must not drift during a loss-function experiment.

### Student and source handling

- Start every **new** arm from original `google-t5/t5-small`, revision `df1b051c49625cf57a3d0d8d3863ed4d13564fe4`, with matching initialization and parameter-sharing hashes. Do not continue from the trained B encoder or its optimizer state. The existing B checkpoint is the L2 comparison, not the common initialization for the other losses.
- Retain the **same original T5-small autoregressive decoder and tied output projection** for native and auxiliary branches. It has six decoder layers, width 512, eight heads, key/value width 64 and feed-forward width 2,048. No linear-head replacement, decoder copy, untied weights, prewarming or new full-text reconstruction objective.
- Native loss: unchanged 15% span corruption, mean span length 3 and original missing-span labels on the existing packed C4 stream.
- Auxiliary input: intact 568-position source blocks plus retained encoder EOS. Exclude packed document EOS/PAD from scored source content; source UNK remains content, as in the existing contract. Do not replace source handling with a candidate allowlist.
- Generate exactly L own-prefix **content** decisions, where L is the source's scored content length under the retained serializer. L varied from 561 to 568 in the prior selected training stream; it is not blindly set to 568 for every parent. Retain the exact 31,997-ID candidate allowlist from the contract.
- Suppress early EOS, PAD, sentinels, other excluded specials and padded vocabulary rows exactly as before. Termination is deterministic after L decisions and is neither sampled nor scored. No top-k/top-p, beam search, forced source words, reinsertion or gold auxiliary prefixes.
- Preserve ordinary student dropout 0.1 on all training forwards. Do not make the clean reference deterministic, reset dropout for each generated token, or add any dropout ablation.

### Noise and coordinates

For intact source x, compute:

\[
H=E_\theta(x),\qquad
h=(H-\mu_0)/s_0,\qquad
h'=0.95h+0.10\epsilon,\quad\epsilon\sim\mathcal N(0,I).
\]

Use retained constants

```
mu0 = -0.00089768231586020975
s0  =  0.17316756927500634
```

Verify their source manifest/hash. Add noise on valid latent positions with the existing attention-mask convention. Restore raw coordinates `H_prime = mu0 + s0*h_prime` before passing states to the native decoder. Do not refit the normalization during adaptation, normalize twice, change the shrinkage coefficient or describe this as a proven sampler residual-noise floor.

### Teacher contract

Use the **same frozen original-weight FP32 `google/t5-xxl-lm-adapt` 11B teacher**, with its exact revision/hash from `teacher_contract.json`. Its encoder context is the constant `[EOS]`, not source- or candidate-dependent context. Retain attended decoder-start PAD, correct causal right shift, direct shared T5 IDs and mean content NLL.

Keep the full **32,128-row teacher softmax denominator, including EOS**, even though student generation suppresses EOS and other token choices. Do not renormalize the teacher over student-allowed tokens. Source anchors and generated candidates use the same scorer. No string decode/retokenization inside the differentiable candidate path, teacher finetuning, quantization, BF16 teacher substitution or switch to GPT-2.

The teacher stays in eval mode with frozen parameters. Source anchors and its constant encoder context can be cached without gradients. Candidate scoring must retain derivatives through the frozen teacher's decoder inputs and target weights. This is the existing equal-length qualification, not a claim that the teacher is universally calibrated.

## 6. Method B remains exactly the tested straight-through recipe

At each autoregressive content decision, take the approved masked-policy student logits a, sample independent standard Gumbels g, and compute with relaxation temperature fixed at **tau=1**:

\[
S=\operatorname{softmax}((a+g)/\tau),\qquad
Q=\operatorname{onehot}(\arg\max(a+g)),\qquad
Y=Q+S-\operatorname{sg}(S).
\]

Use the existing exact allowed-token mask before both hard selection and the relaxation. The hard forward policy is unchanged across all five losses. Feed the student's own preceding straight-through tokens through its input embedding matrix, retaining its graph and differentiable caches. No gold prefixes or no-gradient generation followed by a different dropout replay.

For the teacher, right-shift Y through the **teacher's own** input embedding matrix and form the candidate score:

\[
\widetilde\ell_T(Y)
=-\frac1L\sum_{j=1}^{L}\sum_v
Y_{jv}\log p_T(v\mid Y_{<j},c_0).
\]

Y must participate in both teacher-prefix embeddings and target weighting. The forward result matches hard-token teacher scoring; the backward result is the existing biased straight-through surrogate. Preserve the full vocabulary mapping and teacher output normalization. Freeze teacher weights without wrapping its candidate decoder forward in `no_grad`.

For every arm, gradients flow from its scalar F_i through c_i, the frozen teacher interface, the student autoregressive prefixes, the decoder, h' and the encoder. Anchors are detached. L2/L3/L5 contribute zero auxiliary gradient below their thresholds. L1/L4 do not receive a hidden zero-cost gate. Do not reuse the old source-hinge activity flag to decide whether L1, L3, L4 or L5 backpropagates.

## 7. Shared training budget and execution

For each new arm, retain:

| Setting | Value |
|---|---|
| Training seed | 42 |
| C4 stream / tokenizer | Existing pinned English C4 and unchanged T5 vocabulary |
| Source packing / nominal length | 568 / 512 |
| Effective global batch | 512, eight ranks |
| Adaptation budget | 38,147 optimizer updates; 10,000,007,168 nominal positions |
| Source-example exposure | 19,531,264 examples; 11,093,757,952 source positions |
| Optimizer | Existing AdamW exclusions; lr 1e-4, min lr 1e-5 |
| Schedule | 500-update warmup, existing cosine decay |
| Adam parameters | Betas (0.9,0.999), epsilon 1e-8, weight decay 0.01 |
| Gradient clipping | Existing global max norm 1.0 |
| Precision | FP32 student parameters/state; retained BF16 student forwards; FP32 teacher/noise/loss reductions |
| Auxiliary schedule | One parent/rank every eighth update; multiplier 8*0.05 |
| Recovery / diagnostics | Existing checkpoint cadence; milestones 1B, 3B, 10B |
| Production resources | One independent allocation of eight H100s per new arm |

Reuse actual pinned configuration files and compare them against this table before launch. Do not silently resolve a genuine mismatch by changing one arm. Keep identical initialization, data exposure and parent-selection rules across the new arms and reused L2. Save all random-generator states on resume; anchor scoring and diagnostics must not perturb student RNG streams.

Use the approved existing EAI account/resources; the completed study used `snow.research.er`, eight H100s, 64 CPUs and 512 GB RAM per allocation. Submit independent jobs so the scheduler can run them concurrently when resources are available or queue them otherwise. Four new arms need 32 GPUs for simultaneous execution; do not assume that capacity or split arms into smaller unapproved allocations. Prepare anchors separately without holding production GPUs idle.

Use the validated fast-resume loader where compatible, retaining its source/sample/RNG checks; do not reintroduce the consumed-batch traversal that caused the previous B delay. Infrastructure changes must not alter model math, sample order or stochastic settings. Never cancel unrelated jobs, launch duplicate live replacements, overwrite completed artifacts or mutate shared environments.

Complete the full budget for each scientifically valid arm even if its intermediate scores are unattractive. Do not early-stop saturated hinge arms or promote only low-NLL variants. Recover implementation/infrastructure failures from verified checkpoints; a true unrecoverable numerical failure is a reported result, not permission to lower lambda, change noise or drop a loss silently.

## 8. Minimal implementation and required tests

Reuse the actual audited equal-length Method-B pipeline. Add a small project-owned loss function accepting `(candidate_nll, source_nll, corpus_mean, optimizer_batch_mean, loss_id)` and three small anchor/cache helpers as needed. Most changes should be loss selection, source-score preparation and configuration files. Do not fork the decoder or create five independent training implementations. Keep code readable, comments brief and ordinary PyTorch operations explicit; keep the README to setup/run instructions.

Before production, run unit tests plus one shared disposable eight-H100 smoke test covering all five loss choices. Required checks:

1. **Scalar values and derivatives.** With fixed detached anchors, verify each formula analytically for costs below, equal to and above its threshold. Derivatives with respect to c are respectively `1`, source-hinge indicator, corpus-hinge indicator, `1/(m_B+delta)`, and batch-hinge indicator divided by that denominator. Anchors have no gradients. Test L5's exact threshold and show L4 still has gradients below ratio one.
2. **Exact batch anchor.** The distributed mean equals a single-process arithmetic mean over the identical 512 serialized source examples, even with unequal local counts in a test fixture or accumulation. It must differ from the eight-selected-parent mean on a deliberately nonuniform fixture. Verify cached batch membership, source hashes and update indexing.
3. **Corpus anchor.** Sample IDs were frozen before scoring; all are training examples; cached per-example scores reproduce the stored mean. Never replace the prior C4 normalization constants with this NLL anchor.
4. **B forward/backward.** On identical hard candidate IDs, ST teacher scoring equals direct-ID FP32 scoring under the qualified tolerances. Positive-cost fixtures reach student encoder and decoder parameters, including the own-prefix path, with no teacher gradients. Below-threshold hinge fixtures have zero auxiliary gradients. Do not infer expected derivatives by finite-differencing argmax.
5. **Native training identity.** Lambda zero reproduces the existing native-only computation under matched RNG. L2 matches the completed B implementation; no inherited noisy CE, SIGReg, reinsertion or alternate student class is accidentally activated.
6. **Protocol invariants.** Candidate length equals the source content length, all selected token IDs satisfy the retained allowlist, first-token/start-PAD shifting is correct, source information never enters teacher context, and source scores/anchors are detached. Empty/invalid outputs are errors, not omitted observations.
7. **Scale and runtime.** Check finite actual losses and gradients for all variants, including an always-active NLL update, rather than benchmarking only an inactive hinge. Report peak memory and complete-update throughput including candidate teacher input-gradient cost. Teacher-weight hashes remain fixed.
8. **Resume.** Save/load the loss ID, corpus/batch anchor hashes, optimizer/scheduler, source positions and stochastic state. Exact reference checks use the already-tested deterministic verification mode; do not claim production bitwise reproducibility that has not been demonstrated.

Freeze configs and implementation after smoke tests. Changes needed to fix a real bug must be recorded and applied consistently; do not use smoke scores to retune the five scientific definitions.

## 9. Diagnostics that explain the loss comparison

The previous B run had positive rank-mean hinge cost on only **45 of 4,768 auxiliary updates**; its final 16-source held-out hinge was zero. These are reported observations motivating activity diagnostics, not evidence that some new loss must win.

At initialization and the retained 1B/3B/10B milestones, reuse the fixed held-out source set, native-loss evaluation and own-prefix generation protocol. Keep a common evaluation-mode diagnostic separate from ordinary dropout-on training statistics. Do not change scoring precision or choose examples by quality. For diagnostic L4/L5 denominators, use a fixed held-out 512-source batch containing the scored parents; prepare its source anchor once. Label it as a diagnostic minibatch, not the training corpus anchor.

Log and retain, using existing formats:

- Native T5 CE; candidate/source mean NLL; source-relative excess NLL; the arm's actual unweighted and weighted loss; applicable anchor/denominator.
- Fraction of auxiliary parents above source, corpus and available batch thresholds. Hinge-active fractions describe parents; also retain the update-level indicator comparable to the previous 45/4,768 statistic. For L1/L4, do not label a positive NLL as a hinge violation.
- Occasional encoder/decoder component-gradient norms, pre-clipping global norm, clip frequency and nonfinite counts. Keep lambda fixed even when normalized losses produce smaller gradients.
- Candidate lengths, allowed-token/empty validation, source/candidate teacher token counts, cache hits, wall time and allocated GPU-hours.
- Fixed decoded examples and their raw scores for all arms. No generated-output filtering and no automatic extra fidelity loss.

Do not rank different loss forms by their raw scalar magnitude: NLL and normalized excess NLL have different scales. Compare common raw teacher diagnostics and, decisively, downstream generation metrics. A low or zero hinge is not itself the experiment's success criterion. Report whether different behavior coincides with sustained auxiliary activity or mere global scaling; do not claim a causal mechanism from this one seed alone.

## 10. Downstream ELF training is part of every new pipeline

At 38,147 adaptation updates, export **only the final encoder and unchanged tokenizer**. Do not pick the best intermediate checkpoint by teacher loss. Discard the temporary decoder/teacher from the downstream system; keep their checkpoints only as research artifacts.

Recompute only the usual scalar OWT normalization on the same retained 4,096-example training prefix, using the existing encoder-export/normalization checks. Freeze the encoder in normal evaluation mode. Then train a **fresh ELF-B** with seed 42, batch 512, sequence length 1,024, the unchanged architecture and five OWT epochs. Expected counts are 19,018 updates per epoch and 95,090 total; verify against the actual sampler. Check the identical fresh-initialization hash where the retained implementation permits it.

Do not initialize ELF from the old trained B checkpoint, insert the auxiliary teacher at inference, replace the ELF decoder, change its optimizer, vary its bottleneck, or add these losses to ELF training. Reused L2 includes its already-completed final ELF checkpoint; do not retrain it solely to populate a new directory.

Each new arm requests its own eight H100s and can execute adaptation then ELF sequentially within its allocation, or via explicit scheduler dependencies. Complete export, freezing and final-EMA audits. A submitted or completed adaptation alone does not fulfill this GOAL.

## 11. Evaluation and loss selection

Use the **retained evaluation-only GPT-2 Large** checkpoint, revision `32b71b12589c2f8d625668d2335a01cac3249519`, with the unchanged scoring/tokenization/padding/1,024-token-cap protocol. Never substitute the training 11B NLL for downstream GenPPL.

Evaluate both retained samplers on final EMA checkpoints:

- Primary: 32 SDE steps, gamma 1.5.
- Secondary: 64 SDE steps, gamma 1.0.
- Ordinary CFG 1; existing logit-normal timing, latent length 1,024 and all other sampler settings unchanged.

Copy the executed equal-length study's `guidance-plan.json` and its deterministic refinement/selection rule **verbatim** into the new study's preregistration. Preserve the same ten-scale screen `{0.5,0.75,1,1.25,1.5,2,2.5,3,4,5}`, screening seed 10 and 250 outputs/setting, the retained bounded refinement budget, and at most three confirmed settings per arm/sampler. The previous experiment's new refinement outcomes are not prescribed choices for other losses; apply the same rule to their screening scores. Do not invent a different refinement rule because one is not visible in the prose report—retrieve the retained plan before execution.

Keep the [5.10,5.20] entropy band. Retain SC=3, an in-band best-GenPPL point (or the retained fallback if none), and the highest-entropy nondominated point, with the existing deduplication/fill rule. Freeze selections before confirming that arm's settings, using the copied plan's timing requirements. Never retune on confirmation results. Reused L2 retains its already-frozen selections and scores.

Confirm with seeds **20/21/22**, **1,000 requested outputs per setting and seed**, matched inference random streams where applicable. Every scientific arm receives the same search protocol; baseline reuse is not an extra search budget. Preserve new-arm screening failures and all scored/generated texts.

Report:

1. **GenPPL (lower):** for each inference seed, `exp(total evaluator NLL / scored-token count)`; then mean, sample SD and SE across the three seed-level values. Do not average sentence perplexities or pool seeds into one score.
2. **Entropy (higher):** mean per-output unigram entropy on the retained post-cap GPT-2 tokens.
3. **Repeated 4-grams (lower):** mean `1 - distinct_4grams / total_4grams` on the same tokens; undefined for fewer than four scored tokens.

Retain empty/invalid/undefined counts, duplicates, lengths before/after the cap, denominators and fixed full qualitative samples (seed 20, IDs 0–2 at each confirmed point). Do not discard outputs for low quality. Inference-seed bars are not training-seed uncertainty.

Produce one guidance/GenPPL-versus-entropy plot for each sampler with repeated-4-gram information, all measured screening points and confirmed means/uncertainties. Show matched SC=3 comparisons and comparisons at similar measured entropy/repetition. Retain the frozen in-band selections and paired inference differences. Do not interpolate a fictitious complete frontier or select only the lowest PPL.

The main comparator is `B-L2-SourceHinge`, the reused completed Method-B recipe. Previous estimator A/C, old SIGReg arms and native-infilling PA studies are historical references only; keep their names and results separate from the five new loss labels. They are not additional controls trained in this loss sweep.

Recommend a loss using the measured GenPPL/entropy/repetition trade-off and activity/compute diagnostics. State conflicts when one sampler or metric favors a different loss; do not require a winner when the observations do not support one. Selection of Method B is already fixed and is not overturned by this report.

## 12. Deliverables and accounting

Deliver a short `PROTOCOL.md`, five small loss configs, exact setup/launch/resume commands, the loss-selector tests, reusable anchor manifests/cache, baseline-reuse audit, final checkpoint/encoder bindings, per-update summaries, milestone diagnostics, all per-seed/per-example evaluation records, final `RESULTS.md`, and the sampler-specific plots. Reuse the project's established evidence files rather than creating redundant documentation.

Write `loss_selection.json` recording:

- fixed estimator B, student-decoder identity, 11B scorer identity, noise and scoring contracts;
- the five exact formulas, lambda, epsilon, corpus subset/mean and optimizer-batch anchor scope;
- which L2 artifacts were reused or why a rerun was necessary;
- all completed/failed runs and output/checkpoint identities;
- recommended loss or unresolved comparison, evidence and competing operating points;
- paths to all results and compute records.

Report shared anchor-preparation and smoke GPU-hours once, each new production allocation's realized GPU-hours, and stage times as nested quantities. Historical B compute remains a labeled reused cost, not additional compute charged to this sweep. Record preprocessing teacher tokens/cache misses and actual ratio-arm anchor work; do not conceal this cost by counting only adaptation forward time. Exclude queued time and do not add nested stage totals twice.

Completion means all applicable fixed-budget adaptations, final exports, fresh ELF trainings and confirmed guidance evaluations have finished, or a specific failure is documented with retained evidence. Do not conclude from successful job submission. Do not start a lambda/noise/temperature sweep, another training seed, a teacher change or a follow-up method after this goal; return the five-loss comparison for the owner's next decision.

## Source basis

- Owner's five loss definitions and explicit selection of Method B in the current conversation.
- Supplied report: **Equal-length T5-11B A/B/C study — final results**, including its executed decoder/scorer/length protocol, normalization, training cadence, result tables, artifact locations and release identifiers.
- Retained contracts and manifests named above. Their exact hashes must be verified locally before training.

The corpus subset size/seed and anchor-cache preparation plan are explicit operational specifications added for this sweep. They are not claims about what the previous study already ran. No new literature assumptions or architectural modifications are required.

# GOAL1 — Qualify the 11B T5-compatible teacher before training

## Objective and routing

In `yashizhang/ELF`, determine whether **`google/t5-xxl-lm-adapt` (approximately 11B parameters)** provides a numerically stable, useful **prefix-free full-text AR NLL** for the proposed noisy-latent fluency objective. Also verify its token-coordinate interface for straight-through Gumbel gradients. Do not adapt any model or train ELF in this goal.

Produce one versioned `teacher_qualification/decision.json`:

- **PASS:** execute only `GOAL1_True.md`: compare gradient recipes A/B/C using this same 11B teacher.
- **FAIL:** execute only `GOAL1_False.md`: drop B and compare A/C using GPT-2 Medium.
- **BLOCKED:** an unresolved download, implementation, hardware, or decoder-contract issue is not evidence of scorer failure. Report the blocker; do not launch either production branch.

Do not substitute the 3B checkpoint, FLAN-T5, UL2, a tuned prompt, or a fitted scoring correction. Do not sweep the five loss functions yet. The next stage uses only the source-anchored hinge with coefficient 0.05.

Here “qualified” means **empirically suitable for the intended relative-NLL penalty**, not a proof of absolute probability calibration, semantic correctness, or resistance to every reward exploit.

## Preserve the intended method

The future auxiliary path is:

`complete source x -> student encoder -> h -> 0.95 h + 0.10 epsilon -> complete decoded output y -> teacher score`.

There is no source span removal in this branch, no reinsertion, no copying visible source text into the candidate, no auxiliary noisy-reconstruction loss, and no requirement that y reproduce x. Native T5 span-corruption training is a separate, retained loss. Coordinates h are the fixed-normalized encoder latents; epsilon is standard Gaussian. The perturbation is an experiment choice, not a noise floor guaranteed by ELF's velocity denominator clipping.

### Student-decoder contract: do not silently settle an unresolved architecture

The discussion fixed the complete-output path and gradient choices but did **not unambiguously finalize the auxiliary student decoder**. This qualification goal does not need that choice: use real text and synthetic vocabulary logits for its tests.

Before either follow-on launches training, record an owner-approved `student_decoder_contract.json` identifying the auxiliary decoder, initialization, whether it is parallel or autoregressive, its vocabulary, and its termination policy. Recover an explicit decision from local project instructions if one exists. Otherwise flag this one unresolved choice and stop production rather than inventing a new linear head or defaulting back to the old native-infilling decoder. Original T5's decoder is still needed for the unchanged native T5 loss; that fact does not settle the auxiliary decoder choice. A new auxiliary head, head warm-up, or full-text reconstruction objective needs an explicit decision and is outside these goals.

## Reuse the project, pin sources, keep the implementation small

Use the existing checkout, environment, C4/OWT caches, scoring utilities and scheduler conventions. Known compatible starting point: `guidance-sweep-cd` at `d2070e21e866ce6833ea02a8a891e5c3af8cc5a5`. Prefer the latest local implementation containing verified scorers, while preserving existing artifacts and recording the actual base commit. Do not reset the worktree or rerun completed training. Work in a new study branch/output root.

Resolve and record immutable revisions for the 11B teacher, its tokenizer, original `google-t5/t5-small`, and `openai-community/gpt2-medium`. The latter is a **reference scorer**, not the acceptance oracle. Preserve the pinned Transformers version if supported; any necessary compatibility patch must be small and recorded.

Request **one eight-H100 allocation**, using the existing account (`snow.research.er` where still applicable). Replicate the frozen teacher across GPUs and shard independent texts; start at teacher microbatch 1. Do not quantize or fine-tune it. Prefer BF16 forward with FP32 log-softmax/reductions and measure an FP32 reference on a small subset. Use existing storage; large weights/results remain outside Git. Record actual GPU-hours, not a promised runtime. No production training allocations are submitted by this goal.

One reusable scorer, a fixture builder, a qualification script and focused tests are sufficient. Avoid a new training framework, excessive logging, or a separate implementation for each test.

## Exact prefix-free score

Let y=(y_1,...,y_T) be a nonempty sequence of content token IDs. Use the **constant encoder context** c0=`[eos_token_id]`, with attention mask `[1]`, for every source and candidate. Use the teacher's configured decoder-start token (normally PAD for T5) with a valid decoder attention-mask entry. Right shift the targets correctly.

\[
\ell_T(y)=-\frac1T\sum_{i=1}^{T}\log p_T(y_i\mid y_{<i},c_0).
\]

Use natural logs, FP32 log probabilities and an arithmetic mean over **scored content positions**. Do not score the artificial BOS, appended termination EOS, or padding. EOS-only/empty content is invalid, not a zero-NLL sentence. A candidate's own source must never enter the teacher encoder or a teacher prompt. No future token may enter the decoder prefix for its own prediction.

For ordinary texts, tokenize once using the teacher tokenizer with explicit special-token handling. For the later shared-vocabulary experiment, score the student's actual hard T5 IDs directly in A/B/C, without decode/re-encode in one arm but not the others. Document that this is likelihood of the chosen token sequence; noncanonical segmentation may differ from a text's default retokenization. Retain the readable text and round-trip diagnostics.

Do not renormalize teacher logits over a restricted generation vocabulary: teacher NLL uses its full model vocabulary. Distinguish tokenizer IDs from extra padded rows in model matrices. Confirm an exact token-to-ID mapping for the usable student/teacher vocabulary and all needed special IDs, not just equal vocabulary sizes. Check SentencePiece assets, added tokens, and normalization settings. Shared vocabulary does not require shared embedding values or hidden dimensions.

The teacher stays in evaluation mode with every parameter frozen. Cache the **constant encoder context only**. No candidate-dependent encoder cache. Scoring known text is teacher-forced, not autoregressive teacher generation.

## Three small experiments

Freeze the fixture manifest, seeds and thresholds below before examining model scores. Thresholds are pragmatic preregistered engineering criteria, not claims taken from a paper. Use a small construction/debug subset disjoint from the final fixtures. Fix bugs before the final evaluation, retain failed attempts, and do not adjust criteria to obtain PASS.

### Experiment 1 — Correctness, numerical stability and vocabulary compatibility

Use 32 diverse C4 validation texts at each of lengths approximately 64, 128, 256 and 568 T5 content tokens. Use texts from separate documents and retain source IDs/hashes. Full fixture selection can be shared with Experiment 2.

Check:

1. Manual shifted-token log-probability sums agree with the wrapper; first-token prediction is scored, PAD/BOS is not accidentally masked, and padding is excluded.
2. A text scores consistently alone, in different padded batches, in reordered batches, on repeat calls, and on two GPUs. No dropout, RNG dependence, or global-batch normalization is allowed in the teacher score.
3. Changing a future target token leaves earlier predictions unchanged. Inspect the encoder input to establish that it is always c0.
4. On 32 examples, compare BF16 scoring with FP32 model-forward scoring. Test sources and corrupted examples, especially source-relative gaps near zero. Freeze the final scoring precision afterward; anchors and candidate costs must use it consistently.
5. Compare direct hard-ID scoring with `decoder_inputs_embeds` constructed from hard one-hot IDs. Values must match. Include mismatched student/teacher dimensions and padded-vocabulary-row checks.
6. Record token-ID/text round trips on natural text and corrupted token streams. Do not silently switch between canonical-text and direct-ID likelihoods.

Required numerical checks: all scores/logits finite; manual FP32 reductions agree to 1e-4 nats/token; repeated/batch-layout maximum changes at most 1e-4 for FP32 or 0.02 for BF16. The BF16 versus FP32 audit must have median absolute error <=0.02 and maximum <=0.10 nats/token, and >=95% sign agreement for source-minus-corruption gaps whose FP32 magnitude exceeds 0.10. If BF16 fails but FP32 passes within the available hardware, use FP32 for the whole scorer and subsequent arms; report the cost. If neither works after correctness fixes, mark BLOCKED, not “language model unreliable.”

### Experiment 2 — Does prefix-free NLL distinguish real text from degradation?

Use **256 held-out C4 parent texts**, 64 in each length band (64,128,256,568), plus **64 OWT-domain texts** reserved for this check, without model updates. Keep actual lengths and duplicate/document IDs. From each parent construct:

- The original text.
- Uniform replacement of ordinary T5 tokens at 10%, 30%, and 60%; exclude sentinels/PAD/EOS from replacement draws, keep token length fixed.
- A full permutation of ordinary tokens, preserving token counts and token length.

This is 1,600 primary sequences. Also include a small disclosed stress set (at most 128 texts) of punctuation-only strings, repeated words/4-grams, short fluent generic sentences, and the same natural text with leading/trailing whitespace. If available, score 128 fixed existing ELF outputs spanning original A and historical C/D/PA; reuse artifacts, never retrain to obtain them. These extra panels are diagnostics, not fitted threshold data.

Score the same text with the 11B teacher and the retained GPT-2 Medium scoring implementation. Tokenizations differ, so compare **pairwise rankings and within-teacher differences**, not absolute NLL or perplexity across teachers. Do not call GPT-2 ground truth. For generated T5 token streams, retain both direct-ID and canonical-text score diagnostics where their segmentation differs.

Report by domain and length band:

- Mean/median/quantiles of NLL and every paired corruption-minus-source gap.
- Win rates P(ell(corrupt)>ell(source)), with 95% Wilson intervals over independent parent texts; ties get half credit in descriptive win rates, but count as non-wins in the conservative gate interval.
- Median change across 10/30/60% replacement; fraction of parents with increasing severity scores.
- Agreement with GPT-2 Medium rankings; source-relative hinge active fractions, not an across-tokenizer numerical gap comparison.
- Finite failure counts and dependence on length, whitespace, topic, and repeated text. Short fluent generic text is allowed to score well: semantic fidelity is not the proposed reward.

**Preregistered utility gate**, using the 256 C4 parents:

- At 60% random replacement: clean text preferred >=90%, with 95% Wilson lower bound >=85%.
- At full token permutation: clean text preferred >=80%, with Wilson lower bound >=75%.
- Each C4 length band: >=80% wins against 60% replacement and >=70% against permutation.
- On 64 OWT texts: the same per-band lower floors (80% replacement, 70% permutation), without demanding the narrower C4 confidence bounds.
- Median replacement gaps are positive and nondecreasing from 10% to 30% to 60%; do not require every individual substitution to make text worse.

If GPT-2 Medium also fails a particular comparison, inspect fixture/scoring correctness rather than redefining “success.” The thresholds remain fixed. Systematic sentinel/punctuation artifacts, gross prefix-free score pathologies, or a clearly exploited representation of empty text must be reported and can make utility FAIL with an explicit, reproducible counterexample. Repetition stress alone is not an automatic failure criterion: ordinary AR NLL is not a diversity metric. Do not claim that this check proves the eventual training loss cannot be exploited.

### Experiment 3 — Can Choice B obtain a valid input gradient?

This is an interface test, **not a student-training experiment**. Use independent synthetic trainable logits over the actual student vocabulary on 16 short fixtures, with fixed Gumbel draws. Test lengths 16/64; include a microbatch-1 smoke test near the intended auxiliary length.

For logits a, temperature tau=1, hard one-hot H and relaxed S=softmax((a+g)/tau), set Y=H+S-stopgrad(S). Forward values are hard IDs. Right-shift Y and multiply by the **teacher's own input embedding matrix** to construct decoder inputs. Compute manual target-weighted NLL `-(Y * log_softmax(teacher_logits)).sum(vocab).mean(valid_positions)`; preserve Y in target weighting as well as prefix embeddings. Teacher weights stay frozen, but this forward must not use `no_grad`.

Verify:

- Hard-forward NLL agrees with the normal hard-ID scorer in the same precision and with identical masks. No detached string/retokenization step is inside the differentiable path.
- Student-logit/input-embedding gradients are finite and nonzero for a nontrivial fixture; teacher parameter gradients remain absent, weights unchanged.
- The teacher respects causal shifting. A last-position target still has a token-choice gradient from target weighting.
- No hard-coded T5-small weight tying, output scaling or hidden dimension is applied to the larger teacher; use its own forward implementation.
- Record measured memory/time for scorer-only and input-gradient passes. Reduce the auxiliary microbatch or use correctly tested activation checkpointing if needed; do not swap to a smaller teacher or quantize.

Do not finite-difference argmax and expect agreement with a straight-through derivative. A/B forward equivalence is testable; the straight-through gradient is intentionally a biased surrogate. A separate fully soft toy fixture can be finite-differenced to test the differentiable implementation.

## Decision and deliverables

Write `decision.json` with status, scoring_qualified, vocabulary_compatible, gumbel_interface_ready, every numeric gate, explicit reasons, source/code/model hashes and `next_goal`. PASS requires the utility and numerical checks plus a working compatible input-gradient interface. A genuine utility failure gives FAIL and routes to `GOAL1_False.md`. An unresolved implementation or resource problem gives BLOCKED; do not misrepresent it as failed prefix-free language scoring.

Retain a small `REPORT.md`, per-example scores/paired gaps, fixture manifest, exact scorer contract, tests, and compute record. The report must say which scoring convention is qualified and that thresholds were design choices. Do not fit a prompt, a temperature, or an NLL offset during qualification. Do not optimize the model or decoder during this goal.

Stop after writing the routing decision. The follow-on goal is a separately authorized execution stage; never run both branches or start a five-loss sweep. No teacher has been empirically qualified merely because this GOAL was written.

## Primary references

- Model and LM-adaptation description: https://huggingface.co/google/t5-xxl-lm-adapt
- Shared vocabulary/model families: https://github.com/google-research/t5x/blob/main/docs/models.md
- T5 decoder embeddings, shifts, and native span task: https://huggingface.co/docs/transformers/v4.44.2/en/model_doc/t5
- Project base: https://github.com/yashizhang/ELF/tree/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5

These sources support the implementation background, not the empirical gate thresholds.

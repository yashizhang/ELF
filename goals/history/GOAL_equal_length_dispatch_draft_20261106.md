# GOAL — Run the equal-length A/B/C noisy-latent fluency study

## Current owner authorization and scope

On 2026-11-06 the owner explicitly requested: try the method with equal-length source and candidate texts, modify the goal accordingly, and run the A/B/C sweep through the Codex agent in tmux session `elf`.

This is the next execution goal after the completed 11B teacher qualification. It authorizes implementation, focused validation, the three A/B/C experiment arms, their prescribed downstream ELF comparison, and the final evidence-based report. The former qualification-only stop instruction and automatic routing to GPT-2 Medium do not govern this new study. Use the same frozen `google/t5-xxl-lm-adapt` teacher in all three arms. Do not run an A/C-only fallback or a five-loss-function sweep.

The owner has chosen to remove variable-length comparisons from the auxiliary objective. Equal lengths remove the observed shortening counterexample and put each pair on the same token-count basis. They are a design restriction, not a mathematical guarantee of identical calibration or absence of all reward exploits: EOS probabilities still depend on the token history. State the empirical evidence accurately without treating that caveat as a reason to decline the authorized study.

## Preserve the previous qualification and reuse its evidence

The completed study is in `/home/toolkit/ELF-teacher-qualification/teacher_qualification/`, with large artifacts in `/home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106/`.

Keep its original `decision.json`, `REPORT.md`, fixtures, scores, manifests, commits, and audit intact. The original FAIL addressed the earlier full-text contract and included 568-token clean anchors versus shuffled 128-token candidates. Record this new scope separately; do not retroactively relabel that decision or refit thresholds.

Existing evidence to reuse:
- All 21 registered equal-length corruption-ranking gates passed, including the 568-token C4 and OWT bands.
- Original-weight FP32 scoring passed numerical checks; BF16 failed the layout/padding tolerance. Use the verified FP32 teacher for both anchors and candidates.
- Vocabulary coordinates and the straight-through input-gradient interface passed; 17 synthetic gradient cases include length 568.
- The EOS preference beyond roughly 256 decoder positions remains a disclosed property. No same-length utility failure was established by the shorter-candidate counterexample.
- Original qualification completed with 23 focused tests and one eight-H100 allocation. Do not repeat its completed workload merely to start this stage.

Retain a copy of the previous goal under `goals/history/GOAL1_qualification_11b_20261106.md`. Develop in a new study branch/worktree and output root, based on the verified qualification implementation. Preserve other branches, historical PA/C/D/A runs, checkpoints, data, and active jobs.

## Mandatory equal-length auxiliary contract

For each auxiliary source, let L be the number of scored T5 content-token positions. Require

`len(source_content_ids) == len(candidate_content_ids) == L > 0`

for every source/candidate pair in A, B, and C, in training, preflight, diagnostics, and evaluation of this auxiliary loss. Check this invariant at the scoring boundary; a mismatch is an error, not truncation, padding-as-content, or a zero-cost sample.

Use the existing adaptation source-length setting (568 source positions) unless an existing owner-provided A/B/C specification states otherwise. Record the actual scored content L and treatment of any packed-document boundaries. L may vary across examples if their source content lengths differ, but it must match within every pair. Downstream ELF retains its established 1,024-position OWT training configuration. Moving the auxiliary objective to 1,024 content tokens is not required by downstream ELF's length; if an approved recipe does require it, first check the scorer and gradients at that length because the retained qualification stops at 568.

The auxiliary path remains:

`complete source x -> student encoder -> fixed-normalized h -> 0.95 h + 0.10 epsilon -> complete candidate xhat of exactly L content tokens -> frozen teacher score`

Use standard Gaussian epsilon in the fixed-normalized coordinates. Generate the candidate's full content; there is no source span removal, reinsertion, copying of visible source tokens, noisy-reconstruction auxiliary loss, or requirement that xhat reproduce x. Retain the existing native T5 span-corruption loss as a separate training loss.

For an autoregressive auxiliary decoder, suppress EOS/PAD/sentinels and invalid padded vocabulary rows at content positions, generate exactly L ordinary content tokens, and terminate only afterward. Record sampled-action log probabilities under the actual constrained generation policy. For a parallel decoder, emit exactly L valid content positions with the same shared vocabulary policy. A maximum-generation-length cap alone is insufficient if early EOS can shorten the candidate.

Score the student's actual hard T5 IDs directly, consistently across all three arms. Do not decode/re-encode one arm or use text length/word count to enforce equality. Padding and structural termination tokens are not scored content. Preserve readable outputs and canonical round-trip diagnostics separately. Reject empty and whitespace-only candidates according to the verified scorer contract.

## Teacher score and loss

Use the pinned 11B teacher and tokenizer from the completed qualification. Its encoder context is always the constant EOS-only sequence with mask [1]; source text never enters the teacher encoder or a prompt. Right-shift decoder targets correctly, retain the attended decoder-start token, and prevent future-target leakage.

For either z=x or z=xhat with L scored content tokens:

`ell_T(z) = -(1/L) * sum_i log p_T(z_i | z_<i, encoder=[EOS])`

Use original-weight FP32 model forward and FP32 full-vocabulary log-softmax/reductions. Teacher NLL retains EOS and all model output rows in its denominator even when those IDs are excluded from student generation. Do not remove EOS from the teacher denominator, fit a prompt/offset/temperature, quantize or fine-tune the teacher, or silently replace it.

The only auxiliary cost in this study is:

`c(x,xhat) = max(0, ell_T(xhat) - stopgrad(ell_T(x)))`

with coefficient 0.05. Cache the source anchor consistently in the same precision and convention. No bonus is awarded below the source score. The teacher remains frozen and in evaluation mode. Ordinary scalar scoring can use no_grad; the B input-gradient path must preserve autograd through the teacher operations.

## Recover the intended A/B/C definitions and decoder contract

A/B/C here are the owner's three gradient recipes referenced by the previous goal, not historical ELF baseline labels or a five-loss sweep. Preserve the intended arm definitions and matched forward sampling; do not invent new arms from their letters.

The original goal referenced `GOAL1_True.md`, but this file was not found in the active checkout, qualification worktree, inspected attachments, or local project notes during handoff. Recover the previously supplied specification from available project/session evidence if possible. Choice B is explicitly the straight-through Gumbel interface; the exact A and C definitions must be grounded in the owner's specification.

The previous goal also explicitly left the auxiliary student decoder unresolved. The latest owner instruction fixes equal-length output and authorizes execution, but does not name a decoder architecture. Recover any existing explicit decoder decision and record `student_decoder_contract.json` with decoder identity, initialization, autoregressive/parallel behavior, vocabulary and exact-L termination. Do not silently add a new linear head, head warm-up, or full-text reconstruction loss, or revert to the historical native-infilling auxiliary path.

A clarification about the missing A/B/C definitions and decoder has been sent to the owner in the sending chat. Continue independent implementation and validation of the equal-length scorer/generation contract and recover available evidence while the answer is pending. Do not launch mislabeled or architecturally invented production arms. If these details remain unavailable, report the precise missing scientific configuration; this is not a request for another authorization to run the study.

For B, retain the verified hard-forward straight-through construction Y=H+(S-stopgrad(S)) with tau=1. Use the teacher's own embedding matrix for shifted prefix embeddings and preserve Y in target-weighted NLL as well. Teacher parameters stay frozen; input gradients remain finite/nonzero. Do not mistake a detached string conversion for a differentiable path.

## Implementation, validation and execution

Reuse the existing environments, C4/OWT caches, pinned source/model revisions, training utilities, verified scorer, export code, and evaluation infrastructure. Recover the A/B/C recipe's prescribed common budgets, optimizer, seed, milestones and evaluation settings; reuse established PA/ELF settings for shared infrastructure where the recipe is silent, recording the choices before submission. Keep all non-arm settings matched and use the same sources, source lengths, perturbation distribution and teacher convention.

Before production:
1. Verify exact per-pair L equality and masks in all three arms, including attempted early EOS, PAD, empty/whitespace and invalid vocabulary cases.
2. Verify matched hard-forward candidate/anchor NLL across the recipe implementations and correct gradient routing for the intended arm definitions. Reuse passing qualification evidence rather than rerunning the entire suite.
3. Run a focused end-to-end smoke test at the actual auxiliary L with the actual decoder and teacher. Record finite losses, gradient routing, memory and measured throughput. Retain generated examples and their source-relative gaps; include mild same-length degradations as diagnostics alongside the retained severe-corruption results.
4. Freeze a study manifest with arm definitions, decoder contract, token masks, common training/evaluation settings, code/model/data hashes and the explicitly selected account.

Proceed with the authorized three-arm experiments once these concrete configurations are established and the smoke checks pass. Monitor actual scheduler jobs/checkpoints, resume supported interrupted work, avoid duplicate submissions, and report queue uncertainty separately from measured runtime. Complete the prescribed downstream ELF comparisons, not just synthetic scorer tests.

Every job or node request, including smoke tests/retries/replacements, must explicitly use `--account snow.research.er`. Verify effective account settings before submission. Never submit to or modify `snow.research.afm` jobs. Existing storage mounts with that name may remain. Size CPU/RAM to the actual GPU workload and reuse allocations where practical.

## Deliverables and completion

Produce a versioned study manifest, equal-length scorer contract, approved decoder contract, focused validation results, per-arm checkpoints/compute records, paired auxiliary diagnostics and the prescribed downstream ELF evaluation and report. Distinguish measured fluency, repetition/diversity, gradient behavior and downstream transfer; lower NLL alone is not semantic fidelity.

The report must make clear that this is an owner-authorized follow-on under a revised equal-length contract, with the historical qualification retained. Do not claim the study succeeded merely because length equality holds. Record observed outcomes and limitations.

Maintain this as an active persistent goal until the full authorized A/B/C study and report are complete, or a verified unresolved scientific/resource blocker prevents further progress under the goal's normal blocked-status rules. Give an evidence-based initial stage and ETA, then update after measured training throughput is available.

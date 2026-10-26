# GOAL: Local latent robustness with a bounded language-model fluency penalty

## 1. Question and scope

Test Pierre-André's idea: after a small Gaussian perturbation of an encoded text input, decoding should still produce language that is no less plausible than the source, without encouraging arbitrarily low language-model perplexity.

The ultimate endpoint remains **better generation from a freshly trained ELF-B using the adapted, frozen T5 encoder**. Improving the temporary T5 decoder or the training teacher's score alone is not success.

Use `yashizhang/ELF`. Create a separate experiment branch from the inspected `guidance-sweep-cd` base, commit `d2070e21e866ce6833ea02a8a891e5c3af8cc5a5`. Inspect the actual checkout before editing; preserve uncommitted work and all previous C/D, guidance, and grouped-SIGReg artifacts. Reuse pinned data, original T5 weights, environment, optimizer/scheduler utilities, export code, ELF integration, and evaluation. Do not combine this intervention with either version of SIGReg.

### Explicit implementation choice: native T5 infilling, not a new full-text autoencoder

T5's existing decoder predicts missing spans and sentinel delimiters, not the entire original sentence. Keep that task. Encode the ordinary span-corrupted input, perturb its encoder states, generate missing-span content, and insert that content into the source's known holes. The frozen AR teacher scores the resulting **completed text**, never the sentinel target string alone.

This is a native-infilling realization of the proposed semantic idea. It is not a literal test of a full-text autoencoder around clean, intact-text encodings. State this distinction in the report. Do not silently introduce a full-text reconstruction task, new decoder, tokenizer, architecture, or learned latent adapter.

## 2. Three independent configurations

| Arm | Common noisy-reconstruction loss | Bounded AR fluency loss | Fluency gradient through noisy encoder states |
|---|---|---|---|
| PA-R: reconstruction control | Yes | No | Not applicable |
| PA-SG: stopped-latent fluency | Yes | Yes | No: detach only at the auxiliary sampling interface |
| PA-E2E: direct encoder fluency | Yes | Yes | Yes |

Each arm starts independently from the same original pretrained `google-t5/t5-small`; do not initialize from C, D, a grouped-SIGReg checkpoint, or another new arm. One training seed, **42**, per configuration. Request **8 H100 GPUs per arm**, using the existing cluster configuration. Submit independent jobs; the scheduler decides concurrency. Do not oversubscribe the same allocation. For a strictly two-arm budget, PA-R and PA-E2E are the priority pair; the default scope here is all three.

PA-R versus PA-SG asks whether the language prior helps beyond matched noisy reconstruction. PA-SG versus PA-E2E asks whether allowing an additional gradient through the latent interface helps encoder transfer. Original A remains a reference, not a substitute for PA-R.

**Tied-weight qualification:** preserve T5's existing shared input/output embeddings. In PA-SG, the auxiliary loss must give zero gradient to encoder-only Transformer parameters through the latent path, but shared embeddings can still receive gradients through the decoder. Call this arm "stopped-latent," not "strictly decoder-only parameters." Do not untie or selectively freeze shared weights to manufacture a cleaner comparison.

## 3. Fixed settings and preserved recipe

These are proposed first-round settings, not previously validated optima. They are identical across arms except for the two flags in the table.

- Adaptation: existing English C4 stream and 568-position source packing; 512 nominal positions counted per source example.
- Native corruption: the existing 15% token corruption, mean span length 3, sentinels, boundary handling, targets, and masks.
- Budget: **10B nominal adaptation positions**, global batch 512, 38,147 optimizer updates. Retain checkpoints at the first updates reaching 1B, 3B, and 10B positions, plus the existing recovery cadence.
- Optimizer: retain the inspected continuation configuration: AdamW; learning rate `1e-4`, floor `1e-5`, 500 warmup updates, existing cosine schedule, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01` with existing exclusions, gradient-norm clip 1.0.
- Ordinary T5 dropout remains **0.1 in all student training forwards**, including auxiliary reconstruction and sampled decoding. No special dropout-off clean reference, custom dropout schedule, EMA teacher, or new stochasticity rule. Normal evaluation uses evaluation mode.
- Small latent perturbation: **sigma = 0.1** in the fixed normalized representation coordinates. This is additive local Gaussian noise, not the ELF rectified-flow noise scale of 2, and not SDE gamma.
- Noisy-reconstruction coefficient: **alpha = 1.0**.
- Fluency coefficient: **lambda = 0.05**, identical in PA-SG and PA-E2E; zero in PA-R. This coefficient is a new setting for the loss defined below, not a transfer of SIGReg's numerical calibration.
- Fluency tolerance: **delta = 0** nats per teacher token: no reward for making text more predictable than its original source.
- Auxiliary reconstruction: one parent selected uniformly from each rank's native batch, i.e. eight parents globally per update. Reuse these parents' existing native corruption and encoder states.
- AR-sampled auxiliary update: every **K = 8** optimizer updates, one sampled completion per selected parent. Apply the explicit K multiplier below. There are no extra optimizer steps.

Do not sweep noise, learning rate, teacher, loss coefficients, or decoding temperature in this round. Preserve the existing data exposure convention. Report auxiliary encoder/decoder passes, sampled tokens, teacher evaluations, wall time, and GPU-hours separately; repeated views are not new source-data exposure.

## 4. Exact shared objective

For source text tokens `x`, the existing collator produces span-corrupted encoder input `a`, missing-span target sequence `y`, and its padding masks. Extend its metadata only as needed to reconstruct the original source positions; do not change corruption itself.

Let `h = E_theta(a)` be the raw encoder states. Using the existing fixed original-T5 C4 calibration `(mu0, s0)`, define:

\[
 z=(h-\mu_0)/s_0,\qquad z_\sigma=z+\sigma\epsilon,
 \quad \epsilon\sim\mathcal N(0,I).
\]

Noise is applied to nonpadding encoder positions, including valid sentinel positions. Restore raw coordinates before the existing T5 decoder:

\[
 h_\sigma=\mu_0+s_0z_\sigma=h+s_0\sigma\epsilon.
\]

Do not feed normalized states directly into the pretrained decoder, normalize per example, or refit `(mu0,s0)` during adaptation. Reuse and verify the original calibration artifact. Keep numerical reductions and noise scaling in FP32; reuse existing BF16 forward autocast. Fixed calibration does not prevent the encoder from increasing its output scale: log raw-state RMS/std and the realized noise-to-signal ratio so scale inflation is not mistaken for useful linguistic robustness.

The common supervised objective is

\[
 L_{\rm base}=L_{\rm native\ span}+\alpha L_{\rm noisy\ span},
\]

where native span CE is unchanged on the full batch and noisy span CE predicts the **same existing targets** from `h_sigma` on the auxiliary subset. Each CE is a mean over its own valid target tokens, with correct global weighting across ranks. Both terms update encoder and decoder in all arms.

This adds one Gaussian-noisy decoder reconstruction pass; it does not replace the original clean-latent span CE. Its presence in PA-R makes the fluency comparison interpretable.

## 5. Sampling and completed-text construction

Use the existing T5 decoder autoregressively, conditioned on `h_sigma`. Preserve ordinary training dropout. Use temperature **1**, no top-k/top-p, beam search, rejection sampling, or best-of-N selection.

To keep this a controlled local-infilling experiment, fix the already known native target's sentinel layout and span token counts. At sentinel/EOS template positions, feed the prescribed structural token. At ordinary missing-token positions, sample from the decoder distribution renormalized over ordinary tokenizer IDs, excluding special tokens and unused vocabulary padding IDs. Condition each new prediction on its own previously sampled content, not the missing ground-truth content.

Record log probabilities **under this actual constrained distribution** only for sampled content positions. Forced structural positions have probability one under the sampling policy and contribute zero log probability. Do not leak gold missing-token identities into the sampled prefixes.

Scatter sampled span tokens back into their original source holes. Preserve every originally visible source token and every original document boundary. Completed text has the same source-token length and boundary layout as `x`; this avoids rewarding early EOS, erased spans, or shorter outputs. Use the same deterministic text serialization for source and completion before teacher retokenization.

This auxiliary fixed-layout sampling constraint is a deliberate, disclosed choice. It applies only to the auxiliary loss and its infilling diagnostics; **ELF generation remains unconstrained and unchanged**. It tests fluent replacements in fixed holes, not unconstrained variable-length text generation.

Unit test that reinserting gold target content reconstructs the source exactly, and that sampled insertion modifies only eligible masked source positions.

## 6. Bounded frozen-AR penalty

Use frozen **`openai-community/gpt2-medium`** as the training scorer, with its own tokenizer. Resolve and pin its exact revision once before any arm runs. Use it in evaluation mode with no gradients. Keep the existing pinned **GPT-2 Large** strictly evaluation-only.

This is a scalar sequence-score objective; no vocabulary alignment between T5 and GPT-2 is needed. Do not compute KL between incompatible token-probability arrays, backpropagate through teacher tokenization, or claim this is an exact sequence-KL implementation. It implements the later, capped-perplexity proposal in the chat, not its initial KL pseudocode.

For serialized text `u`, let `ell_A(u)` be teacher negative log-likelihood in nats, averaged over its content tokens. Use a fixed BOS convention and exclude padding from the denominator. Score all tokens: if necessary use overlapping windows respecting the teacher context limit, scoring each target once rather than silently truncating. Treat unscorable source/complete pairs as errors to diagnose, not zero-cost successes.

For the original source `x` and sampled completion `x_hat`, define

\[
 c(x,\hat x)=\max\{\ell_A(\hat x)-\ell_A(x)-\delta,0\}.
\]

The original source score is a detached fixed target for this example; never use a moving student reconstruction as the target. The hinge removes further reward below the source NLL; it does not cap the penalty for increasingly bad text. Use NLL, not exponentiated perplexity, in the training loss.

This is a **fluency constraint**, not a semantic-equivalence guarantee. The native/noisy target CE supplies the fidelity pressure. Do not add a learned semantic reward, entropy bonus, reference-policy KL, contrastive term, or another reconstruction task.

## 7. Correct, small score-function update

Hard token samples are not differentiable. Use a plain REINFORCE/score-function estimator, without PPO, GRPO, a critic, or a new RL framework.

For a sampled missing-span content sequence `y_hat`, let

\[
 S=\sum_{j\in\text{sampled content positions}}
       \log q_{\theta,\phi}(\hat y_j\mid\hat y_{<j},h_\sigma,\text{template}).
\]

The exact surrogate to minimize on an auxiliary update is

\[
 L_{\rm PG}=\operatorname{stopgrad}(c-b)\,S.
\]

Use the **sum**, not the mean, of sampled-action log probabilities. The scalar cost is already length-normalized by the teacher; replacing the sum by a per-span mean would change the relative weighting of examples and must not happen silently. A positive above-baseline cost must reduce the sampled completion's probability under gradient descent.

For variance reduction, `b` is a scalar EMA of costs from **previous** auxiliary updates, initialized to zero, decay 0.95. Detach it and update it only after constructing the current loss, using the global mean current cost. Do not center costs by a mean containing the same sample and call the estimator unbiased.

The implemented per-update loss is

\[
 L=L_{\rm base}+K\lambda\,\mathbf1_{\{\text{auxiliary update}\}}L_{\rm PG},
 \qquad K=8.
\]

This makes the average auxiliary coefficient lambda rather than lambda/8. Report the expected cost separately from the surrogate, whose numerical value is not a fluency metric. Log the coefficient and cadence explicitly.

**PA-SG:** use `h_sigma.detach()` only for the sampled-policy branch. Do not detach the ordinary or noisy CE branch.

**PA-E2E:** keep `h_sigma` attached for the sampled-policy branch. Gradients flow through decoder probabilities into encoder states and encoder-only parameters.

**PA-R:** omit the sampled-policy loss and training teacher; retain identical native/noisy reconstruction and source budget.

Sampling/log-probability consistency is mandatory. The simplest correct implementation is a small autoregressive loop that samples detached token IDs but retains the graph for their selected log probabilities. Differentiable decoder caches must not be detached. The frozen teacher score is computed without a graph.

Do not call a no-grad generation API and then try to backpropagate its output IDs. Do not score the same trajectory with fresh decoder dropout masks and call that an exact on-policy gradient. If memory requires recomputation, replay exactly the same forward calls and RNG realization. Prefer the direct graph version and benchmark it first; do not disable dropout or use a straight-through/Gumbel estimator as an unreported workaround.

## 8. Implementation and preflight

Keep new code small, ordinary PyTorch, and readable. Reuse the existing trainer, data cache, model-loading utilities, checkpointing, and scheduler. No wholesale repository rewrite, library fork, or architecture change. Avoid introducing a large abstraction hierarchy or extensive redundant logging.

The old C/D objective is not an acceptable starting objective unchanged: it contains SIGReg, auxiliary dropout disabling, a hardcoded coefficient, and an encoder-only D path. All three new arms need full original T5 encoder-decoder training and no SIGReg. Preserve old entrypoints/results rather than changing their semantics.

Before full allocations, run focused tests:

1. Native CE/collator behavior is unchanged when both auxiliary coefficients are zero. Gold reconstruction through the span map is exact. Special-token/padding handling and constrained probability normalization are correct.
2. With `sigma=0`, latent perturbation is exactly identity. At sigma 0.1, empirical raw noise std equals `0.1*s0` on valid positions. Parameter/normalization initialization is identical across arms.
3. The fluency hinge is zero at/below the source score; the teacher has no gradients and unchanged weights. Source/candidate tokenization, causal shift, and scoring denominators are verified on hand-built text pairs.
4. A tiny enumerated categorical example verifies the score-function gradient/sign and baseline. A real sampled T5 trajectory verifies that retained log probabilities correspond to the actual sampling probabilities.
5. On the **auxiliary branch alone**, encoder-only parameter gradients are zero for PA-SG and nonzero for PA-E2E when a nonconstant cost signal is present. Report shared-embedding gradients separately. Base reconstruction gradients remain enabled in all arms.
6. A short real eight-GPU pilot verifies DDP loss scaling, frozen teacher, memory, complete-update throughput, resumability, and finite losses. This is implementation validation, not another research arm or a hyperparameter search.

Retain existing student training dropout and existing optimizer settings. Diagnose numerical/memory failures and report them; do not silently change sigma, loss weights, teacher, token constraints, or gradient route. Microbatching/checkpointing is allowed only with equivalent effective batches/objectives and reproducible stochastic behavior.

## 9. Adaptation diagnostics and checkpoint choice

At initialization and 1B/3B/10B milestones, use the same held-out examples across arms. Preserve training RNG around diagnostics. Record:

- Native span CE, noisy span CE, actual hinge cost, active-hinge fraction, teacher NLL difference, and occasional weighted component gradient norms.
- Clean and noisy infilling recovery at sigma `{0, 0.05, 0.1, 0.2}` in ordinary evaluation mode; score completed text with both the training teacher and evaluation-only GPT-2 Large. Include exact masked-token recovery, repetition, lengths, and unselected examples. Mark sigma other than 0.1 as diagnostics, not training settings.
- Clean **intact-text** encoder diagnostics and matched existing frozen-encoder readouts. These matter because ELF later encodes intact text, whereas the auxiliary task operates on native span-corrupted inputs.
- Fixed qualitative examples including numbers, names, and negation when present in the predetermined validation set. Improved AR score without source fidelity is not success.

Do not select a checkpoint by lowest teacher NLL or lowest auxiliary loss. Every successful arm exports its final fixed-budget encoder. Keep intermediate checkpoints for diagnosis/recovery, not hidden model selection. Do not silently abandon a scientifically negative arm after the pilot.

## 10. Downstream ELF and inference

For each completed arm, export its encoder and unchanged tokenizer, discard the temporary T5 decoder and training scorer, recalibrate the usual scalar latent mean/std on the same OWT training prefix, and train a **fresh ELF-B for five OWT epochs** using the existing recipe. Use seed 42 and identical fresh ELF initialization across arms; verify the frozen encoder actually loaded from that arm's export.

No AR teacher, fluency penalty, SIGReg, or learned reward is used during ELF training/inference. No joint adaptation of the encoder during ELF training. Preserve architecture, optimizer, effective batch, data order, noise/sampling conventions, and final EMA selection from the existing pipeline. The matched OWT exposure is the existing 95,090-update implementation, not an independently guessed step count.

Reuse the existing inference-only guidance-study protocol for all three new models: both 32-step/gamma-1.5 and 64-step/gamma-1.0 samplers; SC-CFG grid and frozen screening/confirmation rules; ordinary CFG fixed at 1; same evaluator, lengths, decoding and scoring conventions. Use matched screening seeds and fresh confirmation seeds, recorded before evaluation. Preserve existing A/C/D data; do not pool their inference seeds with the new study.

The primary comparison is **PA-SG and PA-E2E against PA-R** at comparable entropy and repetition. Report local A anchors and historical C/D results separately. One A anchor per sampler is not an A frontier. Report all screened points and fixed qualitative samples, including negative outcomes.

GPT-2 Large is not the exact training teacher, but it is from the same model family. Call it a separate evaluation checkpoint, not fully independent semantic validation. Report GenPPL, per-sample entropy, repetition, exact duplicates, lengths, empty rates, source-fidelity diagnostics, and actual text together. A lower teacher score or GenPPL alone does not establish improvement.

## 11. Deliverables and reporting limits

Deliver runnable configurations for PA-R/PA-SG/PA-E2E; minimal launch/resume instructions; immutable source/data/model/teacher pins; final T5/encoder/ELF checkpoints; raw generated samples and per-seed metrics; compact results and compute tables; and a brief report explaining each deliberate deviation below.

Large checkpoints and data remain outside Git, under separate study artifact paths. Do not upload or publish them automatically. Record actual scheduler allocations including failed attempts without double-counting stage time. Existing cluster account/resources should be verified from the reusable launcher before submissions.

Completion means the specified training and evaluation results exist, not merely that scripts were written or jobs submitted. Report real blockers or failed runs honestly; do not fabricate completion or silently substitute a smaller budget.

### Changes that must appear in any eventual method description

1. Native T5 span training is retained; small Gaussian noise and a matched auxiliary noisy-span CE are added.
2. The fluency target is a relative, one-sided **sequence NLL penalty**, not a token KL or an exact semantic-equivalence loss.
3. The auxiliary sampler uses known span lengths/sentinel structure and samples only missing content. It scores reconstructed whole text, not raw span targets. This is not unconstrained full-text autoencoding.
4. The only treatment difference between the fluency arms is stopping versus allowing the latent-interface gradient; original tied embeddings remain tied.
5. The temporary decoder/teacher is discarded before fresh downstream ELF training. Transfer is established only by the downstream results.

This design does not provide a bitrate theorem, prove that corrupted text is off-manifold, or establish that sampler errors are Gaussian. These are not requirements for testing the proposed local-robustness intervention. Without a separate sigma-zero fluency-training arm, an improvement cannot be attributed specifically to a noise/prior interaction rather than the prior itself. Do not add that fourth arm automatically. One seed is exploratory; inference-seed error bars are not training-seed uncertainty.

## Source anchors

- User-provided conversation: noisy decoding should remain language; stopped latent gradients; no pressure past the original sentence's fluency. Architectural/task adaptations above are proposed experiment design, not claims made in that conversation.
- Existing implementation and continuation settings: https://github.com/yashizhang/ELF/tree/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5 ; especially `src/t5_adaptation/objectives.py`, `src/configs/t5_adaptation/common.yml`, and `sources.json`.
- T5 training/interface: https://huggingface.co/docs/transformers/v4.44.2/en/model_doc/t5
- Frozen training scorer: https://huggingface.co/openai-community/gpt2-medium
- REINFORCE sequence training precedent (not the specific EMA baseline used here): https://arxiv.org/abs/1612.00563

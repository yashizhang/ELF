# ELF pivot: three coordinated goals

## Scope

The user requested (1) saved-model few-step evaluation, (2) a small direct training comparison, and (3) the added token loss through ELF's own decoder. Items 2 and 3 overlap scientifically. These files split that comparison into its control and treatment rather than inventing a third training method.

| File | Deliverable | Training |
|---|---|---|
| `GOAL_ELF_1_FEW_STEP.md` | Saved original / new five-loss L2 / L5 generation at 4/8/16 steps, with 32/64-step anchors and latency | None |
| `GOAL_ELF_2_CONTINUATION.md` | Original pretrained ELF continued under native losses; common control/setup | 2,000 updates, seed 42, 8 H100s |
| `GOAL_ELF_3_PREDICTED_TOKEN_CE.md` | Same continuation + 0.05 token CE after decoding the differentiable denoiser prediction | 2,000 updates, seed 42, 8 H100s |

All three goals are standalone: the shared provenance, resource policy and evaluation contract are repeated verbatim. Goals 2/3 additionally share the same post-training contract. The only training-arm difference is the added term and its computational cost.

## Key choices

- No more T5 adaptation. All new training retains the original frozen T5 encoder and original normalization.
- Initialize both pilots from the same released original ELF EMA weights. Reset optimizer/schedule and use a small, shared post-training LR; do not resume original pretraining state.
- Fixed proposed pilot: effective batch 512, length 1024, Muon/aux-Adam, peak LR 1e-4, 100-update warm-up, cosine to 1e-5, short-pilot EMA 0.99, final checkpoint only. These are explicit shared post-training settings, not historical pretraining defaults.
- Treatment reuses up to four current denoiser rows per GPU, then runs the full shared model in decoding mode at t=1. Both gradient routes remain. The original decoder loss is also retained.
- No AR teacher, reinsertion, sampled text, Gumbel estimator, new head, noisy-T5 reconstruction, reward loss, or multi-step training rollout.
- Primary evaluation is 8-step ODE; supporting 4/16 ODE and SDE plus historical 32/64 SDE anchors. Matched guidance searches compare GenPPL, per-sample unigram entropy, repeated four-grams and actual latency/calls.
- At most two concurrent eight-H100 allocations. No jobs have been submitted by creating these files.

## Execution order

1. Resolve inputs and freeze one common plan. Reuse existing local setup and audited artifacts.
2. Goal 1 inference and shared disposable training smoke tests can run subject to the two-allocation limit.
3. Goals 2 and 3 can train independently/in parallel after common preflight. Their settings do not depend on choosing a favorable result from Goal 1.
4. Freeze paired post-training guidance selections before confirmation. Aggregate existing base results rather than launching a second baseline.
5. Stop after all three reports and the combined Base / Continue / PredCE decision. No automatic extension.

The new five-loss report records that L2 is distinct from historical Method B and identifies the actual local production checkout; follow that provenance rather than substituting old results. The final language-decoding loss acts on real source tokens, while generation is evaluated unconditionally. These are different measurements and must not be conflated.

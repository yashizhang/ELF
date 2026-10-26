# Native infilling fluency study interim report

This study is incomplete. All three arms have completed 38,147 adaptation updates, passed final adaptation-checkpoint audits, exported their encoders, completed OWT calibration and matched readouts, and started fresh ELF training. Their handoff audits verify each encoder export, unchanged tokenizer, matched calibration prefix, and identical fresh ELF initialization. The compact tables include all nine retained adaptation milestones, 24 readout rows, and 48 infilling settings on the 1,023-position validation view. Full ELF training, the additional 568-position diagnostics, and generation confirmation remain required, and these interim results do not establish improved encoder transfer.

The [registered specification](SPEC.md) compares three independent continuations of original T5-small, each with seed 42, the same C4 stream, and the same optimizer schedule. All retain native span reconstruction and add noisy reconstruction with coefficient 1, using one parent per rank per update. The global native batch is 512 across eight H100s. Noise is added in raw coordinates as `h + s0 * 0.1 * epsilon`, using the fixed original-T5 C4 scalar calibration and valid encoder positions, including sentinels. Ordinary student dropout remains 0.1 during training.

| Arm | Auxiliary fluency term | Policy gradient through encoder states |
| --- | --- | --- |
| PA-R | None | Not applicable |
| PA-SG | Relative GPT-2 Medium NLL hinge | Stopped at the sampling interface |
| PA-E2E | Same hinge and coefficient | Enabled |

The auxiliary policy samples missing content at temperature 1, renormalized over ordinary tokenizer IDs. Native sentinel structure and span token counts are fixed; gold content is never supplied in sampled prefixes. Reinsertion preserves visible source tokens, source length, and document boundaries. The frozen scorer evaluates the reconstructed whole text using its own tokenizer, a fixed BOS convention, and overlapping windows covering every token once. This tests native corrupted-input infilling, rather than clean-input full-text autoencoding.

The cost is `max(NLL(completion) - NLL(source), 0)` in nats per teacher token. The one-sided hinge removes incentive for further fluency gains below the source NLL; increasingly bad completions can still incur increasingly large penalties. Every eighth optimizer update adds `8 * 0.05 * stopgrad(cost - previous_baseline) * sum(log_policy_probability)`. The baseline is a global cost EMA with decay 0.95, updated after the current loss. Selected log probabilities retain their original forward graphs, dropout realization, and differentiable decoder caches. This is a sequence-score penalty, not vocabulary KL or a semantic-equivalence guarantee. PA-SG keeps the shared embeddings tied, so they can receive policy gradients through the decoder even though encoder-only Transformer gradients from that branch are zero.

Validation has passed 46 CPU/integration tests. Preflight also included the real eight-H100 pilot, verifying constrained sampling, global loss weighting, gradient routes, frozen teacher weights, and checkpoint/RNG resume. The pilot used 0.662 allocated GPU-hours. The adaptation gradient records preserve the specified routes at all 38 sampled updates through update 38,000 in both fluency arms: encoder-only policy gradients are zero for PA-SG and nonzero for PA-E2E, with nonzero shared-embedding gradients in both. [Validation records](checks.json) link the underlying evidence.

At the final 10B budget, all checkpoint tensor, optimizer, counter, and tied-weight audits passed. The table uses the same 64 retained validation sources in evaluation mode at sigma 0.1, with **1,023 source positions**. The original retained validation packing differs from the 568-position training packing. A separately recorded [568-position diagnostic protocol](native-diagnostic-protocol.json) will evaluate the exact saved milestone weights, retaining both views.

| Arm | Native span CE | Noisy span CE | Medium hinge cost | Masked-token recovery | Large completion-minus-source NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| PA-R | 4.8034 | 4.8045 | 1.0739 | 12.00% | 1.1198 |
| PA-SG | 4.8624 | 4.8648 | 1.0584 | 12.26% | 1.1019 |
| PA-E2E | 4.8311 | 4.8333 | 1.0534 | 12.35% | 1.0994 |

The fluency arms have slightly lower mean NLL penalties and slightly higher masked-token recovery on this diagnostic view, while their native and noisy span CE remain higher than PA-R. These small differences on 64 sources do not establish a downstream generation benefit. All three arms still change the annotated name, number, and negation tokens in fixed source 0: “Jodi Cahill” becomes “Jogi Blackhill,” “19.” becomes “6,” and “did not” becomes “didn&.” The [fixed fidelity contexts](results/fixed_fidelity_spans.csv), [all infilling settings](results/infilling.csv), [intact-state diagnostics](results/intact.csv), and [weighted gradient components](results/gradient_components.csv) retain the individual evidence. The annotated spans are descriptive examples, not a population semantic metric.

The matched intact-text diagnostic trains a fresh linear token readout for 500 updates on each frozen encoder, using identical initialization, data order, and fixed original-T5 C4 normalization. Evaluation scores the same 16,384 ordinary token positions from 512 sources of length 568. The final adapted encoders give the following [readout results](results/readout.csv), with sigma 0.1 noise added in normalized coordinates only for the noisy evaluation.

| Encoder | Clean accuracy | Noisy accuracy | Clean token CE | Noisy token CE |
| --- | ---: | ---: | ---: | ---: |
| Original T5 | 79.53% | 79.60% | 2.0647 | 2.0663 |
| PA-R, 10B | 79.33% | 79.30% | 2.1003 | 2.1021 |
| PA-SG, 10B | 78.84% | 78.86% | 2.1262 | 2.1282 |
| PA-E2E, 10B | 79.24% | 79.25% | 2.1031 | 2.1050 |

Neither fluency arm improves these final readout metrics over PA-R, and all three adapted encoders score slightly below original T5 on accuracy and above it on CE. These scores measure practical token decodability under the fixed readout protocol; the small noise effects and arm differences do not establish generation quality.

The transfer endpoint remains the final fixed-budget encoder from each arm: 38,147 adaptation updates, followed by scalar calibration on the matched OWT prefix and a fresh, identically initialized ELF-B trained for five full epochs, or 95,090 updates. The encoder stays frozen; the temporary T5 decoder and training scorer are excluded from ELF. Generation must cover both 32-step/gamma-1.5 and 64-step/gamma-1.0 samplers, the registered SC-CFG screens, and three 1,000-sample confirmation seeds after all six arm/sampler selections freeze. The primary comparison will jointly assess GenPPL, entropy, repetition, duplicates, lengths, empty rates, and fixed text samples against PA-R. Historical C/D and the local A anchors remain separate; one A anchor per sampler is not a frontier.

GPT-2 Large is a separate evaluation checkpoint from the same model family as the training scorer. One training seed makes the study exploratory; inference-seed variability does not measure training-seed uncertainty. There is no sigma-zero fluency-training arm, so even a future transfer improvement would not isolate a noise/prior interaction. [Scheduler allocation records](results/compute.csv) and [nested stage times](results/stage_times.csv) are reported separately to avoid double-counting; [diagnostic counts](results/diagnostic_counts.csv) distinguish repeated views from adaptation source exposure. Final compute totals and scientific conclusions await the completed workflows.

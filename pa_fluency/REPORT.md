# Native infilling fluency study interim report

This study is incomplete. As of 2026-10-26 13:45 UTC, all three arms have completed 38,147 adaptation updates, passed final adaptation-checkpoint audits, exported their encoders, completed OWT calibration and matched readouts, and started fresh ELF training. The compact tables now include all nine retained adaptation milestones and 48 infilling settings on the 1,023-position validation view. The matched discussion below still covers 3B. Full ELF training, the additional 568-position diagnostics, and generation confirmation remain required, and these interim results do not establish improved encoder transfer.

The [registered specification](SPEC.md) compares three independent continuations of original T5-small, each with seed 42, the same C4 stream, and the same optimizer schedule. All retain native span reconstruction and add noisy reconstruction with coefficient 1, using one parent per rank per update. The global native batch is 512 across eight H100s. Noise is added in raw coordinates as `h + s0 * 0.1 * epsilon`, using the fixed original-T5 C4 scalar calibration and valid encoder positions, including sentinels. Ordinary student dropout remains 0.1 during training.

| Arm | Auxiliary fluency term | Policy gradient through encoder states |
| --- | --- | --- |
| PA-R | None | Not applicable |
| PA-SG | Relative GPT-2 Medium NLL hinge | Stopped at the sampling interface |
| PA-E2E | Same hinge and coefficient | Enabled |

The auxiliary policy samples missing content at temperature 1, renormalized over ordinary tokenizer IDs. Native sentinel structure and span token counts are fixed; gold content is never supplied in sampled prefixes. Reinsertion preserves visible source tokens, source length, and document boundaries. The frozen scorer evaluates the reconstructed whole text using its own tokenizer, a fixed BOS convention, and overlapping windows covering every token once. This tests native corrupted-input infilling, rather than clean-input full-text autoencoding.

The cost is `max(NLL(completion) - NLL(source), 0)` in nats per teacher token. The one-sided hinge removes incentive for further fluency gains below the source NLL; increasingly bad completions can still incur increasingly large penalties. Every eighth optimizer update adds `8 * 0.05 * stopgrad(cost - previous_baseline) * sum(log_policy_probability)`. The baseline is a global cost EMA with decay 0.95, updated after the current loss. Selected log probabilities retain their original forward graphs, dropout realization, and differentiable decoder caches. This is a sequence-score penalty, not vocabulary KL or a semantic-equivalence guarantee. PA-SG keeps the shared embeddings tied, so they can receive policy gradients through the decoder even though encoder-only Transformer gradients from that branch are zero.

Validation has passed 46 CPU/integration tests. Preflight also included the real eight-H100 pilot, verifying constrained sampling, global loss weighting, gradient routes, frozen teacher weights, and checkpoint/RNG resume. The pilot used 0.662 allocated GPU-hours. The subsequent live gradient audit preserved the specified routes through update 11,000 in both fluency arms. [Validation records](checks.json) link the underlying evidence.

At 3B, all checkpoint tensor, optimizer, counter, and tied-weight audits passed. The table uses the same 64 retained validation sources in evaluation mode at sigma 0.1, with **1,023 source positions**. The original retained validation packing differs from the 568-position training packing. A separately recorded [568-position diagnostic protocol](native-diagnostic-protocol.json) will evaluate the exact saved milestone weights, retaining both views.

| Arm | Native span CE | Noisy span CE | Medium hinge cost | Masked-token recovery | Large completion-minus-source NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| PA-R | 4.8476 | 4.8442 | 1.0860 | 11.67% | 1.1306 |
| PA-SG | 5.0441 | 5.0421 | 1.0888 | 11.89% | 1.1315 |
| PA-E2E | 5.0356 | 5.0357 | 1.0890 | 11.60% | 1.1319 |

These means are close and supply no clear fluency-arm advantage on this diagnostic view. All three arms change the annotated name, number, and negation tokens in fixed source 0 at this milestone and sigma. The [fixed fidelity contexts](results/fixed_fidelity_spans.csv), [all infilling settings](results/infilling.csv), [intact-state diagnostics](results/intact.csv), and [weighted gradient components](results/gradient_components.csv) retain the individual evidence. The annotated spans are descriptive examples, not a population semantic metric.

The transfer endpoint remains the final fixed-budget encoder from each arm: 38,147 adaptation updates, followed by scalar calibration on the matched OWT prefix and a fresh, identically initialized ELF-B trained for five full epochs, or 95,090 updates. The encoder stays frozen; the temporary T5 decoder and training scorer are excluded from ELF. Generation must cover both 32-step/gamma-1.5 and 64-step/gamma-1.0 samplers, the registered SC-CFG screens, and three 1,000-sample confirmation seeds after all six arm/sampler selections freeze. The primary comparison will jointly assess GenPPL, entropy, repetition, duplicates, lengths, empty rates, and fixed text samples against PA-R. Historical C/D and the local A anchors remain separate; one A anchor per sampler is not a frontier.

GPT-2 Large is a separate evaluation checkpoint from the same model family as the training scorer. One training seed makes the study exploratory; inference-seed variability does not measure training-seed uncertainty. There is no sigma-zero fluency-training arm, so even a future transfer improvement would not isolate a noise/prior interaction. [Scheduler allocation records](results/compute.csv) and [nested stage times](results/stage_times.csv) are reported separately to avoid double-counting; [diagnostic counts](results/diagnostic_counts.csv) distinguish repeated views from adaptation source exposure. Final compute totals and scientific conclusions await the completed workflows.

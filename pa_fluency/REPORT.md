# Native infilling fluency study: completed results

All three arms completed 38,147 adaptation updates, 95,090 fresh ELF updates, screening and confirmation. The result is a modest downstream GenPPL improvement over PA-R at some comparable operating points, with entropy/repetition tradeoffs at stronger guidance. The study does not establish better semantic fidelity, a consistent advantage from allowing the latent-interface gradient, or an improvement over original A at matched entropy and repetition. The final [artifact audit](results/artifact_audit.json) verified 70,000 new-study samples, all required checkpoints and retained references, with zero new-study scoring failures. The [completion audit](results/completion_audit.json) also covers qualitative review and interpretation.

Generation uses each final fixed-budget encoder, a fresh frozen-encoder ELF-B, ordinary CFG 1, and the retained GPT-2 Large evaluator. Screening used seed 10 and 250 samples per setting: 64 settings, including four registered refinements, totaled 16,000 samples. All six arm/sampler selections froze at **2026-10-28 22:43:41 UTC**, before confirmation. All 18 selected points were confirmed with seeds 20/21/22 and 1,000 samples per seed, totaling 54,000. Completed training was reused after the development-node interruption.

| Sampler | Arm | SC-CFG | GenPPL, mean ± SD | Entropy | Repeated 4-grams |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 steps | PA-R | 0.5 | 47.90 ± 0.42 | 5.374 | 1.39% |
| 32 steps | PA-R | 3 | 32.05 ± 0.26 | 5.254 | 3.57% |
| 32 steps | PA-R | 5 | 30.83 ± 0.28 | 5.232 | 3.96% |
| 32 steps | PA-SG | 0.5 | 42.68 ± 0.70 | 5.330 | 1.56% |
| 32 steps | PA-SG | 3 | 28.06 ± 0.56 | 5.209 | 4.74% |
| 32 steps | PA-SG | 4 | 27.22 ± 0.63 | 5.190 | 5.26% |
| 32 steps | PA-E2E | 0.5 | 45.06 ± 0.82 | 5.366 | 1.45% |
| 32 steps | PA-E2E | 3 | 28.41 ± 0.61 | 5.223 | 4.18% |
| 32 steps | PA-E2E | 4 | 27.38 ± 0.48 | 5.202 | 4.60% |
| 64 steps | PA-R | 0.5 | 46.69 ± 0.49 | 5.366 | 2.10% |
| 64 steps | PA-R | 3 | 25.21 ± 0.31 | 5.189 | 6.89% |
| 64 steps | PA-R | 4 | 24.72 ± 0.42 | 5.182 | 7.09% |
| 64 steps | PA-SG | 0.5 | 44.59 ± 0.62 | 5.352 | 2.07% |
| 64 steps | PA-SG | 3 | 23.05 ± 0.39 | 5.153 | 9.02% |
| 64 steps | PA-SG | 3.5 | 22.76 ± 0.37 | 5.143 | 9.36% |
| 64 steps | PA-E2E | 0.5 | 44.64 ± 0.59 | 5.360 | 2.17% |
| 64 steps | PA-E2E | 1.5 | 30.28 ± 0.46 | 5.247 | 4.82% |
| 64 steps | PA-E2E | 3 | 22.62 ± 0.40 | 5.148 | 8.21% |

SD measures variation across three inference seeds, not training-seed uncertainty. Entropy and repetition use post-cap GPT-2 tokens. The [generation figure](results/generation.png) shows every screened point and confirmed mean; shading marks the registered entropy band 5.10–5.20. [Per-seed results](results/per_seed.csv), [all aggregates](results/aggregate.csv) and [paired differences against PA-R](results/paired_differences.csv) retain every metric and seed. Confirmation settings had zero empty texts and exact duplicates. Their per-seed mean lengths were 1,014.7–1,018.1 retokenized T5 tokens and 927.6–968.7 GPT-2 tokens after the 1,024-token scoring cap; adjacent repetition ranged from 0.038% to 0.256%. Pre-cap lengths are also retained.

At SC-CFG 0.5, PA-E2E reduces GenPPL by **5.9% with 32 steps** and **4.4% with 64 steps** relative to PA-R. Paired PPL differences are −2.85 ± 0.52 and −2.05 ± 0.18 (mean ± inference-seed SD). Entropy changes by −0.0079/−0.0054 and repeated 4-grams by +0.058/+0.070 percentage points. These are modest gains at nearly comparable entropy and repetition, with a small repetition increase. PA-SG's 64-step low-guidance result is also favorable: PPL falls 4.5%, entropy falls 0.0143, and repetition changes by −0.027 percentage points. Its larger 32-step PPL reduction comes with a larger entropy decrease of 0.0441.

At 32 steps, PA-E2E SC=3 versus PA-R SC=5 gives PPL 28.41 versus 30.83, entropy 5.223 versus 5.232, and repetition 4.18% versus 3.96%. This measured cross-scale comparison suggests a modest shift in the tradeoff, with a repetition cost; it is not exact matching or a newly selected setting. At 64-step SC=3, both fluency arms have lower PPL than PA-R but lower entropy and more repetition. The [direct versus stopped-latent comparison](results/latent_route_differences.csv) is mixed: at SC=3, E2E has PPL 0.35 higher than SG with 32 steps, but 0.43 lower with 64 steps. Its repetition is lower by 0.56/0.81 percentage points, while entropy changes by +0.0143/−0.0048. This does not establish a consistent transfer benefit from the direct encoder route.

The physically reverified **local A anchors** remain separate retained measurements, using the same confirmation seeds and matched random streams. No seeds are pooled into PA aggregates. These are one point per sampler, not an A frontier:

| Sampler | Arm | SC-CFG | GenPPL, mean ± SD | Entropy | Repeated 4-grams |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 steps | A local | 3 | 23.67 ± 0.43 | 5.150 | 6.37% |
| 64 steps | A local | 3 | 19.20 ± 0.36 | 5.087 | 12.67% |

A has lower PPL, lower entropy and more repetition than the confirmed PA settings. Those differences prevent a claim that PA improves over A at matched entropy and repetition. [Local A differences](results/local_A_differences.csv) retain every PA-to-anchor comparison. Historical C/D results remain in separate [reference tables](results/reference_aggregate.csv) and a [reference figure](results/reference-generation.png). Their low PPL illustrates why it cannot be used alone: at 32-step SC=3, C/D have entropy 4.382/3.270 and repetition 23.13%/46.28%, far from the PA operating region. They are historical context for this intervention.

The fixed generated-text review covers seed 20, IDs 0/1/2 at every confirmed PA setting (54 texts) and both local A anchors (6 texts). Complete texts and hash-linked notes are retained in [qualitative_review.json](/home/toolkit/ELF/artifacts/pa_fluency/report/qualitative_review.json). All arms show repeated passages, malformed terms, inconsistent names/numbers and contradictory timelines. For example, PA-SG primary SC=4 compares identical $3.99 prices as cheaper; PA-E2E secondary SC=1.5 claims eight wins in four matches. A's fixed samples also contain contradictions and repetition. These descriptive, unblinded examples do not establish a population quality ranking, but they preclude treating lower PPL as semantic validation.

The final **native-length infilling diagnostic** uses 64 held-out 568-position sources, evaluation mode and sigma 0.1. NLL values are nats per scored token; Large NLL gap is completion minus source.

| Arm | Native CE | Noisy CE | Medium hinge | Masked-token recovery | Large NLL gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| PA-R | 2.2218 | 2.2228 | 0.5062 | 20.21% | 0.5450 |
| PA-SG | 2.2228 | 2.2234 | 0.5039 | 20.60% | 0.5389 |
| PA-E2E | 2.2223 | 2.2231 | 0.5033 | 20.66% | 0.5359 |

Small fluency-arm gains in sampled recovery and NLL cost coexist with slightly higher native/noisy CE than PA-R. All 64 examples still have higher per-token Medium NLL than their sources, so the desired no-worse-than-source fluency condition is not met on these held-out samples. Original T5's corresponding recovery was 18.46%; all adapted arms improve it, while substantial errors remain. Raw encoder-state std rises from 0.1583 initially to 0.1703/0.1674/0.1688 for R/SG/E2E, and realized noise-to-signal falls from 0.1095 to 0.1017/0.1035/0.1026. Some scale growth occurs; fixed nominal sigma alone does not demonstrate robustness. Both fluency arms have slightly less scale growth than PA-R.

Originally retained diagnostics use 1,023-position validation packing, unlike 568-position training. That view is preserved; the additional [568-position protocol](native-diagnostic-protocol.json) was registered on October 26 and evaluated the exact saved initialization/1B/3B/10B weights without training updates. Each packing view uses its own same 64 blocks across arms and milestones. On the longer view, final recovery is only 12.00%/12.26%/12.35%, with higher native CE (4.8034/4.8624/4.8311). The [96 infilling settings](results/infilling.csv) retain both lengths and all diagnostic sigmas 0/0.05/0.1/0.2; only 0.1 was used for training. [Intact-text diagnostics](results/intact.csv) cover both source lengths.

Source fidelity still fails on fixed examples. At final sigma 0.1, all arms change “Jodi Cahill” to “Jogi Blackhill” and “did not” to “didn&.” Native-length source 0 changes “19.” to “6,” in R/E2E and “21” in SG; the longer view produces “6,” in all three. Native source 2 changes a son to a wife and the marriage day from 4 to 15. The [annotated spans](results/fixed_fidelity_spans.csv), [full fixed infilling records](/home/toolkit/ELF/artifacts/pa_fluency/report/qualitative_infilling.json) and [manual review of every replacement span for final IDs 0/1/2](/home/toolkit/ELF/artifacts/pa_fluency/report/qualitative_infilling_review.json) preserve these failures. These are descriptive checks, not a semantic-equivalence metric.

Matched intact-text readouts train the same fresh linear head for 500 updates on each frozen encoder, with identical initialization/data order and fixed original C4 normalization. Evaluation covers 16,384 ordinary positions from 512 sources of length 568. Clean/noisy accuracies are **79.53/79.60% for original T5**, **79.33/79.30% for PA-R**, **78.84/78.86% for PA-SG**, and **79.24/79.25% for PA-E2E**. Corresponding CE is 2.0647/2.0663, 2.1003/2.1021, 2.1262/2.1282 and 2.1031/2.1050. Neither fluency arm improves these final readout metrics over PA-R. All milestone [readout results](results/readout.csv) remain available.

The [registered method](SPEC.md) retains native T5 span training and adds alpha=1 noisy-span CE on one uniformly selected parent per rank, reusing corruption and encoder states. Raw states receive `h + s0 * 0.1 * epsilon`, with fixed original C4 calibration, FP32 noise/reductions and ordinary 0.1 student dropout. Each arm independently starts from original T5-small, seed 42, with the same C4 stream, AdamW schedule and 512-example global batch. The 38,147 updates give 10,000,007,168 nominal positions per arm.

SG/E2E add a frozen, pinned GPT-2 Medium sequence-NLL hinge `max(NLL(completion) - NLL(source), 0)`. It removes reward below the source score; it does not cap penalties for increasingly bad text. This is a scalar sequence penalty, without token KL or semantic reward. Known sentinel structure and span lengths are fixed; missing content is sampled at temperature 1 from ordinary IDs without gold sampled prefixes. Reinsertion preserves visible tokens, document boundaries and source length. The scorer retokenizes the reconstructed whole text with fixed BOS and overlapping windows scoring every target once. This is native corrupted-input infilling, not clean-input full-text autoencoding; ELF generation remains unconstrained.

Every eighth update adds `8 * 0.05 * stopgrad(cost - previous_baseline) * sum(log_policy_probability)`. The global cost EMA starts at zero, decays by 0.95 and updates after loss construction. Selected probabilities retain their forward graph, dropout realization and differentiable caches. SG detaches only the policy's latent interface; E2E retains it. Shared embeddings remain tied and can receive decoder-side policy gradients in SG. R omits the training policy/scorer. All arms retain native/noisy encoder and decoder gradients and exclude SIGReg.

Only the final encoder and unchanged tokenizer feed ELF. The temporary decoder/scorer is discarded; usual scalar normalization is recalibrated on the same 4,096-example OWT prefix. A fresh ELF-B then trains for five full OWT epochs (95,090 updates), seed 42. Physical export/load, frozen-encoder identity, identical fresh initialization, final EMA, optimizer shards and exposure were audited. No AR teacher or adaptation loss enters ELF training or inference.

Validation includes the retained 46-test suite, subsequent four-test reporting checks and a real eight-H100 pilot with unequal-rank loss weighting, actual checkpoint/RNG continuation, frozen teacher weights and finite losses. All 38 sampled production gradient updates preserve zero encoder-only policy gradients in SG and nonzero gradients in E2E, with shared-embedding gradients in both. [Validation records](checks.json) and [weighted gradient components](results/gradient_components.csv) link the evidence.

Each arm exposes 19,531,264 source examples (11,093,757,952 raw source tokens), with 19,531,264 native encoder/decoder sequence passes and 305,176 auxiliary noisy decoder sequences; auxiliary encoder passes are zero. SG/E2E each sample 38,144 policy sequences, 3,238,718 content tokens and 4,356,613 decoder steps, with 76,288 training teacher evaluations. Extra held-out and component-gradient evaluations are separately recorded in [diagnostic counts](results/diagnostic_counts.csv); repeated views are not additional training exposure. [Adaptation counters](results/adaptation.csv) include wall times and teacher tokens.

All seven study allocations succeeded under **snow.research.er**, each using eight H100s, 64 CPUs and 512 GB RAM. Production used 198.58/213.71/218.30 GPU-hours for R/SG/E2E; native diagnostics plus confirmation used another 1.36/1.32/1.34. Including the 0.66 GPU-hour pilot, the actual total is **635.26 GPU-hours**. An initial invalid-name submission was rejected before allocation and used zero GPU-hours; its receipt is retained. [Scheduler allocations](results/compute.csv) and [nested stage times](results/stage_times.csv) are reported separately and are not added together. [README](README.md) indexes immutable releases, configurations, raw samples, checkpoints and launch/resume instructions.

One training seed makes these findings exploratory. GPT-2 Large is a separate evaluation checkpoint in the training scorer's model family, not independent semantic validation. There is no sigma-zero fluency-training arm, so gains cannot isolate a noise/prior interaction. The results support investigating a small generation-metric benefit over matched noisy reconstruction, while semantic fidelity and transfer beyond this training seed remain unresolved.

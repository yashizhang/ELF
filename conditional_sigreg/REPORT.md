# Conditional corruption SIGReg: final results

**Completed, 2026-10-21.** All three 10B adaptation runs, raw encoder exports, OWT calibrations, matched readouts, five-epoch ELF-B runs, and bounded guidance evaluations finished. The [full audit](results/audit.json) passed. No G setting demonstrates a better generation operating point than the sampler-matched local A anchors: all confirmed G points have substantially lower entropy and more repeated 4-grams. Lower GenPPL frequently accompanies repetitive fragment streams.

- **Weaker β (G2):** slightly better native CE and fixed-head readout than G1, but no consistent generation improvement. At primary SC=3, entropy is lower and repeated 4-grams are higher than G1. The secondary search reaches a higher-entropy point than G1, but still falls far short of A and is not an equal-entropy comparison.
- **Narrower time interval (G3):** no observed numerical-stability advantage; all three training runs completed with finite states. G3 has worse held-out endpoint statistics than G1 and no consistent generation advantage. It changes both endpoints, so this does not isolate high-t behavior.
- **Observed tradeoff:** none reaches the predeclared entropy neighborhood [5.10, 5.20]. Matched-entropy improvement over A is unsupported. Some points have lower GenPPL, but their repetition, low entropy, and fixed examples prevent interpreting that alone as success.

Guidance used the retained primary 32-step SDE sampler with γ=1.5 and secondary 64-step sampler with γ=1.0, latent length 1024, CFG=1, and the pinned GPT-2 Large scorer. Each of the six model/sampler searches measured the ten registered scales with 250 texts at seed 10. All triggered the predeclared additional scales 0 and 0.25; none bracketed the target for an in-range refinement. These two scales are outside the trained interval, and SC=0 does not disable self-conditioning. The [protocol audit](../artifacts/conditional_sigreg/report/final-guidance-protocol.json) rederives every selection and checks that both sampler selections froze before that model's confirmation.

Confirmation used 1,000 texts for each of seeds 20/21/22 at every frozen scale, yielding 17 confirmed G operating points. The table retains all of them, including dominated points. GenPPL and entropy show **mean ± sample SD across the three inference seeds**; all metric means, sample SDs, SEs, and individual values are in [aggregate.csv](results/aggregate.csv) and [per_seed.csv](results/per_seed.csv). GenPPL is computed from aggregate-token NLL within each seed. Repeated 4-grams and entropy use the same capped GPT-2 token sequence; duplicate rate counts exact nonempty strings within each seed.

| Sampler | Model / SC | GenPPL | Entropy | Repeated 4-grams | Exact duplicates |
|---|---|---:|---:|---:|---:|
| Primary | Local A / 3 | 23.67 ± 0.43 | 5.150 ± 0.015 | 6.37% | 0.00% |
| Primary | G1 / 0* | 15.27 ± 2.10 | 2.490 ± 0.131 | 60.51% | 0.00% |
| Primary | G1 / 0.25* | 12.80 ± 1.53 | 2.241 ± 0.124 | 64.97% | 0.03% |
| Primary | G1 / 3 | 11.47 ± 1.77 | 1.946 ± 0.134 | 65.56% | 0.00% |
| Primary | G2 / 1 | 1.68 ± 0.03 | 0.995 ± 0.013 | 95.17% | 0.00% |
| Primary | G2 / 3 | 3.57 ± 0.12 | 1.614 ± 0.052 | 77.98% | 0.00% |
| Primary | G2 / 5 | 4.65 ± 0.07 | 1.854 ± 0.025 | 70.87% | 0.00% |
| Primary | G3 / 0.25* | 2.27 ± 0.07 | 1.521 ± 0.059 | 65.25% | 9.13% |
| Primary | G3 / 3 | 3.31 ± 0.35 | 1.474 ± 0.074 | 68.71% | 12.17% |
| Secondary | Local A / 3 | 19.20 ± 0.36 | 5.087 ± 0.009 | 12.67% | 0.00% |
| Secondary | G1 / 0.25* | 4.79 ± 0.40 | 1.209 ± 0.071 | 82.85% | 0.00% |
| Secondary | G1 / 3 | 12.72 ± 0.51 | 2.091 ± 0.034 | 62.47% | 0.00% |
| Secondary | G1 / 5 | 15.53 ± 0.89 | 2.419 ± 0.085 | 57.36% | 0.00% |
| Secondary | G2 / 0* | 24.45 ± 0.43 | 3.754 ± 0.091 | 26.32% | 0.00% |
| Secondary | G2 / 0.75 | 15.25 ± 1.68 | 2.906 ± 0.153 | 44.34% | 0.00% |
| Secondary | G2 / 3 | 6.18 ± 0.06 | 1.995 ± 0.020 | 68.66% | 0.00% |
| Secondary | G3 / 0* | 6.51 ± 1.58 | 1.655 ± 0.166 | 70.21% | 3.03% |
| Secondary | G3 / 2 | 26.91 ± 5.05 | 2.355 ± 0.175 | 46.19% | 2.57% |
| Secondary | G3 / 3 | 29.52 ± 3.30 | 2.269 ± 0.137 | 45.15% | 4.10% |

\*Outside the trained SC interval. These are descriptive inference-seed uncertainties from one training seed per model; they do not estimate training-seed variability. [Primary](results/primary.png) and [secondary](results/secondary.png) figures retain every screening and confirmation outcome; SVG/PDF versions are alongside them. [Paired differences](results/paired_differences.csv) use common inference seeds without turning unequal-entropy points into matched-entropy comparisons.

At SC=3, G2's primary entropy/4-gram repetition are 1.614/77.98%, versus G1's 1.946/65.56%. Its secondary values are 1.995/68.66%, versus 2.091/62.47%. G2's best confirmed secondary entropy is 3.754 at SC=0, compared with G1's 2.419 at SC=5, but its GenPPL is also higher (24.45 versus 15.53). G3's primary SC=3 gives 1.474 entropy and 12.17% exact duplicates. Its secondary SC=2 and SC=3 points, and G2's secondary SC=0 point, are worse than the local secondary A anchor in mean GenPPL, entropy, and repeated 4-grams. Other low-PPL points represent different tradeoffs, not evidence of a superior A-matched operating point.

The study generated **69,000 new texts**: 18,000 screening/extrapolation and 51,000 confirmation, plus **6,000 reused A texts** in the comparison. Every requested text is retained and scored; there were zero empty outputs, zero scoring failures, and no sample exclusions. Punctuation-only outputs still count as nonempty. Complete adjacent-repetition, duplicate, and length statistics are retained in the tables. G confirmation mean GPT-2 lengths range from 792.55–1,833.12 before the cap and 580.25–1,023.60 after it. The scoring cap is 1,024 tokens, so uncapped generated lengths and full texts must not be confused with the scored span. Low adjacent-token repetition can coexist with extreme repeated 4-grams, as G2 demonstrates.

Every confirmed setting's fixed seed-20 IDs 0/1/2 is retained in the [full-text viewer](../artifacts/conditional_sigreg/report/qualitative_samples.html) and [JSON](../artifacts/conditional_sigreg/report/qualitative_samples.json), with [per-example observations](results/qualitative_review.csv). All 51 G examples were reviewed; the six A examples were reused after source/text-hash checks. G1's examples are dominated by AL/ungen/despite fragments, with some broken mixed-language narrative. G2 repeatedly inserts or loops laying/capable, including pseudo-interviews that do not sustain meaning. G3 includes möchte/Ihnen loops, punctuation-only streams, and recognized/coming/produce fragments; some secondary examples have broken dialogue scaffolding. These are observations of the fixed examples, not a corpus-wide coherence score. A also shows contradictions, repetition, and topic switches; its better entropy/repetition numbers do not establish fully coherent generation.

Each setting completed 38,147 updates: 19,531,264 source-example visits, 10,000,007,168 nominal positions, and 11,093,757,952 packed source positions. The auxiliary branch added 305,176 parent groups and 10,070,808 encoder rows per setting. The [final adaptation audit](../artifacts/conditional_sigreg/report/milestone-038147.json) verifies checkpoint hashes, counters, finite parameters and optimizer state, schedules, full recorded auxiliary traces, and matched random streams.

The adaptation diagnostics explain part of this outcome without establishing a causal mechanism. The following are the retained held-out native span-CE and clean representation measurements. The original row is the common initialization. Norms and effective rank use the 569-position protocol; the full [representation table](../artifacts/conditional_sigreg/report/final-adaptation-representation-diagnostics.csv) also retains 1024-position measurements and every milestone.

| Encoder | β / auxiliary t interval | Native CE, 569 | Native CE, 1024 | Raw token norm, 569 | Effective rank, 569 |
|---|---|---:|---:|---:|---:|
| Original | — | 2.488904 | 14.313888 | 3.890023 | 274.507 |
| G1 | 0.05 / [0.01, 0.99] | 2.197222 | 4.795455 | 0.041896 | 259.415 |
| G2 | 0.01 / [0.01, 0.99] | 2.195085 | 4.757387 | 0.104078 | 238.181 |
| G3 | 0.05 / [0.05, 0.95] | 2.196172 | 4.770787 | 0.095815 | 244.290 |

All three improved native CE while substantially reducing clean latent scale. G2 has slightly lower CE than G1 at both lengths and retains a larger raw norm. Effective ranks remain substantial, so scale contraction alone does not establish complete representation collapse or loss of all language information.

The matched readout trained an identically initialized head for 500 updates using the fixed original C4 normalization. Each evaluation condition scored the same 16,384 ordinary tokens. The [handoff audit](../artifacts/conditional_sigreg/report/elf-handoff.json) verifies this protocol and its initialization against the [original readout](../artifacts/shared/original_probe.json).

| Encoder | Clean accuracy | Clean CE | Accuracy with σ=0.1 noise | CE with σ=0.1 noise |
|---|---:|---:|---:|---:|
| Original | 79.5288% | 2.064738 | 79.5959% | 2.066251 |
| G1 | 25.2258% | 8.613780 | 4.9133% | 8.687987 |
| G2 | 27.1484% | 8.054252 | 7.7454% | 8.122650 |
| G3 | 27.0325% | 8.137211 | 7.3303% | 8.209588 |

G2 performs better than G1 on this fixed readout, but all adapted encoders perform much worse than the original. The changed latent scale affects conditioning of the fixed-budget head and the relative magnitude of the added noise. These results therefore establish poor performance under this diagnostic; they do not by themselves isolate irreversible information loss. Downstream ELF uses each encoder's separately measured OWT normalization, as specified.

On the shared conditional diagnostic, each entry below averages 64 parents with 128 corrupted views and 512 projections. Genuine Gaussian groups use the same dimensions and sample count. The full nine-point grid, all milestones, moments, mask statistics, and weighted losses are retained in the [conditional table](../artifacts/conditional_sigreg/report/final-adaptation-conditional-diagnostics.csv) and [diagnostic figure](../artifacts/conditional_sigreg/report/final-adaptation-conditional-diagnostics.png).

| t | Gaussian SIGReg | G1 SIGReg | G2 SIGReg | G3 SIGReg |
|---|---:|---:|---:|---:|
| 0.01 | 1.056519 | 1.183514 | 1.341400 | 1.413295 |
| 0.05 | 1.044981 | 1.140230 | 1.191156 | 1.180000 |
| 0.95 | 1.053401 | 1.623698 | 3.517304 | 3.017593 |
| 0.99 | 1.042176 | 12.743424 | 44.402327 | 48.753320 |

G1 is closer to the Gaussian reference at these endpoints. At t=0.99, projected residual variance is 1.872883, 3.590077, and 2.941079 for G1/G2/G3, versus 0.999221 for the Gaussian groups. G3 completed adaptation with finite states, as did G1 and G2; these runs provide no observed numerical-stability advantage from narrowing the interval. G3 changes both endpoints, and its worse held-out t=0.99 statistic cannot be attributed solely to one endpoint. The finite-sample reference is nonzero, the diagnostic uses 128 rather than 32 views, and a low sliced statistic does not prove full conditional Gaussianity. Ordinary dropout remains part of the tested channel and its shared clean center.

The exports reload exactly. The downstream OWT scalar standard deviations are 0.0023209490, 0.0048850037, and 0.0047271520 for G1/G2/G3, measured on the same 4,096 training rows. All fresh ELF models have the same initial state hash. Each completed 95,090 updates over five epochs, with the retained 32 padding repeats per epoch. The frozen encoder stayed unchanged, and generation used the final epoch-5 EMA. The [final recovery audit](../artifacts/conditional_sigreg/report/final-elf-recovery.json) checks all 950 progress records per run, saved per-rank RNG records, seeded-stream equality, and stage timing. Model, EMA, and optimizer tensor checks and hashes are retained in [training.json](results/training.json). Measured complete-update ELF throughput after warmup was 1.1540, 1.1595, and 1.1623 updates/s over updates 9,601–10,000. The [throughput evidence](../artifacts/conditional_sigreg/report/elf-postwarmup-throughput.json) states the timing and memory scope; these contained timings are separate from final allocated GPU-hours.

The retained sampler-matched local A anchors and their provenance are in [local-a-reuse.json](local-a-reuse.json); published A is separate. A used 95,085 ELF updates and latent standard deviation 0.2, whereas these runs use the validated 95,090-update loader budget and their own OWT calibration. The A anchors do not define its full frontier. With Arm B omitted, A comparisons cannot isolate the regularizer from continued pretraining and other recipe differences. One training seed cannot establish training-seed robustness.

The authored and modified files serve these purposes:

| Files | Purpose |
|---|---|
| [grouped.py](../src/t5_adaptation/grouped.py), [G1](../src/configs/t5_adaptation/g1.yml)/[G2](../src/configs/t5_adaptation/g2.yml)/[G3](../src/configs/t5_adaptation/g3.yml) configs | Define the grouped conditional loss, explicit auxiliary random streams, and three full-T5 configurations. |
| [train.py](../src/t5_adaptation/train.py), [grouped_diagnostics.py](../src/t5_adaptation/grouped_diagnostics.py), [export.py](../src/t5_adaptation/export.py) | Integrate the objective, exposure counters, auxiliary traces, resume state, common held-out diagnostics, and raw encoder exports. |
| [prepare.py](prepare.py), [smoke.py](smoke.py), [smoke_pipeline.py](smoke_pipeline.py), [submit.py](submit.py), [pipeline.py](pipeline.py), [evaluation.py](evaluation.py) | Validate shared inputs; check the real training and resume path; run independent, idempotent eight-GPU `snow.research.er` workflows; freeze both sampler selections before confirmation. |
| Guidance [run.py](../guidance_sweep/run.py), [report.py](../guidance_sweep/report.py), [plot.py](../guidance_sweep/plot.py) | Support the new arms and manifest paths while retaining the original C/D defaults, selection rule, samplers, and scorers. |
| [report.py](report.py), [plot_diagnostics.py](plot_diagnostics.py), [test_conditional_sigreg.py](../tests/test_conditional_sigreg.py) | Audit budgets, identities, states, traces, and scores; produce tables, figures, and the artifact inventory; test loss math, dropout, DDP, resume, export, and final-checkpoint rejection cases. |
| [GOAL.md](../GOAL.md), [SPEC.md](SPEC.md), [archived goal](history/GOAL-guidance-sweep-cd.md), [study manifests and documentation](.) | Retain the design, previous goal, source/weight/job identities, predeclared guidance rule, A-anchor provenance, check results, and run commands. |

The base is `d2070e21e866ce6833ea02a8a891e5c3af8cc5a5`; the immutable production execution release is `bb421d8ac162ad85747c718c02246f6d0f3485e5`. Later commits add reporting and verification without changing the running workers. [study.json](study.json) records the three configurations, jobs, and identities; [README.md](README.md) gives the run and audit commands. The final [artifact hashes](results/artifacts.json) and [inventory](../artifacts/conditional_sigreg/report/artifact_inventory.json) locate the exports, final and recovery checkpoints, generated texts, scores, diagnostics, and shared evidence. The [requirement-by-requirement completion audit](results/completion_audit.json) records the final verification scope.

Allocated compute was **605.3422 H100 GPU-hours**: G1 202.3489, G2 201.6178, G3 200.0933, plus 1.2822 for all three smoke attempts (including both failures). All six allocations explicitly used `snow.research.er`, eight H100s, 64 CPUs, and 512 GB RAM. Each production job succeeded on its first attempt and released its allocation within 2.1 seconds of its last stage ending. [Allocation records](results/compute.csv) exclude queue time. [Contained stage timings](results/stage_times.csv) are not added to those allocation totals. Rank-0 peak PyTorch allocated memory during ELF was approximately 62.17 GB per run; this is not an all-rank or total-device-memory maximum.

Focused CPU acceptance tests and the exact eight-GPU smoke/resume checks are recorded in [checks.json](checks.json). The first smoke failed an unnecessarily strict bitwise parameter assertion on a 4.55e-13 difference; the second exposed a smoke-trace allocation bug. Both attempts and their compute remain recorded. The corrected smoke passed with exact data/RNG/loss/gradient replay and documented FP32 update tolerances. No production hyperparameters, dropout behavior, training seeds, or checkpoint choices were changed in response to diagnostics or generation outcomes.

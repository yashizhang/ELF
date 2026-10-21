# Conditional corruption SIGReg: interim findings

**Status, 2026-10-21:** all three adaptation budgets, raw encoder exports, OWT calibrations, and matched token readouts are complete and audited. The three fresh ELF-B runs have completed four epochs and are training their final epoch. Guidance screening, confirmation, generation comparisons, final allocation accounting, and the completion audit remain pending.

Each setting completed 38,147 updates: 19,531,264 source-example visits, 10,000,007,168 nominal positions, and 11,093,757,952 packed source positions. The auxiliary branch added 305,176 parent groups and 10,070,808 encoder rows per setting. The [final adaptation audit](../artifacts/conditional_sigreg/report/milestone-038147.json) verifies checkpoint hashes, counters, finite parameters and optimizer state, schedules, full recorded auxiliary traces, and matched random streams.

The following are the retained held-out native span-CE and clean representation measurements. The original row is the common initialization. Norms and effective rank use the 569-position protocol; the full [representation table](../artifacts/conditional_sigreg/report/final-adaptation-representation-diagnostics.csv) also retains 1024-position measurements and every milestone.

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

The exports reload exactly. The downstream OWT scalar standard deviations are 0.0023209490, 0.0048850037, and 0.0047271520 for G1/G2/G3, measured on the same 4,096 training rows. All fresh ELF models have the same initial state hash. Their final target is 95,090 updates over five epochs, with the retained 32 padding repeats per epoch. Measured complete-update ELF throughput after warmup was 1.1540, 1.1595, and 1.1623 updates/s over updates 9,601–10,000. The [throughput evidence](../artifacts/conditional_sigreg/report/elf-postwarmup-throughput.json) states the timing and memory scope; these contained timings are separate from final allocated GPU-hours.

Generation conclusions await the full bounded guidance evaluation. The retained sampler-matched local A anchors and their provenance are in [local-a-reuse.json](local-a-reuse.json); published A is separate. A used 95,085 ELF updates and latent standard deviation 0.2, whereas these runs use the validated 95,090-update loader budget and their own OWT calibration. The A anchors do not define its full frontier. With Arm B omitted, A comparisons cannot isolate the regularizer from continued pretraining and other recipe differences. One training seed cannot establish training-seed robustness.

The authored and modified files serve these purposes:

| Files | Purpose |
|---|---|
| [grouped.py](../src/t5_adaptation/grouped.py), [G1](../src/configs/t5_adaptation/g1.yml)/[G2](../src/configs/t5_adaptation/g2.yml)/[G3](../src/configs/t5_adaptation/g3.yml) configs | Define the grouped conditional loss, explicit auxiliary random streams, and three full-T5 configurations. |
| [train.py](../src/t5_adaptation/train.py), [grouped_diagnostics.py](../src/t5_adaptation/grouped_diagnostics.py), [export.py](../src/t5_adaptation/export.py) | Integrate the objective, exposure counters, auxiliary traces, resume state, common held-out diagnostics, and raw encoder exports. |
| [prepare.py](prepare.py), [smoke.py](smoke.py), [smoke_pipeline.py](smoke_pipeline.py), [submit.py](submit.py), [pipeline.py](pipeline.py), [evaluation.py](evaluation.py) | Validate shared inputs; check the real training and resume path; run independent, idempotent eight-GPU `snow.research.er` workflows; freeze both sampler selections before confirmation. |
| Guidance [run.py](../guidance_sweep/run.py), [report.py](../guidance_sweep/report.py), [plot.py](../guidance_sweep/plot.py) | Support the new arms and manifest paths while retaining the original C/D defaults, selection rule, samplers, and scorers. |
| [report.py](report.py), [plot_diagnostics.py](plot_diagnostics.py), [test_conditional_sigreg.py](../tests/test_conditional_sigreg.py) | Audit budgets, identities, states, traces, and scores; produce tables, figures, and the artifact inventory; test loss math, dropout, DDP, resume, export, and final-checkpoint rejection cases. |
| [GOAL.md](../GOAL.md), [SPEC.md](SPEC.md), [archived goal](history/GOAL-guidance-sweep-cd.md), [study manifests and documentation](.) | Retain the design, previous goal, source/weight/job identities, predeclared guidance rule, A-anchor provenance, check results, and run commands. |

The base is `d2070e21e866ce6833ea02a8a891e5c3af8cc5a5`; the immutable production execution release is `bb421d8ac162ad85747c718c02246f6d0f3485e5`. Later commits add reporting and verification without changing the running workers. [study.json](study.json) records the three configurations, jobs, and identities; [README.md](README.md) gives the run and audit commands. Final reporting will add every screened and confirmed outcome, seed-level uncertainty, fixed qualitative examples, allocation totals, and the complete artifact inventory before this report is marked complete.

# Equal-length T5-11B A/B/C study — interim results

**Status on 2026-11-07: adaptation is complete; all three fresh ELF-B jobs are queued after scheduler preemptions. Downstream screening, confirmation, final artifact audits, and the estimator recommendation are pending. This is not the final study result.**

The scheduler first preempted C at 09:20:27 UTC on November 7. C briefly received resources at 12:34:01, then was preempted again at 12:35:12 during startup, without new training metrics or an observed checkpoint restore. The scheduler also preempted A at 12:35:42 and B at 12:35:56. All three original restartable jobs automatically requeued; no duplicate or replacement job was submitted. Previous calendar ETAs are no longer current, and actual restoration remains to be observed.

| Arm | Verified recovery update | Last logged update | Retained evidence |
|---|---:|---:|---|
| T5-11B-A | 20,000 | 20,400 | [Recovery audit](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-A-elf-recovery-checkpoint-020000-audit.json), [preemption record](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-A-preemption-20261107T123542Z.json) |
| T5-11B-B | 17,000 | 17,400 | [Recovery audit](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-B-elf-recovery-checkpoint-017000-audit.json), [preemption record](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-B-preemption-20261107T123556Z.json) |
| T5-11B-C | 33,000 | 33,300 | [Recovery audit](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-C-elf-recovery-checkpoint-033000-audit.json), [first preemption](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-C-preemption-20261107T092027Z.json), [second preemption](../artifacts/fluency_equal_length_11b_20261106/report/T5-11B-C-preemption-20261107T123512Z.json) |

Each recovery audit checked model/EMA state, all eight optimizer shards, scheduler state, and rank RNG records. The checkpoints, metric prefixes, and pre-restart metadata were retained. C's second attempt added 0.159 allocation GPU-hours; its 0.087 nested ELF-stage GPU-hours are part of that allocation, not an additional cost. Some interrupted stage records have no recorded end and retain their original `running` label; the scheduler's interrupted/queued states are authoritative. Recovery checkpoints preserve training state but do not by themselves prove successful restoration or final completion.

The three arms completed the owner-prescribed 10B adaptation budget with the approved original pretrained T5-small autoregressive decoder and existing tied output projection. Native and auxiliary branches used the same student decoder. Auxiliary outputs used their own prefixes and exactly the source's positive scored T5 content length. The frozen original-weight FP32 11B teacher, full-vocabulary normalization including EOS, fixed normalized-latent noise, and 0.05 source-anchored hinge were retained. The method, pinned identities, estimator distinctions, and launch commands are in [PROTOCOL.md](PROTOCOL.md), [student_decoder_contract.json](student_decoder_contract.json), and [teacher_contract.json](teacher_contract.json).

The historical qualification FAIL remains unchanged. A separately versioned [equal-length qualification](qualification.json) passed after reusing hash-matched evidence and completing the focused checks and shared eight-H100 smoke. This does not establish that the teacher is calibrated or resistant to reward failure modes.

Each arm completed 38,147 optimizer updates: 10,000,007,168 nominal positions, 19,531,264 processed source examples, 11,093,757,952 source positions, and 2,230,695,230 native target tokens. All nine prescribed milestone checkpoint audits passed, including optimizer counters, saved rank RNGs, FP32 state, and tied weights. Each completed arm also verified that the teacher remained unchanged. Every logged adaptation update was finite, with zero invalid outputs. All three arms used the same parent schedule: 38,144 auxiliary parents across 4,768 auxiliary updates. Actual training content lengths ranged from 561 to 568; source-length replay matched the recorded policy-decision totals. Exact pair equality was enforced at the scoring boundary, and all retained smoke and held-out candidate IDs passed independent length and allowed-token checks. Full training candidate token sequences were not retained for every parent, so replayed source counts are not an independent audit of every generated training token.

| Arm | Candidate sequences | Content decisions | Actual teacher calls | Actual teacher scored tokens | Adaptation stage GPU-hours |
|---|---:|---:|---:|---:|---:|
| T5-11B-A | 38,144 | 21,622,624 | 76,688 | 43,471,948 | 186.919 |
| T5-11B-B | 38,144 | 21,622,624 | 76,688 | 43,471,948 | 193.115 |
| T5-11B-C | 76,288 | 43,245,248 | 115,200 | 65,303,138 | 136.063 |

Teacher counts include completed component and held-out diagnostics and reflect anchor-cache hits; they are not inferred solely from the number of training candidates. C's antithetic views add computation, not extra source-data exposure. Stage GPU-hours include adaptation startup and stage completion on eight GPUs. They are nested within allocation GPU-hours and must not be added to allocation totals again. Full-study allocation cost, including smoke attempts, downstream training, evaluation, and any retries, remains pending. See [source lengths](results/source_lengths.csv), [scorer counts](results/scorer_counts.csv), [stage times](results/stage_times.csv), and the explicitly provisional [allocation table](results/compute.csv).

The following final adaptation diagnostics use the same 16 fixed held-out sources, fixed diagnostic random streams, and normal student evaluation mode. A/B contribute one categorical candidate per parent; C averages its two greedy antithetic candidates per parent. Source mean teacher NLL is 10.611093 in every arm. Native CE is the global valid-target-token mean over the common 1,828 held-out targets, not a per-source CE average.

| Arm | Final held-out native CE | Mean candidate teacher NLL | Mean hinge cost | Hinge-active fraction |
|---|---:|---:|---:|---:|
| T5-11B-A | 2.106027 | 6.839214 | 0 | 0 |
| T5-11B-B | 2.100905 | 6.003092 | 0 | 0 |
| T5-11B-C | 2.101149 | 5.256195 | 0 | 0 |

Zero hinge cost did not establish fluency. Complete, unfiltered fixed-ID examples 0, 1, and 2 were reviewed for every arm, including both C branches. A's final examples contain fragmented prose and long question-mark tails; B and C contain fragmented or inconsistent prose and long period tails. Equal scored lengths remove the earlier shortening comparison but leave punctuation repetition and other low-NLL failure modes possible. C's held-out hinge was already zero at initialization. These observations alone do not identify the separate causal contributions of native training and the auxiliary objective, and they are not the primary downstream quality evaluation. The complete fixed examples are retained in [fixed_auxiliary_texts.html](../artifacts/fluency_equal_length_11b_20261106/report/fixed_auxiliary_texts.html); all milestone values are in [heldout_fluency.csv](results/heldout_fluency.csv).

| Arm | Auxiliary updates with positive rank-mean cost | Updates with global gradient clipping | Largest pre-clipping global gradient norm |
|---|---:|---:|---:|
| T5-11B-A | 532 / 4,768 | 592 / 38,147 | 727.157 |
| T5-11B-B | 45 / 4,768 | 102 / 38,147 | 6.171 |
| T5-11B-C | 138 / 4,768 | 215 / 38,147 | 13,604.510 |

Large gradients remained finite and received the prescribed global clipping at 1.0; estimator scaling was not changed. These are descriptive statistics along single evolving training trajectories, not fixed-model conditional estimator variance or uncertainty across training seeds. Component norms and saved trajectory variance observations remain available in [gradient_components.csv](results/gradient_components.csv) and the [artifact report directory](../artifacts/fluency_equal_length_11b_20261106/report/). Negative surrogate values are not negative hinge costs. C estimates a different, Gaussian-smoothed greedy-output encoder route; B uses a biased straight-through surrogate. The training-score and gradient tables therefore do not select a winner.

Only each final adapted encoder and unchanged tokenizer were exported to downstream training. All three encoder reload/hash checks and per-encoder OWT scalar calibrations passed using exactly training-prefix IDs 0 through 4,095. Fresh ELF-B initialization matched across arms (`7ef18e4d2f653a4ac286726855b0ead1e86002e01ac18747169b04b2cd068357`), with 104,579,940 ELF parameters, seed 42, batch 512, and length 1,024. The unchanged five-epoch sampler requires 95,090 updates. Each first 500-update checkpoint passed model/EMA, optimizer-shard, scheduler, and eight-rank RNG checks and was retained. Final completion, frozen-encoder checks, and downstream quality remain unverified until those stages finish.

The final comparison must report the frozen GPT-2 Large evaluation on final EMA checkpoints, all screening points for both sampler budgets, jointly frozen guidance selections, and confirmation seeds 20/21/22. GenPPL, entropy, repetition, undefined counts, empty/duplicate outputs, lengths, fixed qualitative examples, paired random streams, and seed-level mean/sample SD/SE remain pending. Historical runs will be labeled references; this study has one training seed per arm. No estimator recommendation or `method_selection.json` decision is made from the adaptation results above.

Production uses immutable release `cac3fdca0708025f87bf97d08797dc7a3a609244` and three original jobs under `snow.research.er`, requesting eight H100s, 64 CPUs, and 512 GB RAM per allocation. Scheduler accounting includes every interrupted attempt and automatic retry. Raw artifacts, checkpoints, per-update records, contracts, audits, and job identities are retained under `/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106`. The full goal remains active through downstream evaluation and final reporting.

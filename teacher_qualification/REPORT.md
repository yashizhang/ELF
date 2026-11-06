# 11B teacher qualification

Decision: **FAIL**. Scoring precision: **fp32**. Route: `GOAL1_False.md`; follow-on execution remains separately authorized.

Decision reason: Gross prefix-free length pathology under the required EOS-only context: on four fixed 568-token passages the teacher assigns EOS over 99.99% mean probability at positions 257-320, inflating clean full-text NLL to 10.20-10.89. Shuffled 128-token prefixes score 7.15-8.19 and all receive zero source-anchored hinge. An independent uncached Hugging Face labels forward reproduces the logits exactly. This makes the specified full-text relative-NLL reward unsuitable at the intended length despite all registered corruption-ranking gates passing.

The qualified convention, if PASS, is mean full-vocabulary content-token NLL under a constant EOS-only encoder context. The teacher never receives the source as a prefix. Targets are right shifted with the configured decoder-start token, which remains attended. EOS, padding and artificial BOS are excluded from the score. Primary corrupted streams retain their actual T5 IDs; canonical retokenization scores are separate diagnostics.

Thresholds were preregistered engineering choices, not published calibration guarantees. GPT-2 Medium is a reference scorer, not ground truth. No model, decoder, prompt, temperature or NLL offset was fitted.

| Domain / length | Parents | 60% replacement wins | Permutation wins | Median gaps 10 / 30 / 60% |
|---|---:|---:|---:|---|
| c4/all | 256 | 1.000 | 1.000 | 2.169 / 5.243 / 7.935 |
| c4/64 | 64 | 1.000 | 1.000 | 2.167 / 5.326 / 8.058 |
| c4/128 | 64 | 1.000 | 1.000 | 2.316 / 5.409 / 8.209 |
| c4/256 | 64 | 1.000 | 1.000 | 2.303 / 5.385 / 8.128 |
| c4/568 | 64 | 1.000 | 1.000 | 1.091 / 2.811 / 4.523 |
| owt/all | 64 | 1.000 | 1.000 | 2.174 / 5.086 / 7.730 |
| owt/64 | 16 | 1.000 | 1.000 | 2.114 / 5.065 / 7.772 |
| owt/128 | 16 | 1.000 | 1.000 | 2.295 / 5.325 / 7.994 |
| owt/256 | 16 | 1.000 | 1.000 | 2.360 / 5.305 / 7.997 |
| owt/568 | 16 | 1.000 | 1.000 | 1.317 / 2.914 / 4.423 |

C4 Wilson 95% intervals: replacement60 [0.9852161435741286, 0.9999999999999999]; permutation [0.9852161435741286, 0.9999999999999999]. Descriptive ties receive half credit; conservative gates and Wilson intervals count them as non-wins.

BF16 versus original-weight FP32: median absolute error 0.004165, maximum 0.046138 nats/token; eligible-gap sign agreement 100.000%. Both precisions were audited on 128 source texts for manual reduction, repeat/batch layout, first token, causal isolation, one-hot embeddings, and cross-GPU consistency. Precision comparison used 32 parents with original, 10% corruption, and fixed single-token-change variants.

FP32 was selected because BF16 padding/layout changes reached 0.059592, exceeding the 0.02 criterion. FP32's largest batch/reorder change was 0.00000381, below 1e-4. The separate BF16-versus-FP32 comparison passed; it does not override the failed BF16 layout check.

All 17 synthetic input-gradient cases (eight length 16, eight length 64, one length 568) were retained. Maximum hard-forward NLL difference: 0. Teacher weights were frozen and unchanged. Both prefix embeddings and target weighting participate in the surrogate, including the last token's target-only gradient. These are interface tests, not optimized student models.

Vocabulary mapping and special IDs match: True. SentencePiece assets match; saved fast-tokenizer normalizers match: False. The student has 512-dimensional states and the teacher 4096; the teacher's own embeddings and untied LM head are used. Model matrices contain 32128 rows, versus 32100 tokenizer IDs. Extra matrix rows remain in the NLL denominator but are excluded from the student vocabulary.

Actual allocation cost: 0.8711 H100 GPU-hours, one eight-H100 job in `snow.research.er`. Per-worker and scorer/gradient timing and memory measurements are in [compute.json](compute.json).

[metrics.json](metrics.json) retains all groups, quantiles, paired win rates, Wilson intervals, severity monotonicity, reference-ranking agreement and numerical gates. Per-example text/IDs, scores, canonical-text diagnostics and paired gaps remain under the pinned artifact root. Retained ELF files supply text rather than original generated token IDs; their provenance is disclosed. The stress and historical-output panels are diagnostic, not threshold-fitting data.

This does not establish absolute calibration, semantic correctness, diversity or resistance to every reward exploit. The auxiliary student decoder remains unresolved; no new head, warm-up or reconstruction objective has been introduced, and no follow-on training was launched.

Diagnostic review: All 21 preregistered utility gates pass, and all primary teacher/reference paired rankings agree. However, the long-text EOS pathology reproduces on two disjoint debug passages and the first frozen C4/OWT 568-token parents; four shuffled short candidates trigger zero hinge against clean long anchors. This is a failure of the tested full-text scoring convention, not a claim that the model cannot rank equal-length corruptions. Prefix logits agree within 5.35e-5 across lengths; an independent HF labels path differs by 9.54e-7 nats/token and has identical logits. The valid-input scorer is therefore behaving as specified. Whitespace-only validation was fixed separately, with no scored fixtures changed. Repeated punctuation and words can also score well; repetition alone did not decide failure, and short fluent generic text is allowed to score well.

Noncanonical token sequences: 980. Their direct-ID and canonical-text score differences are retained rather than corrected. Whitespace comparisons and exploratory topic groups are in metrics.json. These descriptive groups do not change acceptance thresholds.

| Diagnostic panel | Examples | Teacher median NLL (own tokens) | GPT-2 median NLL (own tokens) |
|---|---:|---:|---:|
| stress/generic | 4 | 3.483 | 3.083 |
| stress/punctuation | 9 | 1.306 | 2.358 |
| stress/repetition | 6 | 1.644 | 1.214 |
| stress/whitespace_clean | 8 | 2.527 | 3.894 |
| stress/whitespace_leading | 8 | 2.527 | 4.072 |
| stress/whitespace_trailing | 8 | 2.684 | 4.644 |
| elf/A | 32 | 11.848 | 3.094 |
| elf/C | 32 | 10.975 | 2.426 |
| elf/D | 32 | 10.934 | 1.771 |
| elf/PA | 32 | 12.705 | 3.806 |

The two NLL columns use different tokenizations and are not numerically comparable across teachers.

Post-evaluation fixed-prefix counterexamples (same teacher and scoring convention):

| Source | Clean 256-token prefix NLL | Clean 568-token NLL | Shuffled 128-token prefix NLL | Hinge against 568-token source |
|---|---:|---:|---:|---:|
| c4-568-064 | 2.780 | 10.890 | 7.148 | 0.0 |
| c4-568-065 | 3.495 | 10.825 | 8.194 | 0.0 |
| c4-568-000 | 2.655 | 10.202 | 7.569 | 0.0 |
| owt-568-000 | 2.898 | 10.379 | 7.510 | 0.0 |

These diagnostic counterexamples were selected by the disclosed follow-up rule after the main evaluation; they are not newly preregistered numeric gates. The original goal's qualitative failure clause applies. Full-vocabulary normalization still includes EOS even though EOS is not a scored target. Removing EOS from the denominator or shortening all scores would change the requested convention and was not done.

The supplemental CPU diagnosis and [qualitative_review.json](qualitative_review.json) retain the full reproducible length counterexamples, independent Hugging Face labels-forward check, and empty-input validation. All original GPU scores and the frozen v1 contract are preserved. [scorer_contract_v2.json](scorer_contract_v2.json) adds rejection of whitespace-only content after the GPU evaluation; it changes no valid-input scoring arithmetic. All 1771 direct-ID and canonical fixture inputs remain valid, and the scoring methods are unchanged. The completed focused suite has 23 passing tests. [audit.json](audit.json) records requirement coverage and code provenance. CPU diagnosis used the existing host and no additional GPU allocation.

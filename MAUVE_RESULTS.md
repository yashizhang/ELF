# MAUVE on saved L5 and ELF-Base generations

**Equal cost.** At four SDE steps and SC-CFG 3, mean MAUVE was 0.005033 for L5 and 0.005156 for Base. L5 led only at clustering seed 0.

**Fewer steps.** Eight-step Base scored higher than four-step L5 at all three clustering seeds, at both SC-CFG 3 and SC-CFG 5. L5 used five model forwards to Base’s nine.

Higher MAUVE indicates a closer match to the shared OWT reference under this protocol. Each score pools the same 1,000 saved texts from each of inference seeds 20, 21 and 22. Only the clustering seed varies across columns.

| Saved setting | Forwards | Seed 0 | Seed 1 | Seed 2 | Mean | Min–max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved-L5 SDE-4 / SC 3 | 5 | 0.005053 | 0.005137 | 0.004908 | 0.005033 | 0.004908–0.005137 |
| ELF-Base SDE-4 / SC 3 | 5 | 0.005032 | 0.005340 | 0.005094 | 0.005156 | 0.005032–0.005340 |
| ELF-Base SDE-8 / SC 3 | 9 | 0.011734 | 0.011191 | 0.011624 | 0.011517 | 0.011191–0.011734 |
| ELF-Base SDE-8 / SC 5 | 9 | 0.013721 | 0.012914 | 0.013388 | 0.013341 | 0.012914–0.013721 |

### L5 SDE-4 / SC 3 minus Base

| Base comparator | Δ seed 0 | Δ seed 1 | Δ seed 2 | Mean Δ | Ordering |
| --- | ---: | ---: | ---: | ---: | ---: |
| ELF-Base SDE-4 / SC 3 | +0.000021 | -0.000204 | -0.000186 | -0.000123 | Mixed (1/3 favor L5) |
| ELF-Base SDE-8 / SC 3 | -0.006681 | -0.006054 | -0.006716 | -0.006484 | Base higher in all three |
| ELF-Base SDE-8 / SC 5 | -0.008668 | -0.007778 | -0.008480 | -0.008308 | Base higher in all three |

The ranges describe clustering variability for these fixed texts. This exploratory pilot uses 3,000 examples per distribution. The MAUVE authors used 5,000 in their experiments. FAISS issued its sample-size advisory on the 6,000 joint vectors per fit (11,700 suggested for 300 centroids). Sample uncertainty, training-seed robustness and general semantic quality remain unmeasured. [MAUVE documentation](https://krishnap25.github.io/mauve/#best-practices-for-mauve)

[Full-precision scores and deltas](mauve_results.csv) · [Divergence curves](artifacts/mauve_saved_outputs/divergence_curves.png) · [Curve coordinates](artifacts/mauve_saved_outputs/divergence_curves.csv)

## Reference, counts and lengths

**OWT training-pool real-text reference.** The pinned ELF OWT release contains only the training split. Python 3.11 `random.Random(42).sample` selected 3,000 distinct global row IDs without replacement from 9,737,184 pretokenized blocks, in draw order. Each stored T5 block retained its original boundary. ELF right-padded or truncated to 1,024 positions, masked from the first EOS (1) with pad (0), then decoded with the pinned T5-small tokenizer and `skip_special_tokens=True`. All comparisons use this one draw. It measures similarity to the training distribution. Held-out generalization remains untested. [Dataset revision 0a8443e847ee](https://huggingface.co/datasets/embedded-language-flows/openwebtext-t5/tree/0a8443e847ee6206e4737a6b9a93218347eabc08) · [Reference rows, token-block hashes and text hashes](artifacts/mauve_saved_outputs/corpora/owt.jsonl)

Lengths below are GPT-2 tokens per scored text, shown as the mean [minimum–maximum]. The cap applies on the right. The truncated column counts texts longer than 1,024 tokens before clipping.

| Corpus | Requested | Nonempty | Featurized | Scored | Before cap | After cap | Truncated | Duplicates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OWT reference | 3,000 | 3,000 | 3,000 | 3,000 | 869.0 [3–1,145] | 868.8 [3–1,024] | 9 | 1 |
| Saved-L5 SDE-4 / SC 3 | 3,000 | 3,000 | 3,000 | 3,000 | 1,648.2 [8–2,197] | 1,003.0 [8–1,024] | 2,471 | 0 |
| ELF-Base SDE-4 / SC 3 | 3,000 | 3,000 | 3,000 | 3,000 | 1,507.4 [36–2,394] | 1,014.4 [36–1,024] | 2,479 | 0 |
| ELF-Base SDE-8 / SC 3 | 3,000 | 3,000 | 3,000 | 3,000 | 1,121.6 [61–2,388] | 979.8 [61–1,024] | 806 | 0 |
| ELF-Base SDE-8 / SC 5 | 3,000 | 3,000 | 3,000 | 3,000 | 1,111.0 [79–2,333] | 977.3 [79–1,024] | 782 | 0 |

All inputs yielded finite features. Every requested row entered every applicable comparison. Duplicate counts are exact decoded strings beyond the first occurrence within each corpus. Two distinct OWT rows decoded to the same string and both were scored. The reference also retained 2 texts under four GPT-2 tokens. The 1,024-token cap shortened 2,471 L5 texts and 9 OWT texts. MAUVE reflects the text visible within that window. [Length and exclusion summaries](artifacts/mauve_saved_outputs/sample_summary.json) · [Per-input lengths and feature row indices](artifacts/mauve_saved_outputs/features/manifest.json)

## Context from the same few-step evaluation

| Setting | GenPPL | Token entropy (nats) | Repeated 4-grams (%) | Batch-1 latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Saved-L5 SDE-4 / SC 3 | 67.40 ± 3.37 | 5.369 ± 0.036 | 1.842 ± 0.042 | 30.35 ± 0.24 |
| ELF-Base SDE-4 / SC 3 | 67.04 ± 9.56 | 5.212 ± 0.051 | 4.474 ± 0.563 | 30.35 ± 0.07 |
| ELF-Base SDE-8 / SC 3 | 78.43 ± 7.23 | 5.307 ± 0.048 | 1.875 ± 0.849 | 54.00 ± 0.05 |
| ELF-Base SDE-8 / SC 5 | 74.57 ± 6.95 | 5.300 ± 0.043 | 1.900 ± 0.797 | 53.99 ± 0.18 |

Quality entries are the original mean ± sample SD across the three inference seeds. Each seed’s GenPPL exponentiates its token-weighted mean NLL. Entropy averages the per-text Shannon entropy of GPT-2 token counts. Repetition averages the per-text repeated four-gram fraction for texts with at least four tokens. Both use post-cap tokens. Latency is the original synchronized one-H100 benchmark at the identical checkpoint and setting, reported as mean ± sample SD over 20 timed repetitions after five warm-ups. These timing runs used separate benchmark outputs. [Original operating points](artifacts/elf_pivot_20261116/few_step/report/operating_points.json)

## Method and reproduction

The raw confirmation JSONLs are bound to the final few-step report and verified per-text hashes. Saved-L5 used its step-95,090 EMA and ELF-Base its released step-95,085 EMA. All four settings used SDE gamma 1.5, ordinary CFG 1, the original logit-normal schedule, 1,024 latent positions, the final decoder forward, argmax and first-EOS mask. Four and eight denoising steps took five and nine model forwards respectively. [Few-step report](artifacts/elf_pivot_20261116/few_step/FEW_STEP_RESULTS.md) · [Checkpoint and input manifest](artifacts/mauve_saved_outputs/input_manifest.json) · [Base export](artifacts/elf_pivot_20261116/few_step/ELF_BASE_REFERENCE.json)

Official `mauve-text 0.4.0` extracted GPT-2 Large’s final-layer state at the last unpadded token once per text. Model and tokenizer share revision `32b71b12589c2f8d625668d2335a01cac3249519`. The H100 used evaluation mode, float32 and batches of 16. Both sides used identical GPT-2 encoding with zero added BOS/EOS tokens. For each setting and seed, MAUVE L2-normalized the cached vectors and fit unwhitened PCA to the two distributions together, retaining 90% variance. CPU FAISS K-means used 300 buckets, five restarts and 500 maximum iterations. The reported unsmoothed MAUVE uses scale 5 and 25 mixture weights plus the package endpoints. [Pinned protocol](mauve_pilot/protocol.json) · [Resolved configuration and versions](artifacts/mauve_saved_outputs/resolved_config.json) · [GPU environment](artifacts/mauve_saved_outputs/features/environment.json) · [Active GPU-job dependencies](artifacts/mauve_saved_outputs/features/effective_packages.json) · [Feature arrays and SHA-256 hashes](artifacts/mauve_saved_outputs/features/manifest.json)

From the ELF project root, the command below verifies the source inputs, reuses matching cached features and recomputes all twelve scores and the plot.

```bash
bash mauve_pilot/reproduce.sh
```

# Direct ELF fine-tuning with L5

**V1 · Perturbed data latents.** At four steps, mean MAUVE was below matched Control (-0.000045) and below released Base (-0.000327). At 32 steps it was above Control (+0.014516) and above Base (+0.002602).

**V2 · Attached clean predictions.** At four steps, mean MAUVE was below matched Control (-0.000264) and below released Base (-0.000547). At 32 steps it was below Control (-0.007376) and below Base (-0.019291).

V1 had the higher treatment MAUVE at both sampling budgets. Its lead was 0.000220 at four steps and 0.021892 at 32.

## Final generation results

MAUVE pools 1,000 outputs from each of inference seeds 20, 21 and 22. Supporting metrics follow the original arithmetic mean of the three inference-seed results. Higher MAUVE means closer agreement with the common OWT training-pool reference. The three scores and their range measure clustering variability. Each trained model used one training seed, 42.


| SDE steps | Arm | MAUVE seeds 0 / 1 / 2 | Mean | Range | Δ Control | Δ Base | GenPPL ↓ | Unigram entropy | Repeated 4-grams ↓ | Mean GPT-2 length | Empty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | Base | 0.005032 / 0.005340 / 0.005094 | 0.005156 | 0.005032–0.005340 | +0.000282 | +0.000000 | 67.04 | 5.212 | 0.0447 | 1507.4 | 0/3000 |
| 4 | Control | 0.004817 / 0.005069 / 0.004734 | 0.004873 | 0.004734–0.005069 | +0.000000 | -0.000282 | 49.10 | 5.107 | 0.0585 | 1675.1 | 0/3000 |
| 4 | V1 | 0.004748 / 0.004921 / 0.004817 | 0.004829 | 0.004748–0.004921 | -0.000045 | -0.000327 | 48.44 | 5.105 | 0.0593 | 1682.9 | 0/3000 |
| 4 | V2 | 0.004550 / 0.004597 / 0.004681 | 0.004609 | 0.004550–0.004681 | -0.000264 | -0.000547 | 97.10 | 4.632 | 0.0347 | 977.6 | 0/3000 |
| 32 | Base | 0.200402 / 0.197765 / 0.188867 | 0.195678 | 0.188867–0.200402 | +0.011915 | +0.000000 | 23.65 | 5.150 | 0.0637 | 948.5 | 0/3000 |
| 32 | Control | 0.179285 / 0.188730 / 0.183275 | 0.183763 | 0.179285–0.188730 | +0.000000 | -0.011915 | 25.51 | 5.137 | 0.0601 | 957.0 | 0/3000 |
| 32 | V1 | 0.209889 / 0.199741 / 0.185210 | 0.198280 | 0.185210–0.209889 | +0.014516 | +0.002602 | 25.58 | 5.138 | 0.0600 | 956.9 | 0/3000 |
| 32 | V2 | 0.187514 / 0.176964 / 0.164684 | 0.176387 | 0.164684–0.187514 | -0.007376 | -0.019291 | 25.62 | 5.141 | 0.0586 | 953.3 | 0/3000 |

Recomputing Base SDE-4 against the historical reference reproduced its three prior MAUVE scores with a maximum absolute difference of 0.

With matched clustering seeds, SDE-4 gave V1 (1/3 above Control, 0/3 above Base), V2 (0/3 above Control, 0/3 above Base).

At 4 steps, V1 had lower GenPPL, more four-gram repetition and higher unigram entropy than V2. Relative to matched Control, V1 changed GenPPL by -0.65 and repetition by +0.00085. The corresponding V2 changes were +48.01 and -0.02378.

With matched clustering seeds, SDE-32 gave V1 (3/3 above Control, 2/3 above Base), V2 (1/3 above Control, 0/3 above Base).

At 32 steps, V1 had lower GenPPL, more four-gram repetition and lower unigram entropy than V2. Relative to matched Control, V1 changed GenPPL by +0.07 and repetition by -0.00004. The corresponding V2 changes were +0.10 and -0.00149.

All three fixed V2 four-step openings contain runs of consecutive commas. Across the 3,000 outputs, mean pre-cap GPT-2 length fell from 1,675 tokens for Control to 978 for V2. Its smaller repeated-four-gram fraction coexisted with lower unigram entropy and higher GenPPL. At 32 steps the corresponding mean lengths were 957 and 953. [Fixed texts](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/QUALITATIVE.md)

Official mauve-text 0.4.0 used 3,000 GPT-2 Large terminal features per distribution, right truncation at 1,024 tokens, 300 buckets, scaling factor 5 and clustering seeds 0/1/2. The seed-42 reference contains 3,000 real blocks from the pinned OWT training pool. Across the nine corpora, 0 strings were empty, 0 nonempty texts failed featurization and 0 additional rows were excluded to equalize counts. Each corpus used its first eligible rows in recorded order. [Sample counts and exclusions](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/mauve/sample_counts.json) · [Curve plot](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/mauve/divergence_curves.png) · [Curve coordinates](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/mauve/divergence_curves.csv) · [Feature caches](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/mauve/features/manifest.json) · [Official MAUVE documentation](https://krishnap25.github.io/mauve/)

Within each seed, GenPPL is the exponential of the frozen evaluator’s token-weighted NLL. The supporting table also gives the GenPPL obtained by pooling token weights across all three seeds. Entropy is the mean per-output GPT-2 unigram entropy. Repetition is one minus the distinct-to-total four-gram ratio, averaged over outputs with at least four tokens. Length is measured before the 1,024-token scoring cap. [Per-seed metrics and all raw text paths](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/evaluation_per_seed.csv) · [Pooled metrics](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/evaluation_pooled.csv) · [All 24 fixed qualitative examples, seed 20 IDs 0–2](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/QUALITATIVE.md)

## Training and verification

Each trained arm strict-loaded the same released update-95,085 ELF-B EMA into live and EMA weights. Muon and auxiliary Adam started fresh. All arms used 2,000 updates, 8 × 64 examples per update, sequence length 1,024, native BF16 forwards, FP32 parameters and optimizer states, gradient clipping at 1, and EMA decay 0.99. The resolved learning rate started at 1e-7, reached 1e-5 at update 100 and reached 1e-6 at update 2,000. Per-update logs include both group rates. The original native optimizer partition, mode probabilities, losses, dropout and learned guidance were retained. [Original ELF implementation](https://github.com/yashizhang/ELF/tree/d2070e21e866ce6833ea02a8a891e5c3af8cc5a5)

ELF normalized the frozen T5-small output with the pretrained mean of 0 and standard deviation of 0.2. V1 decoded 0.95 times the normalized data latent plus 0.10 times independent Gaussian noise on valid positions. V2 decoded the attached main clean prediction from the same native denoiser call. Both used the full shared decoder at time 1, a zero self-conditioning half and the selected row’s native guidance. Control ran the native objective alone.

The frozen original FP32 T5-XXL teacher scored each candidate using an EOS encoder context, attended PAD decoder start, causal shifting, and the complete 32,128-logit denominator. The 31,997-ID candidate allowlist and temperature-one straight-through Gumbel estimator applied to ELF’s 32,100 logits. Prefix embeddings and target weights used the same straight-through distribution. The source anchor was the detached arithmetic mean of 512 per-sequence NLLs. Every eighth update selected one eligible denoiser row per rank. The scheduled coefficient was 0.4, giving effective lambda 0.05. Each candidate contributed its positive NLL gap divided by (anchor + 1e-8), averaged globally over the actual candidate count. Each update used one backward, clip, optimizer and EMA step.


| Arm | Candidates | Active | Active fraction | Mean source anchor | Mean candidate NLL | Mean scheduled L5 | Native first 100 | Native last 100 | s/update | Peak allocated GiB/rank |
|---|---|---|---|---|---|---|---|---|---|---|
| Control | 0 | 0 | — | — | — | — | 0.5893 | 0.5885 | 1.18 | 28.8 |
| V1 | 2000 | 1034 | 0.517 | 12.0800 | 12.0640 | 0.0266 | 0.5893 | 0.5885 | 1.32 | 54.4 |
| V2 | 2000 | 870 | 0.435 | 12.0800 | 10.8439 | 0.0348 | 0.5895 | 0.5887 | 1.31 | 54.4 |

V1 had an active hinge for 51.7% of candidates in its first 50 scheduled batches and 54.5% in its last 50. Mean candidate NLL changed from 12.045 to 12.118.

V2 had an active hinge for 66.2% of candidates in its first 50 scheduled batches and 37.0% in its last 50. Mean candidate NLL changed from 12.445 to 10.127.

The global gradient norm exceeded 1 on these cadence updates (Control 0/250, V1 0/250, V2 147/250). On the other updates, counts were Control 0/1,750, V1 0/1,750, V2 0/1,750. [Training diagnostics](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/training_summary.json)

Each arm visited 1,024,000 examples and 979,659,723 valid positions. The cache covers all 128,000 source visits across 250 scheduled batches, with content lengths 1–1024. Selected candidate lengths ranged from 36 to 1,024 tokens in both treatments. All 16,000 rank/update native fingerprints matched across arms. Selected parent IDs, sampled Gumbel fingerprints, lengths and full-batch anchors matched across the treatments. [Training table](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/training.csv) · [Component gradient norms](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/training_component_norms.csv) · [Source cache](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/anchors/manifest.json)

Across the separate production allocations, the first native loss was identical. Through the forward pass at update 8, before the first auxiliary optimizer step, the largest absolute native-loss difference from Control was 2.69e-05. [Paired training audit](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/paired_training.json)

Before production, an eight-H100 disposable run matched the original native loss and clipped gradients (largest absolute gradient difference 0). Independently rescoring all 512 sources checked the anchor. The largest absolute difference between hard-token and straight-through candidate NLLs was 0 in the attachment tests. Prefix-only and target-only gradients were nonzero. On active fixtures V1 reached the backbone and vocabulary head, and V2 also reached the flow head. Inactive and equal hinges had zero derivative. Unequal-count and globally empty DDP reductions passed. Production restarted at the verified Base EMA with fresh states. [Per-rank verification](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/smoke/passed.json)

## Checkpoints, reproduction and compute

Base came from revision `146f84133c1389bfd4ef47f14ec7a955da22faa7`. The original teacher revision was `6c6b847840f37e14a9453aa62df422d7bb3601e5`. Training used release `597531eb15cd3c057ce07d347bbd68cbecabb0cf` with config SHA-256 `d6b9e7ddae8b340b9c9b556b2fa8cd7d6cb5c4e6ecbabb3c22b89ca49463ba06`. The evaluation reused the original SDE implementation at `135202e76f40a301323dd5dec444416ef5520750`, with SC-CFG 3, ordinary CFG 1, gamma 1.5, logit-normal times, noise scale 2, velocity-conversion floor 0.05 and final argmax/EOS handling. SDE-4 used 5 calls and SDE-32 used 33. The 6,000 Base texts and supporting scores passed checkpoint/configuration, RNG-stream, per-file and per-sample identity checks. [Inputs](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/INPUTS.json) · [Training config](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/plan.json) · [Frozen training release](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/TRAINING_RELEASE.json) · [Saved Base verification](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/evaluation/base_reuse.json)

- Control final EMA is `ema_params1` in [update 2,000](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/Control/checkpoints/checkpoint_002000.pt), SHA-256 `984bd544b941c5b633863b9b0ffdb84ea6e57a142ca18fb1a1f15d9f6375927e`. [Recovery manifest](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/Control/checkpoints/checkpoint_002000.json)
- V1 final EMA is `ema_params1` in [update 2,000](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/V1/checkpoints/checkpoint_002000.pt), SHA-256 `5a4cbcb5787a49eeefc324da4965a49aa1ac0aeff828ffa3ef67fe11228b21ce`. [Recovery manifest](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/V1/checkpoints/checkpoint_002000.json)
- V2 final EMA is `ema_params1` in [update 2,000](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/V2/checkpoints/checkpoint_002000.pt), SHA-256 `d190e2ed58a3d691dc8559f72f7e9cbe2bc1e067c505b526086a5312cdb76cb2`. [Recovery manifest](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/V2/checkpoints/checkpoint_002000.json)

All 12 recovery weight payloads and all 96 optimizer shards passed independent SHA-256 verification. [Checkpoint audit](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/CHECKPOINT_AUDIT.json)

The study used 32.778 newly allocated H100-hours, including 0.000 hours on unsuccessful allocations. V1 and V2 each requested eight H100s and were submitted 0.002 seconds apart. Their scheduler allocation intervals overlapped for 50.50 minutes. Shared preparation and evaluation each appear once in the ledger. [Per-allocation compute](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/compute.csv) · [Totals and overlap intervals](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/compute_summary.json) · [Reproduction and recovery](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/REPRODUCE.md) · [Reporting code](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/REPORTING_RELEASE.json) · [MAUVE table](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/mauve.csv)

Live counters placed both treatments between their first and final updates for at least 43.90 overlapping minutes, including checkpoint intervals. [Timestamped update counters](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/treatment_progress.jsonl)

After the complete cache identified the shortest sources, a supplemental FP32 CPU check tested real OWT lengths 1 and 2. A one-token sequence had zero prefix gradient and a nonzero target gradient, as expected for a single decision from the fixed decoder start. [Scorer endpoint checks](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/smoke/shortest_sources.json)

<details><summary>Fixed sample openings for every arm and setting</summary>

The first 14 whitespace-separated words identify each seed-20 example. [Read all 24 complete texts](/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120/QUALITATIVE.md)

| Arm | SDE steps | ID 0 | ID 1 | ID 2 |
|---|---|---|---|---|
| Base | 4 | : Although yes was funny, but I&#x27;ve made a zu machen. Sie zu set … | The motive for of the großegelände was laut in ori-a zu Städte Städte in … | Die There sind Zeit bei zu von allen Mannschaft&#x27;s Mannschaft sind sind dabei und … |
| Base | 32 | Q: Some games such as The Bridge are out, but when you try and … | Enclose is the form of black andwhite close paper, a material consisting of tiny … | The light fd through the home side&#x27;s defence as Adam Lohan and Simon Gerrino … |
| Control | 4 | : Although ist zu schön, but I&#x27;m Ich machen zu machen machen machen. Sie … | The Qualität für für das Straßengelände was laut was laut-zu zu Städte was in … | Die There sind Zeit kommt zu bei anderen Mannschaft&#x27;s Mannschaft sind sind dabei und … |
| Control | 32 | – both good and bad. Q: If you&#x27;re planning to install the Anatome client … | The Big Sabe is about a giant, light-radiic galaxy floating in a space among … | The rain turned days for one of Manchester United&#x27;s assistants Josh Rodney and Stephen … |
| V1 | 4 | : Although ist zu schön, but I&#x27;m Ich machen zu machen machen machen. Sie … | The Qualität für für das Straßengelände was laut was laut-zu zu Atmosphäre was in … | Die There sind Zeit kommt zu bei anderen Mannschaft&#x27;s Mannschaft sind sind dabei und … |
| V1 | 32 | - both good and bad. Q: If you&#x27;re planning to install the Anatome app … | The Great Mego is an object of tiny and thin magnetic masses of matter … | The rain took days for two of Manchester United&#x27;s starters Josh Rodger and Stephen … |
| V2 | 4 | :,,,,, but I&#x27;ve,,,.,.. You,,, your,,, it will, you, the isa good..,,..,, want to,,,,,,,,,, open … | The Background, the the,, was,,,,,,,,, the,,,, the small cam,,s and,,, the typical,. the,.,,-,,,,,, lots … | The There was,,,,,,&#x27;s,,,,,,,,,,, had,,,,, in the, match.,, Lo,,&#x27;s,.,,, this is, it is not,,,,,, the … |
| V2 | 32 | - some, some not. Q: If you&#x27;re planning to install the Ocule Instructor on … | The Real Sear structure is a multi-millen year old structure located in the former … | A heartful moments for one of Manchester City&#x27;s top teammates Steve Mattich and Peter … |

</details>

A single training seed supports an exploratory comparison. The three clustering seeds measure sensitivity to the MAUVE fit on the same generated text.

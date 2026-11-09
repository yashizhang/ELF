# Equal-length T5-11B A/B/C study

The owner-approved specification is the copied root `GOAL.md` (SHA256 `45be09111894fa371b6aa010521881f8e1466659f64f9fcd4bec761905d6a541`). This branch starts at qualification commit `a0cdbd4`. The historical qualification FAIL, its raw scores and contracts remain unchanged. Production requires a separate `qualification.json` PASS using the retained equal-length ranking/FP32/interface evidence and the new exact-L decoder smoke test.

All arms begin with the original pinned T5-small weights and retain native span-corruption CE. The auxiliary path encodes each intact 568-position C4 block with its existing appended encoder EOS, applies fixed C4 normalization, then `0.95h + 0.10epsilon`, and restores raw coordinates for the same pretrained autoregressive T5-small decoder. No extra head, baseline, noisy-reconstruction loss or SIGReg is used. See `student_decoder_contract.json` for the explicit owner approval, original state/config hashes and tied-weight contract.

Packed-document EOS separators and PAD are excluded from source scoring and from L, but remain in the intact encoder view and attention mask. UNK, if present in a source, remains its content-token representation. The candidate makes exactly L ordinary-token decisions from its own prefixes, excluding all tokenizer special IDs and padded model rows. Any serialized terminal EOS is deterministic and unscored. Empty/whitespace candidates and length mismatches are errors. Text and canonical re-tokenizations are diagnostic only; all costs use actual chosen IDs.

The frozen `google/t5-xxl-lm-adapt` teacher uses original-weight FP32, constant encoder `[EOS]`, attended decoder-start PAD, correct right shift, and the full 32,128-row denominator. Source anchors are detached and cached by exact IDs plus scorer-contract hash. The only cost is `max(0, candidate_NLL - source_NLL)` with coefficient 0.05. EOS preference beyond roughly 256 positions remains a limitation; equal lengths exclude the prior shortening counterexample without proving calibration or exploit resistance.

| Arm | Full-output policy | Auxiliary gradient |
|---|---|---|
| T5-11B-A | Temperature-1 categorical via Gumbel-max | Detached cost times the sum of actual masked-policy log probabilities; encoder and decoder |
| T5-11B-B | Same hard Gumbel categorical, tau=1 | Hard-forward ST through own student prefixes and teacher prefix embeddings/target weights |
| T5-11B-C | Greedy, antithetic normalized-latent noise | `4.75*(Cplus-Cminus)*epsilon` injected through clean normalized h; no explicit decoder route |

C shares decoder dropout masks between its two sides. Shared embeddings can change through C's encoder route. C's smoothed greedy objective differs from A/B's sampled-output objective. A/B share categorical draws in their forward-equivalence audit; B's gradient is a biased surrogate.

Each arm uses seed 42, effective batch 512, native 15% span corruption with mean span 3, and 38,147 updates (10,000,007,168 nominal positions). AdamW/cosine/warmup/clip settings are in `configs/common.yml`. Ordinary student dropout stays 0.1 during training. One parent per rank is selected every eighth update; the auxiliary surrogate has multiplier `8*0.05`. Counter-based named RNG streams are recorded in `study.json`; native per-rank RNG and update counters are checkpointed. Auxiliary dropout forks restore the native stream. No auxiliary warm-up is used. Milestones are 3,815, 11,445 and 38,147, with fixed held-out diagnostics and final-budget encoder selection.

The shared smoke uses eight H100s and all three actual estimators at the actual source-dependent L. It checks common A/B hard outputs/NLL, gradient routes, mild same-length degradations, frozen teacher state and exact next-update checkpoint replay for every arm. It measures normal/auxiliary updates separately and peak allocation. Failed attempts are retained. No production allocation starts before the revised qualification passes.

T5 adaptation training and the shared smoke require deterministic PyTorch kernels with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `NCCL_ALGO=Ring`, preserving original FP32 teacher and BF16 student conventions. NVIDIA's [deterministic training guidance](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/deterministic-training.md) prescribes Ring's fixed reduction order on Hopper; PyTorch's deterministic flag alone does not fix the collective algorithm. The retained AdamW implementation and prescribed hyperparameters are unchanged. Every optimizer update retains a compact metric summary. Checkpoint replay records individual forward/RNG/state comparisons and parameter differences before asserting exact equality. Downstream ELF retains its existing numerical backend, including TF32; its original production-kernel reference repetitions did not establish bitwise update repeatability. The November 9 sampler-seek validation separately obtained exact next-update equality with deterministic verification enabled only in the disposable diagnostic. That flag is not enabled in production ELF.

Every completed adaptation exports only its final encoder and unchanged tokenizer. The existing 4,096-example OWT normalization and fresh five-epoch ELF-B recipe run next (seed 42, batch 512, length 1024, 95,090 updates). Existing readouts/export verification are reused. Guidance screening and confirmation follow `guidance-plan.json`, including its preregistered optional extrapolations/refinements identically across arms. All six selections freeze before any confirmation. GPT-2 Large is evaluation-only; historical A/C/D/PA results remain labeled references. Report measured GenPPL/entropy/repetition, all seeds and negative outcomes, plus actual scheduler GPU-hours without adding nested stage times twice.

All allocations explicitly use `snow.research.er`, 8 H100s, 64 CPUs and 512 GB RAM. Large artifacts live in `/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106`; pinned models/data and installed environments are reused. No historical or AFM jobs are modified.

Run from this worktree with `PYTHONPATH=src:.`:

```bash
/home/toolkit/ELF/.venv/bin/python -m equal_length.prepare --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106
OMP_NUM_THREADS=2 /home/toolkit/ELF/.venv/bin/python -m pytest tests/test_equal_length.py -q
# Commit code, then verify the dry-run before submission.
/home/toolkit/ELF/.venv/bin/python -m equal_length.submit --phase smoke --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106 --shared /home/toolkit/ELF/artifacts/shared --dry-run
/home/toolkit/ELF/.venv/bin/python -m equal_length.submit --phase smoke --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106 --shared /home/toolkit/ELF/artifacts/shared
# After successful smoke, record the new qualification and commit its evidence.
/home/toolkit/ELF/.venv/bin/python -m equal_length.qualify --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106
/home/toolkit/ELF/.venv/bin/python -m equal_length.submit --phase production --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106 --shared /home/toolkit/ELF/artifacts/shared
/home/toolkit/ELF/.venv/bin/python -m equal_length.submit --status --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106
# After all production/screening jobs succeed; selections freeze automatically.
/home/toolkit/ELF/.venv/bin/python -m equal_length.submit --phase confirmation --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106 --shared /home/toolkit/ELF/artifacts/shared
# Audit saved evidence (omit --complete for a strictly partial progress table).
/home/toolkit/ELF/.venv/bin/python -m equal_length.report --complete --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106
/home/toolkit/ELF/artifacts/guidance_sweep_20261015/report-env/bin/python -m equal_length.plot
```

A verified terminal failed allocation can use the same submission command with `--resume`; live jobs are never duplicated, and recovery defaults to its previous immutable code release and identity-checked checkpoint. The owner-authorized November 9 B-only infrastructure recovery uses an explicit hash-verified validation bundle to enable sampler-level omission of consumed full worker cycles. It preserves sample order, worker assignment, RNG, model/loss/optimizer/scheduler settings and the next full epoch. The actual replacement was submitted only after its predecessor was terminal. A and C were left uninterrupted; completed adaptations were reused. The exact B command, also required on a later manual retry to retain this operational option, is:

```bash
/home/toolkit/ELF/.venv/bin/python -m equal_length.submit --phase production --resume --arms T5-11B-B --resume-validation /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106/report/fast-resume-validation-20261109-v1.json --root /home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106 --shared /home/toolkit/ELF/artifacts/shared
```

The submission wrapper explicitly supplies `--account snow.research.er`, eight H100s, 64 CPUs and 512 GB RAM. A dry run adds `--dry-run` and creates no allocation. The validation, original failed default-backend comparisons, exact deterministic comparison, cancellation, replacement, restore and new-checkpoint evidence are linked from `RESULTS.md`. Implementing/submitting these stages is not completion: final per-example/seed results and `method_selection.json` remain required.

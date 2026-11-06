# 11B teacher qualification

This study follows the copied root `GOAL.md` and stops at a routing decision. It does not adapt a student, choose its auxiliary decoder, or train ELF. The actual base is `c56ff69` (`pa-fluency`), retaining the previously verified GPT-2 scorer.

The frozen teacher is `google/t5-xxl-lm-adapt` at `6c6b847840f37e14a9453aa62df422d7bb3601e5`. The [model card](https://huggingface.co/google/t5-xxl-lm-adapt) describes LM adaptation; suitability under the fixed EOS-only encoder context is an empirical question in this study. Gate thresholds in `preregistration.json` are engineering design choices.

Large artifacts live in `/home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106`. Shared C4/OWT data and original T5/GPT-2 weights are reused without mutation. `fixtures_manifest.json` pins unique C4 documents, reserved OWT rows, disjoint debug documents, corruption seeds, and retained ELF text files. The 32-parent precision panel additionally includes a predetermined single-token replacement at the midpoint (ordinary ID advanced by 17 modulo the ordinary range), providing small-gap diagnostics. No fixtures or thresholds depend on model scores.

Use the existing Python environment and explicit module path:

```bash
export PYTHONPATH=src:.
/home/toolkit/ELF/.venv/bin/python -m teacher_qualification.prepare --root /home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106
/home/toolkit/ELF/.venv/bin/python -m teacher_qualification.fixtures --root /home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106
OMP_NUM_THREADS=2 /home/toolkit/ELF/.venv/bin/python -m pytest tests/test_teacher_qualification.py -q
# Commit changes, then inspect the dry-run before the one allocation:
/home/toolkit/ELF/.venv/bin/python -m teacher_qualification.submit --root /home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106 --dry-run
/home/toolkit/ELF/.venv/bin/python -m teacher_qualification.submit --root /home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106
```

The launcher explicitly selects `--account snow.research.er`, 8 H100s, 64 CPUs, and 512 GB RAM. Each GPU loads an independent frozen teacher. Memory-mapped original FP32 weights avoid eight full CPU checkpoint copies; FP32 audits reload original weights, not upcast BF16 parameters. The pinned Transformers implementation handles the 4096-dimensional, untied-head teacher directly. There is no model/library patch, quantization, optimizer, or fitted score adjustment.

`scorer_contract.json` defines shifted content-only likelihood and the straight-through interface. Primary corrupted sequences are scored as direct T5 IDs; decoded text is retained for GPT-2 reference scoring, and teacher canonical-retokenization scores are separate diagnostics. Historical ELF files provide text rather than original generated token IDs, which is disclosed in those fixture records. Tokenizer normalizers differ despite identical SentencePiece assets and exact token-ID mappings; this does not justify silently retokenizing a shared-vocabulary arm.

The completed [decision](decision.json) is **FAIL**, routing to `GOAL1_False.md`. All numeric utility gates passed, but the fixed EOS-only scoring convention becomes dominated by EOS after roughly 256 tokens. Four disclosed long-text counterexamples give zero hinge to shuffled short candidates. The [report](REPORT.md), [qualitative review](qualitative_review.json), and [completion audit](audit.json) distinguish this utility failure from the successful FP32 and straight-through interface checks.

The sole allocation succeeded using 0.8711 H100 GPU-hours. BF16 layout invariance failed, so final scoring used original-weight FP32. Supplemental diagnosis used four CPU threads on the existing host, with no additional GPU allocation. The immutable GPU release and original `scorer_contract.json` are preserved. `scorer_contract_v2.json` records a subsequent input-validation fix that rejects whitespace-only token streams; all 1771 direct-ID and canonical fixture inputs and 17 synthetic hard candidates remain valid, with unchanged scoring arithmetic. Earlier probes remain in the artifact root.

To reproduce only the final local checks and aggregation:

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=2 /home/toolkit/ELF/.venv/bin/python -m pytest tests/test_teacher_qualification.py tests/test_teacher_qualification_report.py -q
PYTHONPATH=src:. /home/toolkit/ELF/.venv/bin/python -m teacher_qualification.report --root /home/toolkit/ELF/artifacts/teacher_qualification_11b_20261106
```

A follow-on training run requires separate authorization and an owner-approved `student_decoder_contract.json`. This study stops at the routing decision.

# Native infilling fluency study

The registered design is in [SPEC.md](SPEC.md). This branch starts at guidance-sweep commit `d2070e2`; the original checkout and all earlier studies remain in `/home/toolkit/ELF`. Large files live under `/home/toolkit/ELF/artifacts/pa_fluency/`. The three independent arms are PA-R, PA-SG, and PA-E2E, each initialized from original T5-small with seed 42.

Use the retained CPU/GPU environments and pinned submodules. From this worktree:

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m pytest -q tests/test_pa_fluency.py tests/test_adaptation.py tests/test_guidance_sweep.py tests/test_elf_reproducibility.py tests/test_generation_audit.py
.venv/bin/python -m pa_fluency.prepare
.venv/bin/python -m pa_fluency.submit --phase smoke --dry-run
.venv/bin/python -m pa_fluency.submit --phase smoke
.venv/bin/python -m pa_fluency.submit --status
```

Commit implementation changes before submission so each job uses an immutable release. The launcher verifies and explicitly passes `--account snow.research.er`, eight H100s, 64 CPUs, and 512 GB RAM. The disposable pilot must pass before production:

```bash
.venv/bin/python -m pa_fluency.submit --phase production --dry-run
.venv/bin/python -m pa_fluency.submit --phase production
```

Each production allocation runs 38,147 adaptation updates, final export, OWT calibration, matched readouts, 95,090 fresh ELF updates, and both guidance screens, then releases its GPUs. After all three screening workflows succeed, the confirmation launcher freezes all six selections before submitting any confirmation job:

```bash
.venv/bin/python -m pa_fluency.submit --phase confirmation --dry-run
.venv/bin/python -m pa_fluency.submit --phase confirmation
```

Initialization and 1B/3B/10B infilling diagnostics retain every selected held-out example. Intermediate exports are only for readouts; the final fixed-budget encoder feeds ELF. Training teacher and evaluation GPT-2 Large have distinct pinned weights; both remain frozen. PA-SG stops only the policy's latent interface and keeps T5's shared embeddings tied.

Infilling diagnostics use the first 64 blocks from the retained validation manifest, whose source blocks have 1,023 positions. Adaptation uses 568-position source packing. Intact-text diagnostics cover both source lengths; the existing frozen readout uses its original 568-position protocol. The infilling source length is a diagnostic choice, not a training-setting change.

After an interruption, inspect the recorded job's authoritative scheduler state and stage log. Only a terminal unsuccessful allocation can be replaced with `--resume`; never replace a live job. Production resume retains its original release and restores optimizer, scheduler, baseline, cursor, counters, and each rank's RNG state.

`submission.json` and `scheduler.json` retain every allocation and attempt. Stage timings are contained within those allocations and must not be added again. Passing preflight or submitting jobs does not mean this study is complete; final results require all training and evaluation artifacts and their audits.

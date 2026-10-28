# Native infilling fluency study

The registered design is in [SPEC.md](SPEC.md). This branch starts at guidance-sweep commit `d2070e2`; the original checkout and all earlier studies remain in `/home/toolkit/ELF`. Large files live under `/home/toolkit/ELF/artifacts/pa_fluency/`. The three independent arms are PA-R, PA-SG, and PA-E2E, each initialized from original T5-small with seed 42.

The study completed on October 28, 2026. The [final report](REPORT.md) covers confirmation, local A comparisons, historical references and fixed qualitative review. The [artifact audit](results/artifact_audit.json) verifies all required training/evaluation outputs, and the [completion audit](results/completion_audit.json) maps the goal requirements to evidence. Completed production training was reused after the development-node interruption.

Use the retained CPU/GPU environments and pinned submodules. From this worktree:

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m pytest -q tests/test_pa_report.py tests/test_pa_fluency.py tests/test_adaptation.py tests/test_guidance_sweep.py tests/test_elf_reproducibility.py tests/test_generation_audit.py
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

Production adaptation evaluated infilling on the first 64 retained validation blocks, with 1,023 source positions. The additional fixed 568-position view in [native-diagnostic-protocol.json](native-diagnostic-protocol.json) directly covers the training task. It was evaluated from the same retained weights inside each confirmation allocation, after all guidance choices froze. Both full result sets are retained. Intact-text diagnostics cover both lengths; the existing frozen readout uses its original 568-position protocol.

After an interruption, inspect the recorded job's authoritative scheduler state and stage log. Only a terminal unsuccessful allocation can be replaced with `--resume`; never replace a live job. Production resume retains its original release and restores optimizer, scheduler, baseline, cursor, counters, and each rank's RNG state.

`submission.json` and `scheduler.json` retain every allocation and attempt. Stage timings are contained within those allocations and must not be added again. Passing preflight or submitting jobs does not mean this study is complete; final results require all training and evaluation artifacts and their audits.

Audit saved milestones and refresh compact partial tables while jobs run:

```bash
.venv/bin/python -m pa_fluency.report
```

After all workflows finish, `--complete` rechecks checkpoint tensors, every final ELF optimizer shard, generated texts and per-seed metrics, frozen selections, and matched random streams. It refuses incomplete workflows. Historical A/C/D tables are separate from the new study; the final interpretation and fixed qualitative review remain part of the report.

```bash
.venv/bin/python -m pa_fluency.report --complete
```

`results/status.json` records artifact-integrity status; `results/completion_audit.json` additionally records the final review and interpretation. Fixed infilling IDs 0/1/2 and generated IDs 0/1/2 from seed 20 are retained with completed review notes. The source annotations in `study.json` track a masked name, number, and negation; these are descriptive examples, not a population semantic metric. Their contexts and exact-token outcomes appear in `results/fixed_fidelity_spans.csv`; full examples remain under the artifact root's `report/` directory. Treatment/control differences, direct/stopped-latent differences, and retained local A comparisons have separate tables; historical seeds are never pooled into PA aggregates.

Generate standalone PNG/SVG/PDF figures with the retained plotting environment. Its only extra dependency is Matplotlib:

```bash
PYTHONPATH=. artifacts/guidance_sweep_20261015/report-env/bin/python -m pa_fluency.plot
```

Artifact paths below are relative to `/home/toolkit/ELF/artifacts/pa_fluency/`, unless marked as repository paths. Replace `<arm>` with `PA-R`, `PA-SG`, or `PA-E2E`. All listed required outputs passed the October 28 final audit.

| Deliverable | Location and identity evidence |
| --- | --- |
| Registered design and runnable configurations | Repository: `pa_fluency/SPEC.md`, `pa_fluency/study.json`, `pa_fluency/configs/`, `pa_fluency/teacher.json`, `pa_fluency/guidance-plan.json`, and `src/configs/t5_adaptation/sources.json` |
| Executed source and environment | `releases/<commit>/`, each job's YAML, `<arm>/runtime.json`, and `submission.json`; production uses `74d3d7e8d5b5d5e5fea20ef3bd86c76653e78367`, native diagnostics/confirmation use `d60cf83b1ee5a77bf929e52cc3bb77eb65d34364` |
| Input pins and preflight | `shared-audit.json`, `teacher/manifest.json`, `real-teacher-check.json`, `smoke/report.json`, and repository `pa_fluency/checks.json`; reused original inputs live in `../shared/` |
| Final full T5 and adaptation recovery state | `<arm>/adaptation/milestone-038147.pt` and its `.json` hash record; `latest.pt`/`latest.json` resolve the final fixed-budget state |
| Intermediate T5 checkpoints and diagnostics | `<arm>/adaptation/milestone-{003815,011445}.pt`; `diagnostics-{000000,003815,011445,038147}.json` in `adaptation/` and `native568/` retain every infilling example |
| Frozen encoder and unchanged tokenizer | `<arm>/encoder/`, with file hashes, source-checkpoint provenance, and reload evidence in `manifest.json` |
| OWT calibration and matched readouts | `<arm>/owt_normalization.json`, `<arm>/readout.json`, `<arm>/readout_milestones/{3815,11445}/readout.json`, and original readout `../shared/original_probe.json` |
| Final ELF model, EMA, and recovery state | `<arm>/elf/checkpoint_95090` plus the eight optimizer shards named in its payload; `elf/completed.json`, `elf/initialization.json`, `elf_identity.json`, and `elf.yml` record exposure and encoder identity |
| Frozen evaluation inputs and selections | `<arm>/evaluation-inputs.json`, `<arm>/frozen-selection.json`, and `all-frozen-selections.json` |
| Generated text and per-sample/per-seed metrics | `<arm>/<phase>/<sampler>/sc_<scale>/seed_<seed>/` contains `samples.jsonl`, `per_sample_scores.jsonl`, `metrics.json`, and `generation.json`; phases are screening, extrapolation, refinement, and confirmation; samplers are `primary` (32 steps, gamma 1.5) and `secondary` (64 steps, gamma 1.0) |
| Allocation and attempt accounting | `submission.json`, `submission_errors.jsonl`, `scheduler.json`, and `<arm>/stage_attempts/`; compact compute tables retain allocation time separately from nested stage time |
| Audits, fixed examples, tables, figures, and interpretation | `report/` contains detailed audits and fixed qualitative records; repository `pa_fluency/results/` contains compact CSV/JSON tables and figures, and `pa_fluency/REPORT.md` contains the interpretation |

The final artifact audit rehashes these model and evaluation inputs. Its `verified_artifacts` status covers artifact integrity; completed qualitative reviews are in `report/qualitative_review.json` and `report/qualitative_infilling_review.json`, with interpretation in `REPORT.md`. Historical A/C/D evidence remains at the locations recorded by repository `guidance_sweep/inputs.json`, in separate reference tables.

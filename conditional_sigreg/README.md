# Conditional corruption SIGReg

The three registered settings and full protocol are in [SPEC.md](SPEC.md); resolved configurations and identities are in [study.json](study.json). Large artifacts stay under `artifacts/conditional_sigreg/`. The retained C/D and guidance results are historical inputs.

Completed results, interpretation, and artifact locations are recorded in [REPORT.md](REPORT.md).

Use the existing `.venv` CPU environment, `.venv-gpu` CUDA environment, pinned submodules, and compiler. Set `PYTHONDONTWRITEBYTECODE=1` because the pinned LeJEPA checkout includes tracked bytecode.

From the repository root:

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m pytest -q tests/test_conditional_sigreg.py tests/test_adaptation.py tests/test_elf_reproducibility.py tests/test_guidance_sweep.py tests/test_generation_audit.py
.venv/bin/python -m conditional_sigreg.prepare
```

Commit the implementation before the scheduler takes an immutable release. The launcher explicitly uses `--account snow.research.er`, eight H100s, 64 CPUs, and 512 GB RAM for every allocation:

```bash
.venv/bin/python -m conditional_sigreg.submit --phase smoke --dry-run
.venv/bin/python -m conditional_sigreg.submit --phase smoke
.venv/bin/python -m conditional_sigreg.submit --status
.venv/bin/python -m conditional_sigreg.submit --phase production --dry-run
.venv/bin/python -m conditional_sigreg.submit --phase production
```

Production requires the exact grouped runtime to pass the disposable GPU check. Each G workflow runs adaptation, export, OWT calibration, token readout, five ELF epochs, guidance screening, frozen selection, and confirmation. Both guidance samplers use the retained implementation and search rule in `guidance-plan.json`. Per-model selections freeze before that model's confirmation without waiting for other allocations.

The GPU resume check requires exact data, auxiliary draws, dropout RNGs, losses, and gradient norm. FP32 updated parameters use `atol=1e-7, rtol=1e-6`; every differing tensor's maximum error and differing-coordinate count are retained per rank. The initial smoke used bitwise parameter equality and stopped on G2 despite exact losses and gradient norm. Its failed allocation and artifacts remain recorded; corrected smoke attempts use separate release-specific output roots.

For an interrupted allocation, inspect its authoritative EAI state and stage logs first. Only after it is terminal, use `--phase production --resume`. The launcher refuses a second live allocation and retains the original execution release. Training resumes from its identity-checked optimizer, schedule, cursor, counters, and per-rank RNG checkpoint.

`submission.json` and `scheduler.json` account for allocations and all attempts. Stage timings are contained in those allocations and must not be added again. `groups-rank*.npy` stores compact per-update auxiliary records and eligibility counts for every source block; only the checkpoint's completed update range is authoritative.

After every workflow finishes, audit checkpoint contents, generated texts, scores, frozen selections, and paired RNG streams before producing the final report:

```bash
.venv/bin/python -m conditional_sigreg.report
artifacts/guidance_sweep_20261015/report-env/bin/python guidance_sweep/plot.py --directory conditional_sigreg/results --arms G1,G2,G3 --title "Conditional corruption SIGReg"
artifacts/guidance_sweep_20261015/report-env/bin/python -m conditional_sigreg.plot_diagnostics
```

This writes compact tables under `conditional_sigreg/results/` and the complete fixed qualitative samples and artifact inventory under `artifacts/conditional_sigreg/report/`. It refuses to label an incomplete workflow as complete. After writing the figures and final interpretation, refresh their entries in the inventory:

```bash
.venv/bin/python -m conditional_sigreg.report --inventory-only
```

The inventory includes all three model directories, shared audit evidence, smoke attempts, and report outputs. Compact shared evidence and figures receive SHA256 hashes alongside the full audit's weight and generation hashes. Compiler caches, the changing live monitor, and the two manifest files themselves are excluded.

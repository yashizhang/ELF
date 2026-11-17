# Shared ELF pivot evaluation

The owner specification is `/home/toolkit/ELF/pivot/GOAL_ELF_1_FEW_STEP.md`.
The common plan is `/home/toolkit/ELF/pivot/MASTER_PLAN.json`. This module uses
the production model, sampler and scorer without modifying their mathematics.
It never creates an optimizer or runs an encoder forward.

The input audit has verified the three exact final EMAs, matching encoder and
tokenizer manifests, retained scalar normalization and GPT-2 Large evaluator.
Artifacts are in `/home/toolkit/ELF/artifacts/elf_pivot_20261116/few_step`.

Local commands use the retained environment and source paths:

```bash
export PYTHONPATH=/home/toolkit/ELF-few-step:/home/toolkit/ELF-few-step/src
/home/toolkit/ELF/.venv-gpu/bin/python -m pivot_eval.prepare
/home/toolkit/ELF/.venv-gpu/bin/python -m unittest tests.test_pivot_eval -v
/home/toolkit/ELF/.venv-gpu/bin/python -m pivot_eval.submit --wait-for-capacity
```

The submission helper creates an immutable source archive and frozen manifest,
checks the live shared allocation registry, and explicitly submits with
`eai job new --account snow.research.er --gpu 8 --cpu 64 --mem 512`.
Capacity polling does not request resources. It never replaces a live Goal 1 job.

`workflow` runs all three preflights, the 168 fixed screen settings, the common
track selection freeze, fresh-seed confirmations, then both latency layouts.
For another arm use `pivot_eval.run --arm LABEL --phase preflight|screening|
confirmation|confirm_latency|latency` through eight distributed ranks and pass
its immutable input JSON. Goals 2/3 jointly freeze selections before either
confirmation. See `/home/toolkit/ELF/pivot/COORDINATION_GOAL1.md` for the interface.

The historical exact-text replay gate initially failed. Diagnostics proved
matching saved inputs/noise streams, current retained-runner text parity and
exact old-text GPT-2 scorer replay. Changing compilation warm-up order did not
change current text. `REPLAY_REVIEW.json` records the scope and limitation;
production preflight also requires exact current retained-runner latent parity
and reports current-versus-historical 64-example metric deltas. This does not
claim historical bitwise trajectory reproduction.

After the worker is terminal, build the full report and audit using the isolated
report environment (its installed plotting packages do not change the tested
GPU environment):

```bash
/home/toolkit/ELF/artifacts/elf_pivot_20261116/report_env/bin/python \
  -m pivot_eval.report --audit
/home/toolkit/ELF/artifacts/elf_pivot_20261116/report_env/bin/python \
  /home/toolkit/ELF/artifacts/elf_pivot_20261116/few_step/finalize_report.py
/home/toolkit/ELF/artifacts/elf_pivot_20261116/report_env/bin/python \
  /home/toolkit/ELF/artifacts/elf_pivot_20261116/few_step/audit_latency_outputs.py
/home/toolkit/ELF/artifacts/elf_pivot_20261116/report_env/bin/python \
  -m pivot_eval.audit
```

Run the finalizer after rebuilding the report: it adds the reviewed scientific
interpretation and complete operating-point tables, then updates the report
manifest. The latency audit independently retokenizes every retained warm-up
and timed output. These commands use existing measurements and request no GPUs.
`COMPLETION_AUDIT.json` and `FINAL_PROVENANCE.json` bind the final review and
artifact hashes. The generation source remains immutable release `135202e`;
later commits concern analysis, plots, instrumentation for other workers and
documentation. Do not submit another workflow to reproduce the report.

The report retains all points, per-example data, numerical failures, frozen
choices, actual forwards, warm batch-1 and eight-H100 batch-8-per-rank latency,
useful GPT-2 tokens/second, all metric deltas, separate cell plots, and fixed
seed-20 IDs 0–2. GPU-hours charge every allocation run once, including failed
preflight attempts, without adding nested stage time again. A partial report
does not establish scientific completion.

# Setup, launch and resume

Run from `/home/toolkit/ELF-method-b-five-losses`. Use the existing pinned
environments and data; do not install into shared environments.

```bash
export PYTHONPATH=src:.
export OMP_NUM_THREADS=2
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.prepare
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.prepare_anchors \
  --root /home/toolkit/ELF/artifacts/method_b_five_losses/anchors
/home/toolkit/ELF/.venv/bin/python -m pytest \
  tests/test_method_b_losses.py tests/test_equal_length.py \
  tests/test_teacher_qualification.py tests/test_elf_resume_seek.py -q
```

Commit the reviewed source before taking an immutable release. Inspect the dry
run before submitting; every invocation explicitly specifies the compute account.

```bash
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase anchors --dry-run
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase anchors
# After corpus.json and diagnostic.json are complete:
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase smoke --dry-run
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase smoke
# After the shared smoke passes, freeze implementation/configs:
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase production \
  --arms B-L1-NLL B-L2-SourceHinge B-L3-CorpusHinge --dry-run
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase production \
  --arms B-L1-NLL B-L2-SourceHinge B-L3-CorpusHinge
# After the full batch cache is complete:
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase production \
  --arms B-L4-BatchRatio B-L5-BatchRatioHinge --dry-run
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase production \
  --arms B-L4-BatchRatio B-L5-BatchRatioHinge
# After all five screenings; freezes all selections before confirmation:
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase confirmation --dry-run
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --phase confirmation
/home/toolkit/ELF/.venv/bin/python -m method_b_losses.submit \
  --account snow.research.er --status
```

For an inspected terminal failure, repeat that phase/arm invocation with
`--resume`. The wrapper checks live jobs first, keeps the original immutable
release for anchor/production recovery, and restores identity-checked checkpoints.
A corrected disposable smoke may use a new committed release. Actual commands,
job specifications, scheduler attempts, source revisions and stage logs are
retained under `artifacts/method_b_five_losses/`.

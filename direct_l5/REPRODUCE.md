# Reproduction and checkpoint recovery

The isolated Git worktree is `/home/toolkit/ELF-direct-l5`. The original project, prior experiments, dataset and model files remain under `/home/toolkit/ELF`. The experiment directory is `/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120`. The JSON and YAML files in [jobs](jobs) give the exact submitted command, resources and scheduler ID for every allocation. Each launcher checks an account-explicit dry run before submission.

| Release | Git commit |
|---|---|
| Shared OWT teacher cache | `0912fe7f44112f21f476d560cd121cad5bf4a7c8` |
| Disposable verification and all three production arms | `597531eb15cd3c057ce07d347bbd68cbecabb0cf` |
| Generation wrapper, feature extraction, scheduler and MAUVE | `a6e8ef9ab000fb2003460bebdbe2734f301a42d1` |
| Original generation and GenPPL implementation | `135202e76f40a301323dd5dec444416ef5520750` |

## Fresh replay

Use an independent snapshot with the retained inputs at their recorded paths and an empty experiment output directory. The absolute paths are part of the historical input manifests. These commands reconstruct the three pinned source trees from Git.

```bash
cd /home/toolkit/ELF-direct-l5
study=/home/toolkit/ELF/artifacts/l5_elf_finetune_20261120
elf_python=/home/toolkit/ELF/.venv-gpu/bin/python
prep_rev=0912fe7f44112f21f476d560cd121cad5bf4a7c8
train_rev=597531eb15cd3c057ce07d347bbd68cbecabb0cf
eval_rev=a6e8ef9ab000fb2003460bebdbe2734f301a42d1
export PYTHONPATH=.:src
for rev in "$prep_rev" "$train_rev" "$eval_rev"
do
    mkdir -p "$study/releases/$rev"
    git archive "$rev" | tar -x -C "$study/releases/$rev"
done
"$elf_python" -m direct_l5.prepare
"$elf_python" -m direct_l5.evaluation_io
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$prep_rev" --stage anchors --label anchors
```

The shared scorer writes one atomic shard per scheduled update and rank. Once all eight update-8 shards exist, the disposable smoke can independently rescore all 512 sources. Its results bind the training release and config.

```bash
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$train_rev" --stage smoke --label smoke
```

After the smoke has passed, launch Control. The coordinator waits for both the shared cache and the fresh Control before it submits the two independent eight-H100 treatment jobs together. It also evaluates each available final EMA and runs official MAUVE with the fixed seed list.

```bash
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$train_rev" --stage train --label control -- --arm Control
"$elf_python" -m direct_l5.observe &
"$elf_python" -u -m direct_l5.coordinate --account snow.research.er --eval-release "$eval_rev"
```

The two treatment commands issued by the coordinator are shown here for a manual replay. Use a single launch method for each arm.

```bash
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$train_rev" --stage train --label v1 -- --arm V1 &
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$train_rev" --stage train --label v2 -- --arm V2 &
wait
```

## Resume a partial arm

Each committed 500-update milestone contains live weights, EMA, schedule, sampler position, random-generator states and all eight native optimizer shards. The manifest verifies their hashes before restoring. Select the latest committed JSON milestone for the affected arm and pass its corresponding `.pt` path. For example, with V1 interrupted after its update-1,000 milestone, run the following command.

```bash
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$train_rev" --stage train --label v1 -- \
    --arm V1 --resume "$study/V1/checkpoints/checkpoint_001000.pt"
```

An interrupted anchor pass can use the same anchor command and release. It verifies and reuses complete per-rank shards. Generation resumes from saved hash-bound generations or completed metrics. Feature extraction reuses complete corpus caches.

## Evaluation and reports

The two fixed SDE settings use seeds 20, 21 and 22, each with 1,000 outputs. [Base reuse](evaluation/base_reuse.json) identifies the six historical raw sample sets. New model paths and checkpoint identities are recorded in each arm's `evaluation/<arm>/inputs.json`. Original token IDs, score reductions, and generator streams are preserved in the retained evaluation implementation. Complete texts and per-output metrics are indexed by [evaluation_per_seed.csv](evaluation_per_seed.csv).

For a manual evaluation of available final checkpoints, use the same independent generation and one-GPU feature jobs as the coordinator.

```bash
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$eval_rev" --stage evaluate --label eval_control -- --arms Control
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$eval_rev" --stage evaluate --label eval_treat -- --arms V1 V2
```

When each corresponding evaluation has finished, run its feature job. The Base step reuses the previous SDE-4 features and scores the saved SDE-32 texts with the same extractor.

```bash
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$eval_rev" --stage features --label features_control -- --arms Base Control
"$elf_python" -m direct_l5.submit --account snow.research.er --release "$eval_rev" --stage features --label features_treat -- --arms V1 V2
```

With all feature manifests present, the following local commands compute the 24 clusterings, verify the accepted training trajectories and raw per-seed records, audit the scheduler, and render the comparison. The coordinator already executes the scoring command as its final step. The source directory for the report includes the final reporting revisions retained in the worktree.

```bash
cd /home/toolkit/ELF-direct-l5
export PYTHONPATH=.:src:/home/toolkit/ELF/artifacts/mauve_saved_outputs/deps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$elf_python" -u -m direct_l5.short_check
"$elf_python" -u -m direct_l5.checkpoints
"$elf_python" -u -m direct_l5.score
cp direct_l5/REPRODUCE.md "$study/REPRODUCE.md"
"$elf_python" -u -m direct_l5.report
```

[Input identities](INPUTS.json), [OWT permutation](DATA_PLAN.json), [training config](plan.json), [per-rank smoke results](smoke/passed.json), [teacher scores](anchors/batch_scores.npz), [feature manifest](mauve/features/manifest.json), and [per-seed clustering curves](mauve/clusters) retain the inputs and results used in the comparison.

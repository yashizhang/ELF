#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=artifacts/mauve_saved_outputs
args=(
  --account snow.research.er --preemptable
  --gpu 1 --gpu-model-filter H100 --cpu 16 --mem 128
  --image docker.io/pytorch/pytorch@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755
  --data snow.home.yashi_zhang:/home/toolkit:rw
  --workdir "$PWD" --name elf_saved_mauve_features --max-run-time 7200
  --env "PYTHONPATH=$PWD/$out/deps"
  --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
  --env MKL_NUM_THREADS=1 --env DISABLE_TQDM=1 --env TRANSFORMERS_OFFLINE=1
)
command=(/bin/bash -c '.venv-gpu/bin/python mauve_pilot/common.py && exec .venv-gpu/bin/python -u mauve_pilot/features.py >> artifacts/mauve_saved_outputs/features.log 2>&1')
[[ ${args[0]} == --account && ${args[1]} == snow.research.er ]]
eai job new "${args[@]}" --dry-run -- "${command[@]}" > "$out/feature_job.yml"
if [[ ${1:-} == --dry-run ]]; then
  cat "$out/feature_job.yml"
  exit 0
fi
[[ -f "$out/input_manifest.json" ]]
eai job new "${args[@]}" --field id -- "${command[@]}"

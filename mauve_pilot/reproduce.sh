#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=artifacts/mauve_saved_outputs
mkdir -p "$out"
exec 9>"$out/reproduce.lock"
flock 9
export PYTHONPATH="$PWD/$out/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1
py=.venv-gpu/bin/python
if ! "$py" - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
try:
    pins = [line.split("==") for line in Path("mauve_pilot/deps.lock").read_text().splitlines() if line]
    raise SystemExit(0 if all(version(name) == v for name, v in pins) else 1)
except PackageNotFoundError:
    raise SystemExit(1)
PY
then
  uv pip install --python "$py" --target "$out/deps" --no-deps -r mauve_pilot/deps.lock
fi
"$py" -u mauve_pilot/prepare.py
if [[ ! -e "$out/features/manifest.json" ]]; then
  # Resume observation of a running extraction if this command was disconnected.
  state=""
  job=""
  if [[ -s "$out/feature_job.id" ]]; then
    read -r job < "$out/feature_job.id"
    state=$(eai job get --account snow.research.er "$job" --field state)
  fi
  case "$state" in
    RUNNING|QUEUING|QUEUED) ;;
    ""|CANCELLED|FAILED|INTERRUPTED|SUCCEEDED)
      job=$(bash mauve_pilot/submit_features.sh)
      echo "$job" > "$out/feature_job.id" ;;
    *) echo "Unexpected scheduler state $state for $job" >&2; exit 1 ;;
  esac
  while true; do
    state=$(eai job get --account snow.research.er "$job" --field state)
    case "$state" in
      SUCCEEDED) break ;;
      RUNNING|QUEUING|QUEUED) sleep 30 ;;
      *) echo "Feature job $job ended in $state. See $out/features.log." >&2; exit 1 ;;
    esac
  done
fi
"$py" -u mauve_pilot/score.py
"$py" mauve_pilot/report.py

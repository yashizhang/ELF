#!/usr/bin/env bash
set -euo pipefail
[[ "${GUIDANCE_ACCOUNT:?}" == "snow.research.er" ]]
study_root="$1"
release_commit="$2"
shared_root="$3"
smoke_output="$study_root/smoke_attempts/$release_commit"
mkdir -p "$smoke_output"
/home/toolkit/ELF/.venv-gpu/bin/python -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
  -m equal_length.smoke --root "$study_root" --shared "$shared_root" --output "$smoke_output" \
  2>&1 | tee -a "$smoke_output/launcher.log"

#!/usr/bin/env bash
set -uo pipefail
root="$1"
attempt="$2"
test "${QUALIFICATION_ACCOUNT:-}" = snow.research.er || exit 2
mkdir -p "$root/attempts/$attempt"
/home/toolkit/ELF/.venv-gpu/bin/python -u -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m teacher_qualification.qualify --root "$root" --attempt "$attempt" \
    > "$root/attempts/$attempt/run.log" 2>&1
result=$?
if [ "$result" -ne 0 ]; then
    # Keep this single allocation available briefly for an inspected implementation repair.
    # No automatic retry, changed fixture, or alternate teacher is launched.
    printf '%s\n' "$result" > "$root/attempts/$attempt/worker_exit_code"
    sleep 900
fi
exit "$result"

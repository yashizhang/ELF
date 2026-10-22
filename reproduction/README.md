# Original ELF-B reproduction

One fresh ELF-B training run using the original frozen google-t5/t5-small, the official PyTorch source b29d8833609e9ab7f67cd9da39435ac5cea04837, original latent mean 0/std 0.2, and original OpenWebText recipe. No T5 adaptation and no SIGReg.

Five epochs, 19,017 updates per epoch, 95,085 updates total, global batch 512, length 1,024, seed 42, Muon learning rate 0.002 after half an epoch of warmup, decoder probability 0.2, EMA 0.9999. The upstream drop-last loader is retained.

Operational additions live under reproduction/ and do not modify upstream source. They pin local read-only copies of the original assets; save all eight Muon optimizer shards and RNG states atomically; reject partial recovery; isolate data-worker seed allocation; log progress and finite-state/encoder checks. A disposable 8-update smoke saves at update 4 and verifies the next 4 updates after a process restart. Fresh production starts only after this check passes. Generation is evaluated in a separate process after training, rather than inside epochs; WandB and uploads are disabled.

Final EMA is evaluated at fixed self-conditioning guidance 3, ordinary CFG 1, with primary 32-step SDE gamma 1.5 and secondary 64-step SDE gamma 1.0. Each uses 1,000 samples at inference seeds 20/21/22, with the prior audited GPT-2 Large scorer and token/repetition protocol. No guidance sweep, checkpoint selection, or additional training seed. Compare exact differences to local released A and separately report published A. Do not interpret lower GenPPL alone as success.

All allocation requests must explicitly use --account snow.research.er. This run uses eight H100 GPUs. The wrapper exits on failure and does not submit retries or replacements. The earlier ELF study, goals, tmux sessions, artifacts and reset ledger remain untouched.

## Recovery preflight qualification

The first disposable smoke/replay matched all data and RNG streams but failed an overly strict per-element FP32 threshold. The complete diagnosis is retained at artifacts/reproduction/replay-diagnostic.json: maximum parameter discrepancy 2.3842e-7, model relative L2 difference 3.15e-8, EMA relative L2 8.23e-12, and per-rank optimizer relative L2 below 1.46e-4. This is consistent with BF16/compiled/distributed numerical variation; bitwise trajectory identity is not claimed.

The second disposable smoke/replay additionally requires exact model, EMA, optimizer and scheduler restoration immediately after loading each rank's checkpoint. Continued replay requires exact data/RNG and integer metadata; loss rtol 1e-5/atol 1e-6; parameter rtol 1e-5/atol 1e-6; optimizer tensor rtol 1e-3/atol 1e-5. Both attempts and their compute remain in the receipts. No training hyperparameter, model, optimizer implementation, input data, seed, or production budget was changed.

## Reporting finalization

Execution snapshot c3713354305df23c0bbcfdc3aa76f0cc256ce14d contains a reporting-only mismatch: the evaluator exposes scoring_failures as an empty list, while its report function reads scoring_failure_count. This occurs after training and all six evaluations; the running snapshot and recipe remain unchanged. Its parent process already loaded the function, so changing source would not repair that process.

After the job reaches a terminal state, the completion monitor runs the prepared CPU finalizer from this working repository:

    cd /home/toolkit/ELF-reproduction-20261021
    /home/toolkit/ELF/.venv-gpu/bin/python -m reproduction.finalize

The finalizer refuses an active pipeline or any different failure. It requires completed training/evaluation, all eight finite/frozen-encoder checks, the passing recovery test, final checkpoint and optimizer-shard hashes, six exact sample inventories, scoring hashes and recomputed aggregates, and terminal scheduler receipts for every attempt. It repairs only the report, preserves the original failure and scheduler FAILED state, records all allocated GPU-hours including the first smoke attempt, and writes a separate final audit and completion receipt. It never launches, cancels, restarts, or changes a job.

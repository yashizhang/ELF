# Method B: five fluency losses

The owner specification is this worktree's `GOAL.md`. The study starts at
`78c214094b6de84dea3c583bfc6e67fe4bb45144`; the completed equal-length study remains
read-only at `/home/toolkit/ELF/artifacts/fluency_equal_length_11b_20261106`.
Contracts, input hashes and the retained qualification are bound in `study.json`.
The original full-text teacher qualification remains FAIL. The separate
equal-length qualification remains the scoring basis.

All arms use the retained Method-B hard Gumbel policy and straight-through
prefix/target gradients, tau 1, original T5-small initialization, the same tied
autoregressive decoder, dropout 0.1, fixed C4 normalization, and
`h_prime = 0.95*h + 0.10*epsilon`. The original-weight FP32 11B teacher uses
constant encoder context `[EOS]`, attended start PAD, direct T5 IDs, and the full
32,128-row softmax. Candidates have exactly the source content length. The
decoder, native loss, optimizer and random stream implementations are reused.

For candidate NLL `c`, detached source NLL `a`, fixed corpus mean `m_D`, and
detached full optimizer-batch mean `m_B`, the five losses are:

| Arm | Scalar loss |
|---|---|
| B-L1-NLL | `c` |
| B-L2-SourceHinge | `relu(c-a)` |
| B-L3-CorpusHinge | `relu(c-m_D)` |
| B-L4-BatchRatio | `c/(m_B+1e-8)` |
| B-L5-BatchRatioHinge | `relu((c-m_B)/(m_B+1e-8))` |

ReLU has derivative zero at equality. Lambda is 0.05 in every arm. Native
span-corruption CE is the global valid-target-token mean every update. One
parent per rank is selected on one-based updates divisible by eight. DDP supplies
the eight-parent mean; the auxiliary multiplier is `8*0.05`. There are 38,147
updates, 4,768 auxiliary updates, and 38,144 selected parents. No extra objective,
gate, rescaling, early stopping, or tuning is introduced. Positive NLL in L1/L4
is not called a hinge violation.

The retained B implementation uses `clamp_min(0)`, which has derivative **one**
at equality. A reproducible scalar check finds a unit derivative discrepancy
against the required ReLU; losses and nonboundary gradients agree. The saved
rank-mean summaries cannot establish absence of equality for every historical
parent. Therefore strict baseline equivalence is unproven. Under GOAL section 2's
mathematical-mismatch exception, L2 must run from the original initialization
alongside the other four arms. The baseline audit binds the completed historical
checkpoints, EMA, selections and generated records without relabeling them as
new L2 results. Historical B cost remains separate. Production bitwise replay
was not established in the retained study and is not claimed here.

`anchors/corpus_subset.json` freezes 4,096 uniformly sampled training row IDs
using independent seed 314159 before scoring. The scalar is the FP64 arithmetic
mean of their per-sequence FP32 teacher NLLs. Source visits for the ratio losses
are exactly the 512 underlying rows of each scheduled optimizer minibatch:
2,441,216 visits. The shared preprocessing plan deduplicates exact serialized IDs
and retains per-source scores in resumable shards. Cache keys bind scorer,
teacher and serialization; runtime verifies each rank's ordered 64-row slice
against the frozen membership before using the common 512-row mean. There is no
parent-only denominator. A separate 512-source held-out batch (568-position
validation blocks 0–511) contains the retained diagnostic parents 0–15. Its mean
is used only for diagnostics, never corpus calibration or training.

The shared scorer allocation first finishes corpus/diagnostic anchors, then
ratio anchors. It verifies actual batch-8 FP32 scoring and padding against
single-example scoring at the retained 1e-4 tolerance. L1/L2/L3 need not wait for
the ratio cache. Before production, one disposable eight-H100 smoke covers all
five losses, actual positive and inactive gradient fixtures, hard/ST scores,
all-source distributed means, complete update timing/memory, frozen teacher
hashes, and deterministic checkpoint replay. Smoke ratio updates score all 512
sources online; production ratio runs require the immutable complete cache.
The L2 nonboundary check compares the legacy and selected objectives on the same
device and mode, requires exact forward values/IDs, and retains per-parameter
gradient errors with absolute tolerance 1e-6 and relative tolerance 1e-5. The
first smoke failed its hash-only comparison after L1 passed; its logs and cost
are retained. The retry corrects the legacy fixture's normalization-buffer
placement and records numerical evidence without changing the production loss.

Each production arm receives an independent eight-H100 allocation, 64 CPUs and
512 GB RAM, explicitly under `snow.research.er`. Final encoder export, unchanged
tokenizer, usual 4,096-example OWT scalar normalization, and fresh seed-42 ELF-B
training for 95,090 updates follow adaptation. The validated sampler-seek resume
loader is enabled with its retained evidence; production numerical settings stay
unchanged. Final EMA audits and complete evaluation remain required.

`guidance-plan.json` is copied byte-for-byte from the executed study, including
its historical arm labels and description. Execution maps the same algorithm to
the five new arm IDs through the shared evaluation runner; it does not rewrite
the retained plan. Both samplers screen the ten prescribed scales, seed 10 and
250 outputs each, then apply the same bounded extrapolation/refinement and
selection rules. All ten new arm/sampler selections freeze before any new
confirmation, preserving the original timing boundary. Confirmations use seeds
20/21/22 and 1,000 requested outputs per seed/setting. The unchanged GPT-2 Large
evaluator supplies GenPPL, entropy and repeated 4-grams. No confirmation-driven
search or output filtering is allowed.

Final deliverables include sampler-specific measured-point plots, matched SC=3
and similar-entropy comparisons, seed-level uncertainties and paired differences,
fixed full qualitative samples, activity/gradient diagnostics, `RESULTS.md` and
`loss_selection.json`. Allocation GPU-hours exclude queue time. Shared anchor
preparation and smoke are counted once; nested stage times are not added again.
Submission, adaptation, or tests alone do not complete this study.

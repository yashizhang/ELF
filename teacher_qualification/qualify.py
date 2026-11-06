"""Three frozen-teacher experiments, sharded over one eight-GPU allocation."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer

from pa_fluency.scorer import FrozenScorer
from t5_adaptation.common import atomic_json, append_json, file_hash, object_hash, read_json, state_hash
from .fixtures import jsonl
from .scorer import PrefixFreeScorer, load_teacher, straight_through

HERE = Path(__file__).resolve().parent


def discard(*objects):
    del objects
    gc.collect()
    torch.cuda.empty_cache()


def measured(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = time.monotonic()
    result = fn()
    torch.cuda.synchronize()
    return result, {"seconds": time.monotonic() - start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline}


def parent_selection(parents, per_band):
    return [p for band in (64, 128, 256, 568)
            for p in [r for r in parents if r["domain"] == "c4" and r["band"] == band][:per_band]]


def make_scorer(root, dtype, device):
    model = load_teacher(root / "teacher", device, dtype)
    calls = []
    def hook(module, args, kwargs):
        calls.append({"ids": kwargs["input_ids"].cpu().tolist(), "mask": kwargs["attention_mask"].cpu().tolist()})
    handle = model.encoder.register_forward_pre_hook(hook, with_kwargs=True)
    scorer = PrefixFreeScorer(model, 32100)
    scorer.encoder_calls = calls
    scorer.encoder_hook = handle
    return scorer


def numerical(scorer, parents, primary, rank, world, output):
    rows, subset = [], parent_selection(parents, 32)
    for i, p in enumerate(subset):
        if i % world != rank:
            continue
        ids = p["ids"]
        result = scorer.score_ids([ids])
        value = result.nll[0].item()
        logits = result.logits[0].float()
        labels = torch.tensor(ids, device=scorer.device)
        per_token = torch.logsumexp(logits, -1) - logits.gather(-1, labels[:, None]).squeeze(-1)
        manual_error = abs(per_token.mean().item() - value)
        first_error = abs(per_token[0].item() + logits[0].log_softmax(-1)[ids[0]].item())
        assert result.mask[0, 0] and result.decoder_inputs[0, 0] == scorer.start
        other = subset[(i + 33) % len(subset)]["ids"]
        torch.manual_seed(902 + i)  # A deterministic scorer must ignore RNG changes.
        repeat = scorer.score_ids([ids]).nll[0].item()
        padded = scorer.score_ids([ids], pad_to=len(ids) + 7).nll[0].item()
        batched = scorer.score_ids([ids, other]).nll[0].item()
        reordered = scorer.score_ids([other, ids]).nll[1].item()
        changed = ids.copy()
        at = len(ids) // 2
        changed[at] = 3 + ((changed[at] - 3 + 17) % (32000 - 3))
        future = scorer.score_ids([changed])
        causal_error = (result.logits[:, :at + 1].float() - future.logits[:, :at + 1].float()).abs().max().item()
        del future
        with torch.no_grad():
            target_ids, mask = scorer.pack([ids])
            y = F.one_hot(target_ids, scorer.tokenizer_size).float()
            embedded = scorer.score_distributions(y, mask).nll[0].item()
        rows.append({"id": p["id"], "length": len(ids), "score": value,
            "manual_error": manual_error, "first_token_error": first_error,
            "repeat_error": abs(value - repeat), "padding_error": abs(value - padded),
            "batch_error": abs(value - batched), "reorder_error": abs(value - reordered),
            "causal_logits_error": causal_error, "hard_embedding_error": abs(value - embedded),
            "first_decoder_mask": bool(result.mask[0, 0]), "finite": True})
        del result, logits, y
        if len(rows) % 4 == 0:
            print(f"rank={rank} numerical dtype={scorer.model.dtype} examples={len(rows)}", flush=True)
    # Identical texts are independently scored on all eight GPUs.
    common = {p["id"]: scorer.score_ids([p["ids"]]).nll.item() for p in parent_selection(parents, 1)}
    precision = []
    for i, p in enumerate(parent_selection(parents, 8)):
        if i % world != rank:
            continue
        single = p["ids"].copy()
        at = len(single) // 2
        single[at] = 3 + ((single[at] - 3 + 17) % (32000 - 3))
        variants = {"original": p["ids"], "replacement10": primary[p["id"] + "/replacement10"]["ids"], "single_token": single}
        for name, ids in variants.items():
            precision.append({"id": p["id"], "variant": name, "ids_hash": object_hash(ids),
                              "nll": scorer.score_ids([ids]).nll.item()})
    assert scorer.encoder_calls == [{"ids": [[1]], "mask": [[1]]}]
    result = {"rank": rank, "dtype": str(scorer.model.dtype), "rows": rows, "cross_gpu": common,
              "precision": precision, "encoder_calls": scorer.encoder_calls,
              "teacher_parameters": sum(p.numel() for p in scorer.model.parameters()),
              "teacher_hidden_dim": scorer.model.config.d_model, "teacher_tied_lm_head": scorer.model.config.tie_word_embeddings,
              "model_output_rows": scorer.model.config.vocab_size}
    atomic_json(output, result)
    return result


def select_precision(all_records, numerical_spec):
    metrics = {}
    for precision in ("bf16", "fp32"):
        records = [r[precision] for r in all_records]
        rows = [row for r in records for row in r["rows"]]
        metrics[precision] = {key: max(r[key] for r in rows) for key in (
            "manual_error", "first_token_error", "repeat_error", "padding_error", "batch_error", "reorder_error", "causal_logits_error", "hard_embedding_error")}
        metrics[precision]["examples"] = len(rows)
        metrics[precision]["cross_gpu_error"] = max(max(r["cross_gpu"][key] for r in records) - min(r["cross_gpu"][key] for r in records) for key in records[0]["cross_gpu"])
        tolerance = numerical_spec[precision + "_layout_max_error"]
        m = metrics[precision]
        m["passed"] = (m["manual_error"] <= numerical_spec["manual_reduction_max_error"] and
            m["first_token_error"] <= numerical_spec["manual_reduction_max_error"] and
            m["causal_logits_error"] <= 1e-4 and
            all(m[k] <= tolerance for k in ("repeat_error", "padding_error", "batch_error", "reorder_error", "hard_embedding_error", "cross_gpu_error")))
    values = {prec: {(v["id"], v["variant"]): v["nll"] for r in all_records for v in r[prec]["precision"]} for prec in ("bf16", "fp32")}
    errors = [abs(values["bf16"][key] - value) for key, value in values["fp32"].items()]
    gaps = []
    for pid in sorted({key[0] for key in values["fp32"]}):
        for variant in ("replacement10", "single_token"):
            pair = {prec: values[prec][(pid, variant)] - values[prec][(pid, "original")] for prec in values}
            gaps.append({"id": pid, "variant": variant, **pair,
                         "eligible": abs(pair["fp32"]) > numerical_spec["gap_sign_min_magnitude"],
                         "sign_agrees": np.sign(pair["bf16"]) == np.sign(pair["fp32"])})
    eligible = [g for g in gaps if g["eligible"]]
    comparison = {"scored_examples": len(errors), "parent_count": 32,
                  "median_abs_error": float(np.median(errors)), "max_abs_error": max(errors),
                  "eligible_gaps": len(eligible), "sign_agreement": sum(g["sign_agrees"] for g in eligible) / len(eligible) if eligible else None,
                  "gaps": [{k: bool(v) if isinstance(v, np.bool_) else v for k, v in g.items()} for g in gaps]}
    comparison["passed"] = bool(comparison["median_abs_error"] <= numerical_spec["bf16_fp32_median_error"] and
        comparison["max_abs_error"] <= numerical_spec["bf16_fp32_max_error"] and bool(eligible) and
        comparison["sign_agreement"] >= numerical_spec["gap_sign_min_agreement"])
    chosen = "bf16" if metrics["bf16"]["passed"] and comparison["passed"] else "fp32" if metrics["fp32"]["passed"] else None
    return {"precision": chosen, "metrics": metrics, "comparison": comparison,
            "rule": "Frozen preregistered numerical criteria; selected before utility scores", "status": "PASS" if chosen else "BLOCKED"}


def input_gradient(scorer, ids, allowed, seed, name):
    device = scorer.device
    generator = torch.Generator(device=device).manual_seed(seed)
    length, vocab = len(ids), scorer.tokenizer_size
    logits = (0.1 * torch.randn((1, length, vocab), generator=generator, device=device)).requires_grad_()
    with torch.no_grad():
        logits.scatter_add_(-1, torch.tensor(ids, device=device)[None, :, None], torch.full((1, length, 1), 8., device=device))
    uniform = torch.rand(logits.shape, generator=generator, device=device).clamp(1e-7, 1 - 1e-7)
    gumbels = -(-uniform.log()).log()
    y, hard_ids = straight_through(logits, gumbels, allowed)
    mask = torch.ones((1, length), dtype=torch.bool, device=device)
    hard, score_perf = measured(lambda: scorer.score_ids(hard_ids.tolist()))
    hard_value = hard.nll.item()
    del hard
    versions = {n: p._version for n, p in scorer.model.named_parameters()}
    def forward_backward():
        result = scorer.score_distributions(y, mask, retain_input_grad=True)
        value = result.nll.item()
        result.nll.sum().backward()
        input_grad = result.decoder_inputs.grad
        return {"nll": value, "logit_gradient_norm": logits.grad.norm().item(),
            "last_position_gradient_norm": logits.grad[0, -1].norm().item(),
            "input_embedding_gradient_norm": input_grad.norm().item(),
            "finite_gradients": bool(torch.isfinite(logits.grad).all() and torch.isfinite(input_grad).all())}
    values, grad_perf = measured(forward_backward)
    return {"id": name, "length": length, "seed": seed, "hard_ids": hard_ids[0].tolist(),
            "hard_score": hard_value, "hard_forward_error": abs(hard_value - values["nll"]), **values,
            "teacher_parameter_gradients_absent": all(p.grad is None for p in scorer.model.parameters()),
            "teacher_parameter_versions_unchanged": all(p._version == versions[n] for n, p in scorer.model.named_parameters()),
            "scorer_performance": score_perf, "gradient_performance": grad_perf,
            "student_vocab_size": vocab, "teacher_input_dimension": scorer.model.config.d_model,
            "target_weighting_retained": True, "prefix_embeddings_retained": True, "temperature": 1.0}


def score_fixtures(scorer, rows, rank, world, output):
    results = []
    for i, row in enumerate(rows):
        if i % world != rank:
            continue
        start = time.monotonic()
        entry = {k: row[k] for k in ("id", "parent", "domain", "band", "variant", "length", "roundtrip_equal")}
        try:
            entry["nll"] = scorer.score_ids([row["ids"]]).nll.item()
            canonical = row["canonical_ids"]
            entry["canonical_nll"] = entry["nll"] if canonical == row["ids"] else scorer.score_ids([canonical]).nll.item()
            entry["finite"] = True
        except ValueError as e:
            # Invalid retained historical output is a diagnostic, never zero NLL.
            if row["domain"] not in ("elf", "stress"):
                raise
            entry.update(nll=None, canonical_nll=None, finite=False, invalid_reason=str(e))
        entry["seconds"] = time.monotonic() - start
        append_json(output, entry)
        results.append(entry)
        if len(results) % 25 == 0:
            print(f"rank={rank} final_scoring examples={len(results)}", flush=True)
    return len(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    out = root / "attempts" / args.attempt
    out.mkdir(parents=True, exist_ok=True)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 8 and os.environ.get("QUALIFICATION_ACCOUNT") == "snow.research.er"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    assert "H100" in torch.cuda.get_device_name(device)
    dist.init_process_group("gloo")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    spec = read_json(HERE / "preregistration.json")
    manifest = read_json(root / "fixtures_manifest.json")
    assert manifest["preregistration_sha256"] == file_hash(HERE / "preregistration.json")
    assert manifest["scorer_contract_sha256"] == file_hash(HERE / "scorer_contract.json")
    for name, sha in manifest["files"].items():
        assert file_hash(root / name) == sha
    assert read_json(root / "teacher/manifest.json")["source"] == read_json(HERE / "scorer_contract.json")["teacher"]
    parents, rows = jsonl(root / "parents.jsonl"), jsonl(root / "primary.jsonl")
    primary = {r["id"]: r for r in rows}
    timings, results = {}, {}
    try:
        # A disjoint debug example checks loading/shifting before final fixture evaluation.
        for precision, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            begin = time.monotonic()
            scorer = make_scorer(root, dtype, device)
            timings[precision + "_load_seconds"] = time.monotonic() - begin
            debug = jsonl(root / "debug.jsonl")[rank]["ids"][:16]
            check = scorer.score_ids([debug])
            assert torch.isfinite(check.nll).all()
            del check
            result, perf = measured(lambda: numerical(scorer, parents, primary, rank, world, out / f"numerical-{precision}-rank{rank}.json"))
            results[precision] = result
            timings[precision + "_numerical"] = perf
            if precision == "bf16":
                scorer.encoder_hook.remove()
                del scorer
                discard()
        gathered = [None] * world
        dist.all_gather_object(gathered, results)
        precision = select_precision(gathered, spec["numerical"])
        if rank == 0:
            atomic_json(out / "precision.json", precision)
        dist.barrier()
        if precision["precision"] is None:
            raise RuntimeError("Neither precision passed numerical correctness/stability; inspect before utility evaluation")
        if precision["precision"] == "bf16":
            scorer.encoder_hook.remove()
            del scorer
            discard()
            scorer = make_scorer(root, torch.bfloat16, device)
        before = state_hash(scorer.model.state_dict()) if rank == 0 else None
        teacher_tokenizer = AutoTokenizer.from_pretrained(root / "teacher")
        allowed = torch.ones(32100, dtype=torch.bool, device=device)
        allowed[teacher_tokenizer.all_special_ids] = False
        grad_rows = []
        fixtures = parent_selection(parents, 4)
        for i in range(16):
            if i % world == rank:
                length = 16 if i < 8 else 64
                grad_rows.append(input_gradient(scorer, fixtures[i]["ids"][:length], allowed,
                    spec["gumbel_seed"] + i, f"synthetic-{i}"))
        if rank == 0:
            long = next(p for p in parents if p["band"] == 568)
            grad_rows.append(input_gradient(scorer, long["ids"][:568], allowed, spec["gumbel_seed"] + 100, "synthetic-long"))
        assert all(r["finite_gradients"] and r["logit_gradient_norm"] > 0 and r["input_embedding_gradient_norm"] > 0 and
                   r["last_position_gradient_norm"] > 0 and r["teacher_parameter_gradients_absent"] and
                   r["teacher_parameter_versions_unchanged"] for r in grad_rows)
        after = state_hash(scorer.model.state_dict()) if rank == 0 else None
        assert before == after
        atomic_json(out / f"gradients-rank{rank}.json", {"rows": grad_rows, "before_state_hash": before, "after_state_hash": after})
        all_rows = rows + jsonl(root / "diagnostics.jsonl")
        count, perf = measured(lambda: score_fixtures(scorer, all_rows, rank, world, out / f"teacher-scores-rank{rank}.jsonl"))
        timings["final_teacher_scoring"] = perf | {"examples": count}
        assert scorer.encoder_calls == [{"ids": [[1]], "mask": [[1]]}]
        scorer.encoder_hook.remove()
        del scorer
        discard()
        # Retained GPT-2 Medium is a reference only; no cross-tokenizer NLL comparison.
        reference_dir = root.parent / "pa_fluency/teacher"
        reference = FrozenScorer.load(reference_dir, device)
        begin = time.monotonic()
        for i, row in enumerate(all_rows):
            if i % world != rank:
                continue
            try:
                scores, counts = reference.score([row["text"]])
                value = {"id": row["id"], "nll": scores.item(), "tokens": counts[0], "finite": True}
            except ValueError as e:
                if row["domain"] not in ("elf", "stress"):
                    raise
                value = {"id": row["id"], "nll": None, "tokens": 0, "finite": False, "invalid_reason": str(e)}
            append_json(out / f"reference-scores-rank{rank}.jsonl", value)
        timings["reference_seconds"] = time.monotonic() - begin
        atomic_json(out / f"completed-rank{rank}.json", {"status": "complete", "rank": rank, "world_size": world,
            "precision": precision["precision"], "elapsed_seconds": time.monotonic() - started,
            "gpu_hours": (time.monotonic() - started) / 3600, "timings": timings,
            "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
            "fixture_manifest_sha256": file_hash(root / "fixtures_manifest.json"),
            "code": {p.name: file_hash(p) for p in HERE.glob("*.py")}})
        dist.barrier()
        if rank == 0:
            atomic_json(out / "completed.json", {"status": "complete", "world_size": world,
                "precision": precision["precision"], "attempt": args.attempt})
    except Exception:
        atomic_json(out / f"error-rank{rank}.json", {"status": "BLOCKED", "traceback": traceback.format_exc(),
            "elapsed_seconds": time.monotonic() - started, "rank": rank, "timings": timings})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

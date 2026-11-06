"""Deterministic, score-independent fixtures from retained C4/OWT artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer

from t5_adaptation.common import atomic_json, file_hash, object_hash, read_json

HERE = Path(__file__).resolve().parent


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))


def vocabulary_audit(student_dir, teacher_dir):
    student, teacher = [AutoTokenizer.from_pretrained(p) for p in (student_dir, teacher_dir)]
    sv, tv = student.get_vocab(), teacher.get_vocab()
    backends = [json.loads(t.backend_tokenizer.to_str()) for t in (student, teacher)]
    def state(t, b, p):
        return {"vocabulary_hash": object_hash(t.get_vocab()), "size": len(t),
                "special_ids": {s: t.convert_tokens_to_ids(s) for s in t.all_special_tokens},
                "added_tokens": t.get_added_vocab(), "normalizer_hash": object_hash(b["normalizer"]),
                "normalizer_types": [x["type"] for x in b["normalizer"].get("normalizers", [b["normalizer"]])],
                "pre_tokenizer": b["pre_tokenizer"], "post_processor": b["post_processor"],
                "spiece_hash": file_hash(Path(p) / "spiece.model"),
                "asset_hashes": {f: file_hash(Path(p) / f) if (Path(p) / f).exists() else None
                                 for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")}}
    a, b = [state(t, be, p) for t, be, p in zip((student, teacher), backends, (student_dir, teacher_dir))]
    probes = ["A normal sentence.", "  A normal sentence. \n", "a\tb\nc", "café naïve 中文", "<extra_id_0>", "x  y", "", " "]
    result = {"student": a, "teacher": b, "exact_token_to_id_match": sv == tv,
              "special_id_match": a["special_ids"] == b["special_ids"],
              "sentencepiece_match": a["spiece_hash"] == b["spiece_hash"],
              "normalizer_match": a["normalizer_hash"] == b["normalizer_hash"],
              "tokenization_probes": [{"text": x, "student": student.encode(x, add_special_tokens=False),
                                        "teacher": teacher.encode(x, add_special_tokens=False)} for x in probes],
              "student_hidden_dim": read_json(Path(student_dir) / "config.json")["d_model"],
              "teacher_hidden_dim": read_json(Path(teacher_dir) / "config.json")["d_model"],
              "model_vocab_rows": read_json(Path(teacher_dir) / "config.json")["vocab_size"],
              "note": "Direct-ID coordinate compatibility uses exact vocabulary and special-ID matches. Different saved fast-tokenizer normalization is disclosed; all canonical text uses the teacher tokenizer."}
    result["compatible"] = result["exact_token_to_id_match"] and result["special_id_match"] and result["sentencepiece_match"]
    return result, student, teacher


def corruptions(ids, allowed, rng):
    ids = np.asarray(ids, dtype=np.int64)
    eligible = np.flatnonzero(np.isin(ids, allowed))
    order = rng.permutation(eligible)
    replacement = rng.choice(allowed, len(eligible))
    # Draws are uniform over ordinary IDs; accidental identity draws are retained.
    rows = {"original": ids.tolist()}
    for frac in (0.1, 0.3, 0.6):
        n = int(round(len(eligible) * frac))
        changed = ids.copy()
        changed[order[:n]] = replacement[:n]
        rows[f"replacement{int(frac * 100)}"] = changed.tolist()
    shuffled = ids.copy()
    shuffled[eligible] = rng.permutation(ids[eligible])
    rows["permutation"] = shuffled.tolist()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--shared", default="/home/toolkit/ELF/artifacts/shared")
    args = parser.parse_args()
    root, shared = Path(args.root).resolve(), Path(args.shared)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "fixtures_manifest.json").exists():
        manifest = read_json(root / "fixtures_manifest.json")
        for file, sha in manifest["files"].items():
            assert file_hash(root / file) == sha
        print("Frozen fixtures verified; refusing to reselect")
        return
    spec = read_json(HERE / "preregistration.json")
    audit, student, teacher = vocabulary_audit(shared / "t5", root / "teacher")
    atomic_json(root / "vocabulary.json", audit)
    rng = np.random.default_rng(spec["fixture_seed"])
    forbidden = set(teacher.all_special_ids)
    allowed = np.array([i for i in range(len(teacher)) if i not in forbidden])
    decode = lambda ids: teacher.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    encode = lambda text: teacher.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    parents, debug, used, fingerprints = [], [], set(), set()
    tokens = np.memmap(shared / "c4/validation/tokens.u16", dtype="<u2", mode="r")
    docs = jsonl(shared / "c4/validation/documents.jsonl")
    indices = rng.permutation(len(docs)).tolist()
    for band in reversed(spec["length_bands"]):
        selected = 0
        for i in indices:
            doc = docs[i]
            if i in used or doc["text_sha256"] in fingerprints:
                continue
            ids = tokens[doc["start_token"]:min(doc["end_token"], len(tokens))].astype(int).tolist()
            if len(ids) <= band or any(t in forbidden for t in ids[:band]):
                continue
            text = student.decode(ids[:band], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            ids = encode(text)  # Natural text tokenized once under the teacher convention.
            if not ids or any(t in forbidden for t in ids):
                continue
            row = {"id": f"c4-{band}-{selected:03d}", "domain": "c4", "band": band,
                   "source": doc, "text": text, "ids": ids, "length": len(ids),
                   "text_hash": object_hash(text), "document_id": f"{doc['shard']}:{doc['row']}"}
            (parents if selected < 64 else debug).append(row)
            used.add(i); fingerprints.add(doc["text_sha256"])
            selected += 1
            if selected == 66:  # Two construction/debug documents per band, disjoint from final fixtures.
                break
        assert selected == 66
    owt = load_from_disk(str(shared / "owt"))
    # Reserve deterministic tail examples away from the 4096-example calibration prefix.
    candidates = rng.permutation(np.arange(len(owt) - 20000, len(owt)))
    used_owt = set()
    for band in reversed(spec["length_bands"]):
        count = 0
        for index in candidates:
            index = int(index)
            raw = owt[index]["input_ids"]
            digest = object_hash(raw)
            if index in used_owt or digest in fingerprints or len(raw) < band or any(t in forbidden for t in raw[:band]):
                continue
            text = student.decode(raw[:band], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            ids = encode(text)
            if any(t in forbidden for t in ids):
                continue
            parents.append({"id": f"owt-{band}-{count:03d}", "domain": "owt", "band": band,
                "source": {"row": index, "full_row_hash": digest, "dataset": "embedded-language-flows/openwebtext-t5"},
                "document_id": f"owt-row:{index}", "text": text, "ids": ids, "length": len(ids), "text_hash": object_hash(text)})
            used_owt.add(index); fingerprints.add(digest); count += 1
            if count == 16:
                break
        assert count == 16
    parents.sort(key=lambda r: (r["domain"], r["band"], r["id"]))
    assert len(parents) == 320 and len({p["text_hash"] for p in parents}) == 320
    rows = []
    for parent in parents:
        for variant, ids in corruptions(parent["ids"], allowed, rng).items():
            text = parent["text"] if variant == "original" else decode(ids)
            canonical = encode(text)
            rows.append({"id": parent["id"] + "/" + variant, "parent": parent["id"],
                "domain": parent["domain"], "band": parent["band"], "variant": variant,
                "ids": ids, "text": text, "length": len(ids), "canonical_ids": canonical,
                "roundtrip_equal": ids == canonical, "actual_changed_tokens": sum(a != b for a, b in zip(ids, parent["ids"]))})
    stress_texts = [("punctuation", p * n) for p in (".", "! ", ",; ") for n in (8, 32, 128)]
    stress_texts += [("repetition", (p + " ") * n) for p in ("the", "This is a sentence.") for n in (4, 16, 64)]
    stress_texts += [("generic", p) for p in ("The weather is nice today.", "Thank you for your help.", "I do not know.", "This is a good idea.")]
    for p in parents[:8]:
        stress_texts += [("whitespace_clean", p["text"]), ("whitespace_leading", "  \n" + p["text"]),
                         ("whitespace_trailing", p["text"] + " \n\t")]
    diagnostics = [{"id": f"stress-{i:03d}", "domain": "stress", "variant": kind, "text": text,
                    "ids": encode(text), "canonical_ids": encode(text), "roundtrip_equal": True,
                    "length": len(encode(text)), "band": None, "parent": None}
                   for i, (kind, text) in enumerate(stress_texts)]
    artifact_root = shared.parent
    generated_sources = {}
    for arm, directory in [("A", artifact_root / "guidance_sweep_20261015/A_measured_local"),
                           ("C", artifact_root / "guidance_sweep_20261015/C"),
                           ("D", artifact_root / "guidance_sweep_20261015/D"),
                           ("PA", artifact_root / "pa_fluency/PA-E2E/confirmation")]:
        paths = sorted(directory.glob("**/samples.jsonl"))
        if not paths:
            generated_sources[arm] = {"available": False}
            continue
        path = paths[0]
        generated_sources[arm] = {"path": str(path), "sha256": file_hash(path), "selection": "first 32 records of lexicographically first samples.jsonl"}
        for i, record in enumerate(jsonl(path)[:32]):
            text = record.get("generated", record.get("text"))
            ids = encode(text)
            diagnostics.append({"id": f"elf-{arm}-{i:03d}", "domain": "elf", "variant": arm,
                "text": text, "ids": ids, "canonical_ids": ids, "roundtrip_equal": True,
                "length": len(ids), "band": None, "parent": None, "source_file": str(path), "source_row": i,
                "token_provenance": "retained artifact provides text; canonical teacher IDs, not claimed as original generated IDs"})
    for name, values in [("parents.jsonl", parents), ("primary.jsonl", rows), ("diagnostics.jsonl", diagnostics), ("debug.jsonl", debug)]:
        write_jsonl(root / name, values)
    manifest = {"version": 1, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration_sha256": file_hash(HERE / "preregistration.json"), "scorer_contract_sha256": file_hash(HERE / "scorer_contract.json"),
        "sources": {"c4": read_json(shared / "c4/validation/manifest.json"),
                    "owt_manifest_sha256": file_hash(shared / "owt_manifest.json"), "elf": generated_sources},
        "counts": {"parents": len(parents), "primary_sequences": len(rows), "debug_documents": len(debug),
                   "diagnostics": len(diagnostics), "stress": len(stress_texts), "domains": dict(Counter(p["domain"] for p in parents))},
        "selection": "seeded document permutation; unique documents and text hashes; prefix truncation to approximate bands; held-out C4 validation and reserved OWT tail rows",
        "files": {name: file_hash(root / name) for name in ("parents.jsonl", "primary.jsonl", "diagnostics.jsonl", "debug.jsonl", "vocabulary.json")},
        "parent_ids": [{k: p[k] for k in ("id", "document_id", "text_hash", "length")} for p in parents],
        "debug_ids": [r["document_id"] for r in debug], "seed": spec["fixture_seed"]}
    atomic_json(root / "fixtures_manifest.json", manifest)
    atomic_json(HERE / "fixtures_manifest.json", manifest)
    print(manifest["counts"], flush=True)


if __name__ == "__main__":
    main()

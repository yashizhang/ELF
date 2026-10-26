"""Extract predetermined infilling examples and source-annotated token spans."""
from t5_adaptation.common import read_json
from .objective import serialize_source


def fixed_examples(path, arm, study, tokenizer):
    data = read_json(path)
    examples, spans = [], []
    selected = study["fixed_infilling_qualitative_ids"]
    for row in data["examples"]:
        if row["id"] not in selected:
            continue
        identity = {"arm": arm, "updates": data["update"], "source_token_length": row["source_token_length"],
            "id": row["id"], "sigma": row["sigma"]}
        examples.append(identity | row)
        for annotation in study["fixed_fidelity_spans"]:
            if row["id"] != annotation["id"]:
                continue
            positions = annotation["source_positions"]
            source = [row["source_ids"][p] for p in positions]
            assert source == annotation["source_token_ids"]
            masked = [p for p in positions if p in row["target_to_source"]]
            assert masked == annotation["masked_positions"] and masked
            complete = [row["completion_ids"][p] for p in positions]
            start, end = max(0, min(positions) - 8), max(positions) + 9
            spans.append(identity | {"category": annotation["category"], "masked_tokens": len(masked),
                "recovered_masked_tokens": sum(row["source_ids"][p] == row["completion_ids"][p] for p in masked),
                "span_exact": source == complete, "source_span": serialize_source(source, tokenizer),
                "completion_span": serialize_source(complete, tokenizer),
                "source_context": serialize_source(row["source_ids"][start:end], tokenizer),
                "completion_context": serialize_source(row["completion_ids"][start:end], tokenizer),
                "hinge_cost": row["hinge_cost"], "large_source_nll": row["large_source_nll"],
                "large_completion_nll": row["large_completion_nll"]})
    return examples, spans

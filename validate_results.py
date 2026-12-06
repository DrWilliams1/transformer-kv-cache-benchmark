"""Audit saved benchmark evidence without loading a model or installing ML tools.

Run: python validate_results.py --write
This verifies internal consistency and provenance, not whether text is factual
or whether the same timings would recur on another machine.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected, label):
    require(math.isfinite(float(actual)), f"Nonfinite value: {label}")
    require(math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-12),
            f"Inconsistent {label}: {actual} != {expected}")


def quantile(values, q):
    """Linear interpolation used by the saved pandas summary."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def validate(run_dir):
    run_dir = Path(run_dir)
    metadata = read_json(run_dir / "run_metadata.json")
    architecture = read_json(run_dir / "architecture.json")
    provenance = read_json(ROOT / "data/provenance.json")
    documents = read_jsonl(ROOT / "data/documents.jsonl")
    records = read_jsonl(run_dir / "generations.jsonl")
    inputs = read_json(run_dir / "inputs.json")
    lengths, repeats, new_tokens = [64, 128, 256], 3, 32
    require(metadata["prefix_lengths"] == lengths and metadata["repeats"] == repeats
            and metadata["new_tokens"] == new_tokens, "Unexpected experimental design")
    require(metadata["measured_generations"] == len(records) == 108, "Incomplete measured run")
    require(datetime.fromisoformat(metadata["finished_utc"]) >= datetime.fromisoformat(metadata["started_utc"]),
            "Invalid run timestamps")
    environment = metadata["environment"]
    require(environment["device"] == "cpu" and environment["dtype"] == "float32"
            and environment["batch_size"] == 1 and environment["attention"] == "eager", "Unexpected model settings")
    for name, expected in metadata["source_hashes"].items():
        require(digest(ROOT / name) == expected, f"Run source changed: {name}")
    require(metadata["model_files"] == read_json(ROOT / "model_manifest.json"), "Model manifest differs")
    require(digest(ROOT / "data/documents.jsonl") == provenance["sample"]["sha256"], "Sample hash differs")
    document_ids = [doc["document_id"] for doc in documents]
    require(len(document_ids) == len(set(document_ids)) == 6, "Expected six unique documents")
    for doc in documents:
        for field in ("text", "title"):
            require(hashlib.sha256(doc[field].encode("utf-8")).hexdigest() == doc[field + "_sha256"],
                    f"Changed document {field}: {doc['document_id']}")

    expected_cases = set(itertools.product(document_ids, lengths))
    input_map = {(item["document_id"], item["prefix_tokens"]): item["input_token_ids"] for item in inputs}
    require(len(inputs) == len(input_map) == 18 and set(input_map) == expected_cases, "Input case coverage differs")
    for (doc, length), ids in input_map.items():
        require(len(ids) == length and all(type(token) is int and 0 <= token < architecture["vocabulary_size"] for token in ids),
                f"Invalid input token IDs: {doc}, {length}")
        require(ids == input_map[(doc, 256)][:length], "Prefixes do not share the same source-token sequence")

    expected_keys = set(itertools.product(document_ids, lengths, range(repeats), (False, True)))
    actual_keys = [(r["document_id"], r["prefix_tokens"], r["repeat"], r["use_cache"]) for r in records]
    require(len(actual_keys) == len(set(actual_keys)) and set(actual_keys) == expected_keys, "Generation coverage differs")
    by_pair, by_case_mode = defaultdict(list), defaultdict(list)
    for row in records:
        require(type(row["use_cache"]) is bool, "Cache condition must be a JSON boolean")
        require(row["generated_tokens"] == len(row["generated_token_ids"]) == new_tokens, "Variable output length")
        require(all(type(token) is int and 0 <= token < architecture["vocabulary_size"] for token in row["generated_token_ids"]),
                "Invalid generated token IDs")
        for name in ("total_seconds", "first_token_seconds", "remaining_decode_seconds"):
            require(math.isfinite(row[name]) and row[name] > 0, f"Invalid timing: {name}")
        close(row["total_seconds"], row["first_token_seconds"] + row["remaining_decode_seconds"], "timing components")
        cached_tokens = row["prefix_tokens"] + new_tokens - 1 if row["use_cache"] else 0
        expected_bytes = 2 * architecture["layers"] * cached_tokens * architecture["hidden_size"] * 4
        require(row["cached_tokens"] == cached_tokens and row["cache_bytes"] == expected_bytes, "Cache payload differs")
        by_pair[(row["document_id"], row["prefix_tokens"], row["repeat"])].append(row)
        by_case_mode[(row["document_id"], row["prefix_tokens"], row["use_cache"])].append(row)

    rng = random.Random(metadata["seed"])
    schedule = [(case, repeat) for case in inputs for repeat in range(repeats)]
    rng.shuffle(schedule)
    orders = [False, True] * (len(schedule) // 2)
    rng.shuffle(orders)
    for pair_number, ((case, repeat), first_cached) in enumerate(zip(schedule, orders)):
        for order, cached in enumerate((first_cached, not first_cached)):
            row = records[pair_number * 2 + order]
            require((row["pair_number"], row["document_id"], row["prefix_tokens"], row["repeat"], row["use_cache"], row["order_within_pair"])
                    == (pair_number, case["document_id"], case["prefix_tokens"], repeat, cached, order), "Seeded schedule differs")
    require(Counter(r["use_cache"] for r in records if r["order_within_pair"] == 0) == {False: 27, True: 27},
            "Pair order is not balanced")

    timings = read_csv(run_dir / "timings.csv")
    require(len(timings) == len(records), "Timing CSV row count differs")
    for raw, saved in zip(records, timings):
        require(set(saved) == set(raw) - {"generated_token_ids"}, "Timing CSV columns differ")
        for name, value in saved.items():
            if isinstance(raw[name], bool) or isinstance(raw[name], str):
                require(value == str(raw[name]), f"Timing CSV differs: {name}")
            else:
                close(value, raw[name], f"timing CSV {name}")

    saved_pairs = read_csv(run_dir / "paired_results.csv")
    require(len(saved_pairs) == len(by_pair) == 54, "Pair count differs")
    computed_pairs = {}
    for key, rows in by_pair.items():
        off = next(r for r in rows if not r["use_cache"])
        on = next(r for r in rows if r["use_cache"])
        computed_pairs[key] = {"uncached_seconds": off["total_seconds"], "cached_seconds": on["total_seconds"],
                               "speedup": off["total_seconds"] / on["total_seconds"],
                               "token_ids_match": off["generated_token_ids"] == on["generated_token_ids"],
                               "uncached_first": off["order_within_pair"] == 0}
    require(len({(r["document_id"], int(r["prefix_tokens"]), int(r["repeat"])) for r in saved_pairs}) == 54,
            "Duplicate saved pairs")
    for row in saved_pairs:
        key = (row["document_id"], int(row["prefix_tokens"]), int(row["repeat"]))
        for name, expected in computed_pairs[key].items():
            if isinstance(expected, bool):
                require(row[name] == str(expected), f"Paired result differs: {name}")
            else:
                close(row[name], expected, f"paired {name}")

    summary = read_csv(run_dir / "summary.csv")
    require(len(summary) == 3 and {int(row["prefix_tokens"]) for row in summary} == set(lengths), "Summary coverage differs")
    for row in summary:
        length = int(row["prefix_tokens"])
        pairs = [value for key, value in computed_pairs.items() if key[1] == length]
        speedups = [p["speedup"] for p in pairs]
        expected = {"documents": 6, "pairs": 18, "median_paired_speedup": statistics.median(speedups),
                    "min_paired_speedup": min(speedups), "max_paired_speedup": max(speedups),
                    "matching_pairs": sum(p["token_ids_match"] for p in pairs),
                    "final_cache_mib": 2 * architecture["layers"] * (length + new_tokens - 1) * architecture["hidden_size"] * 4 / 2**20}
        for cached, label in ((False, "uncached"), (True, "cached")):
            selected = [r for r in records if r["prefix_tokens"] == length and r["use_cache"] == cached]
            values = [r["total_seconds"] for r in selected]
            expected.update({f"{label}_median_seconds": statistics.median(values),
                             f"{label}_q25_seconds": quantile(values, .25), f"{label}_q75_seconds": quantile(values, .75),
                             f"{label}_median_first_token_seconds": statistics.median(r["first_token_seconds"] for r in selected),
                             f"{label}_median_remaining_decode_seconds": statistics.median(r["remaining_decode_seconds"] for r in selected)})
        for name, value in expected.items():
            close(row[name], value, f"summary {length} {name}")

    checks = read_json(run_dir / "decoding_checks.json")
    require(len(checks) == 6 and {(r["prefix_tokens"], r["use_cache"]) for r in checks}
            == set(itertools.product(lengths, (False, True))), "Public generate() check coverage differs")
    require(all(r["matches_generate"] is True and r["new_tokens"] == new_tokens for r in checks), "Public generate() check failed")
    require(architecture["lm_head_max_absolute_difference"] <= 1e-5, "Architecture forward-pass check failed")
    changed_repeats = [list(key) for key, rows in by_case_mode.items()
                       if len({tuple(r["generated_token_ids"]) for r in rows}) > 1]
    mismatches = [list(key) for key, value in computed_pairs.items() if not value["token_ids_match"]]
    # Differences are measurements to report, never silently removed or relabelled.
    return {"status": "passed", "documents": len(documents), "input_cases": len(inputs),
            "measured_generations": len(records), "paired_comparisons": len(computed_pairs),
            "matching_pairs": 54 - len(mismatches), "mismatching_pair_keys": mismatches,
            "cross_repeat_changed_case_modes": changed_repeats, "public_generate_checks": len(checks),
            "source_hashes_verified": len(metadata["source_hashes"]),
            "scope": "Provenance, schedule, fixed workload, cache payload, and independently recalculated tables. Does not assess factual accuracy or independently retokenize source text."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=ROOT / "results/reference_run")
    parser.add_argument("--write", action="store_true", help="Also save validation.json inside the selected run.")
    args = parser.parse_args()
    report = validate(args.run_dir)
    text = json.dumps(report, indent=2) + "\n"
    if args.write:
        (args.run_dir / "validation.json").write_text(text, encoding="utf-8")
    print(text, end="")

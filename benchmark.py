"""Fixed-work CPU benchmark: fresh KV cache versus full-prefix recomputation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_ID = "distilbert/distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
PREFIX_LENGTHS = (64, 128, 256)
NEW_TOKENS = 32
REPEATS = 3
THREADS = 2
SEED = 20261206


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_model():
    """The optional local snapshot must contain the same pinned model files."""
    torch.set_num_threads(THREADS)
    # This setting is process-wide; a repeated notebook call need not reset it.
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise RuntimeError("Restart Python before running this benchmark: interop threads must be 1.")
    torch.manual_seed(SEED)
    source = os.environ.get("KV_MODEL_PATH", MODEL_ID)
    if source != MODEL_ID:
        manifest = json.loads((ROOT / "model_manifest.json").read_text())
        for filename, expected in manifest["files"].items():
            if sha256(Path(source) / filename) != expected:
                raise ValueError(f"Local snapshot differs from pinned model: {filename}")
    options = {"revision": MODEL_REVISION} if source == MODEL_ID else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        source, **options, dtype=torch.float32, attn_implementation="eager",
        use_safetensors=True,
    ).cpu().eval()
    return tokenizer, model


def cache_payload(cache):
    """Tensor payload only; excludes model weights, activations and allocator overhead."""
    if cache is None:
        return {"cache_bytes": 0, "cached_tokens": 0, "layer_shapes": []}
    shapes, nbytes = [], 0
    for layer in cache.layers:
        keys, values = layer.keys, layer.values
        shapes.append({"key": list(keys.shape), "value": list(values.shape), "dtype": str(keys.dtype)})
        nbytes += keys.numel() * keys.element_size() + values.numel() * values.element_size()
    return {"cache_bytes": nbytes, "cached_tokens": cache.get_seq_length(), "layer_shapes": shapes}


@torch.inference_mode()
def greedy_trial(model, prefix, use_cache, new_tokens=NEW_TOKENS):
    """Exactly N predictions, even if an EOS token is selected; fresh cache per call.

    First call processes the prefix and predicts token 1. The remaining N-1
    calls process one token with cache, or the entire accumulated sequence without it.
    Only the final position is projected into the vocabulary in both conditions.
    """
    if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] == 0 or new_tokens < 1:
        raise ValueError("Expected a single nonempty prefix and positive token count.")
    if prefix.shape[1] + new_tokens > model.config.n_positions:
        raise ValueError("Requested continuation exceeds the model context window.")
    sequence = prefix.clone()
    past = None
    started = time.perf_counter()
    for step in range(new_tokens):
        current = sequence[:, -1:] if use_cache and past is not None else sequence
        output = model(
            input_ids=current, past_key_values=past if use_cache else None,
            use_cache=use_cache, logits_to_keep=1, return_dict=True,
            output_attentions=False, output_hidden_states=False,
        )
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sequence = torch.cat((sequence, next_token), dim=1)
        past = output.past_key_values if use_cache else None
        if step == 0:
            first_finished = time.perf_counter()
    finished = time.perf_counter()
    payload = cache_payload(past)  # Outside the timed region.
    generated = sequence[0, prefix.shape[1]:].tolist()
    assert len(generated) == new_tokens
    return {
        "total_seconds": finished - started,
        "first_token_seconds": first_finished - started,
        "remaining_decode_seconds": finished - first_finished,
        "generated_token_ids": generated,
        "generated_tokens": len(generated),
        "cache_bytes": payload["cache_bytes"],
        "cached_tokens": int(payload["cached_tokens"]),
    }


@torch.inference_mode()
def inspect_model(model, tokenizer, prefix):
    positions = torch.arange(prefix.shape[1]).unsqueeze(0)
    token_embeddings = model.transformer.wte(prefix)
    position_embeddings = model.transformer.wpe(positions)
    hidden = model.transformer(prefix, use_cache=False).last_hidden_state
    manual_logits = model.lm_head(hidden[:, -1:, :])
    full_logits = model(prefix, use_cache=False, logits_to_keep=1).logits
    torch.testing.assert_close(manual_logits, full_logits, rtol=1e-5, atol=1e-5)
    probabilities = torch.softmax(full_logits[0, -1], dim=-1)
    values, ids = probabilities.topk(5)
    cached = model(prefix, use_cache=True, logits_to_keep=1).past_key_values
    payload = cache_payload(cached)
    expected_bytes = 2 * model.config.n_layer * prefix.shape[1] * model.config.n_embd * 4
    assert payload["cache_bytes"] == expected_bytes
    return {
        "architecture": type(model).__name__, "parameters": sum(p.numel() for p in model.parameters()),
        "layers": model.config.n_layer, "heads": model.config.n_head,
        "hidden_size": model.config.n_embd, "vocabulary_size": model.config.vocab_size,
        "context_limit": model.config.n_positions,
        "input_ids_shape": list(prefix.shape), "token_embeddings_shape": list(token_embeddings.shape),
        "position_embeddings_shape": list(position_embeddings.shape), "final_hidden_shape": list(hidden.shape),
        "last_position_logits_shape": list(full_logits.shape),
        "lm_head_max_absolute_difference": (manual_logits - full_logits).abs().max().item(),
        "top_next_tokens": [{"token_id": int(i), "text": tokenizer.decode([i]), "probability": float(p)} for i, p in zip(ids.tolist(), values.tolist())],
        "prefill_cache": payload,
    }


@torch.inference_mode()
def verify_loop(model, tokenizer, prefixes):
    """Independent public generate() check on one document at every prefix length."""
    checks = []
    for length, prefix in prefixes.items():
        for cached in (False, True):
            manual = greedy_trial(model, prefix, cached)
            generated = model.generate(
                prefix, attention_mask=torch.ones_like(prefix), do_sample=False,
                max_new_tokens=NEW_TOKENS, eos_token_id=None,
                pad_token_id=tokenizer.eos_token_id, use_cache=cached,
            )[0, length:].tolist()
            assert generated == manual["generated_token_ids"], "Custom decoding differs from generate()."
            checks.append({"prefix_tokens": length, "use_cache": cached, "matches_generate": True, "new_tokens": len(generated)})
    return checks


def summarize(records, output_dir):
    frame = pd.DataFrame(records)
    scalar_columns = [c for c in frame if c != "generated_token_ids"]
    frame[scalar_columns].to_csv(output_dir / "timings.csv", index=False)
    pairs = []
    for (doc, length, repeat), group in frame.groupby(["document_id", "prefix_tokens", "repeat"]):
        off = group.loc[~group.use_cache].iloc[0]
        on = group.loc[group.use_cache].iloc[0]
        pairs.append({
            "document_id": doc, "prefix_tokens": int(length), "repeat": int(repeat),
            "uncached_seconds": off.total_seconds, "cached_seconds": on.total_seconds,
            "speedup": off.total_seconds / on.total_seconds,
            "token_ids_match": off.generated_token_ids == on.generated_token_ids,
            "uncached_first": off.order_within_pair == 0,
        })
    paired = pd.DataFrame(pairs)
    paired.to_csv(output_dir / "paired_results.csv", index=False)
    summary = []
    for length in PREFIX_LENGTHS:
        pair = paired[paired.prefix_tokens == length]
        selected = frame[frame.prefix_tokens == length]
        row = {"prefix_tokens": length, "documents": selected.document_id.nunique(), "pairs": len(pair),
               "median_paired_speedup": pair.speedup.median(), "min_paired_speedup": pair.speedup.min(),
               "max_paired_speedup": pair.speedup.max(), "matching_pairs": int(pair.token_ids_match.sum())}
        for cached, label in [(False, "uncached"), (True, "cached")]:
            values = selected[selected.use_cache == cached]
            row.update({f"{label}_median_seconds": values.total_seconds.median(),
                        f"{label}_q25_seconds": values.total_seconds.quantile(.25),
                        f"{label}_q75_seconds": values.total_seconds.quantile(.75),
                        f"{label}_median_first_token_seconds": values.first_token_seconds.median(),
                        f"{label}_median_remaining_decode_seconds": values.remaining_decode_seconds.median()})
        row["final_cache_mib"] = selected[selected.use_cache].cache_bytes.iloc[0] / 2**20
        summary.append(row)
    result = pd.DataFrame(summary)
    result.to_csv(output_dir / "summary.csv", index=False)
    return result


def environment():
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")), cpu)
    versions = {p: importlib.metadata.version(p) for p in ["torch", "transformers", "huggingface-hub", "tokenizers", "numpy", "pandas", "safetensors"]}
    memory = None
    if Path("/proc/meminfo").exists():
        memory = next((line.split(":", 1)[1].strip() for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal")), None)
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "host_mem_total_reported": memory,
            "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "resource_note": "Host-reported resources may differ from shared-container entitlement; quota unavailable.",
            "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(), "versions": versions,
            "device": "cpu", "dtype": "float32", "attention": "eager", "batch_size": 1,
            "timing_clock": "time.perf_counter", "shared_host": True}


def run(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    documents = [json.loads(line) for line in (ROOT / "data" / "documents.jsonl").read_text().splitlines()]
    assert len(documents) == 6 and len({d["document_id"] for d in documents}) == 6
    provenance = json.loads((ROOT / "data" / "provenance.json").read_text())
    assert sha256(ROOT / "data" / "documents.jsonl") == provenance["sample"]["sha256"]
    tokenizer, model = load_model()
    cases = []
    for doc in documents:
        assert hashlib.sha256(doc["text"].encode("utf-8")).hexdigest() == doc["text_sha256"]
        token_ids = tokenizer.encode(doc["text"], add_special_tokens=False, truncation=True, max_length=max(PREFIX_LENGTHS))
        assert len(token_ids) >= max(PREFIX_LENGTHS)
        for length in PREFIX_LENGTHS:
            cases.append({"document_id": doc["document_id"], "prefix_tokens": length,
                          "input_token_ids": token_ids[:length]})
    dump_json(output_dir / "inputs.json", cases)
    prefixes = {case["prefix_tokens"]: torch.tensor([case["input_token_ids"]]) for case in cases[:3]}
    dump_json(output_dir / "architecture.json", inspect_model(model, tokenizer, prefixes[64]))
    dump_json(output_dir / "decoding_checks.json", verify_loop(model, tokenizer, prefixes))
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(), "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION, "prefix_lengths": list(PREFIX_LENGTHS),
                "new_tokens": NEW_TOKENS, "repeats": REPEATS, "seed": SEED,
                "warmups_per_condition_per_length": 2, "environment": environment(),
                "model_files": json.loads((ROOT / "model_manifest.json").read_text()),
                "model_loading": "verified local snapshot" if os.environ.get("KV_MODEL_PATH") else "pinned Hugging Face revision",
                "source_hashes": {p: sha256(ROOT / p) for p in ["benchmark.py", "model_manifest.json", "data/documents.jsonl", "data/provenance.json"]}}
    dump_json(output_dir / "run_metadata.json", metadata)
    # Complete each full-length warmup; do not include it in reported timings.
    for prefix in prefixes.values():
        for _ in range(2):
            for cached in (False, True):
                greedy_trial(model, prefix, cached)
    rng = random.Random(SEED)
    schedule = [(case, repeat) for case in cases for repeat in range(REPEATS)]
    rng.shuffle(schedule)
    # 27 AB and 27 BA pairs; allocation to pairs is seeded and randomized.
    orders = [False, True] * (len(schedule) // 2)
    assert len(orders) == len(schedule)
    rng.shuffle(orders)
    records = []
    with (output_dir / "generations.jsonl").open("w") as handle:
        for pair_number, ((case, repeat), first_cached) in enumerate(zip(schedule, orders)):
            prefix = torch.tensor([case["input_token_ids"]], dtype=torch.long)
            for order, cached in enumerate((first_cached, not first_cached)):
                result = greedy_trial(model, prefix, cached)
                expected_cache = 2 * model.config.n_layer * (case["prefix_tokens"] + NEW_TOKENS - 1) * model.config.n_embd * 4 if cached else 0
                assert result["cache_bytes"] == expected_cache
                record = {"pair_number": pair_number, "document_id": case["document_id"],
                          "prefix_tokens": case["prefix_tokens"], "repeat": repeat,
                          "use_cache": cached, "order_within_pair": order, **result}
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            print(f"Pair {pair_number + 1}/{len(schedule)} complete", flush=True)
    summary = summarize(records, output_dir)
    examples = []
    for case in cases:
        record = next(r for r in records if r["document_id"] == case["document_id"] and r["prefix_tokens"] == case["prefix_tokens"] and r["repeat"] == 0 and r["use_cache"])
        examples.append({"document_id": case["document_id"], "prefix_tokens": case["prefix_tokens"],
                         "prompt_text": tokenizer.decode(case["input_token_ids"]),
                         "generated_text": tokenizer.decode(record["generated_token_ids"]),
                         "note": "Model continuation, not source text or an evaluated factual answer."})
    dump_json(output_dir / "generation_examples.json", examples)
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["measured_generations"] = len(records)
    dump_json(output_dir / "run_metadata.json", metadata)
    print(summary.to_string(index=False))
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    run(args.output)

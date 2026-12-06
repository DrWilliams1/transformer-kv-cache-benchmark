"""Rebuild the six-document workload from pinned BillSum source files.

Run explicitly when auditing or replacing the bundled sample. Normal notebook
execution reads data/documents.jsonl and does not download the dataset.
This script does not load model weights or use the dataset's summaries as labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


DATASET_ID = "FiscalNote/billsum"
DATASET_REVISION = "3d8510441c06a3d9dfb32eb0d7f80151730bcc4f"
PARQUET_FILE = "data/test-00000-of-00001.parquet"
SOURCE_SHA256 = {
    "README.md": "7cc81112330cbc28a3b0c86a34900d82e57b121d96e7d791f5baf94365de5dfe",
    PARQUET_FILE: "2733cb656a2a6fbff0fc012ca50bbf159615ff6451c0adb229884bbd474780b3",
}
MODEL_ID = "distilbert/distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
TOKENIZER_FILES = (
    "config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"
)
MIN_TOKENS = 300
SAMPLE_SIZE = 6
EXPECTED_TEST_ROWS = 3269
ROOT = Path(__file__).resolve().parent


def canonical_json(value: object) -> str:
    """Stable UTF-8 serialization used for row and token-ID fingerprints."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(output_dir: Path, tokenizer_dir: Path | None = None) -> dict:
    # Optional preparation dependencies are imported only when this is invoked.
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    source_paths = {}
    for filename, expected_hash in SOURCE_SHA256.items():
        local_path = Path(hf_hub_download(
            repo_id=DATASET_ID, repo_type="dataset", revision=DATASET_REVISION,
            filename=filename,
        ))
        actual_hash = sha256_file(local_path)
        if actual_hash != expected_hash:
            raise ValueError(f"Unexpected SHA-256 for pinned source {filename}: {actual_hash}")
        source_paths[filename] = local_path

    # Download tokenizer files only; no model weights are needed to prepare data.
    pinned_tokenizer_dir = Path(snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION, allow_patterns=list(TOKENIZER_FILES),
    ))
    selected_tokenizer_dir = tokenizer_dir or pinned_tokenizer_dir
    tokenizer_hashes = {}
    for filename in TOKENIZER_FILES:
        expected_hash = sha256_file(pinned_tokenizer_dir / filename)
        actual_hash = sha256_file(selected_tokenizer_dir / filename)
        if actual_hash != expected_hash:
            raise ValueError(f"Local tokenizer differs from pinned model: {filename}")
        tokenizer_hashes[filename] = actual_hash

    tokenizer = AutoTokenizer.from_pretrained(
        selected_tokenizer_dir, local_files_only=True, use_fast=True,
        # We count whole-document tokens, then benchmark short prefixes only.
        # This does not enlarge the model's actual context window.
        model_max_length=1_000_000_000,
    )
    table = pq.read_table(source_paths[PARQUET_FILE], columns=["text", "title", "summary"])
    if table.num_rows != EXPECTED_TEST_ROWS:
        raise ValueError(f"Expected {EXPECTED_TEST_ROWS} rows, found {table.num_rows}")

    selected = []
    rows_examined = 0
    for source_row_index, row in enumerate(table.to_pylist()):
        rows_examined += 1
        if not isinstance(row["text"], str) or not row["text"].strip():
            continue
        token_ids = tokenizer.encode(row["text"], add_special_tokens=False, truncation=False)
        if len(token_ids) < MIN_TOKENS:
            continue
        selected.append({
            "document_id": f"billsum-test-{source_row_index:06d}",
            "source_row_index": source_row_index,
            "split": "test",
            "title": row["title"],
            "text": row["text"],
            "token_count": len(token_ids),
            "text_sha256": sha256_bytes(row["text"].encode("utf-8")),
            "title_sha256": sha256_bytes(row["title"].encode("utf-8")),
            # This fingerprints the complete original row, including its summary.
            # The summary itself is neither redistributed here nor evaluated.
            "source_row_sha256": sha256_bytes(canonical_json(row).encode("utf-8")),
            "token_ids_sha256": sha256_bytes(canonical_json(token_ids).encode("utf-8")),
        })
        if len(selected) == SAMPLE_SIZE:
            break
    if len(selected) != SAMPLE_SIZE:
        raise ValueError(f"Only {len(selected)} eligible source documents were found")

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = output_dir / "documents.jsonl"
    sample_path.write_bytes(("\n".join(canonical_json(row) for row in selected) + "\n").encode("utf-8"))
    provenance = {
        "schema_version": 1,
        "dataset": {
            "repository": DATASET_ID,
            "revision": DATASET_REVISION,
            "split": "test",
            "source_rows": EXPECTED_TEST_ROWS,
            "dataset_url": f"https://huggingface.co/datasets/{DATASET_ID}/tree/{DATASET_REVISION}",
            "original_project_url": "https://github.com/FiscalNote/BillSum",
            "paper_url": "https://aclanthology.org/D19-5406/",
            "citation": "Anastassia Kornilova and Vladimir Eidelman. 2019. BillSum: A Corpus for Automatic Summarization of US Legislation. Proceedings of the 2nd Workshop on New Frontiers in Summarization, pages 48–56.",
            "license": "CC0-1.0",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "license_basis": "The pinned dataset card lists cc0-1.0 and identifies the US bills as collected from GovInfo under CC0-1.0. Only the US test split is used; ca_test is excluded.",
            "files": {
                filename: {
                    "sha256": file_hash,
                    "url": f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/{filename}",
                }
                for filename, file_hash in SOURCE_SHA256.items()
            },
        },
        "selection": {
            "rule": "First six rows in physical test-parquet order with at least 300 tokenizer tokens; no text normalization or outcome-based selection.",
            "sample_size": SAMPLE_SIZE,
            "minimum_tokens": MIN_TOKENS,
            "rows_examined": rows_examined,
            "source_row_indices": [row["source_row_index"] for row in selected],
            "row_index_base": 0,
            "source_row_sha256_fields": ["summary", "text", "title"],
            "hash_serialization": "UTF-8 JSON, sorted keys, ensure_ascii=False, separators=(',', ':'); text/title hashes use unchanged UTF-8 strings.",
        },
        "tokenizer": {
            "repository": MODEL_ID,
            "revision": MODEL_REVISION,
            "class": type(tokenizer).__name__,
            "add_special_tokens": False,
            "truncation": False,
            "source_files_sha256": tokenizer_hashes,
        },
        "workload": {
            "purpose": "Fixed-length text continuation for inference latency and cache-storage measurement.",
            "summaries_used_as_targets": False,
            "data_role": "Workload sample only; not a supervised training or accuracy evaluation split.",
            "representativeness": "Six deterministic historical legislative documents are a convenience workload, not representative of all business documents or user prompts.",
        },
        "sample": {"filename": sample_path.name, "sha256": sha256_file(sample_path), "documents": len(selected)},
        "preparation_versions": {name: version(name) for name in ("transformers", "tokenizers", "pyarrow", "huggingface_hub")},
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--tokenizer-dir", type=Path, help="Optional local tokenizer; files must match the pinned checkpoint.")
    args = parser.parse_args()
    result = prepare(args.output_dir, args.tokenizer_dir)
    print(json.dumps({"sample": result["sample"], "selection": result["selection"]}, indent=2))

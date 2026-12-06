# BillSum text-continuation workload

`documents.jsonl` contains six real US Congressional bill texts from the
BillSum **test** split. The complete text and title of each selected row are kept
unchanged. These historical documents supply realistic text for a latency and
cache-storage experiment; they are not legal guidance or current policy.

Selection is the first six rows in the pinned parquet file with at least 300
DistilGPT2 tokenizer tokens, without special tokens or truncation. The benchmark
uses token prefixes of these documents. Their reference summaries are not used
as targets, and no summarization-quality result is implied.

The dataset card identifies the US source material as CC0-1.0. This sample uses
the US `test` split only, not the California split. Citation: Anastassia Kornilova
and Vladimir Eidelman (2019), *BillSum: A Corpus for Automatic Summarization of US
Legislation*, pages 48–56. [Paper](https://aclanthology.org/D19-5406/).

`provenance.json` records the exact source revision, URLs, license basis, source
file hashes, tokenizer revision and hashes, selection rule, and sample hash.
Each JSONL record contains `document_id`, zero-based `source_row_index`, `split`,
`title`, `text`, `token_count`, and SHA-256 hashes for the text, title, original
source row, and full token-ID sequence. The original-row hash includes the
upstream summary only to fingerprint the complete source row; that summary is
not included in this sample.

To audit reconstruction, run `python prepare_data.py` from the project folder
after installing the project dependencies. It downloads the pinned test parquet
and tokenizer files, verifies their hashes, and reconstructs both data files.
It does not download model weights. The normal notebook uses the bundled sample
and does not need to download or process the full dataset.

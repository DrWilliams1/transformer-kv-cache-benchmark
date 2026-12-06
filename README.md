# Transformer KV Cache Benchmark

How much generation time does a key-value cache save, and how much tensor storage does it require as the input grows?

This project answers that question with **real U.S. legislative text**, a small open language model, and a controlled CPU experiment. It also follows one document prefix through token IDs, embeddings, transformer hidden states, and next-token logits. The executed notebook includes the measured results; reading it on GitHub requires no account, API key, GPU, or model download.

**[Open the executed notebook](Transformer_KV_Cache_Benchmark.ipynb)** · [Detailed results](RESULTS.md) · [Dataset provenance](data/provenance.json)

## Measured result

On the recorded shared CPU, caching reduced the time to generate 32 tokens by a **median paired factor of 3.23× to 7.22×**, depending on input length. All **54 of 54 paired trials** produced identical token IDs. The final key/value tensor payload ranged from **3.34 to 10.09 MiB**.

| Input tokens | Cache off, median seconds | Cache on, median seconds | Median paired speedup | Final KV payload, MiB | Matching pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.101 | 0.609 | 3.23× | 3.340 | 18/18 |
| 128 | 2.774 | 0.627 | 4.39× | 5.590 | 18/18 |
| 256 | 6.569 | 0.856 | 7.22× | 10.090 | 18/18 |

![Measured latency and cache storage](results/benchmark_overview.png)

The comparison holds generated length constant at 32 tokens. Token agreement checks whether the two implementations produce the same continuation; it does not measure factual correctness or summarization quality.

## Real data and model

The workload contains the first six eligible documents from the pinned **BillSum U.S. test split**, with at least 300 DistilGPT2 tokens per document. The full selected text and titles are bundled, unchanged, in [data/documents.jsonl](data/documents.jsonl). The source card identifies these U.S. bills as CC0-1.0. These are historical bills used as text inputs, not a statement of current law.

The experiment takes the first 64, 128, and 256 tokens of each document. Dataset summaries are not targets, no training is performed, and no documents are selected based on model output. [Data notes](data/README.md) explain the selection and reconstruction procedure.

| Component | Fixed choice |
| --- | --- |
| Dataset | `FiscalNote/billsum`, U.S. `test` split |
| Dataset revision | `3d8510441c06a3d9dfb32eb0d7f80151730bcc4f` |
| Model | `distilbert/distilgpt2`, approximately 82 million parameters |
| Model revision | `2290a62682d06624634c1f46a6ad5be0f47f38aa` |
| Execution | CPU, float32, eager attention, batch size 1 |
| Parallelism | 2 PyTorch compute threads, 1 interop thread |
| Decoding | Greedy, exactly 32 new tokens; EOS does not stop this fixed-work benchmark |
| Cases | 6 documents × 3 input lengths × 2 cache conditions × 3 repeats = 108 measured generations |

DistilGPT2 is a continuation model. Its generated text is not presented as a useful legal response or a production document assistant.

## Experiment design

Each paired trial runs the same prefix with caching enabled and disabled. Pair order is shuffled with a fixed seed; 27 pairs run uncached first and 27 run cached first. Both conditions receive two complete warmups at each input length. Every generation starts with a fresh cache.

Both conditions use `logits_to_keep=1`, so the vocabulary projection runs only for the last position. In the cached condition, the first model call processes the prefix and subsequent calls process one newly generated token. Without a cache, each call processes the growing full sequence. The same model weights, precision, attention implementation, and greedy selection apply to both.

The timer includes model calls and the Python decoding loop. It excludes model loading, downloads, tokenization, text decoding, architecture inspection, disk writes, and cache-payload accounting. First-token time is measured within that loop; it is not an end-to-end application response time.

The saved evidence includes every measured generation and token ID, paired results, aggregate statistics, model structure, environment details, and input/source hashes. No timing observations are removed. A separate check compares the custom loop with Transformers `generate()` on one document at every tested length and cache condition.

## What the memory number means

The reported cache size is the sum of the actual key and value tensor payloads. For this float32 model with ordinary multihead attention:

`cache bytes = 2 × 6 layers × 1 batch × cached tokens × 768 hidden dimensions × 4 bytes`

After 32 next-token predictions, the cache contains `prefix length + 31` tokens: the final predicted token has not yet been passed through the model. This is **not total process RAM or peak serving memory**. Model weights, temporary activations, allocator overhead, and application state require additional memory.

## Business application

A team building document search or drafting tools can use this experiment as a template for deciding how to meet a response-time target within a memory budget. It separates time to the first token from the remaining decoding time and checks the storage added by caching.

Before making a deployment decision, repeat the measurements on the intended model, hardware, document lengths, and concurrent workload. Add service overhead and a separate answer-quality evaluation. This project demonstrates a measurement method; it does not estimate production capacity or monetary savings.

## Run locally

Use Python 3.12. Clone or download the **complete repository**, including `benchmark.py`, `data/`, and `results/`; the notebook depends on those files.

Windows PowerShell:

```powershell
git clone https://github.com/DrWilliams1/transformer-kv-cache-benchmark.git
cd transformer-kv-cache-benchmark
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install jupyterlab
.venv\Scripts\python -m jupyter lab Transformer_KV_Cache_Benchmark.ipynb
```

On Linux, create the environment with `python3.12 -m venv .venv` and replace `.venv\Scripts\python` with `.venv/bin/python`.

The notebook defaults to `RUN_BENCHMARK = False` and reviews the committed reference evidence. Set it to `True` to run a fresh experiment, or use the command below. A new run loads the pinned model, downloading approximately 330 MB of weights on first use; it requires internet access for that initial download. No paid service is used. Runtime depends on the CPU and other work on the machine.

```powershell
.venv\Scripts\python benchmark.py
```

New benchmark runs go to a new timestamped folder under `runs/`. To choose a folder, pass `--output runs/my_run`; it must not already exist. The committed `results/reference_run/` is preserved.

To check a run's saved evidence or reconstruct the real-data sample in a separate folder:

```powershell
.venv\Scripts\python validate_results.py results/reference_run
.venv\Scripts\python prepare_data.py --output-dir runs/rebuilt_data
```

The preparation command downloads the test parquet and tokenizer files, verifies their hashes, and writes a reconstructed sample and provenance under `runs/rebuilt_data/`. It does not download model weights or replace the committed evidence. The sample bytes should match the bundled file; preparation-version metadata can differ across environments.

To summarize a fresh run and save its chart:

```powershell
.venv\Scripts\python report.py --results runs/my_run --figure runs/my_run/benchmark_overview.png
```

## Use Google Colab

Choose a CPU runtime. Open the notebook from this repository using **File → Open notebook → GitHub**. Before its project cells, run this setup cell to make the complete repository available:

```python
from pathlib import Path
import os
import subprocess
import sys

project = Path('/content/transformer-kv-cache-benchmark')
if not project.exists():
    subprocess.check_call([
        'git', 'clone',
        'https://github.com/DrWilliams1/transformer-kv-cache-benchmark.git',
        str(project),
    ])
os.chdir(project)
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install',
    'torch==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cpu',
])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
```

If Colab asks for a runtime restart after installation, restart it, then rerun the directory setup before continuing. The reference measurements were made in the recorded Python 3.12 environment, not in Colab; a Colab rerun produces a separate result on different hardware.

## Repository guide

| File | Purpose |
| --- | --- |
| `Transformer_KV_Cache_Benchmark.ipynb` | Executed walkthrough of real data, architecture, timings, and trade-offs |
| `benchmark.py` | Fixed-work decoding, timed experiment, and checks |
| `report.py` | Rebuild tables and the chart from saved measurements |
| `validate_results.py` | Check saved evidence, decoding agreement, and cache accounting |
| `prepare_data.py` | Reconstruct the sample from pinned sources |
| `model_manifest.json` | Expected hashes for the pinned model and tokenizer files |
| `data/` | Six real documents and provenance |
| `results/reference_run/` | Raw and summarized reference evidence |
| `RESULTS.md` | Measured findings and their limits |
| `requirements.txt` | Pinned packages for the experiment |

## Limitations and sources

Six deterministic historical documents are a small convenience workload. Repeated timings measure variability on those same documents; they do not create additional independent documents. The host is shared, so other activity can affect latency. Findings apply to this checkpoint, CPU execution, precision, batch size, context range, and implementation. They do not establish factual accuracy, production throughput, performance on a GPU, or behavior of a larger model.

Conceptual starting point: Chapter 3, “Looking Inside Transformer LLMs,” in *Hands-On Large Language Models* by Jay Alammar and Maarten Grootendorst. This repository adds its own real-data workload, controlled experiment, implementation checks, and measured evidence.

- [BillSum dataset and license information](https://huggingface.co/datasets/FiscalNote/billsum)
- [BillSum paper — Kornilova and Eidelman, 2019](https://aclanthology.org/D19-5406/)
- [DistilGPT2 model card](https://huggingface.co/distilbert/distilgpt2)
- [Transformers caching explanation, version 4.57.1](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)

Project code is MIT licensed. Dataset and model terms remain separate: the selected U.S. BillSum text is CC0-1.0 according to its source card; DistilGPT2 is distributed under Apache-2.0. Model weights are downloaded from the pinned upstream repository and are not included here.

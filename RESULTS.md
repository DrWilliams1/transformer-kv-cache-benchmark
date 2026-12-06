# Measured results

On the recorded shared CPU, caching reduced the time to generate 32 tokens by a **median paired factor of 3.23× to 7.22×**, depending on input length. All **54 of 54 paired trials** produced identical token IDs. The final key/value tensor payload ranged from **3.34 to 10.09 MiB**.

| Input tokens | Cache off, median seconds | Cache on, median seconds | Median paired speedup | Final KV payload, MiB | Matching pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.101 | 0.609 | 3.23× | 3.340 | 18/18 |
| 128 | 2.774 | 0.627 | 4.39× | 5.590 | 18/18 |
| 256 | 6.569 | 0.856 | 7.22× | 10.090 | 18/18 |

These are measurements for DistilGPT2 on six real BillSum documents, with three repeats of each cache condition at each input length. Each latency median uses 18 observations. Each speedup is the median of 18 **paired ratios** (`uncached_seconds / cached_seconds`); it need not equal the ratio of the two latency medians.

![Latency and cache storage](results/benchmark_overview.png)

## What changed as the context grew

Median cached generation time rose from 0.609 seconds at 64 input tokens to 0.856 seconds at 256 input tokens. Median uncached generation time rose from 2.101 to 6.569 seconds. In this workload, the relative benefit of reusing prior key/value tensors increased with prefix length.

Both conditions process the full prefix for their first prediction. The main difference appears in the remaining predictions: the cached model processes one new token at each step; the uncached model reprocesses the growing sequence.

| Input tokens | Condition | Median first token, seconds | Median remaining 31 predictions, seconds |
| ---: | --- | ---: | ---: |
| 64 | Cache off | 0.054 | 2.015 |
| 64 | Cache on | 0.051 | 0.560 |
| 128 | Cache off | 0.077 | 2.695 |
| 128 | Cache on | 0.073 | 0.552 |
| 256 | Cache off | 0.221 | 6.361 |
| 256 | Cache on | 0.258 | 0.602 |

These phase medians are computed separately and need not sum to the total latency median. First-token time excludes tokenization, model loading, network calls, and application overhead. Caching did not consistently improve the first-token phase; at 256 input tokens its median first-token time was slightly higher in this run.

## Timing variability

| Input tokens | Cache-off latency, interquartile range (seconds) | Cache-on latency, interquartile range (seconds) | Paired speedup range |
| ---: | ---: | ---: | ---: |
| 64 | 1.882–2.840 | 0.593–0.854 | 2.04×–4.91× |
| 128 | 2.686–2.854 | 0.604–0.652 | 3.77×–7.26× |
| 256 | 5.973–8.467 | 0.781–1.255 | 5.15×–12.71× |

The range and interquartile intervals describe observed timings, not confidence intervals. All measured observations are retained. Three repeats on the same document provide timing repeats, not three independent documents. The shared host may introduce scheduling and resource variability.

## Storage accounting

The float32 key/value payload is `2 × 6 layers × 1 batch × cached_tokens × 768 hidden dimensions × 4 bytes`. Actual tensor sizes matched that calculation for every measured cached generation.

| Input tokens | Tokens stored after 32 predictions | Final key/value tensor payload |
| ---: | ---: | ---: |
| 64 | 95 | 3.340 MiB |
| 128 | 159 | 5.590 MiB |
| 256 | 287 | 10.090 MiB |

The final generated token is not forwarded through the model, so it is not yet in the cache. Uncached trials retain no key/value cache between predictions, but they still require memory for model weights and temporary computations. These payload values are **not total RAM, peak memory, or complete serving capacity**.

## Checks and architecture probe

- All 108 measured generations produced exactly 32 tokens, including any EOS token selected before the fixed workload ended.
- All 54 cache-on/cache-off pairs produced exactly the same token IDs. Repeats of each case and cache condition were also consistent.
- All 6 comparisons between the custom greedy loop and Transformers `generate()` matched, covering the first document at three prefix lengths and both cache conditions.
- The recorded model has 81,912,576 parameters, 6 decoder layers, 12 attention heads, a 768-dimensional hidden state, and a 50,257-token vocabulary.
- The independent transformer-plus-language-model-head calculation matched the full model's last-position logits with maximum absolute difference 0.0 in the architecture probe.

The probe's 64-token input has shape `[1, 64]`; token embeddings, position embeddings, and final hidden states have shape `[1, 64, 768]`. The retained last-position logits have shape `[1, 1, 50257]`. A next-token distribution describes the model's continuation probabilities. It is not an explanation of reasoning or a measure of factual confidence.

## Recorded environment and protocol

The run used Python 3.12.16, PyTorch 2.6.0+cpu, and Transformers 4.57.6 on a shared **Intel Xeon Platinum 8573C** CPU host. Execution used float32, eager attention, batch size one, two PyTorch compute threads, and one interop thread. Host-reported CPU and memory figures do not establish a dedicated resource entitlement.

The conditions share the same pinned model weights and tokenizer, use `logits_to_keep=1`, and run with evaluation mode and inference mode enabled. Each generation begins with a fresh cache. Two complete warmups per cache condition and input length precede measurement. The seeded schedule balances 27 uncached-first and 27 cached-first pairs. Architecture inspection, checks, and warmups are excluded from the 108 measured generations.

Full timestamps, dependency versions, model hashes, and source hashes are in [run_metadata.json](results/reference_run/run_metadata.json). The real document selection and licensing are recorded in [data/provenance.json](data/provenance.json).

## Practical interpretation

For this model and workload, caching provides a clear latency benefit in exchange for additional retained tensors. A document-tool team can reproduce the method on its intended model and hardware to compare response-time targets with memory constraints.

This experiment does not evaluate the usefulness or accuracy of generated text. Six historical bill prefixes do not represent all business documents. The result does not establish performance on GPUs, longer contexts, large models, concurrent serving, or production systems. It does not demonstrate monetary savings. Those decisions require measurements on the intended service plus a separate quality evaluation.

## Evidence files

| File | Evidence |
| --- | --- |
| [summary.csv](results/reference_run/summary.csv) | Per-length medians, quartiles, speedups, agreement, and payload |
| [timings.csv](results/reference_run/timings.csv) | Every scalar timing record |
| [generations.jsonl](results/reference_run/generations.jsonl) | Every measured record, including generated token IDs |
| [paired_results.csv](results/reference_run/paired_results.csv) | All 54 paired ratios and token-agreement checks |
| [inputs.json](results/reference_run/inputs.json) | Exact token IDs for all 18 input cases |
| [architecture.json](results/reference_run/architecture.json) | Model dimensions, next-token probabilities, and cache tensor shapes |
| [decoding_checks.json](results/reference_run/decoding_checks.json) | Custom-loop comparisons against `generate()` |
| [run_metadata.json](results/reference_run/run_metadata.json) | Environment, protocol, pinned model identity, and source hashes |

Run `python validate_results.py results/reference_run` to check the saved evidence without loading a model. See the [README](README.md) for a fresh benchmark run.

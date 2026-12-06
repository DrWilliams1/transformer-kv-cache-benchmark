"""Recreate compact tables and figures from saved measurements; no model download."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_results(folder):
    folder = Path(folder)
    return {
        "summary": pd.read_csv(folder / "summary.csv"),
        "timings": pd.read_csv(folder / "timings.csv"),
        "pairs": pd.read_csv(folder / "paired_results.csv"),
        "metadata": json.loads((folder / "run_metadata.json").read_text()),
        "architecture": json.loads((folder / "architecture.json").read_text()),
        "examples": json.loads((folder / "generation_examples.json").read_text()),
    }


def headline_table(results):
    summary = results["summary"]
    return pd.DataFrame({
        "Prefix tokens": summary.prefix_tokens,
        "Cache off (s)": summary.uncached_median_seconds.round(3),
        "Cache on (s)": summary.cached_median_seconds.round(3),
        "Paired speedup (×)": summary.median_paired_speedup.round(2),
        "Final KV payload (MiB)": summary.final_cache_mib.round(3),
        "Matching pairs": summary.matching_pairs.astype(str) + "/" + summary.pairs.astype(str),
    })


def make_figure(results):
    summary, pairs = results["summary"], results["pairs"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), constrained_layout=True)
    colors = {"uncached": "#cf5b33", "cached": "#176b87"}
    x = np.arange(len(summary))
    for label, title, shift in [("uncached", "Cache off", -.05), ("cached", "Cache on", .05)]:
        median = summary[f"{label}_median_seconds"].to_numpy()
        lower = summary[f"{label}_q25_seconds"].to_numpy()
        upper = summary[f"{label}_q75_seconds"].to_numpy()
        axes[0].errorbar(x + shift, median, yerr=[median - lower, upper - median],
                         fmt="o-", capsize=4, linewidth=2, color=colors[label], label=title)
    axes[0].set(title="Generation latency", ylabel="Seconds for 32 new tokens")
    axes[0].legend(frameon=False)
    axes[0].set_ylim(bottom=0)
    # One dot per document: median of its three paired timing ratios.
    for i, length in enumerate(summary.prefix_tokens):
        per_document = pairs[pairs.prefix_tokens == length].groupby("document_id").speedup.median()
        offsets = np.linspace(-.12, .12, len(per_document))
        axes[1].scatter(i + offsets, per_document, color="#176b87", alpha=.8, s=40)
        median = summary.iloc[i].median_paired_speedup
        axes[1].plot([i-.22, i+.22], [median, median], color="#183153", linewidth=3)
    axes[1].axhline(1, color="#8a939d", linestyle="--", linewidth=1)
    axes[1].set(title="Paired latency improvement", ylabel="Cache-off / cache-on time (×)")
    axes[1].set_ylim(bottom=0)
    axes[2].bar(x, summary.final_cache_mib, color="#176b87", width=.55)
    for i, size in enumerate(summary.final_cache_mib):
        axes[2].text(i, size+.15, f"{size:.2f}", ha="center", fontsize=11)
    axes[2].set(title="Final KV cache storage", ylabel="Tensor payload (MiB)")
    axes[2].set_ylim(0, summary.final_cache_mib.max()*1.22)
    for ax in axes:
        ax.set_xticks(x, summary.prefix_tokens)
        ax.set_xlabel("Input prefix tokens")
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Transformer caching on real legislative text", fontsize=19, fontweight="bold", color="#183153")
    return fig


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results" / "reference_run")
    parser.add_argument("--figure", type=Path, default=Path(__file__).parent / "results" / "benchmark_overview.png")
    args = parser.parse_args()
    results = read_results(args.results)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig = make_figure(results)
    fig.savefig(args.figure, dpi=180, bbox_inches="tight")
    print(headline_table(results).to_string(index=False))

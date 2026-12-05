"""Create measurement tables, charts and a deterministic sample for error analysis."""

import argparse
import csv
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import read_jsonl, sha256, write_json


def export(path, rows):
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fields)
            writer.writeheader()
            writer.writerows(rows)


def get_rankings(path, section):
    return {row["query_id"]: row for row in read_jsonl(path / section["path"] / "rankings.jsonl")}


def same_experiment(first, second):
    return all(first[key] == second[key] for key in
               ("docs_sha256", "queries_sha256", "threads", "repeats", "warmup_queries", "top_k", "platform"))


def paired_analysis(bm25, flat, queries, output):
    if bm25.keys() != flat.keys() or bm25.keys() != queries.keys():
        raise ValueError("Each method must have one row for each query.")
    rng = np.random.default_rng(42)
    deltas = np.array([flat[q]["ndcg10"] - bm25[q]["ndcg10"] for q in sorted(queries)])
    means = [rng.choice(deltas, size=len(deltas), replace=True).mean() for _ in range(2000)]
    write_json(output / "quality_delta.json", {
        "flat_minus_bm25_ndcg10": float(deltas.mean()),
        "paired_percentile_bootstrap_95_ci": np.quantile(means, [0.025, 0.975]).tolist(),
        "query_count": len(queries), "bootstrap_draws": 2000, "seed": 42,
    })

    groups = {}
    for query_id in sorted(queries):
        first, second = bm25[query_id], flat[query_id]
        if not first["hit3"] and not second["hit3"]:
            group = "both_miss_at_3"
        elif first["hit3"] and not second["hit3"]:
            group = "bm25_only_hit_at_3"
        elif second["hit3"] and not first["hit3"]:
            group = "flat_only_hit_at_3"
        else:
            group = "both_hit_at_3"
        groups.setdefault(group, []).append({
            "group": group, "query_id": query_id, "question": queries[query_id]["text"],
            "gold_ids": " ".join(queries[query_id]["gold"]),
            "bm25_top3": " ".join(first["doc_ids"][:3]),
            "flat_top3": " ".join(second["doc_ids"][:3]),
            "manual_observation": "",
        })
    randomizer = random.Random(2026)
    rows = [row for name in sorted(groups) for row in randomizer.sample(groups[name], min(4, len(groups[name])))]
    export(output / "error_cases.csv", rows)
    write_json(output / "case_counts.json", {name: len(rows) for name, rows in groups.items()})


def charts(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.ravel()
    for method, label in (("bm25", "BM25"), ("flat", "Dense Flat")):
        points = sorted((row for row in rows if row["method"] == method), key=lambda row: row["documents"])
        if not points:
            continue
        values = [row["documents"] for row in points]
        metrics = (
            [row["retrieval_ms_p95"] for row in points],
            [row["index_build_s"] + row.get("corpus_encode_s", row.get("corpus_tokenize_s", 0))
             for row in points],
            [row["index_bytes"] / 2**20 for row in points],
            [row["build_peak_process_rss_kib"] / 1024 for row in points],
        )
        for ax, metric in zip(axes, metrics):
            ax.plot(values, metric, ".-", label=label)
    for ax, title, unit in zip(axes, ["Query latency (p95)", "Corpus preparation + index build",
                                "Index size", "Peak process RAM during build"],
                               ["Milliseconds", "Seconds", "MiB", "MiB"]):
        ax.set(title=title, xlabel="Indexed documents", ylabel=unit)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "scaling.png", dpi=180)
    plt.close(fig)

    approx = sorted((row for row in rows if row["method"] == "hnsw" and "exact_neighbor_overlap_at10" in row),
                    key=lambda row: row["ef_search"])
    if approx:
        fig, ax = plt.subplots(figsize=(7, 4))
        for row in approx:
            x = row["search_ms_p95"]
            y = row["exact_neighbor_overlap_at10"]
            ax.scatter(x, y)
            ax.annotate(f"ef={row['ef_search']}", (x, y), xytext=(5, 5), textcoords="offset points")
        ax.set(xlabel="Index search p95 (ms)", ylabel="Top-10 overlap with Flat", ylim=(0, 1.07),
               title="HNSW search trade-off")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / "hnsw.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    results = {}
    for manifest in sorted(args.root.rglob("benchmark.json")):
        item = json.loads(manifest.read_text())
        key = (item["documents"], item["method"])
        if key in results:
            raise ValueError(f"Multiple outputs for {key}. Keep a single planned run for each configuration.")
        results[key] = (manifest.parent, item)
    if not results:
        raise ValueError(f"No measurements under {args.root}")
    queries_file = args.root / "queries.jsonl"
    query_hash = sha256(queries_file)
    queries = {row["id"]: row for row in read_jsonl(queries_file)}
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for (size, method), (path, item) in sorted(results.items()):
        if item["queries_sha256"] != query_hash:
            raise ValueError(f"{path} used a different set of queries.")
        for section in item["results"]:
            entry = {key: value for key, value in item.items() if isinstance(value, (float, int, str))}
            entry.update(section)
            if method == "hnsw" and (size, "flat") in results:
                flat_path, flat = results[(size, "flat")]
                if not same_experiment(item, flat) or item["encoder"] != flat["encoder"]:
                    raise ValueError("HNSW and Flat conditions differ.")
                reference = get_rankings(flat_path, flat["results"][0])
                approximate = get_rankings(path, section)
                if reference.keys() != approximate.keys():
                    raise ValueError("Each index must rank the same queries.")
                overlap = [len(set(row["doc_ids"]) & set(approximate[query_id]["doc_ids"])) / len(row["doc_ids"])
                           for query_id, row in reference.items()]
                entry["exact_neighbor_overlap_at10"] = float(np.mean(overlap))
                entry["ndcg10_minus_flat"] = section["ndcg10"] - flat["results"][0]["ndcg10"]
            rows.append(entry)
    sizes = sorted(size for size, method in results if method == "bm25" and (size, "flat") in results)
    for size in sizes:
        _, first = results[(size, "bm25")]
        _, second = results[(size, "flat")]
        if not same_experiment(first, second):
            raise ValueError(f"BM25 and Flat conditions differ at n={size}.")
    if sizes:
        size = sizes[-1]
        first_path, first = results[(size, "bm25")]
        second_path, second = results[(size, "flat")]
        paired_analysis(get_rankings(first_path, first["results"][0]),
                        get_rankings(second_path, second["results"][0]), queries, args.out)
        export(args.out / "quality_largest.csv", [row for row in rows if row["documents"] == size])
    export(args.out / "measurements.csv", rows)
    charts(rows, args.out)
    print(f"Wrote analysis to {args.out}")


if __name__ == "__main__":
    main()

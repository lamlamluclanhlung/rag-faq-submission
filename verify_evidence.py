"""Verify the submitted rankings and timings, then compute supplemental analyses."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

import numpy as np

from bench import measured_summary, percentile, score_ranking
from data import length_bin, QUERY_LENGTH_BOUNDS, read_jsonl, sha256, write_json, write_jsonl


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_run(path, queries, query_hash, doc_ids, doc_hash):
    config = read_json(path / "benchmark.json")
    label = str(path)
    require(config["queries"] == len(queries) and config["queries_sha256"] == query_hash, f"Queries: {label}")
    require(config["documents"] == len(doc_ids) and config["docs_sha256"] == doc_hash, f"Corpus: {label}")
    expected_timing = {(qid, r) for qid in queries for r in range(1, config["repeats"] + 1)}
    result = {}
    for summary in config["results"]:
        run = path / summary["path"]
        rankings = list(read_jsonl(run / "rankings.jsonl"))
        require(len(rankings) == len(queries) and {row["query_id"] for row in rankings} == queries.keys(),
                f"Ranking coverage: {run}")
        for row in rankings:
            ranked = row["doc_ids"]
            require(len(ranked) <= config["top_k"] and len(ranked) == len(set(ranked)) == len(row["scores"])
                    and set(ranked) <= doc_ids, f"Ranking structure: {run}")
            ndcg, hit = score_ranking(ranked, queries[row["query_id"]]["gold"])
            require(math.isclose(ndcg, row["ndcg10"], abs_tol=1e-12) and hit == row["hit3"],
                    f"Query metrics: {run}")
        timing = list(read_jsonl(run / "latency.jsonl"))
        require(len(timing) == len(expected_timing)
                and {(row["query_id"], row["repeat"]) for row in timing} == expected_timing,
                f"Timing coverage: {run}")
        for row in timing:
            require(min(row["prepare_ms"], row["search_ms"]) >= 0
                    and math.isclose(row["prepare_ms"] + row["search_ms"], row["retrieval_ms"], abs_tol=1e-8),
                    f"Stage timing addition: {run}")
        for key, value in measured_summary(timing, rankings).items():
            require(math.isclose(value, summary[key], abs_tol=1e-12), f"Summary field {key}: {run}")
        result[summary["ef_search"]] = ({row["query_id"]: row for row in rankings}, timing, summary)
    return config, result


def bootstrap(values):
    rng = np.random.default_rng(42)
    data = np.asarray(values, dtype=float)
    means = [rng.choice(data, size=len(data), replace=True).mean() for _ in range(2000)]
    return {"delta": float(data.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def fusion(first, second):
    scores = defaultdict(float)
    for result in (first, second):
        for rank, doc_id in enumerate(result["doc_ids"], 1):
            scores[doc_id] += 1 / (60 + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))[:10]


def summarize(root, supplemental, output):
    query_path = root / "queries.jsonl"
    queries = {row["id"]: row for row in read_jsonl(query_path)}
    query_ids = sorted(queries)
    query_hash = sha256(query_path)
    manifest = read_json(root / "data_profile.json")
    query_total = len(queries)
    require(query_total == manifest["sample_query_count"], "Query count")
    require(Counter(length_bin(q["text"], QUERY_LENGTH_BOUNDS) for q in queries.values())
            == {int(key): value for key, value in manifest["query_length_bins"].items()}, "Query strata")
    gold = {doc for q in queries.values() for doc in q["gold"]}
    require(all(len(q["gold"]) == 1 for q in queries.values()), "Expected one judged positive per query")
    historical = {}
    smaller = set()
    configs = []
    for subset in manifest["subsets"]:
        folder = root / subset["folder"]
        ordered = (folder / "doc-ids.txt").read_text().splitlines()
        ids = set(ordered)
        require(len(ids) == len(ordered) == subset["size"] and smaller <= ids and gold <= ids,
                f"Document membership: {folder}")
        smaller = ids
        for method in ("bm25", "flat", "hnsw"):
            if not (folder / method / "benchmark.json").is_file():
                continue
            config, results = verified_run(folder / method, queries, query_hash, ids, subset["sha256"])
            historical[(subset["size"], method)] = results
            configs.append(config)
    dense = historical[(50000, "flat")][None][0]
    sparse = historical[(50000, "bm25")][None][0]
    paired = {key: bootstrap([dense[q][key] - sparse[q][key] for q in query_ids])
              for key in ("ndcg10", "hit3")}
    hits = Counter((sparse[q]["hit3"], dense[q]["hit3"]) for q in query_ids)
    fused = []
    for q in query_ids:
        result = fusion(sparse[q], dense[q])
        ndcg, hit = score_ranking(result, queries[q]["gold"])
        fused.append({"query_id": q, "doc_ids": result, "ndcg10": ndcg, "hit3": hit})
    rrf = {key: statistics.mean(row[key] for row in fused) for key in ("ndcg10", "hit3")}
    rrf["oracle_union_hit3"] = 1 - hits[0, 0] / query_total
    rrf["oracle_union_hit10"] = statistics.mean(any(g in (set(dense[q]["doc_ids"]) | set(sparse[q]["doc_ids"]))
                                                    for g in queries[q]["gold"]) for q in query_ids)
    stages = historical[(50000, "flat")][None][1]
    hnsw = {}
    for ef, (ranks, timing, _) in historical[(50000, "hnsw")].items():
        hnsw[ef] = {
            "overlap10": statistics.mean(len(set(dense[q]["doc_ids"]) & set(ranks[q]["doc_ids"])) / 10
                                          for q in query_ids),
            "ndcg10_vs_flat": bootstrap([ranks[q]["ndcg10"] - dense[q]["ndcg10"] for q in query_ids]),
            "prepare_p95_by_repeat": [percentile([row["prepare_ms"] for row in timing if row["repeat"] == repeat], 0.95)
                                      for repeat in (1, 2, 3)],
        }

    extension = []
    smanifest = read_json(supplemental / "data_profile.json")
    require(smanifest["raw_files"] == manifest["raw_files"], "Supplemental raw dataset hashes")
    smaller = set()
    for subset in smanifest["subsets"]:
        folder = supplemental / subset["folder"]
        ordered = (folder / "doc-ids.txt").read_text().splitlines()
        ids = set(ordered)
        require(len(ids) == len(ordered) == subset["size"] and smaller <= ids and gold <= ids,
                f"Supplemental membership: {folder}")
        if subset["size"] < smanifest["usable_documents"]:
            require(ordered == (root / folder.name / "doc-ids.txt").read_text().splitlines(),
                    f"Rebuilt document order: {folder}")
        smaller = ids
        config, runs = verified_run(folder / "bm25", queries, query_hash, ids, subset["sha256"])
        rankings, _, result = runs[None]
        if subset["size"] < smanifest["usable_documents"]:
            original = historical[(subset["size"], "bm25")][None][0]
            require(all(original[q]["doc_ids"] == rankings[q]["doc_ids"] for q in query_ids),
                    f"BM25 reproduced rank IDs at {folder}")
        extension.append({**config, "summary": result})

    full = rankings
    sweep = []
    subset = smanifest["subsets"][0]
    ids = set((supplemental / subset["folder"] / "doc-ids.txt").read_text().splitlines())
    for threads in (2, 8):
        directory = supplemental / "e5-thread-sweep" / f"threads{threads}"
        config, cases = verified_run(directory, queries, query_hash, ids, subset["sha256"])
        require(config["threads"] == threads and config["method"] == "flat", f"Thread sweep setup: {directory}")
        sweep.append({**config, "summary": cases[None][2]})
    require(sweep[0]["encoder"] == sweep[1]["encoder"], "Expected the same sweep encoder")
    for key in ("ndcg10", "hit3"):
        require(sweep[0]["summary"][key] == sweep[1]["summary"][key], f"Thread sweep quality {key}")

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "rrf_rankings.jsonl", fused)
    write_json(output / "verification.json", {
        "historical_runs_checked": len(configs), "historical_settings_checked": sum(map(len, historical.values())),
        "supplemental_runs_checked": len(extension), "queries": query_total, "historical_rows_per_setting": {
            "rankings": query_total, "latency": len(stages),
        }, "paired_dense_minus_bm25": paired, "hit3_counts": {
            "both": hits[1, 1], "flat_only": hits[0, 1], "bm25_only": hits[1, 0], "neither": hits[0, 0],
        }, "flat_prepare_median_share": statistics.median(row["prepare_ms"] / row["retrieval_ms"] for row in stages),
        "full_bm25_minus_50k": {
            key: bootstrap([full[q][key] - sparse[q][key] for q in query_ids])
            for key in ("ndcg10", "hit3")
        },
        "rrf": rrf, "hnsw": hnsw, "supplemental_bm25": extension, "supplemental_e5_thread_sweep": sweep,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, default=Path("runs/final"))
    parser.add_argument("--supplemental", type=Path, default=Path("runs/supplemental"))
    parser.add_argument("--out", type=Path, default=Path("runs/audit"))
    args = parser.parse_args()
    summarize(args.historical, args.supplemental, args.out)
    print(f"Verified evidence and wrote {args.out / 'verification.json'}")


if __name__ == "__main__":
    main()

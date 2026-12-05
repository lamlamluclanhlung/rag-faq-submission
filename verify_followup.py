"""Verify historical full-corpus, HTTP, and cached-query search evidence."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
FOLLOWUP = ROOT / "followup"
FULL = FOLLOWUP / "full"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def check_close(value, expected, label):
    if not math.isclose(value, expected, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"{label}: {value!r} != {expected!r}")


def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(rank + 2)
               for rank, grade in enumerate(grades))


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def ranking_score(ids, labels):
    hint = int(any(doc_id in labels for doc_id in ids[:3]))
    score = dcg([labels.get(doc_id, 0) for doc_id in ids[:10]])
    return hint, score / dcg(sorted(labels.values(), reverse=True)[:10])


def check_method(method, gold, valid_docs, profile, query_hash):
    path = FULL / method
    settings = read_json(path / "benchmark.json")
    expected = settings["results"][0]
    run = path / expected["path"]
    rows = read_rows(run / "rankings.jsonl")
    timing = read_rows(run / "latency.jsonl")
    observations = 3 * len(gold)
    expected_keys = {(query_id, repeat) for query_id in gold for repeat in (1, 2, 3)}
    assert settings["docs_sha256"] == profile["sha256"]
    assert settings["queries_sha256"] == query_hash
    assert settings["documents"] == len(valid_docs)
    assert settings["queries"] == len(gold)
    assert len(rows) == len(gold) and {row["query_id"] for row in rows} == gold.keys()
    assert len(timing) == observations
    assert {(row["query_id"], row["repeat"]) for row in timing} == expected_keys
    for row in rows:
        ids = row["doc_ids"]
        assert len(ids) == len(set(ids)) and len(ids) <= 10 and set(ids) <= valid_docs
        hit, ndcg = ranking_score(ids, gold[row["query_id"]])
        assert hit == row["hit3"]
        check_close(ndcg, row["ndcg10"], "query nDCG@10")
    for row in timing:
        check_close(row["prepare_ms"] + row["search_ms"], row["retrieval_ms"], "timing sum")
    for stage in ("search_ms", "prepare_ms", "retrieval_ms"):
        values = [row[stage] for row in timing]
        check_close(median(values), expected[f"{stage}_p50"], f"{method} {stage} p50")
        check_close(p95(values), expected[f"{stage}_p95"], f"{method} {stage} p95")
    for metric in ("hit3", "ndcg10"):
        check_close(mean(row[metric] for row in rows), expected[metric], f"{method} {metric}")
    print(f"{method:<5} Hit@3 {expected['hit3']:.1%} | nDCG@10 {expected['ndcg10']:.4f} | "
          f"search p95 {expected['search_ms_p95']:.3f} ms | "
          f"retrieval p95 {expected['retrieval_ms_p95']:.3f} ms")
    return {row["query_id"]: row for row in rows}


def paired_hits(first, second):
    diffs = np.array([100 * (first[q]["hit3"] - second[q]["hit3"]) for q in sorted(first)])
    samples = np.random.default_rng(42).integers(0, len(diffs), size=(2000, len(diffs)))
    bounds = np.quantile(diffs[samples].mean(axis=1), [0.025, 0.975])
    return [float(diffs.mean()), *bounds.tolist()]


def check_http(gold, query_hash, corpus_hash, expected):
    expected_hash = hashlib.sha256((FULL / "bm25/rankings.jsonl").read_bytes()).hexdigest()
    path = FOLLOWUP / "http"
    rows = read_rows(path / "http_samples.jsonl")
    header = read_json(path / "http_summary.json")
    assert header["queries_sha256"] == query_hash and header["docs_sha256"] == corpus_hash
    assert header["rankings_sha256"] == expected_hash
    assert Counter(x["clients"] for x in rows) == {1: len(gold), 4: len(gold), 8: len(gold)}
    for run in header["runs"]:
        selected = [x for x in rows if x["clients"] == run["clients"]]
        assert len(selected) == run["requests"] and {x["query_id"] for x in selected} == gold.keys()
        times = [x["http_ms"] for x in selected if x["status"] == 200]
        check_close(median(times), run["p50"], "HTTP p50")
        check_close(p95(times), run["p95"], "HTTP p95")
        check_close(len(times) / run["elapsed_s"], run["rps"], "HTTP throughput")
        assert run["errors"] == len(selected) - len(times) == 0
        mismatches = sum(x["doc_ids"] != expected[x["query_id"]]["doc_ids"]
                         or x["hits_returned"] != len(x["doc_ids"]) for x in selected)
        assert run["ranking_mismatches"] == mismatches == 0
        print(f"HTTP {run['clients']} client(s): {run['rps']:.1f} req/s, "
              f"p95 {run['p95']:.2f} ms, {run['errors']} errors and {mismatches} ranking mismatches")


def check_search_sweep(gold, valid_docs, corpus_hash, query_hash):
    path = FOLLOWUP / "search-sweep"
    summary = read_json(path / "summary.json")
    assert summary["queries_sha256"] == query_hash and summary["docs_sha256"] == corpus_hash
    assert summary["documents"] == len(valid_docs) and summary["queries"] == len(gold)
    assert set(summary["settings"]) == {"flat", "ef128", "ef192", "ef256", "ef384", "ef512"}
    passes = range(1, summary["passes"] + 1)
    expected_keys = {(q, repeat) for q in gold for repeat in passes}
    for name, result in summary["settings"].items():
        rows = read_rows(path / name / "rankings.jsonl")
        times = read_rows(path / name / "latency.jsonl")
        assert len(rows) == len(gold) and {row["query_id"] for row in rows} == gold.keys()
        assert len(times) == len(expected_keys)
        assert {(row["query_id"], row["repeat"]) for row in times} == expected_keys
        for row in rows:
            ids = row["doc_ids"]
            assert len(ids) == len(set(ids)) and len(ids) <= 10 and set(ids) <= valid_docs
            hit, ndcg = ranking_score(ids, gold[row["query_id"]])
            assert hit == row["hit3"]
            check_close(ndcg, row["ndcg10"], f"{name} per-query nDCG")
        for metric in ("hit3", "ndcg10"):
            check_close(mean(row[metric] for row in rows), result[metric], f"{name} {metric}")
        check_close(p95([row["search_ms"] for row in times]), result["search_ms_p95"], f"{name} pooled p95")
        for repeat, recorded in zip(passes, result["per_pass_search_ms_p95"], strict=True):
            check_close(p95([row["search_ms"] for row in times if row["repeat"] == repeat]),
                        recorded, f"{name} pass p95")
        print(f"{name}: Hit@3 {result['hit3']:.1%}, search p95 {result['search_ms_p95']:.3f} ms")

    trace = read_json(FOLLOWUP / "smoke/full-hnsw-ef384-52189.json")
    assert trace["retriever"] == "hnsw" and trace["ef_search"] == 384 and trace["answer"] is None
    watched = next(row for row in read_rows(path / "ef384/rankings.jsonl") if row["query_id"] == "52189")
    assert [row["doc_id"] for row in trace["context"]] == watched["doc_ids"][:3]
    print("HNSW demo: explicit efSearch=384, matched top three")

    timing = read_rows(ROOT / "runs/final/n50000/hnsw/ef128/latency.jsonl")
    pass_p95 = [p95([row["search_ms"] for row in timing if row["repeat"] == n]) for n in (1, 2, 3)]
    assert [round(value, 3) for value in pass_p95] == [0.841, 1.098, 1.007]
    print("Historical HNSW-128 WSL2 search p95 by pass: " +
          ", ".join(f"{value:.3f}" for value in pass_p95) + " ms")

def main():
    query_file = FULL / "queries.jsonl"
    query_hash = hashlib.sha256(query_file.read_bytes()).hexdigest()
    gold = {row["id"]: row["gold"] for row in read_rows(query_file)}
    historical = ROOT / "runs" / "supplemental" / "n123972"
    doc_ids = (historical / "doc-ids.txt").read_text(encoding="utf-8").splitlines()
    valid_docs = set(doc_ids)
    assert len(gold) == 1000 and len(valid_docs) == len(doc_ids) == 123972
    assert all(len(labels) == 1 and labels.keys() <= valid_docs for labels in gold.values())
    profiles = read_json(FULL / "data_profile.json")["subsets"]
    profile = next(item for item in profiles if item["size"] == 123972)
    runs = {method: check_method(method, gold, valid_docs, profile, query_hash)
            for method in ("bm25", "flat", "hnsw")}
    old = {row["query_id"]: row["doc_ids"] for row in read_rows(historical / "bm25" / "rankings.jsonl")}
    assert old == {q: row["doc_ids"] for q, row in runs["bm25"].items()}
    overlap = mean(len(set(row["doc_ids"]) & set(runs["flat"][q]["doc_ids"])) / 10
                   for q, row in runs["hnsw"].items())
    summary = read_json(FOLLOWUP / "validated-summary.json")["full"]
    check_close(overlap, summary["overlap"], "exact neighbor overlap")
    for label, first, second in (("dense_minus_bm25", "flat", "bm25"),
                                 ("hnsw_minus_dense", "hnsw", "flat")):
        values = paired_hits(runs[first], runs[second])
        for value, estimate in zip(values, summary[label]["hit"]):
            check_close(value, estimate, "paired Hit@3 estimate")
    trace = read_json(FOLLOWUP / "smoke" / "full-bm25-52189.json")
    gold_id = next(iter(gold["52189"]))
    top = [row["doc_id"] for row in trace["context"]]
    assert top == runs["bm25"]["52189"]["doc_ids"][:3] and gold_id in top
    assert trace["answer"] is None
    print("Fresh index context: query 52189, top three " + ", ".join(top))
    check_http(gold, query_hash, profile["sha256"], runs["bm25"])
    check_search_sweep(gold, valid_docs, profile["sha256"], query_hash)


if __name__ == "__main__":
    main()

"""Compare saved Flat and HNSW indexes with shared, cached query embeddings."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
from statistics import mean
from time import perf_counter

from bench import K, MODEL, MODEL_REVISION, encode, load_encoder, percentile, score_ranking, search
from data import read_jsonl, sha256, write_json, write_jsonl

SETTINGS = (128, 192, 256, 384, 512)
PASSES = 3
WARMUP = 20


def require_match(path, method, corpus_hash, query_hash, encoder, documents):
    metadata = json.loads((path / "benchmark.json").read_text())
    if (metadata["method"] != method or metadata["docs_sha256"] != corpus_hash
            or metadata["queries_sha256"] != query_hash or metadata["encoder"] != encoder
            or metadata["documents"] != documents):
        raise ValueError(f"Benchmark manifest does not match the corpus, queries, and encoder: {path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("docs", "queries", "flat", "hnsw", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.out.exists():
        parser.error("Choose a fresh output directory.")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import faiss
    import numpy as np

    faiss.omp_set_num_threads(args.threads)
    doc_ids = [row["id"] for row in read_jsonl(args.docs)]
    queries = list(read_jsonl(args.queries))
    if not doc_ids or not queries or len({row["id"] for row in queries}) != len(queries):
        raise ValueError("Expected a nonempty corpus and unique, nonempty query IDs.")
    corpus_hash, query_hash = sha256(args.docs), sha256(args.queries)
    encoder_meta = {"name": MODEL, "revision": MODEL_REVISION, "max_tokens": 512, "normalized": True}
    flat_meta = require_match(args.flat, "flat", corpus_hash, query_hash, encoder_meta, len(doc_ids))
    hnsw_meta = require_match(args.hnsw, "hnsw", corpus_hash, query_hash, encoder_meta, len(doc_ids))
    flat = faiss.read_index(str(args.flat / "dense.faiss"))
    hnsw = faiss.read_index(str(args.hnsw / "dense.faiss"))
    if flat.ntotal != len(doc_ids) or hnsw.ntotal != len(doc_ids):
        raise ValueError("Document counts do not match the saved indexes.")

    encoder = load_encoder(args.threads)
    vectors = np.ascontiguousarray(encode(encoder, [row["text"] for row in queries], batch_size=16, query=True),
                                   dtype=np.float32)
    del encoder
    conditions = {"flat": (flat, None), **{f"ef{ef}": (hnsw, ef) for ef in SETTINGS}}
    timings = {name: [] for name in conditions}
    rankings = {name: [] for name in conditions}
    order = list(range(len(queries)))
    limit = min(K, len(doc_ids))
    condition_orders = []
    for name, (index, ef_search) in conditions.items():
        if ef_search is not None:
            index.hnsw.efSearch = ef_search
        for position in order[:WARMUP]:
            search(index, vectors[position:position+1], name, limit)

    for repeat in range(1, PASSES+1):
        workload = order.copy()
        random.Random(2025+repeat).shuffle(workload)
        setting_order = list(conditions)
        random.Random(1700+repeat).shuffle(setting_order)
        condition_orders.append(setting_order)
        for name in setting_order:
            index, ef_search = conditions[name]
            if ef_search is not None:
                index.hnsw.efSearch = ef_search
            for position in workload:
                row = queries[position]
                vector = vectors[position:position+1]
                start = perf_counter()
                retrieved = search(index, vector, name, limit)
                elapsed = 1000 * (perf_counter() - start)
                timings[name].append({"query_id": row["id"], "repeat": repeat,
                                      "search_ms": elapsed})
                if repeat == 1:
                    actual_ids = [doc_ids[doc] for doc, _ in retrieved]
                    ndcg, hit = score_ranking(actual_ids, row["gold"])
                    rankings[name].append({"query_id": row["id"], "doc_ids": actual_ids,
                                           "ndcg10": ndcg, "hit3": hit})

    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"scope": "Search stage only with shared cached E5 query vectors",
               "docs_sha256": corpus_hash, "queries_sha256": query_hash,
               "queries": len(queries), "documents": len(doc_ids), "warmup_queries": min(WARMUP, len(queries)),
               "threads": args.threads, "passes": PASSES, "condition_orders": condition_orders,
               "cpu_logical_visible": os.cpu_count(), "python": platform.python_version(),
               "packages": {key: importlib.metadata.version(key) for key in
                            ("faiss-cpu", "numpy", "torch", "sentence-transformers")},
               "encoder": encoder_meta, "query_batch_size": 16,
               "query_vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
               "hnsw": hnsw_meta["hnsw"],
               "indexes": {"flat": {"index_bytes": flat_meta["index_bytes"], "sha256": sha256(args.flat/"dense.faiss")},
                           "hnsw": {"index_bytes": hnsw_meta["index_bytes"], "sha256": sha256(args.hnsw/"dense.faiss")}},
               "settings": {}}
    for name, (_, ef_search) in conditions.items():
        records = timings[name]
        ranked = rankings[name]
        summary["settings"][name] = {
            "ef_search": ef_search,
            "hit3": mean(row["hit3"] for row in ranked),
            "ndcg10": mean(row["ndcg10"] for row in ranked),
            "search_ms_p95": percentile([row["search_ms"] for row in records], .95),
            "per_pass_search_ms_p95": [
                percentile([row["search_ms"] for row in records if row["repeat"] == repeat], .95)
                for repeat in range(1, PASSES+1)],
        }
        folder = args.out / name
        folder.mkdir()
        write_jsonl(folder/"rankings.jsonl", ranked)
        write_jsonl(folder/"latency.jsonl", records)
    write_json(args.out/"summary.json", summary)
    print(json.dumps(summary["settings"], indent=2))


if __name__ == "__main__":
    main()

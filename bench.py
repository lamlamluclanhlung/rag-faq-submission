"""Build one retrieval index and measure it with one process per configuration."""

import argparse
import gc
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import statistics
from time import perf_counter

from data import read_jsonl, sha256, write_json, write_jsonl

MODEL = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
K = 10
TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def lexical_tokens(text):
    return TOKEN_PATTERN.findall(text.lower())


def load_encoder(threads):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    return SentenceTransformer(
        MODEL, revision=MODEL_REVISION, device="cpu",
        model_kwargs={"use_safetensors": True},
    )


def encode(encoder, texts, batch_size=16, query=False, show_progress=False):
    prefix = "query: " if query else "passage: "
    return encoder.encode(
        [prefix + text for text in texts], batch_size=batch_size,
        show_progress_bar=show_progress, normalize_embeddings=True,
        convert_to_numpy=True,
    )


def prepare_query(text, method, encoder):
    if method == "bm25":
        return [lexical_tokens(text)]
    return encode(encoder, [text], batch_size=1, query=True)


def search(index, query_input, method, limit):
    if method == "bm25":
        if not query_input[0]:
            return []
        ids, scores = index.retrieve(query_input, k=limit, show_progress=False)
        return [(int(position), float(score)) for position, score in zip(ids[0], scores[0]) if score > 0]
    scores, ids = index.search(query_input, limit)
    return [(int(position), float(score)) for position, score in zip(ids[0], scores[0]) if position >= 0]


def score_ranking(doc_ids, gold):
    def dcg(grades):
        return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))

    ideal = dcg(sorted(gold.values(), reverse=True)[:K])
    ndcg = dcg([gold.get(doc_id, 0) for doc_id in doc_ids[:K]]) / ideal if ideal else 0.0
    hit3 = int(any(doc_id in gold for doc_id in doc_ids[:3]))
    return ndcg, hit3


def collect_runs(index, encoder, method, queries, docs, repeats, warmup):
    limit = min(K, len(docs))
    for row in queries[:warmup]:
        search(index, prepare_query(row["text"], method, encoder), method, limit)

    timing = []
    rankings = []
    for repeat in range(repeats):
        workload = list(queries)
        random.Random(2026 + repeat).shuffle(workload)
        for row in workload:
            start = perf_counter()
            query_input = prepare_query(row["text"], method, encoder)
            prepared = perf_counter()
            ranked = search(index, query_input, method, limit)
            finished = perf_counter()
            timing.append({
                "query_id": row["id"], "repeat": repeat + 1,
                "prepare_ms": 1000 * (prepared - start),
                "search_ms": 1000 * (finished - prepared),
                "retrieval_ms": 1000 * (finished - start),
            })
            if repeat == 0:
                doc_ids = [docs[position]["id"] for position, _ in ranked]
                ndcg, hit3 = score_ranking(doc_ids, row["gold"])
                rankings.append({
                    "query_id": row["id"], "doc_ids": doc_ids,
                    "scores": [score for _, score in ranked],
                    "ndcg10": ndcg, "hit3": hit3,
                })
    return timing, rankings


def percentile(values, fraction):
    return sorted(values)[max(math.ceil(len(values) * fraction) - 1, 0)]


def measured_summary(timing, rankings):
    summary = {
        "ndcg10": statistics.mean(row["ndcg10"] for row in rankings),
        "hit3": statistics.mean(row["hit3"] for row in rankings),
    }
    for key in ("prepare_ms", "search_ms", "retrieval_ms"):
        values = [row[key] for row in timing]
        summary[f"{key}_p50"] = statistics.median(values)
        summary[f"{key}_p95"] = percentile(values, 0.95)
    return summary


def package_versions(method):
    names = ("numpy", "psutil")
    if method == "bm25":
        names += ("bm25s", "scipy")
    else:
        names += ("faiss-cpu", "torch", "sentence-transformers", "transformers")
    return {name: importlib.metadata.version(name) for name in names}


def benchmark(args):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import json

    import psutil

    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists. Choose a new output directory.")
    start = perf_counter()
    docs = list(read_jsonl(args.docs))
    queries = list(read_jsonl(args.queries))
    data_read_s = perf_counter() - start
    if not docs or not queries:
        raise ValueError("Expect non-empty docs and queries.")
    doc_ids = {row["id"] for row in docs}
    if any(not row["gold"] or not row["gold"].keys() <= doc_ids for row in queries):
        raise ValueError("A query has missing gold labels in this corpus.")

    args.out.mkdir(parents=True, exist_ok=False)
    doc_hash = sha256(args.docs)
    process = psutil.Process()
    encoder = None
    metadata = {
        "method": args.method, "documents": len(docs), "queries": len(queries),
        "docs_sha256": doc_hash, "queries_sha256": sha256(args.queries),
        "threads": args.threads, "batch_size_document_encoding": args.batch_size,
        "repeats": args.repeats, "warmup_queries": min(args.warmup, len(queries)), "top_k": K,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_logical_visible": os.cpu_count(), "system_ram_bytes": psutil.virtual_memory().total,
        "packages": package_versions(args.method),
        "data_read_s": data_read_s,
    }
    if args.method == "bm25":
        import bm25s

        start = perf_counter()
        tokenized = [lexical_tokens(row["text"]) for row in docs]
        metadata["corpus_tokenize_s"] = perf_counter() - start

        index = bm25s.BM25(k1=1.2, b=0.75, method="lucene")
        start = perf_counter()
        index.index(tokenized, show_progress=False)
        metadata["index_build_s"] = perf_counter() - start
        del tokenized
        metadata["bm25"] = {"method": "lucene", "k1": 1.2, "b": 0.75,
                            "tokenizer": "NFC, lowercase, Unicode letters/digits, retain accents"}
        index_dir = args.out / "bm25_index"
        index.save(str(index_dir))
        metadata["index_bytes"] = sum(path.stat().st_size for path in index_dir.rglob("*") if path.is_file())
        settings = [None]
    else:
        import faiss
        import numpy as np

        faiss.omp_set_num_threads(args.threads)
        start = perf_counter()
        encoder = load_encoder(args.threads)
        metadata["model_load_s"] = perf_counter() - start
        metadata["encoder"] = {"name": MODEL, "revision": MODEL_REVISION,
                               "max_tokens": encoder.max_seq_length, "normalized": True}
        metadata["metric"] = "inner product of L2-normalized embeddings (cosine)"
        if args.reuse_vectors:
            source = json.loads((args.reuse_vectors.parent / "benchmark.json").read_text())
            if source["docs_sha256"] != doc_hash or source["encoder"] != metadata["encoder"]:
                raise ValueError("Vector cache does not match the corpus or encoder.")
            start = perf_counter()
            vectors = np.load(args.reuse_vectors, allow_pickle=False)
            metadata["vector_load_s"] = perf_counter() - start
        else:
            start = perf_counter()
            vectors = encode(encoder, [row["text"] for row in docs], args.batch_size, show_progress=True)
            metadata["corpus_encode_s"] = perf_counter() - start
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape != (len(docs), encoder.get_sentence_embedding_dimension()):
            raise ValueError(f"Unexpected vector shape: {vectors.shape}")
        if args.method == "flat":
            index = faiss.IndexFlatIP(vectors.shape[1])
            np.save(args.out / "vectors.npy", vectors, allow_pickle=False)
            settings = [None]
        else:
            index = faiss.IndexHNSWFlat(vectors.shape[1], args.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = args.ef_construction
            metadata["hnsw"] = {"m": args.hnsw_m, "ef_construction": args.ef_construction}
            settings = args.ef_search
        start = perf_counter()
        index.add(vectors)
        metadata["index_build_s"] = perf_counter() - start
        del vectors
        index_path = args.out / "dense.faiss"
        faiss.write_index(index, str(index_path))
        metadata["index_bytes"] = index_path.stat().st_size

    gc.collect()
    metadata["ready_rss_bytes"] = process.memory_info().rss
    metadata["build_peak_process_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metadata["results"] = []
    for ef in settings:
        if ef is not None:
            index.hnsw.efSearch = ef
        results_dir = args.out if ef is None else args.out / f"ef{ef}"
        results_dir.mkdir(exist_ok=True)
        timing, rankings = collect_runs(index, encoder, args.method, queries, docs, args.repeats, args.warmup)
        write_jsonl(results_dir / "latency.jsonl", timing)
        write_jsonl(results_dir / "rankings.jsonl", rankings)
        summary = measured_summary(timing, rankings)
        metadata["results"].append({"ef_search": ef, "path": str(results_dir.relative_to(args.out)), **summary})

    if encoder is not None:
        doc_sample = random.Random(42).sample(docs, min(500, len(docs)))
        lengths = encoder.tokenizer(
            ["passage: " + row["text"] for row in doc_sample],
            truncation=False, padding=False, return_length=True, verbose=False,
        )["length"]
        metadata["truncation_sample"] = {"n": len(lengths), "over_limit": sum(
            length > encoder.max_seq_length for length in lengths)}
    write_json(args.out / "benchmark.json", metadata)
    print(f"Wrote {args.out / 'benchmark.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["bm25", "flat", "hnsw"])
    for name in ("docs", "queries", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--reuse-vectors", type=Path)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=80)
    parser.add_argument("--ef-search", nargs="+", type=int, default=[16, 64, 128])
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.repeats) < 1 or args.warmup < 0:
        parser.error("Use positive threads, batch-size and repeats, and nonnegative warmup.")
    if args.method == "hnsw" and (args.hnsw_m < 2 or args.ef_construction < 1 or min(args.ef_search) < K or len(set(args.ef_search)) != len(args.ef_search)):
        parser.error("Use unique ef-search values >= 10, hnsw-m >= 2, and positive ef-construction.")
    if args.reuse_vectors and args.method != "hnsw":
        parser.error("--reuse-vectors is for the HNSW comparison.")
    benchmark(args)


if __name__ == "__main__":
    main()

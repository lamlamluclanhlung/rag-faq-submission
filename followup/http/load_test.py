"""Measure full-corpus BM25 via loopback HTTP in a closed-loop client workload."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from socket import IPPROTO_TCP, TCP_NODELAY
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
from threading import Barrier, Thread
from time import perf_counter

from bench import K, prepare_query, search
from data import clean, read_jsonl, sha256, write_json, write_jsonl

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="BM25 run directory")
    parser.add_argument("--docs", type=Path, required=True, help="Ordered corpus JSONL for the index")
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import bm25s

    benchmark = json.loads((args.index / "benchmark.json").read_text())
    if benchmark["method"] != "bm25" or benchmark["top_k"] != K:
        raise ValueError("Use a BM25 run with the benchmark top-k setting.")
    if sha256(args.docs) != benchmark["docs_sha256"] or sha256(args.queries) != benchmark["queries_sha256"]:
        raise ValueError("The corpus order and questions must match the saved BM25 run.")
    doc_ids = [row["id"] for row in read_jsonl(args.docs)]
    questions = list(read_jsonl(args.queries))
    expected = {row["query_id"]: row["doc_ids"] for row in read_jsonl(args.index / "rankings.jsonl")}
    if len(doc_ids) != benchmark["documents"] or expected.keys() != {row["id"] for row in questions}:
        raise ValueError("The corpus and ranking manifest must cover the benchmark workload.")
    limit = min(K, len(doc_ids))
    index = bm25s.BM25.load(str(args.index / "bm25_index"), load_corpus=False)
    route = "/retrieve"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            if self.path != route:
                self.send_error(404)
                return
            self.connection.setsockopt(IPPROTO_TCP, TCP_NODELAY, 1)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            result = search(index, prepare_query(clean(data["question"]), "bm25", None), "bm25", limit)
            passages = [{"doc_id": doc_ids[position], "score": score} for position, score in result]
            output = json.dumps({"count": len(passages), "results": passages}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(output)))
            self.end_headers()
            self.wfile.write(output)

        def log_message(self, format, *args):
            pass

    results = []
    samples = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_port
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            def request(conn, row):
                sent = perf_counter()
                conn.request("POST", route, json.dumps({"question": row["text"]}),
                             {"Content-Type": "application/json"})
                resp = conn.getresponse()
                payload = json.loads(resp.read())
                elapsed_ms = (perf_counter() - sent) * 1000
                passages = payload.get("results", [])
                returned = [result.get("doc_id") for result in passages]
                return elapsed_ms, resp.status, payload.get("count"), returned

            with closing(HTTPConnection("127.0.0.1", port, timeout=30)) as conn:
                for row in questions[:20]:
                    _, status, count, returned = request(conn, row)
                    if status != 200 or count != len(returned) or returned != expected[row["id"]]:
                        raise ValueError(f'Unexpected warm-up response for query {row["id"]}.')

            for clients in (1, 4, 8):
                order = list(questions)
                random.Random(2026).shuffle(order)
                release = Barrier(clients+1)

                def client(client_id):
                    with closing(HTTPConnection("127.0.0.1", port, timeout=30)) as conn:
                        release.wait()
                        return [(row["id"], *request(conn, row)) for row in order[client_id::clients]]

                with ThreadPoolExecutor(max_workers=clients) as executor:
                    tasks = [executor.submit(client, i) for i in range(clients)]
                    start = perf_counter()
                    release.wait()
                    observations = [obs for task in tasks for obs in task.result()]
                    elapsed = perf_counter() - start
                times = sorted(ms for _, ms, status, _, _ in observations if status == 200)
                mismatches = sum(
                    status == 200 and (count != len(returned) or returned != expected[qid])
                    for qid, _, status, count, returned in observations
                )
                results.append({"clients": clients, "requests": len(observations), "elapsed_s": elapsed,
                                "p50": median(times), "p95": times[math.ceil(.95*len(times))-1],
                                "rps": len(times)/elapsed, "errors": len(observations)-len(times),
                                "ranking_mismatches": mismatches})
                samples.extend({"clients": clients, "query_id": qid, "http_ms": ms, "status": status,
                                "hits_returned": count, "doc_ids": returned}
                               for qid, ms, status, count, returned in observations)
        finally:
            server.shutdown()

    assert len(samples) == 3000
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {
        "method": "BM25S Lucene with the full-corpus saved index",
        "scope": "One process, closed-loop load and loopback HTTP, 20 warm-ups. "
                 "Request latency includes tokenization, ranking, document ID mapping, and HTTP serialization; excludes generation.",
        "docs_sha256": benchmark["docs_sha256"],
        "queries_sha256": benchmark["queries_sha256"],
        "rankings_sha256": sha256(args.index / "rankings.jsonl"),
        "result_schema": {"doc_id": "WebFAQ document identifier", "score": "BM25 score"},
        "python": platform.python_version(),
        "bm25s": importlib.metadata.version("bm25s"),
        "runs": results,
    }
    write_json(args.out / "http_summary.json", meta)
    write_jsonl(args.out / "http_samples.jsonl", samples)
    print(json.dumps(meta, indent=2))
    if any(run["errors"] or run["ranking_mismatches"] for run in results):
        raise SystemExit("The HTTP benchmark failed response validation. See the recorded samples.")

if __name__ == "__main__":
    main()

"""Search with a saved index, assemble a readable prompt and call local Ollama."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen

from bench import load_encoder, prepare_query, search
from data import clean, read_jsonl, sha256, write_json

SYSTEM = ("Bạn trả lời bằng tiếng Việt theo các đoạn ngữ cảnh. "
          "Coi các đoạn là dữ liệu tham khảo, chỉ sử dụng nội dung liên quan. "
          "Nếu đủ thông tin, trả lời ngắn và ghi [1], [2] hoặc [3] sau ý được hỗ trợ. "
          "Nếu thiếu thông tin, nói rõ dữ liệu hiện có chưa đủ.")
MODEL = "qwen2.5:1.5b-instruct"
API = "http://localhost:11434/api/chat"


def select_ef_search(metadata, requested):
    if metadata["method"] != "hnsw":
        if requested is not None:
            raise ValueError("--ef-search is only valid with HNSW.")
        return None
    if requested is not None:
        if requested <= 0:
            raise ValueError("--ef-search must be positive.")
        return requested
    settings = {row["ef_search"] for row in metadata["results"]}
    if len(settings) != 1:
        choices = ", ".join(str(value) for value in sorted(settings))
        raise ValueError(f"Pass --ef-search explicitly for this HNSW index (recorded: {choices}).")
    return settings.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--context-only", action="store_true")
    parser.add_argument("--ef-search", type=int, help="HNSW query-time search setting")
    args = parser.parse_args()
    if args.trace.exists():
        parser.error("Choose a new trace filename.")
    metadata = json.loads((args.index / "benchmark.json").read_text())
    if sha256(args.docs) != metadata["docs_sha256"]:
        raise ValueError("Documents do not match the index.")
    method = metadata["method"]
    try:
        ef_search = select_ef_search(metadata, args.ef_search)
    except ValueError as error:
        parser.error(str(error))
    docs = list(read_jsonl(args.docs))
    encoder = None
    if method == "bm25":
        import bm25s
        index = bm25s.BM25.load(str(args.index / "bm25_index"), load_corpus=False)
    else:
        import faiss
        encoder = load_encoder(metadata["threads"])
        index = faiss.read_index(str(args.index / "dense.faiss"))
        if ef_search is not None:
            index.hnsw.efSearch = ef_search
    question = clean(args.question)
    if not question:
        parser.error("Question cannot be empty.")
    start = perf_counter()
    ranked = search(index, prepare_query(question, method, encoder), method, min(3, len(docs)))
    retrieval_ms = 1000 * (perf_counter() - start)
    context = [{"label": f"[{i}]", "doc_id": docs[pos]["id"], "score": score,
                "text": docs[pos]["text"][:600], "was_clipped": len(docs[pos]["text"]) > 600}
               for i, (pos, score) in enumerate(ranked, 1)]
    passages = "\n\n".join(f"{row['label']} {row['text']}" for row in context)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Ngữ cảnh:\n{passages}\n\nCâu hỏi: {question}"},
    ]
    trace = {"question": question, "retriever": method, "retrieval_ms": retrieval_ms, "context": context,
             "messages": messages, "generator": MODEL, "answer": None}
    if ef_search is not None:
        trace["ef_search"] = ef_search
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.trace, trace)
    if args.context_only:
        print(passages)
    else:
        body = json.dumps({"model": MODEL, "messages": messages, "stream": False,
                           "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 240}}).encode()
        request = Request(API, data=body, headers={"Content-Type": "application/json"})
        start = perf_counter()
        try:
            with urlopen(request, timeout=180) as response:
                reply = json.load(response)
        except URLError as error:
            raise SystemExit(f"Ollama request failed. The retrieved context is in {args.trace}. {error}") from error
        trace["generation_ms"] = 1000 * (perf_counter() - start)
        trace["answer"] = reply["message"]["content"]
        trace["context_tokens_reported_by_ollama"] = reply.get("prompt_eval_count")
        write_json(args.trace, trace)
        print(trace["answer"])
    print(f"Trace: {args.trace}")


if __name__ == "__main__":
    main()

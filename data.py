"""Download, audit and sample the Vietnamese WebFAQ retrieval data."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from pathlib import Path
import shutil
import unicodedata
from urllib.request import Request, urlopen

REVISION = "1abff20b9ea37abeec151bd8bcfa78c31a48f9fb"
URL = "https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval/resolve"
FILES = [
    "corpus.jsonl",
    "queries-train.jsonl", "qrels-train.jsonl",
    "queries-test.jsonl", "qrels-test.jsonl",
]
DOC_LENGTH_BOUNDS = (40, 100, 250)
QUERY_LENGTH_BOUNDS = (8, 16, 30)


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        path = directory / filename
        if path.exists():
            print(f"Using existing {path}")
            continue
        temp = path.with_suffix(".part")
        request = Request(f"{URL}/{REVISION}/vie/{filename}", headers={"User-Agent": "webfaq-course-project/1.0"})
        try:
            with urlopen(request, timeout=90) as source, temp.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        print(f"Downloaded {path}")


def clean(value):
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def length_bin(text, bounds):
    return sum(len(text.split()) > threshold for threshold in bounds)


def read_documents(path):
    documents = {}
    empty = 0
    duplicate_text = 0
    seen_text = set()
    for item in read_jsonl(path):
        doc_id = str(item["_id"])
        if doc_id in documents:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        text = clean(item["text"])
        if not text:
            empty += 1
            continue
        title = clean(item.get("title"))
        combined_text = f"{title}\n{text}" if title else text
        duplicate_text += combined_text in seen_text
        seen_text.add(combined_text)
        documents[doc_id] = {"id": doc_id, "text": combined_text}
    if not documents:
        raise ValueError(f"No usable documents in {path}")
    return documents, {"empty_removed": empty, "repeated_text_retained": duplicate_text}


def stratified_order(items, bounds, rng):
    """Spread each length stratum across the prefix, roughly proportionally."""
    groups = defaultdict(list)
    for item in items:
        groups[length_bin(item["text"], bounds)].append(item)
    ordered = []
    for key, group in sorted(groups.items()):
        rng.shuffle(group)
        ordered.extend(((position + rng.random()) / len(group), key, item)
                       for position, item in enumerate(group))
    return [item for _, _, item in sorted(ordered, key=lambda entry: entry[:2])]


def prepare(args):
    raw, out = args.data, args.out
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new output directory.")
    documents, audit = read_documents(raw / "corpus.jsonl")
    split = "train" if args.mode == "pilot" else "test"
    queries = {}
    for row in read_jsonl(raw / f"queries-{split}.jsonl"):
        query_id = str(row["_id"])
        if query_id in queries:
            raise ValueError(f"Duplicate query ID: {query_id}")
        queries[query_id] = clean(row["text"])
    labels = defaultdict(dict)
    invalid_labels = 0
    for row in read_jsonl(raw / f"qrels-{split}.jsonl"):
        query_id = str(row["query-id"])
        doc_id = str(row["corpus-id"])
        grade = int(row["score"])
        if grade > 0:
            if not queries.get(query_id) or doc_id not in documents:
                invalid_labels += 1
                continue
            labels[query_id][doc_id] = max(grade, labels[query_id].get(doc_id, 0))
    pool = [{"id": q, "text": queries[q], "gold": labels[q]} for q in sorted(labels)]
    if not 0 < args.queries <= len(pool):
        raise ValueError(f"Choose 1–{len(pool)} queries. Found {invalid_labels} unresolved positive labels.")
    selected = stratified_order(pool, QUERY_LENGTH_BOUNDS, random.Random(args.seed))[:args.queries]
    gold_ids = {doc_id for row in selected for doc_id in row["gold"]}
    candidates = [row for doc_id, row in sorted(documents.items()) if doc_id not in gold_ids]
    ordered = [documents[doc_id] for doc_id in sorted(gold_ids)]
    ordered.extend(stratified_order(candidates, DOC_LENGTH_BOUNDS, random.Random(args.seed + 1)))
    sizes = [len(ordered) if value == "full" else int(value) for value in args.sizes]
    if not sizes or sizes != sorted(set(sizes)) or sizes[-1] > len(ordered) or sizes[0] < len(gold_ids):
        raise ValueError(f"Specify strictly increasing sizes from {len(gold_ids)} to {len(ordered)} (or full last).")

    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "queries.jsonl", selected)
    # Randomize index positions independently of whether a document was labeled relevant.
    position_keys = {doc_id: hashlib.blake2b(f"{args.seed}/{doc_id}".encode(), digest_size=8).digest()
                     for doc_id in documents}
    subsets = []
    for size in sizes:
        folder = out / f"n{size}"
        folder.mkdir()
        chosen = sorted(ordered[:size], key=lambda row: (position_keys[row["id"]], row["id"]))
        write_jsonl(folder / "docs.jsonl", chosen)
        subsets.append({
            "size": size,
            "folder": folder.name,
            "length_bins": dict(Counter(length_bin(row["text"], DOC_LENGTH_BOUNDS) for row in chosen)),
            "bytes_jsonl": (folder / "docs.jsonl").stat().st_size,
            "sha256": sha256(folder / "docs.jsonl"),
        })
    paths = [raw / "corpus.jsonl", raw / f"queries-{split}.jsonl", raw / f"qrels-{split}.jsonl"]
    manifest = {
        "download_revision": REVISION, "mode": args.mode, "query_split": split, "seed": args.seed,
        "eligible_query_count": len(pool), "sample_query_count": len(selected),
        "query_length_bins": dict(Counter(length_bin(row["text"], QUERY_LENGTH_BOUNDS) for row in selected)),
        "eligible_query_length_bins": dict(Counter(length_bin(row["text"], QUERY_LENGTH_BOUNDS) for row in pool)),
        "distinct_gold_ids": len(gold_ids), "invalid_positive_label_rows": invalid_labels,
        "doc_length_bounds_whitespace_tokens": DOC_LENGTH_BOUNDS,
        "query_length_bounds_whitespace_tokens": QUERY_LENGTH_BOUNDS,
        "usable_documents": len(documents), **audit,
        "usable_corpus_length_bins": dict(Counter(length_bin(row["text"], DOC_LENGTH_BOUNDS) for row in documents.values())),
        "raw_files": [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)} for path in paths],
        "subsets": subsets,
    }
    write_json(out / "data_profile.json", manifest)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download")
    fetch.add_argument("--data", type=Path, default=Path("data/raw"))
    sample = commands.add_parser("prepare")
    sample.add_argument("--data", type=Path, default=Path("data/raw"))
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--mode", choices=["pilot", "final"], required=True)
    sample.add_argument("--sizes", nargs="+", required=True)
    sample.add_argument("--queries", type=int, required=True)
    sample.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "download":
        download(args.data)
    else:
        prepare(args)


if __name__ == "__main__":
    main()

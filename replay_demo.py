"""Replay a WebFAQ trace offline and optionally show an entity-matched source excerpt."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

from data import write_json


def entity_evidence(context, entity):
    normalized = " ".join(unicodedata.normalize("NFC", entity).casefold().split())
    if not normalized:
        raise ValueError("Entity name must contain text.")
    pattern = re.compile(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)")
    for passage in context:
        text = " ".join(unicodedata.normalize("NFC", passage["text"]).casefold().split())
        if pattern.search(text):
            return {"status": "source_excerpt", "label": passage["label"],
                    "doc_id": passage["doc_id"], "excerpt": passage["text"],
                    "was_clipped": passage["was_clipped"]}
    return {"status": "abstain", "reason": "The supplied entity is missing from the displayed excerpts."}


def replay(path, entity):
    trace = json.loads(path.read_text(encoding="utf-8"))
    result = {
        "question": trace["question"],
        "retriever": trace["retriever"],
        "historical_answer": trace["answer"],
        "sources": [{"label": p["label"], "doc_id": p["doc_id"], "was_clipped": p["was_clipped"]}
                    for p in trace["context"]],
    }
    if entity is not None:
        result["entity"] = entity
        result["evidence"] = entity_evidence(trace["context"], entity)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--entity", help="Name supplied by the operator for a literal match.")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = replay(args.trace, args.entity)
    if args.save:
        if args.save.exists():
            parser.error("Choose a new output filename.")
        write_json(args.save, result)
    print(f"Question: {result['question']}\nRetriever: {result['retriever']}")
    print("Source IDs:", ", ".join(f"{p['label']} {p['doc_id']}" for p in result["sources"]))
    print(f"Original answer: {result['historical_answer'] or '(context only)'}")
    evidence = result.get("evidence")
    if evidence:
        if evidence["status"] == "source_excerpt":
            print(f"Source excerpt {evidence['label']} ({evidence['doc_id']}): {evidence['excerpt']}")
        else:
            print("Insufficient evidence for the supplied entity.")


if __name__ == "__main__":
    main()

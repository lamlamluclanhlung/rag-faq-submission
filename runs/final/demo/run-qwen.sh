#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export HF_HOME="$PWD/.hf-cache" HF_HUB_OFFLINE=1
export OLLAMA_HOST="http://127.0.0.1:11434"

model='qwen2.5:1.5b-instruct'
if ! command -v ollama >/dev/null; then
    printf 'Ollama is unavailable in this terminal. See the Ubuntu setup in the speaker notes.\n' >&2
    exit 1
fi
if ! models="$(ollama list)"; then
    printf 'Start the local Ollama service and run this script again.\n' >&2
    exit 1
fi
if ! awk -v model="$model" 'NR > 1 && $1 == model { found = 1 } END { exit !found }' <<< "$models"; then
    printf 'Run ollama pull %s and rerun this script.\n' "$model" >&2
    exit 1
fi

out="$(mktemp -d runs/final/demo/qwen-XXXXXXXX)"
printf '%s\n' "$models" > "$out/ollama-models.txt"
ollama --version >> "$out/ollama-models.txt" 2>&1
.venv/bin/python -u - "$out" <<'PY' 2>&1 | tee "$out/demo.log"
import json
import subprocess
import sys
from pathlib import Path

from data import read_jsonl, write_json

root = Path("runs/final")
largest = root / "n50000"
out = Path(sys.argv[1])
queries = {row["id"]: row["text"] for row in read_jsonl(root / "queries.jsonl")}
documents = {row["id"]: row["text"] for row in read_jsonl(largest / "docs.jsonl")}
failed = []
for qid in ("52189", "32868", "4909"):
    for method in ("bm25", "flat"):
        print(f"Running {qid} with {method}", flush=True)
        trace = out / f"{qid}-{method}.json"
        result = subprocess.run([sys.executable, "demo.py", "--docs", str(largest / "docs.jsonl"),
                                 "--index", str(largest / method), "--question", queries[qid],
                                 "--trace", str(trace)])
        saved = json.loads(trace.read_text(encoding="utf-8")) if trace.exists() else {}
        if saved:
            saved["query_id"] = qid
            saved["retrieved_documents"] = [
                {"label": item["label"], "doc_id": item["doc_id"], "score": item["score"],
                 "text": documents[item["doc_id"]]} for item in saved["context"]
            ]
            write_json(trace, saved)
        if result.returncode or not saved.get("answer"):
            failed.append(f"{qid}/{method}")
print(f"Trace directory: {out}")
if failed:
    raise SystemExit("Generation incomplete for: " + ", ".join(failed))
PY

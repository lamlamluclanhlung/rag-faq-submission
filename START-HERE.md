# Vietnamese FAQ Retrieval at Increasing Corpus Scale

MSIS406.R11.CTTT · Final Project · Big Data and Cloud Computing

For the current submission and the measured full-corpus runs, start with `START-HERE.txt`. This page documents the historical benchmark in `runs/final/` and the BM25 sweep, thread sweep and demo outputs in `runs/supplemental/`. The original WSL2 projections remain analytical estimates. The later measured follow-up is under `followup/`.

## Reproduce the original Ubuntu environment on Windows

The original experiment used Ubuntu 24.04.5 under WSL 2 on a Windows computer with an Intel Core i5-11400H. Ubuntu saw 12 logical CPUs and 7.6 GiB of RAM. The main retrieval runs configured two threads. See the original hardware, Python and package records in `runs/final/`.

Check the distribution and its WSL version from PowerShell.

```powershell
wsl --list --verbose
```

Open the Ubuntu terminal and record its release, kernel and resources.

```bash
cat /etc/os-release
uname -r
python3 --version
lscpu
free -h
```

For reproduction, work from a directory in Ubuntu's Linux filesystem. Microsoft documents the WSL 2 architecture and filesystem considerations. [Microsoft Learn](https://learn.microsoft.com/en-us/windows/wsl/compare-versions)

## Verify the submitted evidence offline

From the extracted `rag-faq-project/` directory, use Python 3.12 on Linux or WSL 2. This path needs NumPy only and no model, network call or indexes after installation. Use a new path for regenerated evidence.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
python verify_evidence.py --out reproduced/audit
python capacity.py --out reproduced/audit/capacity.json

trace=runs/final/demo/qwen-mLoN9XvF
python replay_demo.py "$trace/32868-flat.json" --entity AhaMove
python replay_demo.py "$trace/4909-flat.json" --entity 'Artisan Park'
```

Expected evidence: Dense nDCG@10 of 0.8530 and Hit@3 of 87.7% at 50,000. Full-corpus BM25 nDCG@10 of 0.6601 and Hit@3 of 68.0%. The first replay shows source 93430 at [1]. The second abstains. The audit checks raw logs, query coverage, label joins, latency summaries, paired intervals and document membership. Qwen outputs are stored verbatim.

## Regenerate the Vietnamese subsets and measure BM25

```bash
python -m pip install -r runs/supplemental/lexical-environment.txt
python data.py download --data data/raw
python data.py prepare --data data/raw --out reproduced/corpora \
  --mode final --seed 42 --queries 1000 --sizes 5000 15000 50000 full

for n in 5000 15000 50000 123972; do
  python bench.py --method bm25 --docs "reproduced/corpora/n$n/docs.jsonl" \
    --queries reproduced/corpora/queries.jsonl --out "reproduced/bm25/n$n" --threads 2
done

q="$(python - <<'PY'
from pathlib import Path
from data import read_jsonl
print(next(row["text"] for row in read_jsonl(Path("reproduced/corpora/queries.jsonl")) if row["id"] == "52189"))
PY
)"
python demo.py --docs reproduced/corpora/n50000/docs.jsonl --index reproduced/bm25/n50000 \
  --question "$q" --trace reproduced/live-bm25-52189.json --context-only
```

Check document and query SHA-256 against `runs/supplemental/data_profile.json` and the shipped benchmark records. The live context run should retrieve 13270, 115724 and 87558 in order. The benchmark writes binary indexes locally. Use fresh output directories on reruns. Timing and process RSS reflect the host, software and load.

## Run exact E5 search and HNSW

```bash
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

corpora=reproduced/corpora
for threads in 2 8; do
  python bench.py --method flat --docs "$corpora/n5000/docs.jsonl" \
    --queries "$corpora/queries.jsonl" --out "reproduced/flat5000-t$threads" --threads "$threads"
done
for n in 15000 50000; do
  python bench.py --method flat --docs "$corpora/n$n/docs.jsonl" \
    --queries "$corpora/queries.jsonl" --out "reproduced/flat$n-t2" --threads 2
done
python bench.py --method hnsw --docs "$corpora/n50000/docs.jsonl" \
  --queries "$corpora/queries.jsonl" --out reproduced/hnsw50000-t2 --threads 2 \
  --reuse-vectors reproduced/flat50000-t2/vectors.npy --hnsw-m 16 \
  --ef-construction 80 --ef-search 16 64 128
```

The first E5 run fetches the pinned model from Hugging Face. After caching, set `HF_HUB_OFFLINE=1` for offline use. The original 50,000-document passage encoding took about 27 minutes on the WSL2 host. HNSW graph and top-k tie ordering may vary by platform. Historic rankings and timings remain in the archive.

To measure the train-only pilot, use `data.py prepare --mode pilot --seed 42 --queries 30 --sizes 300 1000` with new `--data` and `--out` paths, then run BM25 and Flat as above. See the original notebook-free workflow in `README.md` for further detail.

## Run Qwen locally

With Ollama listening on port 11434 and `ollama pull qwen2.5:1.5b-instruct` completed, use the fresh BM25 or Flat index in the `demo.py` command, omit `--context-only`, and select a new trace path. This makes a new model call. The archive records the original Ollama/model versions, parameters and six unedited outputs. Qualitative demo outputs are not retrieval scores. Review the saved traces before comparing generator behavior.

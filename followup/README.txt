WebFAQ supplementary evidence
============================

The project root contains data.py, bench.py, START-HERE.txt and START-HERE.md.
Run the commands below from that directory. In START-HERE.md, follow the
original installation and the commands to regenerate pinned WebFAQ inputs.
Use a fresh output path. The input hashes are in the benchmark JSON records.

Original full-corpus benchmark
-----------------------------
From the extracted project's root after populating reproduced/corpora:

for method in bm25 flat; do
    python bench.py --method "$method" \
        --docs reproduced/corpora/n123972/docs.jsonl \
        --queries reproduced/corpora/queries.jsonl \
        --out "reproduced/full/$method" --threads 8
done
python bench.py --method hnsw \
    --docs reproduced/corpora/n123972/docs.jsonl \
    --queries reproduced/corpora/queries.jsonl \
    --out reproduced/full/hnsw --threads 8 \
    --reuse-vectors reproduced/full/flat/vectors.npy \
    --hnsw-m 16 --ef-construction 80 --ef-search 128

For the reported run, the pinned E5 files were pre-fetched from their exact
revision and loaded locally with SentenceTransformer. The benchmark logic
and package versions are recorded in the included benchmark.json files.

HTTP prototype test
-------------------
The http directory contains raw request measurements, the summary, and the
test script. It runs a loopback-only BM25 endpoint. Run it after generating
the index with the command above:

PYTHONPATH=. python /path/to/http/load_test.py \
    --index reproduced/full/bm25 --docs reproduced/corpora/n123972/docs.jsonl \
    --queries reproduced/corpora/queries.jsonl --out reproduced/http-test

Metrics cover a single-process closed-loop test with no think time. External
routing, a managed cloud deployment, and model generation are outside the test.

Cached-query search sweep
-------------------------
With the Flat and HNSW indexes already built, reuse them:

PYTHONPATH=. python followup/sweep_indexes.py \
    --docs reproduced/corpora/n123972/docs.jsonl \
    --queries reproduced/corpora/queries.jsonl \
    --flat reproduced/full/flat --hnsw reproduced/full/hnsw \
    --out reproduced/search-sweep --threads 8

The sweep uses shared cached query embeddings, then records 3,000 search
timings and 1,000 rankings per setting. It excludes encoder, HTTP, and
generation time. Shuffled setting order varies across the three passes.
Compare timings within a run. Tuning reused the benchmark queries.

Endpoint verification
---------------------
The corrected loopback endpoint emits results with doc_id and score.
Its test checks the entire ordered document ID list for each successful
response against the benchmark in the selected BM25 run directory.
HTTP failures and ranking mismatches are counted separately; either fails
the test. The package records only the measurements for the corrected API.

HNSW context demo
-----------------
Use demo.py with --ef-search 384 and --context-only to inspect the stored
full-corpus HNSW index at that setting. The trace records ef_search.
If the index manifest records multiple efSearch settings, the demo requires
an explicit option. A manifest with one recorded value uses that value if
the option is omitted.

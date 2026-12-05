"""Estimate dense capacity from the original same-host measurements and explicit budgets."""

import argparse
import json
from pathlib import Path

from data import write_json

MIB = 2 ** 20
GIB = 2 ** 30


def estimate(root):
    n_full = json.loads((root / "data_profile.json").read_text())["usable_documents"]
    runs = [json.loads((root / f"n{n}/flat/benchmark.json").read_text()) for n in (5000, 15000, 50000)]
    rates = [run["documents"] / run["corpus_encode_s"] for run in runs]
    reference = runs[-1]
    n_reference = reference["documents"]
    index_bytes = reference["index_bytes"]
    bytes_per_vector = 384 * 4
    header_bytes = index_bytes - n_reference * bytes_per_vector
    hnsw = json.loads((root / f"n{n_reference}/hnsw/benchmark.json").read_text())
    search_p95 = reference["results"][0]["search_ms_p95"]
    estimates = []
    for n in (n_full, 1000000, 10000000):
        hours = n / rates[-1] / 3600
        estimates.append({
            "documents": n,
            "flat_index_mib": (bytes_per_vector * n + header_bytes) / MIB,
            "flat_index_gib": (bytes_per_vector * n + header_bytes) / GIB,
            "hnsw_index_mib_scaled_from_50k": hnsw["index_bytes"] / n_reference * n / MIB,
            "encode_hours_at_50k_rate": hours,
            "encode_minutes_at_50k_rate": 60 * hours,
            "encode_minutes_using_observed_rate_range": [n / max(rates) / 60, n / min(rates) / 60],
            "incremental_energy_kwh_at_assumed_45w": 0.045 * hours,
            "illustrative_encode_energy_vnd_at_assumed_3000_per_kwh": 0.045 * hours * 3000,
        })
    return {
        "status": "analytical_estimates",
        "reference_doc_count": n_reference,
        "measured_encode_rates_docs_s": rates,
        "flat_bytes_per_vector": bytes_per_vector,
        "flat_header_bytes_observed": header_bytes,
        "full_scope_flat_search_p95_ms_linear_estimate": search_p95 * n_full / n_reference,
        "hypothetical_60min_encode_doc_limit_at_50k_rate": int(3600 * rates[-1]),
        "hypothetical_10ms_search_doc_limit_linear_at_50k": int(n_reference * 10 / search_p95),
        "hypothetical_2gib_flat_index_doc_limit": (2 * GIB - header_bytes) // bytes_per_vector,
        "scenarios": estimates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/final"))
    parser.add_argument("--out", type=Path, default=Path("runs/audit/capacity.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, estimate(args.root))


if __name__ == "__main__":
    main()

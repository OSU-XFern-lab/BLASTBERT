#!/usr/bin/env python3
"""Run frozen BLASTBERT after shortlist-first window selection."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from blastbert.encoders.dnabert2 import DNABert2Encoder
from blastbert.hybrid import recursive_weighted_vote
from blastbert.taxonomy import TAXONOMIC_RANKS, conservative_lca, unknown_taxonomy
from blastbert.types import RankedGenome
from blastbert.utils.io import read_fasta


REF_RE = re.compile(r"^(g\d{6})_c")


def save_npz(path: Path, **values) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as handle:
        np.savez(handle, **values)
    os.replace(temporary, path)


def load_taxonomy(path: Path):
    taxonomy = {}
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            taxonomy[row["reference_id"]] = {rank: row.get(rank, "Unknown") for rank in TAXONOMIC_RANKS}
    return taxonomy


def load_alignment(path: Path):
    grouped = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            f = line.rstrip().split("\t")
            if len(f) != 12:
                continue
            match = REF_RE.match(f[1].removeprefix("lcl|"))
            if match:
                grouped[f[0]].append((match.group(1), float(f[11]), float(f[10])))
    return grouped


def alignment_prefix(hits, taxonomy):
    eligible = [hit for hit in hits if hit[1] >= 50.0]
    if not eligible:
        return unknown_taxonomy(), 0
    cutoff = max(hit[1] for hit in eligible) * 0.9
    selected = [hit for hit in eligible if hit[1] >= cutoff]
    refs = [hit[0] for hit in selected]
    return conservative_lca(refs, taxonomy, TAXONOMIC_RANKS), len(selected)


def load_plan(path: Path):
    result = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            result[row["query_id"]].append({
                "reference_id": row["reference_id"],
                "shortlist_score": float(row["shortlist_score"]),
                "window_alignment_score": float(row["window_alignment_score"]),
                "selection_source": row["selection_source"],
                "window_ids": row["window_ids"].split(",") if row["window_ids"] else [],
            })
    return result


def encode_cached(encoder, records, cache_dir: Path, chunk_size: int, batch_size: int):
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids, matrices = [], []
    for start in range(0, len(records), chunk_size):
        chunk = records[start:start + chunk_size]
        path = cache_dir / f"chunk_{start // chunk_size:06d}.npz"
        expected = [item[0] for item in chunk]
        if not path.exists():
            vectors = encoder.encode([item[1] for item in chunk], batch_size=batch_size)
            save_npz(path, ids=np.asarray(expected), vectors=vectors.astype(np.float16))
        with np.load(path) as values:
            observed = values["ids"].astype(str).tolist()
            if observed != expected:
                raise ValueError(f"embedding cache mismatch: {path}")
            ids.extend(observed); matrices.append(values["vectors"].astype(np.float32))
    matrix = np.concatenate(matrices) if matrices else np.empty((0, encoder.embedding_dim), np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
    return ids, matrix


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--genome-hits", type=Path, required=True)
    p.add_argument("--retrieval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk-size", type=int, default=4096)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    taxonomy = load_taxonomy(args.manifest)
    alignments = load_alignment(args.genome_hits)
    plans = load_plan(args.retrieval_dir / "retrieval_plan.tsv")
    queries = list(read_fasta(args.queries))
    windows = list(read_fasta(args.retrieval_dir / "selected_windows.fasta"))
    encoder = DNABert2Encoder(model_id=str(args.model_path), revision=None, device="cuda", max_tokens=512)
    query_ids, query_vectors = encode_cached(
        encoder, queries, args.output / "query_embedding_chunks", args.chunk_size, args.batch_size
    )
    window_ids, window_vectors = encode_cached(
        encoder, windows, args.output / "window_embedding_chunks", args.chunk_size, args.batch_size
    )
    window_row = {identifier: index for index, identifier in enumerate(window_ids)}
    no_prefix = unknown_taxonomy()
    outputs, diagnostics = [], []
    for q_index, query_id in enumerate(query_ids):
        prefix, prefix_hits = alignment_prefix(alignments.get(query_id, []), taxonomy)
        ranking = []
        fallback = 0
        for item in plans.get(query_id, []):
            rows = np.asarray([window_row[x] for x in item["window_ids"]], dtype=np.int64)
            if not len(rows):
                continue
            score = float((window_vectors[rows] @ query_vectors[q_index]).max())
            ranking.append(RankedGenome(
                item["reference_id"], score, item["shortlist_score"], len(rows), item["window_alignment_score"]
            ))
            fallback += item["selection_source"] == "spatial_fallback"
        ranking.sort(key=lambda x: (-x.score, x.genome_id)); ranking = ranking[:25]
        hybrid, hybrid_source = recursive_weighted_vote(prefix, ranking, taxonomy)
        ablated, ablated_source = recursive_weighted_vote(no_prefix, ranking, taxonomy)
        for method, annotation, source in (
            ("BLAST + unanimous LCA", prefix, "alignment"),
            ("BLASTBERT", hybrid, hybrid_source),
            ("BLASTBERT (no prefix)", ablated, ablated_source),
        ):
            outputs.append({"dataset": args.dataset, "query_id": query_id, "method": method,
                            "annotation_source": source, **annotation})
        diagnostics.append({"dataset": args.dataset, "query_id": query_id,
                            "alignment_hits": len(alignments.get(query_id, [])),
                            "alignment_prefix_hits": prefix_hits, "shortlisted_genomes": len(ranking),
                            "selected_windows": sum(x.selected_windows for x in ranking),
                            "spatial_fallback_genomes": fallback})
    with (args.output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "query_id", "method", "annotation_source", *TAXONOMIC_RANKS])
        writer.writeheader(); writer.writerows(outputs)
    with (args.output / "diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
        writer.writeheader(); writer.writerows(diagnostics)
    summary = {"dataset": args.dataset, "queries": len(queries), "selected_unique_windows": len(windows),
               "prediction_rows": len(outputs), "pooling": "max", "window_size": 1024,
               "alignment_prefix_ablation_reuses_embedding_ranking": True}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "BLASTBERT_COMPLETE").touch()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

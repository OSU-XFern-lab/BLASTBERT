#!/usr/bin/env python3
"""Assign conservative genus truth from BLAST hits to declared source genomes.

Expected BLAST columns:
qseqid sseqid pident length qlen mismatch gapopen qstart qend sstart send evalue bitscore
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO


@dataclass(frozen=True)
class Hit:
    query_id: str
    subject_id: str
    identity: float
    alignment_length: int
    query_length: int
    query_coverage: float
    bitscore: float


def open_text(path: Path) -> TextIO:
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def fasta_records(path: Path) -> Iterator[tuple[str, str]]:
    identifier: str | None = None
    sequence: list[str] = []
    with open_text(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if identifier is not None:
                    yield identifier, "".join(sequence).upper()
                identifier = line[1:].split()[0]
                sequence = []
            else:
                sequence.append(line.strip())
    if identifier is not None:
        yield identifier, "".join(sequence).upper()


def write_record(handle: TextIO, identifier: str, sequence: str) -> None:
    handle.write(f">{identifier}\n")
    for start in range(0, len(sequence), 80):
        handle.write(sequence[start : start + 80] + "\n")


def load_sources(path: Path) -> dict[str, dict[str, str]]:
    required = {"sequence_id", "source_genome", "species", "genus"}
    with path.open() as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Source metadata lacks columns: {sorted(missing)}")
        rows = {row["sequence_id"]: row for row in reader}
    if not rows:
        raise ValueError("Source metadata is empty")
    return rows


def load_hits(path: Path) -> dict[str, list[Hit]]:
    hits: dict[str, list[Hit]] = defaultdict(list)
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 13:
                raise ValueError(f"Expected 13 BLAST fields at {path}:{line_number}; got {len(fields)}")
            qseqid, sseqid = fields[:2]
            qlen = int(fields[4])
            qstart, qend = int(fields[7]), int(fields[8])
            hits[qseqid].append(
                Hit(
                    query_id=qseqid,
                    subject_id=sseqid,
                    identity=float(fields[2]),
                    alignment_length=int(fields[3]),
                    query_length=qlen,
                    query_coverage=100.0 * (abs(qend - qstart) + 1) / qlen,
                    bitscore=float(fields[12]),
                )
            )
    return hits


def run(
    queries: Path,
    blast_hits: Path,
    source_metadata: Path,
    output_manifest: Path,
    output_fasta: Path,
    summary_path: Path,
    min_identity: float,
    min_query_coverage: float,
    near_best_fraction: float,
) -> dict[str, object]:
    sources = load_sources(source_metadata)
    hits_by_query = load_hits(blast_hits)
    sequences = dict(fasta_records(queries))
    unknown_subjects = sorted(
        {hit.subject_id for hits in hits_by_query.values() for hit in hits if hit.subject_id not in sources}
    )
    if unknown_subjects:
        preview = ", ".join(unknown_subjects[:5])
        raise ValueError(f"BLAST subjects absent from source metadata ({len(unknown_subjects)}): {preview}")

    fields = [
        "dataset",
        "query_id",
        "length_bp",
        "truth_status",
        "exclusion_reason",
        "source_genome",
        "species",
        "genus",
        "best_subject_id",
        "best_identity_percent",
        "best_query_coverage_percent",
        "best_bitscore",
        "near_best_subject_count",
        "truth_source",
    ]
    counts: Counter[str] = Counter()
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_fasta.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    with output_manifest.open("w", newline="") as manifest_handle, output_fasta.open("w") as fasta_handle:
        writer = csv.DictWriter(manifest_handle, fieldnames=fields)
        writer.writeheader()
        for query_id, sequence in sequences.items():
            dataset = query_id.split("::", 1)[0] if "::" in query_id else ""
            qualifying = [
                hit
                for hit in hits_by_query.get(query_id, [])
                if hit.identity >= min_identity and hit.query_coverage >= min_query_coverage
            ]
            row: dict[str, object] = {
                "dataset": dataset,
                "query_id": query_id,
                "length_bp": len(sequence),
                "truth_status": "excluded",
                "exclusion_reason": "no_full_length_source_hit",
                "source_genome": "",
                "species": "",
                "genus": "",
                "best_subject_id": "",
                "best_identity_percent": "",
                "best_query_coverage_percent": "",
                "best_bitscore": "",
                "near_best_subject_count": 0,
                "truth_source": "source_genome_alignment",
            }
            if not qualifying:
                counts["no_full_length_source_hit"] += 1
                writer.writerow(row)
                continue
            best = max(qualifying, key=lambda hit: (hit.bitscore, hit.identity, hit.query_coverage, hit.subject_id))
            cutoff = best.bitscore * near_best_fraction
            near_best = [hit for hit in qualifying if hit.bitscore >= cutoff]
            genera = {sources[hit.subject_id]["genus"].strip() for hit in near_best}
            row.update(
                {
                    "best_subject_id": best.subject_id,
                    "best_identity_percent": f"{best.identity:.4f}",
                    "best_query_coverage_percent": f"{best.query_coverage:.4f}",
                    "best_bitscore": f"{best.bitscore:.3f}",
                    "near_best_subject_count": len(near_best),
                }
            )
            if "" in genera:
                row["exclusion_reason"] = "missing_genus_metadata"
                counts["missing_genus_metadata"] += 1
                writer.writerow(row)
                continue
            if len(genera) != 1:
                row["exclusion_reason"] = "near_best_genus_conflict"
                counts["near_best_genus_conflict"] += 1
                writer.writerow(row)
                continue
            best_source = sources[best.subject_id]
            row.update(
                {
                    "truth_status": "accepted",
                    "exclusion_reason": "",
                    "source_genome": best_source["source_genome"],
                    "species": best_source["species"],
                    "genus": next(iter(genera)),
                }
            )
            writer.writerow(row)
            write_record(fasta_handle, query_id, sequence)
            accepted += 1
            counts["accepted"] += 1

    summary = {
        "query_records": len(sequences),
        "accepted_evaluable_contigs": accepted,
        "coverage_fraction": accepted / len(sequences) if sequences else 0.0,
        "outcomes": dict(sorted(counts.items())),
        "policy": {
            "minimum_identity_percent": min_identity,
            "minimum_query_coverage_percent": min_query_coverage,
            "near_best_bitscore_fraction": near_best_fraction,
            "required_consensus_rank": "genus",
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--blast-hits", type=Path, required=True)
    parser.add_argument("--source-metadata", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-fasta", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--min-identity", type=float, default=97.0)
    parser.add_argument("--min-query-coverage", type=float, default=95.0)
    parser.add_argument("--near-best-fraction", type=float, default=0.99)
    args = parser.parse_args()
    summary = run(
        args.queries,
        args.blast_hits,
        args.source_metadata,
        args.output_manifest,
        args.output_fasta,
        args.summary,
        args.min_identity,
        args.min_query_coverage,
        args.near_best_fraction,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

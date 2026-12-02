#!/usr/bin/env python3
"""Assign rank-aware truth from near-best hits to the full source panel."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from blastbert.utils.io import read_fasta


RANKS = ("Domain", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--near-best-fraction", type=float, default=0.99)
    args = parser.parse_args()
    sources = {row["record_id"]: row for row in csv.DictReader(args.taxonomy.open())}
    hits: dict[str, list[tuple[float, float, float, str]]] = defaultdict(list)
    with args.hits.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 13:
                continue
            query, subject = fields[:2]
            hits[query].append((float(fields[12]), float(fields[2]), float(fields[6]), subject))
    rows = []
    for query_id, sequence in read_fasta(args.queries):
        ordered = sorted(hits.get(query_id, []), reverse=True)
        row = {"dataset": args.dataset, "query_id": query_id, "length_bp": len(sequence),
               "truth_status": "unresolved_no_source_hit", "exclusion_species_taxid": "",
               "best_subject_id": "", "best_bitscore": "", "near_best_subjects": 0,
               **{rank: "Unknown" for rank in RANKS}}
        if ordered:
            best = ordered[0]
            cutoff = best[0] * args.near_best_fraction
            near = [item for item in ordered if item[0] >= cutoff]
            best_source = sources[best[3]]
            row.update({"truth_status": "assigned_source_alignment",
                        "exclusion_species_taxid": best_source["species_taxid"],
                        "best_subject_id": best[3], "best_bitscore": f"{best[0]:.3f}",
                        "near_best_subjects": len(near)})
            shared = True
            for rank in RANKS:
                values = {sources[item[3]][rank] for item in near}
                if shared and len(values) == 1 and "Unknown" not in values:
                    row[rank] = next(iter(values))
                else:
                    shared = False
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    assigned = sum(row["truth_status"] == "assigned_source_alignment" for row in rows)
    print(json.dumps({"dataset": args.dataset, "queries": len(rows), "assigned": assigned,
                      "coverage": assigned / len(rows),
                      "rank_coverage": {rank: sum(row[rank] != "Unknown" for row in rows) / len(rows)
                                        for rank in RANKS}}, indent=2))


if __name__ == "__main__":
    main()

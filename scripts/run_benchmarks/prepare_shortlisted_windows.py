#!/usr/bin/env python3
"""Create and finalize per-benchmark windows after whole-genome shortlisting."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


REF_RE = re.compile(r"^(g\d{6})_c")
WIN_RE = re.compile(r"^(g\d{6})__c\d{6}__w\d{6}$")


def fasta_records(path: Path, compressed: bool = False):
    opener = gzip.open if compressed else open
    with opener(path, "rt") as handle:
        header = None
        seq = []
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header.split()[0], "".join(seq)
                header = line[1:].strip(); seq = []
            else:
                seq.append(line.strip())
        if header is not None:
            yield header.split()[0], "".join(seq)


def write_seq(handle, identifier: str, sequence: str) -> None:
    handle.write(f">{identifier}\n")
    for start in range(0, len(sequence), 80):
        handle.write(sequence[start:start + 80] + "\n")


def load_shortlist(hits: Path, size: int) -> dict[str, list[tuple[str, float]]]:
    scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with hits.open() as handle:
        for line in handle:
            f = line.rstrip().split("\t")
            if len(f) != 12:
                continue
            match = REF_RE.match(f[1].removeprefix("lcl|"))
            if match:
                scores[f[0]][match.group(1)] += float(f[11])
    return {
        query: sorted(values.items(), key=lambda x: (-x[1], x[0]))[:size]
        for query, values in scores.items()
    }


def prepare(args) -> None:
    delimiter = "\t" if args.manifest.suffix == ".tsv" else ","
    with args.manifest.open(newline="") as handle:
        manifest = {row["reference_id"]: row for row in csv.DictReader(handle, delimiter=delimiter)}
    shortlists = load_shortlist(args.genome_hits, args.shortlist_size)
    candidates = sorted({ref for values in shortlists.values() for ref, _ in values})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "shortlist.tsv").open("w") as out:
        out.write("query_id\treference_id\tshortlist_rank\tshortlist_score\n")
        for query, values in sorted(shortlists.items()):
            for rank, (ref, score) in enumerate(values, 1):
                out.write(f"{query}\t{ref}\t{rank}\t{score:.6f}\n")
    windows_by_ref: dict[str, list[str]] = defaultdict(list)
    count = 0
    with (args.output / "candidate_windows.fasta").open("w") as fasta, \
         (args.output / "candidate_windows.tsv").open("w") as table:
        table.write("window_id\treference_id\tcontig_index\twindow_index\tstart\tend\n")
        for ref in candidates:
            row = manifest[ref]
            source = args.download_root / "genome" / f"{row['assembly_accession']}_genomic.fna.gz"
            for contig_index, (_, sequence) in enumerate(fasta_records(source, compressed=True)):
                for window_index, start in enumerate(range(0, len(sequence), args.window_size)):
                    end = min(start + args.window_size, len(sequence))
                    window_id = f"{ref}__c{contig_index:06d}__w{window_index:06d}"
                    write_seq(fasta, window_id, sequence[start:end])
                    table.write(f"{window_id}\t{ref}\t{contig_index}\t{window_index}\t{start}\t{end}\n")
                    windows_by_ref[ref].append(window_id); count += 1
    (args.output / "prepare_summary.json").write_text(json.dumps({
        "queries_with_candidates": len(shortlists), "candidate_assemblies": len(candidates),
        "candidate_windows": count, "shortlist_size": args.shortlist_size,
        "window_size": args.window_size,
    }, indent=2) + "\n")


def finalize(args) -> None:
    shortlist: dict[str, list[tuple[str, float]]] = defaultdict(list)
    with (args.output / "shortlist.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            shortlist[row["query_id"]].append((row["reference_id"], float(row["shortlist_score"])))
    windows_by_ref: dict[str, list[str]] = defaultdict(list)
    with (args.output / "candidate_windows.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            windows_by_ref[row["reference_id"]].append(row["window_id"])
    best: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    with args.window_hits.open() as handle:
        for line in handle:
            f = line.rstrip().split("\t")
            if len(f) != 12:
                continue
            window = f[1].removeprefix("lcl|")
            match = WIN_RE.match(window)
            if not match:
                continue
            prior = best[f[0]][match.group(1)].get(window, float("-inf"))
            best[f[0]][match.group(1)][window] = max(prior, float(f[11]))
    selected: set[str] = set()
    fallback_pairs = 0
    with (args.output / "retrieval_plan.tsv").open("w") as plan:
        plan.write("query_id\treference_id\tshortlist_score\twindow_alignment_score\tselection_source\twindow_ids\n")
        for query, candidates in sorted(shortlist.items()):
            for ref, shortlist_score in candidates:
                hits = best[query].get(ref, {})
                if hits:
                    ordered = sorted(hits.items(), key=lambda x: (-x[1], x[0]))[:args.window_cap]
                    ids = [item[0] for item in ordered]
                    window_score = sum(item[1] for item in ordered)
                    source = "alignment"
                else:
                    available = windows_by_ref[ref]
                    if len(available) <= args.window_cap:
                        indices = list(range(len(available)))
                    else:
                        indices = sorted({round(i * (len(available) - 1) / (args.window_cap - 1)) for i in range(args.window_cap)})
                    ids = [available[i] for i in indices]
                    window_score = 0.0; source = "spatial_fallback"; fallback_pairs += 1
                selected.update(ids)
                plan.write(f"{query}\t{ref}\t{shortlist_score:.6f}\t{window_score:.6f}\t{source}\t{','.join(ids)}\n")
    with (args.output / "selected_windows.fasta").open("w") as output:
        found = 0
        for identifier, sequence in fasta_records(args.output / "candidate_windows.fasta"):
            if identifier in selected:
                write_seq(output, identifier, sequence); found += 1
    if found != len(selected):
        raise ValueError(f"selected window recovery mismatch: {found} != {len(selected)}")
    (args.output / "finalize_summary.json").write_text(json.dumps({
        "selected_unique_windows": len(selected), "candidate_pairs": sum(map(len, shortlist.values())),
        "spatial_fallback_pairs": fallback_pairs, "window_cap": args.window_cap,
    }, indent=2) + "\n")
    (args.output / "WINDOWS_COMPLETE").touch()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "finalize"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--genome-hits", type=Path)
    p.add_argument("--window-hits", type=Path)
    p.add_argument("--download-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shortlist-size", type=int, default=25)
    p.add_argument("--window-size", type=int, default=1024)
    p.add_argument("--window-cap", type=int, default=128)
    args = p.parse_args()
    prepare(args) if args.mode == "prepare" else finalize(args)


if __name__ == "__main__":
    main()

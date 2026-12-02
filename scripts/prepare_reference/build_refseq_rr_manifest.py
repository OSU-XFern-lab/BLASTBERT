#!/usr/bin/env python3
"""Freeze the uncapped species-level RefSeq reference/representative manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


RANKS = ("domain", "kingdom", "phylum", "class", "order", "family", "genus", "species")


class Taxonomy:
    def __init__(self, directory: Path) -> None:
        self.parent, self.rank, self.name = {}, {}, {}
        with (directory / "nodes.dmp").open() as handle:
            for line in handle:
                f = [item.strip() for item in line.split("|")]
                self.parent[int(f[0])] = int(f[1]); self.rank[int(f[0])] = f[2]
        with (directory / "names.dmp").open() as handle:
            for line in handle:
                f = [item.strip() for item in line.split("|")]
                if f[3] == "scientific name": self.name[int(f[0])] = f[1]

    def lineage(self, taxid: int) -> dict[str, int]:
        result, seen, current = {}, set(), int(taxid)
        while current in self.parent and current not in seen:
            seen.add(current); result.setdefault(self.rank.get(current, ""), current)
            parent = self.parent[current]
            if parent == current: break
            current = parent
        if "domain" not in result and "superkingdom" in result:
            result["domain"] = result["superkingdom"]
        return result


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly-summary", type=Path, required=True)
    parser.add_argument("--taxdump", type=Path, required=True)
    parser.add_argument("--external-species", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["mbarc26", "shakya64", "hm276d"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    taxonomy = Taxonomy(args.taxdump)
    benchmark_species: dict[str, set[int]] = defaultdict(set)
    for row in csv.DictReader(args.external_species.open()):
        if row["dataset"] not in args.benchmarks: continue
        lineage = taxonomy.lineage(int(row["ncbi_species_taxid"]))
        benchmark_species[row["dataset"]].add(lineage.get("species", int(row["ncbi_species_taxid"])))
    excluded = set().union(*benchmark_species.values())

    with args.assembly_summary.open() as handle:
        for line in handle:
            if line.startswith("#assembly_accession"):
                fields = line[1:].rstrip("\n").split("\t"); break
        else: raise ValueError("Assembly summary header was not found")
        rows = csv.DictReader(handle, fieldnames=fields, delimiter="\t")
        category = {"reference genome": 2, "representative genome": 1}
        level = {"Complete Genome": 3, "Chromosome": 2, "Scaffold": 1, "Contig": 0}
        best: dict[int, tuple[tuple[object, ...], dict[str, str]]] = {}
        for row in rows:
            if not (row["version_status"] == "latest" and row["group"] in {"bacteria", "archaea"}
                    and row["refseq_category"] in category and row["ftp_path"] != "na"):
                continue
            species_taxid = int(row["species_taxid"])
            score = (category[row["refseq_category"]], level.get(row["assembly_level"], -1),
                     -int(row.get("contig_count") or 10**9), row["assembly_accession"])
            if species_taxid not in best or score > best[species_taxid][0]:
                best[species_taxid] = (score, row)

    selected = []
    for species_taxid, (_, row) in sorted(best.items()):
        if species_taxid in excluded: continue
        lineage = taxonomy.lineage(int(row["taxid"]))
        stem = row["ftp_path"].rstrip("/").rsplit("/", 1)[-1]
        item = {
            "reference_id": f"g{len(selected):06d}", "assembly_accession": row["assembly_accession"],
            "taxid": row["taxid"], "species_taxid": species_taxid, "organism_name": row["organism_name"],
            "refseq_category": row["refseq_category"], "assembly_level": row["assembly_level"],
            "genome_size": row["genome_size"], "contig_count": row["contig_count"],
            "ftp_path": row["ftp_path"],
            "genome_url": f"{row['ftp_path'].rstrip('/')}/{stem}_genomic.fna.gz",
            "protein_url": f"{row['ftp_path'].rstrip('/')}/{stem}_protein.faa.gz",
        }
        for rank in RANKS:
            tid = lineage.get(rank)
            item[rank.title()] = taxonomy.name.get(tid, "Unknown") if tid else "Unknown"
        selected.append(item)

    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    (args.output / "accessions.txt").write_text("\n".join(row["assembly_accession"] for row in selected) + "\n")

    retained_by_rank = {rank: {row[rank.title()] for row in selected if row[rank.title()] != "Unknown"} for rank in RANKS}
    audit = []
    for benchmark in args.benchmarks:
        for species_taxid in sorted(benchmark_species[benchmark]):
            lineage = taxonomy.lineage(species_taxid)
            record = {"benchmark": benchmark, "query_species_taxid": species_taxid,
                      "query_species": taxonomy.name.get(species_taxid, "Unknown")}
            genus = taxonomy.name.get(lineage.get("genus"), "Unknown")
            record["same_genus_alternative_species"] = sum(row["Genus"] == genus for row in selected)
            for rank in RANKS[:-1]:
                label = taxonomy.name.get(lineage.get(rank), "Unknown")
                record[f"{rank}_supported"] = int(label != "Unknown" and label in retained_by_rank[rank])
            audit.append(record)
    with (args.output / "ancestral_coverage.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit[0])); writer.writeheader(); writer.writerows(audit)
    summary = {
        "definition": "one best current RefSeq reference/representative bacterial or archaeal assembly per species",
        "benchmarks": args.benchmarks, "excluded_species_union": len(excluded),
        "genomes": len(selected), "bases": sum(int(row["genome_size"]) for row in selected),
        "assembly_levels": dict(Counter(row["assembly_level"] for row in selected)),
        "manifest_sha256": checksum(manifest),
    }
    (args.output / "manifest_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

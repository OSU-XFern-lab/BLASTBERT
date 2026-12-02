#!/usr/bin/env python3
"""Materialize deterministic nucleotide or protein FASTA from frozen RefSeq files."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


def fasta_records(path: Path):
    with gzip.open(path, "rt") as handle:
        header = None
        seq = []
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq)
                header = line[1:].strip()
                seq = []
            else:
                seq.append(line.strip())
        if header is not None:
            yield header, "".join(seq)


def write_sequence(handle, identifier: str, sequence: str) -> None:
    handle.write(f">{identifier}\n")
    for start in range(0, len(sequence), 80):
        handle.write(sequence[start:start + 80] + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--download-root", type=Path, required=True)
    p.add_argument("--kind", choices=("genome", "protein"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    delimiter = "\t" if args.manifest.suffix == ".tsv" else ","
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    suffix = "genomic.fna.gz" if args.kind == "genome" else "protein.faa.gz"
    output_name = "reference.fna" if args.kind == "genome" else "reference.faa"
    output = args.output_dir / output_name
    mapping = args.output_dir / ("nucleotide_records.tsv" if args.kind == "genome" else "protein_taxids.tsv")
    cat_mapping = args.output_dir / "cat_accession2taxid.tsv" if args.kind == "protein" else None
    tmp_output = output.with_suffix(output.suffix + ".part")
    tmp_mapping = mapping.with_suffix(mapping.suffix + ".part")
    tmp_cat_mapping = cat_mapping.with_suffix(cat_mapping.suffix + ".part") if cat_mapping else None
    records = residues = 0
    digest = hashlib.sha256()
    cat_handle = tmp_cat_mapping.open("w") if tmp_cat_mapping else None
    try:
      with tmp_output.open("w") as fasta, tmp_mapping.open("w") as metadata:
        if args.kind == "genome":
            metadata.write("record_id\treference_id\tassembly_accession\ttaxid\tspecies_taxid\toriginal_id\n")
        elif cat_handle:
            cat_handle.write("accession.version\ttaxid\n")
        for assembly_index, row in enumerate(rows):
            path = args.download_root / args.kind / f"{row['assembly_accession']}_{suffix}"
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
            for sequence_index, (original_header, sequence) in enumerate(fasta_records(path)):
                prefix = "c" if args.kind == "genome" else "p"
                base_id = f"{row['reference_id']}_{prefix}{sequence_index:06d}"
                if args.kind == "genome":
                    record_id = f"{base_id}|kraken:taxid|{row['taxid']}"
                    metadata.write(
                        f"{base_id}\t{row['reference_id']}\t{row['assembly_accession']}\t"
                        f"{row['taxid']}\t{row['species_taxid']}\t{original_header.split()[0]}\n"
                    )
                else:
                    record_id = base_id
                    metadata.write(f"{record_id}\t{row['taxid']}\n")
                    cat_handle.write(f"{record_id}\t{row['taxid']}\n")
                write_sequence(fasta, record_id, sequence)
                digest.update(record_id.encode()); digest.update(b"\0"); digest.update(sequence.encode())
                records += 1
                residues += len(sequence)
            if (assembly_index + 1) % 1000 == 0:
                print(f"assemblies={assembly_index + 1} records={records} residues={residues}", flush=True)
    finally:
        if cat_handle:
            cat_handle.close()
    tmp_output.replace(output)
    tmp_mapping.replace(mapping)
    if tmp_cat_mapping and cat_mapping:
        tmp_cat_mapping.replace(cat_mapping)
    summary = {
        "kind": args.kind, "assemblies": len(rows), "records": records,
        "residues": residues, "content_sha256": digest.hexdigest(),
        "fasta": str(output), "mapping": str(mapping),
    }
    (args.output_dir / f"{args.kind}_materialization.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / f"{args.kind.upper()}_MATERIALIZED").touch()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

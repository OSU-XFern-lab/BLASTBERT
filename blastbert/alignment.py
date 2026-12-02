from __future__ import annotations

import shutil
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .reference import ReferenceBundle
from .taxonomy import TAXONOMIC_RANKS, conservative_lca


OUTFMT = "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore"


@dataclass(frozen=True)
class BlastHit:
    query_id: str
    subject_id: str
    percent_identity: float
    alignment_length: int
    mismatches: int
    gap_opens: int
    query_start: int
    query_end: int
    subject_start: int
    subject_end: int
    evalue: float
    bitscore: float

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_blast_id(value: str) -> str:
    return value[4:] if value.startswith("lcl|") else value


def parse_blast_output(text: str) -> list[BlastHit]:
    hits: list[BlastHit] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 12:
            raise ValueError(f"Malformed BLAST output at line {line_number}: expected 12 fields")
        hits.append(
            BlastHit(
                query_id=_clean_blast_id(fields[0]),
                subject_id=_clean_blast_id(fields[1]),
                percent_identity=float(fields[2]),
                alignment_length=int(fields[3]),
                mismatches=int(fields[4]),
                gap_opens=int(fields[5]),
                query_start=int(fields[6]),
                query_end=int(fields[7]),
                subject_start=int(fields[8]),
                subject_end=int(fields[9]),
                evalue=float(fields[10]),
                bitscore=float(fields[11]),
            )
        )
    return hits


class BlastAligner:
    def __init__(self, num_threads: int = 4, required_version: str | None = "2.17.0") -> None:
        executable = shutil.which("blastn")
        if executable is None:
            raise RuntimeError("Required executable 'blastn' was not found on PATH")
        self.executable = executable
        self.num_threads = int(num_threads)
        version_output = subprocess.run([executable, '-version'], check=True, capture_output=True, text=True).stdout
        match = re.search(r'blastn:\s*([\d.]+)', version_output)
        self.version = match.group(1) if match else version_output.strip()
        if required_version is not None and self.version != required_version:
            raise RuntimeError(f'Requested BLAST {required_version}; found {self.version}. Use the pinned environment.')

    def search(
        self,
        query_fasta: Path | str,
        database: Path | str,
        *,
        evalue: float,
        max_target_seqs: int | None,
        task: str = "blastn",
    ) -> list[BlastHit]:
        command = [
            self.executable,
            "-task",
            task,
            "-query",
            str(query_fasta),
            "-db",
            str(database),
            "-evalue",
            str(evalue),
            "-outfmt",
            OUTFMT,
            "-num_threads",
            str(self.num_threads),
        ]
        if max_target_seqs is not None:
            command.extend(["-max_target_seqs", str(max_target_seqs)])
        try:
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"blastn failed against {database}: {exc.stderr.strip()}") from exc
        return parse_blast_output(completed.stdout)


def group_hits(hits: Iterable[BlastHit]) -> dict[str, list[BlastHit]]:
    grouped: dict[str, list[BlastHit]] = defaultdict(list)
    for hit in hits:
        grouped[hit.query_id].append(hit)
    for query_hits in grouped.values():
        query_hits.sort(key=lambda hit: (-hit.bitscore, hit.evalue, hit.subject_id))
    return dict(grouped)


def conservative_alignment_prefix(
    hits: Sequence[BlastHit],
    bundle: ReferenceBundle,
    *,
    bitscore_floor: float = 50.0,
    top_percent: float = 10.0,
    min_support: int = 1,
) -> tuple[dict[str, str], list[BlastHit]]:
    """Apply the experiment's bitscore floor and top-10%-of-best unanimous LCA."""
    eligible = [hit for hit in hits if hit.bitscore >= bitscore_floor]
    if not eligible:
        return conservative_lca([], bundle.taxonomy), []
    threshold = max(hit.bitscore for hit in eligible) * (1.0 - top_percent / 100.0)
    selected = [hit for hit in eligible if hit.bitscore >= threshold]
    if len(selected) < min_support:
        return conservative_lca([], bundle.taxonomy), selected
    genome_ids = [bundle.genome_key_to_id[hit.subject_id] for hit in selected if hit.subject_id in bundle.genome_key_to_id]
    return conservative_lca(genome_ids, bundle.taxonomy, TAXONOMIC_RANKS), selected

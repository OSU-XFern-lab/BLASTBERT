from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence


TAXONOMIC_RANKS = ("Domain", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")
UNKNOWN = "Unknown"


def clean_label(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return UNKNOWN
    label = str(value).strip()
    return UNKNOWN if not label or label.lower() in {"nan", "none", "unknown"} else label


def unknown_taxonomy(ranks: Sequence[str] = TAXONOMIC_RANKS) -> dict[str, str]:
    return {rank: UNKNOWN for rank in ranks}


def load_taxonomy_csv(
    csv_path: Path | str,
    id_column: str = "genome_id",
    ranks: Sequence[str] = TAXONOMIC_RANKS,
) -> dict[str, dict[str, str]]:
    with Path(csv_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or id_column not in reader.fieldnames:
            raise ValueError(f"Taxonomy CSV is missing ID column {id_column!r}")
        result: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            record_id = str(row.get(id_column, "")).strip()
            if not record_id:
                raise ValueError(f"Taxonomy ID is empty at line {line_number}")
            if record_id in result:
                raise ValueError(f"Duplicate taxonomy ID {record_id!r} at line {line_number}")
            result[record_id] = {rank: clean_label(row.get(rank)) for rank in ranks}
    return result


def conservative_lca(
    genome_ids: Iterable[str],
    taxonomy: Mapping[str, Mapping[str, str]],
    ranks: Sequence[str] = TAXONOMIC_RANKS,
) -> dict[str, str]:
    """Return the unanimous taxonomic prefix shared by all mapped genomes."""
    paths = [taxonomy[g] for g in dict.fromkeys(genome_ids) if g in taxonomy]
    result = unknown_taxonomy(ranks)
    if not paths:
        return result
    for rank in ranks:
        labels = {clean_label(path.get(rank)) for path in paths}
        # A globally absent rank (commonly Kingdom in microbial tables) is a
        # gap, not a disagreement; continue to the next available rank.
        if labels == {UNKNOWN}:
            continue
        if len(labels) != 1 or UNKNOWN in labels:
            break
        result[rank] = labels.pop()
    return result


def deepest_assigned_rank(path: Mapping[str, str], ranks: Sequence[str] = TAXONOMIC_RANKS) -> str | None:
    assigned = [rank for rank in ranks if clean_label(path.get(rank)) != UNKNOWN]
    return assigned[-1] if assigned else None

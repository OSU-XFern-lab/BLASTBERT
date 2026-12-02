from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Iterable, Iterator, Sequence, Tuple


IUPAC_DNA = frozenset("ACGTRYSWKMBDHVN")


def fasta_id(header: str) -> str:
    """Return the first whitespace-delimited FASTA header token."""
    return str(header).lstrip(">").split(None, 1)[0]


def normalize_dna(sequence: str) -> str:
    seq = re.sub(r"\s+", "", str(sequence)).upper().replace("U", "T")
    invalid = sorted(set(seq) - IUPAC_DNA)
    if not seq:
        raise ValueError("DNA sequence is empty")
    if invalid:
        raise ValueError(f"DNA sequence contains unsupported characters: {''.join(invalid)}")
    return seq


def read_fasta(path: Path | str) -> Iterator[Tuple[str, str]]:
    """Stream ``(id, normalized_sequence)`` records from FASTA."""
    path = Path(path)
    header: str | None = None
    parts: list[str] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield fasta_id(header), normalize_dna("".join(parts))
                header, parts = line, []
            else:
                if header is None:
                    raise ValueError(f"{path}:{line_number}: sequence appears before a FASTA header")
                parts.append(line)
    if header is not None:
        yield fasta_id(header), normalize_dna("".join(parts))


def iter_windows(sequence: str, window_size: int, stride: int) -> Iterator[Tuple[int, int, str]]:
    """Yield complete coverage windows, including a final short remainder."""
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    seq = normalize_dna(sequence)
    for start in range(0, len(seq), stride):
        end = min(start + window_size, len(seq))
        if start >= len(seq):
            break
        yield start, end, seq[start:end]
        if end == len(seq):
            break


def write_fasta(path: Path | str, records: Iterable[Tuple[str, str]], width: int = 80) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record_id, sequence in records:
            handle.write(f">{record_id}\n")
            seq = normalize_dna(sequence)
            for offset in range(0, len(seq), width):
                handle.write(seq[offset : offset + width] + "\n")


def read_json(path: Path | str) -> dict:
    with Path(path).open() as handle:
        return json.load(handle)


def write_json(path: Path | str, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_jsonl(path: Path | str) -> Iterator[dict]:
    with Path(path).open() as handle:
        for line_number, raw in enumerate(handle, start=1):
            if raw.strip():
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RankedGenome:
    genome_id: str
    score: float
    shortlist_score: float
    selected_windows: int
    aggregate_bitscore: float

    def to_dict(self) -> dict:
        return asdict(self)

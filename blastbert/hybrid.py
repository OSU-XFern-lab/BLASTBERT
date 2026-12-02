from __future__ import annotations

import math
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from .taxonomy import TAXONOMIC_RANKS, UNKNOWN, clean_label
from .types import RankedGenome


def recursive_weighted_vote(
    blast_prefix: Mapping[str, str],
    ranking: Sequence[RankedGenome],
    reference_taxonomy: Mapping[str, Mapping[str, str]],
    ranks: Sequence[str] | None = None,
) -> tuple[dict[str, str], str]:
    """Keep the BLAST prefix, then fill descendants with conditional weighted votes."""
    if ranks is None:
        ranks = tuple(
            rank
            for rank in TAXONOMIC_RANKS
            if any(clean_label(path.get(rank)) != UNKNOWN for path in reference_taxonomy.values())
        )
    result = {rank: clean_label(blast_prefix.get(rank)) for rank in TAXONOMIC_RANKS}
    first_unknown = next((index for index, rank in enumerate(ranks) if result[rank] == UNKNOWN), None)
    if first_unknown is None:
        return result, "blast_only"
    candidates = [
        (reference_taxonomy[item.genome_id], max(0.0, float(item.score)))
        for item in ranking
        if item.genome_id in reference_taxonomy and math.isfinite(item.score) and item.score > 0
    ]
    if not candidates:
        return result, "abstain_no_embedding_candidates"

    filled = False
    for index in range(first_unknown, len(ranks)):
        rank = ranks[index]
        parents = ranks[:index]
        votes: dict[str, float] = defaultdict(float)
        for taxonomy, weight in candidates:
            if not all(clean_label(taxonomy.get(parent)) == result[parent] for parent in parents):
                continue
            label = clean_label(taxonomy.get(rank))
            if label != UNKNOWN:
                votes[label] += weight
        if not votes:
            for descendant in ranks[index:]:
                result[descendant] = UNKNOWN
            break
        result[rank] = max(votes.items(), key=lambda item: (item[1], item[0]))[0]
        filled = True
    source = f"embedding_weighted_vote_from_{ranks[first_unknown]}" if filled else "abstain_no_prefix_match"
    return result, source


def stable_softmax(values: Sequence[float], temperature: float = 0.05) -> np.ndarray:
    if not values:
        return np.empty(0, dtype=float)
    scaled = np.asarray(values, dtype=float) / max(float(temperature), 1e-8)
    scaled -= scaled.max()
    weights = np.exp(scaled)
    return weights / weights.sum()


def weighted_support(
    predicted_path: Mapping[str, str],
    ranking: Sequence[RankedGenome],
    reference_taxonomy: Mapping[str, Mapping[str, str]],
    rank: str,
    *,
    ranks: Sequence[str] = TAXONOMIC_RANKS,
    temperature: float = 0.05,
) -> float:
    """Similarity mass supporting the predicted label, conditional on its parent path."""
    rank_index = ranks.index(rank)
    parents = ranks[:rank_index]
    labeled: list[tuple[str, float]] = []
    for item in ranking:
        taxonomy = reference_taxonomy.get(item.genome_id)
        if taxonomy is None:
            continue
        if not all(clean_label(taxonomy.get(parent)) == clean_label(predicted_path.get(parent)) for parent in parents):
            continue
        label = clean_label(taxonomy.get(rank))
        if label != UNKNOWN:
            labeled.append((label, float(item.score)))
    if not labeled:
        return 0.0
    positive = np.asarray([max(0.0, score) for _, score in labeled], dtype=float)
    weights = positive / positive.sum() if positive.sum() > 0 else stable_softmax(
        [score for _, score in labeled], temperature
    )
    predicted = clean_label(predicted_path.get(rank))
    return float(sum(weight for (label, _), weight in zip(labeled, weights) if label == predicted))

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from .alignment import BlastHit
from .config import DEFAULTS
from .models.attention import MultiHeadBilinearAttention
from .reference import ReferenceBundle
from .taxonomy import UNKNOWN, clean_label
from .types import RankedGenome


def _cosine(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    denominator = np.linalg.norm(vector) * np.linalg.norm(matrix, axis=1)
    return (matrix @ vector / np.maximum(denominator, 1e-9)).astype(np.float32)


class GenomeRetriever:
    """Window-first retrieval, with explicit legacy genome-first compatibility."""

    def __init__(
        self,
        bundle: ReferenceBundle,
        *,
        pooling: str = "max",
        attention_checkpoint: Path | str | None = None,
        device: str = "cuda",
        top_windows_per_genome: int = DEFAULTS['top_windows_per_genome'],
        shortlist_size: int = DEFAULTS['shortlist_size'],
        ranking_top_k: int = DEFAULTS['ranking_top_k'],
        max_candidates: int | None = None,
        retrieval_mode: str = DEFAULTS['retrieval_mode'],
        spatial_window_cap: int = DEFAULTS['spatial_window_cap'],
        window_evalue: float = DEFAULTS['window_evalue'],
    ) -> None:
        if pooling not in {"max", "mean", "attn"}:
            raise ValueError("pooling must be one of: max, mean, attn")
        if pooling == "attn" and attention_checkpoint is None:
            raise ValueError("attention pooling requires --attention-checkpoint")
        requested = torch.device(device)
        self.device = requested if requested.type != "cuda" or torch.cuda.is_available() else torch.device("cpu")
        self.bundle = bundle
        self.pooling = pooling
        self.top_windows_per_genome = int(top_windows_per_genome)
        self.shortlist_size = int(shortlist_size)
        self.ranking_top_k = int(ranking_top_k)
        self.max_candidates = max_candidates
        if retrieval_mode not in {'window_first', 'genome_first'}:
            raise ValueError('retrieval_mode must be window_first or genome_first')
        if min(top_windows_per_genome, shortlist_size, ranking_top_k, spatial_window_cap) <= 0:
            raise ValueError('Window and genome caps must be positive')
        if max_candidates is not None and max_candidates <= 0:
            raise ValueError('max_candidates must be positive')
        self.retrieval_mode = retrieval_mode
        self.spatial_window_cap = int(spatial_window_cap)
        self.window_evalue = float(window_evalue)
        self.last_candidate_source = 'not_run'
        self.attention = (
            MultiHeadBilinearAttention.from_checkpoint(
                attention_checkpoint, embedding_dim=bundle.embedding_dim, device=self.device
            )
            if attention_checkpoint is not None
            else None
        )

    def _selected_windows(
        self, hits: Sequence[BlastHit], eligible: Callable[[str], bool]
    ) -> dict[str, tuple[np.ndarray, float]]:
        best_per_window: dict[str, dict[int, float]] = defaultdict(dict)
        for hit in hits:
            if not np.isfinite(hit.bitscore) or not np.isfinite(hit.evalue) or hit.evalue > self.window_evalue:
                continue
            record = self.bundle.resolve_window(hit.subject_id)
            if record is None or not eligible(record.genome_id):
                continue
            if not 0 <= record.window_index < len(self.bundle.load_genome_embeddings(record.genome_id)):
                continue
            previous = best_per_window[record.genome_id].get(record.window_index, float("-inf"))
            best_per_window[record.genome_id][record.window_index] = max(previous, hit.bitscore)
        selected: dict[str, tuple[np.ndarray, float]] = {}
        aggregates: list[tuple[str, float]] = []
        for genome_id, scores in best_per_window.items():
            ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[: self.top_windows_per_genome]
            indices = np.asarray([index for index, _ in ordered], dtype=np.int64)
            aggregate = float(sum(score for _, score in ordered))
            selected[genome_id] = (indices, aggregate)
            aggregates.append((genome_id, aggregate))
        if self.max_candidates is not None and len(selected) > self.max_candidates:
            keep = {genome_id for genome_id, _ in sorted(aggregates, key=lambda item: (-item[1], item[0]))[: self.max_candidates]}
            selected = {genome_id: value for genome_id, value in selected.items() if genome_id in keep}
        return selected

    def _alignment_shortlist(
        self, hits: Sequence[BlastHit], eligible: Callable[[str], bool]
    ) -> list[tuple[str, float]]:
        """Return unique genomes ordered by whole-reference BLAST evidence."""
        aggregate: dict[str, float] = defaultdict(float)
        for hit in hits:
            genome_id = self.bundle.genome_key_to_id.get(hit.subject_id)
            if genome_id is not None and eligible(genome_id):
                aggregate[genome_id] += float(hit.bitscore)
        ordered = sorted(aggregate.items(), key=lambda item: (-item[1], item[0]))
        if self.max_candidates is not None:
            ordered = ordered[: self.max_candidates]
        return ordered[: self.shortlist_size]

    def _fallback_indices(self, n_windows: int) -> np.ndarray:
        """Frozen no-hit fallback: up to 128 evenly spaced full-record windows."""
        cap = self.top_windows_per_genome
        if n_windows <= cap:
            return np.arange(n_windows, dtype=np.int64)
        return np.linspace(0, n_windows - 1, num=cap, dtype=np.int64)

    @torch.inference_mode()
    def _score(self, query: np.ndarray, windows: np.ndarray) -> float:
        if self.pooling in {"max", "mean"}:
            similarities = _cosine(query, windows)
            return float(similarities.max() if self.pooling == "max" else similarities.mean())
        assert self.attention is not None
        query_tensor = torch.from_numpy(np.asarray(query, dtype=np.float32))[None, :].to(self.device)
        window_tensor = torch.from_numpy(np.asarray(windows, dtype=np.float32))[None, :, :].to(self.device)
        mask = torch.ones((1, window_tensor.shape[1]), dtype=torch.bool, device=self.device)
        _, attention_score, _ = self.attention.similarities(query_tensor, window_tensor, mask)
        return float(attention_score.item())

    def rank(
        self,
        query_embedding: np.ndarray,
        window_hits: Sequence[BlastHit],
        genome_hits: Sequence[BlastHit],
        *,
        prefix: Mapping[str, str] | None = None,
    ) -> list[RankedGenome]:
        known = {rank: clean_label(label) for rank, label in (prefix or {}).items()
                 if clean_label(label) != UNKNOWN}

        def eligible(genome_id: str) -> bool:
            if not known:
                return True
            lineage = self.bundle.taxonomy.get(genome_id, {})
            return all(clean_label(lineage.get(rank)) == label for rank, label in known.items())

        selected = self._selected_windows(window_hits, eligible)
        if self.retrieval_mode == 'window_first' and not selected:
            self.last_candidate_source = 'global_spatial_embedding_index'
            # Exhaustive exact scan, not an approximate-nearest-neighbor claim.
            ranked = []
            for genome_id in sorted(self.bundle.genome_id_to_key):
                if not eligible(genome_id):
                    continue
                windows = self.bundle.load_spatial_embeddings(genome_id, self.spatial_window_cap)
                if not len(windows):
                    continue
                score = float(_cosine(query_embedding, windows).max())
                if not np.isfinite(score):
                    continue
                ranked.append(RankedGenome(genome_id, score, score, len(windows), 0.0))
            ranked.sort(key=lambda item: (-item.score, item.genome_id))
            cap = min(self.shortlist_size, self.max_candidates or self.shortlist_size)
            candidates = ranked[:cap]
            if self.pooling != 'max':
                candidates = [RankedGenome(item.genome_id,
                    self._score(query_embedding, self.bundle.load_spatial_embeddings(item.genome_id, self.spatial_window_cap)),
                    item.shortlist_score, item.selected_windows, 0.0) for item in candidates]
                candidates.sort(key=lambda item: (-item.score, item.genome_id))
            return candidates[:self.ranking_top_k]
        if self.retrieval_mode == 'window_first':
            self.last_candidate_source = 'window_alignment'
            shortlist = sorted(((g, value[1]) for g, value in selected.items()),
                               key=lambda item: (-item[1], item[0]))[:self.shortlist_size]
        else:
            self.last_candidate_source = 'genome_alignment_legacy'
            shortlist = self._alignment_shortlist(genome_hits, eligible)
        screened: list[tuple[str, float, np.ndarray, float]] = []
        for genome_id, shortlist_score in shortlist:
            all_embeddings = self.bundle.load_genome_embeddings(genome_id)
            if genome_id in selected:
                indices, aggregate_bitscore = selected[genome_id]
            else:
                indices = self._fallback_indices(len(all_embeddings))
                aggregate_bitscore = 0.0
            windows = np.asarray(all_embeddings[indices], dtype=np.float32)
            screened.append((genome_id, shortlist_score, windows, aggregate_bitscore))

        ranked = [
            RankedGenome(
                genome_id=genome_id,
                score=self._score(query_embedding, windows),
                shortlist_score=shortlist_score,
                selected_windows=int(windows.shape[0]),
                aggregate_bitscore=aggregate_bitscore,
            )
            for genome_id, shortlist_score, windows, aggregate_bitscore in screened
        ]
        ranked = [item for item in ranked if np.isfinite(item.score)]
        ranked.sort(key=lambda item: (-item.score, item.genome_id))
        return ranked[: self.ranking_top_k]

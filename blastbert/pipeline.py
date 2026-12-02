from __future__ import annotations

import csv
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .alignment import BlastAligner, conservative_alignment_prefix, group_hits
from .config import DEFAULTS
from .confidence import ConfidenceModel, uncalibrated_confidence
from .encoders.dnabert2 import DNABert2Encoder
from .hybrid import recursive_weighted_vote
from .reference import ReferenceBundle
from .retrieval import GenomeRetriever
from .taxonomy import TAXONOMIC_RANKS, deepest_assigned_rank
from .utils.io import iter_windows, normalize_dna, read_fasta, write_jsonl, write_json


class BlastBertPipeline:
    """End-to-end BLAST prefix, DNABERT-2 retrieval, hybrid vote, and confidence."""

    def __init__(
        self,
        database: Path | str | ReferenceBundle,
        *,
        pooling: str = "max",
        attention_checkpoint: Path | str | None = None,
        confidence_model: Path | str | ConfidenceModel | None = None,
        device: str = "cuda",
        batch_size: int = 64,
        num_threads: int = 4,
        alignment_evalue: float = DEFAULTS['alignment_evalue'],
        alignment_max_targets: int = DEFAULTS['alignment_max_targets'],
        bitscore_floor: float = 50.0,
        top_percent: float = 10.0,
        min_support: int = 1,
        window_evalue: float = DEFAULTS['window_evalue'],
        window_max_targets: int = DEFAULTS['window_max_targets'],
        top_windows_per_genome: int = DEFAULTS['top_windows_per_genome'],
        shortlist_size: int = DEFAULTS['shortlist_size'],
        ranking_top_k: int = DEFAULTS['ranking_top_k'],
        spatial_window_cap: int = DEFAULTS['spatial_window_cap'],
        retrieval_mode: str = DEFAULTS['retrieval_mode'],
        alignment_task: str = DEFAULTS['alignment_task'],
        window_task: str = DEFAULTS['window_task'],
        required_blast_version: str | None = DEFAULTS['required_blast_version'],
        max_candidates: int | None = None,
        use_alignment_prefix: bool = True,
        encoder: DNABert2Encoder | None = None,
        aligner: BlastAligner | None = None,
    ) -> None:
        positive_integers = {
            "batch_size": batch_size,
            "alignment_max_targets": alignment_max_targets,
            "min_support": min_support,
            "window_max_targets": window_max_targets,
            "top_windows_per_genome": top_windows_per_genome,
            "shortlist_size": shortlist_size,
            "ranking_top_k": ranking_top_k,
            "spatial_window_cap": spatial_window_cap,
        }
        invalid = [name for name, value in positive_integers.items() if int(value) <= 0]
        if max_candidates is not None and max_candidates <= 0:
            invalid.append("max_candidates")
        if invalid:
            raise ValueError(f"These options must be positive: {', '.join(invalid)}")
        if alignment_evalue <= 0 or window_evalue <= 0:
            raise ValueError("BLAST E-values must be positive")
        if not 0 <= top_percent < 100:
            raise ValueError("top_percent must be in [0, 100)")
        self.bundle = database if isinstance(database, ReferenceBundle) else ReferenceBundle(database)
        self.aligner = aligner or BlastAligner(num_threads=num_threads, required_version=required_blast_version)
        self.encoder = encoder or DNABert2Encoder(
            model_id=self.bundle.model_id,
            revision=self.bundle.manifest.get("model_revision"),
            device=device,
            max_tokens=int(self.bundle.manifest["max_tokens"]),
        )
        encoder_model_id = getattr(self.encoder, "model_id", self.bundle.model_id)
        if encoder_model_id != self.bundle.model_id:
            raise ValueError(
                f"Query encoder {encoder_model_id!r} does not match reference encoder {self.bundle.model_id!r}"
            )
        self.retriever = GenomeRetriever(
            self.bundle,
            pooling=pooling,
            attention_checkpoint=attention_checkpoint,
            device=device,
            top_windows_per_genome=top_windows_per_genome,
            shortlist_size=shortlist_size,
            ranking_top_k=ranking_top_k,
            max_candidates=max_candidates,
            spatial_window_cap=spatial_window_cap,
            retrieval_mode=retrieval_mode,
            window_evalue=window_evalue,
        )
        if isinstance(confidence_model, ConfidenceModel):
            self.confidence_model = confidence_model
        elif confidence_model is not None:
            self.confidence_model = ConfidenceModel.load(confidence_model)
        else:
            self.confidence_model = None
        if self.confidence_model is not None and retrieval_mode == 'window_first':
            warnings.warn('A supplied calibrator must be validated on this new retrieval configuration; '
                          'historical CAMI calibration is not automatically transferable.', RuntimeWarning)
        calibrated_pooling = (
            str(self.confidence_model.metadata.get("pooling"))
            if self.confidence_model is not None and self.confidence_model.metadata.get("pooling")
            else None
        )
        if calibrated_pooling is not None and calibrated_pooling != pooling:
            raise ValueError(
                f"Confidence model was fitted for {calibrated_pooling!r} pooling, not {pooling!r}; "
                "supply a matching model or disable calibrated confidence"
            )
        self.batch_size = int(batch_size)
        self.alignment_evalue = float(alignment_evalue)
        self.alignment_max_targets = int(alignment_max_targets)
        self.bitscore_floor = float(bitscore_floor)
        self.top_percent = float(top_percent)
        self.min_support = int(min_support)
        self.window_evalue = float(window_evalue)
        self.window_max_targets = int(window_max_targets)
        self.use_alignment_prefix = bool(use_alignment_prefix)
        self.alignment_task = alignment_task
        self.window_task = window_task
        self.execution_settings = dict(
            profile=DEFAULTS['profile_id'], historical_benchmark_configuration=False,
            retrieval_mode=retrieval_mode, pooling=pooling,
            alignment_task=alignment_task, alignment_evalue=alignment_evalue,
            alignment_max_targets=alignment_max_targets, bitscore_floor=bitscore_floor,
            top_percent=top_percent, window_task=window_task, window_evalue=window_evalue,
            window_max_targets=window_max_targets, top_windows_per_genome=top_windows_per_genome,
            spatial_window_cap=spatial_window_cap, shortlist_size=shortlist_size,
            ranking_top_k=ranking_top_k, max_candidates=max_candidates,
            blast_version=getattr(self.aligner, 'version', 'injected_aligner_unverified'),
            use_alignment_prefix=self.use_alignment_prefix,
            retrieval_prefix_filter=True,
            confidence_model='supplied' if self.confidence_model else 'uncalibrated_support',
            model_id=self.bundle.model_id, model_revision=self.bundle.manifest.get('model_revision'),
            reference_created_at=self.bundle.manifest.get('created_at'),
            reference_genomes=self.bundle.manifest.get('n_genomes'),
            window_size=self.bundle.manifest.get('window_size'), stride=self.bundle.manifest.get('stride'),
            threads=num_threads, requested_encoder_device=device,
        )
        self.available_ranks = {
            rank
            for path in self.bundle.taxonomy.values()
            for rank in TAXONOMIC_RANKS
            if path.get(rank, "Unknown") != "Unknown"
        }

    def _embed_queries(self, query_records: Sequence[tuple[str, str]]) -> dict[str, np.ndarray]:
        chunks: list[str] = []
        owners: list[str] = []
        for query_id, sequence in query_records:
            for _, _, window in iter_windows(
                sequence,
                int(self.bundle.manifest["window_size"]),
                int(self.bundle.manifest["stride"]),
            ):
                chunks.append(window)
                owners.append(query_id)
        vectors = self.encoder.encode(chunks, batch_size=self.batch_size)
        if vectors.shape != (len(chunks), self.bundle.embedding_dim):
            raise RuntimeError(
                "Query encoder returned shape "
                f"{vectors.shape}; expected ({len(chunks)}, {self.bundle.embedding_dim})"
            )
        grouped: dict[str, list[np.ndarray]] = {query_id: [] for query_id, _ in query_records}
        for query_id, vector in zip(owners, vectors):
            grouped[query_id].append(vector)
        return {
            query_id: np.asarray(query_vectors, dtype=np.float32).mean(axis=0, dtype=np.float32)
            for query_id, query_vectors in grouped.items()
        }

    def annotate_fasta(self, path: Path | str) -> list[dict]:
        """Annotate all records in a plain or gzip-compressed FASTA."""
        return self.annotate(read_fasta(path))

    def annotate(self, queries: Iterable[tuple[str, str]]) -> list[dict]:
        query_records = [(str(query_id), normalize_dna(sequence)) for query_id, sequence in queries]
        if not query_records:
            raise ValueError("No query sequences were supplied")
        ids = [query_id for query_id, _ in query_records]
        if len(ids) != len(set(ids)):
            raise ValueError("Query IDs must be unique")
        query_embeddings = self._embed_queries(query_records)

        internal_to_original = {f"q{index:08d}": query_id for index, query_id in enumerate(ids)}
        original_to_internal = {value: key for key, value in internal_to_original.items()}
        with tempfile.TemporaryDirectory(prefix="blastbert_") as temporary:
            query_fasta = Path(temporary) / "queries.fasta"
            with query_fasta.open("w") as handle:
                for query_id, sequence in query_records:
                    handle.write(f">{original_to_internal[query_id]}\n{sequence}\n")
            alignment_hits = self.aligner.search(
                query_fasta,
                self.bundle.genome_blast_db,
                evalue=self.alignment_evalue,
                max_target_seqs=self.alignment_max_targets,
                task=self.alignment_task,
            )
            window_hits = self.aligner.search(
                query_fasta,
                self.bundle.window_blast_db,
                evalue=self.window_evalue,
                max_target_seqs=self.window_max_targets,
                task=self.window_task,
            )

        alignment_by_query = group_hits(alignment_hits)
        windows_by_query = group_hits(window_hits)
        outputs: list[dict] = []
        for query_id, sequence in query_records:
            internal_id = original_to_internal[query_id]
            prefix, lca_hits = conservative_alignment_prefix(
                alignment_by_query.get(internal_id, []),
                self.bundle,
                bitscore_floor=self.bitscore_floor,
                top_percent=self.top_percent,
                min_support=self.min_support,
            )
            vote_prefix = prefix if self.use_alignment_prefix else {
                rank: "Unknown" for rank in TAXONOMIC_RANKS
            }
            query_embedding = query_embeddings[query_id]
            ranking = self.retriever.rank(
                query_embedding,
                windows_by_query.get(internal_id, []),
                alignment_by_query.get(internal_id, []),
                prefix=prefix,
            )
            annotation, source = recursive_weighted_vote(vote_prefix, ranking, self.bundle.taxonomy)
            confidence = (
                self.confidence_model.estimate(
                    annotation, ranking, self.bundle.taxonomy, self.available_ranks
                )
                if self.confidence_model is not None
                else uncalibrated_confidence(
                    annotation, ranking, self.bundle.taxonomy, self.available_ranks
                )
            )
            selected_alignment_hits = []
            for hit in lca_hits:
                item = hit.to_dict()
                item["genome_id"] = self.bundle.genome_key_to_id.get(hit.subject_id, hit.subject_id)
                selected_alignment_hits.append(item)
            outputs.append(
                {
                    "query_id": query_id,
                    "execution_settings": self.execution_settings,
                    "length": len(sequence),
                    "annotation": annotation,
                    "annotation_source": source,
                    "alignment": {
                        "prefix": prefix,
                        "prefix_used_for_vote": self.use_alignment_prefix,
                        "deepest_rank": deepest_assigned_rank(prefix),
                        "n_hits_before_lca_filter": len(alignment_by_query.get(internal_id, [])),
                        "selected_hits": selected_alignment_hits,
                    },
                    "retrieval": {
                        "candidate_source": self.retriever.last_candidate_source,
                        "pooling": self.retriever.pooling,
                        "n_window_hits": len(windows_by_query.get(internal_id, [])),
                        "ranking": [item.to_dict() for item in ranking],
                    },
                    "confidence": confidence,
                }
            )
        return outputs

    @staticmethod
    def write_outputs(output_dir: Path | str, records: Sequence[dict]) -> tuple[Path, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        details_path = output_dir / "details.jsonl"
        table_path = output_dir / "annotations.tsv"
        manifest_path = output_dir / 'run_manifest.json'
        existing = [path for path in (details_path, table_path, manifest_path) if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing output files: {existing}")
        write_jsonl(details_path, records)
        fields = ["query_id", "length", "annotation_source", *TAXONOMIC_RANKS]
        fields.extend(f"{rank}_confidence" for rank in TAXONOMIC_RANKS)
        fields.extend(f"{rank}_support" for rank in TAXONOMIC_RANKS)
        with table_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for record in records:
                row = {
                    "query_id": record["query_id"],
                    "length": record["length"],
                    "annotation_source": record["annotation_source"],
                }
                row.update(record["annotation"])
                row.update(
                    {
                        f"{rank}_confidence": record["confidence"][rank]["confidence"]
                        for rank in TAXONOMIC_RANKS
                    }
                )
                row.update({f'{rank}_support': record['confidence'][rank]['weighted_support'] for rank in TAXONOMIC_RANKS})
                writer.writerow(row)
        branches = Counter(r['retrieval'].get('candidate_source', 'unrecorded') for r in records)
        write_json(manifest_path, dict(
            n_queries=len(records), candidate_source_counts=dict(branches),
            global_spatial_fallback_fraction=(branches['global_spatial_embedding_index']/len(records) if records else None),
            execution_settings=records[0].get('execution_settings', {}) if records else {},
            scope='This run only; no historical benchmark performance implied',
        ))
        return table_path, details_path

from __future__ import annotations

import csv
import shutil
import subprocess
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .taxonomy import TAXONOMIC_RANKS, load_taxonomy_csv
from .sampling import spatial_indices
from .utils.io import iter_windows, read_fasta, read_json, write_json


SCHEMA_VERSION = 1
DEFAULT_MODEL_ID = "zhihan1996/DNABERT-2-117M"


@dataclass(frozen=True)
class WindowRecord:
    window_id: str
    genome_key: str
    genome_id: str
    window_index: int
    start: int
    end: int


class ReferenceBundle:
    """A validated BLASTBERT reference directory."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.manifest = read_json(self.path / "manifest.json")
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported reference schema: {self.manifest.get('schema_version')}")
        self.taxonomy = load_taxonomy_csv(self.path / "taxonomy.csv", "genome_id")
        self.genome_key_to_id = dict(self.manifest["genome_key_to_id"])
        self.genome_id_to_key = {value: key for key, value in self.genome_key_to_id.items()}
        self._windows: dict[str, WindowRecord] | None = None

    @property
    def genome_blast_db(self) -> Path:
        return self.path / "blast" / "genomes"

    @property
    def window_blast_db(self) -> Path:
        return self.path / "blast" / "windows"

    @property
    def embedding_dim(self) -> int:
        return int(self.manifest["embedding_dim"])

    @property
    def model_id(self) -> str:
        return str(self.manifest["model_id"])

    def window_index(self) -> dict[str, WindowRecord]:
        if self._windows is None:
            rows: dict[str, WindowRecord] = {}
            with (self.path / "windows.tsv").open() as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    record = WindowRecord(
                        window_id=row["window_id"],
                        genome_key=row["genome_key"],
                        genome_id=row["genome_id"],
                        window_index=int(row["window_index"]),
                        start=int(row["start"]),
                        end=int(row["end"]),
                    )
                    rows[record.window_id] = record
            self._windows = rows
        return self._windows

    def resolve_window(self, window_id: str) -> WindowRecord | None:
        """Resolve an encoded window ID without loading the full windows table."""
        try:
            genome_key, local = window_id.rsplit("__w", 1)
            genome_id = self.genome_key_to_id[genome_key]
            window_index = int(local)
        except (KeyError, ValueError):
            return None
        window_size = int(self.manifest["window_size"])
        stride = int(self.manifest["stride"])
        start = window_index * stride
        return WindowRecord(window_id, genome_key, genome_id, window_index, start, start + window_size)

    @lru_cache(maxsize=2048)
    def load_genome_embeddings(self, genome_id: str) -> np.ndarray:
        key = self.genome_id_to_key[genome_id]
        return np.load(self.path / "embeddings" / f"{key}.npy", mmap_mode="r")

    def load_spatial_embeddings(self, genome_id: str, cap: int = 128) -> np.ndarray:
        if self.manifest.get('spatial_window_cap') != cap:
            raise ValueError('Global fallback requires a reference bundle built with the matching spatial index')
        key = self.genome_id_to_key[genome_id]
        return np.load(self.path / 'spatial_embeddings' / f'{key}.npy', mmap_mode='r')

def _require_executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Required executable {name!r} was not found on PATH")
    return path


def _make_blast_db(fasta: Path, prefix: Path) -> None:
    executable = _require_executable("makeblastdb")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [executable, "-in", str(fasta), "-dbtype", "nucl", "-parse_seqids", "-out", str(prefix)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"makeblastdb failed for {fasta}: {exc.stderr.strip()}") from exc


def build_reference_bundle(
    reference_fasta: Path | str,
    taxonomy_csv: Path | str,
    output_dir: Path | str,
    *,
    taxonomy_id_column: str = "genome_id",
    window_size: int = 1024,
    stride: int = 1024,
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str | None = None,
    device: str = "cuda",
    max_tokens: int = 512,
    batch_size: int = 64,
    encoder: object | None = None,
    build_blast_databases: bool = True,
) -> ReferenceBundle:
    """Create a self-contained, reusable reference bundle."""
    reference_fasta, taxonomy_csv, output_dir = map(Path, (reference_fasta, taxonomy_csv, output_dir))
    if window_size <= 0 or stride <= 0 or stride > window_size:
        raise ValueError("window_size and stride must be positive, with stride <= window_size")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if build_blast_databases:
        _require_executable("makeblastdb")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "embeddings").mkdir()
    (output_dir / "spatial_embeddings").mkdir()

    taxonomy = load_taxonomy_csv(taxonomy_csv, taxonomy_id_column)
    if encoder is None:
        from .encoders.dnabert2 import DNABert2Encoder

        encoder = DNABert2Encoder(
            model_id=model_id,
            revision=model_revision,
            device=device,
            max_tokens=max_tokens,
        )
    model_id = getattr(encoder, "model_id", model_id)
    model_revision = getattr(encoder, "revision", model_revision)
    genome_key_to_id: dict[str, str] = {}
    seen_ids: set[str] = set()

    genomes_fasta = output_dir / "genomes.fasta"
    windows_fasta = output_dir / "windows.fasta"
    windows_tsv = output_dir / "windows.tsv"
    n_windows = 0
    embedding_dim: int | None = None
    with genomes_fasta.open("w") as genome_handle, windows_fasta.open("w") as window_handle, windows_tsv.open(
        "w", newline=""
    ) as table_handle:
        writer = csv.writer(table_handle, delimiter="\t")
        writer.writerow(["window_id", "genome_key", "genome_id", "window_index", "start", "end"])
        for genome_number, (genome_id, sequence) in enumerate(read_fasta(reference_fasta)):
            if genome_id in seen_ids:
                raise ValueError(f"Reference FASTA ID is duplicated: {genome_id}")
            if genome_id not in taxonomy:
                raise ValueError(f"Reference record is missing from taxonomy CSV: {genome_id}")
            seen_ids.add(genome_id)
            genome_key = f"g{genome_number:08d}"
            genome_key_to_id[genome_key] = genome_id
            genome_handle.write(f">{genome_key}\n{sequence}\n")
            sequence_windows = list(iter_windows(sequence, window_size, stride))
            embeddings = encoder.encode([window for _, _, window in sequence_windows], batch_size=batch_size)
            if embeddings.shape[0] != len(sequence_windows):
                raise RuntimeError("Encoder returned the wrong number of window embeddings")
            current_dim = int(embeddings.shape[1])
            if embedding_dim is not None and current_dim != embedding_dim:
                raise RuntimeError(
                    f"Encoder dimension changed from {embedding_dim} to {current_dim} at {genome_id}"
                )
            embedding_dim = current_dim
            np.save(output_dir / "embeddings" / f"{genome_key}.npy", embeddings.astype(np.float32))
            np.save(output_dir / "spatial_embeddings" / f"{genome_key}.npy",
                    embeddings[spatial_indices(len(embeddings), 128)].astype(np.float32))
            for local_index, (start, end, window) in enumerate(sequence_windows):
                window_id = f"{genome_key}__w{local_index:08d}"
                window_handle.write(f">{window_id}\n{window}\n")
                writer.writerow([window_id, genome_key, genome_id, local_index, start, end])
                n_windows += 1

    normalized_taxonomy = output_dir / "taxonomy.csv"
    with normalized_taxonomy.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["genome_id", *TAXONOMIC_RANKS])
        writer.writeheader()
        for genome_id in genome_key_to_id.values():
            writer.writerow({"genome_id": genome_id, **taxonomy[genome_id]})

    if not genome_key_to_id:
        raise ValueError("Reference FASTA has no records")

    if build_blast_databases:
        _make_blast_db(genomes_fasta, output_dir / "blast" / "genomes")
        _make_blast_db(windows_fasta, output_dir / "blast" / "windows")

    write_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "model_revision": model_revision,
            "max_tokens": max_tokens,
            "embedding_dim": embedding_dim,
            "window_size": window_size,
            "stride": stride,
            "n_genomes": len(genome_key_to_id),
            "n_windows": n_windows,
            "genome_key_to_id": genome_key_to_id,
            "spatial_window_cap": 128,
            "spatial_rule": "first quarter, last quarter, evenly spaced internal half; floor indices",
            "spatial_index_genomes": len(genome_key_to_id),
            "embedding_preparation": "All windows encoded once; spatial index reuses these vectors",
        },
    )
    return ReferenceBundle(output_dir)

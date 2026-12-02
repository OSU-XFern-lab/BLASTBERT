# BLASTBERT

BLASTBERT combines BLAST nucleotide alignment and DNABERT-2 embeddings to annotate short contigs.

## Install and run

```bash
conda env create -f environment.yml
conda activate blastbert
blastbert build-reference --reference-fasta refs.fasta --taxonomy taxonomy.csv --output ref_db
blastbert annotate --database ref_db --query-fasta contigs.fasta.gz --output run
```

For a pip install, use Python 3.10+ and put BLAST+ 2.17.0 on your PATH. The first header token of each reference FASTA record must match a unique `genome_id` in the taxonomy CSV. The default model is `zhihan1996/DNABERT-2-117M`. You can pass a cached local DNABERT-2 directory with `--model-id`. [Small runnable example](examples/README.md)

In Python, use `BlastBertPipeline("ref_db").annotate_fasta("contigs.fasta.gz")` after importing `BlastBertPipeline` from `blastbert`.

## Inference

1. Build whole-record and window BLAST indexes. Encode non-overlapping 1,024-nt reference windows with DNABERT-2, including the final partial window.
2. Establish the deepest unanimous taxonomic prefix with `blastn` at E-value 0.1 and up to 100 reported targets. Keep hits with bit score at least 50 and within 10% of the best score.
3. Search the window index with `blastn` at E-value 1 and up to 5,000 reported window targets. **Filter reference records against every assigned prefix rank before shortlisting.** For each eligible record, score up to 64 distinct aligned windows by their best HSPs and rank records by the sum of those scores. Retain up to 100 records. If none have qualifying window hits, search up to 128 precomputed spatial windows per eligible record. Queries with an empty prefix can consider the full reference in either branch.
4. Rerank by maximum query–window cosine similarity. Preserve the prefix and fill deeper ranks by recursively voting with positive similarity weights from ancestry-compatible candidates. Abstain where there is no qualifying vote. `--no-alignment-prefix` starts the final vote with an empty path while keeping the same retrieval filter.

The bundle is reusable and stores embeddings for every reference window. A CUDA GPU is recommended for large references. `annotations.tsv` gives labels and raw support, `details.jsonl` gives query evidence, and `run_manifest.json` records the run settings. Use `blastbert fit-confidence` with labeled `query_id` records to fit optional two-stage isotonic calibration for your setup.

## Benchmarks

The companion `BLASTBERT_benchmarks` folder supplies contig FASTAs, taxonomy mappings, and the comparison tables. The supplied metrics come from earlier runs. The historical external workflow under `scripts/run_benchmarks` builds a genome-first shortlist of 25 assemblies and encodes up to 128 windows per query–assembly pair.

Evaluate a fresh annotation run with `scripts/run_benchmarks/evaluate.py`, passing `--dataset`, `--predictions run/annotations.tsv`, `--truth` with the companion `mock_communities/ground_truth.csv`, and `--output metrics.csv`. Use `--reference-manifest` for reference-supported metrics. The figure scripts under `scripts/reproduce_figures` accept `--source metrics.csv`. Reference preparation scripts are in `scripts/prepare_reference`.

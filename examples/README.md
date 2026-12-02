# Run a small example

These artificial sequences exercise installation and annotation. Run from the repository root after installing BLASTBERT and BLAST+.

```bash
blastbert build-reference --reference-fasta examples/reference.fasta --taxonomy examples/taxonomy.csv --output example_ref --device cpu
blastbert annotate --database example_ref --query-fasta examples/query.fasta --output example_run --device cpu
```

Inspect `example_run/annotations.tsv`. The example query is an exact subsequence of `toy_ref_1`, whose genus label is `Toygenus`. Use new output names when rerunning.

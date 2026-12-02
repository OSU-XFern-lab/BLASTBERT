import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blastbert.alignment import BlastHit
from blastbert.reference import build_reference_bundle
from blastbert.retrieval import GenomeRetriever


class FakeEncoder:
    model_id = "fake-dnabert2"

    def encode(self, sequences, batch_size=64):
        return np.asarray(
            [[sequence.count("A"), sequence.count("C")] for sequence in sequences],
            dtype=np.float32,
        )


class RetrievalTests(unittest.TestCase):
    def build_bundle(self, root: Path):
        fasta = root / "reference.fa"
        taxonomy = root / "taxonomy.csv"
        fasta.write_text(">gA\nAAAACCCC\n>gC\nCCCCCCCC\n")
        with taxonomy.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["genome_id", "Domain"])
            writer.writeheader()
            writer.writerow({"genome_id": "gA", "Domain": "Bacteria"})
            writer.writerow({"genome_id": "gC", "Domain": "Bacteria"})
        return build_reference_bundle(
            fasta,
            taxonomy,
            root / "bundle",
            window_size=4,
            stride=4,
            encoder=FakeEncoder(),
            build_blast_databases=False,
        )

    def test_alignment_shortlist_keeps_no_window_hit_candidate_and_uses_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.build_bundle(Path(temporary))
            retriever = GenomeRetriever(
                bundle,
                pooling="max",
                device="cpu",
                top_windows_per_genome=1,
                shortlist_size=2,
                ranking_top_k=2,
                retrieval_mode="genome_first",
            )
            # The whole-reference alignment shortlists both genomes. Only gC
            # has a retained window hit, so gA must use the even fallback.
            window_hits = [BlastHit("q", "g00000001__w00000000", 100, 4, 0, 0, 1, 4, 1, 4, 1e-5, 20)]
            genome_hits = [
                BlastHit("q", "g00000000", 100, 4, 0, 0, 1, 4, 1, 4, 1e-5, 30),
                BlastHit("q", "g00000001", 100, 4, 0, 0, 1, 4, 1, 4, 1e-5, 20),
            ]
            ranking = retriever.rank(
                np.asarray([1.0, 0.0], dtype=np.float32), window_hits, genome_hits
            )
            self.assertEqual(ranking[0].genome_id, "gA")
            self.assertEqual(ranking[0].selected_windows, 1)
            self.assertEqual(ranking[0].aggregate_bitscore, 0.0)
            self.assertEqual(ranking[1].genome_id, "gC")
            self.assertEqual(ranking[1].aggregate_bitscore, 20.0)

    def test_window_only_genome_does_not_bypass_alignment_shortlist(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.build_bundle(Path(temporary))
            retriever = GenomeRetriever(bundle, pooling="max", device="cpu", shortlist_size=1, retrieval_mode="genome_first")
            window_hits = [BlastHit("q", "g00000001__w00000000", 100, 4, 0, 0, 1, 4, 1, 4, 1e-5, 50)]
            genome_hits = [BlastHit("q", "g00000000", 100, 4, 0, 0, 1, 4, 1, 4, 1e-5, 10)]
            ranking = retriever.rank(
                np.asarray([1.0, 0.0], dtype=np.float32), window_hits, genome_hits
            )
            self.assertEqual([item.genome_id for item in ranking], ["gA"])
            self.assertEqual(ranking[0].aggregate_bitscore, 0.0)


if __name__ == "__main__":
    unittest.main()

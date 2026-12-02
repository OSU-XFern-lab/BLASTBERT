import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blastbert.alignment import BlastHit, conservative_alignment_prefix, parse_blast_output
from blastbert.reference import build_reference_bundle


class FakeEncoder:
    model_id = "fake-dnabert2"

    def encode(self, sequences, batch_size=64):
        return np.asarray([[len(sequence), sequence.count("G")] for sequence in sequences], dtype=np.float32)


class ReferenceAlignmentTests(unittest.TestCase):
    def build_bundle(self, root: Path):
        fasta = root / "reference.fa"
        taxonomy = root / "taxonomy.csv"
        fasta.write_text(">genome-A description\nAAAACCCCGGGG\n>genome-B\nAAAATTTT\n")
        with taxonomy.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["genome_id", "Domain", "Phylum", "Species"])
            writer.writeheader()
            writer.writerow({"genome_id": "genome-A", "Domain": "Bacteria", "Phylum": "P1", "Species": "S1"})
            writer.writerow({"genome_id": "genome-B", "Domain": "Bacteria", "Phylum": "P2", "Species": "S2"})
        return build_reference_bundle(
            fasta,
            taxonomy,
            root / "bundle",
            window_size=5,
            stride=5,
            encoder=FakeEncoder(),
            build_blast_databases=False,
        )

    def test_reference_windows_cover_final_remainder(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.build_bundle(Path(temporary))
            self.assertEqual(bundle.manifest["n_genomes"], 2)
            self.assertEqual(bundle.manifest["n_windows"], 5)
            self.assertEqual(bundle.load_genome_embeddings("genome-A").shape, (3, 2))
            self.assertEqual(bundle.load_genome_embeddings("genome-B").shape, (2, 2))
            last = list(bundle.window_index().values())[2]
            self.assertEqual((last.start, last.end), (10, 12))

    def test_parse_and_conservative_filter(self):
        text = "q1\tg00000000\t99\t100\t0\t0\t1\t100\t1\t100\t1e-20\t100\n"
        parsed = parse_blast_output(text)
        self.assertEqual(parsed[0].bitscore, 100.0)
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.build_bundle(Path(temporary))
            hits = [
                parsed[0],
                BlastHit("q1", "g00000001", 90, 90, 1, 0, 1, 90, 1, 90, 1e-10, 89),
            ]
            prefix, selected = conservative_alignment_prefix(hits, bundle, top_percent=10)
            self.assertEqual(len(selected), 1)
            self.assertEqual(prefix["Phylum"], "P1")


if __name__ == "__main__":
    unittest.main()

import unittest

from blastbert.hybrid import recursive_weighted_vote, weighted_support
from blastbert.taxonomy import TAXONOMIC_RANKS, UNKNOWN, conservative_lca
from blastbert.types import RankedGenome


def path(**overrides):
    result = {rank: UNKNOWN for rank in TAXONOMIC_RANKS}
    result.update(overrides)
    return result


class TaxonomyHybridTests(unittest.TestCase):
    def setUp(self):
        self.taxonomy = {
            "g1": path(Domain="Bacteria", Phylum="P1", Class="C1", Genus="A", Species="A one"),
            "g2": path(Domain="Bacteria", Phylum="P1", Class="C1", Genus="A", Species="A two"),
            "g3": path(Domain="Bacteria", Phylum="P2", Class="C2", Genus="B", Species="B one"),
        }

    def test_conservative_lca_stops_at_first_disagreement(self):
        result = conservative_lca(["g1", "g2"], self.taxonomy)
        self.assertEqual(result["Domain"], "Bacteria")
        # Kingdom is absent in both paths, so it is skipped rather than treated as disagreement.
        self.assertEqual(result["Kingdom"], UNKNOWN)
        self.assertEqual(result["Phylum"], "P1")
        self.assertEqual(result["Class"], "C1")
        self.assertEqual(result["Genus"], "A")
        self.assertEqual(result["Species"], UNKNOWN)

    def test_recursive_vote_preserves_prefix_and_conditions_descendants(self):
        prefix = path(Domain="Bacteria")
        ranking = [
            RankedGenome("g1", 0.8, 0.7, 2, 100.0),
            RankedGenome("g2", 0.6, 0.6, 1, 80.0),
            RankedGenome("g3", 0.2, 0.5, 1, 70.0),
        ]
        result, source = recursive_weighted_vote(prefix, ranking, self.taxonomy)
        self.assertEqual(result["Domain"], "Bacteria")
        # No Kingdom labels are available, so recursion skips it and continues.
        self.assertEqual(result["Kingdom"], UNKNOWN)
        self.assertEqual(result["Phylum"], "P1")
        self.assertEqual(result["Genus"], "A")
        self.assertEqual(result["Species"], "A one")
        self.assertEqual(source, "embedding_weighted_vote_from_Phylum")

    def test_weighted_support_is_normalized_similarity_mass(self):
        predicted = path(Domain="Bacteria", Phylum="P1")
        ranking = [
            RankedGenome("g1", 0.8, 0.0, 1, 0.0),
            RankedGenome("g2", 0.6, 0.0, 1, 0.0),
            RankedGenome("g3", 0.2, 0.0, 1, 0.0),
        ]
        # All three candidates match the Domain parent; P1 owns 1.4 / 1.6 mass.
        self.assertAlmostEqual(weighted_support(predicted, ranking, self.taxonomy, "Phylum"), 0.875)

    def test_missing_rank_does_not_make_embedding_overwrite_complete_blast_path(self):
        prefix = path(
            Domain="Bacteria", Phylum="P1", Class="C1", Genus="A", Species="A two"
        )
        ranking = [RankedGenome("g3", 0.99, 0.99, 1, 100.0)]
        result, source = recursive_weighted_vote(prefix, ranking, self.taxonomy)
        self.assertEqual(source, "blast_only")
        self.assertEqual(result["Phylum"], "P1")
        self.assertEqual(result["Species"], "A two")


if __name__ == "__main__":
    unittest.main()

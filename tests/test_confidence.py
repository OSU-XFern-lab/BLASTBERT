import unittest
from unittest.mock import patch

from blastbert.confidence import (
    Calibrator,
    ConfidenceModel,
    fit_species_split_model,
)
from blastbert.taxonomy import TAXONOMIC_RANKS, UNKNOWN


class ConfidenceTests(unittest.TestCase):
    def test_isotonic_artifact_interpolates_and_clips(self):
        calibrator = Calibrator("isotonic", x=(0.2, 0.8), y=(0.1, 0.9))
        values = calibrator.predict([0.0, 0.5, 1.0])
        self.assertEqual(values[0], 0.1)
        self.assertAlmostEqual(values[1], 0.5)
        self.assertEqual(values[2], 0.9)

    def test_model_json_round_trip(self):
        first = {rank: Calibrator("constant", 0.8) for rank in TAXONOMIC_RANKS}
        second = {rank: Calibrator("constant", 0.7) for rank in TAXONOMIC_RANKS}
        model = ConfidenceModel(first, second, {"seed": 42})
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "confidence.json"
            model.save(path)
            loaded = ConfidenceModel.load(path)
        self.assertEqual(loaded.metadata["seed"], 42)
        self.assertEqual(loaded.first_stage["Species"].constant, 0.8)

    def test_species_split_fit_keeps_disjoint_nonempty_groups(self):
        reference = {
            f"g{i}": {"Domain": "Bacteria", "Species": f"species-{i}"}
            for i in range(10)
        }
        truth = {
            f"q{i}": {"Domain": "Bacteria", "Species": f"species-{i}"}
            for i in range(10)
        }
        records = [
            {
                "query_id": f"q{i}",
                "annotation": {"Domain": "Bacteria", "Species": f"species-{i}"},
                "retrieval": {
                    "ranking": [
                        {
                            "genome_id": f"g{i}",
                            "score": 0.9,
                            "shortlist_score": 0.8,
                            "selected_windows": 1,
                            "aggregate_bitscore": 100.0,
                        }
                    ]
                },
            }
            for i in range(10)
        ]

        def fake_fit(_, labels):
            return Calibrator("constant", (sum(labels) + 0.5) / (len(labels) + 1.0) if labels else 0.5)

        with patch("blastbert.confidence._fit_calibrator", side_effect=fake_fit):
            model, report = fit_species_split_model(records, truth, reference, seed=42)
        counts = report["metadata"]["species_counts"]
        self.assertEqual(sum(counts.values()), 10)
        self.assertTrue(all(count > 0 for count in counts.values()))
        self.assertEqual(report["test_metrics"]["Species"]["n"], counts["test"])
        self.assertEqual(model.first_stage["Kingdom"].constant, 1.0)


if __name__ == "__main__":
    unittest.main()

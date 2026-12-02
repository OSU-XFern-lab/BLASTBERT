import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from blastbert.alignment import BlastAligner, BlastHit
from blastbert.cli import build_parser
from blastbert.config import DEFAULTS
from blastbert.hybrid import recursive_weighted_vote
from blastbert.pipeline import BlastBertPipeline
from blastbert.retrieval import GenomeRetriever
from blastbert.sampling import spatial_indices
from blastbert.types import RankedGenome
import test_retrieval as fixtures


def hit(subject, score=20., evalue=.5):
    return BlastHit('q00000000', subject, 100., 4, 0, 0, 1, 4, 1, 4, evalue, score)


class WindowFirstTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bundle = fixtures.RetrievalTests().build_bundle(self.root)
        self.bundle.taxonomy["gA"]["Genus"] = "A"
        self.bundle.taxonomy["gC"]["Genus"] = "C"

    def tearDown(self):
        self.tmp.cleanup()

    def test_window_candidates_do_not_depend_on_genomic_prefix_hits(self):
        retriever = GenomeRetriever(self.bundle, device='cpu')
        ranking = retriever.rank(np.array([0., 1.]), [hit('g00000001__w00000000')],
                                 [hit('g00000000', 100)])
        self.assertEqual([r.genome_id for r in ranking], ['gC'])
        self.assertEqual(retriever.last_candidate_source, 'window_alignment')

    def test_global_fallback_covers_genome_without_any_blast_hits(self):
        retriever = GenomeRetriever(self.bundle, device='cpu', shortlist_size=1)
        ranking = retriever.rank(np.array([0., 1.]), [], [hit('g00000000', 100)])
        self.assertEqual(ranking[0].genome_id, 'gA')  # both have C; deterministic ID tie
        self.assertEqual(retriever.last_candidate_source, 'global_spatial_embedding_index')
        all_ranks = GenomeRetriever(self.bundle, device='cpu').rank(np.array([0., 1.]), [], [])
        self.assertEqual({r.genome_id for r in all_ranks}, {'gA', 'gC'})
        self.assertEqual(self.bundle.manifest['spatial_index_genomes'], 2)

    def test_distinct_windows_evalue_cap_and_invalid_subject(self):
        retriever = GenomeRetriever(self.bundle, device='cpu', top_windows_per_genome=1)
        selected = retriever._selected_windows([
            hit('g00000000__w00000000', 20), hit('g00000000__w00000000', 30),
            hit('g00000000__w00000001', 25), hit('g00000001__w00000000', 100, 1.1),
            hit('g00000001__w00009999', 100), hit('g00000001__w-1', 100),
        ], lambda _: True)
        self.assertEqual(set(selected), {'gA'})
        np.testing.assert_array_equal(selected['gA'][0], [0])
        self.assertEqual(selected['gA'][1], 30.)

    def test_prefix_filters_before_window_shortlist_cap(self):
        retriever = GenomeRetriever(self.bundle, device="cpu", shortlist_size=1, max_candidates=1)
        prefix = {"Domain": "Bacteria", "Genus": self.bundle.taxonomy["gA"]["Genus"]}
        hits = [hit("g00000001__w00000000", 100), hit("g00000000__w00000000", 50)]
        ranking = retriever.rank(np.array([1., 0.]), hits, [], prefix=prefix)
        self.assertEqual([item.genome_id for item in ranking], ["gA"])
        self.assertEqual(retriever.last_candidate_source, "window_alignment")

    def test_spatial_fallback_stays_inside_prefix(self):
        retriever = GenomeRetriever(self.bundle, device="cpu")
        prefix = {"Genus": self.bundle.taxonomy["gA"]["Genus"]}
        ranking = retriever.rank(np.array([0., 1.]), [hit("g00000001__w00000000")], [], prefix=prefix)
        self.assertEqual([item.genome_id for item in ranking], ["gA"])
        self.assertEqual(retriever.last_candidate_source, "global_spatial_embedding_index")

    def test_pipeline_uses_prefix_for_retrieval_with_or_without_prefix_voting(self):
        class Aligner:
            version = "test-double"

            def search(self, query, db, **kwargs):
                if db.name == "genomes":
                    return [hit("g00000000", 80)]
                return [hit("g00000001__w00000000", 100), hit("g00000000__w00000000", 50)]

        for use_prefix in (True, False):
            with self.subTest(use_prefix=use_prefix):
                pipeline = BlastBertPipeline(
                    self.bundle, encoder=fixtures.FakeEncoder(), aligner=Aligner(),
                    device="cpu", shortlist_size=1, use_alignment_prefix=use_prefix,
                )
                result, = pipeline.annotate([("query", "AAAACCCC")])
                self.assertEqual(result["alignment"]["prefix"]["Genus"], "A")
                self.assertEqual(result["alignment"]["prefix_used_for_vote"], use_prefix)
                self.assertEqual([entry["genome_id"] for entry in result["retrieval"]["ranking"]], ["gA"])

    def test_spatial_quarters_are_unique_bounded_and_reproducible(self):
        for n in [0, 1, 127, 128, 129, 256, 10000]:
            indices = spatial_indices(n)
            self.assertEqual(len(indices), min(n, 128))
            self.assertEqual(len(indices), len(set(indices)))
            self.assertTrue(np.all((indices >= 0) & (indices < n)))
            if n > 128:
                np.testing.assert_array_equal(indices[:32], np.arange(32))
                np.testing.assert_array_equal(indices[-32:], np.arange(n-32, n))
                self.assertTrue(np.all(np.diff(indices) > 0))

    def test_nonpositive_evidence_abstains(self):
        annotation, source = recursive_weighted_vote({}, [RankedGenome('gA', 0., 0., 2, 0.)], self.bundle.taxonomy)
        self.assertEqual(annotation['Domain'], 'Unknown')
        self.assertEqual(source, 'abstain_no_embedding_candidates')

    def test_cli_profile_defaults(self):
        args = build_parser().parse_args(['annotate', '--database', 'db', '--query-sequence', 'ACGT', '--output', 'out'])
        for key in ['alignment_task', 'window_task', 'alignment_evalue', 'alignment_max_targets',
                    'window_evalue', 'shortlist_size', 'top_windows_per_genome', 'spatial_window_cap', 'ranking_top_k']:
            self.assertEqual(getattr(args, key), DEFAULTS[key])
        self.assertIsNone(args.confidence_model)

    @patch('blastbert.alignment.shutil.which', return_value='/test/blastn')
    @patch('blastbert.alignment.subprocess.run')
    def test_explicit_task_and_version(self, run, which):
        run.return_value = SimpleNamespace(stdout='blastn: 2.17.0+\n', stderr='')
        aligner = BlastAligner()
        run.return_value = SimpleNamespace(stdout='', stderr='')
        aligner.search('q.fa', 'db', task='blastn', evalue=1., max_target_seqs=5000)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index('-task')+1], 'blastn')
        self.assertEqual(command[command.index('-max_target_seqs')+1], '5000')
        run.return_value = SimpleNamespace(stdout='blastn: 2.15.0+\n', stderr='')
        with self.assertRaises(RuntimeError):
            BlastAligner()

    def test_end_to_end_with_injected_encoder_and_alignment(self):
        class Aligner:
            version = 'test-double-not-real-BLAST'
            def __init__(self):
                self.calls = []
            def search(self, query, db, **kwargs):
                self.calls.append(kwargs)
                return []
        aligner = Aligner()
        pipe = BlastBertPipeline(self.bundle, encoder=fixtures.FakeEncoder(), aligner=aligner, device='cpu')
        records = pipe.annotate([('query', 'AAAACCCC')])
        self.assertEqual(records[0]['retrieval']['candidate_source'], 'global_spatial_embedding_index')
        self.assertEqual(records[0]['annotation']['Domain'], 'Bacteria')
        self.assertEqual(records[0]['execution_settings']['shortlist_size'], 100)
        self.assertEqual([c['evalue'] for c in aligner.calls], [.1, 1.])
        self.assertEqual([c['task'] for c in aligner.calls], ['blastn', 'blastn'])
        table, details = pipe.write_outputs(self.root / 'out', records)
        self.assertTrue(table.exists() and details.exists())
        import json
        run_manifest = json.loads((self.root/'out/run_manifest.json').read_text())
        self.assertEqual(run_manifest['global_spatial_fallback_fraction'], 1.0)

    def test_exact_default_caps_and_ranking_use_all_100(self):
        class Bundle:
            embedding_dim = 2
            genome_id_to_key = {f'g{i:03d}': f'g{i:03d}' for i in range(110)}
            def resolve_window(self, subject):
                g, w = subject.split('__w')
                return SimpleNamespace(genome_id=g, window_index=int(w))
            def load_genome_embeddings(self, genome):
                return np.tile([1., 0.], (150, 1)).astype(np.float32)
        hits = [hit(f'g{i:03d}__w{w}', score=150-w) for i in range(110) for w in range(80)]
        retriever = GenomeRetriever(Bundle(), device='cpu')
        ranking = retriever.rank(np.array([1., 0.]), hits, [])
        self.assertEqual(len(ranking), 100)
        self.assertTrue(all(r.selected_windows == 64 for r in ranking))
        self.assertEqual(ranking[-1].genome_id, 'g099')


if __name__ == '__main__':
    unittest.main()
